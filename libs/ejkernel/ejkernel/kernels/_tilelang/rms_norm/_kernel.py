# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Blackwell B300 7+ TB/s True-LDG128 TileLang ``@T.prim_func`` factories for RMSNorm & RMSNormGated.

Implements five bandwidth-saturating kernels engineered for NVIDIA SM100/SM103
(148 SMs, 8.0 TB/s HBM3e):

1. :func:`make_rms_norm_fwd_prim_func`:
   Zero-copy ``(N, NG, GV, VEC)`` 128-bit ``T.copy`` (``LDG.E.128`` /
   ``STG.E.128``) multi-row CTA forward (``RPC = 4`` rows/CTA). Loads
   ``Weight`` once per CTA into register fragments, issues back-to-back
   128-bit ``X`` loads into ``<= 4`` power-of-2 register fragments, reduces
   ``sum(x^2)`` directly in registers via ``T.reduce_sum(..., clear=True)``
   (zero manual SMEM round-trip, zero manual CTA barriers), computes exact
   IEEE ``1.0 / T.sqrt(sum_sq / G + eps)``, and supports ``scale_offset``,
   ``group_size``, ``fp32_scale=True/False``, and mixed dtypes.
2. :func:`make_rms_norm_bwd_dx_dw_prim_func`:
   Persistent grid-stride ``(PB, NG)`` backward with dynamic ``N`` and ``PB``,
   loading ``Weight`` once per CTA, reading ``X`` and ``DY`` once via
   back-to-back 128-bit ``T.copy``, writing ``DX`` via 128-bit ``STG.E.128``,
   accumulating ``dW`` in FP32 registers across rows, and flushing
   ``DWPartials[PB, NG, GV, VEC]`` once at CTA epilogue with zero global
   atomics (plus a direct 1-launch ``dX``-only path when ``weight is None``).
3. :func:`make_rms_norm_gated_fwd_prim_func`:
   Multi-row ``(RPC = 4)`` true-LDG128 grouped ``RMSNormGated`` forward
   (``silu``/``sigmoid``, ``norm_before_gate=True/False``,
   ``rms_norm=True/False`` mean-centered LayerNorm, and ``gate=None``)
   evaluating exact IEEE FP32 ``T.exp`` only once per element.
4. :func:`make_rms_norm_gated_bwd_dx_dw_prim_func`:
   Persistent grid-stride ``(PB, NG)`` true-LDG128 fused backward computing
   ``DX``, ``DGate``, and ``DWPartials`` in one launch with zero global
   atomics. Caches ``sig`` (in ``norm_before_gate=False`` for ``<= 2`` tiles)
   or ``dz = dy * act(gate)`` (in ``norm_before_gate=True``) so ``T.exp`` is
   evaluated only once per element instead of twice.
5. :func:`make_dw_reduce_prim_func`:
   Coalesced 2D-tiled ``LDG.E.128`` Stage-2 FP32 partial reducer
   ``DWPartials[PB, D] -> DW[D]`` with dynamic ``PB`` saturating all 148 B300
   SMs from L2 cache.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``
    inside ``@T.prim_func`` bodies, zero ``T.reduce_sum(..., clear=False)``,
    zero ``float16`` ``T.if_then_else``, and zero runtime ``if`` wrapping
    ``T.copy`` / ``T.Parallel`` / ``T.reduce_sum`` / ``T.sync_threads()``.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

TILELANG_MAX_DIM = 16384
_FWD_ROWS_PER_CTA = 4
_MAX_REG_TILES = 4


def _dtype_str(dtype) -> str:
    """Convert a supported JAX/NumPy floating dtype to its TileLang string."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang rms_norm: {dtype}")
    return mapping[canonical]


def _vec_width_for_group(group_size: int, x_dtype=jnp.bfloat16) -> int:
    """Choose the inner vector width ``VEC`` for a group of width ``group_size``.

    Guarantees ``G // VEC >= 32`` (at least one full warp) on every vectorized
    path and 16-byte (128-bit ``LDG.E.128``) alignment for ``G >= 256``
    (bf16/fp16) and ``G >= 128`` (fp32).
    """
    g = int(group_size)
    itemsize = int(jnp.dtype(x_dtype).itemsize)
    if itemsize == 2 and (g % 8 == 0) and g >= 256:
        return 8
    if (g % 4 == 0) and g >= 128:
        return 4
    if (g % 2 == 0) and g >= 64:
        return 2
    return 1


def _resolve_rms_tiling(
    group_size: int,
    *,
    x_dtype=jnp.bfloat16,
    is_bwd: bool = False,
) -> tuple[int, int, int]:
    """Choose ``(vec, threads, num_tiles)`` for a normalization group of width ``group_size``.

    Every chosen ``threads`` (``BV``) is a power of two in ``{32, 64, 128, 256, 512}``
    so every ``T.alloc_fragment`` and ``T.reduce_sum`` dimension is a power of two,
    and every production hidden width up to ``16384`` (bf16/fp16) or ``8192`` (fp32)
    fits in ``1..4`` register-cached ``LDG.E.128`` tiles.
    """
    _ = is_bwd
    g = int(group_size)
    vec = _vec_width_for_group(g, x_dtype)
    gv = g // vec

    if vec == 1:
        if g <= 32:
            threads = 32
        elif g <= 64:
            threads = 64
        elif g <= 256:
            threads = 128
        else:
            threads = 256
        num_tiles = (g + threads - 1) // threads
        return vec, threads, num_tiles

    if gv <= 32:
        threads = 32
    elif gv <= 64:
        threads = 64
    elif gv <= 128:
        threads = 128
    elif gv <= 384:
        threads = 128
    elif gv <= 1024:
        threads = 256
    else:
        threads = 512

    num_tiles = (gv + threads - 1) // threads
    return vec, threads, num_tiles


def resolve_num_row_blocks(num_rows: int, n_groups: int, threads: int, num_tiles: int = 1) -> int:
    """Choose the dynamic partial-reduction CTA count ``PB`` for persistent backward kernels.

    Targets high SM occupancy across 148 Blackwell B300 SMs while keeping
    ``DWPartials[PB, D]`` L2-resident (<= ~12 MB) and strictly bounded by ``num_rows``.
    """
    nr = int(num_rows)
    ng = max(1, int(n_groups))
    th = int(threads)
    nt = max(1, int(num_tiles))

    if th >= 512:
        ctas_per_sm = 2
    elif th >= 256:
        ctas_per_sm = 4 if nt <= 2 else 2
    elif th >= 128:
        ctas_per_sm = 8 if nt == 1 else (6 if nt == 2 else 4)
    else:
        ctas_per_sm = 8

    target_ctas = 148 * ctas_per_sm
    max_pb = max(1, min(target_ctas, (target_ctas + ng - 1) // ng))
    return max(1, min(max_pb, nr))


def make_rms_norm_fwd_prim_func(
    *,
    dim: int,
    group_size: int,
    has_weight: bool,
    eps: float,
    scale_offset: float,
    fp32_scale: bool,
    x_dtype,
    w_dtype,
    compute_dtype,
    out_dtype,
    save_rstd: bool,
    threads: int | None = None,
):
    """Build true-LDG128 multi-row ``RMSNorm`` forward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2``):
            Inputs:
                ``X [N, NG, GV, VEC]`` (``x_dtype``, dynamic ``N``),
                ``Weight [W_NG, W_GV, W_VEC]`` (``(1, 1, 1)`` dummy if ``not has_weight``).
            Outputs:
                ``Out [N, NG, GV, VEC]`` (``out_dtype``),
                ``Rstd [RSTD_N, RSTD_G]`` (``float32``; ``(1, 1)`` dummy if ``not save_rstd``).
        General scalar path (``VEC == 1``):
            Inputs: ``X [N, NG, G]``, ``Weight [W_NG, W_G]``.
            Outputs: ``Out [N, NG, G]``, ``Rstd [RSTD_N, RSTD_G]``.
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    comp_ts = _dtype_str(compute_dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"

    D = int(dim)
    G = int(group_size)
    NG = D // G
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = float(scale_offset) != 0.0
    FP32_SCALE = bool(fp32_scale)
    SAVE_RSTD = bool(save_rstd)

    eps_f = float(eps)
    offset_f = float(scale_offset)
    G_f = float(G)

    VEC, auto_threads, auto_tiles = _resolve_rms_tiling(G, x_dtype=x_dtype, is_bwd=False)
    GV = G // VEC
    if threads is not None and int(threads) >= 32:
        BV = int(threads)
        NUM_TILES = ((GV if VEC >= 2 else G) + BV - 1) // BV
    else:
        BV = auto_threads
        NUM_TILES = auto_tiles

    RPC = _FWD_ROWS_PER_CTA
    EXACT_GV = ((GV % BV) == 0) if VEC >= 2 else ((G % BV) == 0)
    COMP_IS_F32 = comp_ts == accum
    OUT_IS_F32 = out_ts == accum

    N = tilelang_dynamic("N", "int32")
    RSTD_N = N if SAVE_RSTD else 1
    RSTD_G = NG if SAVE_RSTD else 1

    if VEC >= 2 and NUM_TILES <= _MAX_REG_TILES:
        W_NG = NG if HAS_WEIGHT else 1
        W_GV = GV if HAS_WEIGHT else 1
        W_VEC = VEC if HAS_WEIGHT else 1
        HAS_T1 = NUM_TILES >= 2
        HAS_T2 = NUM_TILES >= 3
        HAS_T3 = NUM_TILES >= 4
        MASK_T0 = (NUM_TILES == 1) and (not EXACT_GV)
        MASK_T1 = (NUM_TILES == 2) and (not EXACT_GV)
        MASK_T2 = (NUM_TILES == 3) and (not EXACT_GV)
        MASK_T3 = (NUM_TILES == 4) and (not EXACT_GV)

        @T.prim_func
        def rms_norm_fwd_vec_reg(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), out_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                x_f0 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T1:
                    x_f1 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T2:
                    x_f2 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T3:
                    x_f3 = T.alloc_fragment((BV, VEC), x_ts)

                if HAS_WEIGHT:
                    w_f0 = T.alloc_fragment((BV, VEC), w_ts)
                    if HAS_T1:
                        w_f1 = T.alloc_fragment((BV, VEC), w_ts)
                    if HAS_T2:
                        w_f2 = T.alloc_fragment((BV, VEC), w_ts)
                    if HAS_T3:
                        w_f3 = T.alloc_fragment((BV, VEC), w_ts)
                else:
                    _w_ref = T.alloc_local((1,), w_ts)
                    _w_ref[0] = Weight[0, 0, 0]

                out_f = T.alloc_fragment((BV, VEC), out_ts)
                sq_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                inv_rms = T.alloc_var(accum)
                offset_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0

                if (not FP32_SCALE) and HAS_OFFSET and (not COMP_IS_F32):
                    offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
                else:
                    offset_c = offset_f

                # Preload Weight once per CTA across all RPC rows (LDG.E.128).
                if HAS_WEIGHT:
                    T.copy(Weight[g, 0:BV, :], w_f0)
                    if HAS_T1:
                        T.copy(Weight[g, BV : 2 * BV, :], w_f1)
                    if HAS_T2:
                        T.copy(Weight[g, 2 * BV : 3 * BV, :], w_f2)
                    if HAS_T3:
                        T.copy(Weight[g, 3 * BV : 4 * BV, :], w_f3)

                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        # Issue all X tiles back-to-back for maximum B300 HBM3e MLP.
                        T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                        if HAS_T1:
                            T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                        if HAS_T2:
                            T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                        if HAS_T3:
                            T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)

                        for i, e in T.Parallel(BV, VEC):
                            if MASK_T0:
                                xv0 = T.if_then_else(i < GV, T.Cast(accum, x_f0[i, e]), 0.0)
                            else:
                                xv0 = T.Cast(accum, x_f0[i, e])
                            sq_f[i, e] = xv0 * xv0

                        if HAS_T1:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T1:
                                    xv1 = T.if_then_else((BV + i) < GV, T.Cast(accum, x_f1[i, e]), 0.0)
                                else:
                                    xv1 = T.Cast(accum, x_f1[i, e])
                                sq_f[i, e] = sq_f[i, e] + xv1 * xv1

                        if HAS_T2:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T2:
                                    xv2 = T.if_then_else((2 * BV + i) < GV, T.Cast(accum, x_f2[i, e]), 0.0)
                                else:
                                    xv2 = T.Cast(accum, x_f2[i, e])
                                sq_f[i, e] = sq_f[i, e] + xv2 * xv2

                        if HAS_T3:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T3:
                                    xv3 = T.if_then_else((3 * BV + i) < GV, T.Cast(accum, x_f3[i, e]), 0.0)
                                else:
                                    xv3 = T.Cast(accum, x_f3[i, e])
                                sq_f[i, e] = sq_f[i, e] + xv3 * xv3

                        T.reduce_sum(sq_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                        if SAVE_RSTD:
                            if tid == 0:
                                Rstd[safe_r_v, g] = inv_rms

                        # Tile 0 normalize + scale + STG.E.128.
                        for i, e in T.Parallel(BV, VEC):
                            x_hat = T.Cast(accum, x_f0[i, e]) * inv_rms
                            if FP32_SCALE:
                                if HAS_WEIGHT:
                                    if HAS_OFFSET:
                                        w_eff = T.Cast(accum, w_f0[i, e]) + offset_f
                                    else:
                                        w_eff = T.Cast(accum, w_f0[i, e])
                                    val_out = w_eff * x_hat
                                else:
                                    val_out = x_hat
                            else:
                                if COMP_IS_F32:
                                    x_hat_c = x_hat
                                else:
                                    x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                if HAS_WEIGHT:
                                    if COMP_IS_F32:
                                        if HAS_OFFSET:
                                            w_eff_c = T.Cast(accum, w_f0[i, e]) + offset_f
                                        else:
                                            w_eff_c = T.Cast(accum, w_f0[i, e])
                                        val_out = w_eff_c * x_hat_c
                                    else:
                                        w_base_c = T.Cast(accum, T.Cast(comp_ts, w_f0[i, e]))
                                        if HAS_OFFSET:
                                            w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                        else:
                                            w_eff_c = w_base_c
                                        val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                else:
                                    val_out = x_hat_c
                            if OUT_IS_F32:
                                out_f[i, e] = val_out
                            else:
                                out_f[i, e] = T.Cast(out_ts, val_out)
                        T.copy(out_f, Out[safe_r_v, g, 0:BV, :])

                        if HAS_T1:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f1[i, e]) * inv_rms
                                if FP32_SCALE:
                                    if HAS_WEIGHT:
                                        if HAS_OFFSET:
                                            w_eff = T.Cast(accum, w_f1[i, e]) + offset_f
                                        else:
                                            w_eff = T.Cast(accum, w_f1[i, e])
                                        val_out = w_eff * x_hat
                                    else:
                                        val_out = x_hat
                                else:
                                    if COMP_IS_F32:
                                        x_hat_c = x_hat
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                    if HAS_WEIGHT:
                                        if COMP_IS_F32:
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, w_f1[i, e]) + offset_f
                                            else:
                                                w_eff_c = T.Cast(accum, w_f1[i, e])
                                            val_out = w_eff_c * x_hat_c
                                        else:
                                            w_base_c = T.Cast(accum, T.Cast(comp_ts, w_f1[i, e]))
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                            else:
                                                w_eff_c = w_base_c
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(out_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, BV : 2 * BV, :])

                        if HAS_T2:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f2[i, e]) * inv_rms
                                if FP32_SCALE:
                                    if HAS_WEIGHT:
                                        if HAS_OFFSET:
                                            w_eff = T.Cast(accum, w_f2[i, e]) + offset_f
                                        else:
                                            w_eff = T.Cast(accum, w_f2[i, e])
                                        val_out = w_eff * x_hat
                                    else:
                                        val_out = x_hat
                                else:
                                    if COMP_IS_F32:
                                        x_hat_c = x_hat
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                    if HAS_WEIGHT:
                                        if COMP_IS_F32:
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, w_f2[i, e]) + offset_f
                                            else:
                                                w_eff_c = T.Cast(accum, w_f2[i, e])
                                            val_out = w_eff_c * x_hat_c
                                        else:
                                            w_base_c = T.Cast(accum, T.Cast(comp_ts, w_f2[i, e]))
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                            else:
                                                w_eff_c = w_base_c
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(out_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, 2 * BV : 3 * BV, :])

                        if HAS_T3:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f3[i, e]) * inv_rms
                                if FP32_SCALE:
                                    if HAS_WEIGHT:
                                        if HAS_OFFSET:
                                            w_eff = T.Cast(accum, w_f3[i, e]) + offset_f
                                        else:
                                            w_eff = T.Cast(accum, w_f3[i, e])
                                        val_out = w_eff * x_hat
                                    else:
                                        val_out = x_hat
                                else:
                                    if COMP_IS_F32:
                                        x_hat_c = x_hat
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                    if HAS_WEIGHT:
                                        if COMP_IS_F32:
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, w_f3[i, e]) + offset_f
                                            else:
                                                w_eff_c = T.Cast(accum, w_f3[i, e])
                                            val_out = w_eff_c * x_hat_c
                                        else:
                                            w_base_c = T.Cast(accum, T.Cast(comp_ts, w_f3[i, e]))
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                            else:
                                                w_eff_c = w_base_c
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(out_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, 3 * BV : 4 * BV, :])

        return rms_norm_fwd_vec_reg

    if VEC >= 2:
        W_NG = NG if HAS_WEIGHT else 1
        W_GV = GV if HAS_WEIGHT else 1
        W_VEC = VEC if HAS_WEIGHT else 1

        @T.prim_func
        def rms_norm_fwd_vec_stream(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((W_NG, W_GV, W_VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), out_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                x_f = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_WEIGHT:
                    w_f = T.alloc_fragment((BV, VEC), w_ts)
                else:
                    _w_ref = T.alloc_local((1,), w_ts)
                    _w_ref[0] = Weight[0, 0, 0]
                out_f = T.alloc_fragment((BV, VEC), out_ts)
                sq_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                inv_rms = T.alloc_var(accum)
                offset_c = T.alloc_var(accum)

                if not SAVE_RSTD:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0

                if (not FP32_SCALE) and HAS_OFFSET and (not COMP_IS_F32):
                    offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
                else:
                    offset_c = offset_f

                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        T.fill(sq_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            for i, e in T.Parallel(BV, VEC):
                                if EXACT_GV:
                                    xv = T.Cast(accum, x_f[i, e])
                                else:
                                    xv = T.if_then_else((v0 + i) < GV, T.Cast(accum, x_f[i, e]), 0.0)
                                sq_f[i, e] = sq_f[i, e] + xv * xv

                        T.reduce_sum(sq_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                        if SAVE_RSTD:
                            if tid == 0:
                                Rstd[safe_r_v, g] = inv_rms

                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            if HAS_WEIGHT:
                                T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f[i, e]) * inv_rms
                                if FP32_SCALE:
                                    if HAS_WEIGHT:
                                        if HAS_OFFSET:
                                            w_eff = T.Cast(accum, w_f[i, e]) + offset_f
                                        else:
                                            w_eff = T.Cast(accum, w_f[i, e])
                                        val_out = w_eff * x_hat
                                    else:
                                        val_out = x_hat
                                else:
                                    if COMP_IS_F32:
                                        x_hat_c = x_hat
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                    if HAS_WEIGHT:
                                        if COMP_IS_F32:
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, w_f[i, e]) + offset_f
                                            else:
                                                w_eff_c = T.Cast(accum, w_f[i, e])
                                            val_out = w_eff_c * x_hat_c
                                        else:
                                            w_base_c = T.Cast(accum, T.Cast(comp_ts, w_f[i, e]))
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                            else:
                                                w_eff_c = w_base_c
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(out_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, v0 : v0 + BV, :])

        return rms_norm_fwd_vec_stream

    W_NG = NG if HAS_WEIGHT else 1
    W_G = G if HAS_WEIGHT else 1

    @T.prim_func
    def rms_norm_fwd_gen(
        X: T.Tensor((N, NG, G), x_ts),
        Weight: T.Tensor((W_NG, W_G), w_ts),
        Out: T.Tensor((N, NG, G), out_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
    ):
        with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
            tid = T.get_thread_binding(0)

            sq_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)
            if not HAS_WEIGHT:
                _w_ref = T.alloc_local((1,), w_ts)
                _w_ref[0] = Weight[0, 0]

            r_v = T.alloc_var("int32")
            safe_r_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            inv_rms = T.alloc_var(accum)
            offset_c = T.alloc_var(accum)

            if not SAVE_RSTD:
                if (bx == 0) & (g == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0

            if (not FP32_SCALE) and HAS_OFFSET and (not COMP_IS_F32):
                offset_c = T.Cast(accum, T.Cast(comp_ts, offset_f))
            else:
                offset_c = offset_f

            for r_off in T.serial(RPC):
                r_v = bx * RPC + r_off
                do_row_v = T.if_then_else(r_v < N, 1, 0)
                safe_r_v = T.min(r_v, N - 1)

                for _do in T.serial(do_row_v):
                    T.fill(sq_f, 0.0)
                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            safe_c = T.min(col, G - 1)
                            xv = T.if_then_else(col < G, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                            sq_f[i] = sq_f[i] + xv * xv

                    T.reduce_sum(sq_f, cta_sum_f, dim=0, clear=True)
                    inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                    if SAVE_RSTD:
                        if tid == 0:
                            Rstd[safe_r_v, g] = inv_rms

                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            if col < G:
                                x_hat = T.Cast(accum, X[safe_r_v, g, col]) * inv_rms
                                if FP32_SCALE:
                                    if HAS_WEIGHT:
                                        if HAS_OFFSET:
                                            w_eff = T.Cast(accum, Weight[g, col]) + offset_f
                                        else:
                                            w_eff = T.Cast(accum, Weight[g, col])
                                        val_out = w_eff * x_hat
                                    else:
                                        val_out = x_hat
                                else:
                                    if COMP_IS_F32:
                                        x_hat_c = x_hat
                                    else:
                                        x_hat_c = T.Cast(accum, T.Cast(comp_ts, x_hat))
                                    if HAS_WEIGHT:
                                        if COMP_IS_F32:
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, Weight[g, col]) + offset_f
                                            else:
                                                w_eff_c = T.Cast(accum, Weight[g, col])
                                            val_out = w_eff_c * x_hat_c
                                        else:
                                            w_base_c = T.Cast(accum, T.Cast(comp_ts, Weight[g, col]))
                                            if HAS_OFFSET:
                                                w_eff_c = T.Cast(accum, T.Cast(comp_ts, w_base_c + offset_c))
                                            else:
                                                w_eff_c = w_base_c
                                            val_out = T.Cast(accum, T.Cast(comp_ts, w_eff_c * x_hat_c))
                                    else:
                                        val_out = x_hat_c
                                if OUT_IS_F32:
                                    Out[safe_r_v, g, col] = val_out
                                else:
                                    Out[safe_r_v, g, col] = T.Cast(out_ts, val_out)

    return rms_norm_fwd_gen


def make_rms_norm_bwd_dx_dw_prim_func(
    *,
    dim: int,
    group_size: int,
    has_weight: bool,
    scale_offset: float,
    x_dtype,
    w_dtype,
    dy_dtype,
    threads: int | None = None,
):
    """Build Stage-1 true-LDG128 ``RMSNorm`` backward ``@T.prim_func`` (``DX`` + ``DWPartials``).

    When ``has_weight=True``, launches a persistent grid ``(PB, NG)`` with dynamic
    ``N`` and ``PB``: loads ``Weight`` once per CTA via ``LDG.E.128``, reads ``X``
    and ``DY`` once per row via back-to-back ``LDG.E.128``, writes ``DX`` via
    ``STG.E.128``, accumulates FP32 ``dW`` in registers, and flushes
    ``DWPartials[PB, NG, GV, VEC]`` once in the epilogue with zero global atomics.

    When ``has_weight=False``, launches a direct multi-row ``(ceildiv(N, RPC), NG)``
    grid writing only ``DX`` (single kernel launch, no Stage-2 reducer).
    """
    x_ts = _dtype_str(x_dtype)
    w_ts = _dtype_str(w_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    D = int(dim)
    G = int(group_size)
    NG = D // G
    HAS_WEIGHT = bool(has_weight)
    HAS_OFFSET = float(scale_offset) != 0.0
    offset_f = float(scale_offset)
    G_f = float(G)

    VEC, auto_threads, auto_tiles = _resolve_rms_tiling(G, x_dtype=x_dtype, is_bwd=True)
    GV = G // VEC
    if threads is not None and int(threads) >= 32:
        BV = int(threads)
        NUM_TILES = ((GV if VEC >= 2 else G) + BV - 1) // BV
    else:
        BV = auto_threads
        NUM_TILES = auto_tiles

    RPC = _FWD_ROWS_PER_CTA
    EXACT_GV = ((GV % BV) == 0) if VEC >= 2 else ((G % BV) == 0)
    X_IS_F32 = x_ts == accum

    N = tilelang_dynamic("N", "int32")

    if VEC >= 2 and NUM_TILES <= _MAX_REG_TILES:
        HAS_T1 = NUM_TILES >= 2
        HAS_T2 = NUM_TILES >= 3
        HAS_T3 = NUM_TILES >= 4
        MASK_T0 = (NUM_TILES == 1) and (not EXACT_GV)
        MASK_T1 = (NUM_TILES == 2) and (not EXACT_GV)
        MASK_T2 = (NUM_TILES == 3) and (not EXACT_GV)
        MASK_T3 = (NUM_TILES == 4) and (not EXACT_GV)

        if not HAS_WEIGHT:

            @T.prim_func
            def rms_norm_bwd_dx_only_vec(
                X: T.Tensor((N, NG, GV, VEC), x_ts),
                Weight: T.Tensor((1, 1, 1), w_ts),
                DY: T.Tensor((N, NG, GV, VEC), dy_ts),
                Rstd: T.Tensor((N, NG), accum),
                DX: T.Tensor((N, NG, GV, VEC), x_ts),
                DWPartials: T.Tensor((1, 1, 1, 1), accum),
            ):
                with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                    tid = T.get_thread_binding(0)

                    x_f0 = T.alloc_fragment((BV, VEC), x_ts)
                    dy_f0 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T1:
                        x_f1 = T.alloc_fragment((BV, VEC), x_ts)
                        dy_f1 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T2:
                        x_f2 = T.alloc_fragment((BV, VEC), x_ts)
                        dy_f2 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T3:
                        x_f3 = T.alloc_fragment((BV, VEC), x_ts)
                        dy_f3 = T.alloc_fragment((BV, VEC), dy_ts)

                    dx_f = T.alloc_fragment((BV, VEC), x_ts)
                    dot_f = T.alloc_fragment((BV, VEC), accum)
                    row_red_f = T.alloc_fragment((BV,), accum)
                    cta_sum_f = T.alloc_fragment((1,), accum)
                    _w_ref = T.alloc_local((1,), w_ts)

                    r_v = T.alloc_var("int32")
                    safe_r_v = T.alloc_var("int32")
                    do_row_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)

                    _w_ref[0] = Weight[0, 0, 0]
                    if (bx == 0) & (g == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0

                    for r_off in T.serial(RPC):
                        r_v = bx * RPC + r_off
                        do_row_v = T.if_then_else(r_v < N, 1, 0)
                        safe_r_v = T.min(r_v, N - 1)

                        for _do in T.serial(do_row_v):
                            rstd_v = Rstd[safe_r_v, g]
                            T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                            T.copy(DY[safe_r_v, g, 0:BV, :], dy_f0)
                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                                T.copy(DY[safe_r_v, g, BV : 2 * BV, :], dy_f1)
                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                                T.copy(DY[safe_r_v, g, 2 * BV : 3 * BV, :], dy_f2)
                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)
                                T.copy(DY[safe_r_v, g, 3 * BV : 4 * BV, :], dy_f3)

                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    in_b = i < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f0[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f0[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f0[i, e])
                                    dyv = T.Cast(accum, dy_f0[i, e])
                                dot_f[i, e] = dyv * (xv * rstd_v)

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        in_b = (BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f1[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f1[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f1[i, e])
                                        dyv = T.Cast(accum, dy_f1[i, e])
                                    dot_f[i, e] = dot_f[i, e] + dyv * (xv * rstd_v)

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        in_b = (2 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f2[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f2[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f2[i, e])
                                        dyv = T.Cast(accum, dy_f2[i, e])
                                    dot_f[i, e] = dot_f[i, e] + dyv * (xv * rstd_v)

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        in_b = (3 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f3[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f3[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f3[i, e])
                                        dyv = T.Cast(accum, dy_f3[i, e])
                                    dot_f[i, e] = dot_f[i, e] + dyv * (xv * rstd_v)

                            T.reduce_sum(dot_f, row_red_f, dim=1, clear=True)
                            T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                            c1_v = cta_sum_f[0] / G_f

                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f0[i, e]) * rstd_v
                                dx_v = rstd_v * (T.Cast(accum, dy_f0[i, e]) - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, 0:BV, :])

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    x_hat = T.Cast(accum, x_f1[i, e]) * rstd_v
                                    dx_v = rstd_v * (T.Cast(accum, dy_f1[i, e]) - x_hat * c1_v)
                                    if X_IS_F32:
                                        dx_f[i, e] = dx_v
                                    else:
                                        dx_f[i, e] = T.Cast(x_ts, dx_v)
                                T.copy(dx_f, DX[safe_r_v, g, BV : 2 * BV, :])

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    x_hat = T.Cast(accum, x_f2[i, e]) * rstd_v
                                    dx_v = rstd_v * (T.Cast(accum, dy_f2[i, e]) - x_hat * c1_v)
                                    if X_IS_F32:
                                        dx_f[i, e] = dx_v
                                    else:
                                        dx_f[i, e] = T.Cast(x_ts, dx_v)
                                T.copy(dx_f, DX[safe_r_v, g, 2 * BV : 3 * BV, :])

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    x_hat = T.Cast(accum, x_f3[i, e]) * rstd_v
                                    dx_v = rstd_v * (T.Cast(accum, dy_f3[i, e]) - x_hat * c1_v)
                                    if X_IS_F32:
                                        dx_f[i, e] = dx_v
                                    else:
                                        dx_f[i, e] = T.Cast(x_ts, dx_v)
                                T.copy(dx_f, DX[safe_r_v, g, 3 * BV : 4 * BV, :])

            return rms_norm_bwd_dx_only_vec

        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def rms_norm_bwd_dx_dw_vec_reg(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=BV) as (bx, g):
                w_f0 = T.alloc_fragment((BV, VEC), w_ts)
                dw_f0 = T.alloc_fragment((BV, VEC), accum)
                x_f0 = T.alloc_fragment((BV, VEC), x_ts)
                dy_f0 = T.alloc_fragment((BV, VEC), dy_ts)
                if HAS_T1:
                    w_f1 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f1 = T.alloc_fragment((BV, VEC), accum)
                    x_f1 = T.alloc_fragment((BV, VEC), x_ts)
                    dy_f1 = T.alloc_fragment((BV, VEC), dy_ts)
                if HAS_T2:
                    w_f2 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f2 = T.alloc_fragment((BV, VEC), accum)
                    x_f2 = T.alloc_fragment((BV, VEC), x_ts)
                    dy_f2 = T.alloc_fragment((BV, VEC), dy_ts)
                if HAS_T3:
                    w_f3 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f3 = T.alloc_fragment((BV, VEC), accum)
                    x_f3 = T.alloc_fragment((BV, VEC), x_ts)
                    dy_f3 = T.alloc_fragment((BV, VEC), dy_ts)

                dx_f = T.alloc_fragment((BV, VEC), x_ts)
                dot_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)

                # Preload Weight once per CTA and zero FP32 dW register accumulators.
                T.copy(Weight[g, 0:BV, :], w_f0)
                T.fill(dw_f0, 0.0)
                if HAS_T1:
                    T.copy(Weight[g, BV : 2 * BV, :], w_f1)
                    T.fill(dw_f1, 0.0)
                if HAS_T2:
                    T.copy(Weight[g, 2 * BV : 3 * BV, :], w_f2)
                    T.fill(dw_f2, 0.0)
                if HAS_T3:
                    T.copy(Weight[g, 3 * BV : 4 * BV, :], w_f3)
                    T.fill(dw_f3, 0.0)

                max_iters = T.ceildiv(N, PB)
                for step in T.serial(max_iters):
                    r_v = bx + step * PB
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        rstd_v = Rstd[safe_r_v, g]
                        T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                        T.copy(DY[safe_r_v, g, 0:BV, :], dy_f0)
                        if HAS_T1:
                            T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                            T.copy(DY[safe_r_v, g, BV : 2 * BV, :], dy_f1)
                        if HAS_T2:
                            T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                            T.copy(DY[safe_r_v, g, 2 * BV : 3 * BV, :], dy_f2)
                        if HAS_T3:
                            T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)
                            T.copy(DY[safe_r_v, g, 3 * BV : 4 * BV, :], dy_f3)

                        for i, e in T.Parallel(BV, VEC):
                            if MASK_T0:
                                in_b = i < GV
                                xv = T.if_then_else(in_b, T.Cast(accum, x_f0[i, e]), 0.0)
                                dyv = T.if_then_else(in_b, T.Cast(accum, dy_f0[i, e]), 0.0)
                                wv_raw = T.if_then_else(in_b, T.Cast(accum, w_f0[i, e]), 0.0)
                            else:
                                xv = T.Cast(accum, x_f0[i, e])
                                dyv = T.Cast(accum, dy_f0[i, e])
                                wv_raw = T.Cast(accum, w_f0[i, e])
                            x_hat = xv * rstd_v
                            if HAS_OFFSET:
                                wv = wv_raw + offset_f
                            else:
                                wv = wv_raw
                            dw_f0[i, e] = dw_f0[i, e] + dyv * x_hat
                            dot_f[i, e] = (dyv * wv) * x_hat

                        if HAS_T1:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T1:
                                    in_b = (BV + i) < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f1[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f1[i, e]), 0.0)
                                    wv_raw = T.if_then_else(in_b, T.Cast(accum, w_f1[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f1[i, e])
                                    dyv = T.Cast(accum, dy_f1[i, e])
                                    wv_raw = T.Cast(accum, w_f1[i, e])
                                x_hat = xv * rstd_v
                                if HAS_OFFSET:
                                    wv = wv_raw + offset_f
                                else:
                                    wv = wv_raw
                                dw_f1[i, e] = dw_f1[i, e] + dyv * x_hat
                                dot_f[i, e] = dot_f[i, e] + (dyv * wv) * x_hat

                        if HAS_T2:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T2:
                                    in_b = (2 * BV + i) < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f2[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f2[i, e]), 0.0)
                                    wv_raw = T.if_then_else(in_b, T.Cast(accum, w_f2[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f2[i, e])
                                    dyv = T.Cast(accum, dy_f2[i, e])
                                    wv_raw = T.Cast(accum, w_f2[i, e])
                                x_hat = xv * rstd_v
                                if HAS_OFFSET:
                                    wv = wv_raw + offset_f
                                else:
                                    wv = wv_raw
                                dw_f2[i, e] = dw_f2[i, e] + dyv * x_hat
                                dot_f[i, e] = dot_f[i, e] + (dyv * wv) * x_hat

                        if HAS_T3:
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T3:
                                    in_b = (3 * BV + i) < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f3[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f3[i, e]), 0.0)
                                    wv_raw = T.if_then_else(in_b, T.Cast(accum, w_f3[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f3[i, e])
                                    dyv = T.Cast(accum, dy_f3[i, e])
                                    wv_raw = T.Cast(accum, w_f3[i, e])
                                x_hat = xv * rstd_v
                                if HAS_OFFSET:
                                    wv = wv_raw + offset_f
                                else:
                                    wv = wv_raw
                                dw_f3[i, e] = dw_f3[i, e] + dyv * x_hat
                                dot_f[i, e] = dot_f[i, e] + (dyv * wv) * x_hat

                        T.reduce_sum(dot_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        c1_v = cta_sum_f[0] / G_f

                        for i, e in T.Parallel(BV, VEC):
                            x_hat = T.Cast(accum, x_f0[i, e]) * rstd_v
                            dyv = T.Cast(accum, dy_f0[i, e])
                            if HAS_OFFSET:
                                wv = T.Cast(accum, w_f0[i, e]) + offset_f
                            else:
                                wv = T.Cast(accum, w_f0[i, e])
                            dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                            if X_IS_F32:
                                dx_f[i, e] = dx_v
                            else:
                                dx_f[i, e] = T.Cast(x_ts, dx_v)
                        T.copy(dx_f, DX[safe_r_v, g, 0:BV, :])

                        if HAS_T1:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f1[i, e]) * rstd_v
                                dyv = T.Cast(accum, dy_f1[i, e])
                                if HAS_OFFSET:
                                    wv = T.Cast(accum, w_f1[i, e]) + offset_f
                                else:
                                    wv = T.Cast(accum, w_f1[i, e])
                                dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, BV : 2 * BV, :])

                        if HAS_T2:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f2[i, e]) * rstd_v
                                dyv = T.Cast(accum, dy_f2[i, e])
                                if HAS_OFFSET:
                                    wv = T.Cast(accum, w_f2[i, e]) + offset_f
                                else:
                                    wv = T.Cast(accum, w_f2[i, e])
                                dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, 2 * BV : 3 * BV, :])

                        if HAS_T3:
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f3[i, e]) * rstd_v
                                dyv = T.Cast(accum, dy_f3[i, e])
                                if HAS_OFFSET:
                                    wv = T.Cast(accum, w_f3[i, e]) + offset_f
                                else:
                                    wv = T.Cast(accum, w_f3[i, e])
                                dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, 3 * BV : 4 * BV, :])

                # Flush per-CTA FP32 weight-gradient partials once (STG.E.128, zero atomics).
                T.copy(dw_f0, DWPartials[bx, g, 0:BV, :])
                if HAS_T1:
                    T.copy(dw_f1, DWPartials[bx, g, BV : 2 * BV, :])
                if HAS_T2:
                    T.copy(dw_f2, DWPartials[bx, g, 2 * BV : 3 * BV, :])
                if HAS_T3:
                    T.copy(dw_f3, DWPartials[bx, g, 3 * BV : 4 * BV, :])

        return rms_norm_bwd_dx_dw_vec_reg

    if VEC >= 2:
        if not HAS_WEIGHT:

            @T.prim_func
            def rms_norm_bwd_dx_only_vec_stream(
                X: T.Tensor((N, NG, GV, VEC), x_ts),
                Weight: T.Tensor((1, 1, 1), w_ts),
                DY: T.Tensor((N, NG, GV, VEC), dy_ts),
                Rstd: T.Tensor((N, NG), accum),
                DX: T.Tensor((N, NG, GV, VEC), x_ts),
                DWPartials: T.Tensor((1, 1, 1, 1), accum),
            ):
                with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                    tid = T.get_thread_binding(0)

                    x_f = T.alloc_fragment((BV, VEC), x_ts)
                    dy_f = T.alloc_fragment((BV, VEC), dy_ts)
                    dx_f = T.alloc_fragment((BV, VEC), x_ts)
                    dot_f = T.alloc_fragment((BV, VEC), accum)
                    row_red_f = T.alloc_fragment((BV,), accum)
                    cta_sum_f = T.alloc_fragment((1,), accum)
                    _w_ref = T.alloc_local((1,), w_ts)

                    r_v = T.alloc_var("int32")
                    safe_r_v = T.alloc_var("int32")
                    do_row_v = T.alloc_var("int32")
                    rstd_v = T.alloc_var(accum)
                    c1_v = T.alloc_var(accum)

                    _w_ref[0] = Weight[0, 0, 0]
                    if (bx == 0) & (g == 0) & (tid == 0):
                        DWPartials[0, 0, 0, 0] = 0.0

                    for r_off in T.serial(RPC):
                        r_v = bx * RPC + r_off
                        do_row_v = T.if_then_else(r_v < N, 1, 0)
                        safe_r_v = T.min(r_v, N - 1)

                        for _do in T.serial(do_row_v):
                            rstd_v = Rstd[safe_r_v, g]
                            T.fill(dot_f, 0.0)
                            for ht in T.serial(NUM_TILES):
                                v0 = ht * BV
                                T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                                T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                                for i, e in T.Parallel(BV, VEC):
                                    in_b = (v0 + i) < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f[i, e]), 0.0)
                                    dot_f[i, e] = dot_f[i, e] + dyv * (xv * rstd_v)

                            T.reduce_sum(dot_f, row_red_f, dim=1, clear=True)
                            T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                            c1_v = cta_sum_f[0] / G_f

                            for ht in T.serial(NUM_TILES):
                                v0 = ht * BV
                                T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                                T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                                for i, e in T.Parallel(BV, VEC):
                                    x_hat = T.Cast(accum, x_f[i, e]) * rstd_v
                                    dx_v = rstd_v * (T.Cast(accum, dy_f[i, e]) - x_hat * c1_v)
                                    if X_IS_F32:
                                        dx_f[i, e] = dx_v
                                    else:
                                        dx_f[i, e] = T.Cast(x_ts, dx_v)
                                T.copy(dx_f, DX[safe_r_v, g, v0 : v0 + BV, :])

            return rms_norm_bwd_dx_only_vec_stream

        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def rms_norm_bwd_dx_dw_vec_stream(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=BV) as (bx, g):
                x_f = T.alloc_fragment((BV, VEC), x_ts)
                w_f = T.alloc_fragment((BV, VEC), w_ts)
                dy_f = T.alloc_fragment((BV, VEC), dy_ts)
                dx_f = T.alloc_fragment((BV, VEC), x_ts)
                dot_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)
                dw_sh = T.alloc_shared((GV, VEC), accum)
                dw_tmp = T.alloc_fragment((BV, VEC), accum)

                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    for i, e in T.Parallel(BV, VEC):
                        if (v0 + i) < GV:
                            dw_sh[v0 + i, e] = 0.0
                T.sync_threads()

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)

                max_iters = T.ceildiv(N, PB)
                for step in T.serial(max_iters):
                    r_v = bx + step * PB
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        rstd_v = Rstd[safe_r_v, g]
                        T.fill(dot_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                            T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            for i, e in T.Parallel(BV, VEC):
                                in_b = (v0 + i) < GV
                                xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                                dyv = T.if_then_else(in_b, T.Cast(accum, dy_f[i, e]), 0.0)
                                wv_raw = T.if_then_else(in_b, T.Cast(accum, w_f[i, e]), 0.0)
                                x_hat = xv * rstd_v
                                if HAS_OFFSET:
                                    wv = wv_raw + offset_f
                                else:
                                    wv = wv_raw
                                if in_b:
                                    dw_sh[v0 + i, e] = dw_sh[v0 + i, e] + dyv * x_hat
                                dot_f[i, e] = dot_f[i, e] + (dyv * wv) * x_hat

                        T.reduce_sum(dot_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        c1_v = cta_sum_f[0] / G_f

                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                            T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            for i, e in T.Parallel(BV, VEC):
                                x_hat = T.Cast(accum, x_f[i, e]) * rstd_v
                                dyv = T.Cast(accum, dy_f[i, e])
                                if HAS_OFFSET:
                                    wv = T.Cast(accum, w_f[i, e]) + offset_f
                                else:
                                    wv = T.Cast(accum, w_f[i, e])
                                dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, v0 : v0 + BV, :])

                T.sync_threads()
                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    for i, e in T.Parallel(BV, VEC):
                        safe_i = T.min(v0 + i, GV - 1)
                        dw_tmp[i, e] = dw_sh[safe_i, e]
                    T.copy(dw_tmp, DWPartials[bx, g, v0 : v0 + BV, :])

        return rms_norm_bwd_dx_dw_vec_stream

    if not HAS_WEIGHT:

        @T.prim_func
        def rms_norm_bwd_dx_only_gen(
            X: T.Tensor((N, NG, G), x_ts),
            Weight: T.Tensor((1, 1), w_ts),
            DY: T.Tensor((N, NG, G), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            DX: T.Tensor((N, NG, G), x_ts),
            DWPartials: T.Tensor((1, 1, 1), accum),
        ):
            with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                dot_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)
                _w_ref = T.alloc_local((1,), w_ts)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)

                _w_ref[0] = Weight[0, 0]
                if (bx == 0) & (g == 0) & (tid == 0):
                    DWPartials[0, 0, 0] = 0.0

                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        rstd_v = Rstd[safe_r_v, g]
                        T.fill(dot_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            c0 = ht * BV
                            for i in T.Parallel(BV):
                                col = c0 + i
                                safe_c = T.min(col, G - 1)
                                in_b = col < G
                                xv = T.if_then_else(in_b, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                                dyv = T.if_then_else(in_b, T.Cast(accum, DY[safe_r_v, g, safe_c]), 0.0)
                                dot_f[i] = dot_f[i] + dyv * (xv * rstd_v)

                        T.reduce_sum(dot_f, cta_sum_f, dim=0, clear=True)
                        c1_v = cta_sum_f[0] / G_f

                        for ht in T.serial(NUM_TILES):
                            c0 = ht * BV
                            for i in T.Parallel(BV):
                                col = c0 + i
                                if col < G:
                                    x_hat = T.Cast(accum, X[safe_r_v, g, col]) * rstd_v
                                    dx_v = rstd_v * (T.Cast(accum, DY[safe_r_v, g, col]) - x_hat * c1_v)
                                    if X_IS_F32:
                                        DX[safe_r_v, g, col] = dx_v
                                    else:
                                        DX[safe_r_v, g, col] = T.Cast(x_ts, dx_v)

        return rms_norm_bwd_dx_only_gen

    PB = tilelang_dynamic("PB", "int32")

    @T.prim_func
    def rms_norm_bwd_dx_dw_gen(
        X: T.Tensor((N, NG, G), x_ts),
        Weight: T.Tensor((NG, G), w_ts),
        DY: T.Tensor((N, NG, G), dy_ts),
        Rstd: T.Tensor((N, NG), accum),
        DX: T.Tensor((N, NG, G), x_ts),
        DWPartials: T.Tensor((PB, NG, G), accum),
    ):
        with T.Kernel(PB, NG, threads=BV) as (bx, g):
            dot_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)
            dw_sh = T.alloc_shared((G,), accum)

            for ht in T.serial(NUM_TILES):
                c0 = ht * BV
                for i in T.Parallel(BV):
                    if (c0 + i) < G:
                        dw_sh[c0 + i] = 0.0
            T.sync_threads()

            r_v = T.alloc_var("int32")
            safe_r_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            rstd_v = T.alloc_var(accum)
            c1_v = T.alloc_var(accum)

            max_iters = T.ceildiv(N, PB)
            for step in T.serial(max_iters):
                r_v = bx + step * PB
                do_row_v = T.if_then_else(r_v < N, 1, 0)
                safe_r_v = T.min(r_v, N - 1)

                for _do in T.serial(do_row_v):
                    rstd_v = Rstd[safe_r_v, g]
                    T.fill(dot_f, 0.0)
                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            safe_c = T.min(col, G - 1)
                            in_b = col < G
                            xv = T.if_then_else(in_b, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                            dyv = T.if_then_else(in_b, T.Cast(accum, DY[safe_r_v, g, safe_c]), 0.0)
                            wv_raw = T.if_then_else(in_b, T.Cast(accum, Weight[g, safe_c]), 0.0)
                            x_hat = xv * rstd_v
                            if HAS_OFFSET:
                                wv = wv_raw + offset_f
                            else:
                                wv = wv_raw
                            if in_b:
                                dw_sh[col] = dw_sh[col] + dyv * x_hat
                            dot_f[i] = dot_f[i] + (dyv * wv) * x_hat

                    T.reduce_sum(dot_f, cta_sum_f, dim=0, clear=True)
                    c1_v = cta_sum_f[0] / G_f

                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            if col < G:
                                x_hat = T.Cast(accum, X[safe_r_v, g, col]) * rstd_v
                                dyv = T.Cast(accum, DY[safe_r_v, g, col])
                                if HAS_OFFSET:
                                    wv = T.Cast(accum, Weight[g, col]) + offset_f
                                else:
                                    wv = T.Cast(accum, Weight[g, col])
                                dx_v = rstd_v * (dyv * wv - x_hat * c1_v)
                                if X_IS_F32:
                                    DX[safe_r_v, g, col] = dx_v
                                else:
                                    DX[safe_r_v, g, col] = T.Cast(x_ts, dx_v)

            T.sync_threads()
            for ht in T.serial(NUM_TILES):
                c0 = ht * BV
                for i in T.Parallel(BV):
                    col = c0 + i
                    if col < G:
                        DWPartials[bx, g, col] = dw_sh[col]

    return rms_norm_bwd_dx_dw_gen


def make_dw_reduce_prim_func(
    *,
    dim: int,
    w_dtype,
):
    """Build coalesced 2D-tiled Stage-2 FP32 weight-gradient reducer ``@T.prim_func``.

    Reduces ``DWPartials[PB, D] -> DW[D]`` in FP32 and casts once to ``w_dtype``.
    When ``D % 4 == 0``, uses a 2D ``(BP, BD)`` ``T.copy`` ``LDG.E.128`` kernel
    that saturates all 148 B300 SMs from L2 cache in <15 us.
    ``PB`` is dynamic so one compiled cubin serves all batch sizes.

    Buffer contract (``out_idx=None``):
        Input (0): ``DWPartials [PB, D]`` (``float32``)
        Output (1): ``DW [D]`` (``w_dtype``)
    """
    w_ts = _dtype_str(w_dtype)
    accum = "float32"
    D = int(dim)
    W_IS_F32 = w_ts == accum
    PB = tilelang_dynamic("PB", "int32")

    if (D % 4) == 0:
        BD = 16 if D <= 4096 else 32
        BP = 32 if BD == 16 else 16
        THREADS = 128
        EXACT_D = (D % BD) == 0

        @T.prim_func
        def dw_reduce_vec(
            DWPartials: T.Tensor((PB, D), accum),
            DW: T.Tensor((D,), w_ts),
        ):
            with T.Kernel(T.ceildiv(D, BD), threads=THREADS) as bx:
                tid = T.get_thread_binding(0)
                tile_f = T.alloc_fragment((BP, BD), accum)
                acc_f = T.alloc_fragment((BP, BD), accum)
                col_f = T.alloc_fragment((BD,), accum)
                col_sh = T.alloc_shared((BD,), accum)

                d0 = bx * BD
                T.fill(acc_f, 0.0)
                n_steps = T.ceildiv(PB, BP)
                for ps in T.serial(n_steps):
                    p0 = ps * BP
                    T.copy(DWPartials[p0 : p0 + BP, d0 : d0 + BD], tile_f)
                    for r, c in T.Parallel(BP, BD):
                        if EXACT_D:
                            in_b = (p0 + r) < PB
                        else:
                            in_b = ((p0 + r) < PB) & ((d0 + c) < D)
                        acc_f[r, c] = acc_f[r, c] + T.if_then_else(in_b, tile_f[r, c], 0.0)

                T.reduce_sum(acc_f, col_f, dim=0, clear=True)
                for c in T.Parallel(BD):
                    col_sh[c] = col_f[c]
                T.sync_threads()

                if tid < BD:
                    col = d0 + tid
                    if col < D:
                        if W_IS_F32:
                            DW[col] = col_sh[tid]
                        else:
                            DW[col] = T.Cast(w_ts, col_sh[tid])

        return dw_reduce_vec

    BLOCK_D = 64 if D >= 64 else 32

    @T.prim_func
    def dw_reduce_gen(
        DWPartials: T.Tensor((PB, D), accum),
        DW: T.Tensor((D,), w_ts),
    ):
        with T.Kernel(T.ceildiv(D, BLOCK_D), threads=BLOCK_D) as bx:
            tid = T.get_thread_binding(0)
            col = bx * BLOCK_D + tid
            acc_v = T.alloc_var(accum)

            if col < D:
                acc_v = 0.0
                for pb_i in T.serial(PB):
                    acc_v = acc_v + DWPartials[pb_i, col]
                if W_IS_F32:
                    DW[col] = acc_v
                else:
                    DW[col] = T.Cast(w_ts, acc_v)

    return dw_reduce_gen


def make_rms_norm_gated_fwd_prim_func(
    *,
    dim: int,
    n_groups: int,
    has_gate: bool,
    eps: float,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    save_stats: bool,
    threads: int | None = None,
):
    """Build true-LDG128 multi-row grouped ``RMSNormGated`` forward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2``):
            Inputs:
                ``X [N, NG, GV, VEC]``,
                ``Gate [GATE_N, GATE_NG, GATE_GV, GATE_VEC]`` (``(1, 1, 1, 1)`` dummy if ``not has_gate``),
                ``Weight [NG, GV, VEC]``.
            Outputs:
                ``Out [N, NG, GV, VEC]``,
                ``Rstd [RSTD_N, RSTD_G]``,
                ``Mean [MEAN_N, MEAN_G]``.
        General scalar path (``VEC == 1``):
            Inputs: ``X [N, NG, G]``, ``Gate [GATE_N, GATE_NG, GATE_G]``, ``Weight [NG, G]``.
            Outputs: ``Out [N, NG, G]``, ``Rstd [RSTD_N, RSTD_G]``, ``Mean [MEAN_N, MEAN_G]``.
    """
    x_ts = _dtype_str(x_dtype)
    g_ts = _dtype_str(gate_dtype)
    w_ts = _dtype_str(w_dtype)
    accum = "float32"

    D = int(dim)
    NG = int(n_groups)
    G = D // NG
    HAS_GATE = bool(has_gate)
    USE_SILU = activation == "silu"
    NORM_BEFORE_GATE = bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    GATE_BEFORE_NORM = HAS_GATE and (not NORM_BEFORE_GATE)
    GATE_AFTER_NORM = HAS_GATE and NORM_BEFORE_GATE
    SAVE_STATS = bool(save_stats)
    SAVE_MEAN = SAVE_STATS and (not RMS_NORM)

    eps_f = float(eps)
    G_f = float(G)

    VEC, auto_threads, auto_tiles = _resolve_rms_tiling(G, x_dtype=x_dtype, is_bwd=False)
    GV = G // VEC
    if threads is not None and int(threads) >= 32:
        BV = int(threads)
        NUM_TILES = ((GV if VEC >= 2 else G) + BV - 1) // BV
    else:
        BV = auto_threads
        NUM_TILES = auto_tiles

    RPC = _FWD_ROWS_PER_CTA
    EXACT_GV = ((GV % BV) == 0) if VEC >= 2 else ((G % BV) == 0)
    X_IS_F32 = x_ts == accum

    N = tilelang_dynamic("N", "int32")
    RSTD_N = N if SAVE_STATS else 1
    RSTD_G = NG if SAVE_STATS else 1
    MEAN_N = N if SAVE_MEAN else 1
    MEAN_G = NG if SAVE_MEAN else 1

    if VEC >= 2 and NUM_TILES <= _MAX_REG_TILES:
        GATE_N = N if HAS_GATE else 1
        GATE_NG = NG if HAS_GATE else 1
        GATE_GV = GV if HAS_GATE else 1
        GATE_VEC = VEC if HAS_GATE else 1
        HAS_T1 = NUM_TILES >= 2
        HAS_T2 = NUM_TILES >= 3
        HAS_T3 = NUM_TILES >= 4
        MASK_T0 = (NUM_TILES == 1) and (not EXACT_GV)
        MASK_T1 = (NUM_TILES == 2) and (not EXACT_GV)
        MASK_T2 = (NUM_TILES == 3) and (not EXACT_GV)
        MASK_T3 = (NUM_TILES == 4) and (not EXACT_GV)

        @T.prim_func
        def rms_norm_gated_fwd_vec_reg(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), x_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
            Mean: T.Tensor((MEAN_N, MEAN_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                w_f0 = T.alloc_fragment((BV, VEC), w_ts)
                if HAS_T1:
                    w_f1 = T.alloc_fragment((BV, VEC), w_ts)
                if HAS_T2:
                    w_f2 = T.alloc_fragment((BV, VEC), w_ts)
                if HAS_T3:
                    w_f3 = T.alloc_fragment((BV, VEC), w_ts)

                if GATE_BEFORE_NORM:
                    u_f0 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T1:
                        u_f1 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T2:
                        u_f2 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T3:
                        u_f3 = T.alloc_fragment((BV, VEC), accum)
                    x_tmp = T.alloc_fragment((BV, VEC), x_ts)
                    g_tmp = T.alloc_fragment((BV, VEC), g_ts)
                else:
                    x_f0 = T.alloc_fragment((BV, VEC), x_ts)
                    if HAS_T1:
                        x_f1 = T.alloc_fragment((BV, VEC), x_ts)
                    if HAS_T2:
                        x_f2 = T.alloc_fragment((BV, VEC), x_ts)
                    if HAS_T3:
                        x_f3 = T.alloc_fragment((BV, VEC), x_ts)
                    if GATE_AFTER_NORM:
                        g_tmp = T.alloc_fragment((BV, VEC), g_ts)
                    else:
                        _g_ref = T.alloc_local((1,), g_ts)
                        _g_ref[0] = Gate[0, 0, 0, 0]

                out_f = T.alloc_fragment((BV, VEC), x_ts)
                acc_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                mean_v = T.alloc_var(accum)
                inv_rms = T.alloc_var(accum)

                if not SAVE_STATS:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0
                if not SAVE_MEAN:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Mean[0, 0] = 0.0

                T.copy(Weight[g, 0:BV, :], w_f0)
                if HAS_T1:
                    T.copy(Weight[g, BV : 2 * BV, :], w_f1)
                if HAS_T2:
                    T.copy(Weight[g, 2 * BV : 3 * BV, :], w_f2)
                if HAS_T3:
                    T.copy(Weight[g, 3 * BV : 4 * BV, :], w_f3)

                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        if GATE_BEFORE_NORM:
                            T.copy(X[safe_r_v, g, 0:BV, :], x_tmp)
                            T.copy(Gate[safe_r_v, g, 0:BV, :], g_tmp)
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    in_b = i < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_tmp[i, e]), 0.0)
                                    gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_tmp[i, e])
                                    gv = T.Cast(accum, g_tmp[i, e])
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    uv = xv * (gv * sig)
                                else:
                                    uv = xv * sig
                                u_f0[i, e] = uv
                                if RMS_NORM:
                                    acc_f[i, e] = uv * uv
                                else:
                                    acc_f[i, e] = uv

                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_tmp)
                                T.copy(Gate[safe_r_v, g, BV : 2 * BV, :], g_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        in_b = (BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_tmp[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_tmp[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv = xv * (gv * sig)
                                    else:
                                        uv = xv * sig
                                    u_f1[i, e] = uv
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + uv * uv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + uv

                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_tmp)
                                T.copy(Gate[safe_r_v, g, 2 * BV : 3 * BV, :], g_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        in_b = (2 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_tmp[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_tmp[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv = xv * (gv * sig)
                                    else:
                                        uv = xv * sig
                                    u_f2[i, e] = uv
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + uv * uv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + uv

                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_tmp)
                                T.copy(Gate[safe_r_v, g, 3 * BV : 4 * BV, :], g_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        in_b = (3 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_tmp[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_tmp[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv = xv * (gv * sig)
                                    else:
                                        uv = xv * sig
                                    u_f3[i, e] = uv
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + uv * uv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + uv
                        else:
                            T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)

                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    xv = T.if_then_else(i < GV, T.Cast(accum, x_f0[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f0[i, e])
                                if RMS_NORM:
                                    acc_f[i, e] = xv * xv
                                else:
                                    acc_f[i, e] = xv

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        xv = T.if_then_else((BV + i) < GV, T.Cast(accum, x_f1[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f1[i, e])
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + xv * xv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + xv

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        xv = T.if_then_else((2 * BV + i) < GV, T.Cast(accum, x_f2[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f2[i, e])
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + xv * xv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + xv

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        xv = T.if_then_else((3 * BV + i) < GV, T.Cast(accum, x_f3[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f3[i, e])
                                    if RMS_NORM:
                                        acc_f[i, e] = acc_f[i, e] + xv * xv
                                    else:
                                        acc_f[i, e] = acc_f[i, e] + xv

                        T.reduce_sum(acc_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)

                        mean_v = 0.0
                        if not RMS_NORM:
                            mean_v = cta_sum_f[0] / G_f
                            for i, e in T.Parallel(BV, VEC):
                                if GATE_BEFORE_NORM:
                                    raw0 = u_f0[i, e]
                                else:
                                    raw0 = T.Cast(accum, x_f0[i, e])
                                if MASK_T0:
                                    diff = T.if_then_else(i < GV, raw0 - mean_v, 0.0)
                                else:
                                    diff = raw0 - mean_v
                                acc_f[i, e] = diff * diff

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    if GATE_BEFORE_NORM:
                                        raw1 = u_f1[i, e]
                                    else:
                                        raw1 = T.Cast(accum, x_f1[i, e])
                                    if MASK_T1:
                                        diff = T.if_then_else((BV + i) < GV, raw1 - mean_v, 0.0)
                                    else:
                                        diff = raw1 - mean_v
                                    acc_f[i, e] = acc_f[i, e] + diff * diff

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    if GATE_BEFORE_NORM:
                                        raw2 = u_f2[i, e]
                                    else:
                                        raw2 = T.Cast(accum, x_f2[i, e])
                                    if MASK_T2:
                                        diff = T.if_then_else((2 * BV + i) < GV, raw2 - mean_v, 0.0)
                                    else:
                                        diff = raw2 - mean_v
                                    acc_f[i, e] = acc_f[i, e] + diff * diff

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    if GATE_BEFORE_NORM:
                                        raw3 = u_f3[i, e]
                                    else:
                                        raw3 = T.Cast(accum, x_f3[i, e])
                                    if MASK_T3:
                                        diff = T.if_then_else((3 * BV + i) < GV, raw3 - mean_v, 0.0)
                                    else:
                                        diff = raw3 - mean_v
                                    acc_f[i, e] = acc_f[i, e] + diff * diff

                            T.reduce_sum(acc_f, row_red_f, dim=1, clear=True)
                            T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)

                        inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                        if SAVE_STATS:
                            if tid == 0:
                                Rstd[safe_r_v, g] = inv_rms
                        if SAVE_MEAN:
                            if tid == 0:
                                Mean[safe_r_v, g] = mean_v

                        # Tile 0 output + STG.E.128.
                        if GATE_AFTER_NORM:
                            T.copy(Gate[safe_r_v, g, 0:BV, :], g_tmp)
                        for i, e in T.Parallel(BV, VEC):
                            if GATE_BEFORE_NORM:
                                raw_v = u_f0[i, e]
                            else:
                                raw_v = T.Cast(accum, x_f0[i, e])
                            if RMS_NORM:
                                uv_c = raw_v
                            else:
                                uv_c = raw_v - mean_v
                            val_base = T.Cast(accum, w_f0[i, e]) * (uv_c * inv_rms)
                            if GATE_AFTER_NORM:
                                gv = T.Cast(accum, g_tmp[i, e])
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    val_out = val_base * (gv * sig)
                                else:
                                    val_out = val_base * sig
                            else:
                                val_out = val_base
                            if X_IS_F32:
                                out_f[i, e] = val_out
                            else:
                                out_f[i, e] = T.Cast(x_ts, val_out)
                        T.copy(out_f, Out[safe_r_v, g, 0:BV, :])

                        if HAS_T1:
                            if GATE_AFTER_NORM:
                                T.copy(Gate[safe_r_v, g, BV : 2 * BV, :], g_tmp)
                            for i, e in T.Parallel(BV, VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u_f1[i, e]
                                else:
                                    raw_v = T.Cast(accum, x_f1[i, e])
                                if RMS_NORM:
                                    uv_c = raw_v
                                else:
                                    uv_c = raw_v - mean_v
                                val_base = T.Cast(accum, w_f1[i, e]) * (uv_c * inv_rms)
                                if GATE_AFTER_NORM:
                                    gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        val_out = val_base * (gv * sig)
                                    else:
                                        val_out = val_base * sig
                                else:
                                    val_out = val_base
                                if X_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(x_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, BV : 2 * BV, :])

                        if HAS_T2:
                            if GATE_AFTER_NORM:
                                T.copy(Gate[safe_r_v, g, 2 * BV : 3 * BV, :], g_tmp)
                            for i, e in T.Parallel(BV, VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u_f2[i, e]
                                else:
                                    raw_v = T.Cast(accum, x_f2[i, e])
                                if RMS_NORM:
                                    uv_c = raw_v
                                else:
                                    uv_c = raw_v - mean_v
                                val_base = T.Cast(accum, w_f2[i, e]) * (uv_c * inv_rms)
                                if GATE_AFTER_NORM:
                                    gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        val_out = val_base * (gv * sig)
                                    else:
                                        val_out = val_base * sig
                                else:
                                    val_out = val_base
                                if X_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(x_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, 2 * BV : 3 * BV, :])

                        if HAS_T3:
                            if GATE_AFTER_NORM:
                                T.copy(Gate[safe_r_v, g, 3 * BV : 4 * BV, :], g_tmp)
                            for i, e in T.Parallel(BV, VEC):
                                if GATE_BEFORE_NORM:
                                    raw_v = u_f3[i, e]
                                else:
                                    raw_v = T.Cast(accum, x_f3[i, e])
                                if RMS_NORM:
                                    uv_c = raw_v
                                else:
                                    uv_c = raw_v - mean_v
                                val_base = T.Cast(accum, w_f3[i, e]) * (uv_c * inv_rms)
                                if GATE_AFTER_NORM:
                                    gv = T.Cast(accum, g_tmp[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        val_out = val_base * (gv * sig)
                                    else:
                                        val_out = val_base * sig
                                else:
                                    val_out = val_base
                                if X_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(x_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, 3 * BV : 4 * BV, :])

        return rms_norm_gated_fwd_vec_reg

    if VEC >= 2:
        GATE_N = N if HAS_GATE else 1
        GATE_NG = NG if HAS_GATE else 1
        GATE_GV = GV if HAS_GATE else 1
        GATE_VEC = VEC if HAS_GATE else 1

        @T.prim_func
        def rms_norm_gated_fwd_vec_stream(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            Out: T.Tensor((N, NG, GV, VEC), x_ts),
            Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
            Mean: T.Tensor((MEAN_N, MEAN_G), accum),
        ):
            with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                x_f = T.alloc_fragment((BV, VEC), x_ts)
                w_f = T.alloc_fragment((BV, VEC), w_ts)
                if HAS_GATE:
                    g_f = T.alloc_fragment((BV, VEC), g_ts)
                else:
                    _g_ref = T.alloc_local((1,), g_ts)
                    _g_ref[0] = Gate[0, 0, 0, 0]
                out_f = T.alloc_fragment((BV, VEC), x_ts)
                acc_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                mean_v = T.alloc_var(accum)
                inv_rms = T.alloc_var(accum)

                if not SAVE_STATS:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Rstd[0, 0] = 0.0
                if not SAVE_MEAN:
                    if (bx == 0) & (g == 0) & (tid == 0):
                        Mean[0, 0] = 0.0

                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        T.fill(acc_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            if GATE_BEFORE_NORM:
                                T.copy(Gate[safe_r_v, g, v0 : v0 + BV, :], g_f)
                            for i, e in T.Parallel(BV, VEC):
                                in_b = (v0 + i) < GV
                                xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                                if GATE_BEFORE_NORM:
                                    gv = T.if_then_else(in_b, T.Cast(accum, g_f[i, e]), 0.0)
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv = xv * (gv * sig)
                                    else:
                                        uv = xv * sig
                                else:
                                    uv = xv
                                if RMS_NORM:
                                    acc_f[i, e] = acc_f[i, e] + uv * uv
                                else:
                                    acc_f[i, e] = acc_f[i, e] + uv

                        T.reduce_sum(acc_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)

                        mean_v = 0.0
                        if not RMS_NORM:
                            mean_v = cta_sum_f[0] / G_f
                            T.fill(acc_f, 0.0)
                            for ht in T.serial(NUM_TILES):
                                v0 = ht * BV
                                T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                                if GATE_BEFORE_NORM:
                                    T.copy(Gate[safe_r_v, g, v0 : v0 + BV, :], g_f)
                                for i, e in T.Parallel(BV, VEC):
                                    in_b = (v0 + i) < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                                    if GATE_BEFORE_NORM:
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_f[i, e]), 0.0)
                                        sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                        if USE_SILU:
                                            uv = xv * (gv * sig)
                                        else:
                                            uv = xv * sig
                                    else:
                                        uv = xv
                                    diff = T.if_then_else(in_b, uv - mean_v, 0.0)
                                    acc_f[i, e] = acc_f[i, e] + diff * diff
                            T.reduce_sum(acc_f, row_red_f, dim=1, clear=True)
                            T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)

                        inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                        if SAVE_STATS:
                            if tid == 0:
                                Rstd[safe_r_v, g] = inv_rms
                        if SAVE_MEAN:
                            if tid == 0:
                                Mean[safe_r_v, g] = mean_v

                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            if HAS_GATE:
                                T.copy(Gate[safe_r_v, g, v0 : v0 + BV, :], g_f)
                            for i, e in T.Parallel(BV, VEC):
                                xv = T.Cast(accum, x_f[i, e])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, g_f[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv_raw = xv * (gv * sig)
                                    else:
                                        uv_raw = xv * sig
                                else:
                                    uv_raw = xv
                                if RMS_NORM:
                                    uv_c = uv_raw
                                else:
                                    uv_c = uv_raw - mean_v
                                val_base = T.Cast(accum, w_f[i, e]) * (uv_c * inv_rms)
                                if GATE_AFTER_NORM:
                                    gv = T.Cast(accum, g_f[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        val_out = val_base * (gv * sig)
                                    else:
                                        val_out = val_base * sig
                                else:
                                    val_out = val_base
                                if X_IS_F32:
                                    out_f[i, e] = val_out
                                else:
                                    out_f[i, e] = T.Cast(x_ts, val_out)
                            T.copy(out_f, Out[safe_r_v, g, v0 : v0 + BV, :])

        return rms_norm_gated_fwd_vec_stream

    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_G = G if HAS_GATE else 1

    @T.prim_func
    def rms_norm_gated_fwd_gen(
        X: T.Tensor((N, NG, G), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_G), g_ts),
        Weight: T.Tensor((NG, G), w_ts),
        Out: T.Tensor((N, NG, G), x_ts),
        Rstd: T.Tensor((RSTD_N, RSTD_G), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
    ):
        with T.Kernel(T.ceildiv(N, RPC), NG, threads=BV) as (bx, g):
            tid = T.get_thread_binding(0)

            acc_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)
            if not HAS_GATE:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0]

            r_v = T.alloc_var("int32")
            safe_r_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            mean_v = T.alloc_var(accum)
            inv_rms = T.alloc_var(accum)

            if not SAVE_STATS:
                if (bx == 0) & (g == 0) & (tid == 0):
                    Rstd[0, 0] = 0.0
            if not SAVE_MEAN:
                if (bx == 0) & (g == 0) & (tid == 0):
                    Mean[0, 0] = 0.0

            for r_off in T.serial(RPC):
                r_v = bx * RPC + r_off
                do_row_v = T.if_then_else(r_v < N, 1, 0)
                safe_r_v = T.min(r_v, N - 1)

                for _do in T.serial(do_row_v):
                    T.fill(acc_f, 0.0)
                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            safe_c = T.min(col, G - 1)
                            in_b = col < G
                            xv = T.if_then_else(in_b, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                            if GATE_BEFORE_NORM:
                                gv = T.if_then_else(in_b, T.Cast(accum, Gate[safe_r_v, g, safe_c]), 0.0)
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    uv = xv * (gv * sig)
                                else:
                                    uv = xv * sig
                            else:
                                uv = xv
                            if RMS_NORM:
                                acc_f[i] = acc_f[i] + uv * uv
                            else:
                                acc_f[i] = acc_f[i] + uv

                    T.reduce_sum(acc_f, cta_sum_f, dim=0, clear=True)

                    mean_v = 0.0
                    if not RMS_NORM:
                        mean_v = cta_sum_f[0] / G_f
                        T.fill(acc_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            c0 = ht * BV
                            for i in T.Parallel(BV):
                                col = c0 + i
                                safe_c = T.min(col, G - 1)
                                in_b = col < G
                                xv = T.if_then_else(in_b, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                                if GATE_BEFORE_NORM:
                                    gv = T.if_then_else(in_b, T.Cast(accum, Gate[safe_r_v, g, safe_c]), 0.0)
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv = xv * (gv * sig)
                                    else:
                                        uv = xv * sig
                                else:
                                    uv = xv
                                diff = T.if_then_else(in_b, uv - mean_v, 0.0)
                                acc_f[i] = acc_f[i] + diff * diff
                        T.reduce_sum(acc_f, cta_sum_f, dim=0, clear=True)

                    inv_rms = 1.0 / T.sqrt(cta_sum_f[0] / G_f + eps_f)
                    if SAVE_STATS:
                        if tid == 0:
                            Rstd[safe_r_v, g] = inv_rms
                    if SAVE_MEAN:
                        if tid == 0:
                            Mean[safe_r_v, g] = mean_v

                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            if col < G:
                                xv = T.Cast(accum, X[safe_r_v, g, col])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, Gate[safe_r_v, g, col])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        uv_raw = xv * (gv * sig)
                                    else:
                                        uv_raw = xv * sig
                                else:
                                    uv_raw = xv
                                if RMS_NORM:
                                    uv_c = uv_raw
                                else:
                                    uv_c = uv_raw - mean_v
                                val_base = T.Cast(accum, Weight[g, col]) * (uv_c * inv_rms)
                                if GATE_AFTER_NORM:
                                    gv = T.Cast(accum, Gate[safe_r_v, g, col])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        val_out = val_base * (gv * sig)
                                    else:
                                        val_out = val_base * sig
                                else:
                                    val_out = val_base
                                if X_IS_F32:
                                    Out[safe_r_v, g, col] = val_out
                                else:
                                    Out[safe_r_v, g, col] = T.Cast(x_ts, val_out)

    return rms_norm_gated_fwd_gen


def make_rms_norm_gated_bwd_dx_dw_prim_func(
    *,
    dim: int,
    n_groups: int,
    has_gate: bool,
    activation: str,
    norm_before_gate: bool,
    rms_norm: bool,
    x_dtype,
    gate_dtype,
    w_dtype,
    dy_dtype,
    threads: int | None = None,
):
    """Build Stage-1 true-LDG128 grouped ``RMSNormGated`` backward ``@T.prim_func``.

    Persistent grid ``(PB, NG)`` with dynamic ``N`` and ``PB``: computes ``DX``,
    ``DGate`` (when ``has_gate=True``), and per-CTA FP32 ``DWPartials`` in one
    launch with zero global atomics. Caches ``sig`` (when ``GATE_BEFORE_NORM``
    and ``NUM_TILES <= 2``) or ``dz = dy * act(gate)`` (when ``GATE_AFTER_NORM``)
    so ``T.exp`` is evaluated only once per element.
    """
    x_ts = _dtype_str(x_dtype)
    g_ts = _dtype_str(gate_dtype)
    w_ts = _dtype_str(w_dtype)
    dy_ts = _dtype_str(dy_dtype)
    accum = "float32"

    D = int(dim)
    NG = int(n_groups)
    G = D // NG
    HAS_GATE = bool(has_gate)
    USE_SILU = activation == "silu"
    NORM_BEFORE_GATE = bool(norm_before_gate)
    RMS_NORM = bool(rms_norm)
    GATE_BEFORE_NORM = HAS_GATE and (not NORM_BEFORE_GATE)
    GATE_AFTER_NORM = HAS_GATE and NORM_BEFORE_GATE
    G_f = float(G)

    VEC, auto_threads, auto_tiles = _resolve_rms_tiling(G, x_dtype=x_dtype, is_bwd=True)
    GV = G // VEC
    if threads is not None and int(threads) >= 32:
        BV = int(threads)
        NUM_TILES = ((GV if VEC >= 2 else G) + BV - 1) // BV
    else:
        BV = auto_threads
        NUM_TILES = auto_tiles

    EXACT_GV = ((GV % BV) == 0) if VEC >= 2 else ((G % BV) == 0)
    X_IS_F32 = x_ts == accum
    G_IS_F32 = g_ts == accum

    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32")
    MEAN_N = 1 if RMS_NORM else N
    MEAN_G = 1 if RMS_NORM else NG

    if VEC >= 2 and NUM_TILES <= _MAX_REG_TILES:
        GATE_N = N if HAS_GATE else 1
        GATE_NG = NG if HAS_GATE else 1
        GATE_GV = GV if HAS_GATE else 1
        GATE_VEC = VEC if HAS_GATE else 1
        HAS_T1 = NUM_TILES >= 2
        HAS_T2 = NUM_TILES >= 3
        HAS_T3 = NUM_TILES >= 4
        MASK_T0 = (NUM_TILES == 1) and (not EXACT_GV)
        MASK_T1 = (NUM_TILES == 2) and (not EXACT_GV)
        MASK_T2 = (NUM_TILES == 3) and (not EXACT_GV)
        MASK_T3 = (NUM_TILES == 4) and (not EXACT_GV)
        CACHE_SIG = GATE_BEFORE_NORM and (NUM_TILES <= 2)

        @T.prim_func
        def rms_norm_gated_bwd_vec_reg(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            Mean: T.Tensor((MEAN_N, MEAN_G), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DGate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                w_f0 = T.alloc_fragment((BV, VEC), w_ts)
                dw_f0 = T.alloc_fragment((BV, VEC), accum)
                x_f0 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T1:
                    w_f1 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f1 = T.alloc_fragment((BV, VEC), accum)
                    x_f1 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T2:
                    w_f2 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f2 = T.alloc_fragment((BV, VEC), accum)
                    x_f2 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T3:
                    w_f3 = T.alloc_fragment((BV, VEC), w_ts)
                    dw_f3 = T.alloc_fragment((BV, VEC), accum)
                    x_f3 = T.alloc_fragment((BV, VEC), x_ts)

                if GATE_BEFORE_NORM:
                    g_f0 = T.alloc_fragment((BV, VEC), g_ts)
                    dy_f0 = T.alloc_fragment((BV, VEC), dy_ts)
                    if CACHE_SIG:
                        sig_f0 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T1:
                        g_f1 = T.alloc_fragment((BV, VEC), g_ts)
                        dy_f1 = T.alloc_fragment((BV, VEC), dy_ts)
                        if CACHE_SIG:
                            sig_f1 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T2:
                        g_f2 = T.alloc_fragment((BV, VEC), g_ts)
                        dy_f2 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T3:
                        g_f3 = T.alloc_fragment((BV, VEC), g_ts)
                        dy_f3 = T.alloc_fragment((BV, VEC), dy_ts)
                    dg_f = T.alloc_fragment((BV, VEC), g_ts)
                elif GATE_AFTER_NORM:
                    dz_f0 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T1:
                        dz_f1 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T2:
                        dz_f2 = T.alloc_fragment((BV, VEC), accum)
                    if HAS_T3:
                        dz_f3 = T.alloc_fragment((BV, VEC), accum)
                    g_tmp = T.alloc_fragment((BV, VEC), g_ts)
                    dy_tmp = T.alloc_fragment((BV, VEC), dy_ts)
                    dg_f = T.alloc_fragment((BV, VEC), g_ts)
                else:
                    dy_f0 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T1:
                        dy_f1 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T2:
                        dy_f2 = T.alloc_fragment((BV, VEC), dy_ts)
                    if HAS_T3:
                        dy_f3 = T.alloc_fragment((BV, VEC), dy_ts)
                    _g_ref = T.alloc_local((1,), g_ts)
                    _g_ref[0] = Gate[0, 0, 0, 0]
                    if (bx == 0) & (g == 0) & (tid == 0):
                        DGate[0, 0, 0, 0] = _g_ref[0]

                if RMS_NORM:
                    _m_ref = T.alloc_local((1,), accum)
                    _m_ref[0] = Mean[0, 0]

                dx_f = T.alloc_fragment((BV, VEC), x_ts)
                s1_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)
                if not RMS_NORM:
                    s0_f = T.alloc_fragment((BV, VEC), accum)
                    row_red0_f = T.alloc_fragment((BV,), accum)
                    cta_sum0_f = T.alloc_fragment((1,), accum)

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                mean_v = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                c0_v = T.alloc_var(accum)

                # Preload Weight once per CTA and zero FP32 dW accumulators.
                T.copy(Weight[g, 0:BV, :], w_f0)
                T.fill(dw_f0, 0.0)
                if HAS_T1:
                    T.copy(Weight[g, BV : 2 * BV, :], w_f1)
                    T.fill(dw_f1, 0.0)
                if HAS_T2:
                    T.copy(Weight[g, 2 * BV : 3 * BV, :], w_f2)
                    T.fill(dw_f2, 0.0)
                if HAS_T3:
                    T.copy(Weight[g, 3 * BV : 4 * BV, :], w_f3)
                    T.fill(dw_f3, 0.0)

                max_iters = T.ceildiv(N, PB)
                for step in T.serial(max_iters):
                    r_v = bx + step * PB
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        rstd_v = Rstd[safe_r_v, g]
                        mean_v = 0.0
                        if not RMS_NORM:
                            mean_v = Mean[safe_r_v, g]

                        if GATE_BEFORE_NORM:
                            # Issue all X, Gate, DY LDG.E.128 loads back-to-back.
                            T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                            T.copy(Gate[safe_r_v, g, 0:BV, :], g_f0)
                            T.copy(DY[safe_r_v, g, 0:BV, :], dy_f0)
                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                                T.copy(Gate[safe_r_v, g, BV : 2 * BV, :], g_f1)
                                T.copy(DY[safe_r_v, g, BV : 2 * BV, :], dy_f1)
                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                                T.copy(Gate[safe_r_v, g, 2 * BV : 3 * BV, :], g_f2)
                                T.copy(DY[safe_r_v, g, 2 * BV : 3 * BV, :], dy_f2)
                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)
                                T.copy(Gate[safe_r_v, g, 3 * BV : 4 * BV, :], g_f3)
                                T.copy(DY[safe_r_v, g, 3 * BV : 4 * BV, :], dy_f3)

                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    in_b = i < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f0[i, e]), 0.0)
                                    gv = T.if_then_else(in_b, T.Cast(accum, g_f0[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f0[i, e]), 0.0)
                                    wv = T.if_then_else(in_b, T.Cast(accum, w_f0[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f0[i, e])
                                    gv = T.Cast(accum, g_f0[i, e])
                                    dyv = T.Cast(accum, dy_f0[i, e])
                                    wv = T.Cast(accum, w_f0[i, e])
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if CACHE_SIG:
                                    sig_f0[i, e] = sig
                                if USE_SILU:
                                    g_act = gv * sig
                                else:
                                    g_act = sig
                                uv_raw = xv * g_act
                                if RMS_NORM:
                                    uv_c = uv_raw
                                elif MASK_T0:
                                    uv_c = T.if_then_else(i < GV, uv_raw - mean_v, 0.0)
                                else:
                                    uv_c = uv_raw - mean_v
                                x_hat = uv_c * rstd_v
                                dw_f0[i, e] = dw_f0[i, e] + dyv * x_hat
                                d_xhat = dyv * wv
                                s1_f[i, e] = d_xhat * x_hat
                                if not RMS_NORM:
                                    s0_f[i, e] = d_xhat

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        in_b = (BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f1[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_f1[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f1[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f1[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f1[i, e])
                                        gv = T.Cast(accum, g_f1[i, e])
                                        dyv = T.Cast(accum, dy_f1[i, e])
                                        wv = T.Cast(accum, w_f1[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if CACHE_SIG:
                                        sig_f1[i, e] = sig
                                    if USE_SILU:
                                        g_act = gv * sig
                                    else:
                                        g_act = sig
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    elif MASK_T1:
                                        uv_c = T.if_then_else((BV + i) < GV, uv_raw - mean_v, 0.0)
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    dw_f1[i, e] = dw_f1[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        in_b = (2 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f2[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_f2[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f2[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f2[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f2[i, e])
                                        gv = T.Cast(accum, g_f2[i, e])
                                        dyv = T.Cast(accum, dy_f2[i, e])
                                        wv = T.Cast(accum, w_f2[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                    else:
                                        g_act = sig
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    elif MASK_T2:
                                        uv_c = T.if_then_else((2 * BV + i) < GV, uv_raw - mean_v, 0.0)
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    dw_f2[i, e] = dw_f2[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        in_b = (3 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f3[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_f3[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f3[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f3[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f3[i, e])
                                        gv = T.Cast(accum, g_f3[i, e])
                                        dyv = T.Cast(accum, dy_f3[i, e])
                                        wv = T.Cast(accum, w_f3[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                    else:
                                        g_act = sig
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    elif MASK_T3:
                                        uv_c = T.if_then_else((3 * BV + i) < GV, uv_raw - mean_v, 0.0)
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    dw_f3[i, e] = dw_f3[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                        elif GATE_AFTER_NORM:
                            # Emit DGate immediately in Pass 1 and cache only dz = dy * act(gate)
                            # (zero Gate/DY cache, zero second T.exp).
                            T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                            T.copy(Gate[safe_r_v, g, 0:BV, :], g_tmp)
                            T.copy(DY[safe_r_v, g, 0:BV, :], dy_tmp)
                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    in_b = i < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f0[i, e]), 0.0)
                                    gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_tmp[i, e]), 0.0)
                                    wv = T.if_then_else(in_b, T.Cast(accum, w_f0[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f0[i, e])
                                    gv = T.Cast(accum, g_tmp[i, e])
                                    dyv = T.Cast(accum, dy_tmp[i, e])
                                    wv = T.Cast(accum, w_f0[i, e])
                                if RMS_NORM:
                                    xc = xv
                                elif MASK_T0:
                                    xc = T.if_then_else(i < GV, xv - mean_v, 0.0)
                                else:
                                    xc = xv - mean_v
                                x_hat = xc * rstd_v
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    g_act = gv * sig
                                    g_prime = sig * (1.0 + gv * (1.0 - sig))
                                else:
                                    g_act = sig
                                    g_prime = sig * (1.0 - sig)
                                dg_v = dyv * (wv * x_hat) * g_prime
                                if G_IS_F32:
                                    dg_f[i, e] = dg_v
                                else:
                                    dg_f[i, e] = T.Cast(g_ts, dg_v)
                                dz = dyv * g_act
                                dz_f0[i, e] = dz
                                dw_f0[i, e] = dw_f0[i, e] + dz * x_hat
                                d_xhat = dz * wv
                                s1_f[i, e] = d_xhat * x_hat
                                if not RMS_NORM:
                                    s0_f[i, e] = d_xhat
                            T.copy(dg_f, DGate[safe_r_v, g, 0:BV, :])

                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                                T.copy(Gate[safe_r_v, g, BV : 2 * BV, :], g_tmp)
                                T.copy(DY[safe_r_v, g, BV : 2 * BV, :], dy_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        in_b = (BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f1[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_tmp[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f1[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f1[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                        dyv = T.Cast(accum, dy_tmp[i, e])
                                        wv = T.Cast(accum, w_f1[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T1:
                                        xc = T.if_then_else((BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    dg_v = dyv * (wv * x_hat) * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                    dz = dyv * g_act
                                    dz_f1[i, e] = dz
                                    dw_f1[i, e] = dw_f1[i, e] + dz * x_hat
                                    d_xhat = dz * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat
                                T.copy(dg_f, DGate[safe_r_v, g, BV : 2 * BV, :])

                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                                T.copy(Gate[safe_r_v, g, 2 * BV : 3 * BV, :], g_tmp)
                                T.copy(DY[safe_r_v, g, 2 * BV : 3 * BV, :], dy_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        in_b = (2 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f2[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_tmp[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f2[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f2[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                        dyv = T.Cast(accum, dy_tmp[i, e])
                                        wv = T.Cast(accum, w_f2[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T2:
                                        xc = T.if_then_else((2 * BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    dg_v = dyv * (wv * x_hat) * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                    dz = dyv * g_act
                                    dz_f2[i, e] = dz
                                    dw_f2[i, e] = dw_f2[i, e] + dz * x_hat
                                    d_xhat = dz * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat
                                T.copy(dg_f, DGate[safe_r_v, g, 2 * BV : 3 * BV, :])

                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)
                                T.copy(Gate[safe_r_v, g, 3 * BV : 4 * BV, :], g_tmp)
                                T.copy(DY[safe_r_v, g, 3 * BV : 4 * BV, :], dy_tmp)
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        in_b = (3 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f3[i, e]), 0.0)
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_tmp[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_tmp[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f3[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f3[i, e])
                                        gv = T.Cast(accum, g_tmp[i, e])
                                        dyv = T.Cast(accum, dy_tmp[i, e])
                                        wv = T.Cast(accum, w_f3[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T3:
                                        xc = T.if_then_else((3 * BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    dg_v = dyv * (wv * x_hat) * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                    dz = dyv * g_act
                                    dz_f3[i, e] = dz
                                    dw_f3[i, e] = dw_f3[i, e] + dz * x_hat
                                    d_xhat = dz * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat
                                T.copy(dg_f, DGate[safe_r_v, g, 3 * BV : 4 * BV, :])

                        else:
                            T.copy(X[safe_r_v, g, 0:BV, :], x_f0)
                            T.copy(DY[safe_r_v, g, 0:BV, :], dy_f0)
                            if HAS_T1:
                                T.copy(X[safe_r_v, g, BV : 2 * BV, :], x_f1)
                                T.copy(DY[safe_r_v, g, BV : 2 * BV, :], dy_f1)
                            if HAS_T2:
                                T.copy(X[safe_r_v, g, 2 * BV : 3 * BV, :], x_f2)
                                T.copy(DY[safe_r_v, g, 2 * BV : 3 * BV, :], dy_f2)
                            if HAS_T3:
                                T.copy(X[safe_r_v, g, 3 * BV : 4 * BV, :], x_f3)
                                T.copy(DY[safe_r_v, g, 3 * BV : 4 * BV, :], dy_f3)

                            for i, e in T.Parallel(BV, VEC):
                                if MASK_T0:
                                    in_b = i < GV
                                    xv = T.if_then_else(in_b, T.Cast(accum, x_f0[i, e]), 0.0)
                                    dyv = T.if_then_else(in_b, T.Cast(accum, dy_f0[i, e]), 0.0)
                                    wv = T.if_then_else(in_b, T.Cast(accum, w_f0[i, e]), 0.0)
                                else:
                                    xv = T.Cast(accum, x_f0[i, e])
                                    dyv = T.Cast(accum, dy_f0[i, e])
                                    wv = T.Cast(accum, w_f0[i, e])
                                if RMS_NORM:
                                    xc = xv
                                elif MASK_T0:
                                    xc = T.if_then_else(i < GV, xv - mean_v, 0.0)
                                else:
                                    xc = xv - mean_v
                                x_hat = xc * rstd_v
                                dw_f0[i, e] = dw_f0[i, e] + dyv * x_hat
                                d_xhat = dyv * wv
                                s1_f[i, e] = d_xhat * x_hat
                                if not RMS_NORM:
                                    s0_f[i, e] = d_xhat

                            if HAS_T1:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T1:
                                        in_b = (BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f1[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f1[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f1[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f1[i, e])
                                        dyv = T.Cast(accum, dy_f1[i, e])
                                        wv = T.Cast(accum, w_f1[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T1:
                                        xc = T.if_then_else((BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    dw_f1[i, e] = dw_f1[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                            if HAS_T2:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T2:
                                        in_b = (2 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f2[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f2[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f2[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f2[i, e])
                                        dyv = T.Cast(accum, dy_f2[i, e])
                                        wv = T.Cast(accum, w_f2[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T2:
                                        xc = T.if_then_else((2 * BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    dw_f2[i, e] = dw_f2[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                            if HAS_T3:
                                for i, e in T.Parallel(BV, VEC):
                                    if MASK_T3:
                                        in_b = (3 * BV + i) < GV
                                        xv = T.if_then_else(in_b, T.Cast(accum, x_f3[i, e]), 0.0)
                                        dyv = T.if_then_else(in_b, T.Cast(accum, dy_f3[i, e]), 0.0)
                                        wv = T.if_then_else(in_b, T.Cast(accum, w_f3[i, e]), 0.0)
                                    else:
                                        xv = T.Cast(accum, x_f3[i, e])
                                        dyv = T.Cast(accum, dy_f3[i, e])
                                        wv = T.Cast(accum, w_f3[i, e])
                                    if RMS_NORM:
                                        xc = xv
                                    elif MASK_T3:
                                        xc = T.if_then_else((3 * BV + i) < GV, xv - mean_v, 0.0)
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    dw_f3[i, e] = dw_f3[i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat

                        T.reduce_sum(s1_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        c1_v = cta_sum_f[0] / G_f
                        c0_v = 0.0
                        if not RMS_NORM:
                            T.reduce_sum(s0_f, row_red0_f, dim=1, clear=True)
                            T.reduce_sum(row_red0_f, cta_sum0_f, dim=0, clear=True)
                            c0_v = cta_sum0_f[0] / G_f

                        # Pass 2: emit DX (and DGate in GATE_BEFORE_NORM) via STG.E.128.
                        for i, e in T.Parallel(BV, VEC):
                            xv = T.Cast(accum, x_f0[i, e])
                            wv = T.Cast(accum, w_f0[i, e])
                            if GATE_BEFORE_NORM:
                                gv = T.Cast(accum, g_f0[i, e])
                                dyv = T.Cast(accum, dy_f0[i, e])
                                if CACHE_SIG:
                                    sig = sig_f0[i, e]
                                else:
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    g_act = gv * sig
                                    g_prime = sig * (1.0 + gv * (1.0 - sig))
                                else:
                                    g_act = sig
                                    g_prime = sig * (1.0 - sig)
                                uv_raw = xv * g_act
                                if RMS_NORM:
                                    uv_c = uv_raw
                                else:
                                    uv_c = uv_raw - mean_v
                                x_hat = uv_c * rstd_v
                                d_xhat = dyv * wv
                                if RMS_NORM:
                                    du = rstd_v * (d_xhat - x_hat * c1_v)
                                else:
                                    du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                dx_v = du * g_act
                                dg_v = du * xv * g_prime
                                if G_IS_F32:
                                    dg_f[i, e] = dg_v
                                else:
                                    dg_f[i, e] = T.Cast(g_ts, dg_v)
                            else:
                                if RMS_NORM:
                                    xc = xv
                                else:
                                    xc = xv - mean_v
                                x_hat = xc * rstd_v
                                if GATE_AFTER_NORM:
                                    dz = dz_f0[i, e]
                                else:
                                    dz = T.Cast(accum, dy_f0[i, e])
                                d_xhat = dz * wv
                                if RMS_NORM:
                                    dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                else:
                                    dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                            if X_IS_F32:
                                dx_f[i, e] = dx_v
                            else:
                                dx_f[i, e] = T.Cast(x_ts, dx_v)
                        T.copy(dx_f, DX[safe_r_v, g, 0:BV, :])
                        if GATE_BEFORE_NORM:
                            T.copy(dg_f, DGate[safe_r_v, g, 0:BV, :])

                        if HAS_T1:
                            for i, e in T.Parallel(BV, VEC):
                                xv = T.Cast(accum, x_f1[i, e])
                                wv = T.Cast(accum, w_f1[i, e])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, g_f1[i, e])
                                    dyv = T.Cast(accum, dy_f1[i, e])
                                    if CACHE_SIG:
                                        sig = sig_f1[i, e]
                                    else:
                                        sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    d_xhat = dyv * wv
                                    if RMS_NORM:
                                        du = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                    dx_v = du * g_act
                                    dg_v = du * xv * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        dz = dz_f1[i, e]
                                    else:
                                        dz = T.Cast(accum, dy_f1[i, e])
                                    d_xhat = dz * wv
                                    if RMS_NORM:
                                        dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, BV : 2 * BV, :])
                            if GATE_BEFORE_NORM:
                                T.copy(dg_f, DGate[safe_r_v, g, BV : 2 * BV, :])

                        if HAS_T2:
                            for i, e in T.Parallel(BV, VEC):
                                xv = T.Cast(accum, x_f2[i, e])
                                wv = T.Cast(accum, w_f2[i, e])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, g_f2[i, e])
                                    dyv = T.Cast(accum, dy_f2[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    d_xhat = dyv * wv
                                    if RMS_NORM:
                                        du = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                    dx_v = du * g_act
                                    dg_v = du * xv * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        dz = dz_f2[i, e]
                                    else:
                                        dz = T.Cast(accum, dy_f2[i, e])
                                    d_xhat = dz * wv
                                    if RMS_NORM:
                                        dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, 2 * BV : 3 * BV, :])
                            if GATE_BEFORE_NORM:
                                T.copy(dg_f, DGate[safe_r_v, g, 2 * BV : 3 * BV, :])

                        if HAS_T3:
                            for i, e in T.Parallel(BV, VEC):
                                xv = T.Cast(accum, x_f3[i, e])
                                wv = T.Cast(accum, w_f3[i, e])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, g_f3[i, e])
                                    dyv = T.Cast(accum, dy_f3[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    d_xhat = dyv * wv
                                    if RMS_NORM:
                                        du = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                    dx_v = du * g_act
                                    dg_v = du * xv * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        dz = dz_f3[i, e]
                                    else:
                                        dz = T.Cast(accum, dy_f3[i, e])
                                    d_xhat = dz * wv
                                    if RMS_NORM:
                                        dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, 3 * BV : 4 * BV, :])
                            if GATE_BEFORE_NORM:
                                T.copy(dg_f, DGate[safe_r_v, g, 3 * BV : 4 * BV, :])

                # Flush per-CTA FP32 weight-gradient partials once (STG.E.128, zero atomics).
                T.copy(dw_f0, DWPartials[bx, g, 0:BV, :])
                if HAS_T1:
                    T.copy(dw_f1, DWPartials[bx, g, BV : 2 * BV, :])
                if HAS_T2:
                    T.copy(dw_f2, DWPartials[bx, g, 2 * BV : 3 * BV, :])
                if HAS_T3:
                    T.copy(dw_f3, DWPartials[bx, g, 3 * BV : 4 * BV, :])

        return rms_norm_gated_bwd_vec_reg

    if VEC >= 2:
        GATE_N = N if HAS_GATE else 1
        GATE_NG = NG if HAS_GATE else 1
        GATE_GV = GV if HAS_GATE else 1
        GATE_VEC = VEC if HAS_GATE else 1

        @T.prim_func
        def rms_norm_gated_bwd_vec_stream(
            X: T.Tensor((N, NG, GV, VEC), x_ts),
            Gate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            Weight: T.Tensor((NG, GV, VEC), w_ts),
            DY: T.Tensor((N, NG, GV, VEC), dy_ts),
            Rstd: T.Tensor((N, NG), accum),
            Mean: T.Tensor((MEAN_N, MEAN_G), accum),
            DX: T.Tensor((N, NG, GV, VEC), x_ts),
            DGate: T.Tensor((GATE_N, GATE_NG, GATE_GV, GATE_VEC), g_ts),
            DWPartials: T.Tensor((PB, NG, GV, VEC), accum),
        ):
            with T.Kernel(PB, NG, threads=BV) as (bx, g):
                tid = T.get_thread_binding(0)

                x_f = T.alloc_fragment((BV, VEC), x_ts)
                w_f = T.alloc_fragment((BV, VEC), w_ts)
                dy_f = T.alloc_fragment((BV, VEC), dy_ts)
                dx_f = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_GATE:
                    g_f = T.alloc_fragment((BV, VEC), g_ts)
                    dg_f = T.alloc_fragment((BV, VEC), g_ts)
                else:
                    _g_ref = T.alloc_local((1,), g_ts)
                    _g_ref[0] = Gate[0, 0, 0, 0]
                    if (bx == 0) & (g == 0) & (tid == 0):
                        DGate[0, 0, 0, 0] = _g_ref[0]
                if RMS_NORM:
                    _m_ref = T.alloc_local((1,), accum)
                    _m_ref[0] = Mean[0, 0]

                dw_sh = T.alloc_shared((GV, VEC), accum)
                dw_tmp = T.alloc_fragment((BV, VEC), accum)
                s1_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)
                if not RMS_NORM:
                    s0_f = T.alloc_fragment((BV, VEC), accum)
                    row_red0_f = T.alloc_fragment((BV,), accum)
                    cta_sum0_f = T.alloc_fragment((1,), accum)

                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    for i, e in T.Parallel(BV, VEC):
                        if (v0 + i) < GV:
                            dw_sh[v0 + i, e] = 0.0
                T.sync_threads()

                r_v = T.alloc_var("int32")
                safe_r_v = T.alloc_var("int32")
                do_row_v = T.alloc_var("int32")
                rstd_v = T.alloc_var(accum)
                mean_v = T.alloc_var(accum)
                c1_v = T.alloc_var(accum)
                c0_v = T.alloc_var(accum)

                max_iters = T.ceildiv(N, PB)
                for step in T.serial(max_iters):
                    r_v = bx + step * PB
                    do_row_v = T.if_then_else(r_v < N, 1, 0)
                    safe_r_v = T.min(r_v, N - 1)

                    for _do in T.serial(do_row_v):
                        rstd_v = Rstd[safe_r_v, g]
                        mean_v = 0.0
                        if not RMS_NORM:
                            mean_v = Mean[safe_r_v, g]

                        T.fill(s1_f, 0.0)
                        if not RMS_NORM:
                            T.fill(s0_f, 0.0)
                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                            if HAS_GATE:
                                T.copy(Gate[safe_r_v, g, v0 : v0 + BV, :], g_f)
                            for i, e in T.Parallel(BV, VEC):
                                in_b = (v0 + i) < GV
                                xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                                dyv = T.if_then_else(in_b, T.Cast(accum, dy_f[i, e]), 0.0)
                                wv = T.if_then_else(in_b, T.Cast(accum, w_f[i, e]), 0.0)
                                if GATE_BEFORE_NORM:
                                    gv = T.if_then_else(in_b, T.Cast(accum, g_f[i, e]), 0.0)
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                    else:
                                        g_act = sig
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = T.if_then_else(in_b, uv_raw - mean_v, 0.0)
                                    x_hat = uv_c * rstd_v
                                    if in_b:
                                        dw_sh[v0 + i, e] = dw_sh[v0 + i, e] + dyv * x_hat
                                    d_xhat = dyv * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = T.if_then_else(in_b, xv - mean_v, 0.0)
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        gv = T.if_then_else(in_b, T.Cast(accum, g_f[i, e]), 0.0)
                                        sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                        if USE_SILU:
                                            g_act = gv * sig
                                            g_prime = sig * (1.0 + gv * (1.0 - sig))
                                        else:
                                            g_act = sig
                                            g_prime = sig * (1.0 - sig)
                                        dg_v = dyv * (wv * x_hat) * g_prime
                                        if G_IS_F32:
                                            dg_f[i, e] = dg_v
                                        else:
                                            dg_f[i, e] = T.Cast(g_ts, dg_v)
                                        dz = dyv * g_act
                                    else:
                                        dz = dyv
                                    if in_b:
                                        dw_sh[v0 + i, e] = dw_sh[v0 + i, e] + dz * x_hat
                                    d_xhat = dz * wv
                                    s1_f[i, e] = s1_f[i, e] + d_xhat * x_hat
                                    if not RMS_NORM:
                                        s0_f[i, e] = s0_f[i, e] + d_xhat
                            if GATE_AFTER_NORM:
                                T.copy(dg_f, DGate[safe_r_v, g, v0 : v0 + BV, :])

                        T.reduce_sum(s1_f, row_red_f, dim=1, clear=True)
                        T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                        c1_v = cta_sum_f[0] / G_f
                        c0_v = 0.0
                        if not RMS_NORM:
                            T.reduce_sum(s0_f, row_red0_f, dim=1, clear=True)
                            T.reduce_sum(row_red0_f, cta_sum0_f, dim=0, clear=True)
                            c0_v = cta_sum0_f[0] / G_f

                        for ht in T.serial(NUM_TILES):
                            v0 = ht * BV
                            T.copy(X[safe_r_v, g, v0 : v0 + BV, :], x_f)
                            T.copy(Weight[g, v0 : v0 + BV, :], w_f)
                            T.copy(DY[safe_r_v, g, v0 : v0 + BV, :], dy_f)
                            if HAS_GATE:
                                T.copy(Gate[safe_r_v, g, v0 : v0 + BV, :], g_f)
                            for i, e in T.Parallel(BV, VEC):
                                xv = T.Cast(accum, x_f[i, e])
                                dyv = T.Cast(accum, dy_f[i, e])
                                wv = T.Cast(accum, w_f[i, e])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, g_f[i, e])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    d_xhat = dyv * wv
                                    if RMS_NORM:
                                        du = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                    dx_v = du * g_act
                                    dg_v = du * xv * g_prime
                                    if G_IS_F32:
                                        dg_f[i, e] = dg_v
                                    else:
                                        dg_f[i, e] = T.Cast(g_ts, dg_v)
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        gv = T.Cast(accum, g_f[i, e])
                                        sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                        if USE_SILU:
                                            g_act = gv * sig
                                        else:
                                            g_act = sig
                                        dz = dyv * g_act
                                    else:
                                        dz = dyv
                                    d_xhat = dz * wv
                                    if RMS_NORM:
                                        dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                if X_IS_F32:
                                    dx_f[i, e] = dx_v
                                else:
                                    dx_f[i, e] = T.Cast(x_ts, dx_v)
                            T.copy(dx_f, DX[safe_r_v, g, v0 : v0 + BV, :])
                            if GATE_BEFORE_NORM:
                                T.copy(dg_f, DGate[safe_r_v, g, v0 : v0 + BV, :])

                T.sync_threads()
                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    for i, e in T.Parallel(BV, VEC):
                        safe_i = T.min(v0 + i, GV - 1)
                        dw_tmp[i, e] = dw_sh[safe_i, e]
                    T.copy(dw_tmp, DWPartials[bx, g, v0 : v0 + BV, :])

        return rms_norm_gated_bwd_vec_stream

    GATE_N = N if HAS_GATE else 1
    GATE_NG = NG if HAS_GATE else 1
    GATE_G = G if HAS_GATE else 1

    @T.prim_func
    def rms_norm_gated_bwd_gen(
        X: T.Tensor((N, NG, G), x_ts),
        Gate: T.Tensor((GATE_N, GATE_NG, GATE_G), g_ts),
        Weight: T.Tensor((NG, G), w_ts),
        DY: T.Tensor((N, NG, G), dy_ts),
        Rstd: T.Tensor((N, NG), accum),
        Mean: T.Tensor((MEAN_N, MEAN_G), accum),
        DX: T.Tensor((N, NG, G), x_ts),
        DGate: T.Tensor((GATE_N, GATE_NG, GATE_G), g_ts),
        DWPartials: T.Tensor((PB, NG, G), accum),
    ):
        with T.Kernel(PB, NG, threads=BV) as (bx, g):
            tid = T.get_thread_binding(0)

            s1_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)
            if not RMS_NORM:
                s0_f = T.alloc_fragment((BV,), accum)
                cta_sum0_f = T.alloc_fragment((1,), accum)
            if not HAS_GATE:
                _g_ref = T.alloc_local((1,), g_ts)
                _g_ref[0] = Gate[0, 0, 0]
                if (bx == 0) & (g == 0) & (tid == 0):
                    DGate[0, 0, 0] = _g_ref[0]
            if RMS_NORM:
                _m_ref = T.alloc_local((1,), accum)
                _m_ref[0] = Mean[0, 0]

            dw_sh = T.alloc_shared((G,), accum)
            for ht in T.serial(NUM_TILES):
                c0 = ht * BV
                for i in T.Parallel(BV):
                    if (c0 + i) < G:
                        dw_sh[c0 + i] = 0.0
            T.sync_threads()

            r_v = T.alloc_var("int32")
            safe_r_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            rstd_v = T.alloc_var(accum)
            mean_v = T.alloc_var(accum)
            c1_v = T.alloc_var(accum)
            c0_v = T.alloc_var(accum)

            max_iters = T.ceildiv(N, PB)
            for step in T.serial(max_iters):
                r_v = bx + step * PB
                do_row_v = T.if_then_else(r_v < N, 1, 0)
                safe_r_v = T.min(r_v, N - 1)

                for _do in T.serial(do_row_v):
                    rstd_v = Rstd[safe_r_v, g]
                    mean_v = 0.0
                    if not RMS_NORM:
                        mean_v = Mean[safe_r_v, g]

                    T.fill(s1_f, 0.0)
                    if not RMS_NORM:
                        T.fill(s0_f, 0.0)
                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            safe_c = T.min(col, G - 1)
                            in_b = col < G
                            xv = T.if_then_else(in_b, T.Cast(accum, X[safe_r_v, g, safe_c]), 0.0)
                            dyv = T.if_then_else(in_b, T.Cast(accum, DY[safe_r_v, g, safe_c]), 0.0)
                            wv = T.if_then_else(in_b, T.Cast(accum, Weight[g, safe_c]), 0.0)
                            if GATE_BEFORE_NORM:
                                gv = T.if_then_else(in_b, T.Cast(accum, Gate[safe_r_v, g, safe_c]), 0.0)
                                sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                if USE_SILU:
                                    g_act = gv * sig
                                else:
                                    g_act = sig
                                uv_raw = xv * g_act
                                if RMS_NORM:
                                    uv_c = uv_raw
                                else:
                                    uv_c = T.if_then_else(in_b, uv_raw - mean_v, 0.0)
                                x_hat = uv_c * rstd_v
                                if in_b:
                                    dw_sh[col] = dw_sh[col] + dyv * x_hat
                                d_xhat = dyv * wv
                                s1_f[i] = s1_f[i] + d_xhat * x_hat
                                if not RMS_NORM:
                                    s0_f[i] = s0_f[i] + d_xhat
                            else:
                                if RMS_NORM:
                                    xc = xv
                                else:
                                    xc = T.if_then_else(in_b, xv - mean_v, 0.0)
                                x_hat = xc * rstd_v
                                if GATE_AFTER_NORM:
                                    gv = T.if_then_else(in_b, T.Cast(accum, Gate[safe_r_v, g, safe_c]), 0.0)
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    if in_b:
                                        dg_v = dyv * (wv * x_hat) * g_prime
                                        if G_IS_F32:
                                            DGate[safe_r_v, g, col] = dg_v
                                        else:
                                            DGate[safe_r_v, g, col] = T.Cast(g_ts, dg_v)
                                    dz = dyv * g_act
                                else:
                                    dz = dyv
                                if in_b:
                                    dw_sh[col] = dw_sh[col] + dz * x_hat
                                d_xhat = dz * wv
                                s1_f[i] = s1_f[i] + d_xhat * x_hat
                                if not RMS_NORM:
                                    s0_f[i] = s0_f[i] + d_xhat

                    T.reduce_sum(s1_f, cta_sum_f, dim=0, clear=True)
                    c1_v = cta_sum_f[0] / G_f
                    c0_v = 0.0
                    if not RMS_NORM:
                        T.reduce_sum(s0_f, cta_sum0_f, dim=0, clear=True)
                        c0_v = cta_sum0_f[0] / G_f

                    for ht in T.serial(NUM_TILES):
                        c0 = ht * BV
                        for i in T.Parallel(BV):
                            col = c0 + i
                            if col < G:
                                xv = T.Cast(accum, X[safe_r_v, g, col])
                                dyv = T.Cast(accum, DY[safe_r_v, g, col])
                                wv = T.Cast(accum, Weight[g, col])
                                if GATE_BEFORE_NORM:
                                    gv = T.Cast(accum, Gate[safe_r_v, g, col])
                                    sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                    if USE_SILU:
                                        g_act = gv * sig
                                        g_prime = sig * (1.0 + gv * (1.0 - sig))
                                    else:
                                        g_act = sig
                                        g_prime = sig * (1.0 - sig)
                                    uv_raw = xv * g_act
                                    if RMS_NORM:
                                        uv_c = uv_raw
                                    else:
                                        uv_c = uv_raw - mean_v
                                    x_hat = uv_c * rstd_v
                                    d_xhat = dyv * wv
                                    if RMS_NORM:
                                        du = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        du = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                    dx_v = du * g_act
                                    dg_v = du * xv * g_prime
                                    if G_IS_F32:
                                        DGate[safe_r_v, g, col] = dg_v
                                    else:
                                        DGate[safe_r_v, g, col] = T.Cast(g_ts, dg_v)
                                else:
                                    if RMS_NORM:
                                        xc = xv
                                    else:
                                        xc = xv - mean_v
                                    x_hat = xc * rstd_v
                                    if GATE_AFTER_NORM:
                                        gv = T.Cast(accum, Gate[safe_r_v, g, col])
                                        sig = 1.0 / (1.0 + T.exp(0.0 - gv))
                                        if USE_SILU:
                                            g_act = gv * sig
                                        else:
                                            g_act = sig
                                        dz = dyv * g_act
                                    else:
                                        dz = dyv
                                    d_xhat = dz * wv
                                    if RMS_NORM:
                                        dx_v = rstd_v * (d_xhat - x_hat * c1_v)
                                    else:
                                        dx_v = rstd_v * (d_xhat - c0_v - x_hat * c1_v)
                                if X_IS_F32:
                                    DX[safe_r_v, g, col] = dx_v
                                else:
                                    DX[safe_r_v, g, col] = T.Cast(x_ts, dx_v)

            T.sync_threads()
            for ht in T.serial(NUM_TILES):
                c0 = ht * BV
                for i in T.Parallel(BV):
                    col = c0 + i
                    if col < G:
                        DWPartials[bx, g, col] = dw_sh[col]

    return rms_norm_gated_bwd_gen


__all__ = (
    "TILELANG_MAX_DIM",
    "_resolve_rms_tiling",
    "_vec_width_for_group",
    "make_dw_reduce_prim_func",
    "make_rms_norm_bwd_dx_dw_prim_func",
    "make_rms_norm_fwd_prim_func",
    "make_rms_norm_gated_bwd_dx_dw_prim_func",
    "make_rms_norm_gated_fwd_prim_func",
    "resolve_num_row_blocks",
)
