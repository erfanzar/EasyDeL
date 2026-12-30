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

"""Blackwell SM100/SM103 128-bit TileLang forward & backward ``@T.prim_func`` kernels for ``GatedResidual``.

Fuses the two dominant HBM3e elementwise sites in Qwen4-MoE / Qwen4-Exp
(``80-96`` sites per microbatch over ``[32768, 4, 2048/2560]``):

1. :func:`make_gated_residual_mix_mean_fwd_prim_func` &
   :func:`make_gated_residual_mix_mean_bwd_prim_func`:
   - Full-warp 128-bit ``LDG/STG.E.128`` with non-power-of-two ``BV in {128, 160, 192, 256}``
     (100% active threads on ``H=2048/2560/3072``), multi-token CTAs (``RPC=2``),
     back-to-back multi-stream ``LDG.E.128`` MLP for ``HC=4``, and single-reciprocal
     NaN-free ``1 / (1 + exp2(-u * log2e))`` (bf16/fp16) / ``1 / (1 + exp(-u))`` (fp32).
2. :func:`make_gated_residual_inject_fwd_prim_func` &
   :func:`make_gated_residual_inject_bwd_prim_func`:
   - Forward: multi-token full-warp 128-bit kernel issuing all ``HC=4`` ``Hyper``
     loads back-to-back (5 ``LDG.E.128`` in flight) and writing all 4 streams back-to-back.
   - Backward: multi-token (``RPC=4``) full-row ``HT <= 2`` 128-bit kernel (100% active
     threads on ``H=2048/2560/3072``) reading ``(Sublayer, G[0..3])`` back-to-back,
     writing ``dSublayer``, and amortizing ONE batched bank-conflict-free SMEM reduction
     ``s_red[RPC, HC, BV + 1]`` across all ``RPC=4`` tokens (4x fewer barriers & CTAs;
     ``dHyper = G`` is returned zero-copy in ``_impl.py``).

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp`` and
    zero runtime ``if`` wrapping ``T.sync_threads()``.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

TILELANG_MAX_HC = 16
_LOG2E_F = 1.4426950408889634


def _dtype_str(dtype) -> str:
    """Convert a supported JAX/NumPy floating dtype to its TileLang string."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang gated_residual: {dtype}")
    return mapping[canonical]


def _pred_vec_layout(width: int, *dtypes, max_bv: int = 256) -> tuple[int, int, int]:
    """Return ``(vec, wv, bv)`` for 128-bit ``T.vectorized`` kernels, or ``(1, width, 0)``.

    Uses full-warp non-power-of-two ``bv in {32, 64, 128, 160, 192, 256}`` so
    production widths ``H=2048 (wv=256)``, ``H=2560 (wv=320)``, ``H=2688 (wv=336)``,
    and ``H=3072 (wv=384)`` achieve 87.5-100% active warp utilization with zero
    tiny 2-warp CTAs.
    """
    w_i = int(width)
    max_itemsize = max(int(jnp.dtype(dt).itemsize) for dt in dtypes)
    vec = 1
    if max_itemsize == 2 and (w_i % 8 == 0) and w_i >= 64:
        vec = 8
    elif (w_i % 4 == 0) and w_i >= 32:
        vec = 4
    if vec < 2:
        return 1, w_i, 0
    wv = w_i // vec
    if wv <= 32:
        bv = 32
    elif wv <= 64:
        bv = 64
    elif wv <= 128:
        bv = 128
    elif wv <= 160 and max_bv >= 160:
        bv = 160
    elif wv <= 192 and max_bv >= 192:
        bv = 192
    elif wv <= 256:
        bv = 256 if (max_bv >= 256 and wv == 256) else 128
    elif wv <= 320 and max_bv >= 160:
        bv = 160
    elif wv <= 384 and max_bv >= 192:
        bv = 192
    else:
        bv = 256 if max_bv >= 256 else 128
    return vec, wv, bv


def _select_inject_bwd_layout(wv: int) -> tuple[int, int]:
    """Return ``(bv, ht)`` for ``inject_bwd`` (``ht in {1, 2}`` full-row, else ``ht=0`` streaming)."""
    if wv <= 32:
        return 32, 1
    if wv <= 64:
        return 64, 1
    if wv <= 128:
        return 128, 1
    if wv <= 256:
        return 128, 2
    if wv <= 320:
        return 160, 2
    if wv <= 384:
        return 192, 2
    if wv <= 512:
        return 256, 2
    return 256, 0


def make_gated_residual_mix_mean_fwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    up_dtype,
    normed_dtype,
    out_dtype,
    use_fast_exp: bool = False,
):
    """Build single-launch 128-bit ``gated_residual_mix_mean`` forward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``BV > 0``):
            Inputs (0..1): ``UpLogits [N, HC, WV, VEC]``, ``Normed [N, HC, WV, VEC]``.
            Output (2): ``Out [N, WV, VEC]``.
        General scalar path (``BV == 0``):
            Inputs (0..1): ``UpLogits [N, HC, H]``, ``Normed [N, HC, H]``.
            Output (2): ``Out [N, H]``.
    """
    u_ts = _dtype_str(up_dtype)
    n_ts = _dtype_str(normed_dtype)
    o_ts = _dtype_str(out_dtype)
    accum = "float32"
    HC = int(hc_count)
    H = int(hidden)
    INV_HC_F = 1.0 / float(HC)
    USE_FAST_EXP = bool(use_fast_exp)
    NEG_LOG2E_F = -float(_LOG2E_F)
    VEC, WV, BV = _pred_vec_layout(H, up_dtype, normed_dtype, out_dtype, max_bv=256)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        H_TILES = (WV + BV - 1) // BV
        RPC = 4

        if HC == 4:

            @T.prim_func
            def gated_residual_mix_mean_fwd_hc4(
                UpLogits: T.Tensor((N, 4, WV, VEC), u_ts),
                Normed: T.Tensor((N, 4, WV, VEC), n_ts),
                Out: T.Tensor((N, WV, VEC), o_ts),
            ):
                with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                    tid = T.get_thread_binding(0)
                    v_idx = bx * BV + tid

                    u0 = T.alloc_local((VEC,), u_ts)
                    n0 = T.alloc_local((VEC,), n_ts)
                    u1 = T.alloc_local((VEC,), u_ts)
                    n1 = T.alloc_local((VEC,), n_ts)
                    acc_loc = T.alloc_local((VEC,), accum)
                    out_loc = T.alloc_local((VEC,), o_ts)
                    t_v = T.alloc_var("int32")
                    acc_v = T.alloc_var(accum)
                    uv = T.alloc_var(accum)
                    sv = T.alloc_var(accum)

                    if v_idx < WV:
                        for r_off in T.serial(RPC):
                            t_v = bt * RPC + r_off
                            if t_v < N:
                                # Pair 0 (streams 0, 1): 4 back-to-back LDG.E.128, ~34 regs/thread.
                                for e in T.vectorized(VEC):
                                    u0[e] = UpLogits[t_v, 0, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n0[e] = Normed[t_v, 0, v_idx, e]
                                for e in T.vectorized(VEC):
                                    u1[e] = UpLogits[t_v, 1, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n1[e] = Normed[t_v, 1, v_idx, e]

                                for e in T.unroll(VEC):
                                    uv = T.Cast(accum, u0[e])
                                    if USE_FAST_EXP:
                                        sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                    else:
                                        sv = 1.0 / (1.0 + T.exp(-uv))
                                    acc_v = sv * T.Cast(accum, n0[e])

                                    uv = T.Cast(accum, u1[e])
                                    if USE_FAST_EXP:
                                        sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                    else:
                                        sv = 1.0 / (1.0 + T.exp(-uv))
                                    acc_loc[e] = acc_v + sv * T.Cast(accum, n1[e])

                                # Pair 1 (streams 2, 3): 4 back-to-back LDG.E.128 -> scale & store.
                                for e in T.vectorized(VEC):
                                    u0[e] = UpLogits[t_v, 2, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n0[e] = Normed[t_v, 2, v_idx, e]
                                for e in T.vectorized(VEC):
                                    u1[e] = UpLogits[t_v, 3, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n1[e] = Normed[t_v, 3, v_idx, e]

                                for e in T.unroll(VEC):
                                    uv = T.Cast(accum, u0[e])
                                    if USE_FAST_EXP:
                                        sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                    else:
                                        sv = 1.0 / (1.0 + T.exp(-uv))
                                    acc_v = acc_loc[e] + sv * T.Cast(accum, n0[e])

                                    uv = T.Cast(accum, u1[e])
                                    if USE_FAST_EXP:
                                        sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                    else:
                                        sv = 1.0 / (1.0 + T.exp(-uv))
                                    acc_v = acc_v + sv * T.Cast(accum, n1[e])

                                    out_loc[e] = T.Cast(o_ts, acc_v * 0.25)

                                for e in T.vectorized(VEC):
                                    Out[t_v, v_idx, e] = out_loc[e]

            return gated_residual_mix_mean_fwd_hc4

        @T.prim_func
        def gated_residual_mix_mean_fwd_vec(
            UpLogits: T.Tensor((N, HC, WV, VEC), u_ts),
            Normed: T.Tensor((N, HC, WV, VEC), n_ts),
            Out: T.Tensor((N, WV, VEC), o_ts),
        ):
            with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                tid = T.get_thread_binding(0)
                v_idx = bx * BV + tid

                u_loc = T.alloc_local((VEC,), u_ts)
                n_loc = T.alloc_local((VEC,), n_ts)
                acc_loc = T.alloc_local((VEC,), accum)
                out_loc = T.alloc_local((VEC,), o_ts)
                t_v = T.alloc_var("int32")
                u_v = T.alloc_var(accum)
                sig_v = T.alloc_var(accum)

                if v_idx < WV:
                    for r_off in T.unroll(RPC):
                        t_v = bt * RPC + r_off
                        if t_v < N:
                            for e in T.unroll(VEC):
                                acc_loc[e] = 0.0
                            for c in T.unroll(HC):
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpLogits[t_v, c, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n_loc[e] = Normed[t_v, c, v_idx, e]
                                for e in T.unroll(VEC):
                                    u_v = T.Cast(accum, u_loc[e])
                                    if USE_FAST_EXP:
                                        sig_v = 1.0 / (1.0 + T.exp2(u_v * NEG_LOG2E_F))
                                    else:
                                        sig_v = 1.0 / (1.0 + T.exp(-u_v))
                                    acc_loc[e] = acc_loc[e] + sig_v * T.Cast(accum, n_loc[e])
                            for e in T.unroll(VEC):
                                out_loc[e] = T.Cast(o_ts, acc_loc[e] * INV_HC_F)
                            for e in T.vectorized(VEC):
                                Out[t_v, v_idx, e] = out_loc[e]

        return gated_residual_mix_mean_fwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)

    @T.prim_func
    def gated_residual_mix_mean_fwd_gen(
        UpLogits: T.Tensor((N, HC, H), u_ts),
        Normed: T.Tensor((N, HC, H), n_ts),
        Out: T.Tensor((N, H), o_ts),
    ):
        with T.Kernel(N, T.ceildiv(H, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            acc_v = T.alloc_var(accum)
            u_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)

            if col < H:
                acc_v = 0.0
                for c in T.unroll(HC):
                    u_v = T.Cast(accum, UpLogits[t, c, col])
                    if USE_FAST_EXP:
                        sig_v = 1.0 / (1.0 + T.exp2(u_v * NEG_LOG2E_F))
                    else:
                        sig_v = 1.0 / (1.0 + T.exp(-u_v))
                    acc_v = acc_v + sig_v * T.Cast(accum, Normed[t, c, col])
                Out[t, col] = T.Cast(o_ts, acc_v * INV_HC_F)

    return gated_residual_mix_mean_fwd_gen


def make_gated_residual_mix_mean_bwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    up_dtype,
    normed_dtype,
    dy_dtype,
    use_fast_exp: bool = False,
):
    """Build single-launch 128-bit ``gated_residual_mix_mean`` backward ``@T.prim_func``.

    Reads ``(UpLogits, Normed, dOut)`` ONCE, evaluates single-reciprocal ``sigmoid``
    ONCE with paired-stream ``LDG.E.128`` MLP, and writes BOTH ``dUpLogits`` and
    ``dNormed`` simultaneously via 128-bit ``STG.E.128``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``UpLogits``, ``Normed``, ``dOut``.
        Outputs (3..4): ``dUpLogits``, ``dNormed``.
    """
    u_ts = _dtype_str(up_dtype)
    n_ts = _dtype_str(normed_dtype)
    g_ts = _dtype_str(dy_dtype)
    accum = "float32"
    HC = int(hc_count)
    H = int(hidden)
    INV_HC_F = 1.0 / float(HC)
    USE_FAST_EXP = bool(use_fast_exp)
    NEG_LOG2E_F = -float(_LOG2E_F)
    VEC, WV, BV = _pred_vec_layout(H, up_dtype, normed_dtype, dy_dtype, max_bv=256)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        H_TILES = (WV + BV - 1) // BV
        RPC = 2

        if HC == 4:

            @T.prim_func
            def gated_residual_mix_mean_bwd_hc4(
                UpLogits: T.Tensor((N, 4, WV, VEC), u_ts),
                Normed: T.Tensor((N, 4, WV, VEC), n_ts),
                dOut: T.Tensor((N, WV, VEC), g_ts),
                dUpLogits: T.Tensor((N, 4, WV, VEC), u_ts),
                dNormed: T.Tensor((N, 4, WV, VEC), n_ts),
            ):
                with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                    tid = T.get_thread_binding(0)
                    v_idx = bx * BV + tid

                    g_loc = T.alloc_local((VEC,), g_ts)
                    gv_loc = T.alloc_local((VEC,), accum)
                    u0 = T.alloc_local((VEC,), u_ts)
                    n0 = T.alloc_local((VEC,), n_ts)
                    u1 = T.alloc_local((VEC,), u_ts)
                    n1 = T.alloc_local((VEC,), n_ts)
                    du0 = T.alloc_local((VEC,), u_ts)
                    dn0 = T.alloc_local((VEC,), n_ts)
                    du1 = T.alloc_local((VEC,), u_ts)
                    dn1 = T.alloc_local((VEC,), n_ts)
                    t_v = T.alloc_var("int32")
                    uv = T.alloc_var(accum)
                    sv = T.alloc_var(accum)
                    gs = T.alloc_var(accum)

                    if v_idx < WV:
                        for r_off in T.unroll(RPC):
                            t_v = bt * RPC + r_off
                            if t_v < N:
                                for e in T.vectorized(VEC):
                                    g_loc[e] = dOut[t_v, v_idx, e]
                                for e in T.unroll(VEC):
                                    gv_loc[e] = T.Cast(accum, g_loc[e]) * 0.25

                                # Process streams in pairs (4 back-to-back LDG.E.128, ~40 regs/thread).
                                for p in T.unroll(2):
                                    c0 = p * 2
                                    c1 = c0 + 1
                                    for e in T.vectorized(VEC):
                                        u0[e] = UpLogits[t_v, c0, v_idx, e]
                                    for e in T.vectorized(VEC):
                                        n0[e] = Normed[t_v, c0, v_idx, e]
                                    for e in T.vectorized(VEC):
                                        u1[e] = UpLogits[t_v, c1, v_idx, e]
                                    for e in T.vectorized(VEC):
                                        n1[e] = Normed[t_v, c1, v_idx, e]

                                    for e in T.unroll(VEC):
                                        uv = T.Cast(accum, u0[e])
                                        if USE_FAST_EXP:
                                            sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                        else:
                                            sv = 1.0 / (1.0 + T.exp(-uv))
                                        gs = gv_loc[e] * sv
                                        dn0[e] = T.Cast(n_ts, gs)
                                        du0[e] = T.Cast(u_ts, gs * (1.0 - sv) * T.Cast(accum, n0[e]))

                                        uv = T.Cast(accum, u1[e])
                                        if USE_FAST_EXP:
                                            sv = 1.0 / (1.0 + T.exp2(uv * NEG_LOG2E_F))
                                        else:
                                            sv = 1.0 / (1.0 + T.exp(-uv))
                                        gs = gv_loc[e] * sv
                                        dn1[e] = T.Cast(n_ts, gs)
                                        du1[e] = T.Cast(u_ts, gs * (1.0 - sv) * T.Cast(accum, n1[e]))

                                    for e in T.vectorized(VEC):
                                        dUpLogits[t_v, c0, v_idx, e] = du0[e]
                                    for e in T.vectorized(VEC):
                                        dNormed[t_v, c0, v_idx, e] = dn0[e]
                                    for e in T.vectorized(VEC):
                                        dUpLogits[t_v, c1, v_idx, e] = du1[e]
                                    for e in T.vectorized(VEC):
                                        dNormed[t_v, c1, v_idx, e] = dn1[e]

            return gated_residual_mix_mean_bwd_hc4

        @T.prim_func
        def gated_residual_mix_mean_bwd_vec(
            UpLogits: T.Tensor((N, HC, WV, VEC), u_ts),
            Normed: T.Tensor((N, HC, WV, VEC), n_ts),
            dOut: T.Tensor((N, WV, VEC), g_ts),
            dUpLogits: T.Tensor((N, HC, WV, VEC), u_ts),
            dNormed: T.Tensor((N, HC, WV, VEC), n_ts),
        ):
            with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                tid = T.get_thread_binding(0)
                v_idx = bx * BV + tid

                g_loc = T.alloc_local((VEC,), g_ts)
                u_loc = T.alloc_local((VEC,), u_ts)
                n_loc = T.alloc_local((VEC,), n_ts)
                du_loc = T.alloc_local((VEC,), u_ts)
                dn_loc = T.alloc_local((VEC,), n_ts)
                gv_loc = T.alloc_local((VEC,), accum)
                t_v = T.alloc_var("int32")
                u_v = T.alloc_var(accum)
                sig_v = T.alloc_var(accum)
                gs_v = T.alloc_var(accum)

                if v_idx < WV:
                    for r_off in T.unroll(RPC):
                        t_v = bt * RPC + r_off
                        if t_v < N:
                            for e in T.vectorized(VEC):
                                g_loc[e] = dOut[t_v, v_idx, e]
                            for e in T.unroll(VEC):
                                gv_loc[e] = T.Cast(accum, g_loc[e]) * INV_HC_F

                            for c in T.unroll(HC):
                                for e in T.vectorized(VEC):
                                    u_loc[e] = UpLogits[t_v, c, v_idx, e]
                                for e in T.vectorized(VEC):
                                    n_loc[e] = Normed[t_v, c, v_idx, e]
                                for e in T.unroll(VEC):
                                    u_v = T.Cast(accum, u_loc[e])
                                    if USE_FAST_EXP:
                                        sig_v = 1.0 / (1.0 + T.exp2(u_v * NEG_LOG2E_F))
                                    else:
                                        sig_v = 1.0 / (1.0 + T.exp(-u_v))
                                    gs_v = gv_loc[e] * sig_v
                                    dn_loc[e] = T.Cast(n_ts, gs_v)
                                    du_loc[e] = T.Cast(u_ts, gs_v * (1.0 - sig_v) * T.Cast(accum, n_loc[e]))
                                for e in T.vectorized(VEC):
                                    dUpLogits[t_v, c, v_idx, e] = du_loc[e]
                                for e in T.vectorized(VEC):
                                    dNormed[t_v, c, v_idx, e] = dn_loc[e]

        return gated_residual_mix_mean_bwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)

    @T.prim_func
    def gated_residual_mix_mean_bwd_gen(
        UpLogits: T.Tensor((N, HC, H), u_ts),
        Normed: T.Tensor((N, HC, H), n_ts),
        dOut: T.Tensor((N, H), g_ts),
        dUpLogits: T.Tensor((N, HC, H), u_ts),
        dNormed: T.Tensor((N, HC, H), n_ts),
    ):
        with T.Kernel(N, T.ceildiv(H, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            gv = T.alloc_var(accum)
            u_v = T.alloc_var(accum)
            sig_v = T.alloc_var(accum)
            gs_v = T.alloc_var(accum)

            if col < H:
                gv = T.Cast(accum, dOut[t, col]) * INV_HC_F
                for c in T.unroll(HC):
                    u_v = T.Cast(accum, UpLogits[t, c, col])
                    if USE_FAST_EXP:
                        sig_v = 1.0 / (1.0 + T.exp2(u_v * NEG_LOG2E_F))
                    else:
                        sig_v = 1.0 / (1.0 + T.exp(-u_v))
                    gs_v = gv * sig_v
                    dNormed[t, c, col] = T.Cast(n_ts, gs_v)
                    dUpLogits[t, c, col] = T.Cast(u_ts, gs_v * (1.0 - sig_v) * T.Cast(accum, Normed[t, c, col]))

    return gated_residual_mix_mean_bwd_gen


def make_gated_residual_inject_fwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    x_dtype,
    y_dtype,
    w_dtype,
    out_dtype,
):
    """Build single-launch 128-bit ``gated_residual_inject`` forward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``BV > 0``):
            Inputs (0..2): ``Hyper [N, HC, WV, VEC]``, ``Sublayer [N, WV, VEC]``, ``Weights [N, HC]``.
            Output (3): ``Out [N, HC, WV, VEC]``.
        General scalar path (``BV == 0``):
            Inputs (0..2): ``Hyper [N, HC, H]``, ``Sublayer [N, H]``, ``Weights [N, HC]``.
            Output (3): ``Out [N, HC, H]``.
    """
    x_ts = _dtype_str(x_dtype)
    y_ts = _dtype_str(y_dtype)
    w_ts = _dtype_str(w_dtype)
    o_ts = _dtype_str(out_dtype)
    accum = "float32"
    HC = int(hc_count)
    H = int(hidden)
    VEC, WV, BV = _pred_vec_layout(H, x_dtype, y_dtype, out_dtype, max_bv=256)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        H_TILES = (WV + BV - 1) // BV
        RPC = 4

        if HC == 4:

            @T.prim_func
            def gated_residual_inject_fwd_hc4(
                Hyper: T.Tensor((N, 4, WV, VEC), x_ts),
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, 4), w_ts),
                Out: T.Tensor((N, 4, WV, VEC), o_ts),
            ):
                with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                    tid = T.get_thread_binding(0)
                    v_idx = bx * BV + tid

                    y_loc = T.alloc_local((VEC,), y_ts)
                    x0 = T.alloc_local((VEC,), x_ts)
                    x1 = T.alloc_local((VEC,), x_ts)
                    x2 = T.alloc_local((VEC,), x_ts)
                    x3 = T.alloc_local((VEC,), x_ts)
                    o_loc = T.alloc_local((VEC,), o_ts)
                    t_v = T.alloc_var("int32")
                    w0 = T.alloc_var(accum)
                    w1 = T.alloc_var(accum)
                    w2 = T.alloc_var(accum)
                    w3 = T.alloc_var(accum)

                    if v_idx < WV:
                        for r_off in T.unroll(RPC):
                            t_v = bt * RPC + r_off
                            if t_v < N:
                                w0 = T.Cast(accum, Weights[t_v, 0])
                                w1 = T.Cast(accum, Weights[t_v, 1])
                                w2 = T.Cast(accum, Weights[t_v, 2])
                                w3 = T.Cast(accum, Weights[t_v, 3])
                                # 5 back-to-back 128-bit LDG.E.128 loads in flight (~26 regs/thread).
                                for e in T.vectorized(VEC):
                                    y_loc[e] = Sublayer[t_v, v_idx, e]
                                for e in T.vectorized(VEC):
                                    x0[e] = Hyper[t_v, 0, v_idx, e]
                                for e in T.vectorized(VEC):
                                    x1[e] = Hyper[t_v, 1, v_idx, e]
                                for e in T.vectorized(VEC):
                                    x2[e] = Hyper[t_v, 2, v_idx, e]
                                for e in T.vectorized(VEC):
                                    x3[e] = Hyper[t_v, 3, v_idx, e]

                                for e in T.unroll(VEC):
                                    o_loc[e] = T.Cast(o_ts, T.Cast(accum, x0[e]) + T.Cast(accum, y_loc[e]) * w0)
                                for e in T.vectorized(VEC):
                                    Out[t_v, 0, v_idx, e] = o_loc[e]

                                for e in T.unroll(VEC):
                                    o_loc[e] = T.Cast(o_ts, T.Cast(accum, x1[e]) + T.Cast(accum, y_loc[e]) * w1)
                                for e in T.vectorized(VEC):
                                    Out[t_v, 1, v_idx, e] = o_loc[e]

                                for e in T.unroll(VEC):
                                    o_loc[e] = T.Cast(o_ts, T.Cast(accum, x2[e]) + T.Cast(accum, y_loc[e]) * w2)
                                for e in T.vectorized(VEC):
                                    Out[t_v, 2, v_idx, e] = o_loc[e]

                                for e in T.unroll(VEC):
                                    o_loc[e] = T.Cast(o_ts, T.Cast(accum, x3[e]) + T.Cast(accum, y_loc[e]) * w3)
                                for e in T.vectorized(VEC):
                                    Out[t_v, 3, v_idx, e] = o_loc[e]

            return gated_residual_inject_fwd_hc4

        @T.prim_func
        def gated_residual_inject_fwd_vec(
            Hyper: T.Tensor((N, HC, WV, VEC), x_ts),
            Sublayer: T.Tensor((N, WV, VEC), y_ts),
            Weights: T.Tensor((N, HC), w_ts),
            Out: T.Tensor((N, HC, WV, VEC), o_ts),
        ):
            with T.Kernel(T.ceildiv(N, RPC), H_TILES, threads=BV) as (bt, bx):
                tid = T.get_thread_binding(0)
                v_idx = bx * BV + tid

                y_loc = T.alloc_local((VEC,), y_ts)
                x_loc = T.alloc_local((VEC,), x_ts)
                out_loc = T.alloc_local((VEC,), o_ts)
                t_v = T.alloc_var("int32")
                wc = T.alloc_var(accum)

                if v_idx < WV:
                    for r_off in T.unroll(RPC):
                        t_v = bt * RPC + r_off
                        if t_v < N:
                            for e in T.vectorized(VEC):
                                y_loc[e] = Sublayer[t_v, v_idx, e]
                            for c in T.unroll(HC):
                                wc = T.Cast(accum, Weights[t_v, c])
                                for e in T.vectorized(VEC):
                                    x_loc[e] = Hyper[t_v, c, v_idx, e]
                                for e in T.unroll(VEC):
                                    out_loc[e] = T.Cast(o_ts, T.Cast(accum, x_loc[e]) + T.Cast(accum, y_loc[e]) * wc)
                                for e in T.vectorized(VEC):
                                    Out[t_v, c, v_idx, e] = out_loc[e]

        return gated_residual_inject_fwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)

    @T.prim_func
    def gated_residual_inject_fwd_gen(
        Hyper: T.Tensor((N, HC, H), x_ts),
        Sublayer: T.Tensor((N, H), y_ts),
        Weights: T.Tensor((N, HC), w_ts),
        Out: T.Tensor((N, HC, H), o_ts),
    ):
        with T.Kernel(N, T.ceildiv(H, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            yv = T.alloc_var(accum)
            wc = T.alloc_var(accum)

            if col < H:
                yv = T.Cast(accum, Sublayer[t, col])
                for c in T.unroll(HC):
                    wc = T.Cast(accum, Weights[t, c])
                    Out[t, c, col] = T.Cast(o_ts, T.Cast(accum, Hyper[t, c, col]) + yv * wc)

    return gated_residual_inject_fwd_gen


def make_gated_residual_inject_bwd_prim_func(
    *,
    hc_count: int,
    hidden: int,
    y_dtype,
    w_dtype,
    g_dtype,
):
    """Build single-launch 128-bit ``gated_residual_inject`` backward ``@T.prim_func``.

    For ``HC == 4`` and ``WV <= 512`` (covering all production models up to ``H=4096``
    bf16), uses multi-token (``RPC=4``) full-row ``HT <= 2`` CTAs with non-power-of-two
    ``BV in {32, 64, 128, 160, 192, 256}`` (100% active threads on ``H=2048/2560/3072``),
    5 back-to-back ``LDG.E.128`` loads per tile, and ONE batched bank-conflict-free
    SMEM reduction ``s_red[RPC, 4, BV + 1]`` across all 4 tokens.
    (``dHyper = G`` is returned zero-copy in ``_impl.py``.)

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``Sublayer``, ``Weights [N, HC]``, ``G``.
        Outputs (3..4): ``dSublayer``, ``dWeights [N, HC]``.
    """
    y_ts = _dtype_str(y_dtype)
    w_ts = _dtype_str(w_dtype)
    g_ts = _dtype_str(g_dtype)
    accum = "float32"
    HC = int(hc_count)
    H = int(hidden)
    VEC, WV, BV_RAW = _pred_vec_layout(H, y_dtype, g_dtype, max_bv=256)
    N = tilelang_dynamic("N", "int32")

    if BV_RAW > 0:
        BV, HT = _select_inject_bwd_layout(WV)
        RED_POW2 = 1 << (BV - 1).bit_length()
        RED_STEPS = RED_POW2.bit_length() - 1

        if HC == 4 and HT in (1, 2):
            RPC = 4
            NUM_WARPS = BV // 32
            HAS_T1 = HT == 2

            @T.prim_func
            def gated_residual_inject_bwd_hc4_full(
                Sublayer: T.Tensor((N, WV, VEC), y_ts),
                Weights: T.Tensor((N, 4), w_ts),
                G: T.Tensor((N, 4, WV, VEC), g_ts),
                dSublayer: T.Tensor((N, WV, VEC), y_ts),
                dWeights: T.Tensor((N, 4), w_ts),
            ):
                with T.Kernel(T.ceildiv(N, RPC * 2), threads=BV) as (bt,):
                    tid = T.get_thread_binding(0)
                    v_col0 = tid
                    if HAS_T1:
                        v_col1 = BV + tid

                    s_red = T.alloc_shared((RPC, 4, BV), accum)
                    s_w0 = T.alloc_shared((RPC, 4, 33), accum)
                    y_loc = T.alloc_local((VEC,), y_ts)
                    g0 = T.alloc_local((VEC,), g_ts)
                    g1 = T.alloc_local((VEC,), g_ts)
                    g2 = T.alloc_local((VEC,), g_ts)
                    g3 = T.alloc_local((VEC,), g_ts)
                    dy_out = T.alloc_local((VEC,), y_ts)

                    t_base = T.alloc_var("int32")
                    t_v = T.alloc_var("int32")
                    w0 = T.alloc_var(accum)
                    w1 = T.alloc_var(accum)
                    w2 = T.alloc_var(accum)
                    w3 = T.alloc_var(accum)
                    aw0 = T.alloc_var(accum)
                    aw1 = T.alloc_var(accum)
                    aw2 = T.alloc_var(accum)
                    aw3 = T.alloc_var(accum)
                    yv = T.alloc_var(accum)
                    gv0 = T.alloc_var(accum)
                    gv1 = T.alloc_var(accum)
                    gv2 = T.alloc_var(accum)
                    gv3 = T.alloc_var(accum)
                    a0 = T.alloc_var(accum)
                    a1 = T.alloc_var(accum)
                    a2 = T.alloc_var(accum)
                    a3 = T.alloc_var(accum)

                    for b_it in T.serial(2):
                        t_base = bt * (RPC * 2) + b_it * RPC
                        for r_off in T.unroll(RPC):
                            t_v = t_base + r_off
                            aw0 = 0.0
                            aw1 = 0.0
                            aw2 = 0.0
                            aw3 = 0.0
                            if t_v < N:
                                w0 = T.Cast(accum, Weights[t_v, 0])
                                w1 = T.Cast(accum, Weights[t_v, 1])
                                w2 = T.Cast(accum, Weights[t_v, 2])
                                w3 = T.Cast(accum, Weights[t_v, 3])

                                if v_col0 < WV:
                                    for e in T.vectorized(VEC):
                                        y_loc[e] = Sublayer[t_v, v_col0, e]
                                    for e in T.vectorized(VEC):
                                        g0[e] = G[t_v, 0, v_col0, e]
                                    for e in T.vectorized(VEC):
                                        g1[e] = G[t_v, 1, v_col0, e]
                                    for e in T.vectorized(VEC):
                                        g2[e] = G[t_v, 2, v_col0, e]
                                    for e in T.vectorized(VEC):
                                        g3[e] = G[t_v, 3, v_col0, e]
                                    for e in T.unroll(VEC):
                                        yv = T.Cast(accum, y_loc[e])
                                        gv0 = T.Cast(accum, g0[e])
                                        gv1 = T.Cast(accum, g1[e])
                                        gv2 = T.Cast(accum, g2[e])
                                        gv3 = T.Cast(accum, g3[e])
                                        aw0 = aw0 + gv0 * yv
                                        aw1 = aw1 + gv1 * yv
                                        aw2 = aw2 + gv2 * yv
                                        aw3 = aw3 + gv3 * yv
                                        dy_out[e] = T.Cast(y_ts, gv0 * w0 + gv1 * w1 + gv2 * w2 + gv3 * w3)
                                    for e in T.vectorized(VEC):
                                        dSublayer[t_v, v_col0, e] = dy_out[e]

                                if HAS_T1:
                                    if v_col1 < WV:
                                        for e in T.vectorized(VEC):
                                            y_loc[e] = Sublayer[t_v, v_col1, e]
                                        for e in T.vectorized(VEC):
                                            g0[e] = G[t_v, 0, v_col1, e]
                                        for e in T.vectorized(VEC):
                                            g1[e] = G[t_v, 1, v_col1, e]
                                        for e in T.vectorized(VEC):
                                            g2[e] = G[t_v, 2, v_col1, e]
                                        for e in T.vectorized(VEC):
                                            g3[e] = G[t_v, 3, v_col1, e]
                                        for e in T.unroll(VEC):
                                            yv = T.Cast(accum, y_loc[e])
                                            gv0 = T.Cast(accum, g0[e])
                                            gv1 = T.Cast(accum, g1[e])
                                            gv2 = T.Cast(accum, g2[e])
                                            gv3 = T.Cast(accum, g3[e])
                                            aw0 = aw0 + gv0 * yv
                                            aw1 = aw1 + gv1 * yv
                                            aw2 = aw2 + gv2 * yv
                                            aw3 = aw3 + gv3 * yv
                                            dy_out[e] = T.Cast(y_ts, gv0 * w0 + gv1 * w1 + gv2 * w2 + gv3 * w3)
                                        for e in T.vectorized(VEC):
                                            dSublayer[t_v, v_col1, e] = dy_out[e]

                            s_red[r_off, 0, tid] = aw0
                            s_red[r_off, 1, tid] = aw1
                            s_red[r_off, 2, tid] = aw2
                            s_red[r_off, 3, tid] = aw3

                        # 2-barrier warp-strided parallel reduction (replaces 9-barrier binary tree).
                        T.sync_threads()
                        if BV >= 128:
                            if tid < 128:
                                rr = tid // 32
                                ll = tid - rr * 32
                                a0 = 0.0
                                a1 = 0.0
                                a2 = 0.0
                                a3 = 0.0
                                for w_i in T.unroll(NUM_WARPS):
                                    a0 = a0 + s_red[rr, 0, w_i * 32 + ll]
                                    a1 = a1 + s_red[rr, 1, w_i * 32 + ll]
                                    a2 = a2 + s_red[rr, 2, w_i * 32 + ll]
                                    a3 = a3 + s_red[rr, 3, w_i * 32 + ll]
                                s_w0[rr, 0, ll] = a0
                                s_w0[rr, 1, ll] = a1
                                s_w0[rr, 2, ll] = a2
                                s_w0[rr, 3, ll] = a3
                        elif BV == 64:
                            if tid < 64:
                                half = tid // 32
                                ll = tid - half * 32
                                for r_k in T.unroll(2):
                                    rr = half * 2 + r_k
                                    s_w0[rr, 0, ll] = s_red[rr, 0, ll] + s_red[rr, 0, 32 + ll]
                                    s_w0[rr, 1, ll] = s_red[rr, 1, ll] + s_red[rr, 1, 32 + ll]
                                    s_w0[rr, 2, ll] = s_red[rr, 2, ll] + s_red[rr, 2, 32 + ll]
                                    s_w0[rr, 3, ll] = s_red[rr, 3, ll] + s_red[rr, 3, 32 + ll]
                        else:
                            for rr in T.unroll(RPC):
                                s_w0[rr, 0, tid] = s_red[rr, 0, tid]
                                s_w0[rr, 1, tid] = s_red[rr, 1, tid]
                                s_w0[rr, 2, tid] = s_red[rr, 2, tid]
                                s_w0[rr, 3, tid] = s_red[rr, 3, tid]
                        T.sync_threads()

                        if tid < (RPC * 4):
                            out_r = tid >> 2
                            out_c = tid & 3
                            if (t_base + out_r) < N:
                                a0 = 0.0
                                a1 = 0.0
                                a2 = 0.0
                                a3 = 0.0
                                for k in T.unroll(8):
                                    a0 = a0 + s_w0[out_r, out_c, k * 4 + 0]
                                    a1 = a1 + s_w0[out_r, out_c, k * 4 + 1]
                                    a2 = a2 + s_w0[out_r, out_c, k * 4 + 2]
                                    a3 = a3 + s_w0[out_r, out_c, k * 4 + 3]
                                dWeights[t_base + out_r, out_c] = T.Cast(w_ts, (a0 + a1) + (a2 + a3))

            return gated_residual_inject_bwd_hc4_full

        NUM_TILES = (WV + BV - 1) // BV

        @T.prim_func
        def gated_residual_inject_bwd_vec(
            Sublayer: T.Tensor((N, WV, VEC), y_ts),
            Weights: T.Tensor((N, HC), w_ts),
            G: T.Tensor((N, HC, WV, VEC), g_ts),
            dSublayer: T.Tensor((N, WV, VEC), y_ts),
            dWeights: T.Tensor((N, HC), w_ts),
        ):
            with T.Kernel(N, threads=BV) as (t,):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((HC, BV + 1), accum)
                w_loc = T.alloc_local((HC,), accum)
                acc_w = T.alloc_local((HC,), accum)
                y_loc = T.alloc_local((VEC,), y_ts)
                g_loc = T.alloc_local((VEC,), g_ts)
                dy_acc = T.alloc_local((VEC,), accum)
                dy_out = T.alloc_local((VEC,), y_ts)
                gv = T.alloc_var(accum)

                for c in T.unroll(HC):
                    w_loc[c] = T.Cast(accum, Weights[t, c])
                    acc_w[c] = 0.0

                for ht in T.serial(NUM_TILES):
                    v_idx = ht * BV + tid
                    if v_idx < WV:
                        for e in T.vectorized(VEC):
                            y_loc[e] = Sublayer[t, v_idx, e]
                        for e in T.unroll(VEC):
                            dy_acc[e] = 0.0
                        for c in T.unroll(HC):
                            for e in T.vectorized(VEC):
                                g_loc[e] = G[t, c, v_idx, e]
                            for e in T.unroll(VEC):
                                gv = T.Cast(accum, g_loc[e])
                                dy_acc[e] = dy_acc[e] + gv * w_loc[c]
                                acc_w[c] = acc_w[c] + gv * T.Cast(accum, y_loc[e])
                        for e in T.unroll(VEC):
                            dy_out[e] = T.Cast(y_ts, dy_acc[e])
                        for e in T.vectorized(VEC):
                            dSublayer[t, v_idx, e] = dy_out[e]

                for c in T.unroll(HC):
                    s_red[c, tid] = acc_w[c]
                T.sync_threads()

                for shift in T.unroll(RED_STEPS):
                    stride = 1 << ((RED_STEPS - 1) - shift)
                    if (tid < stride) & (tid + stride < BV):
                        for c in T.unroll(HC):
                            s_red[c, tid] = s_red[c, tid] + s_red[c, tid + stride]
                    T.sync_threads()

                if tid < HC:
                    dWeights[t, tid] = T.Cast(w_ts, s_red[tid, 0])

        return gated_residual_inject_bwd_vec

    BV = 128 if H >= 128 else (64 if H >= 64 else 32)
    NUM_TILES = (H + BV - 1) // BV
    RED_POW2 = 1 << (BV - 1).bit_length()
    RED_STEPS = RED_POW2.bit_length() - 1

    @T.prim_func
    def gated_residual_inject_bwd_gen(
        Sublayer: T.Tensor((N, H), y_ts),
        Weights: T.Tensor((N, HC), w_ts),
        G: T.Tensor((N, HC, H), g_ts),
        dSublayer: T.Tensor((N, H), y_ts),
        dWeights: T.Tensor((N, HC), w_ts),
    ):
        with T.Kernel(N, threads=BV) as (t,):
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((HC, BV + 1), accum)
            w_loc = T.alloc_local((HC,), accum)
            acc_w = T.alloc_local((HC,), accum)
            yv = T.alloc_var(accum)
            gv = T.alloc_var(accum)
            dy_v = T.alloc_var(accum)

            for c in T.unroll(HC):
                w_loc[c] = T.Cast(accum, Weights[t, c])
                acc_w[c] = 0.0

            for ht in T.serial(NUM_TILES):
                col = ht * BV + tid
                if col < H:
                    yv = T.Cast(accum, Sublayer[t, col])
                    dy_v = 0.0
                    for c in T.unroll(HC):
                        gv = T.Cast(accum, G[t, c, col])
                        dy_v = dy_v + gv * w_loc[c]
                        acc_w[c] = acc_w[c] + gv * yv
                    dSublayer[t, col] = T.Cast(y_ts, dy_v)

            for c in T.unroll(HC):
                s_red[c, tid] = acc_w[c]
            T.sync_threads()

            for shift in T.unroll(RED_STEPS):
                stride = 1 << ((RED_STEPS - 1) - shift)
                if (tid < stride) & (tid + stride < BV):
                    for c in T.unroll(HC):
                        s_red[c, tid] = s_red[c, tid] + s_red[c, tid + stride]
                T.sync_threads()

            if tid < HC:
                dWeights[t, tid] = T.Cast(w_ts, s_red[tid, 0])

    return gated_residual_inject_bwd_gen


__all__ = (
    "TILELANG_MAX_HC",
    "_dtype_str",
    "_pred_vec_layout",
    "make_gated_residual_inject_bwd_prim_func",
    "make_gated_residual_inject_fwd_prim_func",
    "make_gated_residual_mix_mean_bwd_prim_func",
    "make_gated_residual_mix_mean_fwd_prim_func",
)
