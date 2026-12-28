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

"""Pure TileLang Blackwell SM100/SM103 GPU kernels for MoE row gather & gather-sum.

Implements two fused bandwidth-saturating operations for NVIDIA GPUs:

1. ``moe_row_gather`` (plain gather, optional per-row fp32 ``scale``, optional
   single-pass fused fp32 row ``dot_with`` reduction, optional ``valid_rows``
   prefix clamping, and optional ``out_dtype`` cast including ``int8``):
   - **128-bit vectorized fast path** when ``hidden % VEC == 0`` and
     ``hidden >= 2 * VEC`` (``VEC = 8`` for bf16/fp16, ``VEC = 4`` for fp32):
     reshapes row-major ``[N, H]`` zero-copy to ``[N, H // VEC, VEC]`` so the
     innermost ``VEC`` dimension is statically exact and 16-byte aligned even on
     hidden dimensions like ``2688`` (Nemotron 3.5) or ``2304`` (GLM-5.3-Flash).
     Issues pure 128-bit ``LDG.E.128`` / ``STG.E.128`` via ``T.copy`` into
     register fragments with zero shared memory and zero CTA barriers on the
     non-dot path, and a single end-of-row warp-shuffle ``T.reduce_sum`` on the
     fused ``dot_with`` path.
   - **General fallback** for unaligned / tiny ``hidden`` using coalesced
     ``tid``-strided loops and a 5-step warp tree reduction in bank-padded SMEM.

2. ``moe_row_gather_sum`` (fused unsort + optional ``skip_negative`` dead-slot
   skipping + fp32 weighted top-K reduction + single cast to ``out_dtype``):
   - Eliminates the entire ``[T * K, H]`` unsort copy buffer (saving ``4.23 GiB``
     and ~2.7x HBM traffic per MoE layer in 131K training, and collapsing
     decode unpermute to a single GPU kernel launch).
   - Uses 128-bit vectorized ``T.copy`` into registers on the aligned fast path
     with ``T.serial(is_live_v)`` dead-slot skipping so negative indices under
     ``skip_negative=True`` issue zero HBM reads and never leak ``NaN``/``inf``
     from clamped row 0 into the sum.

All kernels strictly follow TileLang 0.1.9 + Blackwell SM100 lowering rules:
no ``from __future__ import annotations``, no ``ast.IfExp`` inside
``@T.prim_func``, ``out_idx=None`` with explicit input+output buffer lists,
``T.alloc_var`` for mutable scalars, ``rows``/``tokens`` on ``gridDim.x`` (to
handle ``M >= 786,432 > 65535`` in 131K training), and zero runtime ``if``
wrapping ``T.copy``, ``T.Parallel``, ``T.reduce_sum``, or ``T.sync_threads()``.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _float_dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported floating dtype for tile-lang moe_row_gather: {dtype}")
    return mapping[canonical]


def _out_dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported ``moe_row_gather`` output dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
        jnp.dtype(jnp.int8): "int8",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported output dtype for tile-lang moe_row_gather: {dtype}")
    return mapping[canonical]


def vec_width_for_dtype(dtype) -> int:
    """Return the 128-bit vector element width (8 for bf16/fp16, 4 for fp32)."""
    itemsize = int(jnp.dtype(dtype).itemsize)
    return 8 if itemsize == 2 else 4


def can_vectorize_hidden(hidden: int, dtype) -> bool:
    """Return whether ``hidden`` qualifies for the 128-bit vectorized fast path."""
    vec = vec_width_for_dtype(dtype)
    return (int(hidden) % vec == 0) and (int(hidden) >= 2 * vec)


def make_moe_row_gather_vec_prim_func(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
    block_v: int,
    rows_per_cta: int,
):
    """Build 128-bit vectorized ``moe_row_gather`` (no ``dot_with``) ``@T.prim_func``.

    Grid: ``(ceildiv(rows, rows_per_cta), ceildiv(hidden // VEC, block_v))``,
    ``threads = block_v``. Placing ``rows`` on ``gridDim.x`` supports up to
    ``2^31 - 1`` rows (critical for 131K training where ``M = 786,432 > 65535``).

    Buffer contract (``out_idx=None``):
        Inputs (0..3):
            ``X [SRC_ROWS, HV, VEC]`` (``x_dtype``),
            ``Indices [ROWS]`` (``int32``),
            ``Scale [SCALE_LEN]`` (``float32``; ``(1,)`` dummy when ``not has_scale``),
            ``ValidRows [1]`` (``int32``; unused when ``not has_valid_rows``).
        Output (4):
            ``Out [ROWS, HV, VEC]`` (``out_dtype``).
    """
    _ = src_rows, rows
    x_ts = _float_dtype_str(x_dtype)
    out_ts = _out_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    ROWS = tilelang_dynamic("ROWS", "int32")
    H = int(hidden)
    VEC = vec_width_for_dtype(x_dtype)
    HV = H // VEC
    BV = int(block_v)
    THREADS = BV
    RPC = int(rows_per_cta)
    H_TILES = (HV + BV - 1) // BV

    SCALE_LEN = ROWS if has_scale else 1
    out_differs_from_x = out_ts != x_ts
    out_is_f32 = out_ts == accum
    out_is_int8 = out_ts == "int8"

    @T.prim_func
    def moe_row_gather_vec(
        X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(ROWS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            x_f = T.alloc_fragment((BV, VEC), x_ts)
            out_f = T.alloc_fragment((BV, VEC), out_ts)

            v0 = hy * BV
            vr_v = T.alloc_var("int32")
            max_src_v = T.alloc_var("int32")
            r_v = T.alloc_var("int32")
            safe_r_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            src_row_v = T.alloc_var("int32")
            s_v = T.alloc_var(accum)

            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
            else:
                vr_v = ROWS
                max_src_v = SRC_ROWS - 1

            for r_off in T.serial(RPC):
                r_v = bx * RPC + r_off
                if has_valid_rows:
                    do_row_v = T.if_then_else((r_v < ROWS) & (r_v < vr_v), 1, 0)
                else:
                    do_row_v = T.if_then_else(r_v < ROWS, 1, 0)
                safe_r_v = T.min(r_v, ROWS - 1)

                for _do in T.serial(do_row_v):
                    raw_idx_v = T.Cast("int32", Indices[safe_r_v])
                    src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                    T.copy(X[src_row_v, v0 : v0 + BV, :], x_f)
                    if has_scale:
                        s_v = Scale[safe_r_v]
                        for i, e in T.Parallel(BV, VEC):
                            scaled_f32 = T.Cast(accum, x_f[i, e]) * s_v
                            if out_is_f32:
                                out_f[i, e] = scaled_f32
                            else:
                                out_f[i, e] = T.Cast(out_ts, scaled_f32)
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            if out_differs_from_x:
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f[i, e])
                            else:
                                out_f[i, e] = x_f[i, e]
                    T.copy(out_f, Out[safe_r_v, v0 : v0 + BV, :])

    return moe_row_gather_vec


def make_moe_row_gather_gen_prim_func(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
    block_h: int,
    rows_per_cta: int,
):
    """Build general coalesced ``moe_row_gather`` (no ``dot_with``) for arbitrary ``hidden``.

    Buffer contract (``out_idx=None``):
        Inputs (0..3): ``(X [SRC_ROWS, H], Indices [ROWS], Scale [SCALE_LEN], ValidRows [1])``
        Output (4): ``Out [ROWS, H]``
    """
    _ = src_rows, rows
    x_ts = _float_dtype_str(x_dtype)
    out_ts = _out_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    ROWS = tilelang_dynamic("ROWS", "int32")
    H = int(hidden)
    BH = int(block_h)
    THREADS = BH
    RPC = int(rows_per_cta)
    H_TILES = (H + BH - 1) // BH

    SCALE_LEN = ROWS if has_scale else 1
    out_differs_from_x = out_ts != x_ts
    out_is_f32 = out_ts == accum
    out_is_int8 = out_ts == "int8"

    @T.prim_func
    def moe_row_gather_gen(
        X: T.Tensor((SRC_ROWS, H), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, H), out_ts),
    ):
        with T.Kernel(T.ceildiv(ROWS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            tid = T.get_thread_binding(0)
            h_col = hy * BH + tid

            vr_v = T.alloc_var("int32")
            max_src_v = T.alloc_var("int32")
            r_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            src_row_v = T.alloc_var("int32")
            s_v = T.alloc_var(accum)
            xv = T.alloc_var(accum)

            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
            else:
                vr_v = ROWS
                max_src_v = SRC_ROWS - 1

            if h_col < H:
                for r_off in T.serial(RPC):
                    r_v = bx * RPC + r_off
                    if (r_v < ROWS) & (r_v < vr_v):
                        raw_idx_v = T.Cast("int32", Indices[r_v])
                        src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                        if has_scale:
                            s_v = Scale[r_v]
                            xv = T.Cast(accum, X[src_row_v, h_col])
                            if out_is_f32:
                                Out[r_v, h_col] = xv * s_v
                            else:
                                Out[r_v, h_col] = T.Cast(out_ts, xv * s_v)
                        else:
                            if out_differs_from_x:
                                if out_is_int8:
                                    Out[r_v, h_col] = T.Cast(out_ts, T.Cast(accum, X[src_row_v, h_col]))
                                else:
                                    Out[r_v, h_col] = T.Cast(out_ts, X[src_row_v, h_col])
                            else:
                                Out[r_v, h_col] = X[src_row_v, h_col]

    return moe_row_gather_gen


def make_moe_row_gather_dot_vec_prim_func(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    dot_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
    block_v: int,
):
    """Build 128-bit vectorized single-pass ``moe_row_gather`` with fused fp32 row dot.

    Streams across ``H`` once in 128-bit register chunks, emitting both
    ``Out[r, :] = cast(scale[r] * X[idx[r], :])`` and
    ``DotOut[r] = sum_h float(X[idx[r], h]) * float(DotWith[r, h])`` with a
    single end-of-row warp-shuffle reduction (``T.reduce_sum``).

    Grid: ``(rows,)``, ``threads = block_v``.

    Buffer contract (``out_idx=None``):
        Inputs (0..4):
            ``X [SRC_ROWS, HV, VEC]``, ``Indices [ROWS]``, ``Scale [SCALE_LEN]``,
            ``DotWith [ROWS, HV, VEC]``, ``ValidRows [1]``.
        Outputs (5..6):
            ``Out [ROWS, HV, VEC]``, ``DotOut [ROWS]`` (``float32``).
    """
    _ = src_rows, rows
    x_ts = _float_dtype_str(x_dtype)
    dw_ts = _float_dtype_str(dot_dtype)
    out_ts = _out_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    ROWS = tilelang_dynamic("ROWS", "int32")
    H = int(hidden)
    VEC = vec_width_for_dtype(x_dtype)
    HV = H // VEC
    BV = int(block_v)
    THREADS = BV
    NUM_TILES = (HV + BV - 1) // BV
    hv_aligned = (HV % BV) == 0

    SCALE_LEN = ROWS if has_scale else 1
    out_differs_from_x = out_ts != x_ts
    out_is_f32 = out_ts == accum
    out_is_int8 = out_ts == "int8"

    @T.prim_func
    def moe_row_gather_dot_vec(
        X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        DotWith: T.Tensor((ROWS, HV, VEC), dw_ts),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, HV, VEC), out_ts),
        DotOut: T.Tensor((ROWS,), accum),
    ):
        with T.Kernel(ROWS, threads=THREADS) as r:
            tid = T.get_thread_binding(0)
            x_f = T.alloc_fragment((BV, VEC), x_ts)
            dw_f = T.alloc_fragment((BV, VEC), dw_ts)
            out_f = T.alloc_fragment((BV, VEC), out_ts)
            partial_f = T.alloc_fragment((BV, VEC), accum)
            row_red_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)

            vr_v = T.alloc_var("int32")
            max_src_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            src_row_v = T.alloc_var("int32")
            s_v = T.alloc_var(accum)

            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                do_row_v = T.if_then_else(r < vr_v, 1, 0)
            else:
                vr_v = ROWS
                max_src_v = SRC_ROWS - 1
                do_row_v = 1

            T.fill(partial_f, 0.0)
            for _do in T.serial(do_row_v):
                raw_idx_v = T.Cast("int32", Indices[r])
                src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                if has_scale:
                    s_v = Scale[r]
                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    T.copy(X[src_row_v, v0 : v0 + BV, :], x_f)
                    T.copy(DotWith[r, v0 : v0 + BV, :], dw_f)
                    if hv_aligned:
                        for i, e in T.Parallel(BV, VEC):
                            xv = T.Cast(accum, x_f[i, e])
                            dwv = T.Cast(accum, dw_f[i, e])
                            partial_f[i, e] = partial_f[i, e] + xv * dwv
                            if has_scale:
                                scaled_f32 = xv * s_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                            else:
                                if out_differs_from_x:
                                    if out_is_int8:
                                        out_f[i, e] = T.Cast(out_ts, xv)
                                    else:
                                        out_f[i, e] = T.Cast(out_ts, x_f[i, e])
                                else:
                                    out_f[i, e] = x_f[i, e]
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            in_b = (v0 + i) < HV
                            xv = T.if_then_else(in_b, T.Cast(accum, x_f[i, e]), 0.0)
                            dwv = T.if_then_else(in_b, T.Cast(accum, dw_f[i, e]), 0.0)
                            partial_f[i, e] = partial_f[i, e] + xv * dwv
                            if has_scale:
                                scaled_f32 = xv * s_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                            else:
                                if out_differs_from_x:
                                    if out_is_int8:
                                        out_f[i, e] = T.Cast(out_ts, xv)
                                    else:
                                        out_f[i, e] = T.Cast(out_ts, x_f[i, e])
                                else:
                                    out_f[i, e] = x_f[i, e]
                    T.copy(out_f, Out[r, v0 : v0 + BV, :])

            T.reduce_sum(partial_f, row_red_f, dim=1, clear=True)
            T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
            if tid == 0:
                DotOut[r] = cta_sum_f[0]

    return moe_row_gather_dot_vec


def make_moe_row_gather_dot_gen_prim_func(
    *,
    src_rows: int,
    rows: int,
    hidden: int,
    x_dtype,
    dot_dtype,
    out_dtype,
    has_scale: bool,
    has_valid_rows: bool,
):
    """Build general single-pass ``moe_row_gather`` with fused fp32 row dot for arbitrary ``hidden``.

    Uses 4 warps (128 threads) with coalesced strided reads across ``H`` and an
    unconditional 5-step warp tree reduction in bank-conflict-free SMEM.

    Buffer contract (``out_idx=None``):
        Inputs (0..4): ``(X [SRC_ROWS, H], Indices [ROWS], Scale [SCALE_LEN], DotWith [ROWS, H], ValidRows [1])``
        Outputs (5..6): ``(Out [ROWS, H], DotOut [ROWS])``
    """
    _ = src_rows, rows
    x_ts = _float_dtype_str(x_dtype)
    dw_ts = _float_dtype_str(dot_dtype)
    out_ts = _out_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    ROWS = tilelang_dynamic("ROWS", "int32")
    H = int(hidden)
    NUM_WARPS = 4
    THREADS = NUM_WARPS * 32
    STEPS = (H + THREADS - 1) // THREADS

    SCALE_LEN = ROWS if has_scale else 1
    out_differs_from_x = out_ts != x_ts
    out_is_f32 = out_ts == accum
    out_is_int8 = out_ts == "int8"

    @T.prim_func
    def moe_row_gather_dot_gen(
        X: T.Tensor((SRC_ROWS, H), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        DotWith: T.Tensor((ROWS, H), dw_ts),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, H), out_ts),
        DotOut: T.Tensor((ROWS,), accum),
    ):
        with T.Kernel(ROWS, threads=THREADS) as r:
            tid = T.get_thread_binding(0)
            warp_id = tid // 32
            lane = tid - warp_id * 32

            red_sh = T.alloc_shared((NUM_WARPS, 33), accum)

            vr_v = T.alloc_var("int32")
            max_src_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            src_row_v = T.alloc_var("int32")
            s_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            dwv = T.alloc_var(accum)
            tot_v = T.alloc_var(accum)

            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                do_row_v = T.if_then_else(r < vr_v, 1, 0)
            else:
                vr_v = ROWS
                max_src_v = SRC_ROWS - 1
                do_row_v = 1

            acc_v = 0.0
            if do_row_v != 0:
                raw_idx_v = T.Cast("int32", Indices[r])
                src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                if has_scale:
                    s_v = Scale[r]
                for step in T.serial(STEPS):
                    h_col = step * THREADS + tid
                    if h_col < H:
                        xv = T.Cast(accum, X[src_row_v, h_col])
                        dwv = T.Cast(accum, DotWith[r, h_col])
                        acc_v = acc_v + xv * dwv
                        if has_scale:
                            if out_is_f32:
                                Out[r, h_col] = xv * s_v
                            else:
                                Out[r, h_col] = T.Cast(out_ts, xv * s_v)
                        else:
                            if out_differs_from_x:
                                if out_is_int8:
                                    Out[r, h_col] = T.Cast(out_ts, xv)
                                else:
                                    Out[r, h_col] = T.Cast(out_ts, X[src_row_v, h_col])
                            else:
                                Out[r, h_col] = X[src_row_v, h_col]

            red_sh[warp_id, lane] = acc_v
            T.sync_threads()

            for s_idx in T.unroll(5):
                stride = 16 >> s_idx
                if lane < stride:
                    red_sh[warp_id, lane] = red_sh[warp_id, lane] + red_sh[warp_id, lane + stride]
                T.sync_threads()

            if tid == 0:
                tot_v = 0.0
                for wi in T.serial(NUM_WARPS):
                    tot_v = tot_v + red_sh[wi, 0]
                DotOut[r] = tot_v

    return moe_row_gather_dot_gen


def make_moe_row_gather_sum_vec_prim_func(
    *,
    src_rows: int,
    tokens: int,
    k: int,
    hidden: int,
    y_dtype,
    w_dtype,
    out_dtype,
    skip_negative: bool,
    block_v: int,
    rows_per_cta: int,
):
    """Build 128-bit vectorized fused ``moe_row_gather_sum`` ``@T.prim_func``.

    Fuses gather of all ``K`` routed rows per token, optional ``skip_negative``
    dead-slot skipping (zero HBM reads and zero NaN pollution for negative
    indices), fp32 weighted accumulation, and final cast to ``out_dtype`` into
    one single kernel launch with zero SMEM and zero CTA barriers.

    Grid: ``(ceildiv(tokens, rows_per_cta), ceildiv(hidden // VEC, block_v))``,
    ``threads = block_v``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(Y [SRC_ROWS, HV, VEC], Indices [TOKENS, K], Weights [TOKENS, K])``
        Output (3): ``Out [TOKENS, HV, VEC]``
    """
    _ = src_rows, tokens
    y_ts = _float_dtype_str(y_dtype)
    w_ts = _float_dtype_str(w_dtype)
    out_ts = _float_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    TOKENS = tilelang_dynamic("TOKENS", "int32")
    K_ = int(k)
    H = int(hidden)
    VEC = vec_width_for_dtype(y_dtype)
    HV = H // VEC
    BV = int(block_v)
    THREADS = BV
    RPC = int(rows_per_cta)
    H_TILES = (HV + BV - 1) // BV
    SKIP_NEG = bool(skip_negative)
    out_is_f32 = out_ts == accum

    @T.prim_func
    def moe_row_gather_sum_vec(
        Y: T.Tensor((SRC_ROWS, HV, VEC), y_ts),
        Indices: T.Tensor((TOKENS, K_), "int32"),
        Weights: T.Tensor((TOKENS, K_), w_ts),
        Out: T.Tensor((TOKENS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(TOKENS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            y_f = T.alloc_fragment((BV, VEC), y_ts)
            acc_f = T.alloc_fragment((BV, VEC), accum)
            if not out_is_f32:
                out_f = T.alloc_fragment((BV, VEC), out_ts)

            v0 = hy * BV
            t_v = T.alloc_var("int32")
            safe_t_v = T.alloc_var("int32")
            do_row_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            safe_idx_v = T.alloc_var("int32")
            is_live_v = T.alloc_var("int32")
            w_v = T.alloc_var(accum)

            for r_off in T.serial(RPC):
                t_v = bx * RPC + r_off
                do_row_v = T.if_then_else(t_v < TOKENS, 1, 0)
                safe_t_v = T.min(t_v, TOKENS - 1)

                for _do in T.serial(do_row_v):
                    T.fill(acc_f, 0.0)
                    for j in T.serial(K_):
                        raw_idx_v = T.Cast("int32", Indices[safe_t_v, j])
                        if SKIP_NEG:
                            is_live_v = T.if_then_else(raw_idx_v >= 0, 1, 0)
                            safe_idx_v = T.min(T.max(raw_idx_v, 0), SRC_ROWS - 1)
                            w_v = T.Cast(accum, Weights[safe_t_v, j])
                            for _live in T.serial(is_live_v):
                                T.copy(Y[safe_idx_v, v0 : v0 + BV, :], y_f)
                                for i, e in T.Parallel(BV, VEC):
                                    acc_f[i, e] = acc_f[i, e] + w_v * T.Cast(accum, y_f[i, e])
                        else:
                            safe_idx_v = T.min(T.max(raw_idx_v, 0), SRC_ROWS - 1)
                            w_v = T.Cast(accum, Weights[safe_t_v, j])
                            T.copy(Y[safe_idx_v, v0 : v0 + BV, :], y_f)
                            for i, e in T.Parallel(BV, VEC):
                                acc_f[i, e] = acc_f[i, e] + w_v * T.Cast(accum, y_f[i, e])
                    if out_is_f32:
                        T.copy(acc_f, Out[safe_t_v, v0 : v0 + BV, :])
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            out_f[i, e] = T.Cast(out_ts, acc_f[i, e])
                        T.copy(out_f, Out[safe_t_v, v0 : v0 + BV, :])

    return moe_row_gather_sum_vec


def make_moe_row_gather_sum_gen_prim_func(
    *,
    src_rows: int,
    tokens: int,
    k: int,
    hidden: int,
    y_dtype,
    w_dtype,
    out_dtype,
    skip_negative: bool,
    block_h: int,
    rows_per_cta: int,
):
    """Build general coalesced fused ``moe_row_gather_sum`` for arbitrary ``hidden``.

    Buffer contract (``out_idx=None``):
        Inputs (0..2): ``(Y [SRC_ROWS, H], Indices [TOKENS, K], Weights [TOKENS, K])``
        Output (3): ``Out [TOKENS, H]``
    """
    _ = src_rows, tokens
    y_ts = _float_dtype_str(y_dtype)
    w_ts = _float_dtype_str(w_dtype)
    out_ts = _float_dtype_str(out_dtype)
    accum = "float32"

    SRC_ROWS = tilelang_dynamic("SRC_ROWS", "int32")
    TOKENS = tilelang_dynamic("TOKENS", "int32")
    K_ = int(k)
    H = int(hidden)
    BH = int(block_h)
    THREADS = BH
    RPC = int(rows_per_cta)
    H_TILES = (H + BH - 1) // BH
    SKIP_NEG = bool(skip_negative)

    @T.prim_func
    def moe_row_gather_sum_gen(
        Y: T.Tensor((SRC_ROWS, H), y_ts),
        Indices: T.Tensor((TOKENS, K_), "int32"),
        Weights: T.Tensor((TOKENS, K_), w_ts),
        Out: T.Tensor((TOKENS, H), out_ts),
    ):
        with T.Kernel(T.ceildiv(TOKENS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            tid = T.get_thread_binding(0)
            h_col = hy * BH + tid

            t_v = T.alloc_var("int32")
            raw_idx_v = T.alloc_var("int32")
            safe_idx_v = T.alloc_var("int32")
            w_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)

            if h_col < H:
                for r_off in T.serial(RPC):
                    t_v = bx * RPC + r_off
                    if t_v < TOKENS:
                        acc_v = 0.0
                        for j in T.serial(K_):
                            raw_idx_v = T.Cast("int32", Indices[t_v, j])
                            if SKIP_NEG:
                                if raw_idx_v >= 0:
                                    safe_idx_v = T.min(raw_idx_v, SRC_ROWS - 1)
                                    w_v = T.Cast(accum, Weights[t_v, j])
                                    acc_v = acc_v + w_v * T.Cast(accum, Y[safe_idx_v, h_col])
                            else:
                                safe_idx_v = T.min(T.max(raw_idx_v, 0), SRC_ROWS - 1)
                                w_v = T.Cast(accum, Weights[t_v, j])
                                acc_v = acc_v + w_v * T.Cast(accum, Y[safe_idx_v, h_col])
                        Out[t_v, h_col] = T.Cast(out_ts, acc_v)

    return moe_row_gather_sum_gen


__all__ = (
    "can_vectorize_hidden",
    "make_moe_row_gather_dot_gen_prim_func",
    "make_moe_row_gather_dot_vec_prim_func",
    "make_moe_row_gather_gen_prim_func",
    "make_moe_row_gather_sum_gen_prim_func",
    "make_moe_row_gather_sum_vec_prim_func",
    "make_moe_row_gather_vec_prim_func",
    "vec_width_for_dtype",
)
