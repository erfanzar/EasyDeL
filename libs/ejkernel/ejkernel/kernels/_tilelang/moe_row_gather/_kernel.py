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
     hidden dimensions like ``2688`` (Nemotron 3.5) or ``2304`` (GLM-5.3-Flash /
     Kimi-K3). On training/prefill batches, each CTA spans the full row
     (``H_TILES = 1`` for ``HV <= 1024``, ``HT = 1..4``), reading ``Indices[r]``
     once per row, issuing ``2..4`` back-to-back 128-bit ``LDG.E.128`` loads
     (including 2-row pairing when ``HT <= 2``), and storing directly from
     register locals via ``T.vectorized(VEC)`` with zero ``out_f`` copy on the
     direct ``not has_scale and out_dtype == x_dtype`` hot path (zero shared
     memory and zero CTA barriers). Scaled/cast paths use multi-tile
     ``T.copy`` fragments, and the fused ``dot_with`` path finishes with a
     single end-of-row warp-shuffle ``T.reduce_sum``.
   - **General fallback** for unaligned / tiny ``hidden`` using coalesced
     ``tid``-strided loops and a 5-step warp tree reduction in bank-padded SMEM.

2. ``moe_row_gather_sum`` (fused unsort + optional ``skip_negative`` dead-slot
   skipping + fp32 weighted top-K reduction + single cast to ``out_dtype``):
   - Eliminates the entire ``[T * K, H]`` unsort copy buffer (saving ``4.23 GiB``
     and ~2.7x HBM traffic per MoE layer in 131K training, and collapsing
     decode unpermute to a single GPU kernel launch).
   - Uses full-row 128-bit ``T.vectorized`` loads/stores into per-thread
     registers (``H_TILES = 1`` for ``HV <= 768``) with 2-way ``K``-paired
     back-to-back ``LDG.E.128`` loads when ``HT <= 2`` and ``K >= 2`` and
     CTA-uniform ``T.If(raw >= 0)`` dead-slot skipping so negative indices under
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
    tiles_per_cta: int = 1,
):
    """Build 128-bit vectorized ``moe_row_gather`` (no ``dot_with``) ``@T.prim_func``.

    Grid: ``(ceildiv(rows, rows_per_cta), ceildiv(hidden // VEC, block_v * tiles_per_cta))``,
    ``threads = block_v``. Placing ``rows`` on ``gridDim.x`` supports up to
    ``2^31 - 1`` rows (critical for 131K training where ``M = 786,432 > 65535``).

    Each CTA covers ``tiles_per_cta`` (``1..4``) contiguous ``block_v`` vector
    tiles per row (``H_TILES = 1`` for all ``HV <= 1024``, covering up to
    ``H = 8192`` bf16 / ``H = 4096`` fp32), issuing back-to-back 128-bit
    ``LDG.E.128`` loads before ``STG.E.128`` stores, reading ``Indices[r]`` once
    per row, eliminating idle tail-CTA planes on non-power-of-two ``HV`` (such
    as ``288``/``320``/``336``), and storing directly from input registers with
    zero ``out_f`` copy on the ``not has_scale and out_dtype == x_dtype`` path.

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
    HT = int(tiles_per_cta)
    if HT < 1 or HT > 4:
        raise ValueError(f"tiles_per_cta must be in 1..4, got {tiles_per_cta}")

    CTA_V = BV * HT
    H_TILES = (HV + CTA_V - 1) // CTA_V
    SINGLE_H_TILE = H_TILES == 1
    REM_V = HV - (H_TILES - 1) * CTA_V

    HAS_T1 = HT >= 2
    HAS_T2 = HT >= 3
    HAS_T3 = HT >= 4

    FULL_T0 = BV <= REM_V
    FULL_T1 = (2 * BV) <= REM_V
    FULL_T2 = (3 * BV) <= REM_V
    FULL_T3 = (4 * BV) <= REM_V

    SCALE_LEN = ROWS if has_scale else 1
    out_differs_from_x = out_ts != x_ts
    out_is_f32 = out_ts == accum
    out_is_int8 = out_ts == "int8"
    direct_copy = (not has_scale) and (not out_differs_from_x)
    PAIR_ROWS = (HT <= 2) and (RPC >= 2)
    RPC_PAIRS = RPC // 2
    RPC_HAS_ODD = (RPC % 2) != 0

    if direct_copy:

        @T.prim_func
        def moe_row_gather_vec_direct(
            X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
            Indices: T.Tensor((ROWS,), "int32"),
            Scale: T.Tensor((SCALE_LEN,), accum),
            ValidRows: T.Tensor((1,), "int32"),
            Out: T.Tensor((ROWS, HV, VEC), out_ts),
        ):
            with T.Kernel(T.ceildiv(ROWS, RPC), H_TILES, threads=THREADS) as (bx, hy):
                tid = T.get_thread_binding(0)
                if SINGLE_H_TILE:
                    v_col0 = tid
                    if HAS_T1:
                        v_col1 = BV + tid
                    if HAS_T2:
                        v_col2 = 2 * BV + tid
                    if HAS_T3:
                        v_col3 = 3 * BV + tid
                else:
                    v0 = hy * CTA_V
                    v_col0 = v0 + tid
                    if HAS_T1:
                        v_col1 = v0 + BV + tid
                    if HAS_T2:
                        v_col2 = v0 + 2 * BV + tid
                    if HAS_T3:
                        v_col3 = v0 + 3 * BV + tid

                x0_loc = T.alloc_local((VEC,), x_ts)
                if HAS_T1:
                    x1_loc = T.alloc_local((VEC,), x_ts)
                if HAS_T2:
                    x2_loc = T.alloc_local((VEC,), x_ts)
                if HAS_T3:
                    x3_loc = T.alloc_local((VEC,), x_ts)
                if PAIR_ROWS:
                    x0_b_loc = T.alloc_local((VEC,), x_ts)
                    if HAS_T1:
                        x1_b_loc = T.alloc_local((VEC,), x_ts)
                if RPC > 1:
                    idx_loc = T.alloc_local((RPC,), "int32")

                if has_valid_rows:
                    vr_v = T.alloc_var("int32")
                max_src_v = T.alloc_var("int32")
                row_limit_v = T.alloc_var("int32")
                n_rows_v = T.alloc_var("int32")
                if RPC > 1:
                    r_v = T.alloc_var("int32")
                raw_idx_v = T.alloc_var("int32")
                src_row_v = T.alloc_var("int32")
                if PAIR_ROWS:
                    r1_v = T.alloc_var("int32")
                    src_row1_v = T.alloc_var("int32")

                r_base = bx * RPC
                if has_valid_rows:
                    vr_v = T.Cast("int32", ValidRows[0])
                    max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                    row_limit_v = T.min(ROWS, vr_v)
                else:
                    max_src_v = SRC_ROWS - 1
                    row_limit_v = ROWS

                n_rows_v = T.max(T.min(row_limit_v - r_base, RPC), 0)

                if RPC == 1:
                    with T.If(n_rows_v > 0):
                        with T.Then():
                            raw_idx_v = T.Cast("int32", Indices[r_base])
                            src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    x0_loc[e] = X[src_row_v, v_col0, e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            x0_loc[e] = X[src_row_v, v_col0, e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        x1_loc[e] = X[src_row_v, v_col1, e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                x1_loc[e] = X[src_row_v, v_col1, e]
                            if HAS_T2:
                                if FULL_T2:
                                    for e in T.vectorized(VEC):
                                        x2_loc[e] = X[src_row_v, v_col2, e]
                                else:
                                    with T.If(v_col2 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                x2_loc[e] = X[src_row_v, v_col2, e]
                            if HAS_T3:
                                if FULL_T3:
                                    for e in T.vectorized(VEC):
                                        x3_loc[e] = X[src_row_v, v_col3, e]
                                else:
                                    with T.If(v_col3 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                x3_loc[e] = X[src_row_v, v_col3, e]

                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    Out[r_base, v_col0, e] = x0_loc[e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            Out[r_base, v_col0, e] = x0_loc[e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        Out[r_base, v_col1, e] = x1_loc[e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                Out[r_base, v_col1, e] = x1_loc[e]
                            if HAS_T2:
                                if FULL_T2:
                                    for e in T.vectorized(VEC):
                                        Out[r_base, v_col2, e] = x2_loc[e]
                                else:
                                    with T.If(v_col2 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                Out[r_base, v_col2, e] = x2_loc[e]
                            if HAS_T3:
                                if FULL_T3:
                                    for e in T.vectorized(VEC):
                                        Out[r_base, v_col3, e] = x3_loc[e]
                                else:
                                    with T.If(v_col3 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                Out[r_base, v_col3, e] = x3_loc[e]
                else:
                    with T.If(n_rows_v == RPC):
                        with T.Then():
                            for r_off in T.unroll(RPC):
                                raw_idx_v = T.Cast("int32", Indices[r_base + r_off])
                                idx_loc[r_off] = T.min(T.max(raw_idx_v, 0), max_src_v)

                            if PAIR_ROWS:
                                for p_off in T.unroll(RPC_PAIRS):
                                    r_v = r_base + p_off * 2
                                    r1_v = r_v + 1
                                    src_row_v = idx_loc[p_off * 2]
                                    src_row1_v = idx_loc[p_off * 2 + 1]

                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            x0_loc[e] = X[src_row_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x0_loc[e] = X[src_row_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                x1_loc[e] = X[src_row_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x1_loc[e] = X[src_row_v, v_col1, e]
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            x0_b_loc[e] = X[src_row1_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x0_b_loc[e] = X[src_row1_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                x1_b_loc[e] = X[src_row1_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x1_b_loc[e] = X[src_row1_v, v_col1, e]

                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col0, e] = x0_loc[e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col0, e] = x0_loc[e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col1, e] = x1_loc[e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r_v, v_col1, e] = x1_loc[e]
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            Out[r1_v, v_col0, e] = x0_b_loc[e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r1_v, v_col0, e] = x0_b_loc[e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                Out[r1_v, v_col1, e] = x1_b_loc[e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r1_v, v_col1, e] = x1_b_loc[e]

                                if RPC_HAS_ODD:
                                    r_v = r_base + RPC - 1
                                    src_row_v = idx_loc[RPC - 1]
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            x0_loc[e] = X[src_row_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x0_loc[e] = X[src_row_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                x1_loc[e] = X[src_row_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x1_loc[e] = X[src_row_v, v_col1, e]
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col0, e] = x0_loc[e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col0, e] = x0_loc[e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col1, e] = x1_loc[e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r_v, v_col1, e] = x1_loc[e]
                            else:
                                for r_off in T.unroll(RPC):
                                    r_v = r_base + r_off
                                    src_row_v = idx_loc[r_off]
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            x0_loc[e] = X[src_row_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x0_loc[e] = X[src_row_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                x1_loc[e] = X[src_row_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x1_loc[e] = X[src_row_v, v_col1, e]
                                    if HAS_T2:
                                        if FULL_T2:
                                            for e in T.vectorized(VEC):
                                                x2_loc[e] = X[src_row_v, v_col2, e]
                                        else:
                                            with T.If(v_col2 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x2_loc[e] = X[src_row_v, v_col2, e]
                                    if HAS_T3:
                                        if FULL_T3:
                                            for e in T.vectorized(VEC):
                                                x3_loc[e] = X[src_row_v, v_col3, e]
                                        else:
                                            with T.If(v_col3 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        x3_loc[e] = X[src_row_v, v_col3, e]

                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col0, e] = x0_loc[e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col0, e] = x0_loc[e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col1, e] = x1_loc[e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r_v, v_col1, e] = x1_loc[e]
                                    if HAS_T2:
                                        if FULL_T2:
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col2, e] = x2_loc[e]
                                        else:
                                            with T.If(v_col2 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r_v, v_col2, e] = x2_loc[e]
                                    if HAS_T3:
                                        if FULL_T3:
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col3, e] = x3_loc[e]
                                        else:
                                            with T.If(v_col3 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        Out[r_v, v_col3, e] = x3_loc[e]
                        with T.Else():
                            for r_off in T.serial(n_rows_v):
                                r_v = r_base + r_off
                                raw_idx_v = T.Cast("int32", Indices[r_v])
                                src_row_v = T.min(T.max(raw_idx_v, 0), max_src_v)
                                if FULL_T0:
                                    for e in T.vectorized(VEC):
                                        x0_loc[e] = X[src_row_v, v_col0, e]
                                else:
                                    with T.If(v_col0 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                x0_loc[e] = X[src_row_v, v_col0, e]
                                if HAS_T1:
                                    if FULL_T1:
                                        for e in T.vectorized(VEC):
                                            x1_loc[e] = X[src_row_v, v_col1, e]
                                    else:
                                        with T.If(v_col1 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x1_loc[e] = X[src_row_v, v_col1, e]
                                if HAS_T2:
                                    if FULL_T2:
                                        for e in T.vectorized(VEC):
                                            x2_loc[e] = X[src_row_v, v_col2, e]
                                    else:
                                        with T.If(v_col2 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x2_loc[e] = X[src_row_v, v_col2, e]
                                if HAS_T3:
                                    if FULL_T3:
                                        for e in T.vectorized(VEC):
                                            x3_loc[e] = X[src_row_v, v_col3, e]
                                    else:
                                        with T.If(v_col3 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    x3_loc[e] = X[src_row_v, v_col3, e]

                                if FULL_T0:
                                    for e in T.vectorized(VEC):
                                        Out[r_v, v_col0, e] = x0_loc[e]
                                else:
                                    with T.If(v_col0 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                Out[r_v, v_col0, e] = x0_loc[e]
                                if HAS_T1:
                                    if FULL_T1:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col1, e] = x1_loc[e]
                                    else:
                                        with T.If(v_col1 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col1, e] = x1_loc[e]
                                if HAS_T2:
                                    if FULL_T2:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col2, e] = x2_loc[e]
                                    else:
                                        with T.If(v_col2 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col2, e] = x2_loc[e]
                                if HAS_T3:
                                    if FULL_T3:
                                        for e in T.vectorized(VEC):
                                            Out[r_v, v_col3, e] = x3_loc[e]
                                    else:
                                        with T.If(v_col3 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    Out[r_v, v_col3, e] = x3_loc[e]

        return moe_row_gather_vec_direct

    @T.prim_func
    def moe_row_gather_vec(
        X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(ROWS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            x_f0 = T.alloc_fragment((BV, VEC), x_ts)
            if HAS_T1:
                x_f1 = T.alloc_fragment((BV, VEC), x_ts)
            if HAS_T2:
                x_f2 = T.alloc_fragment((BV, VEC), x_ts)
            if HAS_T3:
                x_f3 = T.alloc_fragment((BV, VEC), x_ts)
            if PAIR_ROWS:
                x_b0 = T.alloc_fragment((BV, VEC), x_ts)
                if HAS_T1:
                    x_b1 = T.alloc_fragment((BV, VEC), x_ts)
            out_f = T.alloc_fragment((BV, VEC), out_ts)

            if SINGLE_H_TILE:
                v0 = 0
            else:
                v0 = hy * CTA_V

            if has_valid_rows:
                vr_v = T.alloc_var("int32")
            max_src_v = T.alloc_var("int32")
            row_limit_v = T.alloc_var("int32")
            n_rows_v = T.alloc_var("int32")
            r0_v = T.alloc_var("int32")
            raw_idx0_v = T.alloc_var("int32")
            src_row0_v = T.alloc_var("int32")
            if has_scale:
                s0_v = T.alloc_var(accum)
            if PAIR_ROWS:
                n_pairs_v = T.alloc_var("int32")
                has_tail_v = T.alloc_var("int32")
                r1_v = T.alloc_var("int32")
                raw_idx1_v = T.alloc_var("int32")
                src_row1_v = T.alloc_var("int32")
                if has_scale:
                    s1_v = T.alloc_var(accum)

            r_base = bx * RPC
            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                max_src_v = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                row_limit_v = T.min(ROWS, vr_v)
            else:
                max_src_v = SRC_ROWS - 1
                row_limit_v = ROWS

            n_rows_v = T.max(T.min(row_limit_v - r_base, RPC), 0)

            if PAIR_ROWS:
                n_pairs_v = n_rows_v // 2
                has_tail_v = n_rows_v - n_pairs_v * 2

                for p_off in T.serial(n_pairs_v):
                    r0_v = r_base + p_off * 2
                    r1_v = r0_v + 1
                    raw_idx0_v = T.Cast("int32", Indices[r0_v])
                    raw_idx1_v = T.Cast("int32", Indices[r1_v])
                    src_row0_v = T.min(T.max(raw_idx0_v, 0), max_src_v)
                    src_row1_v = T.min(T.max(raw_idx1_v, 0), max_src_v)
                    if has_scale:
                        s0_v = Scale[r0_v]
                        s1_v = Scale[r1_v]

                    T.copy(X[src_row0_v, v0 : v0 + BV, :], x_f0)
                    if HAS_T1:
                        T.copy(X[src_row0_v, v0 + BV : v0 + 2 * BV, :], x_f1)
                    T.copy(X[src_row1_v, v0 : v0 + BV, :], x_b0)
                    if HAS_T1:
                        T.copy(X[src_row1_v, v0 + BV : v0 + 2 * BV, :], x_b1)

                    if has_scale:
                        for i, e in T.Parallel(BV, VEC):
                            scaled_f32 = T.Cast(accum, x_f0[i, e]) * s0_v
                            if out_is_f32:
                                out_f[i, e] = scaled_f32
                            else:
                                out_f[i, e] = T.Cast(out_ts, scaled_f32)
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            if out_is_int8:
                                out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f0[i, e]))
                            else:
                                out_f[i, e] = T.Cast(out_ts, x_f0[i, e])
                    T.copy(out_f, Out[r0_v, v0 : v0 + BV, :])

                    if HAS_T1:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_f1[i, e]) * s0_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f1[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f1[i, e])
                        T.copy(out_f, Out[r0_v, v0 + BV : v0 + 2 * BV, :])

                    if has_scale:
                        for i, e in T.Parallel(BV, VEC):
                            scaled_f32 = T.Cast(accum, x_b0[i, e]) * s1_v
                            if out_is_f32:
                                out_f[i, e] = scaled_f32
                            else:
                                out_f[i, e] = T.Cast(out_ts, scaled_f32)
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            if out_is_int8:
                                out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_b0[i, e]))
                            else:
                                out_f[i, e] = T.Cast(out_ts, x_b0[i, e])
                    T.copy(out_f, Out[r1_v, v0 : v0 + BV, :])

                    if HAS_T1:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_b1[i, e]) * s1_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_b1[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_b1[i, e])
                        T.copy(out_f, Out[r1_v, v0 + BV : v0 + 2 * BV, :])

                for _tail in T.serial(has_tail_v):
                    r0_v = r_base + n_pairs_v * 2
                    raw_idx0_v = T.Cast("int32", Indices[r0_v])
                    src_row0_v = T.min(T.max(raw_idx0_v, 0), max_src_v)
                    if has_scale:
                        s0_v = Scale[r0_v]

                    T.copy(X[src_row0_v, v0 : v0 + BV, :], x_f0)
                    if HAS_T1:
                        T.copy(X[src_row0_v, v0 + BV : v0 + 2 * BV, :], x_f1)

                    if has_scale:
                        for i, e in T.Parallel(BV, VEC):
                            scaled_f32 = T.Cast(accum, x_f0[i, e]) * s0_v
                            if out_is_f32:
                                out_f[i, e] = scaled_f32
                            else:
                                out_f[i, e] = T.Cast(out_ts, scaled_f32)
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            if out_is_int8:
                                out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f0[i, e]))
                            else:
                                out_f[i, e] = T.Cast(out_ts, x_f0[i, e])
                    T.copy(out_f, Out[r0_v, v0 : v0 + BV, :])

                    if HAS_T1:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_f1[i, e]) * s0_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f1[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f1[i, e])
                        T.copy(out_f, Out[r0_v, v0 + BV : v0 + 2 * BV, :])
            else:
                for r_off in T.serial(n_rows_v):
                    r0_v = r_base + r_off
                    raw_idx0_v = T.Cast("int32", Indices[r0_v])
                    src_row0_v = T.min(T.max(raw_idx0_v, 0), max_src_v)
                    if has_scale:
                        s0_v = Scale[r0_v]

                    T.copy(X[src_row0_v, v0 : v0 + BV, :], x_f0)
                    if HAS_T1:
                        T.copy(X[src_row0_v, v0 + BV : v0 + 2 * BV, :], x_f1)
                    if HAS_T2:
                        T.copy(X[src_row0_v, v0 + 2 * BV : v0 + 3 * BV, :], x_f2)
                    if HAS_T3:
                        T.copy(X[src_row0_v, v0 + 3 * BV : v0 + 4 * BV, :], x_f3)

                    if has_scale:
                        for i, e in T.Parallel(BV, VEC):
                            scaled_f32 = T.Cast(accum, x_f0[i, e]) * s0_v
                            if out_is_f32:
                                out_f[i, e] = scaled_f32
                            else:
                                out_f[i, e] = T.Cast(out_ts, scaled_f32)
                    else:
                        for i, e in T.Parallel(BV, VEC):
                            if out_is_int8:
                                out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f0[i, e]))
                            else:
                                out_f[i, e] = T.Cast(out_ts, x_f0[i, e])
                    T.copy(out_f, Out[r0_v, v0 : v0 + BV, :])

                    if HAS_T1:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_f1[i, e]) * s0_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f1[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f1[i, e])
                        T.copy(out_f, Out[r0_v, v0 + BV : v0 + 2 * BV, :])

                    if HAS_T2:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_f2[i, e]) * s0_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f2[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f2[i, e])
                        T.copy(out_f, Out[r0_v, v0 + 2 * BV : v0 + 3 * BV, :])

                    if HAS_T3:
                        if has_scale:
                            for i, e in T.Parallel(BV, VEC):
                                scaled_f32 = T.Cast(accum, x_f3[i, e]) * s0_v
                                if out_is_f32:
                                    out_f[i, e] = scaled_f32
                                else:
                                    out_f[i, e] = T.Cast(out_ts, scaled_f32)
                        else:
                            for i, e in T.Parallel(BV, VEC):
                                if out_is_int8:
                                    out_f[i, e] = T.Cast(out_ts, T.Cast(accum, x_f3[i, e]))
                                else:
                                    out_f[i, e] = T.Cast(out_ts, x_f3[i, e])
                        T.copy(out_f, Out[r0_v, v0 + 3 * BV : v0 + 4 * BV, :])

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
    tiles_per_cta: int = 1,
):
    """Build 128-bit vectorized fused ``moe_row_gather_sum`` ``@T.prim_func``.

    Fuses gather of all ``K`` routed rows per token, optional ``skip_negative``
    dead-slot skipping (zero HBM reads and zero NaN pollution for negative
    indices), fp32 weighted accumulation, and final cast to ``out_dtype`` into
    one single kernel launch with zero SMEM and zero CTA barriers.

    Each CTA covers ``tiles_per_cta`` (``1..3``) contiguous ``block_v`` vector
    tiles per token (``H_TILES = 1`` for all ``HV <= 768``, covering up to
    ``H = 6144`` bf16), reading ``Indices[t, :]`` and ``Weights[t, :]`` once per
    token, eliminating tail-CTA waste on non-power-of-two ``HV``, and issuing
    2-way ``K``-paired back-to-back 128-bit ``LDG.E.128`` loads when
    ``tiles_per_cta <= 2`` and ``K >= 2`` (preserving exact sequential FP32
    summation order).

    Grid: ``(ceildiv(tokens, rows_per_cta), ceildiv(hidden // VEC, block_v * tiles_per_cta))``,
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
    HT = int(tiles_per_cta)
    if HT < 1 or HT > 3:
        raise ValueError(f"tiles_per_cta must be in 1..3, got {tiles_per_cta}")

    CTA_V = BV * HT
    H_TILES = (HV + CTA_V - 1) // CTA_V
    SINGLE_H_TILE = H_TILES == 1
    REM_V = HV - (H_TILES - 1) * CTA_V

    HAS_T1 = HT >= 2
    HAS_T2 = HT >= 3

    FULL_T0 = BV <= REM_V
    FULL_T1 = (2 * BV) <= REM_V
    FULL_T2 = (3 * BV) <= REM_V

    SKIP_NEG = bool(skip_negative)
    y_is_f32 = y_ts == accum
    out_is_f32 = out_ts == accum
    SPLIT_F32_OUT_STORE = out_is_f32 and (VEC == 8)

    PAIR_K = (HT <= 2) and (K_ >= 2)
    K_PAIRS = K_ // 2
    K_HAS_ODD = (K_ % 2) != 0

    @T.prim_func
    def moe_row_gather_sum_vec(
        Y: T.Tensor((SRC_ROWS, HV, VEC), y_ts),
        Indices: T.Tensor((TOKENS, K_), "int32"),
        Weights: T.Tensor((TOKENS, K_), w_ts),
        Out: T.Tensor((TOKENS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(TOKENS, RPC), H_TILES, threads=THREADS) as (bx, hy):
            tid = T.get_thread_binding(0)
            if SINGLE_H_TILE:
                v_col0 = tid
                if HAS_T1:
                    v_col1 = BV + tid
                if HAS_T2:
                    v_col2 = 2 * BV + tid
            else:
                v0 = hy * CTA_V
                v_col0 = v0 + tid
                if HAS_T1:
                    v_col1 = v0 + BV + tid
                if HAS_T2:
                    v_col2 = v0 + 2 * BV + tid

            y0_0 = T.alloc_local((VEC,), y_ts)
            acc0 = T.alloc_local((VEC,), accum)
            if HAS_T1:
                y0_1 = T.alloc_local((VEC,), y_ts)
                acc1 = T.alloc_local((VEC,), accum)
            if HAS_T2:
                y0_2 = T.alloc_local((VEC,), y_ts)
                acc2 = T.alloc_local((VEC,), accum)
            if PAIR_K:
                y1_0 = T.alloc_local((VEC,), y_ts)
                if HAS_T1:
                    y1_1 = T.alloc_local((VEC,), y_ts)
            if not out_is_f32:
                out_loc = T.alloc_local((VEC,), out_ts)

            n_tok_v = T.alloc_var("int32")
            t_v = T.alloc_var("int32")
            raw0_v = T.alloc_var("int32")
            safe0_v = T.alloc_var("int32")
            w0_v = T.alloc_var(accum)
            if PAIR_K:
                raw1_v = T.alloc_var("int32")
                safe1_v = T.alloc_var("int32")
                w1_v = T.alloc_var(accum)

            t_base = bx * RPC
            n_tok_v = T.max(T.min(TOKENS - t_base, RPC), 0)

            for r_off in T.serial(n_tok_v):
                t_v = t_base + r_off

                if FULL_T0:
                    for e in T.unroll(VEC):
                        acc0[e] = 0.0
                else:
                    with T.If(v_col0 < HV):
                        with T.Then():
                            for e in T.unroll(VEC):
                                acc0[e] = 0.0
                if HAS_T1:
                    if FULL_T1:
                        for e in T.unroll(VEC):
                            acc1[e] = 0.0
                    else:
                        with T.If(v_col1 < HV):
                            with T.Then():
                                for e in T.unroll(VEC):
                                    acc1[e] = 0.0
                if HAS_T2:
                    if FULL_T2:
                        for e in T.unroll(VEC):
                            acc2[e] = 0.0
                    else:
                        with T.If(v_col2 < HV):
                            with T.Then():
                                for e in T.unroll(VEC):
                                    acc2[e] = 0.0

                if PAIR_K:
                    for p in T.serial(K_PAIRS):
                        j0 = p * 2
                        j1 = j0 + 1
                        raw0_v = T.Cast("int32", Indices[t_v, j0])
                        raw1_v = T.Cast("int32", Indices[t_v, j1])
                        w0_v = T.Cast(accum, Weights[t_v, j0])
                        w1_v = T.Cast(accum, Weights[t_v, j1])

                        if SKIP_NEG:
                            with T.If(raw0_v >= 0):
                                with T.Then():
                                    safe0_v = T.min(raw0_v, SRC_ROWS - 1)
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    y0_0[e] = Y[safe0_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        y0_1[e] = Y[safe0_v, v_col1, e]
                            with T.If(raw1_v >= 0):
                                with T.Then():
                                    safe1_v = T.min(raw1_v, SRC_ROWS - 1)
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            y1_0[e] = Y[safe1_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    y1_0[e] = Y[safe1_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                y1_1[e] = Y[safe1_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        y1_1[e] = Y[safe1_v, v_col1, e]
                            with T.If(raw0_v >= 0):
                                with T.Then():
                                    if FULL_T0:
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.unroll(VEC):
                                                    if y_is_f32:
                                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                                    else:
                                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.unroll(VEC):
                                                        if y_is_f32:
                                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                        else:
                                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                            with T.If(raw1_v >= 0):
                                with T.Then():
                                    if FULL_T0:
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w1_v * y1_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w1_v * T.Cast(accum, y1_0[e])
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.unroll(VEC):
                                                    if y_is_f32:
                                                        acc0[e] = acc0[e] + w1_v * y1_0[e]
                                                    else:
                                                        acc0[e] = acc0[e] + w1_v * T.Cast(accum, y1_0[e])
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w1_v * y1_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w1_v * T.Cast(accum, y1_1[e])
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.unroll(VEC):
                                                        if y_is_f32:
                                                            acc1[e] = acc1[e] + w1_v * y1_1[e]
                                                        else:
                                                            acc1[e] = acc1[e] + w1_v * T.Cast(accum, y1_1[e])
                        else:
                            safe0_v = T.min(T.max(raw0_v, 0), SRC_ROWS - 1)
                            safe1_v = T.min(T.max(raw1_v, 0), SRC_ROWS - 1)

                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    y0_0[e] = Y[safe0_v, v_col0, e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        y0_1[e] = Y[safe0_v, v_col1, e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    y1_0[e] = Y[safe1_v, v_col0, e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            y1_0[e] = Y[safe1_v, v_col0, e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        y1_1[e] = Y[safe1_v, v_col1, e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                y1_1[e] = Y[safe1_v, v_col1, e]

                            if FULL_T0:
                                for e in T.unroll(VEC):
                                    if y_is_f32:
                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                    else:
                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.unroll(VEC):
                                        if y_is_f32:
                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                        else:
                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                            if FULL_T0:
                                for e in T.unroll(VEC):
                                    if y_is_f32:
                                        acc0[e] = acc0[e] + w1_v * y1_0[e]
                                    else:
                                        acc0[e] = acc0[e] + w1_v * T.Cast(accum, y1_0[e])
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w1_v * y1_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w1_v * T.Cast(accum, y1_0[e])
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.unroll(VEC):
                                        if y_is_f32:
                                            acc1[e] = acc1[e] + w1_v * y1_1[e]
                                        else:
                                            acc1[e] = acc1[e] + w1_v * T.Cast(accum, y1_1[e])
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w1_v * y1_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w1_v * T.Cast(accum, y1_1[e])

                    if K_HAS_ODD:
                        j_last = K_ - 1
                        raw0_v = T.Cast("int32", Indices[t_v, j_last])
                        w0_v = T.Cast(accum, Weights[t_v, j_last])
                        if SKIP_NEG:
                            with T.If(raw0_v >= 0):
                                with T.Then():
                                    safe0_v = T.min(raw0_v, SRC_ROWS - 1)
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    y0_0[e] = Y[safe0_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        y0_1[e] = Y[safe0_v, v_col1, e]
                                    if FULL_T0:
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.unroll(VEC):
                                                    if y_is_f32:
                                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                                    else:
                                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.unroll(VEC):
                                                        if y_is_f32:
                                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                        else:
                                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                        else:
                            safe0_v = T.min(T.max(raw0_v, 0), SRC_ROWS - 1)
                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    y0_0[e] = Y[safe0_v, v_col0, e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        y0_1[e] = Y[safe0_v, v_col1, e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                            if FULL_T0:
                                for e in T.unroll(VEC):
                                    if y_is_f32:
                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                    else:
                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.unroll(VEC):
                                        if y_is_f32:
                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                        else:
                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                else:
                    for j in T.serial(K_):
                        raw0_v = T.Cast("int32", Indices[t_v, j])
                        w0_v = T.Cast(accum, Weights[t_v, j])
                        if SKIP_NEG:
                            with T.If(raw0_v >= 0):
                                with T.Then():
                                    safe0_v = T.min(raw0_v, SRC_ROWS - 1)
                                    if FULL_T0:
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.vectorized(VEC):
                                                    y0_0[e] = Y[safe0_v, v_col0, e]
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        y0_1[e] = Y[safe0_v, v_col1, e]
                                    if HAS_T2:
                                        if FULL_T2:
                                            for e in T.vectorized(VEC):
                                                y0_2[e] = Y[safe0_v, v_col2, e]
                                        else:
                                            with T.If(v_col2 < HV):
                                                with T.Then():
                                                    for e in T.vectorized(VEC):
                                                        y0_2[e] = Y[safe0_v, v_col2, e]

                                    if FULL_T0:
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    else:
                                        with T.If(v_col0 < HV):
                                            with T.Then():
                                                for e in T.unroll(VEC):
                                                    if y_is_f32:
                                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                                    else:
                                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                                    if HAS_T1:
                                        if FULL_T1:
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                        else:
                                            with T.If(v_col1 < HV):
                                                with T.Then():
                                                    for e in T.unroll(VEC):
                                                        if y_is_f32:
                                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                        else:
                                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                    if HAS_T2:
                                        if FULL_T2:
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc2[e] = acc2[e] + w0_v * y0_2[e]
                                                else:
                                                    acc2[e] = acc2[e] + w0_v * T.Cast(accum, y0_2[e])
                                        else:
                                            with T.If(v_col2 < HV):
                                                with T.Then():
                                                    for e in T.unroll(VEC):
                                                        if y_is_f32:
                                                            acc2[e] = acc2[e] + w0_v * y0_2[e]
                                                        else:
                                                            acc2[e] = acc2[e] + w0_v * T.Cast(accum, y0_2[e])
                        else:
                            safe0_v = T.min(T.max(raw0_v, 0), SRC_ROWS - 1)
                            if FULL_T0:
                                for e in T.vectorized(VEC):
                                    y0_0[e] = Y[safe0_v, v_col0, e]
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.vectorized(VEC):
                                            y0_0[e] = Y[safe0_v, v_col0, e]
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.vectorized(VEC):
                                        y0_1[e] = Y[safe0_v, v_col1, e]
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                y0_1[e] = Y[safe0_v, v_col1, e]
                            if HAS_T2:
                                if FULL_T2:
                                    for e in T.vectorized(VEC):
                                        y0_2[e] = Y[safe0_v, v_col2, e]
                                else:
                                    with T.If(v_col2 < HV):
                                        with T.Then():
                                            for e in T.vectorized(VEC):
                                                y0_2[e] = Y[safe0_v, v_col2, e]

                            if FULL_T0:
                                for e in T.unroll(VEC):
                                    if y_is_f32:
                                        acc0[e] = acc0[e] + w0_v * y0_0[e]
                                    else:
                                        acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            else:
                                with T.If(v_col0 < HV):
                                    with T.Then():
                                        for e in T.unroll(VEC):
                                            if y_is_f32:
                                                acc0[e] = acc0[e] + w0_v * y0_0[e]
                                            else:
                                                acc0[e] = acc0[e] + w0_v * T.Cast(accum, y0_0[e])
                            if HAS_T1:
                                if FULL_T1:
                                    for e in T.unroll(VEC):
                                        if y_is_f32:
                                            acc1[e] = acc1[e] + w0_v * y0_1[e]
                                        else:
                                            acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                                else:
                                    with T.If(v_col1 < HV):
                                        with T.Then():
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc1[e] = acc1[e] + w0_v * y0_1[e]
                                                else:
                                                    acc1[e] = acc1[e] + w0_v * T.Cast(accum, y0_1[e])
                            if HAS_T2:
                                if FULL_T2:
                                    for e in T.unroll(VEC):
                                        if y_is_f32:
                                            acc2[e] = acc2[e] + w0_v * y0_2[e]
                                        else:
                                            acc2[e] = acc2[e] + w0_v * T.Cast(accum, y0_2[e])
                                else:
                                    with T.If(v_col2 < HV):
                                        with T.Then():
                                            for e in T.unroll(VEC):
                                                if y_is_f32:
                                                    acc2[e] = acc2[e] + w0_v * y0_2[e]
                                                else:
                                                    acc2[e] = acc2[e] + w0_v * T.Cast(accum, y0_2[e])

                # Epilogue: cast and issue vectorized STG.E.128 stores across all tiles.
                if FULL_T0:
                    if out_is_f32:
                        if SPLIT_F32_OUT_STORE:
                            for e in T.vectorized(4):
                                Out[t_v, v_col0, e] = acc0[e]
                            for e in T.vectorized(4):
                                Out[t_v, v_col0, 4 + e] = acc0[4 + e]
                        else:
                            for e in T.vectorized(VEC):
                                Out[t_v, v_col0, e] = acc0[e]
                    else:
                        for e in T.unroll(VEC):
                            out_loc[e] = T.Cast(out_ts, acc0[e])
                        for e in T.vectorized(VEC):
                            Out[t_v, v_col0, e] = out_loc[e]
                else:
                    with T.If(v_col0 < HV):
                        with T.Then():
                            if out_is_f32:
                                if SPLIT_F32_OUT_STORE:
                                    for e in T.vectorized(4):
                                        Out[t_v, v_col0, e] = acc0[e]
                                    for e in T.vectorized(4):
                                        Out[t_v, v_col0, 4 + e] = acc0[4 + e]
                                else:
                                    for e in T.vectorized(VEC):
                                        Out[t_v, v_col0, e] = acc0[e]
                            else:
                                for e in T.unroll(VEC):
                                    out_loc[e] = T.Cast(out_ts, acc0[e])
                                for e in T.vectorized(VEC):
                                    Out[t_v, v_col0, e] = out_loc[e]

                if HAS_T1:
                    if FULL_T1:
                        if out_is_f32:
                            if SPLIT_F32_OUT_STORE:
                                for e in T.vectorized(4):
                                    Out[t_v, v_col1, e] = acc1[e]
                                for e in T.vectorized(4):
                                    Out[t_v, v_col1, 4 + e] = acc1[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[t_v, v_col1, e] = acc1[e]
                        else:
                            for e in T.unroll(VEC):
                                out_loc[e] = T.Cast(out_ts, acc1[e])
                            for e in T.vectorized(VEC):
                                Out[t_v, v_col1, e] = out_loc[e]
                    else:
                        with T.If(v_col1 < HV):
                            with T.Then():
                                if out_is_f32:
                                    if SPLIT_F32_OUT_STORE:
                                        for e in T.vectorized(4):
                                            Out[t_v, v_col1, e] = acc1[e]
                                        for e in T.vectorized(4):
                                            Out[t_v, v_col1, 4 + e] = acc1[4 + e]
                                    else:
                                        for e in T.vectorized(VEC):
                                            Out[t_v, v_col1, e] = acc1[e]
                                else:
                                    for e in T.unroll(VEC):
                                        out_loc[e] = T.Cast(out_ts, acc1[e])
                                    for e in T.vectorized(VEC):
                                        Out[t_v, v_col1, e] = out_loc[e]

                if HAS_T2:
                    if FULL_T2:
                        if out_is_f32:
                            if SPLIT_F32_OUT_STORE:
                                for e in T.vectorized(4):
                                    Out[t_v, v_col2, e] = acc2[e]
                                for e in T.vectorized(4):
                                    Out[t_v, v_col2, 4 + e] = acc2[4 + e]
                            else:
                                for e in T.vectorized(VEC):
                                    Out[t_v, v_col2, e] = acc2[e]
                        else:
                            for e in T.unroll(VEC):
                                out_loc[e] = T.Cast(out_ts, acc2[e])
                            for e in T.vectorized(VEC):
                                Out[t_v, v_col2, e] = out_loc[e]
                    else:
                        with T.If(v_col2 < HV):
                            with T.Then():
                                if out_is_f32:
                                    if SPLIT_F32_OUT_STORE:
                                        for e in T.vectorized(4):
                                            Out[t_v, v_col2, e] = acc2[e]
                                        for e in T.vectorized(4):
                                            Out[t_v, v_col2, 4 + e] = acc2[4 + e]
                                    else:
                                        for e in T.vectorized(VEC):
                                            Out[t_v, v_col2, e] = acc2[e]
                                else:
                                    for e in T.unroll(VEC):
                                        out_loc[e] = T.Cast(out_ts, acc2[e])
                                    for e in T.vectorized(VEC):
                                        Out[t_v, v_col2, e] = out_loc[e]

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
