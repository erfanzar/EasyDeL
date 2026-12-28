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

"""Blackwell SM100/SM103 Tensor-Core & 128-bit TileLang ``@T.prim_func`` factories for ``mhc_prefill_*``.

Provides four native GPU kernels:

1. :func:`make_mhc_prefill_project_gemm_prim_func`:
   Single-pass Tensor-Core ``T.gemm`` + FP32 ``sum_sq`` kernel for prefill
   (``N >= 32``, matching ``bf16``/``fp16``, ``K % 64 == 0``). Reads ``Streams``
   **once** per ``[BM=64, BK=64]`` tile into SMEM ``A_sh [BM, BK]`` with
   explicit CTA barriers before ``T.gemm`` and after ``sq_acc`` and computes
   both ``Fn @ Streams.T`` (Tensor Cores, FP32 accumulation) and
   ``sum(Streams^2)`` (FP32) from the same SMEM tile — a 25x HBM reduction over
   per-channel scalar dot products and a 2x HBM reduction over unfused XLA.
2. :func:`make_mhc_prefill_project_prim_func`:
   Single-pass vectorized ``LDG.E.128`` (or general scalar) projection +
   ``sum_sq`` kernel for small-batch decode (``N < 32``), exact IEEE-754
   ``float32`` / mixed-dtype inputs, and unaligned ``K``. Reads ``Streams``
   **once** per token into per-thread registers and streams ``Fn`` across up to
   24 channels with zero spills and bank-conflict-free SMEM reduction.
3. :func:`make_mhc_prefill_project_reduce_prim_func`:
   Coalesced Stage-2 split-K partial reducer shared by both projection paths.
4. :func:`make_mhc_prefill_read_prim_func` &
   :func:`make_mhc_prefill_sinkhorn_prim_func`:
   Fused RMS + gates + Sinkhorn-Knopp + 128-bit stream collapse.

``mhc_prefill_write`` directly reuses the shared 128-bit ``mhc_decode_write`` kernel
by viewing the 2-D ``[T, lanes]`` gate table as ``[1, T, lanes]`` (zero duplicated cubins).

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic
from ejkernel.kernels._xla.mhc_decode_fused._xla_impl import gate_table_layout
from ejkernel.kernels._xla.mhc_prefill_fused._xla_impl import stats_rows

from ..mhc_decode_fused._kernel import _stream_vec_layout_local
from ..mhc_fused._kernel import _dtype_str

_PROJECT_CHANNEL_CHUNK = 24
_PROJECT_GEMM_BM = 64
_PROJECT_GEMM_BK = 64
_PROJECT_GEMM_THREADS = 128


def _decode_project_vec_layout(length: int, *dtypes) -> tuple[int, int, int]:
    """Return ``(vec, kv, bv)`` for an exact-divisible single-pass projection kernel, or ``(1, length, 0)``.

    Prefers 128-bit ``vec=8`` (bf16/fp16) or ``vec=4`` (fp32) with ``bv in (64, 32)``
    so every real model width (including ``W=512, 640, 1280, 2688, 4096, 5120``) uses
    exact-divisible 128-bit ``T.vectorized`` loads with zero remainder branches.
    """
    k_i = int(length)
    max_itemsize = max(int(jnp.dtype(dt).itemsize) for dt in dtypes)
    max_vec = 16 // max(1, max_itemsize)
    for vec in (8, 4, 2):
        if vec > max_vec or (k_i % vec) != 0:
            continue
        kv = k_i // vec
        for bv in (64, 32):
            if kv >= bv and (kv % bv) == 0:
                return vec, kv, bv
    return 1, k_i, 0


def make_mhc_prefill_project_gemm_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
    aligned_n: bool,
    split_k: bool,
):
    """Build single-pass Tensor-Core ``T.gemm`` + FP32 ``sum_sq`` projection ``@T.prim_func``.

    Reads ``Streams [N, K]`` exactly once per ``[BM=64, BK=64]`` tile into SMEM and
    computes both ``Fn @ Streams.T`` via Tensor Cores (FP32 accumulation) and
    ``sum(Streams^2)`` in FP32 from the same SMEM tile.

    Buffer contract (``out_idx=None``):
        When ``split_k=True``:
            Inputs: ``Streams [N, K]``, ``Fn [MIX, K]`` (``dtype``).
            Output: ``Partials [PB, MIX + 1, N]`` (``float32``).
        When ``split_k=False``:
            Inputs: ``Streams [N, K]``, ``Fn [MIX, K]`` (``dtype``).
            Output: ``Stats [S_ROWS, N]`` (``float32``, padding rows zeroed).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    S_ROWS = stats_rows(MIX)
    K = HC * int(width)
    BM = _PROJECT_GEMM_BM
    BK = _PROJECT_GEMM_BK
    THREADS = _PROJECT_GEMM_THREADS
    BN = 32 if MIX <= 32 else (64 if MIX <= 64 else 128)
    K_TILES = K // BK
    ALIGNED_N = bool(aligned_n)
    N = tilelang_dynamic("N", "int32")

    if split_k:
        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def mhc_prefill_project_gemm_splitk(
            Streams: T.Tensor((N, K), ts),
            Fn: T.Tensor((MIX, K), ts),
            Partials: T.Tensor((PB, MIX + 1, N), accum),
        ):
            with T.Kernel(T.ceildiv(N, BM), PB, threads=THREADS) as (bm_idx, kp):
                m0 = bm_idx * BM
                A_sh = T.alloc_shared((BM, BK), ts)
                B_sh = T.alloc_shared((BN, BK), ts)
                out_sh = T.alloc_shared((S_ROWS, BM), accum)
                acc = T.alloc_fragment((BM, BN), accum)
                sq_acc = T.alloc_fragment((BM, BK), accum)
                row_sq = T.alloc_fragment((BM,), accum)

                base_k = K_TILES // PB
                rem_k = K_TILES - base_k * PB
                k_start = kp * base_k + T.min(kp, rem_k)
                k_count = base_k + T.if_then_else(kp < rem_k, 1, 0)

                T.clear(acc)
                T.clear(sq_acc)

                # Explicit T.serial + barriers: B_sh is written via predicated T.Parallel
                # and sq_acc reads A_sh after T.gemm, so T.Pipelined would race on SMEM.
                for k_step in T.serial(k_count):
                    k0 = (k_start + k_step) * BK
                    if ALIGNED_N:
                        T.copy(Streams[m0 : m0 + BM, k0 : k0 + BK], A_sh)
                    else:
                        for i, k in T.Parallel(BM, BK):
                            A_sh[i, k] = Streams[T.min(m0 + i, N - 1), k0 + k]
                    for j, k in T.Parallel(BN, BK):
                        B_sh[j, k] = Fn[T.min(j, MIX - 1), k0 + k]
                    T.sync_threads()
                    T.gemm(A_sh, B_sh, acc, transpose_B=True)
                    for i, k in T.Parallel(BM, BK):
                        xv = T.Cast(accum, A_sh[i, k])
                        sq_acc[i, k] = sq_acc[i, k] + xv * xv
                    T.sync_threads()

                T.reduce_sum(sq_acc, row_sq, dim=1, clear=True)

                for i, j in T.Parallel(BM, BN):
                    if j < MIX:
                        out_sh[j, i] = acc[i, j]
                for i in T.Parallel(BM):
                    out_sh[MIX, i] = row_sq[i]
                T.sync_threads()

                for r, i in T.Parallel(S_ROWS, BM):
                    mi = m0 + i
                    if (r <= MIX) & (mi < N):
                        Partials[kp, r, mi] = out_sh[r, i]

        return mhc_prefill_project_gemm_splitk

    @T.prim_func
    def mhc_prefill_project_gemm_direct(
        Streams: T.Tensor((N, K), ts),
        Fn: T.Tensor((MIX, K), ts),
        Stats: T.Tensor((S_ROWS, N), accum),
    ):
        with T.Kernel(T.ceildiv(N, BM), threads=THREADS) as (bm_idx,):
            m0 = bm_idx * BM
            A_sh = T.alloc_shared((BM, BK), ts)
            B_sh = T.alloc_shared((BN, BK), ts)
            out_sh = T.alloc_shared((S_ROWS, BM), accum)
            acc = T.alloc_fragment((BM, BN), accum)
            sq_acc = T.alloc_fragment((BM, BK), accum)
            row_sq = T.alloc_fragment((BM,), accum)

            T.clear(acc)
            T.clear(sq_acc)

            # Explicit T.serial + barriers: B_sh is written via predicated T.Parallel
            # and sq_acc reads A_sh after T.gemm, so T.Pipelined would race on SMEM.
            for k_step in T.serial(K_TILES):
                k0 = k_step * BK
                if ALIGNED_N:
                    T.copy(Streams[m0 : m0 + BM, k0 : k0 + BK], A_sh)
                else:
                    for i, k in T.Parallel(BM, BK):
                        A_sh[i, k] = Streams[T.min(m0 + i, N - 1), k0 + k]
                for j, k in T.Parallel(BN, BK):
                    B_sh[j, k] = Fn[T.min(j, MIX - 1), k0 + k]
                T.sync_threads()
                T.gemm(A_sh, B_sh, acc, transpose_B=True)
                for i, k in T.Parallel(BM, BK):
                    xv = T.Cast(accum, A_sh[i, k])
                    sq_acc[i, k] = sq_acc[i, k] + xv * xv
                T.sync_threads()

            T.reduce_sum(sq_acc, row_sq, dim=1, clear=True)

            for r, i in T.Parallel(S_ROWS, BM):
                if r > MIX:
                    out_sh[r, i] = 0.0
            for i, j in T.Parallel(BM, BN):
                if j < MIX:
                    out_sh[j, i] = acc[i, j]
            for i in T.Parallel(BM):
                out_sh[MIX, i] = row_sq[i]
            T.sync_threads()

            for r, i in T.Parallel(S_ROWS, BM):
                mi = m0 + i
                if mi < N:
                    Stats[r, mi] = out_sh[r, i]

    return mhc_prefill_project_gemm_direct


def make_mhc_prefill_project_reduce_prim_func(*, hc: int):
    """Build Stage-2 coalesced split-K partial reducer ``@T.prim_func`` for ``mhc_prefill_project``.

    Reduces ``Partials [PB, MIX + 1, N]`` into ``Stats [S_ROWS, N]`` and zeros
    padding rows ``MIX + 1 .. S_ROWS - 1``. Zero SMEM, zero barriers, one cubin per ``hc``.
    """
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    S_ROWS = stats_rows(MIX)
    THREADS = 128
    N = tilelang_dynamic("N", "int32")
    PB = tilelang_dynamic("PB", "int32")

    @T.prim_func
    def mhc_prefill_project_reduce(
        Partials: T.Tensor((PB, MIX + 1, N), accum),
        Stats: T.Tensor((S_ROWS, N), accum),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), S_ROWS, threads=THREADS) as (bx, r):
            tid = T.get_thread_binding(0)
            t = bx * THREADS + tid
            acc_v = T.alloc_var(accum)

            if t < N:
                if r <= MIX:
                    acc_v = 0.0
                    for kp in T.serial(PB):
                        acc_v = acc_v + Partials[kp, r, t]
                    Stats[r, t] = acc_v
                else:
                    Stats[r, t] = 0.0

    return mhc_prefill_project_reduce


def make_mhc_prefill_project_prim_func(
    *,
    hc: int,
    width: int,
    streams_dtype,
    fn_dtype,
    split_k: bool = False,
):
    """Build single-pass 128-bit vectorized (or general) projection + ``sum_sq`` ``@T.prim_func``.

    Reads ``Streams`` **once** per token into per-thread registers and accumulates up
    to ``_PROJECT_CHANNEL_CHUNK`` (24) output channels plus ``sum_sq`` in exact FP32
    before a single bank-conflict-free SMEM reduction. For ``hc <= 4`` (``MIX <= 24``),
    ``MG == 1`` so ``Streams`` is read strictly once across all channels.

    When ``split_k=True``, emits ``Partials [PB, MIX + 1, N]`` (reduced by
    :func:`make_mhc_prefill_project_reduce_prim_func`). When ``split_k=False``,
    emits ``Stats [S_ROWS, N]`` directly with padding rows zeroed.
    """
    x_ts = _dtype_str(streams_dtype)
    fn_ts = _dtype_str(fn_dtype)
    accum = "float32"
    X_IS_F32 = x_ts == accum
    FN_IS_F32 = fn_ts == accum
    HC = int(hc)
    MIX = HC * (HC + 2)
    S_ROWS = stats_rows(MIX)
    PAD_ROWS = S_ROWS - MIX - 1
    CM = min(MIX, _PROJECT_CHANNEL_CHUNK)
    RED_ROWS = max(CM + 1, 8)
    MG = (MIX + CM - 1) // CM
    SINGLE_MG = MG == 1
    K = HC * int(width)
    VEC, KV, BV = _decode_project_vec_layout(K, streams_dtype, fn_dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        NUM_TILES = KV // BV
        if split_k:
            PB = tilelang_dynamic("PB", "int32")

            @T.prim_func
            def mhc_prefill_project_vec_splitk(
                Streams: T.Tensor((N, KV, VEC), x_ts),
                Fn: T.Tensor((MIX, KV, VEC), fn_ts),
                Partials: T.Tensor((PB, MIX + 1, N), accum),
            ):
                with T.Kernel(N, PB, MG, threads=BV) as (t, kp, mg):
                    tid = T.get_thread_binding(0)
                    m_base = mg * CM
                    red_sh = T.alloc_shared((RED_ROWS, BV + 1), accum)
                    x_loc = T.alloc_local((VEC,), accum)
                    if not X_IS_F32:
                        x_raw = T.alloc_local((VEC,), x_ts)
                    w_raw = T.alloc_local((VEC,), fn_ts)
                    dot_loc = T.alloc_local((CM,), accum)
                    sq_loc = T.alloc_var(accum)
                    acc_v = T.alloc_var(accum)
                    xv = T.alloc_var(accum)
                    m_idx = T.alloc_var("int32")

                    base_t = NUM_TILES // PB
                    rem_t = NUM_TILES - base_t * PB
                    t_start = kp * base_t + T.min(kp, rem_t)
                    t_count = base_t + T.if_then_else(kp < rem_t, 1, 0)

                    for ci in T.serial(CM):
                        dot_loc[ci] = 0.0
                    sq_loc = 0.0

                    for kt in T.serial(t_count):
                        v_col = (t_start + kt) * BV + tid
                        if X_IS_F32:
                            for e in T.vectorized(VEC):
                                x_loc[e] = Streams[t, v_col, e]
                        else:
                            for e in T.vectorized(VEC):
                                x_raw[e] = Streams[t, v_col, e]
                            for e in T.unroll(VEC):
                                x_loc[e] = T.Cast(accum, x_raw[e])
                        if SINGLE_MG:
                            for e in T.unroll(VEC):
                                xv = x_loc[e]
                                sq_loc = sq_loc + xv * xv
                        elif mg == 0:
                            for e in T.unroll(VEC):
                                xv = x_loc[e]
                                sq_loc = sq_loc + xv * xv

                        for ci in T.serial(CM):
                            m_idx = m_base + ci
                            if m_idx < MIX:
                                for e in T.vectorized(VEC):
                                    w_raw[e] = Fn[m_idx, v_col, e]
                                acc_v = dot_loc[ci]
                                for e in T.unroll(VEC):
                                    if FN_IS_F32:
                                        acc_v = acc_v + x_loc[e] * w_raw[e]
                                    else:
                                        acc_v = acc_v + x_loc[e] * T.Cast(accum, w_raw[e])
                                dot_loc[ci] = acc_v

                    for ci in T.serial(CM):
                        red_sh[ci, tid] = dot_loc[ci]
                    if SINGLE_MG:
                        red_sh[CM, tid] = sq_loc
                    elif mg == 0:
                        red_sh[CM, tid] = sq_loc
                    T.sync_threads()

                    if tid < CM:
                        m_idx = m_base + tid
                        if m_idx < MIX:
                            acc_v = 0.0
                            for r in T.serial(BV):
                                acc_v = acc_v + red_sh[tid, r]
                            Partials[kp, m_idx, t] = acc_v
                    if SINGLE_MG:
                        if tid == CM:
                            acc_v = 0.0
                            for r in T.serial(BV):
                                acc_v = acc_v + red_sh[CM, r]
                            Partials[kp, MIX, t] = acc_v
                    elif (mg == 0) & (tid == CM):
                        acc_v = 0.0
                        for r in T.serial(BV):
                            acc_v = acc_v + red_sh[CM, r]
                        Partials[kp, MIX, t] = acc_v

            return mhc_prefill_project_vec_splitk

        @T.prim_func
        def mhc_prefill_project_vec(
            Streams: T.Tensor((N, KV, VEC), x_ts),
            Fn: T.Tensor((MIX, KV, VEC), fn_ts),
            Stats: T.Tensor((S_ROWS, N), accum),
        ):
            with T.Kernel(N, MG, threads=BV) as (t, mg):
                tid = T.get_thread_binding(0)
                m_base = mg * CM
                red_sh = T.alloc_shared((RED_ROWS, BV + 1), accum)
                x_loc = T.alloc_local((VEC,), accum)
                if not X_IS_F32:
                    x_raw = T.alloc_local((VEC,), x_ts)
                w_raw = T.alloc_local((VEC,), fn_ts)
                dot_loc = T.alloc_local((CM,), accum)
                sq_loc = T.alloc_var(accum)
                acc_v = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                m_idx = T.alloc_var("int32")

                for ci in T.serial(CM):
                    dot_loc[ci] = 0.0
                sq_loc = 0.0

                for kt in T.serial(NUM_TILES):
                    v_col = kt * BV + tid
                    if X_IS_F32:
                        for e in T.vectorized(VEC):
                            x_loc[e] = Streams[t, v_col, e]
                    else:
                        for e in T.vectorized(VEC):
                            x_raw[e] = Streams[t, v_col, e]
                        for e in T.unroll(VEC):
                            x_loc[e] = T.Cast(accum, x_raw[e])
                    if SINGLE_MG:
                        for e in T.unroll(VEC):
                            xv = x_loc[e]
                            sq_loc = sq_loc + xv * xv
                    elif mg == 0:
                        for e in T.unroll(VEC):
                            xv = x_loc[e]
                            sq_loc = sq_loc + xv * xv

                    for ci in T.serial(CM):
                        m_idx = m_base + ci
                        if m_idx < MIX:
                            for e in T.vectorized(VEC):
                                w_raw[e] = Fn[m_idx, v_col, e]
                            acc_v = dot_loc[ci]
                            for e in T.unroll(VEC):
                                if FN_IS_F32:
                                    acc_v = acc_v + x_loc[e] * w_raw[e]
                                else:
                                    acc_v = acc_v + x_loc[e] * T.Cast(accum, w_raw[e])
                            dot_loc[ci] = acc_v

                for ci in T.serial(CM):
                    red_sh[ci, tid] = dot_loc[ci]
                if SINGLE_MG:
                    red_sh[CM, tid] = sq_loc
                elif mg == 0:
                    red_sh[CM, tid] = sq_loc
                T.sync_threads()

                if tid < CM:
                    m_idx = m_base + tid
                    if m_idx < MIX:
                        acc_v = 0.0
                        for r in T.serial(BV):
                            acc_v = acc_v + red_sh[tid, r]
                        Stats[m_idx, t] = acc_v
                if SINGLE_MG:
                    if tid == CM:
                        acc_v = 0.0
                        for r in T.serial(BV):
                            acc_v = acc_v + red_sh[CM, r]
                        Stats[MIX, t] = acc_v
                        if PAD_ROWS > 0:
                            for p_r in T.serial(PAD_ROWS):
                                Stats[MIX + 1 + p_r, t] = 0.0
                elif (mg == 0) & (tid == CM):
                    acc_v = 0.0
                    for r in T.serial(BV):
                        acc_v = acc_v + red_sh[CM, r]
                    Stats[MIX, t] = acc_v
                    if PAD_ROWS > 0:
                        for p_r in T.serial(PAD_ROWS):
                            Stats[MIX + 1 + p_r, t] = 0.0

        return mhc_prefill_project_vec

    BV = 64 if K >= 64 else 32
    NUM_TILES = (K + BV - 1) // BV

    if split_k:
        PB = tilelang_dynamic("PB", "int32")

        @T.prim_func
        def mhc_prefill_project_gen_splitk(
            Streams: T.Tensor((N, K), x_ts),
            Fn: T.Tensor((MIX, K), fn_ts),
            Partials: T.Tensor((PB, MIX + 1, N), accum),
        ):
            with T.Kernel(N, PB, MG, threads=BV) as (t, kp, mg):
                tid = T.get_thread_binding(0)
                m_base = mg * CM
                red_sh = T.alloc_shared((RED_ROWS, BV + 1), accum)
                dot_loc = T.alloc_local((CM,), accum)
                sq_loc = T.alloc_var(accum)
                acc_v = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                m_idx = T.alloc_var("int32")

                base_t = NUM_TILES // PB
                rem_t = NUM_TILES - base_t * PB
                t_start = kp * base_t + T.min(kp, rem_t)
                t_count = base_t + T.if_then_else(kp < rem_t, 1, 0)

                for ci in T.serial(CM):
                    dot_loc[ci] = 0.0
                sq_loc = 0.0

                for kt in T.serial(t_count):
                    col = (t_start + kt) * BV + tid
                    if col < K:
                        xv = T.Cast(accum, Streams[t, col])
                        if SINGLE_MG:
                            sq_loc = sq_loc + xv * xv
                        elif mg == 0:
                            sq_loc = sq_loc + xv * xv
                        for ci in T.serial(CM):
                            m_idx = m_base + ci
                            if m_idx < MIX:
                                dot_loc[ci] = dot_loc[ci] + xv * T.Cast(accum, Fn[m_idx, col])

                for ci in T.serial(CM):
                    red_sh[ci, tid] = dot_loc[ci]
                if SINGLE_MG:
                    red_sh[CM, tid] = sq_loc
                elif mg == 0:
                    red_sh[CM, tid] = sq_loc
                T.sync_threads()

                if tid < CM:
                    m_idx = m_base + tid
                    if m_idx < MIX:
                        acc_v = 0.0
                        for r in T.serial(BV):
                            acc_v = acc_v + red_sh[tid, r]
                        Partials[kp, m_idx, t] = acc_v
                if SINGLE_MG:
                    if tid == CM:
                        acc_v = 0.0
                        for r in T.serial(BV):
                            acc_v = acc_v + red_sh[CM, r]
                        Partials[kp, MIX, t] = acc_v
                elif (mg == 0) & (tid == CM):
                    acc_v = 0.0
                    for r in T.serial(BV):
                        acc_v = acc_v + red_sh[CM, r]
                    Partials[kp, MIX, t] = acc_v

        return mhc_prefill_project_gen_splitk

    @T.prim_func
    def mhc_prefill_project_gen(
        Streams: T.Tensor((N, K), x_ts),
        Fn: T.Tensor((MIX, K), fn_ts),
        Stats: T.Tensor((S_ROWS, N), accum),
    ):
        with T.Kernel(N, MG, threads=BV) as (t, mg):
            tid = T.get_thread_binding(0)
            m_base = mg * CM
            red_sh = T.alloc_shared((RED_ROWS, BV + 1), accum)
            dot_loc = T.alloc_local((CM,), accum)
            sq_loc = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            m_idx = T.alloc_var("int32")

            for ci in T.serial(CM):
                dot_loc[ci] = 0.0
            sq_loc = 0.0

            for kt in T.serial(NUM_TILES):
                col = kt * BV + tid
                if col < K:
                    xv = T.Cast(accum, Streams[t, col])
                    if SINGLE_MG:
                        sq_loc = sq_loc + xv * xv
                    elif mg == 0:
                        sq_loc = sq_loc + xv * xv
                    for ci in T.serial(CM):
                        m_idx = m_base + ci
                        if m_idx < MIX:
                            dot_loc[ci] = dot_loc[ci] + xv * T.Cast(accum, Fn[m_idx, col])

            for ci in T.serial(CM):
                red_sh[ci, tid] = dot_loc[ci]
            if SINGLE_MG:
                red_sh[CM, tid] = sq_loc
            elif mg == 0:
                red_sh[CM, tid] = sq_loc
            T.sync_threads()

            if tid < CM:
                m_idx = m_base + tid
                if m_idx < MIX:
                    acc_v = 0.0
                    for r in T.serial(BV):
                        acc_v = acc_v + red_sh[tid, r]
                    Stats[m_idx, t] = acc_v
            if SINGLE_MG:
                if tid == CM:
                    acc_v = 0.0
                    for r in T.serial(BV):
                        acc_v = acc_v + red_sh[CM, r]
                    Stats[MIX, t] = acc_v
                    if PAD_ROWS > 0:
                        for p_r in T.serial(PAD_ROWS):
                            Stats[MIX + 1 + p_r, t] = 0.0
            elif (mg == 0) & (tid == CM):
                acc_v = 0.0
                for r in T.serial(BV):
                    acc_v = acc_v + red_sh[CM, r]
                Stats[MIX, t] = acc_v
                if PAD_ROWS > 0:
                    for p_r in T.serial(PAD_ROWS):
                        Stats[MIX + 1 + p_r, t] = 0.0

    return mhc_prefill_project_gen


def make_mhc_prefill_read_prim_func(
    *,
    hc: int,
    width: int,
    global_width: int,
    norm_eps: float,
    n_iters: int,
    eps: float,
    dtype,
):
    """Build single-launch fused RMS + gates + Sinkhorn + 128-bit collapse ``@T.prim_func`` for prefill.

    Emits 2-D ``Table [N, LANES]`` (float32) and ``Collapsed [N, WV, VEC]`` (or ``[N, W]``).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    S_ROWS = stats_rows(MIX)
    W = int(width)
    ITERS = int(n_iters)
    eps_f = float(eps)
    norm_eps_f = float(norm_eps)
    gw_f = float(global_width)
    SLAB, LANES = gate_table_layout(HC)
    VEC, WV, BV = _stream_vec_layout_local(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_prefill_read_vec(
            Stats: T.Tensor((S_ROWS, N), accum),
            Base: T.Tensor((MIX,), accum),
            Scale: T.Tensor((3,), accum),
            Streams: T.Tensor((N, HC, WV, VEC), ts),
            Table: T.Tensor((N, LANES), accum),
            Collapsed: T.Tensor((N, WV, VEC), ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                tid = T.get_thread_binding(0)
                v0 = bx * BV

                tab_sh = T.alloc_shared((LANES,), accum)
                pre_loc = T.alloc_local((HC,), accum)
                post_loc = T.alloc_local((HC,), accum)
                m = T.alloc_local((HC, HC), accum)
                inv_rms = T.alloc_var(accum)
                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                s2 = T.alloc_var(accum)
                z_val = T.alloc_var(accum)
                ez = T.alloc_var(accum)
                sig = T.alloc_var(accum)
                rmax = T.alloc_var(accum)
                rsum = T.alloc_var(accum)
                s_acc = T.alloc_var(accum)
                den = T.alloc_var(accum)
                pre0 = T.alloc_var(accum)
                pre1 = T.alloc_var(accum)
                pre2 = T.alloc_var(accum)
                pre3 = T.alloc_var(accum)

                x0_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 2:
                    x1_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 3:
                    x2_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 4:
                    x3_f = T.alloc_fragment((BV, VEC), ts)
                out_f = T.alloc_fragment((BV, VEC), ts)

                for l_step in T.serial(T.ceildiv(LANES, BV)):
                    if l_step * BV + tid < LANES:
                        tab_sh[l_step * BV + tid] = 0.0
                T.sync_threads()

                # Compute RMS + Sinkhorn-Knopp ONCE per CTA on tid==0 (256x less ALU at prefill N).
                if tid == 0:
                    inv_rms = 1.0 / T.sqrt(Stats[MIX, t] / gw_f + norm_eps_f)
                    s0 = Scale[0]
                    s1 = Scale[1]
                    s2 = Scale[2]

                    for i in T.serial(HC):
                        z_val = (Stats[i, t] * inv_rms) * s0 + Base[i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        pre_loc[i] = sig + eps_f

                    for i in T.serial(HC):
                        z_val = (Stats[HC + i, t] * inv_rms) * s1 + Base[HC + i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        post_loc[i] = 2.0 * sig

                    for i in T.serial(HC):
                        rmax = -T.infinity(accum)
                        for j in T.serial(HC):
                            z_val = (Stats[2 * HC + i * HC + j, t] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                            m[i, j] = z_val
                            rmax = T.max(rmax, z_val)
                        rsum = 0.0
                        for j in T.serial(HC):
                            z_val = T.exp(m[i, j] - rmax)
                            m[i, j] = z_val
                            rsum = rsum + z_val
                        for j in T.serial(HC):
                            m[i, j] = (m[i, j] / rsum) + eps_f

                    for j in T.serial(HC):
                        s_acc = 0.0
                        for i in T.serial(HC):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for i in T.serial(HC):
                            m[i, j] = m[i, j] / den

                    if ITERS > 1:
                        for _it in T.serial(ITERS - 1):
                            for i in T.serial(HC):
                                s_acc = 0.0
                                for j in T.serial(HC):
                                    s_acc = s_acc + m[i, j]
                                den = s_acc + eps_f
                                for j in T.serial(HC):
                                    m[i, j] = m[i, j] / den
                            for j in T.serial(HC):
                                s_acc = 0.0
                                for i in T.serial(HC):
                                    s_acc = s_acc + m[i, j]
                                den = s_acc + eps_f
                                for i in T.serial(HC):
                                    m[i, j] = m[i, j] / den

                    for i in T.serial(HC):
                        tab_sh[i] = pre_loc[i]
                        tab_sh[SLAB + i] = post_loc[i]
                        for j in T.serial(HC):
                            tab_sh[(2 + i) * SLAB + j] = m[i, j]
                T.sync_threads()

                if bx == 0:
                    for l_step in T.serial(T.ceildiv(LANES, BV)):
                        if l_step * BV + tid < LANES:
                            Table[t, l_step * BV + tid] = tab_sh[l_step * BV + tid]

                pre0 = tab_sh[0]
                if HC >= 2:
                    pre1 = tab_sh[1]
                if HC >= 3:
                    pre2 = tab_sh[2]
                if HC >= 4:
                    pre3 = tab_sh[3]

                T.copy(Streams[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(Streams[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(Streams[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(Streams[t, 3, v0 : v0 + BV, :], x3_f)

                if HC == 1:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(ts, pre0 * T.Cast(accum, x0_f[r, e]))
                elif HC == 2:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(ts, pre0 * T.Cast(accum, x0_f[r, e]) + pre1 * T.Cast(accum, x1_f[r, e]))
                elif HC == 3:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(
                            ts,
                            pre0 * T.Cast(accum, x0_f[r, e])
                            + pre1 * T.Cast(accum, x1_f[r, e])
                            + pre2 * T.Cast(accum, x2_f[r, e]),
                        )
                else:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(
                            ts,
                            pre0 * T.Cast(accum, x0_f[r, e])
                            + pre1 * T.Cast(accum, x1_f[r, e])
                            + pre2 * T.Cast(accum, x2_f[r, e])
                            + pre3 * T.Cast(accum, x3_f[r, e]),
                        )

                T.copy(out_f, Collapsed[t, v0 : v0 + BV, :])

        return mhc_prefill_read_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_prefill_read_gen(
        Stats: T.Tensor((S_ROWS, N), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        Streams: T.Tensor((N, HC, W), ts),
        Table: T.Tensor((N, LANES), accum),
        Collapsed: T.Tensor((N, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid

            tab_sh = T.alloc_shared((LANES,), accum)
            pre_loc = T.alloc_local((HC,), accum)
            post_loc = T.alloc_local((HC,), accum)
            m = T.alloc_local((HC, HC), accum)
            inv_rms = T.alloc_var(accum)
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            s2 = T.alloc_var(accum)
            z_val = T.alloc_var(accum)
            ez = T.alloc_var(accum)
            sig = T.alloc_var(accum)
            rmax = T.alloc_var(accum)
            rsum = T.alloc_var(accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)
            l_idx = T.alloc_var("int32")
            c_acc = T.alloc_var(accum)

            for l_step in T.serial(T.ceildiv(LANES, BV)):
                l_idx = l_step * BV + tid
                if l_idx < LANES:
                    tab_sh[l_idx] = 0.0
            T.sync_threads()

            if tid == 0:
                inv_rms = 1.0 / T.sqrt(Stats[MIX, t] / gw_f + norm_eps_f)
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = (Stats[i, t] * inv_rms) * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = (Stats[HC + i, t] * inv_rms) * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = (Stats[2 * HC + i * HC + j, t] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.serial(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.serial(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                for j in T.serial(HC):
                    s_acc = 0.0
                    for i in T.serial(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(HC):
                        m[i, j] = m[i, j] / den

                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
                        for i in T.serial(HC):
                            s_acc = 0.0
                            for j in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.serial(HC):
                                m[i, j] = m[i, j] / den
                        for j in T.serial(HC):
                            s_acc = 0.0
                            for i in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for i in T.serial(HC):
                                m[i, j] = m[i, j] / den

                for i in T.serial(HC):
                    tab_sh[i] = pre_loc[i]
                    tab_sh[SLAB + i] = post_loc[i]
                    for j in T.serial(HC):
                        tab_sh[(2 + i) * SLAB + j] = m[i, j]
            T.sync_threads()

            if bx == 0:
                for l_step in T.serial(T.ceildiv(LANES, BV)):
                    l_idx = l_step * BV + tid
                    if l_idx < LANES:
                        Table[t, l_idx] = tab_sh[l_idx]

            if col < W:
                c_acc = 0.0
                for i in T.serial(HC):
                    c_acc = c_acc + tab_sh[i] * T.Cast(accum, Streams[t, i, col])
                Collapsed[t, col] = T.Cast(ts, c_acc)

    return mhc_prefill_read_gen


def make_mhc_prefill_sinkhorn_prim_func(
    *,
    hc: int,
    global_width: int,
    norm_eps: float,
    n_iters: int,
    eps: float,
):
    """Build 1-thread-per-token Sinkhorn-Knopp gate-table ``@T.prim_func`` for large prefill blocks.

    Launches ``ceildiv(N, 128)`` CTAs with 128 fully active threads per CTA (zero
    shared memory, zero barriers), eliminating the 1-thread-per-CTA serial Sinkhorn
    bottleneck that dominates at ``N >= 64`` tokens.
    """
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    S_ROWS = stats_rows(MIX)
    ITERS = int(n_iters)
    eps_f = float(eps)
    norm_eps_f = float(norm_eps)
    gw_f = float(global_width)
    SLAB, LANES = gate_table_layout(HC)
    THREADS = 128
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_prefill_sinkhorn(
        Stats: T.Tensor((S_ROWS, N), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        Table: T.Tensor((N, LANES), accum),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            t = bx * THREADS + tid

            pre_loc = T.alloc_local((HC,), accum)
            post_loc = T.alloc_local((HC,), accum)
            m = T.alloc_local((HC, HC), accum)
            inv_rms = T.alloc_var(accum)
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            s2 = T.alloc_var(accum)
            z_val = T.alloc_var(accum)
            ez = T.alloc_var(accum)
            sig = T.alloc_var(accum)
            rmax = T.alloc_var(accum)
            rsum = T.alloc_var(accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)

            if t < N:
                inv_rms = 1.0 / T.sqrt(Stats[MIX, t] / gw_f + norm_eps_f)
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = (Stats[i, t] * inv_rms) * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = (Stats[HC + i, t] * inv_rms) * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = (Stats[2 * HC + i * HC + j, t] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.serial(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.serial(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                for j in T.serial(HC):
                    s_acc = 0.0
                    for i in T.serial(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(HC):
                        m[i, j] = m[i, j] / den

                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
                        for i in T.serial(HC):
                            s_acc = 0.0
                            for j in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.serial(HC):
                                m[i, j] = m[i, j] / den
                        for j in T.serial(HC):
                            s_acc = 0.0
                            for i in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for i in T.serial(HC):
                                m[i, j] = m[i, j] / den

                if LANES != MIX:
                    for l_i in T.serial(LANES):
                        Table[t, l_i] = 0.0

                for i in T.serial(HC):
                    Table[t, i] = pre_loc[i]
                    Table[t, SLAB + i] = post_loc[i]
                    for j in T.serial(HC):
                        Table[t, (2 + i) * SLAB + j] = m[i, j]

    return mhc_prefill_sinkhorn


__all__ = (
    "_PROJECT_CHANNEL_CHUNK",
    "_PROJECT_GEMM_BK",
    "_PROJECT_GEMM_BM",
    "_decode_project_vec_layout",
    "make_mhc_prefill_project_gemm_prim_func",
    "make_mhc_prefill_project_prim_func",
    "make_mhc_prefill_project_reduce_prim_func",
    "make_mhc_prefill_read_prim_func",
    "make_mhc_prefill_sinkhorn_prim_func",
)
