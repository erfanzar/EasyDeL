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

"""Blackwell SM100/SM103 pure TileLang ``@T.prim_func`` kernels for compressed-window attention.

Implements DeepSeek V4 / V4.1 full-sequence prefill & training attention
(shared-KV MQA ``K == V``, additive fp32 bias or implicit sliding-window token
mask, optional per-head learnable attention sinks ``softmax_aux``, and sparse
``entry_topk`` selection) natively on NVIDIA Tensor Cores with full
reverse-mode differentiation (zero atomics, zero JAX-side compute):

Dense & implicit-token-mask path:
    1. :func:`make_cwa_fwd_prim_func`:
       Shared-KV MQA FlashAttention forward. Loads each ``[BN, D]`` tile of
       ``KV`` ONCE into swizzled SMEM and reuses it for BOTH ``Q @ KV^T`` and
       ``P @ KV`` (2x KV HBM & SMEM savings), with natural-log ``(M, LogL)``
       statistics so ``MASK_MIN`` rows never lose ``log(ell)`` in ULP, band &
       causal tile skipping, and optional unnormalized output for sparse top-k
       Phase 1.
    2. :func:`make_cwa_bwd_pre_prim_func`:
       Computes ``Delta[b, h, q] = sum_d O * dO`` in fp32.
    3. :func:`make_cwa_bwd_dsink_prim_func`:
       Computes ``dSink[h] = -sum_{b,q} p_sink * Delta`` in fp32.
    4. :func:`make_cwa_bwd_dq_prim_func`:
       Shared-KV MQA ``dQ`` backward. Loads each ``[BN, D]`` tile of ``KV``
       ONCE for ALL THREE Tensor-Core GEMMs (``Q @ KV^T``, ``dO @ KV^T``,
       ``dS @ KV`` — 3:1 GEMM-to-KV-load ratio!).
    5. :func:`make_cwa_bwd_dkv_prim_func` + :func:`make_cwa_bwd_reduce_dkv_prim_func`:
       Zero-atomic ``dKV`` (key + value summed) and head-summed ``dBias``
       backward. Reads ``Bias`` ONCE per ``(q_block, k_block)`` across all
       ``H`` heads (``H``x bias bandwidth reduction), accumulates ``dBias``
       across ``H`` in registers, and writes ``dBias`` once with zero atomics.
       On implicit token tiles (no ``dBias``), supports zero-atomic ``g_splits``
       parallelism across heads to saturate Blackwell's 148 SMs on short seqs.

Sparse ``entry_topk`` path (``O(Q * (window + K_sel))`` forward & backward):
    6. :func:`make_cwa_dedupe_topk_prim_func`:
       SMEM bitonic sort + in-place unique compaction of ``entry_topk`` per
       ``(b, q)`` row (no bitwise XOR, handles repeats & ``-1`` padding).
    7. :func:`make_cwa_sparse_ent_fwd_prim_func` &
       :func:`make_cwa_sparse_ent_bwd_dq_prim_func`:
       MQA head-packing Tensor-Core ``T.gemm`` over each query's selected
       entries, continuing directly from the token-window forward/``dQ`` state.
    8. Zero-atomic 4-bit radix-sort CSR builders
       (:func:`make_cwa_csr_init_prim_func`, :func:`make_cwa_radix_hist_prim_func`,
       :func:`make_cwa_prefix_scan_block_prim_func`,
       :func:`make_cwa_prefix_scan_add_prim_func`,
       :func:`make_cwa_radix_scatter_prim_func`,
       :func:`make_cwa_csr_bounds_prim_func`) +
       :func:`make_cwa_sparse_ent_bwd_dkv_prim_func`:
       Inverts ``q -> entry`` into CSR ``entry -> [q_0, ...]`` deterministically
       with zero atomics and accumulates ``dKV[:, tok_len:, :]`` in-place via
       ``input_output_aliases``.
    9. :func:`make_cwa_selection_bias_prim_func` (sink-free ``entry_topk``
       dense expansion) & :func:`make_cwa_zero_3d_prim_func`.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
    All TMA/swizzled SMEM buffers remain strictly 1024-byte aligned on SM100
    (no ``<1024B`` SMEM allocations alongside 2D tiles; 1D row stats live in
    ``T.alloc_fragment`` registers).
"""

import tilelang.language as T

_MASK_MIN_F32 = -3.4028234663852886e38
_LOG2E = 1.4426950408889634
_EXP2_MIN = -126.0
_INF_ID = 2147483647


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a NumPy/JAX activation dtype."""
    import jax.numpy as jnp

    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang compressed_window_attention: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _split_head_dim(head_dim: int) -> tuple[int, int, int, int, int]:
    """Split ``head_dim <= 768`` into 1..3 Tensor-Core-aligned slices of width <= 256."""
    d_pad = max(16, ((int(head_dim) + 15) // 16) * 16)
    if d_pad <= 256:
        return d_pad, 1, d_pad, 16, 16
    if d_pad <= 512:
        return d_pad, 2, 256, d_pad - 256, 16
    if d_pad <= 768:
        return d_pad, 3, 256, 256, d_pad - 512
    raise ValueError(f"TileLang compressed_window_attention supports head_dim <= 768, got {head_dim}")


def _can_swizzle_tma(rows: int, cols: int, ts: str) -> bool:
    """Return True iff ``(rows, cols, ts)`` is 1024-byte-aligned and 2D-swizzle safe on SM100."""
    eb = _elem_bytes(ts)
    row_bytes = cols * eb
    total_bytes = rows * row_bytes
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and total_bytes >= 1024 and (total_bytes % 1024 == 0)


def _can_use_full_row_policy(block_m: int, block_n: int, d_min_slice: int, threads: int) -> bool:
    """Return whether ``T.GemmWarpPolicy.FullRow`` is MMA-legal for ``(BM, BN, D_slice, threads)``."""
    if threads < 32 or threads % 32 != 0:
        return False
    num_warps = threads // 32
    min_m = num_warps * 16
    return (
        block_m >= min_m
        and block_m % min_m == 0
        and block_n >= 16
        and block_n % 16 == 0
        and d_min_slice >= 16
        and d_min_slice % 16 == 0
    )


def _can_tma_copy_2d(rows: int, cols: int, ts: str) -> bool:
    """Return whether a 2D SMEM tile meets SM100 1024-byte alignment for ``T.copy``."""
    eb = _elem_bytes(ts)
    row_bytes = cols * eb
    total_bytes = rows * row_bytes
    return rows >= 16 and (row_bytes % 16 == 0) and total_bytes >= 1024 and (total_bytes % 1024 == 0)


# =============================================================================
# Kernel Group 1: Dense & Implicit-Token-Mask Forward + Backward
# =============================================================================


def make_cwa_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    use_sink: bool,
    implicit: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    normalize_output: bool,
    block_m: int,
    block_n: int,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build Blackwell SM100 shared-KV MQA compressed-window forward ``@T.prim_func``.

    Grid: ``(H, ceildiv(NQ, BM), B)`` (causal-reversed when causal skip is active
    without band skip so heavy blocks launch first and all ``H`` heads share
    ``KV`` and ``Bias`` in Blackwell's L2 cache).

    Buffer contract (``out_idx=None``):
        ``(Q, KV, Bias, Sink, TokenValid, O, M, LogL)``
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"
    out_ts = ts if normalize_output else accum

    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    N_ENT = 0 if tokens_only else (NK - TL)
    HAS_ENT = N_ENT > 0
    B_Q = NQ if (not tokens_only and (not implicit or HAS_ENT)) else 1
    B_LEN = int(bias_len) if (not tokens_only and (not implicit or HAS_ENT)) else 1
    B_B = B if (not tokens_only and (not implicit or HAS_ENT)) else 1
    SINK_H = H if use_sink else 1
    TV_B = B if implicit else 1
    TV_LEN = TL if implicit else 1

    BM, BN = int(block_m), int(block_n)
    NUM_Q_BLOCKS = (NQ + BM - 1) // BM
    N_TOK_TILES = (TL + BN - 1) // BN
    N_ENT_TILES = (N_ENT + BN - 1) // BN if HAS_ENT else 0
    WIN = int(window)
    DIAG_OFF = int(diag_offset)
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    MASK_MIN = _MASK_MIN_F32
    EXP2_MIN = _EXP2_MIN

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    d_min_slice = D0 if n_slices == 1 else (min(D0, D1) if n_slices == 2 else min(D0, D1, D2))
    use_tcopy_q = d_aligned and _can_tma_copy_2d(BM, d_min_slice, ts)
    # Only use 2D TMA copy on KV when every tile start is BN-aligned (avoids odd-offset
    # entry-tile TMA descriptors and entry bleed into partial token tiles when TL % BN != 0).
    use_tcopy_kv = d_aligned and ((not HAS_ENT) or (TL % BN == 0)) and _can_tma_copy_2d(BN, d_min_slice, ts)
    swz_q0 = use_tcopy_q and _can_swizzle_tma(BM, D0, ts)
    swz_q1 = use_tcopy_q and (n_slices >= 2) and _can_swizzle_tma(BM, D1, ts)
    swz_q2 = use_tcopy_q and (n_slices >= 3) and _can_swizzle_tma(BM, D2, ts)
    swz_k0 = use_tcopy_kv and _can_swizzle_tma(BN, D0, ts)
    swz_k1 = use_tcopy_kv and (n_slices >= 2) and _can_swizzle_tma(BN, D1, ts)
    swz_k2 = use_tcopy_kv and (n_slices >= 3) and _can_swizzle_tma(BN, D2, ts)
    swz_p = _can_swizzle_tma(BM, BN, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, d_min_slice, threads)
    reverse_q = bool(use_causal_skip and not use_band_skip)
    min_total_tiles = ((1 if TL > 0 else 0) if (use_band_skip or use_causal_skip) else N_TOK_TILES) + N_ENT_TILES
    PIPE_STAGES = max(1, min(int(num_stages), min_total_tiles))

    @T.prim_func
    def cwa_fwd(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        Bias: T.Tensor((B_B, B_Q, B_LEN), bias_ts),
        Sink: T.Tensor((SINK_H,), accum),
        TokenValid: T.Tensor((TV_B, TV_LEN), "int32"),
        O: T.Tensor((B, H, NQ, D), out_ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
    ):
        with T.Kernel(H, NUM_Q_BLOCKS, B, threads=threads) as (by, bx_raw, bz):
            if reverse_q:
                bx = NUM_Q_BLOCKS - 1 - bx_raw
            else:
                bx = bx_raw
            q_base = bx * BM

            # 2D SMEM tiles only (every tile >= 1024B and 1024B-aligned on SM100)
            Q0_sh = T.alloc_shared((BM, D0), ts)
            KV0_sh = T.alloc_shared((BN, D0), ts)
            O0_acc = T.alloc_fragment((BM, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BM, D1), ts)
                KV1_sh = T.alloc_shared((BN, D1), ts)
                O1_acc = T.alloc_fragment((BM, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BM, D2), ts)
                KV2_sh = T.alloc_shared((BN, D2), ts)
                O2_acc = T.alloc_fragment((BM, D2), accum)
            P_sh = T.alloc_shared((BM, BN), ts)

            # Fragments (pure registers - zero <1024B SMEM buffers!)
            S_local = T.alloc_fragment((BM, BN), accum)
            m_local = T.alloc_fragment((BM,), accum)
            row_max = T.alloc_fragment((BM,), accum)
            l_local = T.alloc_fragment((BM,), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            alpha = T.alloc_fragment((BM,), accum)
            shift = T.alloc_fragment((BM,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: make_swizzled_layout(Q1_sh)})
            if swz_q2:
                T.annotate_layout({Q2_sh: make_swizzled_layout(Q2_sh)})
            if swz_k0:
                T.annotate_layout({KV0_sh: make_swizzled_layout(KV0_sh)})
            if swz_k1:
                T.annotate_layout({KV1_sh: make_swizzled_layout(KV1_sh)})
            if swz_k2:
                T.annotate_layout({KV2_sh: make_swizzled_layout(KV2_sh)})
            if swz_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

            # Load Q tile once
            if use_tcopy_q:
                if n_slices == 1:
                    T.copy(Q[bz, by, q_base : q_base + BM, :], Q0_sh)
                else:
                    T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_sh)
                    T.copy(Q[bz, by, q_base : q_base + BM, 256 : 256 + D1], Q1_sh)
                    if n_slices >= 3:
                        T.copy(Q[bz, by, q_base : q_base + BM, 512 : 512 + D2], Q2_sh)
            else:
                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    Q0_sh[i, d] = T.if_then_else(
                        (qi < NQ) & (d < D),
                        Q[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)],
                        T.Cast(ts, 0.0),
                    )
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        qi = q_base + i
                        gd = 256 + d
                        Q1_sh[i, d] = T.if_then_else(
                            (qi < NQ) & (gd < D),
                            Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)],
                            T.Cast(ts, 0.0),
                        )
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        qi = q_base + i
                        gd = 512 + d
                        Q2_sh[i, d] = T.if_then_else(
                            (qi < NQ) & (gd < D),
                            Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)],
                            T.Cast(ts, 0.0),
                        )

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)

            if use_sink:
                sink_v = Sink[by]
                for i in T.Parallel(BM):
                    m_local[i] = sink_v
                    l_local[i] = 1.0
            else:
                for i in T.Parallel(BM):
                    m_local[i] = -T.infinity(accum)
                    l_local[i] = 0.0

            if use_band_skip:
                tok_k_lo = T.max(0, q_base - WIN + 1)
                tok_k_hi = T.min(TL, q_base + BM + DIAG_OFF)
                tok_tile_start = tok_k_lo // BN
                tok_tile_end = T.ceildiv(T.max(0, tok_k_hi), BN)
                n_tok_vis = T.max(0, tok_tile_end - tok_tile_start)
            elif use_causal_skip:
                tok_tile_start = 0
                tok_tile_end = T.ceildiv(T.max(0, T.min(TL, q_base + BM + DIAG_OFF)), BN)
                n_tok_vis = tok_tile_end
            else:
                tok_tile_start = 0
                n_tok_vis = N_TOK_TILES

            total_tiles = n_tok_vis + N_ENT_TILES

            for step in T.Pipelined(total_tiles, num_stages=PIPE_STAGES):
                if HAS_ENT:
                    k_base = T.if_then_else(
                        step < n_tok_vis,
                        (tok_tile_start + step) * BN,
                        TL + (step - n_tok_vis) * BN,
                    )
                    k_limit = T.if_then_else(step < n_tok_vis, TL, NK)
                else:
                    k_base = (tok_tile_start + step) * BN
                    k_limit = TL

                # Load shared KV ONCE (K == V -> 2x lower KV traffic and SMEM)
                if use_tcopy_kv:
                    if n_slices == 1:
                        T.copy(KV[bz, k_base : k_base + BN, :], KV0_sh)
                    else:
                        T.copy(KV[bz, k_base : k_base + BN, 0:D0], KV0_sh)
                        T.copy(KV[bz, k_base : k_base + BN, 256 : 256 + D1], KV1_sh)
                        if n_slices >= 3:
                            T.copy(KV[bz, k_base : k_base + BN, 512 : 512 + D2], KV2_sh)
                else:
                    for i, d in T.Parallel(BN, D0):
                        ki = k_base + i
                        KV0_sh[i, d] = T.if_then_else(
                            (ki < k_limit) & (d < D),
                            KV[bz, T.min(ki, NK - 1), T.min(d, D - 1)],
                            T.Cast(ts, 0.0),
                        )
                    if n_slices >= 2:
                        for i, d in T.Parallel(BN, D1):
                            ki = k_base + i
                            gd = 256 + d
                            KV1_sh[i, d] = T.if_then_else(
                                (ki < k_limit) & (gd < D),
                                KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                T.Cast(ts, 0.0),
                            )
                    if n_slices >= 3:
                        for i, d in T.Parallel(BN, D2):
                            ki = k_base + i
                            gd = 512 + d
                            KV2_sh[i, d] = T.if_then_else(
                                (ki < k_limit) & (gd < D),
                                KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                T.Cast(ts, 0.0),
                            )

                # Q @ KV^T on Tensor Cores
                if use_full_row:
                    T.gemm(
                        Q0_sh,
                        KV0_sh,
                        S_local,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if n_slices >= 2:
                        T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                # Add scale + bias (or implicit window/causal/validity mask) in natural-log fp32
                for i, j in T.Parallel(BM, BN):
                    qi = q_base + i
                    ki = k_base + j
                    qc = T.min(qi, NQ - 1)
                    if implicit:
                        if HAS_ENT:
                            is_tok = step < n_tok_vis
                            kc_tv = T.min(ki, TV_LEN - 1)
                            tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                            ec = T.min(T.max(ki - TL, 0), B_LEN - 1)
                            b_val = T.if_then_else(
                                is_tok,
                                T.if_then_else(tok_ok, 0.0, MASK_MIN),
                                T.Cast(accum, Bias[bz, qc, ec]),
                            )
                        else:
                            kc_tv = T.min(ki, TV_LEN - 1)
                            tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                            b_val = T.if_then_else(tok_ok, 0.0, MASK_MIN)
                    else:
                        bc = T.min(ki, B_LEN - 1)
                        b_val = T.Cast(accum, Bias[bz, qc, bc])
                    S_local[i, j] = T.if_then_else(
                        ki < k_limit,
                        S_local[i, j] * SCALE + b_val,
                        -T.infinity(accum),
                    )

                # Online softmax update (natural-log M kept separate from LogL so MASK_MIN rows are exact)
                T.reduce_max(S_local, row_max, dim=1, clear=True)
                for i in T.Parallel(BM):
                    m_old = m_local[i]
                    rm = row_max[i]
                    has_prev = l_local[i] > 0.0
                    m_new = T.if_then_else(has_prev, T.max(m_old, rm), rm)
                    m_local[i] = m_new
                    shift[i] = m_new
                    diff_old = (m_old - m_new) * LOG2E
                    alpha[i] = T.if_then_else(
                        has_prev & (diff_old > EXP2_MIN),
                        T.exp2(diff_old),
                        0.0,
                    )

                for i, j in T.Parallel(BM, BN):
                    ki = k_base + j
                    diff = (S_local[i, j] - shift[i]) * LOG2E
                    p_val = T.if_then_else((ki < k_limit) & (diff > EXP2_MIN), T.exp2(diff), 0.0)
                    S_local[i, j] = p_val
                    P_sh[i, j] = T.Cast(ts, p_val)

                T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                for i, d in T.Parallel(BM, D0):
                    O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        O2_acc[i, d] = O2_acc[i, d] * alpha[i]

                # P @ KV on Tensor Cores (reusing the EXACT same KV*_sh!)
                if use_full_row:
                    T.gemm(P_sh, KV0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(P_sh, KV1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(P_sh, KV2_sh, O2_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(P_sh, KV0_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_sh, KV1_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_sh, KV2_sh, O2_acc)

            # Epilogue
            if normalize_output:
                for i in T.Parallel(BM):
                    l_safe = T.max(l_local[i], 1.0e-30)
                    alpha[i] = 1.0 / l_safe
                    qi = q_base + i
                    if qi < NQ:
                        M[bz, by, qi] = m_local[i]
                        LogL[bz, by, qi] = T.log(l_safe)

                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    if (qi < NQ) & (d < D):
                        O[bz, by, qi, d] = T.Cast(out_ts, O0_acc[i, d] * alpha[i])
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        qi = q_base + i
                        gd = 256 + d
                        if (qi < NQ) & (gd < D):
                            O[bz, by, qi, gd] = T.Cast(out_ts, O1_acc[i, d] * alpha[i])
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        qi = q_base + i
                        gd = 512 + d
                        if (qi < NQ) & (gd < D):
                            O[bz, by, qi, gd] = T.Cast(out_ts, O2_acc[i, d] * alpha[i])
            else:
                for i in T.Parallel(BM):
                    qi = q_base + i
                    if qi < NQ:
                        M[bz, by, qi] = m_local[i]
                        LogL[bz, by, qi] = l_local[i]

                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    if (qi < NQ) & (d < D):
                        O[bz, by, qi, d] = O0_acc[i, d]
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        qi = q_base + i
                        gd = 256 + d
                        if (qi < NQ) & (gd < D):
                            O[bz, by, qi, gd] = O1_acc[i, d]
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        qi = q_base + i
                        gd = 512 + d
                        if (qi < NQ) & (gd < D):
                            O[bz, by, qi, gd] = O2_acc[i, d]

    return cwa_fwd


def make_cwa_bwd_pre_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    head_dim: int,
    block_m: int,
    dtype,
    threads: int = 128,
):
    """Build backward preprocess ``Delta[b, h, q] = sum_d(O * dO)`` ``@T.prim_func``.

    Operates directly on ``(B, H, Q, D)`` with zero layout transposes.

    Buffer contract (``out_idx=None``):
        ``(O, dO, Delta)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NQ, D = int(batch), int(num_heads), int(seq_len_q), int(head_dim)
    BM = int(block_m)
    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    d_min_slice = D0 if n_slices == 1 else (min(D0, D1) if n_slices == 2 else min(D0, D1, D2))
    use_tcopy = d_aligned and _can_tma_copy_2d(BM, d_min_slice, ts)

    @T.prim_func
    def cwa_bwd_pre(
        O: T.Tensor((B, H, NQ, D), ts),
        dO: T.Tensor((B, H, NQ, D), ts),
        Delta: T.Tensor((B, H, NQ), accum),
    ):
        with T.Kernel(H, T.ceildiv(NQ, BM), B, threads=threads) as (by, bx, bz):
            q_base = bx * BM
            # Allocate all 2D TMA tiles first so every 2D tile stays 1024B-aligned.
            o_sh = T.alloc_shared((BM, D0), ts)
            do_sh = T.alloc_shared((BM, D0), ts)
            if n_slices >= 2:
                o1_sh = T.alloc_shared((BM, D1), ts)
                do1_sh = T.alloc_shared((BM, D1), ts)
            if n_slices >= 3:
                o2_sh = T.alloc_shared((BM, D2), ts)
                do2_sh = T.alloc_shared((BM, D2), ts)
            row_sum_sh = T.alloc_shared((BM,), accum)
            if n_slices >= 2:
                part_sh = T.alloc_shared((BM,), accum)
            prod0 = T.alloc_fragment((BM, D0), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            if n_slices >= 2:
                prod1 = T.alloc_fragment((BM, D1), accum)
                part1 = T.alloc_fragment((BM,), accum)
            if n_slices >= 3:
                prod2 = T.alloc_fragment((BM, D2), accum)
                part2 = T.alloc_fragment((BM,), accum)

            if use_tcopy:
                if n_slices == 1:
                    T.copy(O[bz, by, q_base : q_base + BM, :], o_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, :], do_sh)
                else:
                    T.copy(O[bz, by, q_base : q_base + BM, 0:D0], o_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], do_sh)
                    T.copy(O[bz, by, q_base : q_base + BM, 256 : 256 + D1], o1_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, 256 : 256 + D1], do1_sh)
                    if n_slices >= 3:
                        T.copy(O[bz, by, q_base : q_base + BM, 512 : 512 + D2], o2_sh)
                        T.copy(dO[bz, by, q_base : q_base + BM, 512 : 512 + D2], do2_sh)
            else:
                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    ok = (qi < NQ) & (d < D)
                    o_sh[i, d] = T.if_then_else(ok, O[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0))
                    do_sh[i, d] = T.if_then_else(ok, dO[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0))
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        qi = q_base + i
                        gd = 256 + d
                        ok = (qi < NQ) & (gd < D)
                        o1_sh[i, d] = T.if_then_else(ok, O[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0))
                        do1_sh[i, d] = T.if_then_else(
                            ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                        )
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        qi = q_base + i
                        gd = 512 + d
                        ok = (qi < NQ) & (gd < D)
                        o2_sh[i, d] = T.if_then_else(ok, O[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0))
                        do2_sh[i, d] = T.if_then_else(
                            ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                        )

            for i, d in T.Parallel(BM, D0):
                prod0[i, d] = T.Cast(accum, o_sh[i, d]) * T.Cast(accum, do_sh[i, d])
            T.reduce_sum(prod0, row_sum, dim=1, clear=True)
            for i in T.Parallel(BM):
                row_sum_sh[i] = row_sum[i]
            T.sync_threads()

            if n_slices >= 2:
                for i, d in T.Parallel(BM, D1):
                    prod1[i, d] = T.Cast(accum, o1_sh[i, d]) * T.Cast(accum, do1_sh[i, d])
                T.reduce_sum(prod1, part1, dim=1, clear=True)
                for i in T.Parallel(BM):
                    part_sh[i] = part1[i]
                T.sync_threads()
                for i in T.Parallel(BM):
                    row_sum_sh[i] = row_sum_sh[i] + part_sh[i]
                T.sync_threads()

            if n_slices >= 3:
                for i, d in T.Parallel(BM, D2):
                    prod2[i, d] = T.Cast(accum, o2_sh[i, d]) * T.Cast(accum, do2_sh[i, d])
                T.reduce_sum(prod2, part2, dim=1, clear=True)
                for i in T.Parallel(BM):
                    part_sh[i] = part2[i]
                T.sync_threads()
                for i in T.Parallel(BM):
                    row_sum_sh[i] = row_sum_sh[i] + part_sh[i]
                T.sync_threads()

            for i in T.Parallel(BM):
                qi = q_base + i
                if qi < NQ:
                    Delta[bz, by, qi] = row_sum_sh[i]

    return cwa_bwd_pre


def make_cwa_bwd_dsink_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    threads: int = 256,
):
    """Build per-head sink gradient ``dSink[h] = -sum_{b,q} p_sink * Delta`` ``@T.prim_func``.

    Grid: ``(H,)`` with 256-thread SMEM tree reduction (zero atomics).

    Buffer contract (``out_idx=None``):
        ``(Sink, M, LogL, Delta, dSink)``
    """
    accum = "float32"
    B, H, NQ = int(batch), int(num_heads), int(seq_len_q)
    TOTAL = B * NQ
    THR = int(threads)
    STRIDE_ITERS = THR.bit_length() - 1
    HALF_THR = THR // 2
    LOG2E = _LOG2E
    EXP2_MIN = _EXP2_MIN

    @T.prim_func
    def cwa_bwd_dsink(
        Sink: T.Tensor((H,), accum),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        dSink: T.Tensor((H,), accum),
    ):
        with T.Kernel(H, threads=THR) as (by,):
            tid = T.get_thread_binding(0)
            red_sh = T.alloc_shared((THR,), accum)
            acc_v = T.alloc_var(accum)
            sink_v = T.alloc_var(accum)
            sink_v = Sink[by]
            acc_v = 0.0

            for step in T.serial(T.ceildiv(TOTAL, THR)):
                flat = step * THR + tid
                if flat < TOTAL:
                    bz = flat // NQ
                    qi = flat - bz * NQ
                    diff = ((sink_v - M[bz, by, qi]) - LogL[bz, by, qi]) * LOG2E
                    p_sink = T.if_then_else(diff > EXP2_MIN, T.exp2(diff), 0.0)
                    acc_v = acc_v + p_sink * Delta[bz, by, qi]

            red_sh[tid] = acc_v
            T.sync_threads()

            for s_idx in T.serial(STRIDE_ITERS):
                stride = HALF_THR >> s_idx
                if tid < stride:
                    red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                T.sync_threads()

            if tid == 0:
                dSink[by] = -red_sh[0]

    return cwa_bwd_dsink


def make_cwa_bwd_dq_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    implicit: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    tokens_only: bool,
    out_fp32: bool,
    block_m: int,
    block_n: int,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build Blackwell SM100 shared-KV MQA ``dQ`` backward ``@T.prim_func``.

    Loads each ``[BN, D]`` tile of ``KV`` ONCE into swizzled SMEM for ALL THREE
    Tensor-Core GEMMs (``Q @ KV^T``, ``dO @ KV^T``, ``dS @ KV``).

    Grid: ``(H, ceildiv(NQ, BM), B)``.

    Buffer contract (``out_idx=None``):
        ``(Q, KV, Bias, TokenValid, dO, M, LogL, Delta, dQ)``
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"
    out_ts = accum if out_fp32 else ts

    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    N_ENT = 0 if tokens_only else (NK - TL)
    HAS_ENT = N_ENT > 0
    B_Q = NQ if (not tokens_only and (not implicit or HAS_ENT)) else 1
    B_LEN = int(bias_len) if (not tokens_only and (not implicit or HAS_ENT)) else 1
    B_B = B if (not tokens_only and (not implicit or HAS_ENT)) else 1
    TV_B = B if implicit else 1
    TV_LEN = TL if implicit else 1

    BM, BN = int(block_m), int(block_n)
    NUM_Q_BLOCKS = (NQ + BM - 1) // BM
    N_TOK_TILES = (TL + BN - 1) // BN
    N_ENT_TILES = (N_ENT + BN - 1) // BN if HAS_ENT else 0
    WIN = int(window)
    DIAG_OFF = int(diag_offset)
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    MASK_MIN = _MASK_MIN_F32
    EXP2_MIN = _EXP2_MIN

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    d_min_slice = D0 if n_slices == 1 else (min(D0, D1) if n_slices == 2 else min(D0, D1, D2))
    use_bias_sh = (not tokens_only) and (not implicit)
    use_tcopy_q = d_aligned and _can_tma_copy_2d(BM, d_min_slice, ts)
    # Avoid TMA on KV when dense Bias_sh is staged via SIMT or when unaligned TL % BN != 0
    # causes odd-offset entry tiles / entry values bleeding into partial token tiles.
    use_tcopy_kv = (
        d_aligned and (not use_bias_sh) and ((not HAS_ENT) or (TL % BN == 0)) and _can_tma_copy_2d(BN, d_min_slice, ts)
    )
    swz_q0 = use_tcopy_q and _can_swizzle_tma(BM, D0, ts)
    swz_q1 = use_tcopy_q and (n_slices >= 2) and _can_swizzle_tma(BM, D1, ts)
    swz_q2 = use_tcopy_q and (n_slices >= 3) and _can_swizzle_tma(BM, D2, ts)
    swz_k0 = use_tcopy_kv and _can_swizzle_tma(BN, D0, ts)
    swz_k1 = use_tcopy_kv and (n_slices >= 2) and _can_swizzle_tma(BN, D1, ts)
    swz_k2 = use_tcopy_kv and (n_slices >= 3) and _can_swizzle_tma(BN, D2, ts)
    swz_ds = _can_swizzle_tma(BM, BN, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, d_min_slice, threads)
    reverse_q = bool(use_causal_skip and not use_band_skip)
    min_total_tiles = ((1 if TL > 0 else 0) if (use_band_skip or use_causal_skip) else N_TOK_TILES) + N_ENT_TILES
    PIPE_STAGES = max(1, min(int(num_stages), min_total_tiles))

    @T.prim_func
    def cwa_bwd_dq(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        Bias: T.Tensor((B_B, B_Q, B_LEN), bias_ts),
        TokenValid: T.Tensor((TV_B, TV_LEN), "int32"),
        dO: T.Tensor((B, H, NQ, D), ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        dQ: T.Tensor((B, H, NQ, D), out_ts),
    ):
        with T.Kernel(H, NUM_Q_BLOCKS, B, threads=threads) as (by, mx_raw, bz):
            if reverse_q:
                mx = NUM_Q_BLOCKS - 1 - mx_raw
            else:
                mx = mx_raw
            q_base = mx * BM

            # 2D SMEM tiles only (strictly 1024B-aligned)
            Q0_sh = T.alloc_shared((BM, D0), ts)
            dO0_sh = T.alloc_shared((BM, D0), ts)
            KV0_sh = T.alloc_shared((BN, D0), ts)
            dQ0_acc = T.alloc_fragment((BM, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BM, D1), ts)
                dO1_sh = T.alloc_shared((BM, D1), ts)
                KV1_sh = T.alloc_shared((BN, D1), ts)
                dQ1_acc = T.alloc_fragment((BM, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BM, D2), ts)
                dO2_sh = T.alloc_shared((BM, D2), ts)
                KV2_sh = T.alloc_shared((BN, D2), ts)
                dQ2_acc = T.alloc_fragment((BM, D2), accum)
            dS_sh = T.alloc_shared((BM, BN), ts)
            if use_bias_sh:
                Bias_sh = T.alloc_shared((BM, BN), accum)

            # 1D row stats & score tiles in registers (zero <1024B SMEM buffers!)
            M_tile = T.alloc_fragment((BM,), accum)
            LogL_tile = T.alloc_fragment((BM,), accum)
            D_tile = T.alloc_fragment((BM,), accum)
            S_local = T.alloc_fragment((BM, BN), accum)
            dP_local = T.alloc_fragment((BM, BN), accum)

            if swz_q0:
                T.annotate_layout(
                    {
                        Q0_sh: make_swizzled_layout(Q0_sh),
                        dO0_sh: make_swizzled_layout(dO0_sh),
                    }
                )
            if swz_q1:
                T.annotate_layout(
                    {
                        Q1_sh: make_swizzled_layout(Q1_sh),
                        dO1_sh: make_swizzled_layout(dO1_sh),
                    }
                )
            if swz_q2:
                T.annotate_layout(
                    {
                        Q2_sh: make_swizzled_layout(Q2_sh),
                        dO2_sh: make_swizzled_layout(dO2_sh),
                    }
                )
            if swz_k0:
                T.annotate_layout({KV0_sh: make_swizzled_layout(KV0_sh)})
            if swz_k1:
                T.annotate_layout({KV1_sh: make_swizzled_layout(KV1_sh)})
            if swz_k2:
                T.annotate_layout({KV2_sh: make_swizzled_layout(KV2_sh)})
            if swz_ds:
                T.annotate_layout({dS_sh: make_swizzled_layout(dS_sh)})

            # Load Q, dO, M, LogL, Delta once
            if use_tcopy_q:
                if n_slices == 1:
                    T.copy(Q[bz, by, q_base : q_base + BM, :], Q0_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, :], dO0_sh)
                else:
                    T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], dO0_sh)
                    T.copy(Q[bz, by, q_base : q_base + BM, 256 : 256 + D1], Q1_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, 256 : 256 + D1], dO1_sh)
                    if n_slices >= 3:
                        T.copy(Q[bz, by, q_base : q_base + BM, 512 : 512 + D2], Q2_sh)
                        T.copy(dO[bz, by, q_base : q_base + BM, 512 : 512 + D2], dO2_sh)
            else:
                for i, d in T.Parallel(BM, D0):
                    qi = q_base + i
                    ok = (qi < NQ) & (d < D)
                    Q0_sh[i, d] = T.if_then_else(ok, Q[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0))
                    dO0_sh[i, d] = T.if_then_else(ok, dO[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0))
                if n_slices >= 2:
                    for i, d in T.Parallel(BM, D1):
                        qi = q_base + i
                        gd = 256 + d
                        ok = (qi < NQ) & (gd < D)
                        Q1_sh[i, d] = T.if_then_else(ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0))
                        dO1_sh[i, d] = T.if_then_else(
                            ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                        )
                if n_slices >= 3:
                    for i, d in T.Parallel(BM, D2):
                        qi = q_base + i
                        gd = 512 + d
                        ok = (qi < NQ) & (gd < D)
                        Q2_sh[i, d] = T.if_then_else(ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0))
                        dO2_sh[i, d] = T.if_then_else(
                            ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                        )

            T.fill(dQ0_acc, 0.0)
            if n_slices >= 2:
                T.fill(dQ1_acc, 0.0)
            if n_slices >= 3:
                T.fill(dQ2_acc, 0.0)

            for i in T.Parallel(BM):
                qi = q_base + i
                qc = T.min(qi, NQ - 1)
                M_tile[i] = T.if_then_else(qi < NQ, M[bz, by, qc], 0.0)
                LogL_tile[i] = T.if_then_else(qi < NQ, LogL[bz, by, qc], 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qc], 0.0)

            if use_band_skip:
                tok_k_lo = T.max(0, q_base - WIN + 1)
                tok_k_hi = T.min(TL, q_base + BM + DIAG_OFF)
                tok_tile_start = tok_k_lo // BN
                tok_tile_end = T.ceildiv(T.max(0, tok_k_hi), BN)
                n_tok_vis = T.max(0, tok_tile_end - tok_tile_start)
            elif use_causal_skip:
                tok_tile_start = 0
                tok_tile_end = T.ceildiv(T.max(0, T.min(TL, q_base + BM + DIAG_OFF)), BN)
                n_tok_vis = tok_tile_end
            else:
                tok_tile_start = 0
                n_tok_vis = N_TOK_TILES

            total_tiles = n_tok_vis + N_ENT_TILES

            if PIPE_STAGES >= 2:
                for step in T.Pipelined(total_tiles, num_stages=PIPE_STAGES):
                    if HAS_ENT:
                        k_base = T.if_then_else(
                            step < n_tok_vis,
                            (tok_tile_start + step) * BN,
                            TL + (step - n_tok_vis) * BN,
                        )
                        k_limit = T.if_then_else(step < n_tok_vis, TL, NK)
                    else:
                        k_base = (tok_tile_start + step) * BN
                        k_limit = TL

                    # Load shared KV ONCE for all three GEMMs
                    if use_tcopy_kv:
                        if n_slices == 1:
                            T.copy(KV[bz, k_base : k_base + BN, :], KV0_sh)
                        else:
                            T.copy(KV[bz, k_base : k_base + BN, 0:D0], KV0_sh)
                            T.copy(KV[bz, k_base : k_base + BN, 256 : 256 + D1], KV1_sh)
                            if n_slices >= 3:
                                T.copy(KV[bz, k_base : k_base + BN, 512 : 512 + D2], KV2_sh)
                    else:
                        for i, d in T.Parallel(BN, D0):
                            ki = k_base + i
                            KV0_sh[i, d] = T.if_then_else(
                                (ki < k_limit) & (d < D),
                                KV[bz, T.min(ki, NK - 1), T.min(d, D - 1)],
                                T.Cast(ts, 0.0),
                            )
                        if n_slices >= 2:
                            for i, d in T.Parallel(BN, D1):
                                ki = k_base + i
                                gd = 256 + d
                                KV1_sh[i, d] = T.if_then_else(
                                    (ki < k_limit) & (gd < D),
                                    KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )
                        if n_slices >= 3:
                            for i, d in T.Parallel(BN, D2):
                                ki = k_base + i
                                gd = 512 + d
                                KV2_sh[i, d] = T.if_then_else(
                                    (ki < k_limit) & (gd < D),
                                    KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )

                    # Stage dense Bias into SMEM at Stage 0 so zero global reads appear inside
                    # the softmax recomputation loop (prevents PipelinePlanning mis-staging).
                    if use_bias_sh:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            ki = k_base + j
                            qc = T.min(qi, NQ - 1)
                            bc = T.min(ki, B_LEN - 1)
                            Bias_sh[i, j] = T.if_then_else(
                                (qi < NQ) & (ki < k_limit),
                                T.Cast(accum, Bias[bz, qc, bc]),
                                MASK_MIN,
                            )

                    # GEMM 1: S = Q @ KV^T
                    if use_full_row:
                        T.gemm(
                            Q0_sh,
                            KV0_sh,
                            S_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                    # Recompute P in-place in S_local
                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        ki = k_base + j
                        qc = T.min(qi, NQ - 1)
                        if implicit:
                            if HAS_ENT:
                                is_tok = step < n_tok_vis
                                kc_tv = T.min(ki, TV_LEN - 1)
                                tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                                ec = T.min(T.max(ki - TL, 0), B_LEN - 1)
                                b_val = T.if_then_else(
                                    is_tok,
                                    T.if_then_else(tok_ok, 0.0, MASK_MIN),
                                    T.Cast(accum, Bias[bz, qc, ec]),
                                )
                            else:
                                kc_tv = T.min(ki, TV_LEN - 1)
                                tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                                b_val = T.if_then_else(tok_ok, 0.0, MASK_MIN)
                        elif use_bias_sh:
                            b_val = Bias_sh[i, j]
                        else:
                            bc = T.min(ki, B_LEN - 1)
                            b_val = T.Cast(accum, Bias[bz, qc, bc])
                        s_val = S_local[i, j] * SCALE + b_val
                        diff = ((s_val - M_tile[i]) - LogL_tile[i]) * LOG2E
                        S_local[i, j] = T.if_then_else(
                            (qi < NQ) & (ki < k_limit) & (diff > EXP2_MIN),
                            T.exp2(diff),
                            0.0,
                        )

                    # GEMM 2: dP = dO @ KV^T
                    if use_full_row:
                        T.gemm(
                            dO0_sh,
                            KV0_sh,
                            dP_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(dO0_sh, KV0_sh, dP_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True)

                    for i, j in T.Parallel(BM, BN):
                        dS_sh[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_tile[i]))
                    T.sync_threads()

                    # GEMM 3: dQ += dS @ KV
                    if use_full_row:
                        T.gemm(dS_sh, KV0_sh, dQ0_acc, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 2:
                            T.gemm(dS_sh, KV1_sh, dQ1_acc, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(dS_sh, KV2_sh, dQ2_acc, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(dS_sh, KV0_sh, dQ0_acc)
                        if n_slices >= 2:
                            T.gemm(dS_sh, KV1_sh, dQ1_acc)
                        if n_slices >= 3:
                            T.gemm(dS_sh, KV2_sh, dQ2_acc)
                    T.sync_threads()
            else:
                for step in T.serial(total_tiles):
                    if HAS_ENT:
                        k_base = T.if_then_else(
                            step < n_tok_vis,
                            (tok_tile_start + step) * BN,
                            TL + (step - n_tok_vis) * BN,
                        )
                        k_limit = T.if_then_else(step < n_tok_vis, TL, NK)
                    else:
                        k_base = (tok_tile_start + step) * BN
                        k_limit = TL

                    if use_tcopy_kv:
                        if n_slices == 1:
                            T.copy(KV[bz, k_base : k_base + BN, :], KV0_sh)
                        else:
                            T.copy(KV[bz, k_base : k_base + BN, 0:D0], KV0_sh)
                            T.copy(KV[bz, k_base : k_base + BN, 256 : 256 + D1], KV1_sh)
                            if n_slices >= 3:
                                T.copy(KV[bz, k_base : k_base + BN, 512 : 512 + D2], KV2_sh)
                    else:
                        for i, d in T.Parallel(BN, D0):
                            ki = k_base + i
                            KV0_sh[i, d] = T.if_then_else(
                                (ki < k_limit) & (d < D),
                                KV[bz, T.min(ki, NK - 1), T.min(d, D - 1)],
                                T.Cast(ts, 0.0),
                            )
                        if n_slices >= 2:
                            for i, d in T.Parallel(BN, D1):
                                ki = k_base + i
                                gd = 256 + d
                                KV1_sh[i, d] = T.if_then_else(
                                    (ki < k_limit) & (gd < D),
                                    KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )
                        if n_slices >= 3:
                            for i, d in T.Parallel(BN, D2):
                                ki = k_base + i
                                gd = 512 + d
                                KV2_sh[i, d] = T.if_then_else(
                                    (ki < k_limit) & (gd < D),
                                    KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )

                    if use_bias_sh:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            ki = k_base + j
                            qc = T.min(qi, NQ - 1)
                            bc = T.min(ki, B_LEN - 1)
                            Bias_sh[i, j] = T.if_then_else(
                                (qi < NQ) & (ki < k_limit),
                                T.Cast(accum, Bias[bz, qc, bc]),
                                MASK_MIN,
                            )
                    T.sync_threads()

                    # GEMM 1: S = Q @ KV^T
                    if use_full_row:
                        T.gemm(
                            Q0_sh,
                            KV0_sh,
                            S_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                    # Recompute P in-place in S_local
                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        ki = k_base + j
                        qc = T.min(qi, NQ - 1)
                        if implicit:
                            if HAS_ENT:
                                is_tok = step < n_tok_vis
                                kc_tv = T.min(ki, TV_LEN - 1)
                                tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                                ec = T.min(T.max(ki - TL, 0), B_LEN - 1)
                                b_val = T.if_then_else(
                                    is_tok,
                                    T.if_then_else(tok_ok, 0.0, MASK_MIN),
                                    T.Cast(accum, Bias[bz, qc, ec]),
                                )
                            else:
                                kc_tv = T.min(ki, TV_LEN - 1)
                                tok_ok = (ki <= qi) & (ki > qi - WIN) & (TokenValid[bz, kc_tv] != 0)
                                b_val = T.if_then_else(tok_ok, 0.0, MASK_MIN)
                        elif use_bias_sh:
                            b_val = Bias_sh[i, j]
                        else:
                            bc = T.min(ki, B_LEN - 1)
                            b_val = T.Cast(accum, Bias[bz, qc, bc])
                        s_val = S_local[i, j] * SCALE + b_val
                        diff = ((s_val - M_tile[i]) - LogL_tile[i]) * LOG2E
                        S_local[i, j] = T.if_then_else(
                            (qi < NQ) & (ki < k_limit) & (diff > EXP2_MIN),
                            T.exp2(diff),
                            0.0,
                        )

                    # GEMM 2: dP = dO @ KV^T
                    if use_full_row:
                        T.gemm(
                            dO0_sh,
                            KV0_sh,
                            dP_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(dO0_sh, KV0_sh, dP_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True)

                    for i, j in T.Parallel(BM, BN):
                        dS_sh[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_tile[i]))
                    T.sync_threads()

                    # GEMM 3: dQ += dS @ KV
                    if use_full_row:
                        T.gemm(dS_sh, KV0_sh, dQ0_acc, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 2:
                            T.gemm(dS_sh, KV1_sh, dQ1_acc, policy=T.GemmWarpPolicy.FullRow)
                        if n_slices >= 3:
                            T.gemm(dS_sh, KV2_sh, dQ2_acc, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(dS_sh, KV0_sh, dQ0_acc)
                        if n_slices >= 2:
                            T.gemm(dS_sh, KV1_sh, dQ1_acc)
                        if n_slices >= 3:
                            T.gemm(dS_sh, KV2_sh, dQ2_acc)
                    T.sync_threads()

            # Epilogue: apply softmax_scale once
            for i, d in T.Parallel(BM, D0):
                qi = q_base + i
                if (qi < NQ) & (d < D):
                    dQ[bz, by, qi, d] = T.Cast(out_ts, dQ0_acc[i, d] * SCALE)
            if n_slices >= 2:
                for i, d in T.Parallel(BM, D1):
                    qi = q_base + i
                    gd = 256 + d
                    if (qi < NQ) & (gd < D):
                        dQ[bz, by, qi, gd] = T.Cast(out_ts, dQ1_acc[i, d] * SCALE)
            if n_slices >= 3:
                for i, d in T.Parallel(BM, D2):
                    qi = q_base + i
                    gd = 512 + d
                    if (qi < NQ) & (gd < D):
                        dQ[bz, by, qi, gd] = T.Cast(out_ts, dQ2_acc[i, d] * SCALE)

    return cwa_bwd_dq


def make_cwa_bwd_dkv_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    bias_len: int,
    bias_dtype,
    softmax_scale: float,
    dtype,
    region: str,
    implicit: bool,
    write_dbias: bool,
    alias_dkv: bool,
    alias_dbias: bool,
    window: int,
    use_band_skip: bool,
    use_causal_skip: bool,
    diag_offset: int,
    g_splits: int,
    merge_dkv_acc: bool,
    block_m: int,
    block_n: int,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build zero-atomic Blackwell SM100 shared-KV ``dKV`` + ``dBias`` backward ``@T.prim_func``.

    * ``region == "token"`` covers ``k in [0, tok_len)``.
    * ``region == "entry"`` covers ``k in [tok_len, seq_len_kv)``.

    When ``write_dbias=True`` (``g_splits == 1``):
        Each CTA owns one disjoint KV tile ``[k_start, k_end)``, loads ``KV``
        ONCE, loops over active ``q_blocks``, loads ``Bias`` ONCE into SMEM
        for all ``H`` heads (``H``x bias HBM reduction), pipelines across ``H``
        heads to accumulate ``dKV`` and register-resident ``dBias_local``, and
        stores ``dBias`` once with zero atomics (zeroing skipped ``q_blocks``
        via ``tid``-strided ``T.serial`` to avoid fp16/bf16 vectorizer bugs).

    When ``write_dbias=False`` (implicit token region or sparse top-k token
    region):
        Supports ``g_splits >= 1`` dividing ``H`` and flattens ``(q_step, h)``
        into a single uninterrupted ``T.Pipelined`` loop.

    Buffer contract (``out_idx=None``):
        ``(Q, KV, Bias, TokenValid, dO, M, LogL, Delta, dKVIn, dBiasIn, dKV, dBias)``
        with optional ``input_output_aliases`` mapping ``8 -> 0`` when
        ``alias_dkv=True`` and ``9 -> 1`` when ``alias_dbias=True``.
    """
    from tilelang.layout import make_swizzled_layout

    if region not in ("token", "entry"):
        raise ValueError(f"region must be 'token' or 'entry', got {region!r}")
    is_entry = region == "entry"
    ts = _dtype_str(dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"

    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    REG_START = TL if is_entry else 0
    REG_END = NK if is_entry else TL
    REG_LEN = REG_END - REG_START
    GS = 1 if write_dbias else int(g_splits)
    if H % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide num_heads ({H}).")
    H_SUB = H // GS

    USE_IMPLICIT_TOK = bool(implicit and not is_entry)
    B_B = B if not USE_IMPLICIT_TOK else 1
    B_Q = NQ if not USE_IMPLICIT_TOK else 1
    B_LEN = int(bias_len) if not USE_IMPLICIT_TOK else 1
    BIAS_COL_OFF = (0 if implicit else TL) if is_entry else 0
    TV_B = B if USE_IMPLICIT_TOK else 1
    TV_LEN = TL if USE_IMPLICIT_TOK else 1

    BM, BN = int(block_m), int(block_n)
    NUM_Q_BLOCKS = (NQ + BM - 1) // BM
    NUM_K_BLOCKS = (REG_LEN + BN - 1) // BN
    WIN = int(window)
    DIAG_OFF = int(diag_offset)
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    MASK_MIN = _MASK_MIN_F32
    EXP2_MIN = _EXP2_MIN

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    d_min_slice = D0 if n_slices == 1 else (min(D0, D1) if n_slices == 2 else min(D0, D1, D2))
    use_tcopy_q = d_aligned and _can_tma_copy_2d(BM, d_min_slice, ts)
    use_tcopy_kv = d_aligned and _can_tma_copy_2d(BN, d_min_slice, ts)
    swz_q0 = use_tcopy_q and _can_swizzle_tma(BM, D0, ts)
    swz_q1 = use_tcopy_q and (n_slices >= 2) and _can_swizzle_tma(BM, D1, ts)
    swz_q2 = use_tcopy_q and (n_slices >= 3) and _can_swizzle_tma(BM, D2, ts)
    swz_k0 = use_tcopy_kv and _can_swizzle_tma(BN, D0, ts)
    swz_k1 = use_tcopy_kv and (n_slices >= 2) and _can_swizzle_tma(BN, D1, ts)
    swz_k2 = use_tcopy_kv and (n_slices >= 3) and _can_swizzle_tma(BN, D2, ts)
    swz_p = _can_swizzle_tma(BM, BN, ts)

    DKV_OUT_SHAPE = (B, NK, D) if GS == 1 else (B, GS, TL, D)
    DKV_OUT_TS = ts if GS == 1 else accum
    DKV_IN_SHAPE = DKV_OUT_SHAPE if alias_dkv else (1,)
    DKV_IN_TS = DKV_OUT_TS if alias_dkv else "int32"
    DBIAS_OUT_SHAPE = (B_B, B_Q, B_LEN) if write_dbias else (1, 1, 1)
    DBIAS_OUT_TS = bias_ts if write_dbias else accum
    DBIAS_IN_SHAPE = DBIAS_OUT_SHAPE if alias_dbias else (1,)
    DBIAS_IN_TS = bias_ts if alias_dbias else "int32"
    if write_dbias:
        PIPE_STAGES = max(1, min(int(num_stages), H))
    else:
        min_active_iters = H_SUB if (use_band_skip or use_causal_skip) else (NUM_Q_BLOCKS * H_SUB)
        PIPE_STAGES = max(1, min(int(num_stages), min_active_iters))

    @T.prim_func
    def cwa_bwd_dkv(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        Bias: T.Tensor((B_B, B_Q, B_LEN), bias_ts),
        TokenValid: T.Tensor((TV_B, TV_LEN), "int32"),
        dO: T.Tensor((B, H, NQ, D), ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        dKVIn: T.Tensor(DKV_IN_SHAPE, DKV_IN_TS),
        dBiasIn: T.Tensor(DBIAS_IN_SHAPE, DBIAS_IN_TS),
        dKV: T.Tensor(DKV_OUT_SHAPE, DKV_OUT_TS),
        dBias: T.Tensor(DBIAS_OUT_SHAPE, DBIAS_OUT_TS),
    ):
        with T.Kernel(GS, NUM_K_BLOCKS, B, threads=threads) as (gs_idx, kx, bz):
            tid = T.get_thread_binding(0)
            k_base = REG_START + kx * BN
            k_limit = T.min(REG_END, k_base + BN)

            # 2D SMEM tiles only (strictly >= 1024B & 1024B-aligned)
            KV0_sh = T.alloc_shared((BN, D0), ts)
            Q0_sh = T.alloc_shared((BM, D0), ts)
            dO0_sh = T.alloc_shared((BM, D0), ts)
            dKV0_acc = T.alloc_fragment((BN, D0), accum)
            if not merge_dkv_acc:
                dK0_acc = T.alloc_fragment((BN, D0), accum)
            if n_slices >= 2:
                KV1_sh = T.alloc_shared((BN, D1), ts)
                Q1_sh = T.alloc_shared((BM, D1), ts)
                dO1_sh = T.alloc_shared((BM, D1), ts)
                dKV1_acc = T.alloc_fragment((BN, D1), accum)
                if not merge_dkv_acc:
                    dK1_acc = T.alloc_fragment((BN, D1), accum)
            if n_slices >= 3:
                KV2_sh = T.alloc_shared((BN, D2), ts)
                Q2_sh = T.alloc_shared((BM, D2), ts)
                dO2_sh = T.alloc_shared((BM, D2), ts)
                dKV2_acc = T.alloc_fragment((BN, D2), accum)
                if not merge_dkv_acc:
                    dK2_acc = T.alloc_fragment((BN, D2), accum)

            P_dS_sh = T.alloc_shared((BM, BN), ts)
            if write_dbias:
                Bias_sh = T.alloc_shared((BM, BN), accum)
                dBias_acc = T.alloc_fragment((BM, BN), accum)

            # 1D row stats & score tiles in registers (zero <1024B SMEM buffers!)
            M_tile = T.alloc_fragment((BM,), accum)
            LogL_tile = T.alloc_fragment((BM,), accum)
            D_tile = T.alloc_fragment((BM,), accum)
            if USE_IMPLICIT_TOK:
                TV_tile = T.alloc_fragment((BN,), "int32")
            S_local = T.alloc_fragment((BM, BN), accum)
            dP_local = T.alloc_fragment((BM, BN), accum)

            if swz_k0:
                T.annotate_layout({KV0_sh: make_swizzled_layout(KV0_sh)})
            if swz_k1:
                T.annotate_layout({KV1_sh: make_swizzled_layout(KV1_sh)})
            if swz_k2:
                T.annotate_layout({KV2_sh: make_swizzled_layout(KV2_sh)})
            if swz_q0:
                T.annotate_layout(
                    {
                        Q0_sh: make_swizzled_layout(Q0_sh),
                        dO0_sh: make_swizzled_layout(dO0_sh),
                    }
                )
            if swz_q1:
                T.annotate_layout(
                    {
                        Q1_sh: make_swizzled_layout(Q1_sh),
                        dO1_sh: make_swizzled_layout(dO1_sh),
                    }
                )
            if swz_q2:
                T.annotate_layout(
                    {
                        Q2_sh: make_swizzled_layout(Q2_sh),
                        dO2_sh: make_swizzled_layout(dO2_sh),
                    }
                )
            if swz_p:
                T.annotate_layout({P_dS_sh: make_swizzled_layout(P_dS_sh)})

            # Load KV tile ONCE per CTA
            if use_tcopy_kv:
                if n_slices == 1:
                    T.copy(KV[bz, k_base : k_base + BN, :], KV0_sh)
                else:
                    T.copy(KV[bz, k_base : k_base + BN, 0:D0], KV0_sh)
                    T.copy(KV[bz, k_base : k_base + BN, 256 : 256 + D1], KV1_sh)
                    if n_slices >= 3:
                        T.copy(KV[bz, k_base : k_base + BN, 512 : 512 + D2], KV2_sh)
            else:
                for i, d in T.Parallel(BN, D0):
                    ki = k_base + i
                    KV0_sh[i, d] = T.if_then_else(
                        (ki < k_limit) & (d < D),
                        KV[bz, T.min(ki, NK - 1), T.min(d, D - 1)],
                        T.Cast(ts, 0.0),
                    )
                if n_slices >= 2:
                    for i, d in T.Parallel(BN, D1):
                        ki = k_base + i
                        gd = 256 + d
                        KV1_sh[i, d] = T.if_then_else(
                            (ki < k_limit) & (gd < D),
                            KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                            T.Cast(ts, 0.0),
                        )
                if n_slices >= 3:
                    for i, d in T.Parallel(BN, D2):
                        ki = k_base + i
                        gd = 512 + d
                        KV2_sh[i, d] = T.if_then_else(
                            (ki < k_limit) & (gd < D),
                            KV[bz, T.min(ki, NK - 1), T.min(gd, D - 1)],
                            T.Cast(ts, 0.0),
                        )

            T.fill(dKV0_acc, 0.0)
            if not merge_dkv_acc:
                T.fill(dK0_acc, 0.0)
            if n_slices >= 2:
                T.fill(dKV1_acc, 0.0)
                if not merge_dkv_acc:
                    T.fill(dK1_acc, 0.0)
            if n_slices >= 3:
                T.fill(dKV2_acc, 0.0)
                if not merge_dkv_acc:
                    T.fill(dK2_acc, 0.0)

            # Determine active query block range [q_start, q_end) for this KV tile
            if (not is_entry) and use_band_skip:
                q_start = T.min(NUM_Q_BLOCKS, T.max(0, k_base - DIAG_OFF) // BM)
                q_end = T.max(q_start, T.min(NUM_Q_BLOCKS, T.ceildiv(T.max(0, k_limit - 1 + WIN), BM)))
            elif (not is_entry) and use_causal_skip:
                q_start = T.min(NUM_Q_BLOCKS, T.max(0, k_base - DIAG_OFF) // BM)
                q_end = NUM_Q_BLOCKS
            else:
                q_start = 0
                q_end = NUM_Q_BLOCKS
            num_q = T.max(0, q_end - q_start)

            if write_dbias:
                # Zero skipped leading q_blocks [0, q_start) and trailing [q_end, NUM_Q_BLOCKS)
                # using tid-strided T.serial to avoid TileLang fp16/bf16 constant-store vectorization issues.
                if (not is_entry) and (use_band_skip or use_causal_skip):
                    for z_mx in T.serial(q_start):
                        z_qbase = z_mx * BM
                        for z_step in T.serial(T.ceildiv(BM * BN, threads)):
                            z_flat = z_step * threads + tid
                            if z_flat < BM * BN:
                                z_i = z_flat // BN
                                z_j = z_flat - z_i * BN
                                z_qi = z_qbase + z_i
                                z_ki = k_base + z_j
                                if (z_qi < NQ) & (z_ki < k_limit):
                                    dBias[bz, z_qi, BIAS_COL_OFF + (z_ki - REG_START)] = T.Cast(bias_ts, 0.0)
                    for z_off in T.serial(NUM_Q_BLOCKS - q_end):
                        z_qbase = (q_end + z_off) * BM
                        for z_step in T.serial(T.ceildiv(BM * BN, threads)):
                            z_flat = z_step * threads + tid
                            if z_flat < BM * BN:
                                z_i = z_flat // BN
                                z_j = z_flat - z_i * BN
                                z_qi = z_qbase + z_i
                                z_ki = k_base + z_j
                                if (z_qi < NQ) & (z_ki < k_limit):
                                    dBias[bz, z_qi, BIAS_COL_OFF + (z_ki - REG_START)] = T.Cast(bias_ts, 0.0)

                # Walk active q_blocks: load Bias ONCE per q_block across ALL H heads!
                for q_step in T.serial(num_q):
                    m_iter = q_start + q_step
                    q_base = m_iter * BM

                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        ki = k_base + j
                        col_idx = BIAS_COL_OFF + (ki - REG_START)
                        Bias_sh[i, j] = T.if_then_else(
                            (qi < NQ) & (ki < k_limit),
                            T.Cast(accum, Bias[bz, T.min(qi, NQ - 1), T.min(col_idx, B_LEN - 1)]),
                            MASK_MIN,
                        )
                    T.fill(dBias_acc, 0.0)
                    T.sync_threads()

                    for by in T.Pipelined(H, num_stages=PIPE_STAGES):
                        if use_tcopy_q:
                            if n_slices == 1:
                                T.copy(Q[bz, by, q_base : q_base + BM, :], Q0_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, :], dO0_sh)
                            else:
                                T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], dO0_sh)
                                T.copy(Q[bz, by, q_base : q_base + BM, 256 : 256 + D1], Q1_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, 256 : 256 + D1], dO1_sh)
                                if n_slices >= 3:
                                    T.copy(Q[bz, by, q_base : q_base + BM, 512 : 512 + D2], Q2_sh)
                                    T.copy(dO[bz, by, q_base : q_base + BM, 512 : 512 + D2], dO2_sh)
                        else:
                            for i, d in T.Parallel(BM, D0):
                                qi = q_base + i
                                ok = (qi < NQ) & (d < D)
                                Q0_sh[i, d] = T.if_then_else(
                                    ok, Q[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0)
                                )
                                dO0_sh[i, d] = T.if_then_else(
                                    ok, dO[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0)
                                )
                            if n_slices >= 2:
                                for i, d in T.Parallel(BM, D1):
                                    qi = q_base + i
                                    gd = 256 + d
                                    ok = (qi < NQ) & (gd < D)
                                    Q1_sh[i, d] = T.if_then_else(
                                        ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                                    dO1_sh[i, d] = T.if_then_else(
                                        ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                            if n_slices >= 3:
                                for i, d in T.Parallel(BM, D2):
                                    qi = q_base + i
                                    gd = 512 + d
                                    ok = (qi < NQ) & (gd < D)
                                    Q2_sh[i, d] = T.if_then_else(
                                        ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                                    dO2_sh[i, d] = T.if_then_else(
                                        ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )

                        for i in T.Parallel(BM):
                            qi = q_base + i
                            qc = T.min(qi, NQ - 1)
                            M_tile[i] = T.if_then_else(qi < NQ, M[bz, by, qc], 0.0)
                            LogL_tile[i] = T.if_then_else(qi < NQ, LogL[bz, by, qc], 0.0)
                            D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qc], 0.0)

                        # S = Q @ KV^T
                        T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            ki = k_base + j
                            s_val = S_local[i, j] * SCALE + Bias_sh[i, j]
                            diff = ((s_val - M_tile[i]) - LogL_tile[i]) * LOG2E
                            p_val = T.if_then_else(
                                (qi < NQ) & (ki < k_limit) & (diff > EXP2_MIN),
                                T.exp2(diff),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_dS_sh[i, j] = T.Cast(ts, p_val)

                        # dV += P^T @ dO
                        T.gemm(P_dS_sh, dO0_sh, dKV0_acc, transpose_A=True)
                        if n_slices >= 2:
                            T.gemm(P_dS_sh, dO1_sh, dKV1_acc, transpose_A=True)
                        if n_slices >= 3:
                            T.gemm(P_dS_sh, dO2_sh, dKV2_acc, transpose_A=True)

                        # dP = dO @ KV^T
                        T.gemm(dO0_sh, KV0_sh, dP_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True)

                        # dS = P * (dP - Delta); accumulate dBias across H in registers
                        for i, j in T.Parallel(BM, BN):
                            ds_val = S_local[i, j] * (dP_local[i, j] - D_tile[i])
                            dBias_acc[i, j] = dBias_acc[i, j] + ds_val
                            if merge_dkv_acc:
                                P_dS_sh[i, j] = T.Cast(ts, ds_val * SCALE)
                            else:
                                P_dS_sh[i, j] = T.Cast(ts, ds_val)

                        # dK += dS^T @ Q (merged into dKV_acc or accumulated in dK_acc)
                        if merge_dkv_acc:
                            T.gemm(P_dS_sh, Q0_sh, dKV0_acc, transpose_A=True)
                            if n_slices >= 2:
                                T.gemm(P_dS_sh, Q1_sh, dKV1_acc, transpose_A=True)
                            if n_slices >= 3:
                                T.gemm(P_dS_sh, Q2_sh, dKV2_acc, transpose_A=True)
                        else:
                            T.gemm(P_dS_sh, Q0_sh, dK0_acc, transpose_A=True)
                            if n_slices >= 2:
                                T.gemm(P_dS_sh, Q1_sh, dK1_acc, transpose_A=True)
                            if n_slices >= 3:
                                T.gemm(P_dS_sh, Q2_sh, dK2_acc, transpose_A=True)

                    # Store head-summed dBias tile ONCE with zero atomics
                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        ki = k_base + j
                        if (qi < NQ) & (ki < k_limit):
                            dBias[bz, qi, BIAS_COL_OFF + (ki - REG_START)] = T.Cast(bias_ts, dBias_acc[i, j])
                    T.sync_threads()
            else:
                # Preload loop-invariant TokenValid[bz, k_base:k_base+BN] into registers
                # BEFORE T.Pipelined so zero global reads appear inside the P_dS_sh store loop
                # (prevents PipelinePlanning from mis-staging the softmax loop into stage 0).
                for j in T.Parallel(BN):
                    ki = k_base + j
                    TV_tile[j] = T.if_then_else(
                        ki < k_limit,
                        TokenValid[bz, T.min(ki, TV_LEN - 1)],
                        0,
                    )

                # Implicit token region (no dBias): single flattened T.Pipelined loop over (q_step, h_sub).
                # Guard num_q > 0 so T.Pipelined never executes with 0 iterations when a KV tile
                # sits completely outside every query's causal/window band.
                h_base = gs_idx * H_SUB
                has_q_work = T.if_then_else(num_q > 0, 1, 0)
                for _has_q in T.serial(has_q_work):
                    for idx in T.Pipelined(num_q * H_SUB, num_stages=PIPE_STAGES):
                        q_step = idx // H_SUB
                        by = h_base + (idx - q_step * H_SUB)
                        m_iter = q_start + q_step
                        q_base = m_iter * BM

                        if use_tcopy_q:
                            if n_slices == 1:
                                T.copy(Q[bz, by, q_base : q_base + BM, :], Q0_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, :], dO0_sh)
                            else:
                                T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], dO0_sh)
                                T.copy(Q[bz, by, q_base : q_base + BM, 256 : 256 + D1], Q1_sh)
                                T.copy(dO[bz, by, q_base : q_base + BM, 256 : 256 + D1], dO1_sh)
                                if n_slices >= 3:
                                    T.copy(Q[bz, by, q_base : q_base + BM, 512 : 512 + D2], Q2_sh)
                                    T.copy(dO[bz, by, q_base : q_base + BM, 512 : 512 + D2], dO2_sh)
                        else:
                            for i, d in T.Parallel(BM, D0):
                                qi = q_base + i
                                ok = (qi < NQ) & (d < D)
                                Q0_sh[i, d] = T.if_then_else(
                                    ok, Q[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0)
                                )
                                dO0_sh[i, d] = T.if_then_else(
                                    ok, dO[bz, by, T.min(qi, NQ - 1), T.min(d, D - 1)], T.Cast(ts, 0.0)
                                )
                            if n_slices >= 2:
                                for i, d in T.Parallel(BM, D1):
                                    qi = q_base + i
                                    gd = 256 + d
                                    ok = (qi < NQ) & (gd < D)
                                    Q1_sh[i, d] = T.if_then_else(
                                        ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                                    dO1_sh[i, d] = T.if_then_else(
                                        ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                            if n_slices >= 3:
                                for i, d in T.Parallel(BM, D2):
                                    qi = q_base + i
                                    gd = 512 + d
                                    ok = (qi < NQ) & (gd < D)
                                    Q2_sh[i, d] = T.if_then_else(
                                        ok, Q[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                                    dO2_sh[i, d] = T.if_then_else(
                                        ok, dO[bz, by, T.min(qi, NQ - 1), T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )

                        for i in T.Parallel(BM):
                            qi = q_base + i
                            qc = T.min(qi, NQ - 1)
                            M_tile[i] = T.if_then_else(qi < NQ, M[bz, by, qc], 0.0)
                            LogL_tile[i] = T.if_then_else(qi < NQ, LogL[bz, by, qc], 0.0)
                            D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qc], 0.0)

                        T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            ki = k_base + j
                            tok_ok = (ki <= qi) & (ki > qi - WIN) & (TV_tile[j] != 0)
                            b_val = T.if_then_else(tok_ok, 0.0, MASK_MIN)
                            s_val = S_local[i, j] * SCALE + b_val
                            diff = ((s_val - M_tile[i]) - LogL_tile[i]) * LOG2E
                            p_val = T.if_then_else(
                                (qi < NQ) & (ki < k_limit) & (diff > EXP2_MIN),
                                T.exp2(diff),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_dS_sh[i, j] = T.Cast(ts, p_val)

                        T.gemm(P_dS_sh, dO0_sh, dKV0_acc, transpose_A=True)
                        if n_slices >= 2:
                            T.gemm(P_dS_sh, dO1_sh, dKV1_acc, transpose_A=True)
                        if n_slices >= 3:
                            T.gemm(P_dS_sh, dO2_sh, dKV2_acc, transpose_A=True)

                        T.gemm(dO0_sh, KV0_sh, dP_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True)

                        for i, j in T.Parallel(BM, BN):
                            ds_val = S_local[i, j] * (dP_local[i, j] - D_tile[i])
                            if merge_dkv_acc:
                                P_dS_sh[i, j] = T.Cast(ts, ds_val * SCALE)
                            else:
                                P_dS_sh[i, j] = T.Cast(ts, ds_val)

                        if merge_dkv_acc:
                            T.gemm(P_dS_sh, Q0_sh, dKV0_acc, transpose_A=True)
                            if n_slices >= 2:
                                T.gemm(P_dS_sh, Q1_sh, dKV1_acc, transpose_A=True)
                            if n_slices >= 3:
                                T.gemm(P_dS_sh, Q2_sh, dKV2_acc, transpose_A=True)
                        else:
                            T.gemm(P_dS_sh, Q0_sh, dK0_acc, transpose_A=True)
                            if n_slices >= 2:
                                T.gemm(P_dS_sh, Q1_sh, dK1_acc, transpose_A=True)
                            if n_slices >= 3:
                                T.gemm(P_dS_sh, Q2_sh, dK2_acc, transpose_A=True)

            # Epilogue: write dKV = dV + dK * scale
            for i, d in T.Parallel(BN, D0):
                ki = k_base + i
                if (ki < k_limit) & (d < D):
                    if merge_dkv_acc:
                        val0 = dKV0_acc[i, d]
                    else:
                        val0 = dKV0_acc[i, d] + dK0_acc[i, d] * SCALE
                    if GS == 1:
                        dKV[bz, ki, d] = T.Cast(DKV_OUT_TS, val0)
                    else:
                        dKV[bz, gs_idx, ki, d] = val0
            if n_slices >= 2:
                for i, d in T.Parallel(BN, D1):
                    ki = k_base + i
                    gd = 256 + d
                    if (ki < k_limit) & (gd < D):
                        if merge_dkv_acc:
                            val1 = dKV1_acc[i, d]
                        else:
                            val1 = dKV1_acc[i, d] + dK1_acc[i, d] * SCALE
                        if GS == 1:
                            dKV[bz, ki, gd] = T.Cast(DKV_OUT_TS, val1)
                        else:
                            dKV[bz, gs_idx, ki, gd] = val1
            if n_slices >= 3:
                for i, d in T.Parallel(BN, D2):
                    ki = k_base + i
                    gd = 512 + d
                    if (ki < k_limit) & (gd < D):
                        if merge_dkv_acc:
                            val2 = dKV2_acc[i, d]
                        else:
                            val2 = dKV2_acc[i, d] + dK2_acc[i, d] * SCALE
                        if GS == 1:
                            dKV[bz, ki, gd] = T.Cast(DKV_OUT_TS, val2)
                        else:
                            dKV[bz, gs_idx, ki, gd] = val2

    return cwa_bwd_dkv


def make_cwa_bwd_reduce_dkv_prim_func(
    *,
    batch: int,
    g_splits: int,
    tok_len: int,
    seq_len_kv: int,
    head_dim: int,
    dtype,
    block_n: int = 32,
    threads: int = 128,
):
    """Reduce split-G ``dKV_part (B, GS, tok_len, D)`` into ``dKV (B, NK, D)`` (writing ``[:, :tok_len, :]``).

    Buffer contract (``out_idx=None``):
        ``(dKVPart, dKV)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, GS, TL, NK, D = int(batch), int(g_splits), int(tok_len), int(seq_len_kv), int(head_dim)
    BN = int(block_n)
    THR = int(threads)

    @T.prim_func
    def cwa_bwd_reduce_dkv(
        dKVPart: T.Tensor((B, GS, TL, D), accum),
        dKV: T.Tensor((B, NK, D), ts),
    ):
        with T.Kernel(T.ceildiv(TL, BN), B, threads=THR) as (kx, bz):
            tid = T.get_thread_binding(0)
            k_base = kx * BN
            total = BN * D
            acc_v = T.alloc_var(accum)

            for step in T.serial(T.ceildiv(total, THR)):
                flat = step * THR + tid
                if flat < total:
                    i = flat // D
                    d = flat - i * D
                    ki = k_base + i
                    if ki < TL:
                        acc_v = 0.0
                        for s in T.serial(GS):
                            acc_v = acc_v + dKVPart[bz, s, ki, d]
                        dKV[bz, ki, d] = T.Cast(ts, acc_v)

    return cwa_bwd_reduce_dkv


# =============================================================================
# Kernel Group 2: Sparse Top-K (entry_topk) Forward + Backward + Zero-Atomic CSR
# =============================================================================


def make_cwa_dedupe_topk_prim_func(
    *,
    batch: int,
    seq_len_q: int,
    k_sel: int,
    n_entries: int,
    threads: int = 128,
):
    """Deduplicate & compact ``entry_topk (B, Q, K_sel)`` per ``(b, q)`` row in pure TileLang.

    Maps out-of-range ids (``< 0`` or ``>= n_entries``) to ``INF_ID``, sorts
    ascending via SMEM bitonic sort (arithmetic pair indexing, zero bitwise XOR)
    for ``K_sel <= 4096`` (or zero-SMEM pairwise dedupe for ``K_sel > 4096``),
    compacts unique valid ids to ``[0, n_valid)``, pads ``[n_valid, K_sel)``
    with ``-1``, and emits ``ValidCounts[b, q] = n_valid``.

    Buffer contract (``out_idx=None``):
        ``(EntryTopk, DedupedTopk, ValidCounts)``
    """
    B, NQ, K = int(batch), int(seq_len_q), int(k_sel)
    NE = int(n_entries)
    THR = int(threads)
    INF_ID = _INF_ID

    if K == 1:

        @T.prim_func
        def cwa_dedupe_topk_k1(
            EntryTopk: T.Tensor((B, NQ, 1), "int32"),
            DedupedTopk: T.Tensor((B, NQ, 1), "int32"),
            ValidCounts: T.Tensor((B, NQ), "int32"),
        ):
            with T.Kernel(T.ceildiv(NQ, THR), B, threads=THR) as (qx_blk, bz):
                tid = T.get_thread_binding(0)
                qi = qx_blk * THR + tid
                if qi < NQ:
                    v = EntryTopk[bz, qi, 0]
                    ok = (v >= 0) & (v < NE)
                    DedupedTopk[bz, qi, 0] = T.if_then_else(ok, v, -1)
                    ValidCounts[bz, qi] = T.if_then_else(ok, 1, 0)

        return cwa_dedupe_topk_k1

    if K <= 4096:
        K_PAD = 1 << (K - 1).bit_length()
        HALF = K_PAD // 2
        LOG_K = K_PAD.bit_length() - 1

        @T.prim_func
        def cwa_dedupe_topk_bitonic(
            EntryTopk: T.Tensor((B, NQ, K), "int32"),
            DedupedTopk: T.Tensor((B, NQ, K), "int32"),
            ValidCounts: T.Tensor((B, NQ), "int32"),
        ):
            with T.Kernel(NQ, B, threads=THR) as (qi, bz):
                tid = T.get_thread_binding(0)
                ids_sh = T.alloc_shared((K_PAD,), "int32")
                cnt_sh = T.alloc_shared((1,), "int32")
                cnt_v = T.alloc_var("int32")
                prev_v = T.alloc_var("int32")
                val_v = T.alloc_var("int32")
                a_v = T.alloc_var("int32")
                b_v = T.alloc_var("int32")
                nv_v = T.alloc_var("int32")

                for step in T.serial(T.ceildiv(K_PAD, THR)):
                    idx = step * THR + tid
                    if idx < K_PAD:
                        if idx < K:
                            raw = EntryTopk[bz, qi, idx]
                            ids_sh[idx] = T.if_then_else((raw >= 0) & (raw < NE), raw, INF_ID)
                        else:
                            ids_sh[idx] = INF_ID
                T.sync_threads()

                # Bitonic sort ascending (pure arithmetic pair indexing, zero XOR).
                # Note: dir_v MUST be derived from pair index `p >> s_idx` rather than `i0 >> s_exp`
                # because TVM's ConstIntBoundAnalyzer mis-folds `(i0 >> (s_idx + 1))` to 0 when
                # `i0` involves a variable shift `1 << (s_idx - j_rev)`. Since each 2^s_exp block
                # contains exactly 2^s_idx pairs, `(i0 >> s_exp) == (p >> s_idx)` identically.
                for s_idx in T.serial(LOG_K):
                    s_exp = s_idx + 1
                    for j_rev in T.serial(s_exp):
                        j_exp = s_exp - 1 - j_rev
                        j_step = 1 << j_exp
                        two_j = j_step * 2
                        for p_iter in T.serial(T.ceildiv(HALF, THR)):
                            p = p_iter * THR + tid
                            if p < HALF:
                                blk = p >> j_exp
                                off = p & (j_step - 1)
                                i0 = blk * two_j + off
                                i1 = i0 + j_step
                                a_v = ids_sh[i0]
                                b_v = ids_sh[i1]
                                dir_v = (p >> s_idx) & 1
                                if T.if_then_else(dir_v == 0, a_v > b_v, a_v < b_v):
                                    ids_sh[i0] = b_v
                                    ids_sh[i1] = a_v
                        T.sync_threads()

                # In-place unique compaction on tid == 0
                if tid == 0:
                    cnt_v = 0
                    prev_v = -1
                    for k_i in T.serial(K):
                        val_v = ids_sh[k_i]
                        if (val_v < NE) & (val_v != prev_v):
                            ids_sh[T.min(T.max(cnt_v, 0), K_PAD - 1)] = val_v
                            cnt_v = cnt_v + 1
                            prev_v = val_v
                    cnt_sh[0] = cnt_v
                    ValidCounts[bz, qi] = cnt_v
                T.sync_threads()

                nv_v = cnt_sh[0]
                for step in T.serial(T.ceildiv(K, THR)):
                    idx = step * THR + tid
                    if idx < K:
                        DedupedTopk[bz, qi, idx] = T.if_then_else(idx < nv_v, ids_sh[idx], -1)

        return cwa_dedupe_topk_bitonic

    @T.prim_func
    def cwa_dedupe_topk_large(
        EntryTopk: T.Tensor((B, NQ, K), "int32"),
        DedupedTopk: T.Tensor((B, NQ, K), "int32"),
        ValidCounts: T.Tensor((B, NQ), "int32"),
    ):
        with T.Kernel(NQ, B, threads=THR) as (qi, bz):
            tid = T.get_thread_binding(0)
            if tid == 0:
                cnt_v = T.alloc_var("int32")
                cand_v = T.alloc_var("int32")
                dup_v = T.alloc_var("int32")
                cnt_v = 0
                for k_i in T.serial(K):
                    cand_v = EntryTopk[bz, qi, k_i]
                    if (cand_v >= 0) & (cand_v < NE):
                        dup_v = 0
                        for j_i in T.serial(cnt_v):
                            if DedupedTopk[bz, qi, j_i] == cand_v:
                                dup_v = 1
                        if dup_v == 0:
                            DedupedTopk[bz, qi, cnt_v] = cand_v
                            cnt_v = cnt_v + 1
                ValidCounts[bz, qi] = cnt_v
                for k_i in T.serial(K - cnt_v):
                    DedupedTopk[bz, qi, cnt_v + k_i] = -1

    return cwa_dedupe_topk_large


def make_cwa_selection_bias_prim_func(
    *,
    batch: int,
    seq_len_q: int,
    k_sel: int,
    n_entries: int,
    threads: int = 128,
):
    """Expand ``entry_topk (B, Q, K_sel)`` into dense fp32 entry bias ``(B, Q, E)`` (sink-free path).

    Buffer contract (``out_idx=None``):
        ``(EntryTopk, EntryBias)``
    """
    B, NQ, K, NE = int(batch), int(seq_len_q), int(k_sel), int(n_entries)
    K_BUF = max(1, K)
    THR = int(threads)
    CHUNK = 256
    MASK_MIN = _MASK_MIN_F32

    @T.prim_func
    def cwa_selection_bias(
        EntryTopk: T.Tensor((B, NQ, K_BUF), "int32"),
        EntryBias: T.Tensor((B, NQ, NE), "float32"),
    ):
        with T.Kernel(T.ceildiv(NE, THR), NQ, B, threads=THR) as (ex_blk, qi, bz):
            tid = T.get_thread_binding(0)
            ids_sh = T.alloc_shared((CHUNK,), "int32")
            e_idx = ex_blk * THR + tid
            found_v = T.alloc_var("int32")
            cur_v = T.alloc_var("int32")
            found_v = 0

            if K > 0:
                for c_idx in T.serial(T.ceildiv(K, CHUNK)):
                    base_k = c_idx * CHUNK
                    for step in T.serial(T.ceildiv(CHUNK, THR)):
                        j = step * THR + tid
                        if j < CHUNK:
                            gk = base_k + j
                            ids_sh[j] = T.if_then_else(gk < K, EntryTopk[bz, qi, T.min(gk, K_BUF - 1)], -1)
                    T.sync_threads()

                    if e_idx < NE:
                        for j in T.serial(CHUNK):
                            cur_v = ids_sh[j]
                            if cur_v == e_idx:
                                found_v = 1
                    T.sync_threads()

            if e_idx < NE:
                EntryBias[bz, qi, e_idx] = T.if_then_else(found_v != 0, 0.0, MASK_MIN)

    return cwa_selection_bias


def make_cwa_zero_3d_prim_func(
    *,
    dim0: int,
    dim1: int,
    dim2: int,
    dtype,
    start_1: int = 0,
    alias_in: bool = False,
    threads: int = 256,
):
    """Zero-fill ``Out[:, start_1:dim1, :]`` in pure TileLang (safe for fp16/bf16/fp32).

    When ``alias_in=True``, uses ``input_output_aliases={0: 0}`` so ``[:, :start_1, :]``
    from ``BufIn`` is preserved in-place.

    Buffer contract (``out_idx=None``):
        ``(BufIn, Out)``
    """
    ts = _dtype_str(dtype)
    D0, D1, D2 = int(dim0), int(dim1), int(dim2)
    S1 = int(start_1)
    SPAN1 = max(0, D1 - S1)
    TOTAL = D0 * SPAN1 * D2
    THR = int(threads)
    SPAN12 = SPAN1 * D2
    IN_SHAPE = (D0, D1, D2) if alias_in else (1,)
    IN_TS = ts if alias_in else "int32"

    @T.prim_func
    def cwa_zero_3d(
        BufIn: T.Tensor(IN_SHAPE, IN_TS),
        Out: T.Tensor((D0, D1, D2), ts),
    ):
        with T.Kernel(T.ceildiv(T.max(TOTAL, 1), THR), threads=THR) as (bx,):
            tid = T.get_thread_binding(0)
            flat = bx * THR + tid
            if flat < TOTAL:
                i0 = flat // SPAN12
                rem = flat - i0 * SPAN12
                i1 = S1 + (rem // D2)
                i2 = rem - (rem // D2) * D2
                Out[i0, i1, i2] = T.Cast(ts, 0.0)

    return cwa_zero_3d


def make_cwa_sparse_ent_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    k_sel: int,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
):
    """Phase 2 of Sparse Top-K Forward: MQA head-packing Tensor-Core attend over selected entries.

    Continues online softmax directly from Phase 1's unnormalized token-window
    state ``(OTok, MTok, LTok)`` and normalizes in the epilogue.

    Grid: ``(NQ, ceildiv(H, BH), B)``.

    Buffer contract (``out_idx=None``):
        ``(Q, KV, DedupedTopk, ValidCounts, OTok, MTok, LTok, O, M, LogL)``
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    K_SEL = int(k_sel)
    BH, BK = int(block_h), int(block_k)
    EIDS_SH_LEN = max(256, ((BK + 255) // 256) * 256)  # >= 1024B for SM100 SMEM alignment
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    EXP2_MIN = _EXP2_MIN

    _, n_slices, D0, D1, D2 = _split_head_dim(D)
    swz_q0 = _can_swizzle_tma(BH, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle_tma(BH, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle_tma(BH, D2, ts)
    swz_k0 = _can_swizzle_tma(BK, D0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle_tma(BK, D1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle_tma(BK, D2, ts)
    swz_p = _can_swizzle_tma(BH, BK, ts)

    @T.prim_func
    def cwa_sparse_ent_fwd(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        DedupedTopk: T.Tensor((B, NQ, K_SEL), "int32"),
        ValidCounts: T.Tensor((B, NQ), "int32"),
        OTok: T.Tensor((B, H, NQ, D), accum),
        MTok: T.Tensor((B, H, NQ), accum),
        LTok: T.Tensor((B, H, NQ), accum),
        O: T.Tensor((B, H, NQ, D), ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
    ):
        with T.Kernel(NQ, T.ceildiv(H, BH), B, threads=threads) as (qx, hy, bz):
            tid = T.get_thread_binding(0)
            h_base = hy * BH
            n_valid = T.alloc_var("int32")
            eid_v = T.alloc_var("int32")
            n_valid = ValidCounts[bz, qx]

            # 2D SMEM tiles first (all >= 1024B & 1024B-aligned)
            Q0_sh = T.alloc_shared((BH, D0), ts)
            KV0_sh = T.alloc_shared((BK, D0), ts)
            O0_acc = T.alloc_fragment((BH, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                KV1_sh = T.alloc_shared((BK, D1), ts)
                O1_acc = T.alloc_fragment((BH, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                KV2_sh = T.alloc_shared((BK, D2), ts)
                O2_acc = T.alloc_fragment((BH, D2), accum)
            P_sh = T.alloc_shared((BH, BK), ts)
            Eids_sh = T.alloc_shared((EIDS_SH_LEN,), "int32")

            S_local = T.alloc_fragment((BH, BK), accum)
            m_local = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: make_swizzled_layout(Q1_sh)})
            if swz_q2:
                T.annotate_layout({Q2_sh: make_swizzled_layout(Q2_sh)})
            if swz_k0:
                T.annotate_layout({KV0_sh: make_swizzled_layout(KV0_sh)})
            if swz_k1:
                T.annotate_layout({KV1_sh: make_swizzled_layout(KV1_sh)})
            if swz_k2:
                T.annotate_layout({KV2_sh: make_swizzled_layout(KV2_sh)})
            if swz_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

            # Load Q[bz, h_base:h_base+BH, qx, :] and initial token-window (O, M, L)
            for i, d in T.Parallel(BH, D0):
                hi = h_base + i
                ok = (hi < H) & (d < D)
                hc = T.min(hi, H - 1)
                dc = T.min(d, D - 1)
                Q0_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                O0_acc[i, d] = T.if_then_else(ok, OTok[bz, hc, qx, dc], 0.0)
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    hi = h_base + i
                    gd = 256 + d
                    ok = (hi < H) & (gd < D)
                    hc = T.min(hi, H - 1)
                    dc = T.min(gd, D - 1)
                    Q1_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                    O1_acc[i, d] = T.if_then_else(ok, OTok[bz, hc, qx, dc], 0.0)
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    hi = h_base + i
                    gd = 512 + d
                    ok = (hi < H) & (gd < D)
                    hc = T.min(hi, H - 1)
                    dc = T.min(gd, D - 1)
                    Q2_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                    O2_acc[i, d] = T.if_then_else(ok, OTok[bz, hc, qx, dc], 0.0)

            for i in T.Parallel(BH):
                hi = h_base + i
                hc = T.min(hi, H - 1)
                m_local[i] = T.if_then_else(hi < H, MTok[bz, hc, qx], 0.0)
                l_local[i] = T.if_then_else(hi < H, LTok[bz, hc, qx], 1.0)
            T.sync_threads()

            # Attend over selected entries in tiles of BK
            for k_step in T.serial(T.ceildiv(n_valid, BK)):
                k_off = k_step * BK
                for e_iter in T.serial(T.ceildiv(BK, threads)):
                    j = e_iter * threads + tid
                    if j < BK:
                        kj = k_off + j
                        Eids_sh[j] = T.if_then_else(kj < n_valid, DedupedTopk[bz, qx, T.min(kj, K_SEL - 1)], -1)
                T.sync_threads()

                # Gather KV_ent tiles ONCE for all BH heads (coalesced along D)
                for g_iter in T.serial(T.ceildiv(BK * D0, threads)):
                    flat = g_iter * threads + tid
                    if flat < BK * D0:
                        rk = flat // D0
                        cd = flat - rk * D0
                        eid_v = Eids_sh[rk]
                        if (eid_v >= 0) & (cd < D):
                            KV0_sh[rk, cd] = KV[bz, TL + eid_v, cd]
                        else:
                            KV0_sh[rk, cd] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for g_iter in T.serial(T.ceildiv(BK * D1, threads)):
                        flat = g_iter * threads + tid
                        if flat < BK * D1:
                            rk = flat // D1
                            cd = flat - rk * D1
                            gd = 256 + cd
                            eid_v = Eids_sh[rk]
                            if (eid_v >= 0) & (gd < D):
                                KV1_sh[rk, cd] = KV[bz, TL + eid_v, gd]
                            else:
                                KV1_sh[rk, cd] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for g_iter in T.serial(T.ceildiv(BK * D2, threads)):
                        flat = g_iter * threads + tid
                        if flat < BK * D2:
                            rk = flat // D2
                            cd = flat - rk * D2
                            gd = 512 + cd
                            eid_v = Eids_sh[rk]
                            if (eid_v >= 0) & (gd < D):
                                KV2_sh[rk, cd] = KV[bz, TL + eid_v, gd]
                            else:
                                KV2_sh[rk, cd] = T.Cast(ts, 0.0)
                T.sync_threads()

                # Q_sh @ KV_sh^T on Tensor Cores
                T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                if n_slices >= 2:
                    T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                if n_slices >= 3:
                    T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    kj = k_off + j
                    S_local[i, j] = T.if_then_else(
                        kj < n_valid,
                        S_local[i, j] * SCALE,
                        -T.infinity(accum),
                    )

                T.reduce_max(S_local, row_max, dim=1, clear=True)
                for i in T.Parallel(BH):
                    m_old = m_local[i]
                    m_new = T.max(m_old, row_max[i])
                    m_local[i] = m_new
                    shift[i] = m_new
                    diff_old = (m_old - m_new) * LOG2E
                    alpha[i] = T.if_then_else(diff_old > EXP2_MIN, T.exp2(diff_old), 0.0)

                for i, j in T.Parallel(BH, BK):
                    kj = k_off + j
                    diff = (S_local[i, j] - shift[i]) * LOG2E
                    p_val = T.if_then_else((kj < n_valid) & (diff > EXP2_MIN), T.exp2(diff), 0.0)
                    S_local[i, j] = p_val
                    P_sh[i, j] = T.Cast(ts, p_val)

                T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                for i in T.Parallel(BH):
                    l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                for i, d in T.Parallel(BH, D0):
                    O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, D1):
                        O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, D2):
                        O2_acc[i, d] = O2_acc[i, d] * alpha[i]
                T.sync_threads()

                T.gemm(P_sh, KV0_sh, O0_acc)
                if n_slices >= 2:
                    T.gemm(P_sh, KV1_sh, O1_acc)
                if n_slices >= 3:
                    T.gemm(P_sh, KV2_sh, O2_acc)
                T.sync_threads()

            # Epilogue: normalize and write (O, M, LogL)
            for i in T.Parallel(BH):
                l_safe = T.max(l_local[i], 1.0e-30)
                alpha[i] = 1.0 / l_safe
                hi = h_base + i
                if hi < H:
                    M[bz, hi, qx] = m_local[i]
                    LogL[bz, hi, qx] = T.log(l_safe)

            for i, d in T.Parallel(BH, D0):
                hi = h_base + i
                if (hi < H) & (d < D):
                    O[bz, hi, qx, d] = T.Cast(ts, O0_acc[i, d] * alpha[i])
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    hi = h_base + i
                    gd = 256 + d
                    if (hi < H) & (gd < D):
                        O[bz, hi, qx, gd] = T.Cast(ts, O1_acc[i, d] * alpha[i])
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    hi = h_base + i
                    gd = 512 + d
                    if (hi < H) & (gd < D):
                        O[bz, hi, qx, gd] = T.Cast(ts, O2_acc[i, d] * alpha[i])

    return cwa_sparse_ent_fwd


def make_cwa_sparse_ent_bwd_dq_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    k_sel: int,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
):
    """Phase 2 of Sparse Top-K ``dQ`` Backward: MQA head-packing Tensor-Core ``dQ`` over selected entries.

    Adds the selected entries' ``dQ`` contribution onto ``dQTok`` (fp32) and
    stores final ``dQ`` in ``dtype``.

    Grid: ``(NQ, ceildiv(H, BH), B)``.

    Buffer contract (``out_idx=None``):
        ``(Q, KV, DedupedTopk, ValidCounts, dO, M, LogL, Delta, dQTok, dQ)``
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    K_SEL = int(k_sel)
    BH, BK = int(block_h), int(block_k)
    EIDS_SH_LEN = max(256, ((BK + 255) // 256) * 256)
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    EXP2_MIN = _EXP2_MIN

    _, n_slices, D0, D1, D2 = _split_head_dim(D)
    swz_q0 = _can_swizzle_tma(BH, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle_tma(BH, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle_tma(BH, D2, ts)
    swz_k0 = _can_swizzle_tma(BK, D0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle_tma(BK, D1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle_tma(BK, D2, ts)
    swz_ds = _can_swizzle_tma(BH, BK, ts)

    @T.prim_func
    def cwa_sparse_ent_bwd_dq(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        DedupedTopk: T.Tensor((B, NQ, K_SEL), "int32"),
        ValidCounts: T.Tensor((B, NQ), "int32"),
        dO: T.Tensor((B, H, NQ, D), ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        dQTok: T.Tensor((B, H, NQ, D), accum),
        dQ: T.Tensor((B, H, NQ, D), ts),
    ):
        with T.Kernel(NQ, T.ceildiv(H, BH), B, threads=threads) as (qx, hy, bz):
            tid = T.get_thread_binding(0)
            h_base = hy * BH
            n_valid = T.alloc_var("int32")
            eid_v = T.alloc_var("int32")
            n_valid = ValidCounts[bz, qx]

            Q0_sh = T.alloc_shared((BH, D0), ts)
            dO0_sh = T.alloc_shared((BH, D0), ts)
            KV0_sh = T.alloc_shared((BK, D0), ts)
            dQ0_ent = T.alloc_fragment((BH, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                dO1_sh = T.alloc_shared((BH, D1), ts)
                KV1_sh = T.alloc_shared((BK, D1), ts)
                dQ1_ent = T.alloc_fragment((BH, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                dO2_sh = T.alloc_shared((BH, D2), ts)
                KV2_sh = T.alloc_shared((BK, D2), ts)
                dQ2_ent = T.alloc_fragment((BH, D2), accum)
            dS_sh = T.alloc_shared((BH, BK), ts)
            Eids_sh = T.alloc_shared((EIDS_SH_LEN,), "int32")

            S_local = T.alloc_fragment((BH, BK), accum)
            dP_local = T.alloc_fragment((BH, BK), accum)
            M_tile = T.alloc_fragment((BH,), accum)
            LogL_tile = T.alloc_fragment((BH,), accum)
            D_tile = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout(
                    {
                        Q0_sh: make_swizzled_layout(Q0_sh),
                        dO0_sh: make_swizzled_layout(dO0_sh),
                    }
                )
            if swz_q1:
                T.annotate_layout(
                    {
                        Q1_sh: make_swizzled_layout(Q1_sh),
                        dO1_sh: make_swizzled_layout(dO1_sh),
                    }
                )
            if swz_q2:
                T.annotate_layout(
                    {
                        Q2_sh: make_swizzled_layout(Q2_sh),
                        dO2_sh: make_swizzled_layout(dO2_sh),
                    }
                )
            if swz_k0:
                T.annotate_layout({KV0_sh: make_swizzled_layout(KV0_sh)})
            if swz_k1:
                T.annotate_layout({KV1_sh: make_swizzled_layout(KV1_sh)})
            if swz_k2:
                T.annotate_layout({KV2_sh: make_swizzled_layout(KV2_sh)})
            if swz_ds:
                T.annotate_layout({dS_sh: make_swizzled_layout(dS_sh)})

            for i, d in T.Parallel(BH, D0):
                hi = h_base + i
                ok = (hi < H) & (d < D)
                hc = T.min(hi, H - 1)
                dc = T.min(d, D - 1)
                Q0_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                dO0_sh[i, d] = T.if_then_else(ok, dO[bz, hc, qx, dc], T.Cast(ts, 0.0))
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    hi = h_base + i
                    gd = 256 + d
                    ok = (hi < H) & (gd < D)
                    hc = T.min(hi, H - 1)
                    dc = T.min(gd, D - 1)
                    Q1_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                    dO1_sh[i, d] = T.if_then_else(ok, dO[bz, hc, qx, dc], T.Cast(ts, 0.0))
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    hi = h_base + i
                    gd = 512 + d
                    ok = (hi < H) & (gd < D)
                    hc = T.min(hi, H - 1)
                    dc = T.min(gd, D - 1)
                    Q2_sh[i, d] = T.if_then_else(ok, Q[bz, hc, qx, dc], T.Cast(ts, 0.0))
                    dO2_sh[i, d] = T.if_then_else(ok, dO[bz, hc, qx, dc], T.Cast(ts, 0.0))

            T.fill(dQ0_ent, 0.0)
            if n_slices >= 2:
                T.fill(dQ1_ent, 0.0)
            if n_slices >= 3:
                T.fill(dQ2_ent, 0.0)

            for i in T.Parallel(BH):
                hi = h_base + i
                hc = T.min(hi, H - 1)
                M_tile[i] = T.if_then_else(hi < H, M[bz, hc, qx], 0.0)
                LogL_tile[i] = T.if_then_else(hi < H, LogL[bz, hc, qx], 0.0)
                D_tile[i] = T.if_then_else(hi < H, Delta[bz, hc, qx], 0.0)
            T.sync_threads()

            for k_step in T.serial(T.ceildiv(n_valid, BK)):
                k_off = k_step * BK
                for e_iter in T.serial(T.ceildiv(BK, threads)):
                    j = e_iter * threads + tid
                    if j < BK:
                        kj = k_off + j
                        Eids_sh[j] = T.if_then_else(kj < n_valid, DedupedTopk[bz, qx, T.min(kj, K_SEL - 1)], -1)
                T.sync_threads()

                for g_iter in T.serial(T.ceildiv(BK * D0, threads)):
                    flat = g_iter * threads + tid
                    if flat < BK * D0:
                        rk = flat // D0
                        cd = flat - rk * D0
                        eid_v = Eids_sh[rk]
                        if (eid_v >= 0) & (cd < D):
                            KV0_sh[rk, cd] = KV[bz, TL + eid_v, cd]
                        else:
                            KV0_sh[rk, cd] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for g_iter in T.serial(T.ceildiv(BK * D1, threads)):
                        flat = g_iter * threads + tid
                        if flat < BK * D1:
                            rk = flat // D1
                            cd = flat - rk * D1
                            gd = 256 + cd
                            eid_v = Eids_sh[rk]
                            if (eid_v >= 0) & (gd < D):
                                KV1_sh[rk, cd] = KV[bz, TL + eid_v, gd]
                            else:
                                KV1_sh[rk, cd] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for g_iter in T.serial(T.ceildiv(BK * D2, threads)):
                        flat = g_iter * threads + tid
                        if flat < BK * D2:
                            rk = flat // D2
                            cd = flat - rk * D2
                            gd = 512 + cd
                            eid_v = Eids_sh[rk]
                            if (eid_v >= 0) & (gd < D):
                                KV2_sh[rk, cd] = KV[bz, TL + eid_v, gd]
                            else:
                                KV2_sh[rk, cd] = T.Cast(ts, 0.0)
                T.sync_threads()

                T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                if n_slices >= 2:
                    T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                if n_slices >= 3:
                    T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    hi = h_base + i
                    kj = k_off + j
                    diff = ((S_local[i, j] * SCALE - M_tile[i]) - LogL_tile[i]) * LOG2E
                    S_local[i, j] = T.if_then_else(
                        (hi < H) & (kj < n_valid) & (diff > EXP2_MIN),
                        T.exp2(diff),
                        0.0,
                    )

                T.gemm(dO0_sh, KV0_sh, dP_local, transpose_B=True, clear_accum=True)
                if n_slices >= 2:
                    T.gemm(dO1_sh, KV1_sh, dP_local, transpose_B=True)
                if n_slices >= 3:
                    T.gemm(dO2_sh, KV2_sh, dP_local, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    dS_sh[i, j] = T.Cast(ts, S_local[i, j] * (dP_local[i, j] - D_tile[i]))
                T.sync_threads()

                T.gemm(dS_sh, KV0_sh, dQ0_ent)
                if n_slices >= 2:
                    T.gemm(dS_sh, KV1_sh, dQ1_ent)
                if n_slices >= 3:
                    T.gemm(dS_sh, KV2_sh, dQ2_ent)
                T.sync_threads()

            # Combine dQTok + dQ_ent * scale
            for i, d in T.Parallel(BH, D0):
                hi = h_base + i
                if (hi < H) & (d < D):
                    dQ[bz, hi, qx, d] = T.Cast(ts, dQTok[bz, hi, qx, d] + dQ0_ent[i, d] * SCALE)
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    hi = h_base + i
                    gd = 256 + d
                    if (hi < H) & (gd < D):
                        dQ[bz, hi, qx, gd] = T.Cast(ts, dQTok[bz, hi, qx, gd] + dQ1_ent[i, d] * SCALE)
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    hi = h_base + i
                    gd = 512 + d
                    if (hi < H) & (gd < D):
                        dQ[bz, hi, qx, gd] = T.Cast(ts, dQTok[bz, hi, qx, gd] + dQ2_ent[i, d] * SCALE)

    return cwa_sparse_ent_bwd_dq


# =============================================================================
# Zero-Atomic 4-bit Radix-Sort CSR Transpose (entry_topk -> entry -> queries)
# =============================================================================


def make_cwa_csr_init_prim_func(
    *,
    batch: int,
    seq_len_q: int,
    k_sel: int,
    n_entries: int,
    threads: int = 256,
):
    """Flatten ``DedupedTopk (B, Q, K_sel)`` into ``(Keys, Vals)`` of shape ``(B, Q * K_sel)``.

    Invalid ``-1`` slots get sentinel key ``n_entries`` so valid entries sort to
    the front in ``[0, n_entries)``.

    Buffer contract (``out_idx=None``):
        ``(DedupedTopk, Keys, Vals)``
    """
    B, NQ, K, NE = int(batch), int(seq_len_q), int(k_sel), int(n_entries)
    M = NQ * K
    THR = int(threads)

    @T.prim_func
    def cwa_csr_init(
        DedupedTopk: T.Tensor((B, NQ, K), "int32"),
        Keys: T.Tensor((B, M), "int32"),
        Vals: T.Tensor((B, M), "int32"),
    ):
        with T.Kernel(T.ceildiv(M, THR), B, threads=THR) as (bx, bz):
            tid = T.get_thread_binding(0)
            idx = bx * THR + tid
            if idx < M:
                qi = idx // K
                ki = idx - qi * K
                eid = DedupedTopk[bz, qi, ki]
                Keys[bz, idx] = T.if_then_else((eid >= 0) & (eid < NE), eid, NE)
                Vals[bz, idx] = qi

    return cwa_csr_init


def make_cwa_radix_hist_prim_func(
    *,
    batch: int,
    num_edges: int,
    shift: int,
):
    """Per-block 16-bin 4-bit radix histogram (zero atomics, ``BLOCK_M = 512``).

    Buffer contract (``out_idx=None``):
        ``(KeysIn, BlockHist)`` where ``BlockHist`` has shape ``(B, 16, N_BLOCKS)``.
    """
    B, M = int(batch), int(num_edges)
    SH = int(shift)
    THR = 128
    BLOCK_M = 512
    N_BLOCKS = (M + BLOCK_M - 1) // BLOCK_M

    @T.prim_func
    def cwa_radix_hist(
        KeysIn: T.Tensor((B, M), "int32"),
        BlockHist: T.Tensor((B, 16, N_BLOCKS), "int32"),
    ):
        with T.Kernel(N_BLOCKS, B, threads=THR) as (blk, bz):
            tid = T.get_thread_binding(0)
            bin_sh = T.alloc_shared((16, THR), "int32")
            sum_v = T.alloc_var("int32")
            nib_v = T.alloc_var("int32")

            for b_i in T.serial(16):
                bin_sh[b_i, tid] = 0

            for t in T.serial(4):
                pos = blk * BLOCK_M + tid * 4 + t
                if pos < M:
                    nib_v = T.min(T.max((KeysIn[bz, pos] >> SH) & 15, 0), 15)
                    bin_sh[nib_v, tid] = bin_sh[nib_v, tid] + 1
            T.sync_threads()

            if tid < 16:
                sum_v = 0
                for j in T.serial(THR):
                    sum_v = sum_v + bin_sh[tid, j]
                BlockHist[bz, tid, blk] = sum_v

    return cwa_radix_hist


def make_cwa_prefix_scan_block_prim_func(
    *,
    batch: int,
    length: int,
):
    """Block-level exclusive prefix sum (``BLOCK = 512``, ``threads = 128``, zero atomics).

    Buffer contract (``out_idx=None``):
        ``(In, Out, BlockTotals)``
    """
    B, L = int(batch), int(length)
    THR = 128
    BLOCK = 512
    N_BLKS = (L + BLOCK - 1) // BLOCK

    @T.prim_func
    def cwa_prefix_scan_block(
        In: T.Tensor((B, L), "int32"),
        Out: T.Tensor((B, L), "int32"),
        BlockTotals: T.Tensor((B, N_BLKS), "int32"),
    ):
        with T.Kernel(N_BLKS, B, threads=THR) as (sb, bz):
            tid = T.get_thread_binding(0)
            scan_a = T.alloc_shared((THR,), "int32")
            scan_b = T.alloc_shared((THR,), "int32")
            s_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            val_v = T.alloc_var("int32")

            s_v = 0
            for t in T.serial(4):
                pos = sb * BLOCK + tid * 4 + t
                if pos < L:
                    s_v = s_v + In[bz, pos]
            scan_a[tid] = s_v
            T.sync_threads()

            # 7-step double-buffered Hillis-Steele inclusive scan across 128 threads -> result in scan_b
            for step_idx in T.serial(7):
                stride = 1 << step_idx
                if (step_idx & 1) == 0:
                    if tid >= stride:
                        scan_b[tid] = scan_a[tid] + scan_a[tid - stride]
                    else:
                        scan_b[tid] = scan_a[tid]
                else:
                    if tid >= stride:
                        scan_a[tid] = scan_b[tid] + scan_b[tid - stride]
                    else:
                        scan_a[tid] = scan_b[tid]
                T.sync_threads()

            if tid == THR - 1:
                BlockTotals[bz, sb] = scan_b[THR - 1]

            run_v = T.if_then_else(tid > 0, scan_b[T.max(tid - 1, 0)], 0)
            for t in T.serial(4):
                pos = sb * BLOCK + tid * 4 + t
                if pos < L:
                    val_v = In[bz, pos]
                    Out[bz, pos] = run_v
                    run_v = run_v + val_v

    return cwa_prefix_scan_block


def make_cwa_prefix_scan_add_prim_func(
    *,
    batch: int,
    length: int,
):
    """Add per-block exclusive offsets onto block-scanned outputs (``BLOCK = 512``).

    Buffer contract (``out_idx=None``):
        ``(LocalScan, BlockOffsets, Out)``
    """
    B, L = int(batch), int(length)
    THR = 128
    BLOCK = 512
    N_BLKS = (L + BLOCK - 1) // BLOCK

    @T.prim_func
    def cwa_prefix_scan_add(
        LocalScan: T.Tensor((B, L), "int32"),
        BlockOffsets: T.Tensor((B, N_BLKS), "int32"),
        Out: T.Tensor((B, L), "int32"),
    ):
        with T.Kernel(N_BLKS, B, threads=THR) as (sb, bz):
            tid = T.get_thread_binding(0)
            off_v = T.alloc_var("int32")
            off_v = BlockOffsets[bz, sb]
            for t in T.serial(4):
                pos = sb * BLOCK + tid * 4 + t
                if pos < L:
                    Out[bz, pos] = LocalScan[bz, pos] + off_v

    return cwa_prefix_scan_add


def make_cwa_radix_scatter_prim_func(
    *,
    batch: int,
    num_edges: int,
    shift: int,
):
    """Stable zero-atomic 4-bit radix scatter (``BLOCK_M = 512``, ``threads = 128``).

    Buffer contract (``out_idx=None``):
        ``(KeysIn, ValsIn, BlockOffsets, KeysOut, ValsOut)``
    """
    B, M = int(batch), int(num_edges)
    SH = int(shift)
    THR = 128
    BLOCK_M = 512
    N_BLOCKS = (M + BLOCK_M - 1) // BLOCK_M

    @T.prim_func
    def cwa_radix_scatter(
        KeysIn: T.Tensor((B, M), "int32"),
        ValsIn: T.Tensor((B, M), "int32"),
        BlockOffsets: T.Tensor((B, 16, N_BLOCKS), "int32"),
        KeysOut: T.Tensor((B, M), "int32"),
        ValsOut: T.Tensor((B, M), "int32"),
    ):
        with T.Kernel(N_BLOCKS, B, threads=THR) as (blk, bz):
            tid = T.get_thread_binding(0)
            bin_sh = T.alloc_shared((16, THR), "int32")
            run_v = T.alloc_var("int32")
            c_v = T.alloc_var("int32")
            k_v = T.alloc_var("int32")
            v_v = T.alloc_var("int32")
            nib_v = T.alloc_var("int32")
            dst_v = T.alloc_var("int32")

            for b_i in T.serial(16):
                bin_sh[b_i, tid] = 0

            for t in T.serial(4):
                pos = blk * BLOCK_M + tid * 4 + t
                if pos < M:
                    nib_v = T.min(T.max((KeysIn[bz, pos] >> SH) & 15, 0), 15)
                    bin_sh[nib_v, tid] = bin_sh[nib_v, tid] + 1
            T.sync_threads()

            if tid < 16:
                run_v = BlockOffsets[bz, tid, blk]
                for j in T.serial(THR):
                    c_v = bin_sh[tid, j]
                    bin_sh[tid, j] = run_v
                    run_v = run_v + c_v
            T.sync_threads()

            for t in T.serial(4):
                pos = blk * BLOCK_M + tid * 4 + t
                if pos < M:
                    k_v = KeysIn[bz, pos]
                    v_v = ValsIn[bz, pos]
                    nib_v = T.min(T.max((k_v >> SH) & 15, 0), 15)
                    dst_v = bin_sh[nib_v, tid]
                    KeysOut[bz, dst_v] = k_v
                    ValsOut[bz, dst_v] = v_v
                    bin_sh[nib_v, tid] = dst_v + 1

    return cwa_radix_scatter


def make_cwa_csr_bounds_prim_func(
    *,
    batch: int,
    num_edges: int,
    n_entries: int,
    threads: int = 128,
):
    """Locate ``[EntryStart[b, e], EntryEnd[b, e])`` in sorted ``SortedKeys`` via binary search.

    Buffer contract (``out_idx=None``):
        ``(SortedKeys, EntryStart, EntryEnd)``
    """
    B, M, NE = int(batch), int(num_edges), int(n_entries)
    THR = int(threads)
    MAX_STEPS = max(1, M.bit_length() + 1)

    @T.prim_func
    def cwa_csr_bounds(
        SortedKeys: T.Tensor((B, M), "int32"),
        EntryStart: T.Tensor((B, NE), "int32"),
        EntryEnd: T.Tensor((B, NE), "int32"),
    ):
        with T.Kernel(T.ceildiv(NE, THR), B, threads=THR) as (ex_blk, bz):
            tid = T.get_thread_binding(0)
            e_idx = ex_blk * THR + tid
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            mid_v = T.alloc_var("int32")

            if e_idx < NE:
                lo_v = 0
                hi_v = M
                for _ in T.serial(MAX_STEPS):
                    if lo_v < hi_v:
                        mid_v = (lo_v + hi_v) // 2
                        if SortedKeys[bz, mid_v] < e_idx:
                            lo_v = mid_v + 1
                        else:
                            hi_v = mid_v
                EntryStart[bz, e_idx] = lo_v

                hi_v = M
                for _ in T.serial(MAX_STEPS):
                    if lo_v < hi_v:
                        mid_v = (lo_v + hi_v) // 2
                        if SortedKeys[bz, mid_v] < (e_idx + 1):
                            lo_v = mid_v + 1
                        else:
                            hi_v = mid_v
                EntryEnd[bz, e_idx] = lo_v

    return cwa_csr_bounds


def make_cwa_sparse_ent_bwd_dkv_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    seq_len_kv: int,
    head_dim: int,
    tok_len: int,
    n_entries: int,
    num_edges: int,
    softmax_scale: float,
    dtype,
    threads: int = 128,
):
    """Phase 2 of Sparse Top-K ``dKV`` Backward: zero-atomic CSR entry gather & accumulate.

    Uses ``input_output_aliases={9: 0}`` so ``dKVIn`` (whose leading ``tok_len``
    rows were written by token-window ``bwd_dkv``) is updated in-place on
    ``[:, tok_len : tok_len + n_entries, :]`` with zero concatenation.

    Grid: ``(n_entries, B)``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={9: 0}``):
        ``(Q, KV, dO, M, LogL, Delta, EntryStart, EntryEnd, SortedQ, dKVIn, dKVOut)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, NQ, NK, D = int(batch), int(num_heads), int(seq_len_q), int(seq_len_kv), int(head_dim)
    TL = int(tok_len)
    NE = int(n_entries)
    M_EDGES = int(num_edges)
    THR = int(threads)
    STRIDE_ITERS = THR.bit_length() - 1
    HALF_THR = THR // 2
    D_BUF = max(THR, ((D + THR - 1) // THR) * THR)
    D_STEPS = D_BUF // THR
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    EXP2_MIN = _EXP2_MIN

    @T.prim_func
    def cwa_sparse_ent_bwd_dkv(
        Q: T.Tensor((B, H, NQ, D), ts),
        KV: T.Tensor((B, NK, D), ts),
        dO: T.Tensor((B, H, NQ, D), ts),
        M: T.Tensor((B, H, NQ), accum),
        LogL: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        EntryStart: T.Tensor((B, NE), "int32"),
        EntryEnd: T.Tensor((B, NE), "int32"),
        SortedQ: T.Tensor((B, M_EDGES), "int32"),
        dKVIn: T.Tensor((B, NK, D), ts),
        dKVOut: T.Tensor((B, NK, D), ts),
    ):
        with T.Kernel(NE, B, threads=THR) as (ex, bz):
            tid = T.get_thread_binding(0)
            kv_row = TL + ex

            kv_e_sh = T.alloc_shared((D_BUF,), accum)
            dkv_sh = T.alloc_shared((D_BUF,), accum)
            q_sh = T.alloc_shared((D_BUF,), accum)
            do_sh = T.alloc_shared((D_BUF,), accum)
            red_s_sh = T.alloc_shared((THR,), accum)
            red_dp_sh = T.alloc_shared((THR,), accum)

            start_v = T.alloc_var("int32")
            end_v = T.alloc_var("int32")
            deg_v = T.alloc_var("int32")
            q_id_v = T.alloc_var("int32")
            s_part_v = T.alloc_var(accum)
            dp_part_v = T.alloc_var(accum)
            s_tot_v = T.alloc_var(accum)
            dp_tot_v = T.alloc_var(accum)
            diff_v = T.alloc_var(accum)
            p_v = T.alloc_var(accum)
            ds_v = T.alloc_var(accum)
            qv_v = T.alloc_var(accum)
            dov_v = T.alloc_var(accum)

            start_v = EntryStart[bz, ex]
            end_v = EntryEnd[bz, ex]
            deg_v = end_v - start_v

            for d_step in T.serial(D_STEPS):
                cd = d_step * THR + tid
                if cd < D:
                    kv_e_sh[cd] = T.Cast(accum, KV[bz, kv_row, cd])
                    dkv_sh[cd] = 0.0
                else:
                    kv_e_sh[cd] = 0.0
                    dkv_sh[cd] = 0.0

            for idx_off in T.serial(deg_v):
                q_id_v = SortedQ[bz, start_v + idx_off]
                for h_i in T.serial(H):
                    s_part_v = 0.0
                    dp_part_v = 0.0
                    for d_step in T.serial(D_STEPS):
                        cd = d_step * THR + tid
                        if cd < D:
                            qv_v = T.Cast(accum, Q[bz, h_i, q_id_v, cd])
                            dov_v = T.Cast(accum, dO[bz, h_i, q_id_v, cd])
                            q_sh[cd] = qv_v
                            do_sh[cd] = dov_v
                            s_part_v = s_part_v + qv_v * kv_e_sh[cd]
                            dp_part_v = dp_part_v + dov_v * kv_e_sh[cd]

                    red_s_sh[tid] = s_part_v
                    red_dp_sh[tid] = dp_part_v
                    T.sync_threads()

                    for s_idx in T.serial(STRIDE_ITERS):
                        stride = HALF_THR >> s_idx
                        if tid < stride:
                            red_s_sh[tid] = red_s_sh[tid] + red_s_sh[tid + stride]
                            red_dp_sh[tid] = red_dp_sh[tid] + red_dp_sh[tid + stride]
                        T.sync_threads()

                    s_tot_v = red_s_sh[0]
                    dp_tot_v = red_dp_sh[0]
                    diff_v = ((s_tot_v * SCALE - M[bz, h_i, q_id_v]) - LogL[bz, h_i, q_id_v]) * LOG2E
                    p_v = T.if_then_else(diff_v > EXP2_MIN, T.exp2(diff_v), 0.0)
                    ds_v = p_v * (dp_tot_v - Delta[bz, h_i, q_id_v]) * SCALE

                    for d_step in T.serial(D_STEPS):
                        cd = d_step * THR + tid
                        if cd < D:
                            dkv_sh[cd] = dkv_sh[cd] + p_v * do_sh[cd] + ds_v * q_sh[cd]
                    T.sync_threads()

            for d_step in T.serial(D_STEPS):
                cd = d_step * THR + tid
                if cd < D:
                    dKVOut[bz, kv_row, cd] = T.Cast(ts, dkv_sh[cd])

    return cwa_sparse_ent_bwd_dkv
