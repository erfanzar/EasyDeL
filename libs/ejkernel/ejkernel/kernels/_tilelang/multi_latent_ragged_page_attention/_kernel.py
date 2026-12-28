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

"""TileLang FlashMLA kernels for Multi-head Latent Attention over a ragged paged KV cache.

This module provides six composable ``@T.prim_func`` builders designed for
Blackwell / Hopper GPUs (DeepSeek V3/V4/V4.1, Kimi K2, GLM-5, GLM-5.3-Flash):

1. :func:`make_mla_kv_write_prim_func`:
   Lightweight in-place KV-cache update kernel (aliased ``KVCache -> KVOut``
   via ``input_output_aliases={2: 0}``) that also computes per-token ragged
   metadata ``(SeqIdx, QPos, TokenKVLen, TokenValid)`` in ``O(log(max_num_seqs))``
   time via binary search over ``QueryStartLoc`` in SMEM. When
   ``prefill_q_threshold > 0``, marks valid tokens belonging to long prefill
   sequences (``q_len >= prefill_q_threshold``) with ``TokenValid[qx] = -1`` so
   decode and prefill kernels partition work dynamically with zero host sync.

2. :func:`make_mla_prefill_plan_prim_func`:
   Tiny single-CTA GPU metadata planner that packs active prefill Q-blocks
   (ordered longest-causal-first within each sequence for wave load-balancing
   and per-sequence L2 locality) into ``BlockMeta[MAX_QB, 4]`` and emits
   ``PlanCounts`` with zero host synchronization.

3. :func:`make_mla_flash_fwd_prim_func`:
   Head-grouped (``BH=64`` for ``HQ>=64``, ``BH=32``/``16`` for smaller ``HQ``)
   Split-K FlashMLA kernel using Tensor Core ``T.gemm`` for both ``QK^T`` and
   ``PV``, ``T.annotate_layout`` swizzled SMEM on contiguous ``Q`` tiles,
   SMEM-decoupled metadata and per-slot page-table resolution (AST depth 1 in
   ``Cache`` subscripts), and direct reuse of ``K_nope_sh`` as ``V`` (zero
   separate ``V_shared`` allocation). Walks only ``[kv_begin, min(kv_len,
   q_pos + 1))`` partitioned evenly across ``NUM_SPLITS`` CTAs, and skips Q/KV
   work on ``TokenValid[qx] < 0`` prefill tokens (whose output rows are
   subsequently overwritten in place by ``mla_prefill_fwd``).

4. :func:`make_mla_splitk_reduce_prim_func`:
   Fused base-2 LSE split-K reduction kernel merging ``(OPart, LSEPart)`` into
   final ``O`` while skipping empty (``-inf``) splits with zero HBM reads.

5. :func:`make_mla_prefill_fwd_prim_func`:
   Q-blocked (``BQ=64``, ``BN=32/64``) Blackwell Tensor-Core FlashMLA prefill
   kernel over the pre-written paged KV cache. Schedules ``(HQ, MAX_QB)`` so
   all ``HQ`` heads for the same Q-block run concurrently and share KV tiles in
   L2, runs a branch-free 2-stage ``T.Pipelined`` 128-bit ``cp.async`` loop
   over interior unmasked KV tiles (reusing ``K_nope_sh`` directly as ``V``),
   handles causal-diagonal and sliding-window boundary tiles in a NaN-safe
   ``T.serial`` epilogue loop, and writes prefill outputs in place into
   ``OIn -> OOut`` via ``input_output_aliases`` to preserve decode and padding
   outputs seamlessly in mixed batches.

6. :func:`make_mla_general_fwd_prim_func`:
   General TileLang fallback kernel for ``float32`` inputs or tiny/unaligned
   ``nope_dim`` / ``pe_dim`` shapes (not multiples of 16), reusing the same
   pre-written cache and metadata outputs.

Note:
    This module intentionally omits ``from __future__ import annotations`` so
    TileLang 0.1.9's ``get_type_hints`` resolves factory-local shape and dtype
    variables directly at function-definition time.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Map a JAX/NumPy dtype to the TileLang dtype string for MLA kernels."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for multi_latent_ragged_page_attention: {dtype}")
    return mapping[canonical]


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    """Return whether a 2D SMEM tile is >= 1024B, 1024B-aligned, and swizzle-safe on SM100."""
    eb = 4 if ts == "float32" else 2
    row_bytes = int(cols) * eb
    total_bytes = int(rows) * row_bytes
    return (
        int(rows) >= 16
        and int(cols) >= 16
        and (int(cols) % 16 == 0)
        and row_bytes >= 64
        and (row_bytes % 32 == 0)
        and total_bytes >= 1024
        and (total_bytes % 1024 == 0)
    )


def make_mla_kv_write_prim_func(
    *,
    total_tokens: int,
    num_pages: int,
    page_size_per_pack: int,
    kv_packing: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    dtype,
    kv_dtype=None,
    prefill_q_threshold: int = 0,
    threads: int | None = None,
):
    """Build the in-place KV-cache write and token-layout metadata ``@T.prim_func``.

    Grid: ``(total_tokens,)`` - one CTA per query token.

    Each CTA locates its sequence via binary search over
    ``QueryStartLoc[0 : Distribution[2] + 1]``, derives ``(seq_idx, q_pos,
    kv_len, token_valid)`` into SMEM, writes those metadata scalars once, and
    (when both the token and its resolved physical page are valid) scatters
    ``[KValues[qx], 0-pad, KPe[qx], 0-pad]`` into ``KVOut`` in place. When
    ``prefill_q_threshold > 0``, valid tokens belonging to sequences with
    ``q_len >= prefill_q_threshold`` (and ``0 <= q_start < q_end <= TQ``,
    ``kv_len >= q_len``) receive ``TokenValid[qx] = -1`` so downstream decode
    and Q-blocked prefill kernels partition tokens without host sync.

    Returns:
        ``@T.prim_func`` with signature::

            (KValues, KPe, KVCache, KVLens, BlockTables, QueryStartLoc,
             Distribution, KVOut, SeqIdx, QPos, TokenKVLen, TokenValid)

        ``KVCache`` (input 2) is aliased to ``KVOut`` (output 0).
    """
    ts = _dtype_str(dtype)
    kv_ts = _dtype_str(dtype if kv_dtype is None else kv_dtype)
    _ = total_tokens
    PSP, PACK, CD = int(page_size_per_pack), int(kv_packing), int(cache_dim)
    PPS, DN, DPE, DNP = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded)
    PREFILL_THRESH = max(0, int(prefill_q_threshold))
    TQ = tilelang_dynamic("TQ", "int32")
    NP = tilelang_dynamic("NP", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    page_size = PSP * PACK
    bsearch_iters = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length() + 1)
    write_threads = 128 if threads is None else int(threads)
    cd_iters = (CD + write_threads - 1) // write_threads
    use_int64_cache_idx = (int(num_pages) * PSP * PACK * CD) >= (1 << 30)

    @T.prim_func
    def mla_kv_write_and_meta(
        KValues: T.Tensor((TQ, DN), ts),
        KPe: T.Tensor((TQ, DPE), ts),
        KVCache: T.Tensor((NP, PSP, PACK, CD), kv_ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        KVOut: T.Tensor((NP, PSP, PACK, CD), kv_ts),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
    ):
        with T.Kernel(TQ, threads=write_threads) as (qx,):
            tid = T.get_thread_binding(0)
            wmeta_sh = T.alloc_shared((8,), "int32")
            bs_lo = T.alloc_var("int32")
            bs_hi = T.alloc_var("int32")
            bs_mid = T.alloc_var("int32")
            bs_idx = T.alloc_var("int32")
            bs_qstart = T.alloc_var("int32")
            do_write = T.alloc_var("int32")
            w_page = T.alloc_var("int32")
            w_pack = T.alloc_var("int32")
            w_slot = T.alloc_var("int32")

            if tid == 0:
                wmeta_sh[4] = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                bs_lo = 0
                bs_hi = wmeta_sh[4]
                for _ in T.serial(bsearch_iters):
                    if bs_lo < bs_hi:
                        bs_mid = (bs_lo + bs_hi) // 2
                        bs_idx = T.min(bs_mid, NS)
                        bs_qstart = T.Cast("int32", QueryStartLoc[bs_idx])
                        if bs_qstart <= qx:
                            bs_lo = bs_mid + 1
                        else:
                            bs_hi = bs_mid

                wmeta_sh[5] = bs_lo
                wmeta_sh[7] = wmeta_sh[5] - 1
                wmeta_sh[0] = T.if_then_else((wmeta_sh[7] >= 0) & (wmeta_sh[7] < wmeta_sh[4]), 1, 0)
                wmeta_sh[1] = T.min(T.max(wmeta_sh[7], 0), NS - 1)
                wmeta_sh[2] = T.Cast("int32", QueryStartLoc[wmeta_sh[1]])
                wmeta_sh[3] = T.Cast("int32", QueryStartLoc[wmeta_sh[1] + 1])
                wmeta_sh[5] = T.Cast("int32", KVLens[wmeta_sh[1]])
                wmeta_sh[6] = wmeta_sh[5] - (wmeta_sh[3] - wmeta_sh[2]) + (qx - wmeta_sh[2])
                wmeta_sh[0] = T.if_then_else(
                    (wmeta_sh[0] != 0)
                    & (qx >= wmeta_sh[2])
                    & (qx < wmeta_sh[3])
                    & (wmeta_sh[6] >= 0)
                    & (wmeta_sh[6] < wmeta_sh[5]),
                    1,
                    0,
                )

                SeqIdx[qx] = wmeta_sh[1]
                QPos[qx] = T.if_then_else(wmeta_sh[0] != 0, wmeta_sh[6], -1)
                TokenKVLen[qx] = T.if_then_else(wmeta_sh[0] != 0, wmeta_sh[5], 0)
                if PREFILL_THRESH > 0:
                    q_len_w = wmeta_sh[3] - wmeta_sh[2]
                    is_pre_w = T.if_then_else(
                        (wmeta_sh[0] != 0)
                        & (q_len_w >= PREFILL_THRESH)
                        & (wmeta_sh[2] >= 0)
                        & (wmeta_sh[3] <= TQ)
                        & (wmeta_sh[5] >= q_len_w),
                        1,
                        0,
                    )
                    TokenValid[qx] = T.if_then_else(is_pre_w != 0, -1, wmeta_sh[0])
                else:
                    TokenValid[qx] = wmeta_sh[0]

                wmeta_sh[2] = wmeta_sh[6] // page_size
                wmeta_sh[3] = wmeta_sh[6] - wmeta_sh[2] * page_size
                wmeta_sh[0] = T.if_then_else(
                    (wmeta_sh[0] != 0) & (wmeta_sh[2] >= 0) & (wmeta_sh[2] < PPS),
                    1,
                    0,
                )
                wmeta_sh[4] = T.min(T.max(wmeta_sh[2], 0), PPS - 1)
                wmeta_sh[1] = T.Cast("int32", BlockTables[wmeta_sh[1], wmeta_sh[4]])
                wmeta_sh[0] = T.if_then_else(
                    (wmeta_sh[0] != 0) & (wmeta_sh[1] >= 0) & (wmeta_sh[1] < NP),
                    1,
                    0,
                )
                wmeta_sh[1] = T.if_then_else(wmeta_sh[0] != 0, wmeta_sh[1], 0)
                wmeta_sh[2] = T.if_then_else(wmeta_sh[0] != 0, wmeta_sh[3] // PACK, 0)
                wmeta_sh[3] = T.if_then_else(wmeta_sh[0] != 0, wmeta_sh[3] - wmeta_sh[2] * PACK, 0)
            T.sync_threads()

            do_write = wmeta_sh[0]
            w_page = wmeta_sh[1]
            w_pack = wmeta_sh[2]
            w_slot = wmeta_sh[3]
            for _run in T.serial(do_write):
                for idx in T.serial(cd_iters):
                    d = idx * write_threads + tid
                    if d < CD:
                        nope_safe = T.min(d, DN - 1)
                        pe_safe = T.min(T.max(d - DNP, 0), DPE - 1)
                        val = T.if_then_else(
                            d < DN,
                            T.Cast(kv_ts, KValues[qx, nope_safe]),
                            T.if_then_else(
                                (d >= DNP) & (d < DNP + DPE),
                                T.Cast(kv_ts, KPe[qx, pe_safe]),
                                T.Cast(kv_ts, 0.0),
                            ),
                        )
                        if use_int64_cache_idx:
                            KVOut[T.Cast("int64", w_page), w_pack, w_slot, d] = val
                        else:
                            KVOut[w_page, w_pack, w_slot, d] = val

    return mla_kv_write_and_meta


def make_mla_meta_prim_func(
    *,
    total_tokens: int,
    max_num_seqs: int,
    prefill_q_threshold: int = 0,
    threads: int = 128,
):
    """Build the read-only ragged token-metadata ``@T.prim_func`` (no KV-cache write).

    Grid: ``(ceildiv(total_tokens, threads),)`` - one thread per query token.

    Computes ``(SeqIdx, QPos, TokenKVLen, TokenValid)`` identically to
    :func:`make_mla_kv_write_prim_func` without touching ``kv_cache`` or
    declaring any ``input_output_aliases``. Used when the caller has already
    written the step's KV entries into ``kv_cache`` prior to a conditional or
    multi-branch attention dispatch so every branch remains strictly read-only
    on ``kv_cache``.

    Returns:
        ``@T.prim_func`` with signature::

            (KVLens, QueryStartLoc, Distribution, SeqIdx, QPos, TokenKVLen, TokenValid)
    """
    _ = total_tokens
    PREFILL_THRESH = max(0, int(prefill_q_threshold))
    TQ = tilelang_dynamic("TQ", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    bsearch_iters = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length() + 1)
    meta_threads = int(threads)

    @T.prim_func
    def mla_token_meta(
        KVLens: T.Tensor((NS,), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
    ):
        with T.Kernel(T.ceildiv(TQ, meta_threads), threads=meta_threads) as (bx,):
            tid = T.get_thread_binding(0)
            qx = bx * meta_threads + tid
            num_seqs = T.alloc_var("int32")
            bs_lo = T.alloc_var("int32")
            bs_hi = T.alloc_var("int32")
            bs_mid = T.alloc_var("int32")
            bs_idx = T.alloc_var("int32")
            bs_qstart = T.alloc_var("int32")
            seq_raw = T.alloc_var("int32")
            valid_v = T.alloc_var("int32")
            seq_i = T.alloc_var("int32")
            qs_v = T.alloc_var("int32")
            qe_v = T.alloc_var("int32")
            kvl_v = T.alloc_var("int32")
            pos_v = T.alloc_var("int32")
            if PREFILL_THRESH > 0:
                q_len_w = T.alloc_var("int32")
                is_pre_w = T.alloc_var("int32")

            if qx < TQ:
                num_seqs = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                bs_lo = 0
                bs_hi = num_seqs
                for _ in T.serial(bsearch_iters):
                    if bs_lo < bs_hi:
                        bs_mid = (bs_lo + bs_hi) // 2
                        bs_idx = T.min(bs_mid, NS)
                        bs_qstart = T.Cast("int32", QueryStartLoc[bs_idx])
                        if bs_qstart <= qx:
                            bs_lo = bs_mid + 1
                        else:
                            bs_hi = bs_mid

                seq_raw = bs_lo - 1
                valid_v = T.if_then_else((seq_raw >= 0) & (seq_raw < num_seqs), 1, 0)
                seq_i = T.min(T.max(seq_raw, 0), NS - 1)
                qs_v = T.Cast("int32", QueryStartLoc[seq_i])
                qe_v = T.Cast("int32", QueryStartLoc[seq_i + 1])
                kvl_v = T.Cast("int32", KVLens[seq_i])
                pos_v = kvl_v - (qe_v - qs_v) + (qx - qs_v)
                valid_v = T.if_then_else(
                    (valid_v != 0) & (qx >= qs_v) & (qx < qe_v) & (pos_v >= 0) & (pos_v < kvl_v),
                    1,
                    0,
                )

                SeqIdx[qx] = seq_i
                QPos[qx] = T.if_then_else(valid_v != 0, pos_v, -1)
                TokenKVLen[qx] = T.if_then_else(valid_v != 0, kvl_v, 0)
                if PREFILL_THRESH > 0:
                    q_len_w = qe_v - qs_v
                    is_pre_w = T.if_then_else(
                        (valid_v != 0) & (q_len_w >= PREFILL_THRESH) & (qs_v >= 0) & (qe_v <= TQ) & (kvl_v >= q_len_w),
                        1,
                        0,
                    )
                    TokenValid[qx] = T.if_then_else(is_pre_w != 0, -1, valid_v)
                else:
                    TokenValid[qx] = valid_v

    return mla_token_meta


def make_mla_prefill_plan_prim_func(
    *,
    block_q: int,
    q_prefill_threshold: int,
    threads: int = 128,
):
    """Build the single-CTA GPU Q-block planner ``@T.prim_func`` for hybrid FlashMLA.

    Grid: ``(1,)`` - scans ``Distribution[2]`` active sequences once on GPU and
    emits a dense list of Q-block descriptors for every sequence with
    ``q_len >= q_prefill_threshold`` (and ``0 <= q_start < q_end <= TQ``,
    ``kv_len >= q_len``), matching the exact predicate used by
    :func:`make_mla_kv_write_prim_func` to mark ``TokenValid[qx] = -1``.

    Within each sequence, Q-blocks are emitted longest-causal-first so the
    heaviest causal blocks launch at the start of each sequence while all
    blocks of the same sequence remain contiguous for L2 KV reuse.

    Returns:
        ``@T.prim_func`` with signature::

            (KVLens, QueryStartLoc, Distribution, TokenValid,
             BlockMeta, PlanCounts)

        where ``BlockMeta[b] = [seq_idx, q_global_start, q_pos_start, q_block_len]``
        and ``PlanCounts = [num_decode_tokens, num_prefill_blocks,
        num_prefill_tokens, 0]``.
    """
    BQ = int(block_q)
    Q_THRESH = int(q_prefill_threshold)
    TQ = tilelang_dynamic("TQ", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    MAX_QB = tilelang_dynamic("MAX_QB", "int32")

    @T.prim_func
    def mla_prefill_plan(
        KVLens: T.Tensor((NS,), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
        BlockMeta: T.Tensor((MAX_QB, 4), "int32"),
        PlanCounts: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(1, threads=threads) as (_bx,):
            tid = T.get_thread_binding(0)
            num_active = T.alloc_var("int32")
            out_blk = T.alloc_var("int32")
            dec_toks = T.alloc_var("int32")
            pre_toks = T.alloc_var("int32")
            qs = T.alloc_var("int32")
            qe = T.alloc_var("int32")
            ql = T.alloc_var("int32")
            kvl = T.alloc_var("int32")
            n_blks = T.alloc_var("int32")
            is_pre = T.alloc_var("int32")
            b_rev = T.alloc_var("int32")
            q_off = T.alloc_var("int32")
            q_blen = T.alloc_var("int32")
            b_slot = T.alloc_var("int32")
            tv_anchor = T.alloc_var("int32")

            if tid == 0:
                tv_anchor = T.Cast("int32", TokenValid[0])
                num_active = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                out_blk = 0
                dec_toks = 0
                pre_toks = 0
                for s in T.serial(NS):
                    if s < num_active:
                        qs = T.Cast("int32", QueryStartLoc[s])
                        qe = T.Cast("int32", QueryStartLoc[s + 1])
                        ql = qe - qs
                        kvl = T.Cast("int32", KVLens[s])
                        n_blks = T.if_then_else(ql > 0, (ql + BQ - 1) // BQ, 0)
                        is_pre = T.if_then_else(
                            (ql >= Q_THRESH) & (qs >= 0) & (qe <= TQ) & (kvl >= ql),
                            1,
                            0,
                        )
                        if is_pre != 0:
                            pre_toks = pre_toks + ql
                            for b in T.serial(n_blks):
                                b_rev = n_blks - 1 - b
                                q_off = b_rev * BQ
                                q_blen = T.min(BQ, ql - q_off)
                                b_slot = out_blk + b
                                if b_slot < MAX_QB:
                                    BlockMeta[b_slot, 0] = s
                                    BlockMeta[b_slot, 1] = qs + q_off
                                    BlockMeta[b_slot, 2] = (kvl - ql) + q_off
                                    BlockMeta[b_slot, 3] = q_blen
                            out_blk = T.min(out_blk + n_blks, MAX_QB)
                        else:
                            if (ql > 0) & (qs >= 0) & (qe <= TQ):
                                dec_toks = dec_toks + ql
                PlanCounts[0] = dec_toks
                PlanCounts[1] = out_blk
                PlanCounts[2] = pre_toks
                PlanCounts[3] = tv_anchor & 0

    return mla_prefill_plan


def make_mla_flash_fwd_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    block_h: int,
    block_n: int,
    num_splits: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build the Head-Grouped Tensor-Core Split-K FlashMLA ``@T.prim_func``.

    Grid: ``(cdiv(HQ, BH), TQ, NUM_SPLITS)`` (or ``(TQ, cdiv(HQ, BH), NUM_SPLITS)``
    when ``TQ > 65535`` to respect CUDA gridDim.y limits).

    Key architectural properties:
    - All ``BH`` heads (64 for ``HQ >= 64``) share every loaded latent KV tile
      ``[BN, DN]`` + ``[BN, DPE]``, delivering up to 64x HBM bandwidth reuse.
    - Both ``QK^T`` (NoPE + RoPE) and ``PV`` run on Tensor Cores via ``T.gemm``,
      reusing ``K_nope_sh`` directly as ``V`` with zero separate ``V_shared``.
    - ``Q_nope_sh`` and ``Q_pe_sh`` use ``make_swizzled_layout`` via
      ``T.annotate_layout`` for bank-conflict-free contiguous loads; gathered
      ``K_nope_sh`` and ``K_pe_sh`` remain linear SMEM so indirect page gathers
      lower cleanly in TileLang 0.1.9.
    - Scalar token/split metadata and per-slot page-table entries are staged in
      SMEM (``meta_sh``, ``TokPage_sh``, ``TokOff_sh``, ``TokValid_sh``) so all
      buffer subscripts stay at AST depth 1 and ``T.serial`` loops avoid dynamic
      pipelining or runtime-conditional ``T.Parallel`` blocks.
    - Walks only the active causal/windowed KV range ``[kv_begin, kv_limit)``
      partitioned across ``NUM_SPLITS`` via balanced contiguous ``divmod``
      ranges (zero wasted iterations on unused ``max_tokens`` padding).

    Returns:
        ``@T.prim_func`` returning ``(OPart, LSEPart)``. When ``num_splits == 1``,
        ``OPart`` already holds the final normalized ``v_scale``-scaled output in
        ``dtype`` with shape ``[TQ, HQ, 1, DN]``.
    """
    from tilelang.layout import make_swizzled_layout

    _ = max_num_seqs
    ts = _dtype_str(dtype)
    eb = 4 if ts == "float32" else 2
    accum = "float32"
    HQ, PS, CD = int(num_q_heads), int(page_size), int(cache_dim)
    PPS, DN, DPE, DNP = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded)
    BH, BN = int(block_h), int(block_n)
    is_splitk = int(num_splits) > 1
    TQ = tilelang_dynamic("TQ", "int32")
    CACHE_PAGES = tilelang_dynamic("CACHE_PAGES", "int32")
    NS = tilelang_dynamic("NS", "int32")
    SPLITS = tilelang_dynamic("SPLITS", "int32") if is_splitk else 1
    num_head_groups = (HQ + BH - 1) // BH
    heads_aligned = (HQ % BH) == 0
    has_pe = DPE > 0
    QPE_BUF = DPE if has_pe else 1
    max_tokens = PPS * PS
    use_swizzle_q_nope = heads_aligned and (DN >= 32)
    use_swizzle_q_pe = has_pe and heads_aligned and (DPE >= 32)
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else num_head_groups
    grid_y = num_head_groups if swap_grid else TQ
    slot_iters = (BN + threads - 1) // threads
    use_int64_cache_idx = (int(num_pages) * PS * CD) >= (1 << 30)
    # Both int32 (T.copy) and int64 (unpredicated T.Parallel) paths use the
    # subpage cache view [CACHE_PAGES, BN, CD] whenever PS % BN == 0, enabling
    # 2-stage T.Pipelined 128-bit cp.async overlap even on >2 GiB B300 caches.
    single_subpage_tcopy = (PS >= BN) and ((PS % BN) == 0)
    sub_pages = (PS // BN) if single_subpage_tcopy else 1
    cache_rows = BN if single_subpage_tcopy else PS
    kv_tiles_aligned = (
        ((BN * DN * eb) >= 1024)
        and (((BN * DN * eb) % 1024) == 0)
        and ((not has_pe) or (((BN * DPE * eb) >= 1024) and (((BN * DPE * eb) % 1024) == 0)))
    )
    can_pipe = single_subpage_tcopy and kv_tiles_aligned and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1
    # LayoutInference auto-swizzles staged [pipe_stages, BN, D] buffers inside
    # T.Pipelined; only annotate 2D K tiles on non-pipelined int32 T.copy paths.
    use_swizzle_k_nope = (
        (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BN, DN, ts)
    )
    use_swizzle_k_pe = (
        has_pe and (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BN, DPE, ts)
    )
    use_swizzle_p = (BH >= 16) and (BN >= 32)

    log2e = 1.4426950408889634
    scale = float(softmax_scale) * float(q_scale) * float(k_scale)
    scale_log2e = scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap != 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    scale_inv_softcap = scale * inv_softcap
    softcap_log2e = softcap * log2e
    window = int(sliding_window)
    use_window = window > 0
    out_scale = float(v_scale)
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    out_ts = accum if is_splitk else ts

    @T.prim_func
    def mla_flash_fwd(
        QNope: T.Tensor((TQ, HQ, DN), ts),
        QPe: T.Tensor((TQ, HQ, QPE_BUF), ts),
        Cache: T.Tensor((CACHE_PAGES, cache_rows, CD), ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
        OPart: T.Tensor((TQ, HQ, SPLITS, DN), out_ts),
        LSEPart: T.Tensor((TQ, HQ, SPLITS), accum),
    ):
        with T.Kernel(grid_x, grid_y, SPLITS, threads=threads) as (bx, by, sp):
            if swap_grid:
                qx = bx
                hg = by
            else:
                qx = by
                hg = bx
            tid = T.get_thread_binding(0)

            Q_nope_sh = T.alloc_shared((BH, DN), ts)
            if has_pe:
                Q_pe_sh = T.alloc_shared((BH, DPE), ts)
            P_sh = T.alloc_shared((BH, BN), ts)
            K_nope_sh = T.alloc_shared((BN, DN), ts)
            if has_pe:
                K_pe_sh = T.alloc_shared((BN, DPE), ts)
            if single_subpage_tcopy and can_pipe:
                K_nope_rem_sh = T.alloc_shared((BN, DN), ts)
                if has_pe:
                    K_pe_rem_sh = T.alloc_shared((BN, DPE), ts)
            else:
                K_nope_rem_sh = K_nope_sh
                if has_pe:
                    K_pe_rem_sh = K_pe_sh

            # Pad auxiliary SMEM buffers to 1024-byte multiples (256 int32s) so
            # downstream swizzled T.copy SMEM tiles stay strictly aligned on SM100.
            # meta_sh[0..10]: [seq_idx, kv_begin, kv_limit, lead_start, lead_iters,
            #                  has_work, pipe_start, pipe_iters, trail_start,
            #                  rem_iters, has_pipe]
            meta_sh = T.alloc_shared((256,), "int32")
            tile_meta_sh = T.alloc_shared((256,), "int32")
            live_flag_sh = T.alloc_shared((256,), "int32")
            tok_meta_slots = max(256, ((BN + 255) // 256) * 256)
            TokValid_sh = T.alloc_shared((tok_meta_slots,), "int32")
            if not single_subpage_tcopy:
                TokPage_sh = T.alloc_shared((tok_meta_slots,), "int32")
                TokOff_sh = T.alloc_shared((tok_meta_slots,), "int32")

            seq_v = T.alloc_var("int32")
            tv_ok_v = T.alloc_var("int32")
            kv_lo_v = T.alloc_var("int32")
            kv_hi_v = T.alloc_var("int32")
            t0_v = T.alloc_var("int32")
            nt_v = T.alloc_var("int32")
            q_sp_v = T.alloc_var("int32")
            r_sp_v = T.alloc_var("int32")
            sp_s_v = T.alloc_var("int32")
            sp_n_v = T.alloc_var("int32")
            sp_e_v = T.alloc_var("int32")
            full_s_v = T.alloc_var("int32")
            full_e_v = T.alloc_var("int32")
            n_full_v = T.alloc_var("int32")
            use_pipe_v = T.alloc_var("int32")

            seq_idx = T.alloc_var("int32")
            lead_start = T.alloc_var("int32")
            lead_iters = T.alloc_var("int32")
            has_work = T.alloc_var("int32")
            pipe_start = T.alloc_var("int32")
            pipe_iters = T.alloc_var("int32")
            trail_start = T.alloc_var("int32")
            rem_iters = T.alloc_var("int32")
            has_pipe = T.alloc_var("int32")
            tile_live = T.alloc_var("int32")
            if single_subpage_tcopy:
                tile_idx_v = T.alloc_var("int32")
                tile_start_v = T.alloc_var("int32")
                lp_v = T.alloc_var("int32")
                sub_idx_v = T.alloc_var("int32")
                lp_ok_v = T.alloc_var("int32")
                safe_lp_v = T.alloc_var("int32")
                p_phys_v = T.alloc_var("int32")
                p_sub_v = T.alloc_var("int32")
                phys_ok_v = T.alloc_var("int32")
                tok_base_v = T.alloc_var("int32")
                part_sub = T.alloc_var("int32")

            S_local = T.alloc_fragment((BH, BN), accum)
            O_acc = T.alloc_fragment((BH, DN), accum)
            m_run = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            l_run = T.alloc_fragment((BH,), accum)

            if use_swizzle_q_nope:
                T.annotate_layout({Q_nope_sh: make_swizzled_layout(Q_nope_sh)})
            if use_swizzle_q_pe:
                T.annotate_layout({Q_pe_sh: make_swizzled_layout(Q_pe_sh)})
            if use_swizzle_k_nope:
                T.annotate_layout({K_nope_sh: make_swizzled_layout(K_nope_sh)})
            if use_swizzle_k_pe:
                T.annotate_layout({K_pe_sh: make_swizzled_layout(K_pe_sh)})
            if use_swizzle_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

            if tid == 0:
                # Prefill tokens are tagged TokenValid = -1 (handled by mla_prefill_fwd)
                # and padding tokens are 0; using ``> 0`` avoids an ``if tv_raw < 0:``
                # branch inside ``if tid == 0:``. Explicit T.alloc_var registers keep
                # LegalizeNegativeIndex O(1).
                seq_v = T.min(T.max(T.Cast("int32", SeqIdx[qx]), 0), NS - 1)
                tv_ok_v = T.if_then_else(T.Cast("int32", TokenValid[qx]) > 0, 1, 0)
                if use_window:
                    kv_lo_v = T.max(0, T.Cast("int32", QPos[qx]) - window + 1)
                else:
                    kv_lo_v = 0
                kv_hi_v = T.if_then_else(
                    tv_ok_v != 0,
                    T.max(
                        0,
                        T.min(T.min(T.Cast("int32", TokenKVLen[qx]), T.Cast("int32", QPos[qx]) + 1), max_tokens),
                    ),
                    0,
                )
                t0_v = kv_lo_v // BN
                nt_v = T.if_then_else(
                    (tv_ok_v != 0) & (kv_hi_v > kv_lo_v),
                    T.max(0, (kv_hi_v + BN - 1) // BN - t0_v),
                    0,
                )
                if not is_splitk:
                    sp_s_v = t0_v
                    sp_n_v = nt_v
                else:
                    q_sp_v = nt_v // SPLITS
                    r_sp_v = nt_v - q_sp_v * SPLITS
                    sp_s_v = t0_v + sp * q_sp_v + T.min(sp, r_sp_v)
                    sp_n_v = T.if_then_else(tv_ok_v != 0, q_sp_v + T.if_then_else(sp < r_sp_v, 1, 0), 0)
                sp_e_v = sp_s_v + sp_n_v

                if can_pipe:
                    full_s_v = T.max(sp_s_v, T.min(sp_e_v, (kv_lo_v + BN - 1) // BN))
                    full_e_v = T.max(full_s_v, T.min(sp_e_v, kv_hi_v // BN))
                    n_full_v = T.max(0, full_e_v - full_s_v)
                    use_pipe_v = T.if_then_else(n_full_v >= pipe_stages, 1, 0)
                else:
                    full_s_v = sp_s_v
                    full_e_v = sp_s_v
                    n_full_v = 0
                    use_pipe_v = 0

                meta_sh[0] = seq_v
                meta_sh[1] = kv_lo_v
                meta_sh[2] = kv_hi_v
                if use_pipe_v != 0:
                    meta_sh[3] = sp_s_v
                    meta_sh[4] = full_s_v - sp_s_v
                    meta_sh[6] = full_s_v
                    meta_sh[7] = n_full_v
                    meta_sh[8] = full_e_v
                    meta_sh[9] = (full_s_v - sp_s_v) + (sp_e_v - full_e_v)
                    meta_sh[10] = 1
                else:
                    meta_sh[3] = sp_s_v
                    meta_sh[4] = sp_n_v
                    meta_sh[6] = 0
                    meta_sh[7] = 0
                    meta_sh[8] = sp_e_v
                    meta_sh[9] = sp_n_v
                    meta_sh[10] = 0
                meta_sh[5] = T.if_then_else(sp_n_v > 0, 1, 0)
            T.sync_threads()

            seq_idx = meta_sh[0]
            lead_start = meta_sh[3]
            lead_iters = meta_sh[4]
            has_work = meta_sh[5]
            pipe_start = meta_sh[6]
            pipe_iters = meta_sh[7]
            trail_start = meta_sh[8]
            rem_iters = meta_sh[9]
            has_pipe = meta_sh[10]

            T.fill(m_run, neg_inf)
            T.clear(l_run)
            T.clear(O_acc)

            for _q in T.serial(has_work):
                if heads_aligned:
                    T.copy(QNope[qx, hg * BH : (hg + 1) * BH, :], Q_nope_sh, disable_tma=True)
                    if has_pe:
                        T.copy(QPe[qx, hg * BH : (hg + 1) * BH, :], Q_pe_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BH * DN, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DN:
                            i = flat // DN
                            d = flat - i * DN
                            h = hg * BH + i
                            Q_nope_sh[i, d] = T.if_then_else(h < HQ, QNope[qx, T.min(h, HQ - 1), d], T.Cast(ts, 0.0))
                    if has_pe:
                        for idx in T.serial(T.ceildiv(BH * DPE, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DPE:
                                i = flat // DPE
                                d = flat - i * DPE
                                h = hg * BH + i
                                Q_pe_sh[i, d] = T.if_then_else(h < HQ, QPe[qx, T.min(h, HQ - 1), d], T.Cast(ts, 0.0))
                T.sync_threads()

            if single_subpage_tcopy:
                # Hot path: branch-free, unmasked 2-stage T.Pipelined cp.async over full interior tiles.
                if can_pipe:
                    for _hp in T.serial(has_pipe):
                        for k_iter in T.Pipelined(pipe_iters, num_stages=pipe_stages):
                            if sub_pages == 1:
                                p_sub_p = T.min(
                                    T.max(
                                        T.Cast(
                                            "int32",
                                            BlockTables[seq_idx, T.min(T.max(pipe_start + k_iter, 0), PPS - 1)],
                                        ),
                                        0,
                                    ),
                                    CACHE_PAGES - 1,
                                )
                            else:
                                phys_p = T.Cast(
                                    "int32",
                                    BlockTables[
                                        seq_idx,
                                        T.min(T.max((pipe_start + k_iter) // sub_pages, 0), PPS - 1),
                                    ],
                                )
                                p_sub_p = T.min(
                                    T.max(phys_p * sub_pages + ((pipe_start + k_iter) % sub_pages), 0),
                                    CACHE_PAGES - 1,
                                )
                            if use_int64_cache_idx:
                                p_sub_64 = T.Cast("int64", p_sub_p)
                                for j, d in T.Parallel(BN, DN):
                                    K_nope_sh[j, d] = Cache[p_sub_64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BN, DPE):
                                        K_pe_sh[j, d] = Cache[p_sub_64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_p, 0:BN, 0:DN], K_nope_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_p, 0:BN, DNP : DNP + DPE], K_pe_sh, disable_tma=True)

                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                            if use_softcap:
                                for i, j in T.Parallel(BH, BN):
                                    s_cap = S_local[i, j] * scale_inv_softcap
                                    z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                    sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                    S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                            else:
                                for i, j in T.Parallel(BH, BN):
                                    S_local[i, j] = S_local[i, j] * scale_log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                m_old = m_run[i]
                                m_new = T.max(m_old, row_max[i])
                                m_run[i] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[i] = shift_v
                                alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for i, j in T.Parallel(BH, BN):
                                p_val = T.exp2(S_local[i, j] - shift[i])
                                S_local[i, j] = p_val
                                P_sh[i, j] = T.Cast(ts, p_val)
                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                            for i, d in T.Parallel(BH, DN):
                                O_acc[i, d] = O_acc[i, d] * alpha[i]
                            T.sync_threads()
                            T.gemm(P_sh, K_nope_sh, O_acc)
                    T.sync_threads()

                # Boundary / short-split tiles (NaN-safe partial zeroing).
                # Use explicit T.alloc_var registers rather than nested LetStmt chains to
                # prevent exponential 2^N expression expansion in TileLang's LegalizeNegativeIndex.
                for r_iter in T.serial(rem_iters):
                    tile_idx_v = T.if_then_else(
                        r_iter < lead_iters,
                        lead_start + r_iter,
                        trail_start + (r_iter - lead_iters),
                    )
                    if tid == 0:
                        tile_start_v = tile_idx_v * BN
                        lp_v = tile_start_v // PS
                        sub_idx_v = (tile_start_v - lp_v * PS) // BN
                        lp_ok_v = T.if_then_else(
                            (lp_v >= 0) & (lp_v < PPS) & (tile_start_v < meta_sh[2]) & (tile_start_v + BN > meta_sh[1]),
                            1,
                            0,
                        )
                        safe_lp_v = T.if_then_else(lp_ok_v != 0, lp_v, 0)
                        p_phys_v = T.if_then_else(
                            lp_ok_v != 0,
                            T.Cast("int32", BlockTables[seq_idx, safe_lp_v]),
                            -1,
                        )
                        p_sub_v = p_phys_v * sub_pages + sub_idx_v
                        phys_ok_v = T.if_then_else(
                            (lp_ok_v != 0) & (p_phys_v >= 0) & (p_sub_v >= 0) & (p_sub_v < CACHE_PAGES),
                            1,
                            0,
                        )
                        tile_meta_sh[0] = tile_start_v
                        tile_meta_sh[1] = T.if_then_else(phys_ok_v != 0, p_sub_v, 0)
                        tile_meta_sh[2] = T.if_then_else(
                            (phys_ok_v != 0) & ((tile_start_v < meta_sh[1]) | (tile_start_v + BN > meta_sh[2])),
                            1,
                            0,
                        )
                        live_flag_sh[0] = phys_ok_v
                    T.sync_threads()

                    tile_live = live_flag_sh[0]
                    for _run in T.serial(tile_live):
                        tok_base_v = tile_meta_sh[0]
                        p_sub_v = tile_meta_sh[1]
                        part_sub = tile_meta_sh[2]
                        for idx in T.serial(slot_iters):
                            j = idx * threads + tid
                            if j < BN:
                                TokValid_sh[j] = T.if_then_else(
                                    (tok_base_v + j >= meta_sh[1]) & (tok_base_v + j < meta_sh[2]),
                                    1,
                                    0,
                                )
                        if use_int64_cache_idx:
                            p_sub_rem_64 = T.Cast("int64", p_sub_v)
                            for j, d in T.Parallel(BN, DN):
                                K_nope_rem_sh[j, d] = Cache[p_sub_rem_64, j, d]
                            if has_pe:
                                for j, d in T.Parallel(BN, DPE):
                                    K_pe_rem_sh[j, d] = Cache[p_sub_rem_64, j, DNP + d]
                        else:
                            T.copy(Cache[p_sub_v, :, 0:DN], K_nope_rem_sh, disable_tma=True)
                            if has_pe:
                                T.copy(Cache[p_sub_v, :, DNP : DNP + DPE], K_pe_rem_sh, disable_tma=True)
                        T.sync_threads()
                        # Zero masked rows on partial boundary tiles so 0 * NaN/Inf in unwritten
                        # cache slots can never poison MMA (scalar T.serial avoids SM100 float16
                        # T.Parallel zero-broadcast codegen bug).
                        for _pm in T.serial(part_sub):
                            for j in T.serial(BN):
                                if TokValid_sh[j] == 0:
                                    for idx in T.serial(T.ceildiv(DN, threads)):
                                        d = idx * threads + tid
                                        if d < DN:
                                            K_nope_rem_sh[j, d] = T.Cast(ts, 0.0)
                                    if has_pe:
                                        for idx in T.serial(T.ceildiv(DPE, threads)):
                                            d = idx * threads + tid
                                            if d < DPE:
                                                K_pe_rem_sh[j, d] = T.Cast(ts, 0.0)
                            T.sync_threads()

                        T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BN):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)
                        else:
                            for i, j in T.Parallel(BH, BN):
                                s_log2 = S_local[i, j] * scale_log2e
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BN):
                            p_val = T.if_then_else(
                                S_local[i, j] > neg_thresh,
                                T.exp2(S_local[i, j] - shift[i]),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BH, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        T.sync_threads()
            else:
                for k_iter in T.serial(rem_iters):
                    if tid == 0:
                        tile_meta_sh[0] = (lead_start + k_iter) * BN
                    T.sync_threads()

                    for idx in T.serial(slot_iters):
                        j = idx * threads + tid
                        if j < BN:
                            TokOff_sh[j] = tile_meta_sh[0] + j
                            TokValid_sh[j] = T.if_then_else(
                                (TokOff_sh[j] >= meta_sh[1]) & (TokOff_sh[j] < meta_sh[2]),
                                1,
                                0,
                            )
                            TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokOff_sh[j] // PS, 0)
                            TokOff_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokOff_sh[j] - TokPage_sh[j] * PS, 0)
                            TokValid_sh[j] = T.if_then_else(
                                (TokValid_sh[j] != 0) & (TokPage_sh[j] >= 0) & (TokPage_sh[j] < PPS),
                                1,
                                0,
                            )
                            TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                            TokPage_sh[j] = T.if_then_else(
                                TokValid_sh[j] != 0,
                                T.Cast("int32", BlockTables[seq_idx, TokPage_sh[j]]),
                                -1,
                            )
                            TokValid_sh[j] = T.if_then_else(
                                (TokValid_sh[j] != 0) & (TokPage_sh[j] >= 0) & (TokPage_sh[j] < CACHE_PAGES),
                                1,
                                0,
                            )
                            TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                    T.sync_threads()

                    if tid == 0:
                        live_flag_sh[0] = 0
                        for k in T.serial(BN):
                            live_flag_sh[0] = T.max(live_flag_sh[0], TokValid_sh[k])
                    T.sync_threads()

                    tile_live = live_flag_sh[0]
                    for _run in T.serial(tile_live):
                        for j, d in T.Parallel(BN, DN):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_64 = T.Cast("int64", TokPage_sh[j])
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_64, off, d], T.Cast(ts, 0.0))
                            else:
                                p_32 = TokPage_sh[j]
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_32, off, d], T.Cast(ts, 0.0))
                        if has_pe:
                            for j, d in T.Parallel(BN, DPE):
                                off = TokOff_sh[j]
                                ok = TokValid_sh[j] != 0
                                if use_int64_cache_idx:
                                    p_64 = T.Cast("int64", TokPage_sh[j])
                                    K_pe_sh[j, d] = T.if_then_else(ok, Cache[p_64, off, DNP + d], T.Cast(ts, 0.0))
                                else:
                                    p_32 = TokPage_sh[j]
                                    K_pe_sh[j, d] = T.if_then_else(ok, Cache[p_32, off, DNP + d], T.Cast(ts, 0.0))
                        T.sync_threads()

                        T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BN):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)
                        else:
                            for i, j in T.Parallel(BH, BN):
                                s_log2 = S_local[i, j] * scale_log2e
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BN):
                            p_val = T.if_then_else(
                                S_local[i, j] > neg_thresh,
                                T.exp2(S_local[i, j] - shift[i]),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BH, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()

            if not is_splitk:
                if heads_aligned:
                    for i, d in T.Parallel(BH, DN):
                        inv_l = T.if_then_else(l_run[i] > 0.0, out_scale / T.max(l_run[i], 1e-30), 0.0)
                        OPart[qx, hg * BH + i, 0, d] = T.Cast(out_ts, O_acc[i, d] * inv_l)
                else:
                    for i, d in T.Parallel(BH, DN):
                        h = hg * BH + i
                        if h < HQ:
                            inv_l = T.if_then_else(l_run[i] > 0.0, out_scale / T.max(l_run[i], 1e-30), 0.0)
                            OPart[qx, h, 0, d] = T.Cast(out_ts, O_acc[i, d] * inv_l)
            else:
                if heads_aligned:
                    for i in T.Parallel(BH):
                        LSEPart[qx, hg * BH + i, sp] = T.if_then_else(
                            l_run[i] > 0.0,
                            m_run[i] + T.log2(T.max(l_run[i], 1e-30)),
                            -T.infinity(accum),
                        )
                    for i, d in T.Parallel(BH, DN):
                        inv_l = T.if_then_else(l_run[i] > 0.0, 1.0 / T.max(l_run[i], 1e-30), 0.0)
                        OPart[qx, hg * BH + i, sp, d] = T.Cast(out_ts, O_acc[i, d] * inv_l)
                else:
                    for i in T.Parallel(BH):
                        h = hg * BH + i
                        if h < HQ:
                            LSEPart[qx, h, sp] = T.if_then_else(
                                l_run[i] > 0.0,
                                m_run[i] + T.log2(T.max(l_run[i], 1e-30)),
                                -T.infinity(accum),
                            )
                    for i, d in T.Parallel(BH, DN):
                        h = hg * BH + i
                        if h < HQ:
                            inv_l = T.if_then_else(l_run[i] > 0.0, 1.0 / T.max(l_run[i], 1e-30), 0.0)
                            OPart[qx, h, sp, d] = T.Cast(out_ts, O_acc[i, d] * inv_l)

    return mla_flash_fwd


def make_mla_prefill_fwd_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    max_q_blocks: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    block_q: int,
    block_n: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
):
    """Build the Q-blocked Blackwell Tensor-Core FlashMLA prefill ``@T.prim_func``.

    Grid: ``(HQ, MAX_QB)`` (or ``(MAX_QB, HQ)`` when ``max_q_blocks > 65535``).
    Placing ``HQ`` on ``gridDim.x`` launches all query heads for the same
    ``BQ``-token block concurrently on Blackwell SMs so every head broadcasts
    the exact same latent KV pages through L2 cache, while Q-blocks of each
    sequence remain contiguous (and ordered longest-causal-first) for maximum
    per-sequence L2 locality and zero tail-wave stragglers.

    Architecture:
    - Each CTA tiles ``BQ`` query tokens (default 64) for one head ``hx`` and
      reuses every loaded ``[BN, DN]`` + ``[BN, DPE]`` KV tile across all
      ``BQ`` queries (64x KV traffic reduction vs ``Q_TILE = 1``).
    - Reuses ``K_nope_sh`` directly as ``V`` (zero separate ``V_shared``).
    - When ``page_size % block_n == 0`` and cache elements fit in int32,
      interior full unmasked KV tiles (strictly causal, strictly within
      sliding window, and strictly ``< kv_len``) execute in a branch-free
      ``T.Pipelined`` loop with 128-bit ``cp.async`` (``disable_tma=True``),
      fused ``P_sh`` cast inside the ``exp2`` loop, and zero masking overhead.
    - Leading sliding-window tiles and trailing causal-diagonal / partial
      boundary tiles execute in a NaN-safe ``T.serial`` loop with scalar
      zeroing of out-of-range KV rows before ``T.gemm`` (avoiding SM100
      ``float16`` ``T.Parallel`` zero-broadcast codegen bugs).
    - Non-subpage cache layouts (``page_size < block_n`` or ``int64`` cache
      indexing) gather KV rows via unnested ``T.Parallel`` loads.
    - Writes prefill outputs in place into ``OIn -> OOut`` via
      ``input_output_aliases={7: 0}``, leaving decode and zeroed padding
      tokens untouched in mixed batches.

    Returns:
        ``@T.prim_func`` with signature::

            (QNope, QPe, Cache, BlockTables, KVLens, BlockMeta, PlanCounts,
             OIn, OOut)
    """
    from tilelang.layout import make_swizzled_layout

    _ = total_tokens, max_num_seqs
    ts = _dtype_str(dtype)
    eb = 4 if ts == "float32" else 2
    accum = "float32"
    HQ, PS, CD = int(num_q_heads), int(page_size), int(cache_dim)
    PPS, DN, DPE, DNP = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded)
    BQ, BN = int(block_q), int(block_n)
    TQ = tilelang_dynamic("TQ", "int32")
    CACHE_PAGES = tilelang_dynamic("CACHE_PAGES", "int32")
    NS = tilelang_dynamic("NS", "int32")
    MAX_QB = tilelang_dynamic("MAX_QB", "int32")

    swap_grid = int(max_q_blocks) > 65535
    grid_x = MAX_QB if swap_grid else HQ
    grid_y = HQ if swap_grid else MAX_QB
    max_tokens = PPS * PS
    slot_iters = (BN + threads - 1) // threads
    has_pe = DPE > 0
    QPE_BUF = DPE if has_pe else 1
    use_int64_cache_idx = (int(num_pages) * PS * CD) >= (1 << 30)
    # Both int32 (T.copy) and int64 (unpredicated T.Parallel) paths use the
    # subpage cache view [CACHE_PAGES, BN, CD] whenever PS % BN == 0, enabling
    # 2-stage T.Pipelined 128-bit cp.async overlap even on >2 GiB B300 caches.
    single_subpage_tcopy = (PS >= BN) and ((PS % BN) == 0)
    sub_pages = (PS // BN) if single_subpage_tcopy else 1
    cache_rows = BN if single_subpage_tcopy else PS
    kv_tiles_aligned = (
        ((BN * DN * eb) >= 1024)
        and (((BN * DN * eb) % 1024) == 0)
        and ((not has_pe) or (((BN * DPE * eb) >= 1024) and (((BN * DPE * eb) % 1024) == 0)))
    )
    can_pipe = single_subpage_tcopy and kv_tiles_aligned and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1

    use_swizzle_q_nope = _can_swizzle_2d(BQ, DN, ts)
    use_swizzle_q_pe = has_pe and _can_swizzle_2d(BQ, DPE, ts)
    use_swizzle_p = _can_swizzle_2d(BQ, BN, ts)
    # LayoutInference auto-swizzles staged K buffers when T.Pipelined promotes
    # them to [pipe_stages, BN, D]; only annotate 2D K tiles on non-pipelined
    # int32 single-subpage paths.
    use_swizzle_k_nope = (
        (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BN, DN, ts)
    )
    use_swizzle_k_pe = (
        has_pe and (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BN, DPE, ts)
    )

    log2e = 1.4426950408889634
    scale = float(softmax_scale) * float(q_scale) * float(k_scale)
    scale_log2e = scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap != 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    scale_inv_softcap = scale * inv_softcap
    softcap_log2e = softcap * log2e
    window = int(sliding_window)
    use_window = window > 0
    out_scale = float(v_scale)
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def mla_prefill_fwd(
        QNope: T.Tensor((TQ, HQ, DN), ts),
        QPe: T.Tensor((TQ, HQ, QPE_BUF), ts),
        Cache: T.Tensor((CACHE_PAGES, cache_rows, CD), ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        KVLens: T.Tensor((NS,), "int32"),
        BlockMeta: T.Tensor((MAX_QB, 4), "int32"),
        PlanCounts: T.Tensor((4,), "int32"),
        OIn: T.Tensor((TQ, HQ, DN), ts),
        OOut: T.Tensor((TQ, HQ, DN), ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qb = bx
                hx = by
            else:
                hx = bx
                qb = by
            tid = T.get_thread_binding(0)

            # Allocate 2D swizzled tiles first so every tile starts on a 1024B boundary.
            Q_nope_sh = T.alloc_shared((BQ, DN), ts)
            if has_pe:
                Q_pe_sh = T.alloc_shared((BQ, DPE), ts)
            P_sh = T.alloc_shared((BQ, BN), ts)
            K_nope_sh = T.alloc_shared((BN, DN), ts)
            if has_pe:
                K_pe_sh = T.alloc_shared((BN, DPE), ts)
            if single_subpage_tcopy and can_pipe:
                K_nope_rem_sh = T.alloc_shared((BN, DN), ts)
                if has_pe:
                    K_pe_rem_sh = T.alloc_shared((BN, DPE), ts)
            else:
                K_nope_rem_sh = K_nope_sh
                if has_pe:
                    K_pe_rem_sh = K_pe_sh

            # Pad auxiliary 1D SMEM buffers to 1024B multiples (256 int32s).
            # meta_sh[0..13]: [seq_idx, q_start, pos_lo, q_block_len, kv_lower,
            #                  kv_upper, pipe_start, pipe_iters, lead_start,
            #                  lead_iters, trail_start, rem_iters, has_pipe, has_work]
            meta_sh = T.alloc_shared((256,), "int32")
            tile_meta_sh = T.alloc_shared((256,), "int32")
            if not single_subpage_tcopy:
                tok_meta_slots = max(256, ((BN + 255) // 256) * 256)
                TokPage_sh = T.alloc_shared((tok_meta_slots,), "int32")
                TokOff_sh = T.alloc_shared((tok_meta_slots,), "int32")
                TokValid_sh = T.alloc_shared((tok_meta_slots,), "int32")

            S_local = T.alloc_fragment((BQ, BN), accum)
            O_acc = T.alloc_fragment((BQ, DN), accum)
            m_run = T.alloc_fragment((BQ,), accum)
            row_max = T.alloc_fragment((BQ,), accum)
            shift = T.alloc_fragment((BQ,), accum)
            alpha = T.alloc_fragment((BQ,), accum)
            row_sum = T.alloc_fragment((BQ,), accum)
            l_run = T.alloc_fragment((BQ,), accum)

            if use_swizzle_q_nope:
                T.annotate_layout({Q_nope_sh: make_swizzled_layout(Q_nope_sh)})
            if use_swizzle_q_pe:
                T.annotate_layout({Q_pe_sh: make_swizzled_layout(Q_pe_sh)})
            if use_swizzle_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})
            if use_swizzle_k_nope:
                T.annotate_layout({K_nope_sh: make_swizzled_layout(K_nope_sh)})
            if use_swizzle_k_pe:
                T.annotate_layout({K_pe_sh: make_swizzled_layout(K_pe_sh)})

            n_blks_v = T.alloc_var("int32")
            seq_v = T.alloc_var("int32")
            q_start_v = T.alloc_var("int32")
            pos_lo_v = T.alloc_var("int32")
            q_blen_v = T.alloc_var("int32")
            kvl_v = T.alloc_var("int32")
            pos_hi_v = T.alloc_var("int32")
            has_work_v = T.alloc_var("int32")
            kv_lo_v = T.alloc_var("int32")
            kv_hi_v = T.alloc_var("int32")
            t_start_v = T.alloc_var("int32")
            t_end_v = T.alloc_var("int32")
            full_lo_v = T.alloc_var("int32")
            full_hi_v = T.alloc_var("int32")
            t_full_s_v = T.alloc_var("int32")
            t_full_e_v = T.alloc_var("int32")
            n_full_v = T.alloc_var("int32")
            use_pipe_v = T.alloc_var("int32")

            if tid == 0:
                n_blks_v = T.Cast("int32", PlanCounts[1])
                if qb >= n_blks_v:
                    meta_sh[0] = 0
                    meta_sh[1] = 0
                    meta_sh[2] = 0
                    meta_sh[3] = 0
                    meta_sh[4] = 0
                    meta_sh[5] = 0
                    meta_sh[6] = 0
                    meta_sh[7] = 0
                    meta_sh[8] = 0
                    meta_sh[9] = 0
                    meta_sh[10] = 0
                    meta_sh[11] = 0
                    meta_sh[12] = 0
                    meta_sh[13] = 0
                else:
                    seq_v = T.min(T.max(T.Cast("int32", BlockMeta[qb, 0]), 0), NS - 1)
                    q_start_v = T.Cast("int32", BlockMeta[qb, 1])
                    pos_lo_v = T.Cast("int32", BlockMeta[qb, 2])
                    q_blen_v = T.min(T.max(T.Cast("int32", BlockMeta[qb, 3]), 0), BQ)
                    kvl_v = T.Cast("int32", KVLens[seq_v])
                    has_work_v = T.if_then_else(q_blen_v > 0, 1, 0)
                    pos_hi_v = pos_lo_v + T.max(0, q_blen_v - 1)
                    kv_hi_v = T.if_then_else(
                        (has_work_v != 0) & (kvl_v > 0),
                        T.max(0, T.min(T.min(kvl_v, pos_hi_v + 1), max_tokens)),
                        0,
                    )
                    if use_window:
                        kv_lo_v = T.max(0, pos_lo_v - window + 1)
                    else:
                        kv_lo_v = 0

                    if (has_work_v != 0) & (kv_hi_v > kv_lo_v):
                        t_start_v = kv_lo_v // BN
                        t_end_v = (kv_hi_v + BN - 1) // BN
                    else:
                        t_start_v = 0
                        t_end_v = 0

                    if can_pipe:
                        full_hi_v = T.min(kv_hi_v, pos_lo_v + 1)
                        t_full_e_v = T.max(t_start_v, T.min(t_end_v, full_hi_v // BN))
                        if use_window:
                            full_lo_v = T.max(kv_lo_v, pos_hi_v - window + 1)
                            t_full_s_v = T.min(t_end_v, (full_lo_v + BN - 1) // BN)
                        else:
                            t_full_s_v = t_start_v
                        n_full_v = T.max(0, t_full_e_v - t_full_s_v)
                        use_pipe_v = T.if_then_else(n_full_v >= pipe_stages, 1, 0)
                    else:
                        t_full_s_v = t_start_v
                        t_full_e_v = t_start_v
                        n_full_v = 0
                        use_pipe_v = 0

                    meta_sh[0] = seq_v
                    meta_sh[1] = q_start_v
                    meta_sh[2] = pos_lo_v
                    meta_sh[3] = q_blen_v
                    meta_sh[4] = kv_lo_v
                    meta_sh[5] = kv_hi_v
                    if use_pipe_v != 0:
                        meta_sh[6] = t_full_s_v
                        meta_sh[7] = n_full_v
                        meta_sh[8] = t_start_v
                        meta_sh[9] = t_full_s_v - t_start_v
                        meta_sh[10] = t_full_e_v
                        meta_sh[11] = (t_full_s_v - t_start_v) + (t_end_v - t_full_e_v)
                        meta_sh[12] = 1
                    else:
                        meta_sh[6] = 0
                        meta_sh[7] = 0
                        meta_sh[8] = t_start_v
                        meta_sh[9] = t_end_v - t_start_v
                        meta_sh[10] = t_end_v
                        meta_sh[11] = t_end_v - t_start_v
                        meta_sh[12] = 0
                    meta_sh[13] = has_work_v
            T.sync_threads()

            seq_idx = T.alloc_var("int32")
            q_start = T.alloc_var("int32")
            pos_lo = T.alloc_var("int32")
            q_block_len = T.alloc_var("int32")
            kv_lower = T.alloc_var("int32")
            kv_upper = T.alloc_var("int32")
            pipe_start = T.alloc_var("int32")
            pipe_iters = T.alloc_var("int32")
            lead_start = T.alloc_var("int32")
            lead_iters = T.alloc_var("int32")
            trail_start = T.alloc_var("int32")
            rem_iters = T.alloc_var("int32")
            has_pipe = T.alloc_var("int32")
            has_work = T.alloc_var("int32")
            tile_live = T.alloc_var("int32")
            tile_base_v = T.alloc_var("int32")
            lp_v = T.alloc_var("int32")
            lp_ok_v = T.alloc_var("int32")
            safe_lp_v = T.alloc_var("int32")
            raw_p_v = T.alloc_var("int32")
            phys_ok_v = T.alloc_var("int32")
            if single_subpage_tcopy:
                p_sub = T.alloc_var("int32")
                part_sub = T.alloc_var("int32")
                tile_idx_v = T.alloc_var("int32")
                sub_idx_v = T.alloc_var("int32")
                p_sub_v = T.alloc_var("int32")
            else:
                kv_p_v = T.alloc_var("int32")
                in_rng_v = T.alloc_var("int32")
                off_v = T.alloc_var("int32")

            seq_idx = meta_sh[0]
            q_start = meta_sh[1]
            pos_lo = meta_sh[2]
            q_block_len = meta_sh[3]
            kv_lower = meta_sh[4]
            kv_upper = meta_sh[5]
            pipe_start = meta_sh[6]
            pipe_iters = meta_sh[7]
            lead_start = meta_sh[8]
            lead_iters = meta_sh[9]
            trail_start = meta_sh[10]
            rem_iters = meta_sh[11]
            has_pipe = meta_sh[12]
            has_work = meta_sh[13]

            T.fill(m_run, neg_inf)
            T.clear(l_run)
            T.clear(O_acc)

            # Load Q_nope and Q_pe tiles once per CTA for active prefill blocks.
            for _q in T.serial(has_work):
                for i, d in T.Parallel(BQ, DN):
                    row_ok = (i < q_block_len) & (q_start + i < TQ)
                    safe_tok = T.min(T.max(q_start + i, 0), TQ - 1)
                    Q_nope_sh[i, d] = T.if_then_else(row_ok, QNope[safe_tok, hx, d], T.Cast(ts, 0.0))
                if has_pe:
                    for i, d in T.Parallel(BQ, DPE):
                        row_ok = (i < q_block_len) & (q_start + i < TQ)
                        safe_tok = T.min(T.max(q_start + i, 0), TQ - 1)
                        Q_pe_sh[i, d] = T.if_then_else(row_ok, QPe[safe_tok, hx, d], T.Cast(ts, 0.0))
                T.sync_threads()

            if single_subpage_tcopy:
                # Hot path: branch-free, unmasked 2-stage T.Pipelined cp.async over interior KV tiles.
                if can_pipe:
                    for _hp in T.serial(has_pipe):
                        for k_iter in T.Pipelined(pipe_iters, num_stages=pipe_stages):
                            if sub_pages == 1:
                                p_sub_p = T.min(
                                    T.max(
                                        T.Cast(
                                            "int32",
                                            BlockTables[seq_idx, T.min(T.max(pipe_start + k_iter, 0), PPS - 1)],
                                        ),
                                        0,
                                    ),
                                    CACHE_PAGES - 1,
                                )
                            else:
                                phys_p = T.Cast(
                                    "int32",
                                    BlockTables[
                                        seq_idx,
                                        T.min(T.max((pipe_start + k_iter) // sub_pages, 0), PPS - 1),
                                    ],
                                )
                                p_sub_p = T.min(
                                    T.max(phys_p * sub_pages + ((pipe_start + k_iter) % sub_pages), 0),
                                    CACHE_PAGES - 1,
                                )
                            if use_int64_cache_idx:
                                p_sub_64 = T.Cast("int64", p_sub_p)
                                for j, d in T.Parallel(BN, DN):
                                    K_nope_sh[j, d] = Cache[p_sub_64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BN, DPE):
                                        K_pe_sh[j, d] = Cache[p_sub_64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_p, 0:BN, 0:DN], K_nope_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_p, 0:BN, DNP : DNP + DPE], K_pe_sh, disable_tma=True)

                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                            if use_softcap:
                                for i, j in T.Parallel(BQ, BN):
                                    s_cap = S_local[i, j] * scale_inv_softcap
                                    z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                    sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                    S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                            else:
                                for i, j in T.Parallel(BQ, BN):
                                    S_local[i, j] = S_local[i, j] * scale_log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BQ):
                                m_old = m_run[i]
                                m_new = T.max(m_old, row_max[i])
                                m_run[i] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[i] = shift_v
                                alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for i, j in T.Parallel(BQ, BN):
                                p_val = T.exp2(S_local[i, j] - shift[i])
                                S_local[i, j] = p_val
                                P_sh[i, j] = T.Cast(ts, p_val)
                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for i in T.Parallel(BQ):
                                l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                            for i, d in T.Parallel(BQ, DN):
                                O_acc[i, d] = O_acc[i, d] * alpha[i]
                            T.sync_threads()
                            T.gemm(P_sh, K_nope_sh, O_acc)
                    T.sync_threads()

                # Boundary / causal-diagonal / short-context tiles (NaN-safe partial zeroing).
                # Use explicit T.alloc_var registers rather than nested LetStmt chains to
                # prevent exponential 2^N expression expansion in TileLang's LegalizeNegativeIndex.
                for r_iter in T.serial(rem_iters):
                    tile_idx_v = T.if_then_else(
                        r_iter < lead_iters,
                        lead_start + r_iter,
                        trail_start + (r_iter - lead_iters),
                    )
                    tile_base_v = tile_idx_v * BN
                    if tid == 0:
                        if sub_pages > 1:
                            lp_v = tile_idx_v // sub_pages
                            sub_idx_v = tile_idx_v - lp_v * sub_pages
                        else:
                            lp_v = tile_idx_v
                            sub_idx_v = 0
                        lp_ok_v = T.if_then_else(
                            (lp_v >= 0) & (lp_v < PPS) & (tile_base_v < kv_upper) & (tile_base_v + BN > kv_lower),
                            1,
                            0,
                        )
                        safe_lp_v = T.if_then_else(lp_ok_v != 0, lp_v, 0)
                        raw_p_v = T.if_then_else(
                            lp_ok_v != 0,
                            T.Cast("int32", BlockTables[seq_idx, safe_lp_v]),
                            -1,
                        )
                        p_sub_v = raw_p_v * sub_pages + sub_idx_v
                        phys_ok_v = T.if_then_else(
                            (lp_ok_v != 0) & (raw_p_v >= 0) & (p_sub_v >= 0) & (p_sub_v < CACHE_PAGES),
                            1,
                            0,
                        )
                        tile_meta_sh[0] = T.if_then_else(phys_ok_v != 0, p_sub_v, 0)
                        tile_meta_sh[1] = T.if_then_else(
                            (phys_ok_v != 0) & ((tile_base_v < kv_lower) | (tile_base_v + BN > kv_upper)),
                            1,
                            0,
                        )
                        tile_meta_sh[2] = phys_ok_v
                    T.sync_threads()

                    tile_live = tile_meta_sh[2]
                    for _run in T.serial(tile_live):
                        p_sub = tile_meta_sh[0]
                        part_sub = tile_meta_sh[1]
                        if use_int64_cache_idx:
                            p_sub_rem_64 = T.Cast("int64", p_sub)
                            for j, d in T.Parallel(BN, DN):
                                K_nope_rem_sh[j, d] = Cache[p_sub_rem_64, j, d]
                            if has_pe:
                                for j, d in T.Parallel(BN, DPE):
                                    K_pe_rem_sh[j, d] = Cache[p_sub_rem_64, j, DNP + d]
                        else:
                            T.copy(Cache[p_sub, 0:BN, 0:DN], K_nope_rem_sh, disable_tma=True)
                            if has_pe:
                                T.copy(Cache[p_sub, 0:BN, DNP : DNP + DPE], K_pe_rem_sh, disable_tma=True)
                        T.sync_threads()
                        # Zero masked KV rows on partial boundary tiles so 0 * NaN in unwritten
                        # cache slots can never poison MMA (scalar T.serial avoids SM100 float16
                        # T.Parallel zero-broadcast codegen bug).
                        for _pm in T.serial(part_sub):
                            for j in T.serial(BN):
                                kv_p = tile_base_v + j
                                if (kv_p < kv_lower) | (kv_p >= kv_upper):
                                    for idx in T.serial(T.ceildiv(DN, threads)):
                                        d = idx * threads + tid
                                        if d < DN:
                                            K_nope_rem_sh[j, d] = T.Cast(ts, 0.0)
                                    if has_pe:
                                        for idx in T.serial(T.ceildiv(DPE, threads)):
                                            d = idx * threads + tid
                                            if d < DPE:
                                                K_pe_rem_sh[j, d] = T.Cast(ts, 0.0)
                            T.sync_threads()

                        T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)

                        for i, j in T.Parallel(BQ, BN):
                            kv_p = tile_base_v + j
                            q_p = pos_lo + i
                            if use_window:
                                valid = (
                                    (i < q_block_len)
                                    & (kv_p >= kv_lower)
                                    & (kv_p < kv_upper)
                                    & (kv_p <= q_p)
                                    & (kv_p > q_p - window)
                                )
                            else:
                                valid = (i < q_block_len) & (kv_p >= kv_lower) & (kv_p < kv_upper) & (kv_p <= q_p)
                            if use_softcap:
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(valid, s_log2, neg_inf)
                            else:
                                S_local[i, j] = T.if_then_else(valid, S_local[i, j] * scale_log2e, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BQ):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BQ, BN):
                            p_val = T.if_then_else(
                                S_local[i, j] > neg_thresh,
                                T.exp2(S_local[i, j] - shift[i]),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BQ):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BQ, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        T.sync_threads()
            else:
                # General non-subpage path (page_size < BN or int64 cache indexing)
                # with unnested T.Parallel gathers along contiguous D.
                for r_iter in T.serial(rem_iters):
                    tile_base_v = (lead_start + r_iter) * BN
                    for idx in T.serial(slot_iters):
                        j = idx * threads + tid
                        if j < BN:
                            kv_p_v = tile_base_v + j
                            in_rng_v = T.if_then_else((kv_p_v >= kv_lower) & (kv_p_v < kv_upper), 1, 0)
                            lp_v = T.if_then_else(in_rng_v != 0, kv_p_v // PS, 0)
                            off_v = T.if_then_else(in_rng_v != 0, kv_p_v - lp_v * PS, 0)
                            lp_ok_v = T.if_then_else((in_rng_v != 0) & (lp_v >= 0) & (lp_v < PPS), 1, 0)
                            safe_lp_v = T.if_then_else(lp_ok_v != 0, lp_v, 0)
                            raw_p_v = T.if_then_else(
                                lp_ok_v != 0,
                                T.Cast("int32", BlockTables[seq_idx, safe_lp_v]),
                                -1,
                            )
                            phys_ok_v = T.if_then_else(
                                (lp_ok_v != 0) & (raw_p_v >= 0) & (raw_p_v < CACHE_PAGES),
                                1,
                                0,
                            )
                            TokValid_sh[j] = phys_ok_v
                            TokPage_sh[j] = T.if_then_else(phys_ok_v != 0, raw_p_v, 0)
                            TokOff_sh[j] = T.if_then_else(phys_ok_v != 0, off_v, 0)
                    T.sync_threads()

                    if tid == 0:
                        tile_meta_sh[2] = 0
                        for k in T.serial(BN):
                            tile_meta_sh[2] = T.max(tile_meta_sh[2], TokValid_sh[k])
                    T.sync_threads()

                    tile_live = tile_meta_sh[2]
                    for _run in T.serial(tile_live):
                        for j, d in T.Parallel(BN, DN):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_64 = T.Cast("int64", TokPage_sh[j])
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_64, off, d], T.Cast(ts, 0.0))
                            else:
                                p_32 = TokPage_sh[j]
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_32, off, d], T.Cast(ts, 0.0))
                        if has_pe:
                            for j, d in T.Parallel(BN, DPE):
                                off = TokOff_sh[j]
                                ok = TokValid_sh[j] != 0
                                if use_int64_cache_idx:
                                    p_64 = T.Cast("int64", TokPage_sh[j])
                                    K_pe_sh[j, d] = T.if_then_else(ok, Cache[p_64, off, DNP + d], T.Cast(ts, 0.0))
                                else:
                                    p_32 = TokPage_sh[j]
                                    K_pe_sh[j, d] = T.if_then_else(ok, Cache[p_32, off, DNP + d], T.Cast(ts, 0.0))
                        T.sync_threads()

                        T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        for i, j in T.Parallel(BQ, BN):
                            kv_p = tile_base_v + j
                            q_p = pos_lo + i
                            if use_window:
                                valid = (i < q_block_len) & (TokValid_sh[j] != 0) & (kv_p <= q_p) & (kv_p > q_p - window)
                            else:
                                valid = (i < q_block_len) & (TokValid_sh[j] != 0) & (kv_p <= q_p)
                            if use_softcap:
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(valid, s_log2, neg_inf)
                            else:
                                S_local[i, j] = T.if_then_else(valid, S_local[i, j] * scale_log2e, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BQ):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BQ, BN):
                            p_val = T.if_then_else(
                                S_local[i, j] > neg_thresh,
                                T.exp2(S_local[i, j] - shift[i]),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BQ):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BQ, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()

            # Write normalized prefill outputs in place into aliased OOut.
            # Inactive blocks have q_block_len == 0, so the i < qbl_out guard skips all stores.
            # Bind qs_out / qbl_out as loop-invariant SSA scalars from SMEM (rather than
            # per-thread local.var BufferLoads) so TVM's parallel data-race checker proves
            # OOut[qs_out + i, hx, d] is injective in i with zero false-positive warnings.
            qs_out = meta_sh[1]
            qbl_out = meta_sh[3]
            for i, d in T.Parallel(BQ, DN):
                if i < qbl_out:
                    q_tok = qs_out + i
                    if q_tok < TQ:
                        inv_l = T.if_then_else(l_run[i] > 0.0, out_scale / T.max(l_run[i], 1e-30), 0.0)
                        OOut[q_tok, hx, d] = T.Cast(ts, O_acc[i, d] * inv_l)

    return mla_prefill_fwd


def make_mla_splitk_reduce_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_splits: int,
    nope_dim: int,
    v_scale: float,
    dtype,
    threads: int = 128,
):
    """Build the fused Split-K base-2 LSE reduction ``@T.prim_func``.

    Grid: ``(HQ, TQ)`` (swapped when ``TQ > 65535``). Each CTA merges all
    ``num_splits`` partial normalized outputs ``OPart[qx, hx, s, :]`` weighted
    by ``exp2(LSEPart[qx, hx, s] - lse_max)``, skipping empty splits (``<= -1e35``)
    with zero global memory traffic and applying ``v_scale`` before final cast.

    Returns:
        ``@T.prim_func`` with signature ``(OPart, LSEPart, O)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HQ, DN = int(num_q_heads), int(nope_dim)
    max_splits = 64 if int(num_splits) <= 64 else (1 << (int(num_splits) - 1).bit_length())
    TQ = tilelang_dynamic("TQ", "int32")
    SPLITS = tilelang_dynamic("SPLITS", "int32")
    out_scale = float(v_scale)
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    eff_threads = 256 if (threads == 128 and DN >= 256) else int(threads)
    dn_iters = (DN + eff_threads - 1) // eff_threads
    # Guard float16 against >=4 elements/thread in T.Parallel (SM100 tl::pack_float16x4 codegen bug).
    use_reg_acc = (
        (DN >= eff_threads) and ((DN % eff_threads) == 0) and not (ts == "float16" and (DN // eff_threads) >= 4)
    )

    @T.prim_func
    def mla_splitk_reduce(
        OPart: T.Tensor((TQ, HQ, SPLITS, DN), accum),
        LSEPart: T.Tensor((TQ, HQ, SPLITS), accum),
        O: T.Tensor((TQ, HQ, DN), ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=eff_threads) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                qx = by
                hx = bx
            tid = T.get_thread_binding(0)

            w_sh = T.alloc_shared((max_splits,), accum)
            active_sh = T.alloc_shared((max_splits,), "int32")
            meta_f = T.alloc_shared((3,), accum)
            if use_reg_acc:
                acc_frag = T.alloc_fragment((DN,), accum)
            else:
                acc_sh = T.alloc_shared((DN,), accum)
            has_valid_lse = T.alloc_var("int32")
            is_valid_s = T.alloc_var("int32")
            run_split = T.alloc_var("int32")

            n_splits = T.min(SPLITS, max_splits)

            if tid == 0:
                meta_f[0] = -T.infinity(accum)
                for s in T.serial(n_splits):
                    meta_f[0] = T.max(meta_f[0], LSEPart[qx, hx, s])
                meta_f[1] = 0.0
                has_valid_lse = T.if_then_else(meta_f[0] > -1.0e35, 1, 0)
                if has_valid_lse != 0:
                    for s in T.serial(n_splits):
                        is_valid_s = T.if_then_else(LSEPart[qx, hx, s] > -1.0e35, 1, 0)
                        if is_valid_s != 0:
                            w_sh[s] = T.exp2(LSEPart[qx, hx, s] - meta_f[0])
                            active_sh[s] = 1
                            meta_f[1] = meta_f[1] + w_sh[s]
                        else:
                            w_sh[s] = 0.0
                            active_sh[s] = 0
                else:
                    for s in T.serial(n_splits):
                        w_sh[s] = 0.0
                        active_sh[s] = 0
                meta_f[2] = T.if_then_else(meta_f[1] > 0.0, out_scale / T.max(meta_f[1], 1e-30), 0.0)

            if use_reg_acc:
                T.fill(acc_frag, 0.0)
            else:
                for idx in T.serial(dn_iters):
                    d = idx * eff_threads + tid
                    if d < DN:
                        acc_sh[d] = 0.0
            T.sync_threads()

            if use_reg_acc:
                for s in T.serial(n_splits):
                    run_split = active_sh[s]
                    ws = w_sh[s]
                    for _run in T.serial(run_split):
                        for d in T.Parallel(DN):
                            acc_frag[d] = acc_frag[d] + ws * OPart[qx, hx, s, d]
                inv_sum = meta_f[2]
                for d in T.Parallel(DN):
                    O[qx, hx, d] = T.Cast(ts, acc_frag[d] * inv_sum)
            else:
                for s in T.serial(n_splits):
                    run_split = active_sh[s]
                    ws = w_sh[s]
                    for _run in T.serial(run_split):
                        for idx in T.serial(dn_iters):
                            d = idx * eff_threads + tid
                            if d < DN:
                                acc_sh[d] = acc_sh[d] + ws * OPart[qx, hx, s, d]
                inv_sum = meta_f[2]
                for idx in T.serial(dn_iters):
                    d = idx * eff_threads + tid
                    if d < DN:
                        O[qx, hx, d] = T.Cast(ts, acc_sh[d] * inv_sum)

    return mla_splitk_reduce


def make_mla_general_fwd_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_pages: int,
    page_size: int,
    cache_dim: int,
    max_num_seqs: int,
    pages_per_seq: int,
    nope_dim: int,
    pe_dim: int,
    nope_dim_padded: int,
    block_k: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    dtype,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build the general non-aligned / float32 MLA forward ``@T.prim_func``.

    Handles arbitrary ``nope_dim``, ``pe_dim``, ``num_q_heads``, and
    ``float32`` / ``float16`` / ``bfloat16`` dtypes while reusing the
    pre-written cache and token metadata from :func:`make_mla_kv_write_prim_func`.
    Walks only ``[kv_begin, kv_limit)`` and reuses ``K_nope_shared`` as ``V``.
    """
    _ = num_stages, max_num_seqs
    ts = _dtype_str(dtype)
    accum = "float32"
    HQ, PS, CD = int(num_q_heads), int(page_size), int(cache_dim)
    PPS, DN, DPE, DNP, BK = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded), int(block_k)
    TQ = tilelang_dynamic("TQ", "int32")
    NP = tilelang_dynamic("NP", "int32")
    NS = tilelang_dynamic("NS", "int32")
    log2e = 1.4426950408889634
    scale = float(softmax_scale) * float(q_scale) * float(k_scale)
    scale_log2e = scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap != 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    scale_inv_softcap = scale * inv_softcap
    softcap_log2e = softcap * log2e
    window = int(sliding_window)
    use_window = window > 0
    out_scale = float(v_scale)
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    dn_iters = (DN + threads - 1) // threads
    dpe_iters = (DPE + threads - 1) // threads
    bk_iters = (BK + threads - 1) // threads
    knope_iters = (BK * DN + threads - 1) // threads
    kpe_iters = (BK * DPE + threads - 1) // threads
    use_int64_cache_idx = (int(num_pages) * PS * CD) >= (1 << 30)

    @T.prim_func
    def mla_general_fwd(
        QNope: T.Tensor((TQ, HQ, DN), ts),
        QPe: T.Tensor((TQ, HQ, DPE), ts),
        Cache: T.Tensor((NP, PS, CD), ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
        O: T.Tensor((TQ, HQ, DN), ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                qx = by
                hx = bx
            tid = T.get_thread_binding(0)

            Q_nope_sh = T.alloc_shared((DN,), accum)
            Q_pe_sh = T.alloc_shared((DPE,), accum)
            K_nope_shared = T.alloc_shared((BK, DN), ts)
            K_pe_shared = T.alloc_shared((BK, DPE), ts)
            S_sh = T.alloc_shared((BK,), accum)
            P_sh = T.alloc_shared((BK,), accum)
            O_sh = T.alloc_shared((DN,), accum)
            state_f = T.alloc_shared((6,), accum)

            meta_sh = T.alloc_shared((8,), "int32")
            tile_meta_sh = T.alloc_shared((2,), "int32")
            live_flag_sh = T.alloc_shared((1,), "int32")
            TokPage_sh = T.alloc_shared((BK,), "int32")
            TokOff_sh = T.alloc_shared((BK,), "int32")
            TokValid_sh = T.alloc_shared((BK,), "int32")

            has_work = T.alloc_var("int32")
            n_iters = T.alloc_var("int32")
            tile_live = T.alloc_var("int32")
            tok_ok = T.alloc_var("int32")

            if tid == 0:
                meta_sh[0] = T.min(T.max(T.Cast("int32", SeqIdx[qx]), 0), NS - 1)
                meta_sh[5] = T.if_then_else(T.Cast("int32", TokenValid[qx]) != 0, 1, 0)
                if use_window:
                    meta_sh[1] = T.max(0, T.Cast("int32", QPos[qx]) - window + 1)
                else:
                    meta_sh[1] = 0
                meta_sh[2] = T.if_then_else(
                    meta_sh[5] != 0,
                    T.max(0, T.min(T.Cast("int32", TokenKVLen[qx]), T.Cast("int32", QPos[qx]) + 1)),
                    0,
                )
                meta_sh[3] = meta_sh[1] // BK
                meta_sh[4] = T.if_then_else(
                    (meta_sh[5] != 0) & (meta_sh[2] > meta_sh[1]),
                    T.max(0, (meta_sh[2] + BK - 1) // BK - meta_sh[3]),
                    0,
                )
                meta_sh[5] = T.if_then_else(meta_sh[4] > 0, 1, 0)
                state_f[0] = neg_inf
                state_f[1] = 0.0

            for idx in T.serial(dn_iters):
                d = idx * threads + tid
                if d < DN:
                    O_sh[d] = 0.0
            T.sync_threads()

            has_work = meta_sh[5]
            for _q in T.serial(has_work):
                for idx in T.serial(dn_iters):
                    d = idx * threads + tid
                    if d < DN:
                        Q_nope_sh[d] = T.Cast(accum, QNope[qx, hx, d])
                for idx in T.serial(dpe_iters):
                    d = idx * threads + tid
                    if d < DPE:
                        Q_pe_sh[d] = T.Cast(accum, QPe[qx, hx, d])
                T.sync_threads()

            n_iters = meta_sh[4]
            for k_iter in T.serial(n_iters):
                if tid == 0:
                    tile_meta_sh[0] = (meta_sh[3] + k_iter) * BK
                T.sync_threads()

                for idx in T.serial(bk_iters):
                    j = idx * threads + tid
                    if j < BK:
                        TokOff_sh[j] = tile_meta_sh[0] + j
                        TokValid_sh[j] = T.if_then_else(
                            (TokOff_sh[j] >= meta_sh[1]) & (TokOff_sh[j] < meta_sh[2]),
                            1,
                            0,
                        )
                        TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokOff_sh[j] // PS, 0)
                        TokOff_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokOff_sh[j] - TokPage_sh[j] * PS, 0)
                        TokValid_sh[j] = T.if_then_else(
                            (TokValid_sh[j] != 0) & (TokPage_sh[j] >= 0) & (TokPage_sh[j] < PPS),
                            1,
                            0,
                        )
                        TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                        TokPage_sh[j] = T.if_then_else(
                            TokValid_sh[j] != 0,
                            T.Cast("int32", BlockTables[meta_sh[0], TokPage_sh[j]]),
                            -1,
                        )
                        TokValid_sh[j] = T.if_then_else(
                            (TokValid_sh[j] != 0) & (TokPage_sh[j] >= 0) & (TokPage_sh[j] < NP),
                            1,
                            0,
                        )
                        TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                T.sync_threads()

                if tid == 0:
                    live_flag_sh[0] = 0
                    for k in T.serial(BK):
                        live_flag_sh[0] = T.max(live_flag_sh[0], TokValid_sh[k])
                T.sync_threads()

                tile_live = live_flag_sh[0]
                for _run in T.serial(tile_live):
                    for idx in T.serial(knope_iters):
                        flat = idx * threads + tid
                        if flat < BK * DN:
                            j = flat // DN
                            d = flat - j * DN
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_64 = T.Cast("int64", TokPage_sh[j])
                                K_nope_shared[j, d] = T.if_then_else(ok, Cache[p_64, off, d], T.Cast(ts, 0.0))
                            else:
                                p_32 = TokPage_sh[j]
                                K_nope_shared[j, d] = T.if_then_else(ok, Cache[p_32, off, d], T.Cast(ts, 0.0))
                    for idx in T.serial(kpe_iters):
                        flat = idx * threads + tid
                        if flat < BK * DPE:
                            j = flat // DPE
                            d = flat - j * DPE
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_64 = T.Cast("int64", TokPage_sh[j])
                                K_pe_shared[j, d] = T.if_then_else(ok, Cache[p_64, off, DNP + d], T.Cast(ts, 0.0))
                            else:
                                p_32 = TokPage_sh[j]
                                K_pe_shared[j, d] = T.if_then_else(ok, Cache[p_32, off, DNP + d], T.Cast(ts, 0.0))
                    T.sync_threads()

                    for idx in T.serial(bk_iters):
                        j = idx * threads + tid
                        if j < BK:
                            S_sh[j] = 0.0
                            tok_ok = TokValid_sh[j]
                            if tok_ok != 0:
                                for d in T.serial(DN):
                                    S_sh[j] = S_sh[j] + Q_nope_sh[d] * T.Cast(accum, K_nope_shared[j, d])
                                for d in T.serial(DPE):
                                    S_sh[j] = S_sh[j] + Q_pe_sh[d] * T.Cast(accum, K_pe_shared[j, d])
                                if use_softcap:
                                    S_sh[j] = S_sh[j] * scale_inv_softcap
                                    P_sh[j] = T.exp2(-2.0 * T.abs(S_sh[j]) * log2e)
                                    S_sh[j] = (
                                        softcap_log2e
                                        * T.if_then_else(S_sh[j] >= 0.0, 1.0, -1.0)
                                        * ((1.0 - P_sh[j]) / (1.0 + P_sh[j]))
                                    )
                                else:
                                    S_sh[j] = S_sh[j] * scale_log2e
                            else:
                                S_sh[j] = neg_inf
                    T.sync_threads()

                    if tid == 0:
                        state_f[2] = state_f[0]
                        for j in T.serial(BK):
                            state_f[2] = T.max(state_f[2], S_sh[j])
                        state_f[4] = T.if_then_else(state_f[2] > neg_thresh, state_f[2], 0.0)
                        state_f[3] = T.if_then_else(
                            state_f[0] > neg_thresh,
                            T.exp2(state_f[0] - state_f[4]),
                            0.0,
                        )
                        state_f[5] = 0.0
                        for j in T.serial(BK):
                            P_sh[j] = T.exp2(S_sh[j] - state_f[4])
                            state_f[5] = state_f[5] + P_sh[j]
                        state_f[1] = state_f[1] * state_f[3] + state_f[5]
                        state_f[0] = state_f[2]
                    T.sync_threads()

                    for idx in T.serial(dn_iters):
                        d = idx * threads + tid
                        if d < DN:
                            O_sh[d] = O_sh[d] * state_f[3]
                            for j in T.serial(BK):
                                O_sh[d] = O_sh[d] + P_sh[j] * T.Cast(accum, K_nope_shared[j, d])
                    T.sync_threads()

            if tid == 0:
                state_f[4] = T.if_then_else(state_f[1] > 0.0, out_scale / T.max(state_f[1], 1e-30), 0.0)
            T.sync_threads()

            for idx in T.serial(dn_iters):
                d = idx * threads + tid
                if d < DN:
                    O[qx, hx, d] = T.Cast(ts, O_sh[d] * state_f[4])

    return mla_general_fwd


__all__ = (
    "make_mla_flash_fwd_prim_func",
    "make_mla_general_fwd_prim_func",
    "make_mla_kv_write_prim_func",
    "make_mla_meta_prim_func",
    "make_mla_prefill_fwd_prim_func",
    "make_mla_prefill_plan_prim_func",
    "make_mla_splitk_reduce_prim_func",
)
