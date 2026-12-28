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

"""TileLang sparse MLA kernels for token-level (DeepSeek V3.2/V4, GLM-5) and pooled (GLM-5.3-Flash) paging.

Provides two Blackwell / Hopper Tensor-Core ``@T.prim_func`` builders:

1. :func:`make_sparse_pooled_mla_prim_func`:
   Page-divisible pooled sparse MLA (``chunk_size in {16, 32, 64}`` dividing
   ``page_size``). Runs a single parallel full-split ``first_bad`` scan across
   all CTA threads to execute the entire leading contiguous full-pool prefix in
   **one unbroken** 2-/3-stage ``T.Pipelined`` 128-bit ``cp.async`` loop
   (indexing global ``Selected``/``BlockTables`` directly — zero ``T.alloc_shared``
   inside ``ptx_cp_async``), with a chunked compacted ``T.serial`` epilogue
   handling any trailing partial/odd/scattered pools with NaN-safe masking.

2. :func:`make_sparse_token_mla_prim_func`:
   Token-level (``chunk_size == 1``, DeepSeek V3.2/V4/V4.1 & GLM-5) and general
   chunked (``chunk_size != page_size``) sparse MLA. Runs a single parallel
   full-split ``first_bad`` scan to execute all leading contiguous valid
   ``BK``-token tiles in **one unbroken** 2-/3-stage ``T.Pipelined`` loop with
   unpredicated 128-bit ``cp.async`` / ``LDG.E.128`` loads, auto-swizzled staged
   ``K_nope_sh``/``K_pe_sh``, fused ``exp2`` + ``P_sh`` writes (1 barrier per
   tile), and contiguous Split-K partitioning, falling back to compacted
   ``T.serial`` chunks only for trailing/scattered invalid slots.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

from ..multi_latent_ragged_page_attention._kernel import _can_swizzle_2d, _dtype_str


def make_sparse_pooled_mla_prim_func(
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
    width: int,
    block_h: int,
    block_k: int,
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
    chunk_size: int | None = None,
):
    """Build the page-divisible pooled sparse MLA ``@T.prim_func`` (``page_size % chunk_size == 0``).

    Supports ``chunk_size in (16, 32, 64)`` dividing ``page_size`` (e.g.
    GLM-5.3-Flash ``page_size=32/128, chunk_size=16`` or ``chunk_size ==
    page_size``) with a single unbroken full-split 2-/3-stage ``T.Pipelined``
    ``cp.async`` fast path over all leading contiguous full pools and a NaN-safe
    compacted remainder fallback.

    Returns:
        ``@T.prim_func`` emitting ``(OPart, LSEPart)``. When ``num_splits == 1``,
        ``OPart`` already holds the final normalized ``v_scale``-scaled output in
        ``dtype`` with shape ``[TQ, HQ, 1, DN]``.
    """
    from tilelang.layout import make_swizzled_layout

    _ = max_num_seqs
    ts = _dtype_str(dtype)
    eb = 4 if ts == "float32" else 2
    accum = "float32"
    HQ, PS, CD = int(num_q_heads), int(page_size), int(cache_dim)
    CS = int(PS if chunk_size is None else chunk_size)
    POOLS_PER_PAGE = PS // CS
    PPS, DN, DPE, DNP = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded)
    MAX_LOGICAL_POOLS = PPS * POOLS_PER_PAGE
    W, BH, BK = int(width), int(block_h), int(block_k)
    is_splitk = int(num_splits) > 1
    TQ = tilelang_dynamic("TQ", "int32")
    CACHE_PAGES = tilelang_dynamic("CACHE_PAGES", "int32")
    NS = tilelang_dynamic("NS", "int32")
    SPLITS = tilelang_dynamic("SPLITS", "int32") if is_splitk else 1
    num_head_groups = (HQ + BH - 1) // BH
    heads_aligned = (HQ % BH) == 0
    has_pe = DPE > 0
    QPE_BUF = DPE if has_pe else 1
    use_swizzle_q_nope = heads_aligned and _can_swizzle_2d(BH, DN, ts)
    use_swizzle_q_pe = has_pe and heads_aligned and _can_swizzle_2d(BH, DPE, ts)
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else num_head_groups
    grid_y = num_head_groups if swap_grid else TQ
    slot_iters = (BK + threads - 1) // threads
    use_int64_cache_idx = (int(num_pages) * PS * CD) >= (1 << 30)

    # Both int32 (T.copy) and int64 (unpredicated T.Parallel) paths use the
    # subpage cache view [CACHE_PAGES, BK, CD] whenever CS % BK == 0.
    single_subpage_tcopy = (CS >= BK) and ((CS % BK) == 0)
    two_pools_per_step = (CS == 16) and (BK == 32)
    sub_per_pool = (CS // BK) if single_subpage_tcopy else 1
    cache_rows = BK if single_subpage_tcopy else PS

    kv_tiles_aligned = (
        ((BK * DN * eb) >= 1024)
        and (((BK * DN * eb) % 1024) == 0)
        and ((not has_pe) or (((BK * DPE * eb) >= 1024) and (((BK * DPE * eb) % 1024) == 0)))
    )
    can_pipe = (single_subpage_tcopy or two_pools_per_step) and kv_tiles_aligned and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1

    # LayoutInference auto-swizzles staged [pipe_stages, BK, D] buffers inside
    # T.Pipelined; only manually annotate 2D K tiles on non-pipelined int32 T.copy.
    use_swizzle_k_nope = (
        (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BK, DN, ts)
    )
    use_swizzle_k_pe = (
        has_pe and (not can_pipe) and single_subpage_tcopy and (not use_int64_cache_idx) and _can_swizzle_2d(BK, DPE, ts)
    )
    use_swizzle_p = _can_swizzle_2d(BH, BK, ts)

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

    steps_per_pool = (CS // BK) if (CS > BK) else 1
    if two_pools_per_step:
        total_blocks = (W + 1) // 2
    elif steps_per_pool > 1:
        total_blocks = W * steps_per_pool
    else:
        total_blocks = W

    # Chunk size for the non-pipelined remainder fallback.
    # Half of a 256-int32 SMEM tile holds raw entries [0..127] and the upper
    # half [128..255] holds compacted partial entries, keeping aux SMEM <= 6 KiB.
    CHUNK_ITEMS = 128
    chunk_resolve_iters = (CHUNK_ITEMS + threads - 1) // threads

    @T.prim_func
    def sparse_pooled_mla_fwd(
        QNope: T.Tensor((TQ, HQ, DN), ts),
        QPe: T.Tensor((TQ, HQ, QPE_BUF), ts),
        Cache: T.Tensor((CACHE_PAGES, cache_rows, CD), ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
        Selected: T.Tensor((TQ, W), "int32"),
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

            # Allocate 2D SMEM tiles first (strict 1024-byte alignment on SM100).
            Q_nope_sh = T.alloc_shared((BH, DN), ts)
            if has_pe:
                Q_pe_sh = T.alloc_shared((BH, DPE), ts)
            K_nope_sh = T.alloc_shared((BK, DN), ts)
            if has_pe:
                K_pe_sh = T.alloc_shared((BK, DPE), ts)
            if can_pipe:
                K_nope_rem_sh = T.alloc_shared((BK, DN), ts)
                if has_pe:
                    K_pe_rem_sh = T.alloc_shared((BK, DPE), ts)
            P_sh = T.alloc_shared((BH, BK), ts)

            # Auxiliary 1D SMEM buffers (all exact 1024-byte multiples).
            # meta_sh[0..11]:
            #   0: seq_idx, 1: kv_begin, 2: kv_limit, 3: active_tok,
            #   4: split_start_blk, 5: has_work, 6: max_pool, 7: min_pool,
            #   8: split_item_start, 9: split_item_end, 10: split_items, 11: split_blks
            # meta_sh[16..24]:
            #   16: pipe_base, 17: n_part, 18: pipe_iters, 19: has_pipe,
            #   20: rem_full, 21: rem_item_start, 22: n_tail, 23: num_rem_chunks
            meta_sh = T.alloc_shared((256,), "int32")
            tok_meta_slots = max(256, ((BK + 255) // 256) * 256)
            if single_subpage_tcopy:
                # Step 0: SubIdx_sh[0..threads-1] holds per-thread first_bad.
                # Rem: [0..127] raw resolved subpages, [128..255] compacted partial subpages.
                SubIdx_sh = T.alloc_shared((256,), "int32")
                SubTok_sh = T.alloc_shared((256,), "int32")
                FullSub_sh = T.alloc_shared((256,), "int32")
                TokValid_sh = T.alloc_shared((tok_meta_slots,), "int32")
            elif two_pools_per_step:
                # Step 0: PoolPage_sh[0..threads-1] holds per-thread first_bad.
                # Rem: [0..127] raw resolved pools, [128..255] compacted partial / odd-tail pools.
                PoolPage_sh = T.alloc_shared((256,), "int32")
                PoolOff_sh = T.alloc_shared((256,), "int32")
                PoolTok_sh = T.alloc_shared((256,), "int32")
                FullPage_sh = T.alloc_shared((256,), "int32")
                FullOff_sh = T.alloc_shared((256,), "int32")
            else:
                TokValid_sh = T.alloc_shared((tok_meta_slots,), "int32")
                TokPage_sh = T.alloc_shared((tok_meta_slots,), "int32")
                TokOff_sh = T.alloc_shared((tok_meta_slots,), "int32")

            # Explicit T.alloc_var registers (zero nested LetStmt chains in T.serial).
            seq_idx_v = T.alloc_var("int32")
            has_work = T.alloc_var("int32")
            num_chunks = T.alloc_var("int32")
            base_blks_v = T.alloc_var("int32")
            rem_blks_v = T.alloc_var("int32")
            sp_start_blk_v = T.alloc_var("int32")
            sp_blks_v = T.alloc_var("int32")
            sp_item_start_v = T.alloc_var("int32")
            sp_item_end_v = T.alloc_var("int32")
            sp_items_v = T.alloc_var("int32")
            my_bad_v = T.alloc_var("int32")
            scan_iters_v = T.alloc_var("int32")
            k_scan_v = T.alloc_var("int32")
            first_bad_v = T.alloc_var("int32")
            n_check_v = T.alloc_var("int32")
            rem_item_start_v = T.alloc_var("int32")
            rem_items_v = T.alloc_var("int32")
            chunk_base_v = T.alloc_var("int32")
            chunk_len_v = T.alloc_var("int32")
            n_full_v = T.alloc_var("int32")
            n_part_v = T.alloc_var("int32")
            pipe_base_v = T.alloc_var("int32")
            pipe_iters_v = T.alloc_var("int32")
            has_pipe_v = T.alloc_var("int32")
            rem_full_v = T.alloc_var("int32")
            n_tail_v = T.alloc_var("int32")
            if single_subpage_tcopy:
                blk_v = T.alloc_var("int32")
                pool_slot_v = T.alloc_var("int32")
                sub_idx_v = T.alloc_var("int32")
                slot_ok_v = T.alloc_var("int32")
                safe_slot_v = T.alloc_var("int32")
                sel_pool_v = T.alloc_var("int32")
                pool_ok_v = T.alloc_var("int32")
                safe_pool_v = T.alloc_var("int32")
                tile_tok_start_v = T.alloc_var("int32")
                range_ok_v = T.alloc_var("int32")
                logical_page_v = T.alloc_var("int32")
                pool_in_page_v = T.alloc_var("int32")
                p_phys_v = T.alloc_var("int32")
                p_sub_v = T.alloc_var("int32")
                phys_ok_v = T.alloc_var("int32")
                is_part_v = T.alloc_var("int32")
                rs_v = T.alloc_var("int32")
                rt_v = T.alloc_var("int32")
                tok_base_v = T.alloc_var("int32")
            elif two_pools_per_step:
                pool_slot_v = T.alloc_var("int32")
                slot_ok_v = T.alloc_var("int32")
                safe_slot_v = T.alloc_var("int32")
                sel_pool_v = T.alloc_var("int32")
                pool_ok_v = T.alloc_var("int32")
                safe_pool_v = T.alloc_var("int32")
                tile_tok_start_v = T.alloc_var("int32")
                range_ok_v = T.alloc_var("int32")
                logical_page_v = T.alloc_var("int32")
                pool_in_page_v = T.alloc_var("int32")
                p_phys_v = T.alloc_var("int32")
                phys_ok_v = T.alloc_var("int32")
                is_part_v = T.alloc_var("int32")
                rp_v = T.alloc_var("int32")
                ro_v = T.alloc_var("int32")
                rt_v = T.alloc_var("int32")
                n_pairs_v = T.alloc_var("int32")
                has_odd_v = T.alloc_var("int32")
                tp_page_v = T.alloc_var("int32")
                tp_off_v = T.alloc_var("int32")
                tp_tok_v = T.alloc_var("int32")
                r_pair_v = T.alloc_var("int32")
            else:
                n_iters = T.alloc_var("int32")
                tile_live = T.alloc_var("int32")

            S_local = T.alloc_fragment((BH, BK), accum)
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
                meta_sh[3] = T.if_then_else((meta_sh[5] != 0) & (meta_sh[2] > meta_sh[1]), 1, 0)
                meta_sh[6] = T.if_then_else(meta_sh[3] != 0, (meta_sh[2] - 1) // CS, -1)
                if use_window:
                    meta_sh[7] = meta_sh[1] // CS
                else:
                    meta_sh[7] = 0

                # Contiguous balanced Split-K partitioning for coalesced Selected & page locality.
                base_blks_v = total_blocks // SPLITS
                rem_blks_v = total_blocks - base_blks_v * SPLITS
                sp_start_blk_v = sp * base_blks_v + T.min(sp, rem_blks_v)
                sp_blks_v = T.if_then_else(
                    meta_sh[3] != 0,
                    base_blks_v + T.if_then_else(sp < rem_blks_v, 1, 0),
                    0,
                )
                meta_sh[4] = sp_start_blk_v
                meta_sh[11] = sp_blks_v
                if two_pools_per_step:
                    sp_item_start_v = sp_start_blk_v * 2
                    sp_item_end_v = T.min((sp_start_blk_v + sp_blks_v) * 2, W)
                    sp_items_v = T.max(0, sp_item_end_v - sp_item_start_v)
                else:
                    sp_item_start_v = sp_start_blk_v
                    sp_item_end_v = sp_start_blk_v + sp_blks_v
                    sp_items_v = sp_blks_v
                meta_sh[8] = sp_item_start_v
                meta_sh[9] = sp_item_end_v
                meta_sh[10] = sp_items_v
                meta_sh[5] = T.if_then_else(sp_items_v > 0, 1, 0)
                meta_sh[16] = sp_item_start_v
                meta_sh[18] = 0
                meta_sh[19] = 0
                meta_sh[21] = sp_item_start_v
                meta_sh[23] = 0
            T.sync_threads()

            T.fill(m_run, neg_inf)
            T.clear(l_run)
            T.clear(O_acc)

            seq_idx_v = meta_sh[0]
            has_work = meta_sh[5]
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
                # Step 0: Single parallel full-split first_bad scan across all threads.
                # Executes the entire leading contiguous full-subpage prefix in ONE unbroken
                # T.Pipelined cp.async loop with zero per-chunk pipeline drains.
                for _scan in T.serial(has_work):
                    sp_item_start_v = meta_sh[8]
                    sp_items_v = meta_sh[10]
                    my_bad_v = sp_items_v
                    if can_pipe:
                        scan_iters_v = (sp_items_v + threads - 1) // threads
                        for s_iter in T.serial(scan_iters_v):
                            k_scan_v = s_iter * threads + tid
                            if (k_scan_v < sp_items_v) & (my_bad_v == sp_items_v):
                                blk_v = sp_item_start_v + k_scan_v
                                pool_slot_v = blk_v // sub_per_pool
                                sub_idx_v = blk_v - pool_slot_v * sub_per_pool
                                slot_ok_v = T.if_then_else(pool_slot_v < W, 1, 0)
                                safe_slot_v = T.if_then_else(slot_ok_v != 0, pool_slot_v, 0)
                                sel_pool_v = T.if_then_else(
                                    slot_ok_v != 0,
                                    T.Cast("int32", Selected[qx, safe_slot_v]),
                                    -1,
                                )
                                pool_ok_v = T.if_then_else(
                                    (slot_ok_v != 0)
                                    & (sel_pool_v >= meta_sh[7])
                                    & (sel_pool_v <= meta_sh[6])
                                    & (sel_pool_v < MAX_LOGICAL_POOLS),
                                    1,
                                    0,
                                )
                                safe_pool_v = T.if_then_else(pool_ok_v != 0, sel_pool_v, 0)
                                tile_tok_start_v = safe_pool_v * CS + sub_idx_v * BK
                                range_ok_v = T.if_then_else(
                                    (pool_ok_v != 0)
                                    & (tile_tok_start_v >= meta_sh[1])
                                    & (tile_tok_start_v + BK <= meta_sh[2]),
                                    1,
                                    0,
                                )
                                logical_page_v = safe_pool_v // POOLS_PER_PAGE
                                pool_in_page_v = safe_pool_v - logical_page_v * POOLS_PER_PAGE
                                p_phys_v = T.if_then_else(
                                    range_ok_v != 0,
                                    T.Cast("int32", BlockTables[seq_idx_v, logical_page_v]),
                                    -1,
                                )
                                p_sub_v = (p_phys_v * POOLS_PER_PAGE + pool_in_page_v) * sub_per_pool + sub_idx_v
                                phys_ok_v = T.if_then_else(
                                    (range_ok_v != 0) & (p_phys_v >= 0) & (p_sub_v >= 0) & (p_sub_v < CACHE_PAGES),
                                    1,
                                    0,
                                )
                                if phys_ok_v == 0:
                                    my_bad_v = k_scan_v
                        SubIdx_sh[tid] = my_bad_v
                        T.sync_threads()

                    if tid == 0:
                        if can_pipe:
                            first_bad_v = sp_items_v
                            n_check_v = T.min(sp_items_v, threads)
                            for t_i in T.serial(n_check_v):
                                first_bad_v = T.min(first_bad_v, SubIdx_sh[t_i])
                            pipe_iters_v = T.if_then_else(first_bad_v >= pipe_stages, first_bad_v, 0)
                            has_pipe_v = T.if_then_else(first_bad_v >= pipe_stages, 1, 0)
                        else:
                            pipe_iters_v = 0
                            has_pipe_v = 0
                        rem_item_start_v = sp_item_start_v + pipe_iters_v
                        rem_items_v = T.max(0, meta_sh[9] - rem_item_start_v)
                        meta_sh[16] = sp_item_start_v
                        meta_sh[18] = pipe_iters_v
                        meta_sh[19] = has_pipe_v
                        meta_sh[21] = rem_item_start_v
                        meta_sh[23] = T.if_then_else(
                            rem_items_v > 0,
                            (rem_items_v + CHUNK_ITEMS - 1) // CHUNK_ITEMS,
                            0,
                        )
                    T.sync_threads()

                # Step 1: Hot unbroken 2-/3-stage T.Pipelined cp.async loop over leading full
                # subpages (indexes global Selected/BlockTables only — zero shared BufferLoad
                # inside ptx_cp_async so MergeSharedMemoryAllocations is exact).
                if can_pipe:
                    pipe_base_v = meta_sh[16]
                    pipe_iters_v = meta_sh[18]
                    has_pipe_v = meta_sh[19]
                    for _hp in T.serial(has_pipe_v):
                        for k_iter in T.Pipelined(pipe_iters_v, num_stages=pipe_stages):
                            if sub_per_pool == 1:
                                sel_p = T.Cast("int32", Selected[qx, pipe_base_v + k_iter])
                                if POOLS_PER_PAGE == 1:
                                    p_sub_p = T.Cast("int32", BlockTables[seq_idx_v, sel_p])
                                else:
                                    p_sub_p = T.Cast(
                                        "int32", BlockTables[seq_idx_v, sel_p // POOLS_PER_PAGE]
                                    ) * POOLS_PER_PAGE + (sel_p % POOLS_PER_PAGE)
                            else:
                                blk_p = pipe_base_v + k_iter
                                sel_p = T.Cast("int32", Selected[qx, blk_p // sub_per_pool])
                                p_sub_p = (
                                    T.Cast("int32", BlockTables[seq_idx_v, sel_p // POOLS_PER_PAGE]) * POOLS_PER_PAGE
                                    + (sel_p % POOLS_PER_PAGE)
                                ) * sub_per_pool + (blk_p % sub_per_pool)
                            if use_int64_cache_idx:
                                p_sub_64 = T.Cast("int64", p_sub_p)
                                for j, d in T.Parallel(BK, DN):
                                    K_nope_sh[j, d] = Cache[p_sub_64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BK, DPE):
                                        K_pe_sh[j, d] = Cache[p_sub_64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_p, :, 0:DN], K_nope_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_p, :, DNP : DNP + DPE], K_pe_sh, disable_tma=True)

                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                            if use_softcap:
                                for i, j in T.Parallel(BH, BK):
                                    s_cap = S_local[i, j] * scale_inv_softcap
                                    z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                    sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                    S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                            else:
                                for i, j in T.Parallel(BH, BK):
                                    S_local[i, j] = S_local[i, j] * scale_log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                m_old = m_run[i]
                                m_new = T.max(m_old, row_max[i])
                                m_run[i] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[i] = shift_v
                                alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for i, j in T.Parallel(BH, BK):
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

                # Step 2: Chunked T.serial remainder (0 iterations on full contiguous splits).
                num_chunks = meta_sh[23]
                for c_idx in T.serial(num_chunks):
                    chunk_base_v = meta_sh[21] + c_idx * CHUNK_ITEMS
                    chunk_len_v = T.min(CHUNK_ITEMS, meta_sh[9] - chunk_base_v)

                    for idx in T.serial(chunk_resolve_iters):
                        k = idx * threads + tid
                        if k < chunk_len_v:
                            blk_v = chunk_base_v + k
                            pool_slot_v = blk_v // sub_per_pool
                            sub_idx_v = blk_v - pool_slot_v * sub_per_pool
                            slot_ok_v = T.if_then_else(pool_slot_v < W, 1, 0)
                            safe_slot_v = T.if_then_else(slot_ok_v != 0, pool_slot_v, 0)
                            sel_pool_v = T.if_then_else(
                                slot_ok_v != 0,
                                T.Cast("int32", Selected[qx, safe_slot_v]),
                                -1,
                            )
                            pool_ok_v = T.if_then_else(
                                (slot_ok_v != 0)
                                & (sel_pool_v >= meta_sh[7])
                                & (sel_pool_v <= meta_sh[6])
                                & (sel_pool_v < MAX_LOGICAL_POOLS),
                                1,
                                0,
                            )
                            safe_pool_v = T.if_then_else(pool_ok_v != 0, sel_pool_v, 0)
                            tile_tok_start_v = safe_pool_v * CS + sub_idx_v * BK
                            range_ok_v = T.if_then_else(
                                (pool_ok_v != 0)
                                & (tile_tok_start_v < meta_sh[2])
                                & (tile_tok_start_v + BK > meta_sh[1]),
                                1,
                                0,
                            )
                            logical_page_v = safe_pool_v // POOLS_PER_PAGE
                            pool_in_page_v = safe_pool_v - logical_page_v * POOLS_PER_PAGE
                            p_phys_v = T.if_then_else(
                                range_ok_v != 0,
                                T.Cast("int32", BlockTables[seq_idx_v, logical_page_v]),
                                -1,
                            )
                            p_sub_v = (p_phys_v * POOLS_PER_PAGE + pool_in_page_v) * sub_per_pool + sub_idx_v
                            phys_ok_v = T.if_then_else(
                                (range_ok_v != 0) & (p_phys_v >= 0) & (p_sub_v >= 0) & (p_sub_v < CACHE_PAGES),
                                1,
                                0,
                            )
                            is_part_v = T.if_then_else(
                                (phys_ok_v != 0)
                                & ((tile_tok_start_v < meta_sh[1]) | (tile_tok_start_v + BK > meta_sh[2])),
                                1,
                                0,
                            )
                            SubIdx_sh[k] = T.if_then_else(phys_ok_v != 0, p_sub_v, -1)
                            SubTok_sh[k] = T.if_then_else(
                                is_part_v != 0,
                                -(tile_tok_start_v + 1),
                                tile_tok_start_v,
                            )
                    T.sync_threads()

                    if tid == 0:
                        n_full_v = 0
                        n_part_v = 0
                        for k in T.serial(chunk_len_v):
                            rs_v = SubIdx_sh[k]
                            if rs_v >= 0:
                                rt_v = SubTok_sh[k]
                                if rt_v >= 0:
                                    FullSub_sh[n_full_v] = rs_v
                                    n_full_v = n_full_v + 1
                                else:
                                    SubIdx_sh[CHUNK_ITEMS + n_part_v] = rs_v
                                    SubTok_sh[CHUNK_ITEMS + n_part_v] = -rt_v - 1
                                    n_part_v = n_part_v + 1
                        meta_sh[20] = n_full_v
                        meta_sh[17] = n_part_v
                    T.sync_threads()

                    rem_full_v = meta_sh[20]
                    for rf_iter in T.serial(rem_full_v):
                        p_sub_v = FullSub_sh[rf_iter]
                        if can_pipe:
                            if use_int64_cache_idx:
                                p_sub_r64 = T.Cast("int64", p_sub_v)
                                for j, d in T.Parallel(BK, DN):
                                    K_nope_rem_sh[j, d] = Cache[p_sub_r64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BK, DPE):
                                        K_pe_rem_sh[j, d] = Cache[p_sub_r64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_v, :, 0:DN], K_nope_rem_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_v, :, DNP : DNP + DPE], K_pe_rem_sh, disable_tma=True)
                        else:
                            if use_int64_cache_idx:
                                p_sub_r64 = T.Cast("int64", p_sub_v)
                                for j, d in T.Parallel(BK, DN):
                                    K_nope_sh[j, d] = Cache[p_sub_r64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BK, DPE):
                                        K_pe_sh[j, d] = Cache[p_sub_r64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_v, :, 0:DN], K_nope_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_v, :, DNP : DNP + DPE], K_pe_sh, disable_tma=True)
                        T.sync_threads()

                        if can_pipe:
                            T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)
                        else:
                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BK):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                        else:
                            for i, j in T.Parallel(BH, BK):
                                S_local[i, j] = S_local[i, j] * scale_log2e

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BK):
                            p_val = T.exp2(S_local[i, j] - shift[i])
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BH, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        if can_pipe:
                            T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        else:
                            T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()

                    n_part_v = meta_sh[17]
                    for rp_iter in T.serial(n_part_v):
                        p_sub_v = SubIdx_sh[CHUNK_ITEMS + rp_iter]
                        tok_base_v = SubTok_sh[CHUNK_ITEMS + rp_iter]
                        for idx in T.serial(slot_iters):
                            j = idx * threads + tid
                            if j < BK:
                                TokValid_sh[j] = T.if_then_else(
                                    (tok_base_v + j >= meta_sh[1]) & (tok_base_v + j < meta_sh[2]),
                                    1,
                                    0,
                                )
                        if can_pipe:
                            if use_int64_cache_idx:
                                p_sub_p64 = T.Cast("int64", p_sub_v)
                                for j, d in T.Parallel(BK, DN):
                                    K_nope_rem_sh[j, d] = Cache[p_sub_p64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BK, DPE):
                                        K_pe_rem_sh[j, d] = Cache[p_sub_p64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_v, :, 0:DN], K_nope_rem_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_v, :, DNP : DNP + DPE], K_pe_rem_sh, disable_tma=True)
                        else:
                            if use_int64_cache_idx:
                                p_sub_p64 = T.Cast("int64", p_sub_v)
                                for j, d in T.Parallel(BK, DN):
                                    K_nope_sh[j, d] = Cache[p_sub_p64, j, d]
                                if has_pe:
                                    for j, d in T.Parallel(BK, DPE):
                                        K_pe_sh[j, d] = Cache[p_sub_p64, j, DNP + d]
                            else:
                                T.copy(Cache[p_sub_v, :, 0:DN], K_nope_sh, disable_tma=True)
                                if has_pe:
                                    T.copy(Cache[p_sub_v, :, DNP : DNP + DPE], K_pe_sh, disable_tma=True)
                        T.sync_threads()
                        # Zero masked rows on partial boundary tiles so 0 * NaN can never poison MMA
                        # (scalar T.serial avoids SM100 float16 T.Parallel zero-broadcast bug).
                        for j in T.serial(BK):
                            if TokValid_sh[j] == 0:
                                for idx in T.serial(T.ceildiv(DN, threads)):
                                    d = idx * threads + tid
                                    if d < DN:
                                        if can_pipe:
                                            K_nope_rem_sh[j, d] = T.Cast(ts, 0.0)
                                        else:
                                            K_nope_sh[j, d] = T.Cast(ts, 0.0)
                                if has_pe:
                                    for idx in T.serial(T.ceildiv(DPE, threads)):
                                        d = idx * threads + tid
                                        if d < DPE:
                                            if can_pipe:
                                                K_pe_rem_sh[j, d] = T.Cast(ts, 0.0)
                                            else:
                                                K_pe_sh[j, d] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        if can_pipe:
                            T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)
                        else:
                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BK):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)
                        else:
                            for i, j in T.Parallel(BH, BK):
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
                        for i, j in T.Parallel(BH, BK):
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
                        if can_pipe:
                            T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        else:
                            T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()
            elif two_pools_per_step:
                # Step 0: Single parallel full-split first_bad scan across all threads.
                # Executes the entire leading contiguous full CS=16 pool-pair prefix in
                # ONE unbroken 2-/3-stage T.Pipelined cp.async loop (all 64 pairs / 2048
                # tokens in one shot for GLM-5.3-Flash!).
                for _scan in T.serial(has_work):
                    sp_item_start_v = meta_sh[8]
                    sp_items_v = meta_sh[10]
                    my_bad_v = sp_items_v
                    if can_pipe:
                        scan_iters_v = (sp_items_v + threads - 1) // threads
                        for s_iter in T.serial(scan_iters_v):
                            k_scan_v = s_iter * threads + tid
                            if (k_scan_v < sp_items_v) & (my_bad_v == sp_items_v):
                                pool_slot_v = sp_item_start_v + k_scan_v
                                slot_ok_v = T.if_then_else(pool_slot_v < W, 1, 0)
                                safe_slot_v = T.if_then_else(slot_ok_v != 0, pool_slot_v, 0)
                                sel_pool_v = T.if_then_else(
                                    slot_ok_v != 0,
                                    T.Cast("int32", Selected[qx, safe_slot_v]),
                                    -1,
                                )
                                pool_ok_v = T.if_then_else(
                                    (slot_ok_v != 0)
                                    & (sel_pool_v >= meta_sh[7])
                                    & (sel_pool_v <= meta_sh[6])
                                    & (sel_pool_v < MAX_LOGICAL_POOLS),
                                    1,
                                    0,
                                )
                                safe_pool_v = T.if_then_else(pool_ok_v != 0, sel_pool_v, 0)
                                tile_tok_start_v = safe_pool_v * CS
                                range_ok_v = T.if_then_else(
                                    (pool_ok_v != 0)
                                    & (tile_tok_start_v >= meta_sh[1])
                                    & (tile_tok_start_v + CS <= meta_sh[2]),
                                    1,
                                    0,
                                )
                                logical_page_v = safe_pool_v // POOLS_PER_PAGE
                                p_phys_v = T.if_then_else(
                                    range_ok_v != 0,
                                    T.Cast("int32", BlockTables[seq_idx_v, logical_page_v]),
                                    -1,
                                )
                                phys_ok_v = T.if_then_else(
                                    (range_ok_v != 0) & (p_phys_v >= 0) & (p_phys_v < CACHE_PAGES),
                                    1,
                                    0,
                                )
                                if phys_ok_v == 0:
                                    my_bad_v = k_scan_v
                        PoolPage_sh[tid] = my_bad_v
                        T.sync_threads()

                    if tid == 0:
                        if can_pipe:
                            first_bad_v = sp_items_v
                            n_check_v = T.min(sp_items_v, threads)
                            for t_i in T.serial(n_check_v):
                                first_bad_v = T.min(first_bad_v, PoolPage_sh[t_i])
                            n_pairs_v = first_bad_v // 2
                            pipe_iters_v = T.if_then_else(n_pairs_v >= pipe_stages, n_pairs_v, 0)
                            has_pipe_v = T.if_then_else(n_pairs_v >= pipe_stages, 1, 0)
                        else:
                            pipe_iters_v = 0
                            has_pipe_v = 0
                        rem_item_start_v = sp_item_start_v + pipe_iters_v * 2
                        rem_items_v = T.max(0, meta_sh[9] - rem_item_start_v)
                        meta_sh[16] = sp_item_start_v
                        meta_sh[18] = pipe_iters_v
                        meta_sh[19] = has_pipe_v
                        meta_sh[21] = rem_item_start_v
                        meta_sh[23] = T.if_then_else(
                            rem_items_v > 0,
                            (rem_items_v + CHUNK_ITEMS - 1) // CHUNK_ITEMS,
                            0,
                        )
                    T.sync_threads()

                # Step 1: Hot unbroken 2-/3-stage T.Pipelined cp.async loop over leading full
                # CS=16 pool pairs (indexes global Selected/BlockTables only — zero shared
                # BufferLoad inside ptx_cp_async so MergeSharedMemoryAllocations is exact).
                if can_pipe:
                    pipe_base_v = meta_sh[16]
                    pipe_iters_v = meta_sh[18]
                    has_pipe_v = meta_sh[19]
                    for _hp in T.serial(has_pipe_v):
                        for p_idx in T.Pipelined(pipe_iters_v, num_stages=pipe_stages):
                            for j, d in T.Parallel(BK, DN):
                                sel_p = T.Cast("int32", Selected[qx, pipe_base_v + p_idx * 2 + (j // CS)])
                                phys_p = T.Cast("int32", BlockTables[seq_idx_v, sel_p // POOLS_PER_PAGE])
                                off_p = (sel_p % POOLS_PER_PAGE) * CS + (j % CS)
                                if use_int64_cache_idx:
                                    K_nope_sh[j, d] = Cache[T.Cast("int64", phys_p), off_p, d]
                                else:
                                    K_nope_sh[j, d] = Cache[phys_p, off_p, d]
                            if has_pe:
                                for j, d in T.Parallel(BK, DPE):
                                    sel_p = T.Cast("int32", Selected[qx, pipe_base_v + p_idx * 2 + (j // CS)])
                                    phys_p = T.Cast("int32", BlockTables[seq_idx_v, sel_p // POOLS_PER_PAGE])
                                    off_p = (sel_p % POOLS_PER_PAGE) * CS + (j % CS)
                                    if use_int64_cache_idx:
                                        K_pe_sh[j, d] = Cache[T.Cast("int64", phys_p), off_p, DNP + d]
                                    else:
                                        K_pe_sh[j, d] = Cache[phys_p, off_p, DNP + d]

                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                            if use_softcap:
                                for i, j in T.Parallel(BH, BK):
                                    s_cap = S_local[i, j] * scale_inv_softcap
                                    z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                    sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                    S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                            else:
                                for i, j in T.Parallel(BH, BK):
                                    S_local[i, j] = S_local[i, j] * scale_log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                m_old = m_run[i]
                                m_new = T.max(m_old, row_max[i])
                                m_run[i] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[i] = shift_v
                                alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for i, j in T.Parallel(BH, BK):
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

                # Step 2: Chunked T.serial remainder (0 iterations on full contiguous splits).
                num_chunks = meta_sh[23]
                for c_idx in T.serial(num_chunks):
                    chunk_base_v = meta_sh[21] + c_idx * CHUNK_ITEMS
                    chunk_len_v = T.min(CHUNK_ITEMS, meta_sh[9] - chunk_base_v)

                    for idx in T.serial(chunk_resolve_iters):
                        k = idx * threads + tid
                        if k < chunk_len_v:
                            pool_slot_v = chunk_base_v + k
                            slot_ok_v = T.if_then_else(pool_slot_v < W, 1, 0)
                            safe_slot_v = T.if_then_else(slot_ok_v != 0, pool_slot_v, 0)
                            sel_pool_v = T.if_then_else(
                                slot_ok_v != 0,
                                T.Cast("int32", Selected[qx, safe_slot_v]),
                                -1,
                            )
                            pool_ok_v = T.if_then_else(
                                (slot_ok_v != 0)
                                & (sel_pool_v >= meta_sh[7])
                                & (sel_pool_v <= meta_sh[6])
                                & (sel_pool_v < MAX_LOGICAL_POOLS),
                                1,
                                0,
                            )
                            safe_pool_v = T.if_then_else(pool_ok_v != 0, sel_pool_v, 0)
                            tile_tok_start_v = safe_pool_v * CS
                            range_ok_v = T.if_then_else(
                                (pool_ok_v != 0)
                                & (tile_tok_start_v < meta_sh[2])
                                & (tile_tok_start_v + CS > meta_sh[1]),
                                1,
                                0,
                            )
                            logical_page_v = safe_pool_v // POOLS_PER_PAGE
                            pool_in_page_v = safe_pool_v - logical_page_v * POOLS_PER_PAGE
                            p_phys_v = T.if_then_else(
                                range_ok_v != 0,
                                T.Cast("int32", BlockTables[seq_idx_v, logical_page_v]),
                                -1,
                            )
                            phys_ok_v = T.if_then_else(
                                (range_ok_v != 0) & (p_phys_v >= 0) & (p_phys_v < CACHE_PAGES),
                                1,
                                0,
                            )
                            is_part_v = T.if_then_else(
                                (phys_ok_v != 0)
                                & ((tile_tok_start_v < meta_sh[1]) | (tile_tok_start_v + CS > meta_sh[2])),
                                1,
                                0,
                            )
                            PoolPage_sh[k] = T.if_then_else(phys_ok_v != 0, p_phys_v, -1)
                            PoolOff_sh[k] = T.if_then_else(
                                is_part_v != 0,
                                -(pool_in_page_v * CS + 1),
                                pool_in_page_v * CS,
                            )
                            PoolTok_sh[k] = tile_tok_start_v
                    T.sync_threads()

                    if tid == 0:
                        n_full_v = 0
                        n_part_v = 0
                        for k in T.serial(chunk_len_v):
                            rp_v = PoolPage_sh[k]
                            if rp_v >= 0:
                                ro_v = PoolOff_sh[k]
                                rt_v = PoolTok_sh[k]
                                if ro_v >= 0:
                                    FullPage_sh[n_full_v] = rp_v
                                    FullOff_sh[n_full_v] = ro_v
                                    n_full_v = n_full_v + 1
                                else:
                                    PoolPage_sh[CHUNK_ITEMS + n_part_v] = rp_v
                                    PoolOff_sh[CHUNK_ITEMS + n_part_v] = -ro_v - 1
                                    PoolTok_sh[CHUNK_ITEMS + n_part_v] = rt_v
                                    n_part_v = n_part_v + 1
                        n_pairs_v = n_full_v // 2
                        has_odd_v = n_full_v - n_pairs_v * 2
                        if has_odd_v != 0:
                            PoolPage_sh[CHUNK_ITEMS + n_part_v] = FullPage_sh[n_full_v - 1]
                            PoolOff_sh[CHUNK_ITEMS + n_part_v] = FullOff_sh[n_full_v - 1]
                            PoolTok_sh[CHUNK_ITEMS + n_part_v] = meta_sh[1]
                            n_part_v = n_part_v + 1
                        meta_sh[20] = n_pairs_v
                        meta_sh[22] = n_part_v
                    T.sync_threads()

                    rem_full_v = meta_sh[20]
                    for rf_iter in T.serial(rem_full_v):
                        r_pair_v = rf_iter
                        for j, d in T.Parallel(BK, DN):
                            pool_k = r_pair_v * 2 + (j // CS)
                            off = FullOff_sh[pool_k] + (j % CS)
                            if can_pipe:
                                if use_int64_cache_idx:
                                    K_nope_rem_sh[j, d] = Cache[T.Cast("int64", FullPage_sh[pool_k]), off, d]
                                else:
                                    K_nope_rem_sh[j, d] = Cache[FullPage_sh[pool_k], off, d]
                            else:
                                if use_int64_cache_idx:
                                    K_nope_sh[j, d] = Cache[T.Cast("int64", FullPage_sh[pool_k]), off, d]
                                else:
                                    K_nope_sh[j, d] = Cache[FullPage_sh[pool_k], off, d]
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
                                pool_k = r_pair_v * 2 + (j // CS)
                                off = FullOff_sh[pool_k] + (j % CS)
                                if can_pipe:
                                    if use_int64_cache_idx:
                                        K_pe_rem_sh[j, d] = Cache[T.Cast("int64", FullPage_sh[pool_k]), off, DNP + d]
                                    else:
                                        K_pe_rem_sh[j, d] = Cache[FullPage_sh[pool_k], off, DNP + d]
                                else:
                                    if use_int64_cache_idx:
                                        K_pe_sh[j, d] = Cache[T.Cast("int64", FullPage_sh[pool_k]), off, DNP + d]
                                    else:
                                        K_pe_sh[j, d] = Cache[FullPage_sh[pool_k], off, DNP + d]
                        T.sync_threads()

                        if can_pipe:
                            T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)
                        else:
                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BK):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                        else:
                            for i, j in T.Parallel(BH, BK):
                                S_local[i, j] = S_local[i, j] * scale_log2e

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BK):
                            p_val = T.exp2(S_local[i, j] - shift[i])
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_run[i] = l_run[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BH, DN):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]
                        T.sync_threads()
                        if can_pipe:
                            T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        else:
                            T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()

                    n_tail_v = meta_sh[22]
                    for rt_iter in T.serial(n_tail_v):
                        tp_page_v = PoolPage_sh[CHUNK_ITEMS + rt_iter]
                        tp_off_v = PoolOff_sh[CHUNK_ITEMS + rt_iter]
                        tp_tok_v = PoolTok_sh[CHUNK_ITEMS + rt_iter]
                        for j, d in T.Parallel(BK, DN):
                            ok = (j < CS) & (tp_tok_v + j >= meta_sh[1]) & (tp_tok_v + j < meta_sh[2])
                            off = tp_off_v + T.if_then_else(j < CS, j, 0)
                            if can_pipe:
                                if use_int64_cache_idx:
                                    K_nope_rem_sh[j, d] = T.if_then_else(
                                        ok, Cache[T.Cast("int64", tp_page_v), off, d], T.Cast(ts, 0.0)
                                    )
                                else:
                                    K_nope_rem_sh[j, d] = T.if_then_else(ok, Cache[tp_page_v, off, d], T.Cast(ts, 0.0))
                            else:
                                if use_int64_cache_idx:
                                    K_nope_sh[j, d] = T.if_then_else(
                                        ok, Cache[T.Cast("int64", tp_page_v), off, d], T.Cast(ts, 0.0)
                                    )
                                else:
                                    K_nope_sh[j, d] = T.if_then_else(ok, Cache[tp_page_v, off, d], T.Cast(ts, 0.0))
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
                                ok = (j < CS) & (tp_tok_v + j >= meta_sh[1]) & (tp_tok_v + j < meta_sh[2])
                                off = tp_off_v + T.if_then_else(j < CS, j, 0)
                                if can_pipe:
                                    if use_int64_cache_idx:
                                        K_pe_rem_sh[j, d] = T.if_then_else(
                                            ok, Cache[T.Cast("int64", tp_page_v), off, DNP + d], T.Cast(ts, 0.0)
                                        )
                                    else:
                                        K_pe_rem_sh[j, d] = T.if_then_else(
                                            ok, Cache[tp_page_v, off, DNP + d], T.Cast(ts, 0.0)
                                        )
                                else:
                                    if use_int64_cache_idx:
                                        K_pe_sh[j, d] = T.if_then_else(
                                            ok, Cache[T.Cast("int64", tp_page_v), off, DNP + d], T.Cast(ts, 0.0)
                                        )
                                    else:
                                        K_pe_sh[j, d] = T.if_then_else(
                                            ok, Cache[tp_page_v, off, DNP + d], T.Cast(ts, 0.0)
                                        )
                        T.sync_threads()

                        if can_pipe:
                            T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)
                        else:
                            T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                            if has_pe:
                                T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BK):
                                ok_j = (j < CS) & (tp_tok_v + j >= meta_sh[1]) & (tp_tok_v + j < meta_sh[2])
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(ok_j, s_log2, neg_inf)
                        else:
                            for i, j in T.Parallel(BH, BK):
                                ok_j = (j < CS) & (tp_tok_v + j >= meta_sh[1]) & (tp_tok_v + j < meta_sh[2])
                                s_log2 = S_local[i, j] * scale_log2e
                                S_local[i, j] = T.if_then_else(ok_j, s_log2, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BK):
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
                        if can_pipe:
                            T.gemm(P_sh, K_nope_rem_sh, O_acc)
                        else:
                            T.gemm(P_sh, K_nope_sh, O_acc)
                        T.sync_threads()
            else:
                n_iters = meta_sh[11]
                for step in T.serial(n_iters):
                    blk_g = meta_sh[4] + step
                    for idx in T.serial(slot_iters):
                        j = idx * threads + tid
                        if j < BK:
                            if steps_per_pool > 1:
                                TokPage_sh[j] = blk_g // steps_per_pool
                                TokOff_sh[j] = (blk_g - TokPage_sh[j] * steps_per_pool) * BK + j
                            else:
                                TokPage_sh[j] = blk_g
                                TokOff_sh[j] = j

                            TokValid_sh[j] = T.if_then_else(TokPage_sh[j] < W, 1, 0)
                            TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                            TokPage_sh[j] = T.if_then_else(
                                TokValid_sh[j] != 0,
                                T.Cast("int32", Selected[qx, TokPage_sh[j]]),
                                -1,
                            )
                            TokValid_sh[j] = T.if_then_else(
                                (TokValid_sh[j] != 0)
                                & (TokPage_sh[j] >= meta_sh[7])
                                & (TokPage_sh[j] <= meta_sh[6])
                                & (TokPage_sh[j] < MAX_LOGICAL_POOLS),
                                1,
                                0,
                            )
                            TokPage_sh[j] = T.if_then_else(TokValid_sh[j] != 0, TokPage_sh[j], 0)
                            TokValid_sh[j] = T.if_then_else(
                                (TokValid_sh[j] != 0)
                                & (TokPage_sh[j] * CS + TokOff_sh[j] >= meta_sh[1])
                                & (TokPage_sh[j] * CS + TokOff_sh[j] < meta_sh[2]),
                                1,
                                0,
                            )
                            if POOLS_PER_PAGE > 1:
                                TokOff_sh[j] = (TokPage_sh[j] % POOLS_PER_PAGE) * CS + TokOff_sh[j]
                                TokPage_sh[j] = TokPage_sh[j] // POOLS_PER_PAGE
                            TokPage_sh[j] = T.if_then_else(
                                TokValid_sh[j] != 0,
                                T.Cast("int32", BlockTables[seq_idx_v, TokPage_sh[j]]),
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
                        meta_sh[32] = 0
                        for k in T.serial(BK):
                            meta_sh[32] = T.max(meta_sh[32], TokValid_sh[k])
                    T.sync_threads()

                    tile_live = meta_sh[32]
                    for _run in T.serial(tile_live):
                        for j, d in T.Parallel(BK, DN):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_64 = T.Cast("int64", TokPage_sh[j])
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_64, off, d], T.Cast(ts, 0.0))
                            else:
                                p_32 = TokPage_sh[j]
                                K_nope_sh[j, d] = T.if_then_else(ok, Cache[p_32, off, d], T.Cast(ts, 0.0))
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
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
                            for i, j in T.Parallel(BH, BK):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                                S_local[i, j] = T.if_then_else(TokValid_sh[j] != 0, s_log2, neg_inf)
                        else:
                            for i, j in T.Parallel(BH, BK):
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
                        for i, j in T.Parallel(BH, BK):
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

    return sparse_pooled_mla_fwd


def make_sparse_token_mla_prim_func(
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
    width: int,
    chunk_size: int,
    block_h: int,
    block_k: int,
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
    """Build the token-level (``chunk_size == 1``) and general chunked sparse MLA ``@T.prim_func``.

    Targets DeepSeek V3.2 / V4 / V4.1 and GLM-5 token-level sparse MLA
    (``chunk_size == 1, width <= 2048+``) as well as arbitrary ``chunk_size !=
    page_size`` shapes. Runs one parallel full-split ``first_bad`` scan across
    all CTA threads, executes all leading contiguous valid ``BK``-token tiles in
    **one unbroken** 2-/3-stage ``T.Pipelined`` loop (zero per-chunk pipeline
    drains, zero ``T.alloc_shared`` inside ``ptx_cp_async``, auto-swizzled
    ``[stages, BK, D]`` SMEM, 1 barrier per tile), and falls back to compacted
    ``T.serial`` chunks (``CHUNK_TOKS=128``, 3 KiB total aux SMEM) only for
    trailing/scattered invalid slots.
    """
    from tilelang.layout import make_swizzled_layout

    _ = max_num_seqs
    ts = _dtype_str(dtype)
    eb = 4 if ts == "float32" else 2
    accum = "float32"
    HQ, PS, CD = int(num_q_heads), int(page_size), int(cache_dim)
    PPS, DN, DPE, DNP = int(pages_per_seq), int(nope_dim), int(pe_dim), int(nope_dim_padded)
    W, CHUNK, BH, BK = int(width), int(chunk_size), int(block_h), int(block_k)
    is_splitk = int(num_splits) > 1
    TQ = tilelang_dynamic("TQ", "int32")
    NP = tilelang_dynamic("NP", "int32")
    NS = tilelang_dynamic("NS", "int32")
    SPLITS = tilelang_dynamic("SPLITS", "int32") if is_splitk else 1
    num_head_groups = (HQ + BH - 1) // BH
    heads_aligned = (HQ % BH) == 0
    has_pe = DPE > 0
    QPE_BUF = DPE if has_pe else 1
    use_swizzle_q_nope = heads_aligned and _can_swizzle_2d(BH, DN, ts)
    use_swizzle_q_pe = has_pe and heads_aligned and _can_swizzle_2d(BH, DPE, ts)
    use_swizzle_p = _can_swizzle_2d(BH, BK, ts)
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else num_head_groups
    grid_y = num_head_groups if swap_grid else TQ
    use_int64_cache_idx = (int(num_pages) * PS * CD) >= (1 << 30)

    kv_tiles_aligned = (
        ((BK * DN * eb) >= 1024)
        and (((BK * DN * eb) % 1024) == 0)
        and ((not has_pe) or (((BK * DPE * eb) >= 1024) and (((BK * DPE * eb) % 1024) == 0)))
    )
    can_pipe = kv_tiles_aligned and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1

    total_rows = W * CHUNK
    total_blocks = (total_rows + BK - 1) // BK
    # Compacted remainder uses CHUNK_TOKS = 128 packed into lower/upper halves
    # of two 256-int32 SMEM arrays (3 KiB total aux SMEM -> 3-stage T.Pipelined
    # + K_rem fits within 223 KiB <= 227 KiB on B300 for DN=512, DPE=64).
    CHUNK_TOKS = 128
    chunk_resolve_iters = (CHUNK_TOKS + threads - 1) // threads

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
    token_mode = CHUNK == 1

    @T.prim_func
    def sparse_token_mla_fwd(
        QNope: T.Tensor((TQ, HQ, DN), ts),
        QPe: T.Tensor((TQ, HQ, QPE_BUF), ts),
        Cache: T.Tensor((NP, PS, CD), ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        SeqIdx: T.Tensor((TQ,), "int32"),
        QPos: T.Tensor((TQ,), "int32"),
        TokenKVLen: T.Tensor((TQ,), "int32"),
        TokenValid: T.Tensor((TQ,), "int32"),
        Selected: T.Tensor((TQ, W), "int32"),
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

            # Allocate 2D SMEM tiles first (strict 1024-byte alignment on SM100).
            Q_nope_sh = T.alloc_shared((BH, DN), ts)
            if has_pe:
                Q_pe_sh = T.alloc_shared((BH, DPE), ts)
            K_nope_sh = T.alloc_shared((BK, DN), ts)
            if has_pe:
                K_pe_sh = T.alloc_shared((BK, DPE), ts)
            if can_pipe:
                K_nope_rem_sh = T.alloc_shared((BK, DN), ts)
                if has_pe:
                    K_pe_rem_sh = T.alloc_shared((BK, DPE), ts)
            P_sh = T.alloc_shared((BH, BK), ts)

            # Auxiliary 1D SMEM buffers (exact 1024-byte multiples; 3 KiB total).
            # meta_sh:
            #   0: seq_idx, 1: kv_begin, 2: kv_limit, 3: active_tok,
            #   5: has_work, 6: max_chunk,
            #   7: split_row_start, 8: split_row_end, 9: split_rows,
            #   16: pipe_base, 17: pipe_tiles, 18: has_pipe,
            #   19: rem_n_valid, 20: rem_tiles, 21: rem_row_start, 22: num_rem_chunks
            # PageTmp_sh[256]: Step 0 per-thread first_bad; rem [0..127] raw / [128..255] compacted.
            # OffTmp_sh[256]:  rem [0..127] raw / [128..255] compacted offsets.
            meta_sh = T.alloc_shared((256,), "int32")
            PageTmp_sh = T.alloc_shared((256,), "int32")
            OffTmp_sh = T.alloc_shared((256,), "int32")

            # Explicit T.alloc_var registers (zero nested LetStmt chains in T.serial).
            seq_idx_v = T.alloc_var("int32")
            has_work = T.alloc_var("int32")
            num_chunks = T.alloc_var("int32")
            base_blks_v = T.alloc_var("int32")
            rem_blks_v = T.alloc_var("int32")
            sp_start_blk_v = T.alloc_var("int32")
            sp_blks_v = T.alloc_var("int32")
            sp_row_start_v = T.alloc_var("int32")
            sp_row_end_v = T.alloc_var("int32")
            sp_rows_v = T.alloc_var("int32")
            my_bad_v = T.alloc_var("int32")
            scan_iters_v = T.alloc_var("int32")
            k_scan_v = T.alloc_var("int32")
            first_bad_v = T.alloc_var("int32")
            n_check_v = T.alloc_var("int32")
            rem_row_start_v = T.alloc_var("int32")
            rem_rows_v = T.alloc_var("int32")
            chunk_base_v = T.alloc_var("int32")
            chunk_len_v = T.alloc_var("int32")
            slot_v = T.alloc_var("int32")
            tok_id_v = T.alloc_var("int32")
            in_range_v = T.alloc_var("int32")
            lp_v = T.alloc_var("int32")
            off_v = T.alloc_var("int32")
            lp_ok_v = T.alloc_var("int32")
            safe_lp_v = T.alloc_var("int32")
            phys_v = T.alloc_var("int32")
            phys_ok_v = T.alloc_var("int32")
            if not token_mode:
                c_slot_v = T.alloc_var("int32")
                in_c_v = T.alloc_var("int32")
                c_ok_v = T.alloc_var("int32")
                safe_c_v = T.alloc_var("int32")
                sel_c_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            rp_v = T.alloc_var("int32")
            n_full_v = T.alloc_var("int32")
            pipe_base_v = T.alloc_var("int32")
            pipe_tiles_v = T.alloc_var("int32")
            has_pipe_v = T.alloc_var("int32")
            rem_tiles_v = T.alloc_var("int32")
            n_valid_v = T.alloc_var("int32")
            r_base_v = T.alloc_var("int32")
            r_count_v = T.alloc_var("int32")
            r_full_v = T.alloc_var("int32")
            r_part_v = T.alloc_var("int32")

            S_local = T.alloc_fragment((BH, BK), accum)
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
            if use_swizzle_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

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
                meta_sh[3] = T.if_then_else((meta_sh[5] != 0) & (meta_sh[2] > meta_sh[1]), 1, 0)
                meta_sh[6] = T.if_then_else(meta_sh[3] != 0, (meta_sh[2] - 1) // CHUNK, -1)

                # Contiguous balanced Split-K partitioning for coalesced Selected & page locality.
                base_blks_v = total_blocks // SPLITS
                rem_blks_v = total_blocks - base_blks_v * SPLITS
                sp_start_blk_v = sp * base_blks_v + T.min(sp, rem_blks_v)
                sp_blks_v = T.if_then_else(
                    meta_sh[3] != 0,
                    base_blks_v + T.if_then_else(sp < rem_blks_v, 1, 0),
                    0,
                )
                sp_row_start_v = sp_start_blk_v * BK
                sp_row_end_v = T.min((sp_start_blk_v + sp_blks_v) * BK, total_rows)
                sp_rows_v = T.max(0, sp_row_end_v - sp_row_start_v)
                meta_sh[7] = sp_row_start_v
                meta_sh[8] = sp_row_end_v
                meta_sh[9] = sp_rows_v
                meta_sh[5] = T.if_then_else(sp_rows_v > 0, 1, 0)
                meta_sh[16] = sp_row_start_v
                meta_sh[17] = 0
                meta_sh[18] = 0
                meta_sh[21] = sp_row_start_v
                meta_sh[22] = 0
            T.sync_threads()

            T.fill(m_run, neg_inf)
            T.clear(l_run)
            T.clear(O_acc)

            seq_idx_v = meta_sh[0]
            has_work = meta_sh[5]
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

            # Step 0: Single parallel full-split first_bad scan across all threads.
            # Executes ALL leading contiguous valid BK-tiles in ONE unbroken 2-/3-stage
            # T.Pipelined cp.async loop (zero per-chunk pipeline drains, zero compaction
            # copy on 99.9% of queries).
            for _scan in T.serial(has_work):
                sp_row_start_v = meta_sh[7]
                sp_rows_v = meta_sh[9]
                my_bad_v = sp_rows_v
                if can_pipe:
                    scan_iters_v = (sp_rows_v + threads - 1) // threads
                    for s_iter in T.serial(scan_iters_v):
                        k_scan_v = s_iter * threads + tid
                        if (k_scan_v < sp_rows_v) & (my_bad_v == sp_rows_v):
                            slot_v = sp_row_start_v + k_scan_v
                            if token_mode:
                                tok_id_v = T.if_then_else(
                                    slot_v < W,
                                    T.Cast("int32", Selected[qx, T.min(slot_v, W - 1)]),
                                    -1,
                                )
                                in_range_v = T.if_then_else(
                                    (slot_v < W) & (tok_id_v >= meta_sh[1]) & (tok_id_v < meta_sh[2]),
                                    1,
                                    0,
                                )
                            else:
                                c_slot_v = slot_v // CHUNK
                                in_c_v = slot_v - c_slot_v * CHUNK
                                c_ok_v = T.if_then_else(c_slot_v < W, 1, 0)
                                safe_c_v = T.if_then_else(c_ok_v != 0, c_slot_v, 0)
                                sel_c_v = T.if_then_else(
                                    c_ok_v != 0,
                                    T.Cast("int32", Selected[qx, safe_c_v]),
                                    -1,
                                )
                                c_ok_v = T.if_then_else(
                                    (c_ok_v != 0) & (sel_c_v >= 0) & (sel_c_v <= meta_sh[6]),
                                    1,
                                    0,
                                )
                                tok_id_v = T.if_then_else(
                                    c_ok_v != 0,
                                    T.Cast("int32", T.Cast("int64", sel_c_v) * CHUNK + T.Cast("int64", in_c_v)),
                                    -1,
                                )
                                in_range_v = T.if_then_else(
                                    (c_ok_v != 0) & (tok_id_v >= meta_sh[1]) & (tok_id_v < meta_sh[2]),
                                    1,
                                    0,
                                )
                            tok_id_v = T.if_then_else(in_range_v != 0, tok_id_v, 0)
                            lp_v = tok_id_v // PS
                            lp_ok_v = T.if_then_else((in_range_v != 0) & (lp_v >= 0) & (lp_v < PPS), 1, 0)
                            safe_lp_v = T.if_then_else(lp_ok_v != 0, lp_v, 0)
                            phys_v = T.if_then_else(
                                lp_ok_v != 0,
                                T.Cast("int32", BlockTables[seq_idx_v, safe_lp_v]),
                                -1,
                            )
                            phys_ok_v = T.if_then_else((lp_ok_v != 0) & (phys_v >= 0) & (phys_v < NP), 1, 0)
                            if phys_ok_v == 0:
                                my_bad_v = k_scan_v
                    PageTmp_sh[tid] = my_bad_v
                    T.sync_threads()

                if tid == 0:
                    if can_pipe:
                        first_bad_v = sp_rows_v
                        n_check_v = T.min(sp_rows_v, threads)
                        for t_i in T.serial(n_check_v):
                            first_bad_v = T.min(first_bad_v, PageTmp_sh[t_i])
                        n_full_v = first_bad_v // BK
                        pipe_tiles_v = T.if_then_else(n_full_v >= pipe_stages, n_full_v, 0)
                        has_pipe_v = T.if_then_else(n_full_v >= pipe_stages, 1, 0)
                    else:
                        pipe_tiles_v = 0
                        has_pipe_v = 0
                    rem_row_start_v = sp_row_start_v + pipe_tiles_v * BK
                    rem_rows_v = T.max(0, meta_sh[8] - rem_row_start_v)
                    meta_sh[16] = sp_row_start_v
                    meta_sh[17] = pipe_tiles_v
                    meta_sh[18] = has_pipe_v
                    meta_sh[21] = rem_row_start_v
                    meta_sh[22] = T.if_then_else(
                        rem_rows_v > 0,
                        (rem_rows_v + CHUNK_TOKS - 1) // CHUNK_TOKS,
                        0,
                    )
                T.sync_threads()

            # Step 1: Hot unbroken 2-/3-stage T.Pipelined cp.async loop over ALL leading
            # contiguous valid BK-token tiles (indexes global Selected/BlockTables only —
            # zero shared BufferLoad inside ptx_cp_async so MergeSharedMemoryAllocations is exact).
            if can_pipe:
                pipe_base_v = meta_sh[16]
                pipe_tiles_v = meta_sh[17]
                has_pipe_v = meta_sh[18]
                for _hp in T.serial(has_pipe_v):
                    for t_idx in T.Pipelined(pipe_tiles_v, num_stages=pipe_stages):
                        for j, d in T.Parallel(BK, DN):
                            if token_mode:
                                tok_p = T.Cast("int32", Selected[qx, pipe_base_v + t_idx * BK + j])
                            else:
                                slot_p = pipe_base_v + t_idx * BK + j
                                tok_p = T.Cast("int32", Selected[qx, slot_p // CHUNK]) * CHUNK + (slot_p % CHUNK)
                            phys_p = T.Cast("int32", BlockTables[seq_idx_v, tok_p // PS])
                            if use_int64_cache_idx:
                                K_nope_sh[j, d] = Cache[T.Cast("int64", phys_p), tok_p % PS, d]
                            else:
                                K_nope_sh[j, d] = Cache[phys_p, tok_p % PS, d]
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
                                if token_mode:
                                    tok_p = T.Cast("int32", Selected[qx, pipe_base_v + t_idx * BK + j])
                                else:
                                    slot_p = pipe_base_v + t_idx * BK + j
                                    tok_p = T.Cast("int32", Selected[qx, slot_p // CHUNK]) * CHUNK + (slot_p % CHUNK)
                                phys_p = T.Cast("int32", BlockTables[seq_idx_v, tok_p // PS])
                                if use_int64_cache_idx:
                                    K_pe_sh[j, d] = Cache[T.Cast("int64", phys_p), tok_p % PS, DNP + d]
                                else:
                                    K_pe_sh[j, d] = Cache[phys_p, tok_p % PS, DNP + d]

                        T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                        if use_softcap:
                            for i, j in T.Parallel(BH, BK):
                                s_cap = S_local[i, j] * scale_inv_softcap
                                z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                                sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                                S_local[i, j] = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                        else:
                            for i, j in T.Parallel(BH, BK):
                                S_local[i, j] = S_local[i, j] * scale_log2e

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_run[i]
                            m_new = T.max(m_old, row_max[i])
                            m_run[i] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[i] = shift_v
                            alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for i, j in T.Parallel(BH, BK):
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

            # Step 2: Compacted T.serial remainder (0 iterations on full contiguous splits).
            num_chunks = meta_sh[22]
            for c_idx in T.serial(num_chunks):
                chunk_base_v = meta_sh[21] + c_idx * CHUNK_TOKS
                chunk_len_v = T.min(CHUNK_TOKS, meta_sh[8] - chunk_base_v)

                for idx in T.serial(chunk_resolve_iters):
                    k = idx * threads + tid
                    if k < chunk_len_v:
                        slot_v = chunk_base_v + k
                        if token_mode:
                            tok_id_v = T.if_then_else(
                                slot_v < W,
                                T.Cast("int32", Selected[qx, T.min(slot_v, W - 1)]),
                                -1,
                            )
                            in_range_v = T.if_then_else(
                                (slot_v < W) & (tok_id_v >= meta_sh[1]) & (tok_id_v < meta_sh[2]),
                                1,
                                0,
                            )
                        else:
                            c_slot_v = slot_v // CHUNK
                            in_c_v = slot_v - c_slot_v * CHUNK
                            c_ok_v = T.if_then_else(c_slot_v < W, 1, 0)
                            safe_c_v = T.if_then_else(c_ok_v != 0, c_slot_v, 0)
                            sel_c_v = T.if_then_else(
                                c_ok_v != 0,
                                T.Cast("int32", Selected[qx, safe_c_v]),
                                -1,
                            )
                            c_ok_v = T.if_then_else(
                                (c_ok_v != 0) & (sel_c_v >= 0) & (sel_c_v <= meta_sh[6]),
                                1,
                                0,
                            )
                            tok_id_v = T.if_then_else(
                                c_ok_v != 0,
                                T.Cast("int32", T.Cast("int64", sel_c_v) * CHUNK + T.Cast("int64", in_c_v)),
                                -1,
                            )
                            in_range_v = T.if_then_else(
                                (c_ok_v != 0) & (tok_id_v >= meta_sh[1]) & (tok_id_v < meta_sh[2]),
                                1,
                                0,
                            )
                        tok_id_v = T.if_then_else(in_range_v != 0, tok_id_v, 0)
                        lp_v = tok_id_v // PS
                        off_v = tok_id_v - lp_v * PS
                        lp_ok_v = T.if_then_else((in_range_v != 0) & (lp_v >= 0) & (lp_v < PPS), 1, 0)
                        safe_lp_v = T.if_then_else(lp_ok_v != 0, lp_v, 0)
                        phys_v = T.if_then_else(
                            lp_ok_v != 0,
                            T.Cast("int32", BlockTables[seq_idx_v, safe_lp_v]),
                            -1,
                        )
                        phys_ok_v = T.if_then_else((lp_ok_v != 0) & (phys_v >= 0) & (phys_v < NP), 1, 0)
                        PageTmp_sh[k] = T.if_then_else(phys_ok_v != 0, phys_v, -1)
                        OffTmp_sh[k] = T.if_then_else(phys_ok_v != 0, off_v, 0)
                T.sync_threads()

                if tid == 0:
                    cnt_v = 0
                    for k in T.serial(chunk_len_v):
                        rp_v = PageTmp_sh[k]
                        if rp_v >= 0:
                            PageTmp_sh[CHUNK_TOKS + cnt_v] = rp_v
                            OffTmp_sh[CHUNK_TOKS + cnt_v] = OffTmp_sh[k]
                            cnt_v = cnt_v + 1
                    rem_tiles_v = T.if_then_else(cnt_v > 0, (cnt_v + BK - 1) // BK, 0)
                    meta_sh[19] = cnt_v
                    meta_sh[20] = rem_tiles_v
                T.sync_threads()

                n_valid_v = meta_sh[19]
                rem_tiles_v = meta_sh[20]
                for r_iter in T.serial(rem_tiles_v):
                    r_base_v = r_iter * BK
                    r_count_v = T.min(BK, n_valid_v - r_base_v)
                    r_full_v = T.if_then_else(r_count_v >= BK, 1, 0)
                    r_part_v = 1 - r_full_v

                    for _rf in T.serial(r_full_v):
                        for j, d in T.Parallel(BK, DN):
                            v_slot = CHUNK_TOKS + r_base_v + j
                            off = OffTmp_sh[v_slot]
                            if can_pipe:
                                if use_int64_cache_idx:
                                    K_nope_rem_sh[j, d] = Cache[T.Cast("int64", PageTmp_sh[v_slot]), off, d]
                                else:
                                    K_nope_rem_sh[j, d] = Cache[PageTmp_sh[v_slot], off, d]
                            else:
                                if use_int64_cache_idx:
                                    K_nope_sh[j, d] = Cache[T.Cast("int64", PageTmp_sh[v_slot]), off, d]
                                else:
                                    K_nope_sh[j, d] = Cache[PageTmp_sh[v_slot], off, d]
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
                                v_slot = CHUNK_TOKS + r_base_v + j
                                off = OffTmp_sh[v_slot]
                                if can_pipe:
                                    if use_int64_cache_idx:
                                        K_pe_rem_sh[j, d] = Cache[T.Cast("int64", PageTmp_sh[v_slot]), off, DNP + d]
                                    else:
                                        K_pe_rem_sh[j, d] = Cache[PageTmp_sh[v_slot], off, DNP + d]
                                else:
                                    if use_int64_cache_idx:
                                        K_pe_sh[j, d] = Cache[T.Cast("int64", PageTmp_sh[v_slot]), off, DNP + d]
                                    else:
                                        K_pe_sh[j, d] = Cache[PageTmp_sh[v_slot], off, DNP + d]

                    for _rp in T.serial(r_part_v):
                        for j, d in T.Parallel(BK, DN):
                            ok = j < r_count_v
                            safe_slot = CHUNK_TOKS + T.if_then_else(ok, r_base_v + j, r_base_v)
                            off = OffTmp_sh[safe_slot]
                            if can_pipe:
                                if use_int64_cache_idx:
                                    K_nope_rem_sh[j, d] = T.if_then_else(
                                        ok, Cache[T.Cast("int64", PageTmp_sh[safe_slot]), off, d], T.Cast(ts, 0.0)
                                    )
                                else:
                                    K_nope_rem_sh[j, d] = T.if_then_else(
                                        ok, Cache[PageTmp_sh[safe_slot], off, d], T.Cast(ts, 0.0)
                                    )
                            else:
                                if use_int64_cache_idx:
                                    K_nope_sh[j, d] = T.if_then_else(
                                        ok, Cache[T.Cast("int64", PageTmp_sh[safe_slot]), off, d], T.Cast(ts, 0.0)
                                    )
                                else:
                                    K_nope_sh[j, d] = T.if_then_else(
                                        ok, Cache[PageTmp_sh[safe_slot], off, d], T.Cast(ts, 0.0)
                                    )
                        if has_pe:
                            for j, d in T.Parallel(BK, DPE):
                                ok = j < r_count_v
                                safe_slot = CHUNK_TOKS + T.if_then_else(ok, r_base_v + j, r_base_v)
                                off = OffTmp_sh[safe_slot]
                                if can_pipe:
                                    if use_int64_cache_idx:
                                        K_pe_rem_sh[j, d] = T.if_then_else(
                                            ok,
                                            Cache[T.Cast("int64", PageTmp_sh[safe_slot]), off, DNP + d],
                                            T.Cast(ts, 0.0),
                                        )
                                    else:
                                        K_pe_rem_sh[j, d] = T.if_then_else(
                                            ok, Cache[PageTmp_sh[safe_slot], off, DNP + d], T.Cast(ts, 0.0)
                                        )
                                else:
                                    if use_int64_cache_idx:
                                        K_pe_sh[j, d] = T.if_then_else(
                                            ok,
                                            Cache[T.Cast("int64", PageTmp_sh[safe_slot]), off, DNP + d],
                                            T.Cast(ts, 0.0),
                                        )
                                    else:
                                        K_pe_sh[j, d] = T.if_then_else(
                                            ok, Cache[PageTmp_sh[safe_slot], off, DNP + d], T.Cast(ts, 0.0)
                                        )
                    T.sync_threads()

                    if can_pipe:
                        T.gemm(Q_nope_sh, K_nope_rem_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_rem_sh, S_local, transpose_B=True)
                    else:
                        T.gemm(Q_nope_sh, K_nope_sh, S_local, transpose_B=True, clear_accum=True)
                        if has_pe:
                            T.gemm(Q_pe_sh, K_pe_sh, S_local, transpose_B=True)

                    if use_softcap:
                        for i, j in T.Parallel(BH, BK):
                            s_cap = S_local[i, j] * scale_inv_softcap
                            z_cap = T.exp2(-2.0 * T.abs(s_cap) * log2e)
                            sign_x = T.if_then_else(s_cap >= 0.0, 1.0, -1.0)
                            s_log2 = softcap_log2e * sign_x * ((1.0 - z_cap) / (1.0 + z_cap))
                            S_local[i, j] = T.if_then_else(j < r_count_v, s_log2, neg_inf)
                    else:
                        for i, j in T.Parallel(BH, BK):
                            s_log2 = S_local[i, j] * scale_log2e
                            S_local[i, j] = T.if_then_else(j < r_count_v, s_log2, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for i in T.Parallel(BH):
                        m_old = m_run[i]
                        m_new = T.max(m_old, row_max[i])
                        m_run[i] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[i] = shift_v
                        alpha[i] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for i, j in T.Parallel(BH, BK):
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
                    if can_pipe:
                        T.gemm(P_sh, K_nope_rem_sh, O_acc)
                    else:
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

    return sparse_token_mla_fwd


__all__ = (
    "make_sparse_pooled_mla_prim_func",
    "make_sparse_token_mla_prim_func",
)
