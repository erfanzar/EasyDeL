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

"""Blackwell SM100/SM103 TileLang ``@T.prim_func`` factories for QSA paged sparse attention.

Provides two native GPU kernels with zero ``fori_loop``, zero ``lax.cond``,
dynamic token/page/sequence/split dimensions (one compiled cubin serves all
eSurge buckets), and exact IEEE FP32 online softmax:

1. :func:`make_qsa_paged_attn_prim_func`:
   Grouped-head GQA Tensor-Core attention (single-pass prefill and Split-K
   decode) reading raw zero-copy 4D v3 ``KVCache[P, PS, KC, DP]`` directly
   (both interleaved KV and ``pair_in_head_dim`` layouts). Each CTA shares
   every fetched KV block across ``BH`` query heads (8x-12x HBM savings on
   Qwen4-MoE / Qwen4-Exp), compacts valid non-negative ``BlockIds`` in SMEM
   to skip ``-1`` padding, streams contiguous blocks in ``BN``-token Tensor-Core
   tiles, and appends the incomplete tail block ``(logical + 1) % compress_ratio``.
2. :func:`make_qsa_paged_attn_splitk_combine_prim_func`:
   Fused exact-IEEE base-2 log-sum-exp Split-K combine kernel with uniform
   skipping of empty/zero-weight splits.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang qsa_paged_attention: {dtype}")
    return mapping[canonical]


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _elem_bytes(ts: str) -> int:
    """Return element byte width for a TileLang dtype string."""
    return 4 if ts == "float32" else 2


def _align_to(x: int, multiple: int) -> int:
    """Round ``x`` up to a positive multiple of ``multiple``."""
    return max(int(multiple), ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple))


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    """Return whether a 2D SMEM tile is >= 1024B, 1024B-aligned, and swizzle-safe on SM100."""
    eb = _elem_bytes(ts)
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


def resolve_qsa_block_h(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    block_n: int,
    head_dim_pad: int,
    kv_dtype,
) -> int:
    """Resolve ``BH`` for grouped-head Tensor-Core QSA paged attention."""
    elem_bytes = int(jnp.dtype(kv_dtype).itemsize)
    groups = int(num_q_heads) // int(num_kv_heads)
    bh = min(64, max(16, _next_pow2(groups)))
    if bh * int(head_dim_pad) * elem_bytes < 1024:
        min_bh_d = (1024 + int(head_dim_pad) * elem_bytes - 1) // (int(head_dim_pad) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_d))
    if bh * int(block_n) * elem_bytes < 1024:
        min_bh_n = (1024 + int(block_n) * elem_bytes - 1) // (int(block_n) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_n))
    return min(64, bh)


def make_qsa_paged_attn_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_head_slots: int,
    head_dim_padded: int,
    num_sel_blocks: int,
    compress_ratio: int,
    pair_in_head_dim: bool,
    k_headdim: int,
    softmax_scale: float,
    q_dtype,
    kv_dtype,
    block_h: int,
    block_n: int,
    num_splits: int = 1,
    threads: int = 128,
):
    """Build grouped-head GQA Tensor-Core QSA paged attention ``@T.prim_func``.

    Reads raw zero-copy 4D v3 pages ``KVCache[P, PS, KC, DP]`` once per KV head
    group for up to ``BH`` query heads, compacts valid non-negative ``BlockIds``
    in SMEM to skip ``-1`` padding, streams ``BN``-token tiles through Tensor
    Cores with exact IEEE FP32 base-2 online softmax, and appends the incomplete
    tail block ``(logical + 1) % compress_ratio`` on split 0.

    Buffer contract (``out_idx=None``):
        * ``num_splits == 1``:
          ``(Q, KVCache, BlockTables, BlockIds, ReqIds, LogicalPos, ValidTok, O)``
        * ``num_splits > 1``:
          ``(Q, KVCache, BlockTables, BlockIds, ReqIds, LogicalPos, ValidTok, O_partial, M_partial, L_partial)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_paged_attention kernels.")

    q_ts = _dtype_str(q_dtype)
    kv_ts = _dtype_str(kv_dtype)
    eb = _elem_bytes(kv_ts)
    accum = "float32"

    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    D = int(head_dim)
    D_PAD = _align_to(D, 16)
    PS = int(page_size)
    PPS = int(pages_per_seq)
    KC = int(kv_head_slots)
    DP = int(head_dim_padded)
    K_BLOCKS = int(num_sel_blocks)
    K_BUF = max(1, K_BLOCKS)
    RATIO = int(compress_ratio)
    BLOCKS_PER_PAGE = PS // RATIO
    PAIR_IN_HD = bool(pair_in_head_dim)
    V_OFFSET = int(k_headdim) if PAIR_IN_HD else 0
    BH = int(block_h)
    BN = int(block_n)
    THR = int(threads)
    HEAD_GROUPS = (G + BH - 1) // BH
    NUM_HKV_GROUPS = HKV * HEAD_GROUPS
    is_splitk = max(1, int(num_splits)) > 1

    TQ = tilelang_dynamic("TQ", "int32")
    P = tilelang_dynamic("P", "int32")
    NS = tilelang_dynamic("NS", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32") if is_splitk else 1

    swap_grid = int(total_tokens) > 65535
    use_int64_cache_idx = (int(num_pages) * PS * KC * DP) >= (1 << 30)
    d_aligned = D == D_PAD
    use_vec_bf16_load = d_aligned and (kv_ts == "bfloat16")
    use_fast_fp16_full = d_aligned and (kv_ts == "float16")

    # Swizzle ONLY Q_shared and P_shared on SM100; keep indirect-gathered
    # K_shared/V_shared unswizzled to avoid TileLang 0.1.9 LayoutInference hangs
    # on indirect TokPage_sh/TokOff_sh T.Parallel writes (matching sparse_token_mla).
    all_2d_1024 = ((BN * D_PAD * eb) % 1024 == 0) and ((BH * D_PAD * eb) % 1024 == 0) and ((BH * BN * eb) % 1024 == 0)
    swz_k = False
    swz_v = False
    swz_q = all_2d_1024 and _can_swizzle_2d(BH, D_PAD, kv_ts)
    swz_p = all_2d_1024 and _can_swizzle_2d(BH, BN, kv_ts)
    if swz_q or swz_p:
        from tilelang.layout import make_swizzled_layout

    CHUNK_BLK = 256
    CHUNK_PAD = 256
    chunk_blk_iters = (CHUNK_BLK + THR - 1) // THR
    bn_iters = (BN + THR - 1) // THR
    q_flat_iters = (BH * D_PAD + THR - 1) // THR
    kv_flat_iters = (BN * D_PAD + THR - 1) // THR
    static_num_chunks = (K_BLOCKS + CHUNK_BLK - 1) // CHUNK_BLK if K_BLOCKS > 0 else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    if not is_splitk:
        grid_x = TQ if swap_grid else NUM_HKV_GROUPS
        grid_y = NUM_HKV_GROUPS if swap_grid else TQ

        @T.prim_func
        def qsa_paged_attn_single(
            Q: T.Tensor((TQ, HQ, D), q_ts),
            KVCache: T.Tensor((P, PS, KC, DP), kv_ts),
            BlockTables: T.Tensor((NS, PPS), "int32"),
            BlockIds: T.Tensor((TQ, K_BUF), "int32"),
            ReqIds: T.Tensor((TQ,), "int32"),
            LogicalPos: T.Tensor((TQ,), "int32"),
            ValidTok: T.Tensor((TQ,), "int32"),
            O: T.Tensor((TQ, HQ, D), kv_ts),
        ):
            with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
                if swap_grid:
                    qx = bx
                    hkv_g = by
                else:
                    hkv_g = bx
                    qx = by
                tid = T.get_thread_binding(0)

                if K_BLOCKS == 0:
                    _b_ref = T.alloc_fragment((1,), "int32")
                    _b_ref[0] = BlockIds[0, 0]

                # Allocate 2D SMEM tiles first (1024-byte aligned on SM100).
                K_shared = T.alloc_shared((BN, D_PAD), kv_ts)
                V_shared = T.alloc_shared((BN, D_PAD), kv_ts)
                Q_shared = T.alloc_shared((BH, D_PAD), kv_ts)
                P_shared = T.alloc_shared((BH, BN), kv_ts)

                # Auxiliary 1D SMEM buffers (all exact 1024-byte multiples).
                # meta_sh[0..6]: [req_idx, tok_valid, tail_len, tail_phys, tail_bip, has_tail, n_valid]
                meta_sh = T.alloc_shared((256,), "int32")
                RawPhys_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                RawBip_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                ValidPhys_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                ValidBip_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                TokPage_sh = T.alloc_shared((256,), "int32")
                TokOff_sh = T.alloc_shared((256,), "int32")
                TokValid_sh = T.alloc_shared((256,), "int32")

                S_local = T.alloc_fragment((BH, BN), accum)
                O_local = T.alloc_fragment((BH, D_PAD), accum)
                m_local = T.alloc_fragment((BH,), accum)
                row_max = T.alloc_fragment((BH,), accum)
                shift = T.alloc_fragment((BH,), accum)
                alpha = T.alloc_fragment((BH,), accum)
                row_sum = T.alloc_fragment((BH,), accum)
                l_local = T.alloc_fragment((BH,), accum)

                if swz_k:
                    T.annotate_layout({K_shared: make_swizzled_layout(K_shared)})
                if swz_v:
                    T.annotate_layout({V_shared: make_swizzled_layout(V_shared)})
                if swz_q:
                    T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
                if swz_p:
                    T.annotate_layout({P_shared: make_swizzled_layout(P_shared)})

                kv_head = hkv_g // HEAD_GROUPS
                head_sub = hkv_g - kv_head * HEAD_GROUPS
                q_head_base = kv_head * G + head_sub * BH
                q_head_limit = (kv_head + 1) * G

                if PAIR_IN_HD:
                    c_k = kv_head
                    c_v = kv_head
                else:
                    c_k = kv_head * 2
                    c_v = c_k + 1

                cnt_v = T.alloc_var("int32")
                tile_full = T.alloc_var("int32")
                tile_part = T.alloc_var("int32")
                v_tok = T.alloc_var("int32")
                r_id = T.alloc_var("int32")
                loc = T.alloc_var("int32")
                t_len = T.alloc_var("int32")
                t_blk = T.alloc_var("int32")
                t_act = T.alloc_var("int32")
                safe_tblk = T.alloc_var("int32")
                t_qpage = T.alloc_var("int32")
                t_lp = T.alloc_var("int32")
                t_bip = T.alloc_var("int32")
                t_phys = T.alloc_var("int32")

                # Use explicit T.alloc_var registers rather than nested LetStmt chains to
                # prevent exponential 2^N expression expansion in TileLang's LegalizeNegativeIndex.
                if tid == 0:
                    v_tok = T.if_then_else(T.Cast("int32", ValidTok[qx]) != 0, 1, 0)
                    r_id = T.min(T.max(T.Cast("int32", ReqIds[qx]), 0), NS - 1)
                    loc = T.Cast("int32", LogicalPos[qx])
                    t_len = T.if_then_else((v_tok != 0) & (loc >= 0), (loc + 1) % RATIO, 0)
                    t_blk = T.if_then_else(t_len > 0, (loc + 1) // RATIO, -1)
                    t_act = T.if_then_else((t_len > 0) & (t_blk >= 0), 1, 0)
                    safe_tblk = T.if_then_else(t_act != 0, t_blk, 0)
                    t_qpage = safe_tblk // BLOCKS_PER_PAGE
                    t_lp = T.min(t_qpage, PPS - 1)
                    t_bip = safe_tblk - t_qpage * BLOCKS_PER_PAGE
                    t_phys = T.min(T.max(T.Cast("int32", BlockTables[r_id, t_lp]), 0), P - 1)
                    meta_sh[0] = r_id
                    meta_sh[1] = v_tok
                    meta_sh[2] = T.if_then_else(t_act != 0, t_len, 0)
                    meta_sh[3] = t_phys
                    meta_sh[4] = t_bip
                    meta_sh[5] = t_act
                    meta_sh[6] = 0
                T.sync_threads()

                req_idx = meta_sh[0]
                tok_valid = meta_sh[1]
                has_tail = meta_sh[5]

                T.clear(O_local)
                T.fill(m_local, neg_inf)
                T.fill(l_local, 0.0)

                for _q in T.serial(tok_valid):
                    if use_vec_bf16_load:
                        for h, d in T.Parallel(BH, D_PAD):
                            qh = q_head_base + h
                            h_ok = (qh < q_head_limit) & (qh < HQ)
                            safe_qh = T.min(qh, HQ - 1)
                            Q_shared[h, d] = T.if_then_else(h_ok, T.Cast(kv_ts, Q[qx, safe_qh, d]), T.Cast(kv_ts, 0.0))
                    else:
                        for idx in T.serial(q_flat_iters):
                            flat = idx * THR + tid
                            if flat < BH * D_PAD:
                                h = flat // D_PAD
                                d = flat - h * D_PAD
                                qh = q_head_base + h
                                if (qh < q_head_limit) & (qh < HQ) & (d < D):
                                    Q_shared[h, d] = T.Cast(kv_ts, Q[qx, qh, d])
                                else:
                                    Q_shared[h, d] = T.Cast(kv_ts, 0.0)
                    T.sync_threads()

                for _w in T.serial(tok_valid):
                    for c_idx in T.serial(static_num_chunks + has_tail):
                        if K_BLOCKS > 0:
                            for idx in T.serial(chunk_blk_iters):
                                kp = idx * THR + tid
                                if (c_idx < static_num_chunks) & (kp < CHUNK_BLK):
                                    k_slot = c_idx * CHUNK_BLK + kp
                                    if k_slot < K_BLOCKS:
                                        blk = T.Cast("int32", BlockIds[qx, k_slot])
                                        if blk >= 0:
                                            qpage = blk // BLOCKS_PER_PAGE
                                            lp = T.min(qpage, PPS - 1)
                                            bip = blk - qpage * BLOCKS_PER_PAGE
                                            phys = T.min(T.max(T.Cast("int32", BlockTables[req_idx, lp]), 0), P - 1)
                                            RawPhys_sh[kp] = phys
                                            RawBip_sh[kp] = bip
                                        else:
                                            RawPhys_sh[kp] = -1
                                            RawBip_sh[kp] = 0
                                    else:
                                        RawPhys_sh[kp] = -1
                                        RawBip_sh[kp] = 0
                            T.sync_threads()

                        if tid == 0:
                            if c_idx >= static_num_chunks:
                                ValidPhys_sh[0] = meta_sh[3]
                                ValidBip_sh[0] = meta_sh[4]
                                meta_sh[6] = meta_sh[2]
                            else:
                                cnt_v = 0
                                if K_BLOCKS > 0:
                                    for kp in T.serial(CHUNK_BLK):
                                        pv = RawPhys_sh[kp]
                                        if pv >= 0:
                                            safe_c = T.min(T.max(cnt_v, 0), CHUNK_PAD - 1)
                                            if (safe_c >= 0) & (safe_c < CHUNK_PAD):
                                                ValidPhys_sh[safe_c] = pv
                                                ValidBip_sh[safe_c] = RawBip_sh[kp]
                                            cnt_v = cnt_v + 1
                                meta_sh[6] = cnt_v * RATIO
                        T.sync_threads()

                        total_toks = meta_sh[6]
                        num_tiles = T.ceildiv(total_toks, BN)
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                if j < BN:
                                    t_loc = tile_base + j
                                    if t_loc < total_toks:
                                        raw_b = t_loc // RATIO
                                        b_loc = T.min(T.max(raw_b, 0), CHUNK_PAD - 1)
                                        r_loc = t_loc - raw_b * RATIO
                                        if (b_loc >= 0) & (b_loc < CHUNK_PAD):
                                            TokPage_sh[j] = ValidPhys_sh[b_loc]
                                            TokOff_sh[j] = ValidBip_sh[b_loc] * RATIO + r_loc
                                        TokValid_sh[j] = 1
                                    else:
                                        TokPage_sh[j] = 0
                                        TokOff_sh[j] = 0
                                        TokValid_sh[j] = 0
                            T.sync_threads()

                            if use_vec_bf16_load:
                                for j, d in T.Parallel(BN, D_PAD):
                                    off = TokOff_sh[j]
                                    ok = TokValid_sh[j] != 0
                                    if use_int64_cache_idx:
                                        p_idx = T.Cast("int64", TokPage_sh[j])
                                        if PAIR_IN_HD:
                                            K_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0)
                                            )
                                            V_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_v, V_OFFSET + d], T.Cast(kv_ts, 0.0)
                                            )
                                        else:
                                            K_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0)
                                            )
                                            V_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0)
                                            )
                                    else:
                                        p_idx = TokPage_sh[j]
                                        if PAIR_IN_HD:
                                            K_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0)
                                            )
                                            V_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_v, V_OFFSET + d], T.Cast(kv_ts, 0.0)
                                            )
                                        else:
                                            K_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0)
                                            )
                                            V_shared[j, d] = T.if_then_else(
                                                ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0)
                                            )
                            elif use_fast_fp16_full:
                                tile_full = T.if_then_else(tile_base + BN <= total_toks, 1, 0)
                                tile_part = 1 - tile_full
                                for _tf in T.serial(tile_full):
                                    for j, d in T.Parallel(BN, D_PAD):
                                        off = TokOff_sh[j]
                                        if use_int64_cache_idx:
                                            p_idx = T.Cast("int64", TokPage_sh[j])
                                            if PAIR_IN_HD:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                            else:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                        else:
                                            p_idx = TokPage_sh[j]
                                            if PAIR_IN_HD:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                            else:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                for _tp in T.serial(tile_part):
                                    for idx in T.serial(kv_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D_PAD:
                                            j = flat // D_PAD
                                            d = flat - j * D_PAD
                                            if TokValid_sh[j] != 0:
                                                off = TokOff_sh[j]
                                                if use_int64_cache_idx:
                                                    p_idx = T.Cast("int64", TokPage_sh[j])
                                                    if PAIR_IN_HD:
                                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                        V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                                    else:
                                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                        V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                                else:
                                                    p_idx = TokPage_sh[j]
                                                    if PAIR_IN_HD:
                                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                        V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                                    else:
                                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                        V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                            else:
                                                K_shared[j, d] = T.Cast(kv_ts, 0.0)
                                                V_shared[j, d] = T.Cast(kv_ts, 0.0)
                            else:
                                for idx in T.serial(kv_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D_PAD:
                                        j = flat // D_PAD
                                        d = flat - j * D_PAD
                                        if (TokValid_sh[j] != 0) & (d < D):
                                            off = TokOff_sh[j]
                                            if use_int64_cache_idx:
                                                p_idx = T.Cast("int64", TokPage_sh[j])
                                                if PAIR_IN_HD:
                                                    K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                    V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                                else:
                                                    K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                    V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                            else:
                                                p_idx = TokPage_sh[j]
                                                if PAIR_IN_HD:
                                                    K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                    V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                                else:
                                                    K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                    V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                        else:
                                            K_shared[j, d] = T.Cast(kv_ts, 0.0)
                                            V_shared[j, d] = T.Cast(kv_ts, 0.0)
                            T.sync_threads()

                            T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                qh = q_head_base + h
                                v_hj = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                S_local[h, j] = T.if_then_else(v_hj, S_local[h, j] * scale_log2e, neg_inf)

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                m_old = m_local[h]
                                m_new = T.max(m_old, row_max[h])
                                m_local[h] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[h] = shift_v
                                alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for h, j in T.Parallel(BH, BN):
                                p_val = T.if_then_else(S_local[h, j] > neg_thresh, T.exp2(S_local[h, j] - shift[h]), 0.0)
                                S_local[h, j] = p_val
                                P_shared[h, j] = T.Cast(kv_ts, p_val)
                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                            for h, d in T.Parallel(BH, D_PAD):
                                O_local[h, d] = O_local[h, d] * alpha[h]
                            T.sync_threads()
                            T.gemm(P_shared, V_shared, O_local)
                            T.sync_threads()

                for h, d in T.Parallel(BH, D_PAD):
                    qh = q_head_base + h
                    if (qh < q_head_limit) & (qh < HQ) & (d < D):
                        inv_l = T.if_then_else(l_local[h] > 0.0, 1.0 / T.max(l_local[h], 1.0e-30), 0.0)
                        out_val = T.if_then_else(tok_valid != 0, O_local[h, d] * inv_l, 0.0)
                        O[qx, qh, d] = T.Cast(kv_ts, out_val)

        return qsa_paged_attn_single

    # Split-K grid: (hkv_group, split, token) for L2 locality on O_partial.
    grid_x = TQ if swap_grid else NUM_HKV_GROUPS
    grid_y = NUM_HKV_GROUPS if swap_grid else SPLIT
    grid_z = SPLIT if swap_grid else TQ

    @T.prim_func
    def qsa_paged_attn_splitk(
        Q: T.Tensor((TQ, HQ, D), q_ts),
        KVCache: T.Tensor((P, PS, KC, DP), kv_ts),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        BlockIds: T.Tensor((TQ, K_BUF), "int32"),
        ReqIds: T.Tensor((TQ,), "int32"),
        LogicalPos: T.Tensor((TQ,), "int32"),
        ValidTok: T.Tensor((TQ,), "int32"),
        O_partial: T.Tensor((TQ, HQ, SPLIT, D), accum),
        M_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        L_partial: T.Tensor((TQ, HQ, SPLIT), accum),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=THR) as (bx, by, bz):
            if swap_grid:
                qx = bx
                hkv_g = by
                sx = bz
            else:
                hkv_g = bx
                sx = by
                qx = bz
            tid = T.get_thread_binding(0)

            if K_BLOCKS == 0:
                _b_ref = T.alloc_fragment((1,), "int32")
                _b_ref[0] = BlockIds[0, 0]

            K_shared = T.alloc_shared((BN, D_PAD), kv_ts)
            V_shared = T.alloc_shared((BN, D_PAD), kv_ts)
            Q_shared = T.alloc_shared((BH, D_PAD), kv_ts)
            P_shared = T.alloc_shared((BH, BN), kv_ts)

            # meta_sh[0..7]: [req_idx, tok_valid, tail_len, tail_phys, tail_bip, has_tail, n_valid, n_chunks]
            meta_sh = T.alloc_shared((256,), "int32")
            RawPhys_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            RawBip_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidPhys_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidBip_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            TokPage_sh = T.alloc_shared((256,), "int32")
            TokOff_sh = T.alloc_shared((256,), "int32")
            TokValid_sh = T.alloc_shared((256,), "int32")

            S_local = T.alloc_fragment((BH, BN), accum)
            O_local = T.alloc_fragment((BH, D_PAD), accum)
            m_local = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)

            if swz_k:
                T.annotate_layout({K_shared: make_swizzled_layout(K_shared)})
            if swz_v:
                T.annotate_layout({V_shared: make_swizzled_layout(V_shared)})
            if swz_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if swz_p:
                T.annotate_layout({P_shared: make_swizzled_layout(P_shared)})

            kv_head = hkv_g // HEAD_GROUPS
            head_sub = hkv_g - kv_head * HEAD_GROUPS
            q_head_base = kv_head * G + head_sub * BH
            q_head_limit = (kv_head + 1) * G

            if PAIR_IN_HD:
                c_k = kv_head
                c_v = kv_head
            else:
                c_k = kv_head * 2
                c_v = c_k + 1

            cnt_v = T.alloc_var("int32")
            tile_full = T.alloc_var("int32")
            tile_part = T.alloc_var("int32")
            v_tok = T.alloc_var("int32")
            r_id = T.alloc_var("int32")
            loc = T.alloc_var("int32")
            t_len = T.alloc_var("int32")
            t_blk = T.alloc_var("int32")
            t_act = T.alloc_var("int32")
            safe_tblk = T.alloc_var("int32")
            t_qpage = T.alloc_var("int32")
            t_lp = T.alloc_var("int32")
            t_bip = T.alloc_var("int32")
            t_phys = T.alloc_var("int32")
            slots_sp = T.alloc_var("int32")

            # Use explicit T.alloc_var registers rather than nested LetStmt chains to
            # prevent exponential 2^N expression expansion in TileLang's LegalizeNegativeIndex.
            if tid == 0:
                v_tok = T.if_then_else(T.Cast("int32", ValidTok[qx]) != 0, 1, 0)
                r_id = T.min(T.max(T.Cast("int32", ReqIds[qx]), 0), NS - 1)
                loc = T.Cast("int32", LogicalPos[qx])
                t_len = T.if_then_else((v_tok != 0) & (loc >= 0), (loc + 1) % RATIO, 0)
                t_blk = T.if_then_else(t_len > 0, (loc + 1) // RATIO, -1)
                t_act = T.if_then_else((sx == 0) & (t_len > 0) & (t_blk >= 0), 1, 0)
                safe_tblk = T.if_then_else(t_act != 0, t_blk, 0)
                t_qpage = safe_tblk // BLOCKS_PER_PAGE
                t_lp = T.min(t_qpage, PPS - 1)
                t_bip = safe_tblk - t_qpage * BLOCKS_PER_PAGE
                t_phys = T.min(T.max(T.Cast("int32", BlockTables[r_id, t_lp]), 0), P - 1)
                slots_sp = T.if_then_else((v_tok != 0) & (K_BLOCKS > sx), (K_BLOCKS - sx + SPLIT - 1) // SPLIT, 0)
                meta_sh[0] = r_id
                meta_sh[1] = v_tok
                meta_sh[2] = T.if_then_else(t_act != 0, t_len, 0)
                meta_sh[3] = t_phys
                meta_sh[4] = t_bip
                meta_sh[5] = t_act
                meta_sh[6] = 0
                meta_sh[7] = T.ceildiv(slots_sp, CHUNK_BLK)
            T.sync_threads()

            req_idx = meta_sh[0]
            tok_valid = meta_sh[1]
            has_tail = meta_sh[5]
            n_chunks = meta_sh[7]
            has_work = T.if_then_else((n_chunks > 0) | (has_tail != 0), 1, 0)

            T.clear(O_local)
            T.fill(m_local, neg_inf)
            T.fill(l_local, 0.0)

            for _q in T.serial(has_work):
                if use_vec_bf16_load:
                    for h, d in T.Parallel(BH, D_PAD):
                        qh = q_head_base + h
                        h_ok = (qh < q_head_limit) & (qh < HQ)
                        safe_qh = T.min(qh, HQ - 1)
                        Q_shared[h, d] = T.if_then_else(h_ok, T.Cast(kv_ts, Q[qx, safe_qh, d]), T.Cast(kv_ts, 0.0))
                else:
                    for idx in T.serial(q_flat_iters):
                        flat = idx * THR + tid
                        if flat < BH * D_PAD:
                            h = flat // D_PAD
                            d = flat - h * D_PAD
                            qh = q_head_base + h
                            if (qh < q_head_limit) & (qh < HQ) & (d < D):
                                Q_shared[h, d] = T.Cast(kv_ts, Q[qx, qh, d])
                            else:
                                Q_shared[h, d] = T.Cast(kv_ts, 0.0)
                T.sync_threads()

            for c_idx in T.serial(n_chunks + has_tail):
                if K_BLOCKS > 0:
                    for idx in T.serial(chunk_blk_iters):
                        kp = idx * THR + tid
                        if (c_idx < n_chunks) & (kp < CHUNK_BLK):
                            k_slot = sx + (c_idx * CHUNK_BLK + kp) * SPLIT
                            if k_slot < K_BLOCKS:
                                blk = T.Cast("int32", BlockIds[qx, k_slot])
                                if blk >= 0:
                                    qpage = blk // BLOCKS_PER_PAGE
                                    lp = T.min(qpage, PPS - 1)
                                    bip = blk - qpage * BLOCKS_PER_PAGE
                                    phys = T.min(T.max(T.Cast("int32", BlockTables[req_idx, lp]), 0), P - 1)
                                    RawPhys_sh[kp] = phys
                                    RawBip_sh[kp] = bip
                                else:
                                    RawPhys_sh[kp] = -1
                                    RawBip_sh[kp] = 0
                            else:
                                RawPhys_sh[kp] = -1
                                RawBip_sh[kp] = 0
                    T.sync_threads()

                if tid == 0:
                    if c_idx >= n_chunks:
                        ValidPhys_sh[0] = meta_sh[3]
                        ValidBip_sh[0] = meta_sh[4]
                        meta_sh[6] = meta_sh[2]
                    else:
                        cnt_v = 0
                        if K_BLOCKS > 0:
                            for kp in T.serial(CHUNK_BLK):
                                pv = RawPhys_sh[kp]
                                if pv >= 0:
                                    safe_c = T.min(T.max(cnt_v, 0), CHUNK_PAD - 1)
                                    if (safe_c >= 0) & (safe_c < CHUNK_PAD):
                                        ValidPhys_sh[safe_c] = pv
                                        ValidBip_sh[safe_c] = RawBip_sh[kp]
                                    cnt_v = cnt_v + 1
                        meta_sh[6] = cnt_v * RATIO
                T.sync_threads()

                total_toks = meta_sh[6]
                num_tiles = T.ceildiv(total_toks, BN)
                for t_step in T.serial(num_tiles):
                    tile_base = t_step * BN
                    for idx in T.serial(bn_iters):
                        j = idx * THR + tid
                        if j < BN:
                            t_loc = tile_base + j
                            if t_loc < total_toks:
                                raw_b = t_loc // RATIO
                                b_loc = T.min(T.max(raw_b, 0), CHUNK_PAD - 1)
                                r_loc = t_loc - raw_b * RATIO
                                if (b_loc >= 0) & (b_loc < CHUNK_PAD):
                                    TokPage_sh[j] = ValidPhys_sh[b_loc]
                                    TokOff_sh[j] = ValidBip_sh[b_loc] * RATIO + r_loc
                                TokValid_sh[j] = 1
                            else:
                                TokPage_sh[j] = 0
                                TokOff_sh[j] = 0
                                TokValid_sh[j] = 0
                    T.sync_threads()

                    if use_vec_bf16_load:
                        for j, d in T.Parallel(BN, D_PAD):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_idx = T.Cast("int64", TokPage_sh[j])
                                if PAIR_IN_HD:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(
                                        ok, KVCache[p_idx, off, c_v, V_OFFSET + d], T.Cast(kv_ts, 0.0)
                                    )
                                else:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                            else:
                                p_idx = TokPage_sh[j]
                                if PAIR_IN_HD:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(
                                        ok, KVCache[p_idx, off, c_v, V_OFFSET + d], T.Cast(kv_ts, 0.0)
                                    )
                                else:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                    elif use_fast_fp16_full:
                        tile_full = T.if_then_else(tile_base + BN <= total_toks, 1, 0)
                        tile_part = 1 - tile_full
                        for _tf in T.serial(tile_full):
                            for j, d in T.Parallel(BN, D_PAD):
                                off = TokOff_sh[j]
                                if use_int64_cache_idx:
                                    p_idx = T.Cast("int64", TokPage_sh[j])
                                    if PAIR_IN_HD:
                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                        V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                    else:
                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                        V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                else:
                                    p_idx = TokPage_sh[j]
                                    if PAIR_IN_HD:
                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                        V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                    else:
                                        K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                        V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                        for _tp in T.serial(tile_part):
                            for idx in T.serial(kv_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if TokValid_sh[j] != 0:
                                        off = TokOff_sh[j]
                                        if use_int64_cache_idx:
                                            p_idx = T.Cast("int64", TokPage_sh[j])
                                            if PAIR_IN_HD:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                            else:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                        else:
                                            p_idx = TokPage_sh[j]
                                            if PAIR_IN_HD:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                            else:
                                                K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                                V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                    else:
                                        K_shared[j, d] = T.Cast(kv_ts, 0.0)
                                        V_shared[j, d] = T.Cast(kv_ts, 0.0)
                    else:
                        for idx in T.serial(kv_flat_iters):
                            flat = idx * THR + tid
                            if flat < BN * D_PAD:
                                j = flat // D_PAD
                                d = flat - j * D_PAD
                                if (TokValid_sh[j] != 0) & (d < D):
                                    off = TokOff_sh[j]
                                    if use_int64_cache_idx:
                                        p_idx = T.Cast("int64", TokPage_sh[j])
                                        if PAIR_IN_HD:
                                            K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                            V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                        else:
                                            K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                            V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                    else:
                                        p_idx = TokPage_sh[j]
                                        if PAIR_IN_HD:
                                            K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                            V_shared[j, d] = KVCache[p_idx, off, c_v, V_OFFSET + d]
                                        else:
                                            K_shared[j, d] = KVCache[p_idx, off, c_k, d]
                                            V_shared[j, d] = KVCache[p_idx, off, c_v, d]
                                else:
                                    K_shared[j, d] = T.Cast(kv_ts, 0.0)
                                    V_shared[j, d] = T.Cast(kv_ts, 0.0)
                    T.sync_threads()

                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                    for h, j in T.Parallel(BH, BN):
                        qh = q_head_base + h
                        v_hj = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                        S_local[h, j] = T.if_then_else(v_hj, S_local[h, j] * scale_log2e, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        m_old = m_local[h]
                        m_new = T.max(m_old, row_max[h])
                        m_local[h] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[h] = shift_v
                        alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for h, j in T.Parallel(BH, BN):
                        p_val = T.if_then_else(S_local[h, j] > neg_thresh, T.exp2(S_local[h, j] - shift[h]), 0.0)
                        S_local[h, j] = p_val
                        P_shared[h, j] = T.Cast(kv_ts, p_val)
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                    for h, d in T.Parallel(BH, D_PAD):
                        O_local[h, d] = O_local[h, d] * alpha[h]
                    T.sync_threads()
                    T.gemm(P_shared, V_shared, O_local)
                    T.sync_threads()

            for h in T.Parallel(BH):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ):
                    M_partial[qx, qh, sx] = T.if_then_else(tok_valid != 0, m_local[h], neg_inf)
                    L_partial[qx, qh, sx] = T.if_then_else(tok_valid != 0, l_local[h], 0.0)
            for h, d in T.Parallel(BH, D_PAD):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ) & (d < D):
                    O_partial[qx, qh, sx, d] = T.if_then_else(tok_valid != 0, O_local[h, d], 0.0)

    return qsa_paged_attn_splitk


def make_qsa_paged_attn_splitk_combine_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    out_dtype,
    threads: int = 128,
):
    """Build exact-IEEE base-2 LSE Split-K combine ``@T.prim_func`` for QSA paged attention.

    Buffer contract (``out_idx=None``):
        ``(O_partial, M_partial, L_partial, O)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_paged_attention kernels.")

    out_ts = _dtype_str(out_dtype)
    accum = "float32"
    HQ = int(num_q_heads)
    D = int(head_dim)
    THR = int(threads)
    max_splits = 64 if int(num_splits) <= 64 else _next_pow2(int(num_splits))
    weights_pad = max(256, max_splits)
    TQ = tilelang_dynamic("TQ", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32")
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    d_iters = (D + THR - 1) // THR
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_paged_attn_splitk_combine(
        O_partial: T.Tensor((TQ, HQ, SPLIT, D), accum),
        M_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        L_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        O: T.Tensor((TQ, HQ, D), out_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                hx = bx
                qx = by
            tid = T.get_thread_binding(0)
            stat_sh = T.alloc_shared((256,), accum)
            weights_sh = T.alloc_shared((weights_pad,), accum)
            acc_v = T.alloc_var(accum)
            w_s = T.alloc_var(accum)
            n_splits = T.min(SPLIT, max_splits)

            if tid == 0:
                stat_sh[0] = neg_inf
                for s in T.serial(n_splits):
                    stat_sh[0] = T.max(stat_sh[0], M_partial[qx, hx, s])

                stat_sh[1] = 0.0
                for s in T.serial(n_splits):
                    m_s = M_partial[qx, hx, s]
                    w = T.if_then_else(
                        (stat_sh[0] > neg_thresh) & (m_s > neg_thresh),
                        T.exp2(m_s - stat_sh[0]),
                        0.0,
                    )
                    weights_sh[s] = w
                    stat_sh[1] = stat_sh[1] + w * L_partial[qx, hx, s]

                stat_sh[2] = T.if_then_else(
                    stat_sh[1] > 0.0,
                    1.0 / T.max(stat_sh[1], 1.0e-30),
                    0.0,
                )
            T.sync_threads()

            inv_d = stat_sh[2]
            for idx in T.serial(d_iters):
                d = idx * THR + tid
                if d < D:
                    acc_v = 0.0
                    for s in T.serial(n_splits):
                        w_s = weights_sh[s]
                        if w_s > 0.0:
                            acc_v = acc_v + w_s * O_partial[qx, hx, s, d]
                    O[qx, hx, d] = T.Cast(out_ts, acc_v * inv_d)

    return qsa_paged_attn_splitk_combine
