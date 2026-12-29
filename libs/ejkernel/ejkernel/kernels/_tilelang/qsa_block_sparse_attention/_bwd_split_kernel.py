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

"""Zero-atomic inverted-index split backward TileLang kernels for QSA block-sparse attention.

Eliminates the ``68B+`` L2 FP32 ``atomicAdd`` bottleneck in query-centric backward
by splitting BF16/FP16 backward into:

1. :func:`make_qsa_block_sparse_bwd_dq_dste_prim_func`:
   Query-centric grouped-head Tensor-Core kernel (~100 KiB SMEM, 2 CTAs/SM on B300)
   computing race-free ``dQ`` and exact FP32 straight-through ``dSte`` (plus tiny
   low-contention ``<= 3``-token tail ``dK``/``dV`` when ``has_tails`` is True).
   Zero block ``dK``/``dV`` GEMMs, zero ``Stage_sh`` SMEM, zero block atomics.
2. :func:`make_qsa_inv_count_prim_func`, :func:`make_qsa_inv_scan_prim_func`,
   :func:`make_qsa_inv_scatter_prim_func`:
   Warp-parallel zero-atomic 32-token-tile inverted-index builder over
   ``BlockStarts`` (``threads=32`` per chunk CTA, up to ``2048`` chunk CTAs for
   full B300 occupancy, epoch-stamped count with zero per-query SMEM clears,
   division-free bitshift fast path for ``block_size <= 32``) producing exact
   ascending-``q`` ``(OutQIdx, OutMask)`` pairs per 32-token KV tile for any
   ``block_size >= 1`` and arbitrary alignment (including packed segments).
3. :func:`make_qsa_block_sparse_bwd_dkv_prim_func`:
   KV-centric Tensor-Core backward owning one 32-token KV tile per CTA with
   interleaved ``(B * NUM_GROUPS, TILES)`` rasterization (~98.6% causal load
   balance and shared L2 ``Q``/``dO`` across KV heads), keeping ``K_sh``/``V_sh``
   resident in swizzled SMEM (~107 KiB SMEM -> 2 CTAs/SM / 16 warps/SM on B300
   to overlap HBM gathers with Tensor-Core GEMMs), packing
   ``BQ_BATCH * G_CHUNK == BM_QH`` query heads with power-of-two
   ``G_CHUNK = gcd(Q_PER_GROUP, BM_QH)`` and pre-expanded row tables for
   guaranteed 128-bit vectorized ``Q``/``dO`` loads across both ``G=8``
   (Qwen4-MoE) and ``G=12`` (Qwen4-Exp), and writing ``dK``/``dV`` once with
   ZERO atomics whenever ``KV_REPEAT == 1``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import math

try:
    import tilelang.language as T
except ModuleNotFoundError:
    T = None

from ._kernel import _align_head_dim, _align_to, _can_swizzle_2d, _dtype_str

INV_TILE_K = 64
INV_TILE_SHIFT = 6
INV_TILE_MASK = INV_TILE_K - 1
INV_MAX_TILES = 4096


def inv_index_layout(q_len: int, kv_len: int, k_blocks: int, block_size: int) -> tuple[int, int, int, int]:
    """Return ``(tiles, num_chunks, q_chunk, max_pairs)`` for the 64-token inverted index."""
    ql = int(q_len)
    kv = int(kv_len)
    kb = int(k_blocks)
    bs = int(block_size)
    tiles = (kv + INV_TILE_K - 1) // INV_TILE_K
    max_chunks = 2048 if tiles <= 1024 else 1024
    target_chunks = min(max_chunks, max(1, (ql + 15) // 16))
    q_chunk = max(1, (ql + target_chunks - 1) // target_chunks)
    num_chunks = max(1, (ql + q_chunk - 1) // q_chunk)
    max_tiles_per_blk = 1 if bs == 1 else ((bs - 1) // INV_TILE_K + 2)
    max_per_q = min(tiles, kb * max_tiles_per_blk)
    max_pairs = max(1, ql * max_per_q)
    return tiles, num_chunks, q_chunk, max_pairs


def make_qsa_block_sparse_bwd_dq_dste_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    k_blocks: int,
    block_size: int,
    tail_width: int,
    has_tails: bool,
    has_ste: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_n: int,
    threads: int = 128,
):
    """Build query-centric Tensor-Core backward ``@T.prim_func`` for ``dQ``, ``dSte``, and tail ``dK/dV``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={14: 1, 15: 2, 16: 3}``):
        Inputs: ``(Q, K, V, dO, LSE, Delta, BlockStarts, TailIndices, QPos, KVPos,
                  QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in, dSte_in)``
        Outputs: ``(dQ, dK_out, dV_out, dSte_out)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HQ = int(num_heads)
    HKV = int(num_kv_heads)
    HIDX = int(idx_heads)
    D = int(head_dim)
    DV = int(value_dim)
    D_PAD = _align_head_dim(D)
    DV_PAD = _align_head_dim(DV)
    K_BLOCKS = int(k_blocks)
    K_BUF = max(1, K_BLOCKS)
    BS = int(block_size)

    HAS_TAILS = bool(has_tails) and int(tail_width) > 0
    T_TAIL = int(tail_width) if HAS_TAILS else 0
    T_BUF = max(1, T_TAIL)
    TAIL_R = R if HAS_TAILS else 1
    TAIL_H = HIDX if HAS_TAILS else 1
    DK_B = B if HAS_TAILS else 1
    DK_KV = KV if HAS_TAILS else 1
    DK_H = HKV if HAS_TAILS else 1
    DK_D = D if HAS_TAILS else 1
    DV_D = DV if HAS_TAILS else 1

    HAS_STE = bool(has_ste) and K_BLOCKS > 0
    STE_R = R if HAS_STE else 1
    STE_H = HIDX if HAS_STE else 1
    STE_K = K_BLOCKS if HAS_STE else 1

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_KEY_VALID = bool(has_key_valid)
    HAS_SEG = bool(has_segments)

    QPOS_R = R if HAS_Q_POS else 1
    KVPOS_B = B if HAS_KV_POS else 1
    KVPOS_K = KV if HAS_KV_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    KVAL_B = B if HAS_KEY_VALID else 1
    KVAL_K = KV if HAS_KEY_VALID else 1
    SEG_R = R if HAS_SEG else 1
    KVSEG_B = B if HAS_SEG else 1
    KVSEG_K = KV if HAS_SEG else 1

    NUM_GROUPS = math.lcm(HIDX, HKV)
    Q_PER_GROUP = HQ // NUM_GROUPS
    KV_REPEAT = NUM_GROUPS // HKV
    IDX_REPEAT = NUM_GROUPS // HIDX

    BH = int(block_h)
    BN = int(block_n)
    THR = int(threads)
    HEAD_SUBS = (Q_PER_GROUP + BH - 1) // BH
    NUM_HEAD_GROUPS = NUM_GROUPS * HEAD_SUBS
    TOK_CAP = max(64, _align_to(BN, THR))
    H_CAP = max(64, BH)
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)

    # Launch row on bx, hg on by so all queries for kv_h=0 share a hot L2 working set.
    swap_grid = NUM_HEAD_GROUPS > 65535
    grid_x = NUM_HEAD_GROUPS if swap_grid else R
    grid_y = R if swap_grid else NUM_HEAD_GROUPS

    d_aligned = D == D_PAD
    dv_aligned = DV == DV_PAD
    use_vec_bf16_k = d_aligned and (ts == "bfloat16")
    use_vec_bf16_v = dv_aligned and (ts == "bfloat16")
    use_int64_k = (B * KV * HKV * D) >= (1 << 30)
    use_int64_v = (B * KV * HKV * DV) >= (1 << 30)
    bs_is_pow2 = (BS & (BS - 1)) == 0
    BS_SHIFT = BS.bit_length() - 1
    BS_MASK = BS - 1
    ste_block_aligned = HAS_STE and (BN % BS == 0) and (BS <= BN)
    STE_ALIGNED = HAS_STE and ste_block_aligned
    STE_UNALIGNED = HAS_STE and (not ste_block_aligned)
    blks_per_bn = BN // BS if ste_block_aligned else 1

    # Swizzle ALL 5 2D GEMM tiles (Q_sh, dO_sh, K_sh, V_sh, dS_sh) even when HAS_TAILS=True
    # (the <= 3-token tail loop reads L1-resident Q/dO directly so Q_sh/dO_sh stay swizzled!).
    swz_q = use_vec_bf16_k and _can_swizzle_2d(BH, D_PAD, ts)
    swz_do = use_vec_bf16_v and _can_swizzle_2d(BH, DV_PAD, ts)
    swz_k = use_vec_bf16_k and _can_swizzle_2d(BN, D_PAD, ts)
    swz_v = use_vec_bf16_v and _can_swizzle_2d(BN, DV_PAD, ts)
    swz_ds = _can_swizzle_2d(BH, BN, ts)
    if swz_q or swz_do or swz_k or swz_v or swz_ds:
        from tilelang.layout import make_swizzled_layout

    CHUNK_BLK = 256
    CHUNK_PAD = 256
    ITEMS_PER_THR = CHUNK_BLK // THR
    chunk_blk_iters = CHUNK_BLK // THR
    bn_iters = (BN + THR - 1) // THR
    q_flat_iters = (BH * D_PAD + THR - 1) // THR
    do_flat_iters = (BH * DV_PAD + THR - 1) // THR
    k_flat_iters = (BN * D_PAD + THR - 1) // THR
    v_flat_iters = (BN * DV_PAD + THR - 1) // THR
    static_num_chunks = (K_BLOCKS + CHUNK_BLK - 1) // CHUNK_BLK if K_BLOCKS > 0 else 0
    tail_num_tiles = (T_TAIL + BN - 1) // BN if HAS_TAILS else 0

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_bwd_dq_dste(
        Q: T.Tensor((R, HQ, D), ts),
        K: T.Tensor((B, KV, HKV, D), ts),
        V: T.Tensor((B, KV, HKV, DV), ts),
        dO: T.Tensor((R, HQ, DV), ts),
        LSE: T.Tensor((R, HQ), accum),
        Delta: T.Tensor((R, HQ), accum),
        BlockStarts: T.Tensor((R, HIDX, K_BUF), "int32"),
        TailIndices: T.Tensor((TAIL_R, TAIL_H, T_BUF), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        dK_in: T.Tensor((DK_B, DK_KV, DK_H, DK_D), accum),
        dV_in: T.Tensor((DK_B, DK_KV, DK_H, DV_D), accum),
        dSte_in: T.Tensor((STE_R, STE_H, STE_K), accum),
        dQ: T.Tensor((R, HQ, D), ts),
        dK_out: T.Tensor((DK_B, DK_KV, DK_H, DK_D), accum),
        dV_out: T.Tensor((DK_B, DK_KV, DK_H, DV_D), accum),
        dSte_out: T.Tensor((STE_R, STE_H, STE_K), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                hg = bx
                row = by
            else:
                row = bx
                hg = by
            tid = T.get_thread_binding(0)

            _dk_ref = T.alloc_fragment((1,), accum)
            _dv_ref = T.alloc_fragment((1,), accum)
            _dste_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dK_in[0, 0, 0, 0]
            _dv_ref[0] = dV_in[0, 0, 0, 0]
            _dste_ref[0] = dSte_in[0, 0, 0]
            _opt_ref = T.alloc_fragment((1,), "int32")
            if K_BLOCKS == 0:
                _opt_ref[0] = BlockStarts[0, 0, 0]
            if not HAS_TAILS:
                _opt_ref[0] = TailIndices[0, 0, 0]
                if (row == 0) & (hg == 0) & (tid == 0):
                    dK_out[0, 0, 0, 0] = 0.0
                    dV_out[0, 0, 0, 0] = 0.0
            if not HAS_Q_POS:
                _opt_ref[0] = QPos[0]
            if not HAS_KV_POS:
                _opt_ref[0] = KVPos[0, 0]
            if not HAS_Q_PHYS:
                _opt_ref[0] = QPhys[0]
            if not HAS_KEY_VALID:
                _opt_ref[0] = KeyValid[0, 0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]
                _opt_ref[0] = KVSeg[0, 0]
            if not HAS_STE:
                if (row == 0) & (hg == 0) & (tid == 0):
                    dSte_out[0, 0, 0] = 0.0

            # 2D SMEM tiles first (1024B-aligned on SM100). Total ~96 KiB -> 2 CTAs/SM on B300!
            Q_sh = T.alloc_shared((BH, D_PAD), ts)
            dO_sh = T.alloc_shared((BH, DV_PAD), ts)
            K_sh = T.alloc_shared((BN, D_PAD), ts)
            V_sh = T.alloc_shared((BN, DV_PAD), ts)
            dS_sh = T.alloc_shared((BH, BN), ts)
            if HAS_STE or HAS_TAILS:
                dS_f32_sh = T.alloc_shared((BH, BN), accum)
            if HAS_TAILS:
                P_f32_sh = T.alloc_shared((BH, BN), accum)

            meta_sh = T.alloc_shared((32,), "int32")
            RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidSlot_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ChunkSum_sh = T.alloc_shared((THR,), "int32")
            TokIdx0_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokValid0_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokSlot0_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokIdx1_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokValid1_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokSlot1_sh = T.alloc_shared((TOK_CAP,), "int32")
            LSE_sh = T.alloc_shared((H_CAP,), accum)
            Delta_sh = T.alloc_shared((H_CAP,), accum)
            lse_ok_sh = T.alloc_shared((H_CAP,), "int32")

            if swz_q:
                T.annotate_layout({Q_sh: make_swizzled_layout(Q_sh)})
            if swz_do:
                T.annotate_layout({dO_sh: make_swizzled_layout(dO_sh)})
            if swz_k:
                T.annotate_layout({K_sh: make_swizzled_layout(K_sh)})
            if swz_v:
                T.annotate_layout({V_sh: make_swizzled_layout(V_sh)})
            if swz_ds:
                T.annotate_layout({dS_sh: make_swizzled_layout(dS_sh)})

            S_frag = T.alloc_fragment((BH, BN), accum)
            dP_frag = T.alloc_fragment((BH, BN), accum)
            dQ_acc = T.alloc_fragment((BH, D_PAD), accum)

            b = row // QL
            q_i = row - b * QL
            grp = hg // HEAD_SUBS
            head_sub = hg - grp * HEAD_SUBS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            q_head_base = grp * Q_PER_GROUP + head_sub * BH
            q_head_limit = (grp + 1) * Q_PER_GROUP
            q_head_cnt = Q_PER_GROUP if HEAD_SUBS == 1 else T.min(BH, T.max(0, T.min(q_head_limit, HQ) - q_head_base))

            qp_v = T.alloc_var("int32")
            qpos_v = T.alloc_var("int32")
            qseg_v = T.alloc_var("int32")
            qact_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            tok_v = T.alloc_var("int32")
            ok_v = T.alloc_var("int32")
            safe_tok_v = T.alloc_var("int32")
            kvseg_v = T.alloc_var("int32")
            any_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")
            csum_v = T.alloc_var(accum)
            bsum_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)

            if tid == 0:
                qp_v = QPhys[row] if HAS_Q_PHYS else q_i
                qpos_v = QPos[row] if HAS_Q_POS else q_i
                qseg_v = QSeg[row] if HAS_SEG else 0
                qact_v = 1
                if HAS_SEG:
                    if qseg_v < 0:
                        qact_v = 0
                if CAUSAL:
                    if HAS_Q_PHYS:
                        if qp_v < 0:
                            qact_v = 0
                    if HAS_Q_POS and (not HAS_KV_POS):
                        if qpos_v < 0:
                            qact_v = 0
                meta_sh[0] = qp_v
                meta_sh[1] = qpos_v
                meta_sh[2] = qseg_v
                meta_sh[3] = qact_v
                meta_sh[4] = 0
                meta_sh[5] = 0
            T.sync_threads()

            q_phys_val = meta_sh[0]
            q_pos_val = meta_sh[1]
            q_seg_val = meta_sh[2]
            q_active = meta_sh[3]

            for idx in T.serial(T.ceildiv(BH, THR)):
                h = idx * THR + tid
                if h < BH:
                    qh = q_head_base + h
                    hs = T.min(qh, HQ - 1)
                    lse_v = LSE[row, hs]
                    ok_h = (q_active != 0) & (qh < q_head_limit) & (qh < HQ) & (lse_v > neg_thresh)
                    LSE_sh[h] = T.if_then_else(ok_h, lse_v, 0.0)
                    Delta_sh[h] = T.if_then_else(ok_h, Delta[row, hs], 0.0)
                    lse_ok_sh[h] = T.if_then_else(ok_h, 1, 0)

            T.clear(dQ_acc)

            for _q in T.serial(q_active):
                if use_vec_bf16_k:
                    for h, d in T.Parallel(BH, D_PAD):
                        qh = q_head_base + h
                        h_ok = (qh < q_head_limit) & (qh < HQ)
                        Q_sh[h, d] = T.if_then_else(h_ok, Q[row, T.min(qh, HQ - 1), d], T.Cast(ts, 0.0))
                else:
                    for idx in T.serial(q_flat_iters):
                        flat = idx * THR + tid
                        if flat < BH * D_PAD:
                            h = flat // D_PAD
                            d = flat - h * D_PAD
                            qh = q_head_base + h
                            if (qh < q_head_limit) & (qh < HQ) & (d < D):
                                Q_sh[h, d] = Q[row, qh, d]
                            else:
                                Q_sh[h, d] = T.Cast(ts, 0.0)
                if use_vec_bf16_v:
                    for h, d in T.Parallel(BH, DV_PAD):
                        qh = q_head_base + h
                        h_ok = (qh < q_head_limit) & (qh < HQ)
                        dO_sh[h, d] = T.if_then_else(h_ok, dO[row, T.min(qh, HQ - 1), d], T.Cast(ts, 0.0))
                else:
                    for idx in T.serial(do_flat_iters):
                        flat = idx * THR + tid
                        if flat < BH * DV_PAD:
                            h = flat // DV_PAD
                            d = flat - h * DV_PAD
                            qh = q_head_base + h
                            if (qh < q_head_limit) & (qh < HQ) & (d < DV):
                                dO_sh[h, d] = dO[row, qh, d]
                            else:
                                dO_sh[h, d] = T.Cast(ts, 0.0)
            T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 1: Selected blocks -> race-free dQ + exact FP32 dSte ONLY
            # ------------------------------------------------------------------
            for _work in T.serial(q_active):
                for c_idx in T.serial(static_num_chunks):
                    for idx in T.serial(chunk_blk_iters):
                        kp = idx * THR + tid
                        k_slot = c_idx * CHUNK_BLK + kp
                        in_k = k_slot < K_BLOCKS
                        st = BlockStarts[row, idx_h, T.min(k_slot, K_BUF - 1)]
                        ok_v = T.if_then_else(in_k & (st >= 0) & (st < KV), 1, 0)
                        if CHECK_CAUSAL_PHYS:
                            ok_v = T.if_then_else(st > q_phys_val, 0, ok_v)
                        if CHECK_CAUSAL_QPOS:
                            ok_v = T.if_then_else(st > q_pos_val, 0, ok_v)
                        if CHECK_CAUSAL_QI:
                            ok_v = T.if_then_else(st > q_i, 0, ok_v)
                        RawStarts_sh[kp] = T.if_then_else(ok_v != 0, st, -1)
                    T.sync_threads()

                    # All-thread parallel compaction (100% ThreadSync-safe: uniform read -> sync -> write -> sync).
                    cnt_v = 0
                    for s_k in T.serial(ITEMS_PER_THR):
                        cnt_v = cnt_v + T.if_then_else(RawStarts_sh[tid * ITEMS_PER_THR + s_k] >= 0, 1, 0)
                    T.sync_threads()
                    ChunkSum_sh[tid] = cnt_v
                    T.sync_threads()

                    base_v = 0
                    run_v = 0
                    for w_i in T.serial(THR):
                        cs_v = ChunkSum_sh[w_i]
                        base_v = base_v + T.if_then_else(w_i < tid, cs_v, 0)
                        run_v = run_v + cs_v
                    total_toks = run_v * BS

                    for s_k in T.serial(ITEMS_PER_THR):
                        kp_l = tid * ITEMS_PER_THR + s_k
                        st_v = RawStarts_sh[kp_l]
                        T.sync_threads()
                        if st_v >= 0:
                            c_slot = T.min(T.max(base_v, 0), CHUNK_PAD - 1)
                            ValidStarts_sh[c_slot] = st_v
                            ValidSlot_sh[c_slot] = c_idx * CHUNK_BLK + kp_l
                            base_v = base_v + 1
                        T.sync_threads()

                    num_tiles = T.ceildiv(total_toks, BN)
                    has_tiles = T.if_then_else(num_tiles > 0, 1, 0)
                    n_pairs = num_tiles // 2
                    has_odd = num_tiles - n_pairs * 2

                    for _pt in T.serial(has_tiles):
                        # Prologue: prepare Tok0 for tile 0 (100% uniform!).
                        for idx in T.serial(bn_iters):
                            j = idx * THR + tid
                            in_tok = (j < BN) & (j < total_toks)
                            t_safe = T.min(j, total_toks - 1)
                            b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                            r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                            safe_bloc = T.min(b_loc, CHUNK_PAD - 1)
                            tok_v = ValidStarts_sh[safe_bloc] + r_loc
                            ok_v = T.if_then_else(in_tok & (tok_v >= 0) & (tok_v < KV), 1, 0)
                            safe_tok_v = T.min(T.max(tok_v, 0), KV - 1)
                            if HAS_KEY_VALID:
                                ok_v = T.if_then_else(KeyValid[b, safe_tok_v] == 0, 0, ok_v)
                            if HAS_SEG:
                                kvseg_v = KVSeg[b, safe_tok_v]
                                ok_v = T.if_then_else((kvseg_v != q_seg_val) | (kvseg_v < 0), 0, ok_v)
                            if CHECK_CAUSAL_PHYS:
                                ok_v = T.if_then_else(tok_v > q_phys_val, 0, ok_v)
                            if CHECK_CAUSAL_KVPOS:
                                ok_v = T.if_then_else(KVPos[b, safe_tok_v] > q_pos_val, 0, ok_v)
                            if CHECK_CAUSAL_QPOS:
                                ok_v = T.if_then_else(tok_v > q_pos_val, 0, ok_v)
                            if CHECK_CAUSAL_QI:
                                ok_v = T.if_then_else(tok_v > q_i, 0, ok_v)
                            TokIdx0_sh[j] = T.if_then_else(in_tok, safe_tok_v, 0)
                            TokValid0_sh[j] = ok_v
                            TokSlot0_sh[j] = T.if_then_else(in_tok, ValidSlot_sh[safe_bloc], -1)
                        T.sync_threads()

                        # Pair-unrolled steady-state loop: 3 barriers/tile (down from 5!), Tok[next] overlapped.
                        for pair in T.serial(n_pairs):
                            t1_base = (pair * 2 + 1) * BN
                            t2_base = (pair * 2 + 2) * BN
                            has_t2 = T.if_then_else((pair * 2 + 2) < num_tiles, 1, 0)

                            # --- Step A: tile 2*pair (Tok0) ---
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    ok_vd = (TokValid0_sh[j] != 0) & (d < DV)
                                    d_safe = T.min(d, DV - 1)
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok_vd, V[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(
                                            ok_vd, V[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid0_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                                if HAS_STE:
                                    dS_f32_sh[h, j] = ds_val

                            # Overlap Tok1 prep (100% uniform!) before Barrier #2.
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                t_loc = t1_base + j
                                in_tok = (j < BN) & (t_loc < total_toks)
                                t_safe = T.min(t_loc, total_toks - 1)
                                b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                safe_bloc = T.min(b_loc, CHUNK_PAD - 1)
                                tok_v = ValidStarts_sh[safe_bloc] + r_loc
                                ok_v = T.if_then_else(in_tok & (tok_v >= 0) & (tok_v < KV), 1, 0)
                                safe_tok_v = T.min(T.max(tok_v, 0), KV - 1)
                                if HAS_KEY_VALID:
                                    ok_v = T.if_then_else(KeyValid[b, safe_tok_v] == 0, 0, ok_v)
                                if HAS_SEG:
                                    kvseg_v = KVSeg[b, safe_tok_v]
                                    ok_v = T.if_then_else((kvseg_v != q_seg_val) | (kvseg_v < 0), 0, ok_v)
                                if CHECK_CAUSAL_PHYS:
                                    ok_v = T.if_then_else(tok_v > q_phys_val, 0, ok_v)
                                if CHECK_CAUSAL_KVPOS:
                                    ok_v = T.if_then_else(KVPos[b, safe_tok_v] > q_pos_val, 0, ok_v)
                                if CHECK_CAUSAL_QPOS:
                                    ok_v = T.if_then_else(tok_v > q_pos_val, 0, ok_v)
                                if CHECK_CAUSAL_QI:
                                    ok_v = T.if_then_else(tok_v > q_i, 0, ok_v)
                                TokIdx1_sh[j] = T.if_then_else(in_tok, safe_tok_v, 0)
                                TokValid1_sh[j] = ok_v
                                TokSlot1_sh[j] = T.if_then_else(in_tok, ValidSlot_sh[safe_bloc], -1)
                            T.sync_threads()

                            # Direct 1-pass STE block reduction (zero ColSum_sh, zero extra barrier!).
                            if STE_ALIGNED:
                                for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                    bi = idx * THR + tid
                                    slot_b = TokSlot0_sh[T.min(bi * BS, BN - 1)]
                                    if (bi < blks_per_bn) & (slot_b >= 0):
                                        bsum_v = 0.0
                                        for r in T.serial(BS):
                                            col_j = bi * BS + r
                                            tv_f = T.if_then_else(TokValid0_sh[col_j] != 0, 1.0, 0.0)
                                            for h in T.serial(q_head_cnt):
                                                bsum_v = bsum_v + dS_f32_sh[h, col_j] * tv_f
                                        if bsum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                            if STE_UNALIGNED:
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    slot_b = TokSlot0_sh[j]
                                    if (j < BN) & (slot_b >= 0) & (TokValid0_sh[j] != 0):
                                        csum_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            csum_v = csum_v + dS_f32_sh[h, j]
                                        if csum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], csum_v)

                            T.gemm(dS_sh, K_sh, dQ_acc)
                            T.sync_threads()

                            # --- Step B: tile 2*pair+1 (Tok1) ---
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid1_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx1_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx1_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid1_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx1_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx1_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid1_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx1_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx1_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    ok_vd = (TokValid1_sh[j] != 0) & (d < DV)
                                    d_safe = T.min(d, DV - 1)
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx1_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok_vd, V[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(
                                            ok_vd, V[b, TokIdx1_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid1_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                                if HAS_STE:
                                    dS_f32_sh[h, j] = ds_val

                            for _t2p in T.serial(has_t2):
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    t_loc = t2_base + j
                                    in_tok = (j < BN) & (t_loc < total_toks)
                                    t_safe = T.min(t_loc, total_toks - 1)
                                    b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                    r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                    safe_bloc = T.min(b_loc, CHUNK_PAD - 1)
                                    tok_v = ValidStarts_sh[safe_bloc] + r_loc
                                    ok_v = T.if_then_else(in_tok & (tok_v >= 0) & (tok_v < KV), 1, 0)
                                    safe_tok_v = T.min(T.max(tok_v, 0), KV - 1)
                                    if HAS_KEY_VALID:
                                        ok_v = T.if_then_else(KeyValid[b, safe_tok_v] == 0, 0, ok_v)
                                    if HAS_SEG:
                                        kvseg_v = KVSeg[b, safe_tok_v]
                                        ok_v = T.if_then_else((kvseg_v != q_seg_val) | (kvseg_v < 0), 0, ok_v)
                                    if CHECK_CAUSAL_PHYS:
                                        ok_v = T.if_then_else(tok_v > q_phys_val, 0, ok_v)
                                    if CHECK_CAUSAL_KVPOS:
                                        ok_v = T.if_then_else(KVPos[b, safe_tok_v] > q_pos_val, 0, ok_v)
                                    if CHECK_CAUSAL_QPOS:
                                        ok_v = T.if_then_else(tok_v > q_pos_val, 0, ok_v)
                                    if CHECK_CAUSAL_QI:
                                        ok_v = T.if_then_else(tok_v > q_i, 0, ok_v)
                                    TokIdx0_sh[j] = T.if_then_else(in_tok, safe_tok_v, 0)
                                    TokValid0_sh[j] = ok_v
                                    TokSlot0_sh[j] = T.if_then_else(in_tok, ValidSlot_sh[safe_bloc], -1)
                            T.sync_threads()

                            if STE_ALIGNED:
                                for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                    bi = idx * THR + tid
                                    slot_b = TokSlot1_sh[T.min(bi * BS, BN - 1)]
                                    if (bi < blks_per_bn) & (slot_b >= 0):
                                        bsum_v = 0.0
                                        for r in T.serial(BS):
                                            col_j = bi * BS + r
                                            tv_f = T.if_then_else(TokValid1_sh[col_j] != 0, 1.0, 0.0)
                                            for h in T.serial(q_head_cnt):
                                                bsum_v = bsum_v + dS_f32_sh[h, col_j] * tv_f
                                        if bsum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                            if STE_UNALIGNED:
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    slot_b = TokSlot1_sh[j]
                                    if (j < BN) & (slot_b >= 0) & (TokValid1_sh[j] != 0):
                                        csum_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            csum_v = csum_v + dS_f32_sh[h, j]
                                        if csum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], csum_v)

                            T.gemm(dS_sh, K_sh, dQ_acc)
                            T.sync_threads()

                        # Trailing odd tile (always resides in Tok0).
                        for _odd in T.serial(has_odd):
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    ok_vd = (TokValid0_sh[j] != 0) & (d < DV)
                                    d_safe = T.min(d, DV - 1)
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok_vd, V[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(
                                            ok_vd, V[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid0_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                                if HAS_STE:
                                    dS_f32_sh[h, j] = ds_val
                            T.sync_threads()

                            if STE_ALIGNED:
                                for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                    bi = idx * THR + tid
                                    slot_b = TokSlot0_sh[T.min(bi * BS, BN - 1)]
                                    if (bi < blks_per_bn) & (slot_b >= 0):
                                        bsum_v = 0.0
                                        for r in T.serial(BS):
                                            col_j = bi * BS + r
                                            tv_f = T.if_then_else(TokValid0_sh[col_j] != 0, 1.0, 0.0)
                                            for h in T.serial(q_head_cnt):
                                                bsum_v = bsum_v + dS_f32_sh[h, col_j] * tv_f
                                        if bsum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                            if STE_UNALIGNED:
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    slot_b = TokSlot0_sh[j]
                                    if (j < BN) & (slot_b >= 0) & (TokValid0_sh[j] != 0):
                                        csum_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            csum_v = csum_v + dS_f32_sh[h, j]
                                        if csum_v != 0.0:
                                            T.atomic_add(dSte_out[row, idx_h, slot_b], csum_v)

                            T.gemm(dS_sh, K_sh, dQ_acc)
                            T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 2: Optional trailing tokens (tiny <= 3 tokens/query -> zero contention)
            # ------------------------------------------------------------------
            if HAS_TAILS:
                for _wt in T.serial(q_active):
                    for t_step in T.serial(tail_num_tiles):
                        tile_base = t_step * BN
                        t_lim = T.min(BN, T_TAIL - tile_base)
                        for idx in T.serial(bn_iters):
                            j = idx * THR + tid
                            t_loc = tile_base + j
                            in_tok = (j < BN) & (t_loc < T_TAIL)
                            tok_v = TailIndices[row, idx_h, T.min(t_loc, T_BUF - 1)]
                            ok_v = T.if_then_else(in_tok & (tok_v >= 0) & (tok_v < KV), 1, 0)
                            safe_tok_v = T.min(T.max(tok_v, 0), KV - 1)
                            if HAS_KEY_VALID:
                                ok_v = T.if_then_else(KeyValid[b, safe_tok_v] == 0, 0, ok_v)
                            if HAS_SEG:
                                kvseg_v = KVSeg[b, safe_tok_v]
                                ok_v = T.if_then_else((kvseg_v != q_seg_val) | (kvseg_v < 0), 0, ok_v)
                            if CHECK_CAUSAL_PHYS:
                                ok_v = T.if_then_else(tok_v > q_phys_val, 0, ok_v)
                            if CHECK_CAUSAL_KVPOS:
                                ok_v = T.if_then_else(KVPos[b, safe_tok_v] > q_pos_val, 0, ok_v)
                            if CHECK_CAUSAL_QPOS:
                                ok_v = T.if_then_else(tok_v > q_pos_val, 0, ok_v)
                            if CHECK_CAUSAL_QI:
                                ok_v = T.if_then_else(tok_v > q_i, 0, ok_v)
                            TokIdx0_sh[j] = T.if_then_else(in_tok, safe_tok_v, 0)
                            TokValid0_sh[j] = ok_v
                        T.sync_threads()

                        any_v = 0
                        for j in T.serial(t_lim):
                            any_v = any_v | TokValid0_sh[j]
                        has_tail_tile = T.if_then_else(any_v != 0, 1, 0)

                        for _ht in T.serial(has_tail_tile):
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    ok_vd = (TokValid0_sh[j] != 0) & (d < DV)
                                    d_safe = T.min(d, DV - 1)
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok_vd, V[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(
                                            ok_vd, V[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid0_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                                P_f32_sh[h, j] = p_val
                                dS_f32_sh[h, j] = ds_val
                            T.sync_threads()

                            T.gemm(dS_sh, K_sh, dQ_acc)

                            # Tiny tail dK/dV atomic accumulation reading L1-cached Q/dO so Q_sh/dO_sh stay swizzled!
                            for idx in T.serial(T.ceildiv(t_lim * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < t_lim * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if (TokValid0_sh[j] != 0) & (d < D):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            qh_t = T.min(q_head_base + h, HQ - 1)
                                            acc_v = acc_v + dS_f32_sh[h, j] * T.Cast(accum, Q[row, qh_t, d])
                                        if acc_v != 0.0:
                                            if use_int64_k:
                                                tk_i64 = T.Cast("int64", TokIdx0_sh[j])
                                                T.atomic_add(dK_out[b, tk_i64, kv_h, d], acc_v * scale_f)
                                            else:
                                                T.atomic_add(dK_out[b, TokIdx0_sh[j], kv_h, d], acc_v * scale_f)

                            for idx in T.serial(T.ceildiv(t_lim * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < t_lim * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    if (TokValid0_sh[j] != 0) & (d < DV):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            qh_t = T.min(q_head_base + h, HQ - 1)
                                            acc_v = acc_v + P_f32_sh[h, j] * T.Cast(accum, dO[row, qh_t, d])
                                        if acc_v != 0.0:
                                            if use_int64_v:
                                                tk_i64 = T.Cast("int64", TokIdx0_sh[j])
                                                T.atomic_add(dV_out[b, tk_i64, kv_h, d], acc_v)
                                            else:
                                                T.atomic_add(dV_out[b, TokIdx0_sh[j], kv_h, d], acc_v)
                            T.sync_threads()

            # Epilogue: write scaled race-free dQ
            for h, d in T.Parallel(BH, D_PAD):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ) & (d < D):
                    dQ[row, qh, d] = T.Cast(ts, dQ_acc[h, d] * scale_f)

    return qsa_block_sparse_bwd_dq_dste


def make_qsa_inv_count_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    idx_heads: int,
    k_blocks: int,
    block_size: int,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_segments: bool,
):
    """Build warp-parallel zero-atomic per-chunk 32-token KV-tile query histogram ``@T.prim_func``.

    Grid: ``(NUM_CHUNKS, B * HIDX)`` (swapped if ``B * HIDX > 65535``), ``threads = 32``.
    Each warp owns one query chunk with epoch-stamped ``Seen_sh`` (zero per-query clears,
    zero bitmask arithmetic, zero integer division for ``block_size <= 32``).

    Buffer contract (``out_idx=None``):
        Inputs: ``(BlockStarts, QPos, QPhys, QSeg)``
        Outputs: ``(ChunkCounts,)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HIDX = int(idx_heads)
    B_IDX = B * HIDX
    K_BLOCKS = int(k_blocks)
    BS = int(block_size)

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_SEG = bool(has_segments)

    QPOS_R = R if HAS_Q_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    SEG_R = R if HAS_SEG else 1

    TILES, NUM_CHUNKS, Q_CHUNK, _max_pairs = inv_index_layout(QL, KV, K_BLOCKS, BS)
    THR = 32
    TILES_PAD = _align_to(TILES, THR)
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K_BLOCKS + BLK_TILE - 1) // BLK_TILE
    TILE_ITERS = (TILES + THR - 1) // THR
    FAST_SMALL_BS = BS <= INV_TILE_K

    swap_grid = B_IDX > 65535
    grid_x = B_IDX if swap_grid else NUM_CHUNKS
    grid_y = NUM_CHUNKS if swap_grid else B_IDX

    @T.prim_func
    def qsa_inv_count(
        BlockStarts: T.Tensor((R, HIDX, K_BLOCKS), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        ChunkCounts: T.Tensor((B_IDX, NUM_CHUNKS, TILES), "int32"),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                bi = bx
                chunk_id = by
            else:
                chunk_id = bx
                bi = by
            tid = T.get_thread_binding(0)
            b = bi // HIDX
            idx_h = bi - b * HIDX

            _opt_ref = T.alloc_fragment((1,), "int32")
            if not HAS_Q_POS:
                _opt_ref[0] = QPos[0]
            if not HAS_Q_PHYS:
                _opt_ref[0] = QPhys[0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]

            Cnt_sh = T.alloc_shared((TILES_PAD,), "int32")
            Seen_sh = T.alloc_shared((TILES_PAD,), "int32")
            Starts_sh = T.alloc_shared((BLK_TILE,), "int32")
            meta_sh = T.alloc_shared((32,), "int32")

            qlim_v = T.alloc_var("int32")
            qact_v = T.alloc_var("int32")
            st_v = T.alloc_var("int32")
            bend_v = T.alloc_var("int32")
            t0_v = T.alloc_var("int32")
            t1_v = T.alloc_var("int32")
            nspan_v = T.alloc_var("int32")
            t_v = T.alloc_var("int32")

            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    Cnt_sh[t] = 0
                    Seen_sh[t] = -1
            T.sync_threads()

            q_start = chunk_id * Q_CHUNK
            q_end = T.min(q_start + Q_CHUNK, QL)
            q_cnt = T.max(0, q_end - q_start)

            for dq in T.serial(q_cnt):
                q_i = q_start + dq
                row = b * QL + q_i
                if tid == 0:
                    qlim_v = KV - 1
                    qact_v = 1
                    if HAS_SEG:
                        if QSeg[row] < 0:
                            qact_v = 0
                    if CAUSAL:
                        if HAS_Q_PHYS:
                            qlim_v = T.min(qlim_v, QPhys[row])
                            if QPhys[row] < 0:
                                qact_v = 0
                        if HAS_Q_POS and (not HAS_KV_POS):
                            qlim_v = T.min(qlim_v, QPos[row])
                            if QPos[row] < 0:
                                qact_v = 0
                        elif (not HAS_Q_POS) and (not HAS_Q_PHYS):
                            qlim_v = T.min(qlim_v, q_i)
                    meta_sh[0] = qlim_v
                    meta_sh[1] = qact_v
                T.sync_threads()

                q_lim_c = meta_sh[0]
                q_act_c = meta_sh[1]
                for _qa in T.serial(q_act_c):
                    for bc in T.serial(BLK_CHUNKS):
                        base_k = bc * BLK_TILE
                        k_len = T.min(BLK_TILE, K_BLOCKS - base_k)
                        for ld in T.serial(BLK_LOAD_ITERS):
                            kp = ld * THR + tid
                            if kp < k_len:
                                st_v = BlockStarts[row, idx_h, base_k + kp]
                                Starts_sh[kp] = T.if_then_else((st_v >= 0) & (st_v <= q_lim_c), st_v, -1)
                            else:
                                Starts_sh[kp] = -1
                        T.sync_threads()

                        # Lane-partitioned epoch-stamped count (zero atomics, zero races, 100% bank-free).
                        if FAST_SMALL_BS:
                            for k in T.serial(k_len):
                                st_v = Starts_sh[k]
                                if st_v >= 0:
                                    bend_v = T.min(st_v + BS - 1, q_lim_c)
                                    t0_v = st_v >> INV_TILE_SHIFT
                                    t1_v = bend_v >> INV_TILE_SHIFT
                                    if ((t0_v & 31) == tid) & (t0_v >= 0) & (t0_v < TILES):
                                        if Seen_sh[t0_v] != dq:
                                            Seen_sh[t0_v] = dq
                                            Cnt_sh[t0_v] = Cnt_sh[t0_v] + 1
                                    if (t1_v != t0_v) & ((t1_v & 31) == tid) & (t1_v >= 0) & (t1_v < TILES):
                                        if Seen_sh[t1_v] != dq:
                                            Seen_sh[t1_v] = dq
                                            Cnt_sh[t1_v] = Cnt_sh[t1_v] + 1
                        else:
                            for k in T.serial(k_len):
                                st_v = Starts_sh[k]
                                if st_v >= 0:
                                    bend_v = T.min(st_v + BS - 1, q_lim_c)
                                    t0_v = st_v >> INV_TILE_SHIFT
                                    t1_v = bend_v >> INV_TILE_SHIFT
                                    nspan_v = t1_v - t0_v + 1
                                    for dt in T.serial(nspan_v):
                                        t_v = t0_v + dt
                                        if ((t_v & 31) == tid) & (t_v >= 0) & (t_v < TILES):
                                            if Seen_sh[t_v] != dq:
                                                Seen_sh[t_v] = dq
                                                Cnt_sh[t_v] = Cnt_sh[t_v] + 1
                        T.sync_threads()

            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    ChunkCounts[bi, chunk_id, t] = Cnt_sh[t]

    return qsa_inv_count


def make_qsa_inv_scan_prim_func(
    *,
    batch_idx: int,
    num_chunks: int,
    tiles: int,
):
    """Build zero-atomic prefix scan over chunk counts ``@T.prim_func``.

    Grid: ``(B_IDX,)``, ``threads = 512`` when ``tiles >= 512`` else ``256``.

    Buffer contract (``out_idx=None``):
        Inputs: ``(ChunkCounts,)``
        Outputs: ``(TileOffsets, ChunkOffsets)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    B_IDX = int(batch_idx)
    NC = int(num_chunks)
    TILES = int(tiles)
    THR = 512 if TILES >= 512 else 256
    TILES_PAD = _align_to(TILES, THR)
    TILE_ITERS = (TILES + THR - 1) // THR
    SLICE = (TILES + THR - 1) // THR

    @T.prim_func
    def qsa_inv_scan(
        ChunkCounts: T.Tensor((B_IDX, NC, TILES), "int32"),
        TileOffsets: T.Tensor((B_IDX, TILES + 1), "int32"),
        ChunkOffsets: T.Tensor((B_IDX, NC, TILES), "int32"),
    ):
        with T.Kernel(B_IDX, threads=THR) as bi:
            tid = T.get_thread_binding(0)

            Tot_sh = T.alloc_shared((TILES_PAD,), "int32")
            Off_sh = T.alloc_shared((TILES_PAD,), "int32")
            BlockSum_sh = T.alloc_shared((THR,), "int32")
            BlockBase_sh = T.alloc_shared((THR,), "int32")

            tot_v = T.alloc_var("int32")
            cc_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")

            # Pass 1: per-tile prefix across chunks + total count per tile.
            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    tot_v = 0
                    for c in T.serial(NC):
                        cc_v = ChunkCounts[bi, c, t]
                        ChunkOffsets[bi, c, t] = tot_v
                        tot_v = tot_v + cc_v
                    Tot_sh[t] = tot_v
            T.sync_threads()

            # Pass 2: hierarchical THR-thread exclusive prefix sum over Tot_sh[0..TILES-1].
            tot_v = 0
            for s in T.serial(SLICE):
                t = tid * SLICE + s
                if t < TILES:
                    tot_v = tot_v + Tot_sh[t]
            BlockSum_sh[tid] = tot_v
            T.sync_threads()

            if tid == 0:
                run_v = 0
                for j in T.serial(THR):
                    BlockBase_sh[j] = run_v
                    run_v = run_v + BlockSum_sh[j]
                TileOffsets[bi, TILES] = run_v
            T.sync_threads()

            run_v = BlockBase_sh[tid]
            for s in T.serial(SLICE):
                t = tid * SLICE + s
                if t < TILES:
                    Off_sh[t] = run_v
                    TileOffsets[bi, t] = run_v
                    run_v = run_v + Tot_sh[t]
            T.sync_threads()

            # Pass 3: add global tile base to every chunk cursor.
            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    base_v = Off_sh[t]
                    for c in T.serial(NC):
                        ChunkOffsets[bi, c, t] = ChunkOffsets[bi, c, t] + base_v

    return qsa_inv_scan


def make_qsa_inv_scatter_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    idx_heads: int,
    k_blocks: int,
    block_size: int,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_segments: bool,
):
    """Build warp-parallel zero-atomic deterministic ascending-``q`` scatter ``@T.prim_func``.

    Grid: ``(NUM_CHUNKS, B * HIDX)`` (swapped if ``B * HIDX > 65535``), ``threads = 32``.
    Emits exact 32-bit token masks ``OutMask`` for each active ``(q, kv_tile)`` pair with
    division-free bitshift fast path for ``block_size <= 32`` and lazy touched-tile SMEM clearing.

    Buffer contract (``out_idx=None``):
        Inputs: ``(BlockStarts, QPos, QPhys, QSeg, ChunkOffsets)``
        Outputs: ``(OutQIdx, OutMask)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HIDX = int(idx_heads)
    B_IDX = B * HIDX
    K_BLOCKS = int(k_blocks)
    BS = int(block_size)

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_SEG = bool(has_segments)

    QPOS_R = R if HAS_Q_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    SEG_R = R if HAS_SEG else 1

    TILES, NUM_CHUNKS, Q_CHUNK, MAX_PAIRS = inv_index_layout(QL, KV, K_BLOCKS, BS)
    THR = 32
    TILES_PAD = _align_to(TILES, THR)
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K_BLOCKS + BLK_TILE - 1) // BLK_TILE
    TILE_ITERS = (TILES + THR - 1) // THR
    FAST_SMALL_BS = BS <= INV_TILE_K
    use_int64_pairs = (B_IDX * MAX_PAIRS) >= (1 << 30)

    swap_grid = B_IDX > 65535
    grid_x = B_IDX if swap_grid else NUM_CHUNKS
    grid_y = NUM_CHUNKS if swap_grid else B_IDX

    @T.prim_func
    def qsa_inv_scatter(
        BlockStarts: T.Tensor((R, HIDX, K_BLOCKS), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        ChunkOffsets: T.Tensor((B_IDX, NUM_CHUNKS, TILES), "int32"),
        OutQIdx: T.Tensor((B_IDX, MAX_PAIRS), "int32"),
        OutMask: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                bi = bx
                chunk_id = by
            else:
                chunk_id = bx
                bi = by
            tid = T.get_thread_binding(0)
            b = bi // HIDX
            idx_h = bi - b * HIDX

            _opt_ref = T.alloc_fragment((1,), "int32")
            if not HAS_Q_POS:
                _opt_ref[0] = QPos[0]
            if not HAS_Q_PHYS:
                _opt_ref[0] = QPhys[0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]

            Cur_sh = T.alloc_shared((TILES_PAD,), "int32")
            Mask_sh = T.alloc_shared((TILES_PAD,), "int64")
            Starts_sh = T.alloc_shared((BLK_TILE,), "int32")
            meta_sh = T.alloc_shared((32,), "int32")

            qlim_v = T.alloc_var("int32")
            qact_v = T.alloc_var("int32")
            st_v = T.alloc_var("int32")
            bend_v = T.alloc_var("int32")
            t0_v = T.alloc_var("int32")
            t1_v = T.alloc_var("int32")
            nspan_v = T.alloc_var("int32")
            t_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            span_v = T.alloc_var("int32")
            bits_v = T.alloc_var("uint64")
            mv_v = T.alloc_var("int64")
            pos_v = T.alloc_var("int32")

            all_ones64 = (T.Cast("uint64", 0xFFFFFFFF) << T.Cast("uint64", 32)) | T.Cast("uint64", 0xFFFFFFFF)

            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    Cur_sh[t] = ChunkOffsets[bi, chunk_id, t]
                    Mask_sh[t] = T.Cast("int64", 0)
            T.sync_threads()

            q_start = chunk_id * Q_CHUNK
            q_end = T.min(q_start + Q_CHUNK, QL)
            q_cnt = T.max(0, q_end - q_start)

            for dq in T.serial(q_cnt):
                q_i = q_start + dq
                row = b * QL + q_i
                if tid == 0:
                    qlim_v = KV - 1
                    qact_v = 1
                    if HAS_SEG:
                        if QSeg[row] < 0:
                            qact_v = 0
                    if CAUSAL:
                        if HAS_Q_PHYS:
                            qlim_v = T.min(qlim_v, QPhys[row])
                            if QPhys[row] < 0:
                                qact_v = 0
                        if HAS_Q_POS and (not HAS_KV_POS):
                            qlim_v = T.min(qlim_v, QPos[row])
                            if QPos[row] < 0:
                                qact_v = 0
                        elif (not HAS_Q_POS) and (not HAS_Q_PHYS):
                            qlim_v = T.min(qlim_v, q_i)
                    meta_sh[0] = qlim_v
                    meta_sh[1] = qact_v
                T.sync_threads()

                q_lim_c = meta_sh[0]
                q_act_c = meta_sh[1]
                for _qa in T.serial(q_act_c):
                    for bc in T.serial(BLK_CHUNKS):
                        base_k = bc * BLK_TILE
                        k_len = T.min(BLK_TILE, K_BLOCKS - base_k)
                        for ld in T.serial(BLK_LOAD_ITERS):
                            kp = ld * THR + tid
                            if kp < k_len:
                                st_v = BlockStarts[row, idx_h, base_k + kp]
                                Starts_sh[kp] = T.if_then_else((st_v >= 0) & (st_v <= q_lim_c), st_v, -1)
                            else:
                                Starts_sh[kp] = -1
                        T.sync_threads()

                        if FAST_SMALL_BS:
                            for k in T.serial(k_len):
                                st_v = Starts_sh[k]
                                if st_v >= 0:
                                    bend_v = T.min(st_v + BS - 1, q_lim_c)
                                    t0_v = st_v >> INV_TILE_SHIFT
                                    t1_v = bend_v >> INV_TILE_SHIFT
                                    if ((t0_v & 31) == tid) & (t0_v >= 0) & (t0_v < TILES):
                                        lo_v = st_v & INV_TILE_MASK
                                        hi_v = T.if_then_else(t1_v == t0_v, bend_v & INV_TILE_MASK, INV_TILE_MASK)
                                        span_v = hi_v - lo_v + 1
                                        bits_v = T.if_then_else(
                                            span_v >= 64,
                                            all_ones64,
                                            (
                                                (T.Cast("uint64", 1) << T.Cast("uint64", span_v & 63))
                                                - T.Cast("uint64", 1)
                                            )
                                            << T.Cast("uint64", lo_v & 63),
                                        )
                                        Mask_sh[t0_v] = T.Cast("int64", T.Cast("uint64", Mask_sh[t0_v]) | bits_v)
                                    if (t1_v != t0_v) & ((t1_v & 31) == tid) & (t1_v >= 0) & (t1_v < TILES):
                                        span_v = (bend_v & INV_TILE_MASK) + 1
                                        bits_v = T.if_then_else(
                                            span_v >= 64,
                                            all_ones64,
                                            (T.Cast("uint64", 1) << T.Cast("uint64", span_v & 63)) - T.Cast("uint64", 1),
                                        )
                                        Mask_sh[t1_v] = T.Cast("int64", T.Cast("uint64", Mask_sh[t1_v]) | bits_v)
                        else:
                            for k in T.serial(k_len):
                                st_v = Starts_sh[k]
                                if st_v >= 0:
                                    bend_v = T.min(st_v + BS - 1, q_lim_c)
                                    t0_v = st_v >> INV_TILE_SHIFT
                                    t1_v = bend_v >> INV_TILE_SHIFT
                                    nspan_v = t1_v - t0_v + 1
                                    for dt in T.serial(nspan_v):
                                        t_v = t0_v + dt
                                        if ((t_v & 31) == tid) & (t_v >= 0) & (t_v < TILES):
                                            lo_v = T.max(st_v, t_v << INV_TILE_SHIFT) - (t_v << INV_TILE_SHIFT)
                                            hi_v = T.min(bend_v, (t_v << INV_TILE_SHIFT) + INV_TILE_MASK) - (
                                                t_v << INV_TILE_SHIFT
                                            )
                                            span_v = hi_v - lo_v + 1
                                            bits_v = T.if_then_else(
                                                span_v >= 64,
                                                all_ones64,
                                                (
                                                    (T.Cast("uint64", 1) << T.Cast("uint64", span_v & 63))
                                                    - T.Cast("uint64", 1)
                                                )
                                                << T.Cast("uint64", lo_v & 63),
                                            )
                                            Mask_sh[t_v] = T.Cast("int64", T.Cast("uint64", Mask_sh[t_v]) | bits_v)
                        T.sync_threads()

                    # Lane `tid` exclusively owns `t = idx * 32 + tid`: scatter + lazy clear.
                    for idx in T.serial(TILE_ITERS):
                        t = idx * THR + tid
                        if t < TILES:
                            mv_v = Mask_sh[t]
                            if mv_v != T.Cast("int64", 0):
                                pos_v = Cur_sh[t]
                                if pos_v < MAX_PAIRS:
                                    if use_int64_pairs:
                                        p64 = T.Cast("int64", pos_v)
                                        OutQIdx[bi, p64] = q_i
                                        OutMask[bi, p64] = mv_v
                                    else:
                                        OutQIdx[bi, pos_v] = q_i
                                        OutMask[bi, pos_v] = mv_v
                                    Cur_sh[t] = pos_v + 1
                                Mask_sh[t] = T.Cast("int64", 0)

    return qsa_inv_scatter


def make_qsa_block_sparse_bwd_dkv_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    head_dim: int,
    value_dim: int,
    max_pairs: int,
    has_tails: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
    block_m_qh: int = 64,
    threads: int = 256,
):
    """Build zero-atomic KV-centric Tensor-Core backward ``@T.prim_func`` for ``dK`` and ``dV``.

    Grid: ``(B * NUM_GROUPS, TILES)`` (swapped if ``B * NUM_GROUPS > 65535``), where each
    CTA owns one 32-token KV tile (~107 KiB SMEM -> 2 CTAs/SM / 16 warps/SM on B300) and
    streams its ascending attending queries from ``(TileOffsets, InvQIdx, InvMask)`` in
    full ``BQ_BATCH * G_CHUNK == BM_QH`` Tensor-Core MMA batches using power-of-two
    ``G_CHUNK = gcd(Q_PER_GROUP, BM_QH)`` and pre-expanded row tables for 128-bit
    vectorized ``Q``/``dO`` loads.

    Buffer contract (``out_idx=None``, ``input_output_aliases={15: 0, 16: 1}``):
        Inputs: ``(Q, K, V, dO, LSE, Delta, TileOffsets, InvQIdx, InvMask,
                  QPos, KVPos, QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in)``
        Outputs: ``(dK_out, dV_out)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HQ = int(num_heads)
    HKV = int(num_kv_heads)
    HIDX = int(idx_heads)
    B_IDX = B * HIDX
    D = int(head_dim)
    DV = int(value_dim)
    D_PAD = _align_head_dim(D)
    DV_PAD = _align_head_dim(DV)
    BN_KV = INV_TILE_K
    TILES = (KV + BN_KV - 1) // BN_KV
    MAX_PAIRS = int(max_pairs)

    HAS_TAILS = bool(has_tails)
    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    NEED_KV_POS = CAUSAL and HAS_KV_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_KEY_VALID = bool(has_key_valid)
    HAS_SEG = bool(has_segments)

    QPOS_R = R if HAS_Q_POS else 1
    KVPOS_B = B if HAS_KV_POS else 1
    KVPOS_K = KV if HAS_KV_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    KVAL_B = B if HAS_KEY_VALID else 1
    KVAL_K = KV if HAS_KEY_VALID else 1
    SEG_R = R if HAS_SEG else 1
    KVSEG_B = B if HAS_SEG else 1
    KVSEG_K = KV if HAS_SEG else 1

    NUM_GROUPS = math.lcm(HIDX, HKV)
    B_GRP = B * NUM_GROUPS
    Q_PER_GROUP = HQ // NUM_GROUPS
    KV_REPEAT = NUM_GROUPS // HKV
    IDX_REPEAT = NUM_GROUPS // HIDX

    BM_QH = int(block_m_qh)
    THR = int(threads)
    # Power-of-two G_CHUNK divides both Q_PER_GROUP and BM_QH -> 100% full BM_QH MMA rows
    # and zero integer division for both Qwen4-MoE (G=8 -> 8x8) and Qwen4-Exp (G=12 -> 16x4x3).
    G_CHUNK = math.gcd(Q_PER_GROUP, BM_QH)
    G_SHIFT = G_CHUNK.bit_length() - 1
    G_MASK = G_CHUNK - 1
    HEAD_SUBS = Q_PER_GROUP // G_CHUNK
    BQ_BATCH = BM_QH // G_CHUNK

    swap_grid = B_GRP > 65535
    grid_x = TILES if swap_grid else B_GRP
    grid_y = B_GRP if swap_grid else TILES

    d_aligned = D == D_PAD
    dv_aligned = DV == DV_PAD
    use_vec_bf16_k = d_aligned and (ts == "bfloat16")
    use_vec_bf16_v = dv_aligned and (ts == "bfloat16")
    use_int64_q = (R * HQ * D) >= (1 << 30)
    use_int64_do = (R * HQ * DV) >= (1 << 30)
    use_int64_k = (B * KV * HKV * D) >= (1 << 30)
    use_int64_v = (B * KV * HKV * DV) >= (1 << 30)
    use_int64_pairs = (B_IDX * MAX_PAIRS) >= (1 << 30)

    # Swizzle K_sh, V_sh (contiguous loads) and P_sh, dS_sh (register writes);
    # keep indirectly-gathered Q_sh and dO_sh unswizzled on SM100.
    swz_k = use_vec_bf16_k and _can_swizzle_2d(BN_KV, D_PAD, ts)
    swz_v = use_vec_bf16_v and _can_swizzle_2d(BN_KV, DV_PAD, ts)
    swz_p = _can_swizzle_2d(BM_QH, BN_KV, ts)
    if swz_k or swz_v or swz_p:
        from tilelang.layout import make_swizzled_layout

    k_flat_iters = (BN_KV * D_PAD + THR - 1) // THR
    v_flat_iters = (BN_KV * DV_PAD + THR - 1) // THR
    q_flat_iters = (BM_QH * D_PAD + THR - 1) // THR
    do_flat_iters = (BM_QH * DV_PAD + THR - 1) // THR

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_bwd_dkv(
        Q: T.Tensor((R, HQ, D), ts),
        K: T.Tensor((B, KV, HKV, D), ts),
        V: T.Tensor((B, KV, HKV, DV), ts),
        dO: T.Tensor((R, HQ, DV), ts),
        LSE: T.Tensor((R, HQ), accum),
        Delta: T.Tensor((R, HQ), accum),
        TileOffsets: T.Tensor((B_IDX, TILES + 1), "int32"),
        InvQIdx: T.Tensor((B_IDX, MAX_PAIRS), "int32"),
        InvMask: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        dK_in: T.Tensor((B, KV, HKV, D), accum),
        dV_in: T.Tensor((B, KV, HKV, DV), accum),
        dK_out: T.Tensor((B, KV, HKV, D), accum),
        dV_out: T.Tensor((B, KV, HKV, DV), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                kv_tile = bx
                bg = by
            else:
                bg = bx
                kv_tile = by
            tid = T.get_thread_binding(0)
            b = bg // NUM_GROUPS
            grp = bg - b * NUM_GROUPS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            bi = b * HIDX + idx_h
            k_base = kv_tile * BN_KV

            _dk_ref = T.alloc_fragment((1,), accum)
            _dv_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dK_in[0, 0, 0, 0]
            _dv_ref[0] = dV_in[0, 0, 0, 0]
            _opt_ref = T.alloc_fragment((1,), "int32")
            # QPhys and non-KVPos causal bounds are already enforced in InvMask.
            _opt_ref[0] = QPhys[0]
            if not NEED_KV_POS:
                _opt_ref[0] = QPos[0]
                _opt_ref[0] = KVPos[0, 0]
            if not HAS_KEY_VALID:
                _opt_ref[0] = KeyValid[0, 0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]
                _opt_ref[0] = KVSeg[0, 0]

            # 2D SMEM tiles first (4 KiB-aligned on Qwen4 -> ~106.8 KiB total -> 2 CTAs/SM on B300!).
            K_sh = T.alloc_shared((BN_KV, D_PAD), ts)
            V_sh = T.alloc_shared((BN_KV, DV_PAD), ts)
            Q_sh = T.alloc_shared((BM_QH, D_PAD), ts)
            dO_sh = T.alloc_shared((BM_QH, DV_PAD), ts)
            P_sh = T.alloc_shared((BM_QH, BN_KV), ts)
            dS_sh = T.alloc_shared((BM_QH, BN_KV), ts)

            # Compact 64-elem 1D SMEM metadata (256-512 B each -> ~3 KiB total; optional tables only loaded when active).
            RowSafeQR_sh = T.alloc_shared((64,), "int32")
            RowOk_sh = T.alloc_shared((64,), "int32")
            QMask_sh = T.alloc_shared((64,), "int64")
            LSE_sh = T.alloc_shared((64,), accum)
            Delta_sh = T.alloc_shared((64,), accum)
            LSEOk_sh = T.alloc_shared((64,), "int32")
            QPos_sh = T.alloc_shared((64,), "int32")
            KVPos_sh = T.alloc_shared((64,), "int32")
            KVValid_sh = T.alloc_shared((64,), "int32")
            QSeg_sh = T.alloc_shared((64,), "int32")
            KVSeg_sh = T.alloc_shared((64,), "int32")

            if swz_k:
                T.annotate_layout({K_sh: make_swizzled_layout(K_sh)})
            if swz_v:
                T.annotate_layout({V_sh: make_swizzled_layout(V_sh)})
            if swz_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})
                T.annotate_layout({dS_sh: make_swizzled_layout(dS_sh)})

            S_frag = T.alloc_fragment((BM_QH, BN_KV), accum)
            dP_frag = T.alloc_fragment((BM_QH, BN_KV), accum)
            dK_acc = T.alloc_fragment((BN_KV, D_PAD), accum)
            dV_acc = T.alloc_fragment((BN_KV, DV_PAD), accum)

            T.clear(dK_acc)
            T.clear(dV_acc)

            start_off = TileOffsets[bi, kv_tile]
            end_off = TileOffsets[bi, kv_tile + 1]
            n_pairs = T.max(0, end_off - start_off)
            has_work = T.if_then_else(n_pairs > 0, 1, 0)
            n_batches = T.ceildiv(n_pairs, BQ_BATCH)

            kv_ok_v = T.alloc_var("int32")

            # Load K_sh, V_sh, and optional KV metadata ONCE per CTA when tile has attending queries.
            for _w in T.serial(has_work):
                if HAS_KEY_VALID or NEED_KV_POS or HAS_SEG:
                    if tid < BN_KV:
                        tid_kv = T.min(tid, 63)
                        tok_k = k_base + tid
                        safe_tk = T.min(tok_k, KV - 1)
                        if HAS_KEY_VALID:
                            kv_ok_v = T.if_then_else(tok_k < KV, 1, 0)
                            if KeyValid[b, safe_tk] == 0:
                                kv_ok_v = 0
                            KVValid_sh[tid_kv] = kv_ok_v
                        if NEED_KV_POS:
                            KVPos_sh[tid_kv] = KVPos[b, safe_tk]
                        if HAS_SEG:
                            KVSeg_sh[tid_kv] = KVSeg[b, safe_tk]

                if use_vec_bf16_k:
                    for j, d in T.Parallel(BN_KV, D_PAD):
                        tok_k = k_base + j
                        ok_k = tok_k < KV
                        if use_int64_k:
                            tk = T.Cast("int64", T.min(tok_k, KV - 1))
                            K_sh[j, d] = T.if_then_else(ok_k, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                        else:
                            K_sh[j, d] = T.if_then_else(ok_k, K[b, T.min(tok_k, KV - 1), kv_h, d], T.Cast(ts, 0.0))
                else:
                    for idx in T.serial(k_flat_iters):
                        flat = idx * THR + tid
                        if flat < BN_KV * D_PAD:
                            j = flat // D_PAD
                            d = flat - j * D_PAD
                            tok_k = k_base + j
                            if (tok_k < KV) & (d < D):
                                if use_int64_k:
                                    K_sh[j, d] = K[b, T.Cast("int64", tok_k), kv_h, d]
                                else:
                                    K_sh[j, d] = K[b, tok_k, kv_h, d]
                            else:
                                K_sh[j, d] = T.Cast(ts, 0.0)

                if use_vec_bf16_v:
                    for j, d in T.Parallel(BN_KV, DV_PAD):
                        tok_k = k_base + j
                        ok_v_l = tok_k < KV
                        if use_int64_v:
                            tk = T.Cast("int64", T.min(tok_k, KV - 1))
                            V_sh[j, d] = T.if_then_else(ok_v_l, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                        else:
                            V_sh[j, d] = T.if_then_else(ok_v_l, V[b, T.min(tok_k, KV - 1), kv_h, d], T.Cast(ts, 0.0))
                else:
                    for idx in T.serial(v_flat_iters):
                        flat = idx * THR + tid
                        if flat < BN_KV * DV_PAD:
                            j = flat // DV_PAD
                            d = flat - j * DV_PAD
                            tok_k = k_base + j
                            if (tok_k < KV) & (d < DV):
                                if use_int64_v:
                                    V_sh[j, d] = V[b, T.Cast("int64", tok_k), kv_h, d]
                                else:
                                    V_sh[j, d] = V[b, tok_k, kv_h, d]
                            else:
                                V_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                # Stream attending queries in ascending order (maximizes B300 L2 reuse on Q/dO).
                for b_step in T.serial(n_batches):
                    p_base = start_off + b_step * BQ_BATCH
                    if tid < BM_QH:
                        tid_m = T.min(tid, 63)
                        ql_t = tid >> G_SHIFT
                        p_r = p_base + ql_t
                        if p_r < end_off:
                            if use_int64_pairs:
                                qi_r = InvQIdx[bi, T.Cast("int64", p_r)]
                            else:
                                qi_r = InvQIdx[bi, p_r]
                            RowSafeQR_sh[tid_m] = b * QL + qi_r
                            RowOk_sh[tid_m] = 1
                        else:
                            RowSafeQR_sh[tid_m] = 0
                            RowOk_sh[tid_m] = 0

                        if tid < BQ_BATCH:
                            p_cur = p_base + tid
                            if p_cur < end_off:
                                if use_int64_pairs:
                                    p64 = T.Cast("int64", p_cur)
                                    QMask_sh[tid_m] = InvMask[bi, p64]
                                    if NEED_KV_POS or HAS_SEG:
                                        qrow_l = b * QL + InvQIdx[bi, p64]
                                        if NEED_KV_POS:
                                            QPos_sh[tid_m] = QPos[qrow_l]
                                        if HAS_SEG:
                                            QSeg_sh[tid_m] = QSeg[qrow_l]
                                else:
                                    QMask_sh[tid_m] = InvMask[bi, p_cur]
                                    if NEED_KV_POS or HAS_SEG:
                                        qrow_l = b * QL + InvQIdx[bi, p_cur]
                                        if NEED_KV_POS:
                                            QPos_sh[tid_m] = QPos[qrow_l]
                                        if HAS_SEG:
                                            QSeg_sh[tid_m] = QSeg[qrow_l]
                            else:
                                QMask_sh[tid_m] = T.Cast("int64", 0)
                                if NEED_KV_POS:
                                    QPos_sh[tid_m] = -1
                                if HAS_SEG:
                                    QSeg_sh[tid_m] = -1
                    T.sync_threads()

                    for head_sub in T.serial(HEAD_SUBS):
                        q_head_base = grp * Q_PER_GROUP + head_sub * G_CHUNK

                        if tid < BM_QH:
                            tid_m = T.min(tid, 63)
                            if RowOk_sh[tid_m] != 0:
                                qh_t = T.min(q_head_base + (tid & G_MASK), HQ - 1)
                                qr_t = T.min(T.max(RowSafeQR_sh[tid_m], 0), R - 1)
                                lse_v = LSE[qr_t, qh_t]
                                ok_l = lse_v > neg_thresh
                                LSE_sh[tid_m] = T.if_then_else(ok_l, lse_v, 0.0)
                                Delta_sh[tid_m] = T.if_then_else(ok_l, Delta[qr_t, qh_t], 0.0)
                                LSEOk_sh[tid_m] = T.if_then_else(ok_l, 1, 0)
                            else:
                                LSE_sh[tid_m] = 0.0
                                Delta_sh[tid_m] = 0.0
                                LSEOk_sh[tid_m] = 0

                        if use_vec_bf16_k:
                            for r, d in T.Parallel(BM_QH, D_PAD):
                                qh = q_head_base + (r & G_MASK)
                                if use_int64_q:
                                    qr64 = T.Cast("int64", RowSafeQR_sh[r])
                                    Q_sh[r, d] = T.if_then_else(RowOk_sh[r] != 0, Q[qr64, qh, d], T.Cast(ts, 0.0))
                                else:
                                    Q_sh[r, d] = T.if_then_else(
                                        RowOk_sh[r] != 0, Q[RowSafeQR_sh[r], qh, d], T.Cast(ts, 0.0)
                                    )
                        else:
                            for idx in T.serial(q_flat_iters):
                                flat = idx * THR + tid
                                if flat < BM_QH * D_PAD:
                                    r = flat // D_PAD
                                    d = flat - r * D_PAD
                                    if (RowOk_sh[r] != 0) & (d < D):
                                        qh = q_head_base + (r & G_MASK)
                                        if use_int64_q:
                                            Q_sh[r, d] = Q[T.Cast("int64", RowSafeQR_sh[r]), qh, d]
                                        else:
                                            Q_sh[r, d] = Q[RowSafeQR_sh[r], qh, d]
                                    else:
                                        Q_sh[r, d] = T.Cast(ts, 0.0)

                        if use_vec_bf16_v:
                            for r, d in T.Parallel(BM_QH, DV_PAD):
                                qh = q_head_base + (r & G_MASK)
                                if use_int64_do:
                                    qr64 = T.Cast("int64", RowSafeQR_sh[r])
                                    dO_sh[r, d] = T.if_then_else(RowOk_sh[r] != 0, dO[qr64, qh, d], T.Cast(ts, 0.0))
                                else:
                                    dO_sh[r, d] = T.if_then_else(
                                        RowOk_sh[r] != 0, dO[RowSafeQR_sh[r], qh, d], T.Cast(ts, 0.0)
                                    )
                        else:
                            for idx in T.serial(do_flat_iters):
                                flat = idx * THR + tid
                                if flat < BM_QH * DV_PAD:
                                    r = flat // DV_PAD
                                    d = flat - r * DV_PAD
                                    if (RowOk_sh[r] != 0) & (d < DV):
                                        qh = q_head_base + (r & G_MASK)
                                        if use_int64_do:
                                            dO_sh[r, d] = dO[T.Cast("int64", RowSafeQR_sh[r]), qh, d]
                                        else:
                                            dO_sh[r, d] = dO[RowSafeQR_sh[r], qh, d]
                                    else:
                                        dO_sh[r, d] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                        T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                        for r, j in T.Parallel(BM_QH, BN_KV):
                            ql = r >> G_SHIFT
                            bit_on = (
                                (T.Cast("uint64", QMask_sh[ql]) >> T.Cast("uint64", j)) & T.Cast("uint64", 1)
                            ) != T.Cast("uint64", 0)
                            vis_base = (LSEOk_sh[r] != 0) & bit_on
                            vis_kv = (vis_base & (KVValid_sh[j] != 0)) if HAS_KEY_VALID else vis_base
                            vis_seg = (
                                vis_kv & (KVSeg_sh[j] == QSeg_sh[ql]) & (KVSeg_sh[j] >= 0) & (QSeg_sh[ql] >= 0)
                                if HAS_SEG
                                else vis_kv
                            )
                            vis_all = (vis_seg & (KVPos_sh[j] <= QPos_sh[ql])) if NEED_KV_POS else vis_seg
                            p_val = T.if_then_else(vis_all, T.exp2(S_frag[r, j] * scale_log2e - LSE_sh[r]), 0.0)
                            ds_val = p_val * (dP_frag[r, j] - Delta_sh[r])
                            P_sh[r, j] = T.Cast(ts, p_val)
                            dS_sh[r, j] = T.Cast(ts, ds_val)
                        T.sync_threads()

                        T.gemm(dS_sh, Q_sh, dK_acc, transpose_A=True)
                        T.gemm(P_sh, dO_sh, dV_acc, transpose_A=True)
                        T.sync_threads()

            # Epilogue: ZERO-ATOMIC direct write when KV_REPEAT == 1; single CTA-end atomic when KV_REPEAT > 1.
            if KV_REPEAT == 1:
                for j, d in T.Parallel(BN_KV, D_PAD):
                    tok_j = k_base + j
                    if (tok_j < KV) & (d < D):
                        if HAS_TAILS:
                            if use_int64_k:
                                tk = T.Cast("int64", tok_j)
                                dK_out[b, tk, kv_h, d] = dK_in[b, tk, kv_h, d] + dK_acc[j, d] * scale_f
                            else:
                                dK_out[b, tok_j, kv_h, d] = dK_in[b, tok_j, kv_h, d] + dK_acc[j, d] * scale_f
                        else:
                            if use_int64_k:
                                dK_out[b, T.Cast("int64", tok_j), kv_h, d] = dK_acc[j, d] * scale_f
                            else:
                                dK_out[b, tok_j, kv_h, d] = dK_acc[j, d] * scale_f
                for j, d in T.Parallel(BN_KV, DV_PAD):
                    tok_j = k_base + j
                    if (tok_j < KV) & (d < DV):
                        if HAS_TAILS:
                            if use_int64_v:
                                tk = T.Cast("int64", tok_j)
                                dV_out[b, tk, kv_h, d] = dV_in[b, tk, kv_h, d] + dV_acc[j, d]
                            else:
                                dV_out[b, tok_j, kv_h, d] = dV_in[b, tok_j, kv_h, d] + dV_acc[j, d]
                        else:
                            if use_int64_v:
                                dV_out[b, T.Cast("int64", tok_j), kv_h, d] = dV_acc[j, d]
                            else:
                                dV_out[b, tok_j, kv_h, d] = dV_acc[j, d]
            else:
                for j, d in T.Parallel(BN_KV, D_PAD):
                    tok_j = k_base + j
                    if (tok_j < KV) & (d < D):
                        if use_int64_k:
                            T.atomic_add(dK_out[b, T.Cast("int64", tok_j), kv_h, d], dK_acc[j, d] * scale_f)
                        else:
                            T.atomic_add(dK_out[b, tok_j, kv_h, d], dK_acc[j, d] * scale_f)
                for j, d in T.Parallel(BN_KV, DV_PAD):
                    tok_j = k_base + j
                    if (tok_j < KV) & (d < DV):
                        if use_int64_v:
                            T.atomic_add(dV_out[b, T.Cast("int64", tok_j), kv_h, d], dV_acc[j, d])
                        else:
                            T.atomic_add(dV_out[b, tok_j, kv_h, d], dV_acc[j, d])

    return qsa_block_sparse_bwd_dkv
