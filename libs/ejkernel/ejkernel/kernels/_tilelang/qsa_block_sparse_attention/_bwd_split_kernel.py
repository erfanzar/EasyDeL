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
INV_TILE_K_128 = 128
INV_TILE_SHIFT_128 = 7
INV_TILE_MASK_128 = INV_TILE_K_128 - 1
INV_MAX_TILES = 4096


def inv_index_layout(
    q_len: int,
    kv_len: int,
    k_blocks: int,
    block_size: int,
    tile_k: int = INV_TILE_K,
) -> tuple[int, int, int, int]:
    """Return ``(tiles, num_chunks, q_chunk, max_pairs)`` for ``tile_k``-token KV tiles."""
    ql = int(q_len)
    kv = int(kv_len)
    kb = int(k_blocks)
    bs = int(block_size)
    tk = int(tile_k)
    tiles = (kv + tk - 1) // tk
    max_chunks = 2048 if tiles <= 1024 else 1024
    target_chunks = min(max_chunks, max(1, (ql + 15) // 16))
    q_chunk = max(1, (ql + target_chunks - 1) // target_chunks)
    num_chunks = max(1, (ql + q_chunk - 1) // q_chunk)
    max_tiles_per_blk = 1 if bs == 1 else ((bs - 1) // tk + 2)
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
    use_pipelined: bool = False,
    num_stages: int = 2,
):
    """Build query-centric Tensor-Core backward ``@T.prim_func`` for ``dQ``, ``dSte``, and tail ``dK/dV``.

    When ``use_pipelined=True`` (Hopper/Blackwell aligned BF16), runs a branch-free
    multi-stage ``T.Pipelined`` 128-bit ``cp.async`` loop over all strictly valid
    interior tiles with in-register ``T.reduce_sum(dim=0)`` STE reduction (zero
    ``dS_f32_sh`` bank conflicts, zero per-tile ``TokIdx`` tables, zero
    ``if_then_else`` on K/V loads), and splits scan / pipelined / remainder / tail
    phases into disjoint top-level loops so TVM aliases ``KV_rem_sh``, ``dS_f32_sh``,
    and ``P_f32_sh`` onto freed ``K_sh``/``V_sh`` SMEM with zero overhead.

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
    H_CAP = BH
    META_CAP = 16 if BH == 16 else 32
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)
    CHECK_TOK_MASKS = HAS_KEY_VALID or HAS_SEG or CHECK_CAUSAL_KVPOS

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
    STE_DIRECT = (IDX_REPEAT == 1) and (HEAD_SUBS == 1)
    blks_per_bn = BN // BS if (BS <= BN and (BN % BS) == 0) else 1

    USE_PIPELINED = (
        bool(use_pipelined)
        and use_vec_bf16_k
        and use_vec_bf16_v
        and (D_PAD == DV_PAD)
        and (K_BLOCKS > 0)
        and bs_is_pow2
        and (BS <= BN)
        and ((BN % BS) == 0)
    )
    NUM_STAGES = max(2, int(num_stages)) if USE_PIPELINED else 1

    # LayoutInference auto-swizzles staged [2, BN, D] buffers inside T.Pipelined;
    # only annotate non-pipelined 2D tiles.
    swz_q = use_vec_bf16_k and _can_swizzle_2d(BH, D_PAD, ts)
    swz_do = use_vec_bf16_v and _can_swizzle_2d(BH, DV_PAD, ts)
    swz_k = (not USE_PIPELINED) and use_vec_bf16_k and _can_swizzle_2d(BN, D_PAD, ts)
    swz_v = (not USE_PIPELINED) and use_vec_bf16_v and _can_swizzle_2d(BN, DV_PAD, ts)
    swz_rem = USE_PIPELINED and _can_swizzle_2d(BN, D_PAD, ts)
    swz_ds = _can_swizzle_2d(BH, BN, ts)
    if swz_q or swz_do or swz_k or swz_v or swz_rem or swz_ds:
        from tilelang.layout import make_swizzled_layout

    CHUNK_BLK = max(THR, 512 if K_BLOCKS > 256 else 256)
    CHUNK_PAD = CHUNK_BLK
    ITEMS_PER_THR = CHUNK_BLK // THR
    chunk_blk_iters = CHUNK_BLK // THR
    SCAN_W = 8 if THR >= 64 else THR
    SCAN_GRP = max(1, THR // SCAN_W)
    SCAN_GRP_CAP = max(32, SCAN_GRP)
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

            # 2D SMEM tiles first (1024B-aligned on SM100).
            Q_sh = T.alloc_shared((BH, D_PAD), ts)
            dO_sh = T.alloc_shared((BH, DV_PAD), ts)
            K_sh = T.alloc_shared((BN, D_PAD), ts)
            V_sh = T.alloc_shared((BN, DV_PAD), ts)
            if USE_PIPELINED:
                KV_rem_sh = T.alloc_shared((BN, D_PAD), ts)
            dS_sh = T.alloc_shared((BH, BN), ts)
            if HAS_TAILS:
                dS_f32_sh = T.alloc_shared((BH, BN), accum)
                P_f32_sh = T.alloc_shared((BH, BN), accum)

            meta_sh = T.alloc_shared((META_CAP,), "int32")
            if USE_PIPELINED:
                ScanBad_sh = T.alloc_shared((THR,), "int32")
                ScanLast_sh = T.alloc_shared((THR,), "int32")
            else:
                RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                if HAS_STE:
                    ValidSlot_sh = T.alloc_shared((CHUNK_PAD,), "int32")
                ChunkSum_sh = T.alloc_shared((THR,), "int32")
                ChunkOff_sh = T.alloc_shared((THR,), "int32")
                GrpSum_sh = T.alloc_shared((SCAN_GRP_CAP,), "int32")
            if HAS_STE:
                ColSum_sh = T.alloc_shared((BN,), accum)
            TokIdx0_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokValid0_sh = T.alloc_shared((TOK_CAP,), "int32")
            if HAS_STE:
                TokSlot0_sh = T.alloc_shared((TOK_CAP,), "int32")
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
            if swz_rem:
                T.annotate_layout({KV_rem_sh: make_swizzled_layout(KV_rem_sh)})
            if swz_ds:
                T.annotate_layout({dS_sh: make_swizzled_layout(dS_sh)})

            S_frag = T.alloc_fragment((BH, BN), accum)
            dP_frag = T.alloc_fragment((BH, BN), accum)
            dQ_acc = T.alloc_fragment((BH, D_PAD), accum)
            if HAS_STE:
                col_sum_frag = T.alloc_fragment((BN,), accum)

            b = row // QL
            q_i = row - b * QL
            grp = hg // HEAD_SUBS
            head_sub = hg - grp * HEAD_SUBS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            q_head_base = grp * Q_PER_GROUP + head_sub * BH
            q_head_limit = (grp + 1) * Q_PER_GROUP
            q_head_cnt = Q_PER_GROUP if HEAD_SUBS == 1 else T.min(BH, T.max(0, T.min(q_head_limit, HQ) - q_head_base))
            my_grp = tid // SCAN_W

            qp_v = T.alloc_var("int32")
            qpos_v = T.alloc_var("int32")
            qseg_v = T.alloc_var("int32")
            qact_v = T.alloc_var("int32")
            qlim_v = T.alloc_var("int32")
            my_bad_v = T.alloc_var("int32")
            my_last_v = T.alloc_var("int32")
            fb_v = T.alloc_var("int32")
            la_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            tok_v = T.alloc_var("int32")
            ok_v = T.alloc_var("int32")
            full_v = T.alloc_var("int32")
            safe_tok_v = T.alloc_var("int32")
            kvseg_v = T.alloc_var("int32")
            any_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")
            gsum_v = T.alloc_var("int32")
            bsum_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)

            if tid == 0:
                qp_v = QPhys[row] if HAS_Q_PHYS else q_i
                qpos_v = QPos[row] if HAS_Q_POS else q_i
                qseg_v = QSeg[row] if HAS_SEG else 0
                qact_v = 1
                qlim_v = KV - 1
                if HAS_SEG:
                    if qseg_v < 0:
                        qact_v = 0
                if CAUSAL:
                    if HAS_Q_PHYS:
                        qlim_v = T.min(qlim_v, qp_v)
                        if qp_v < 0:
                            qact_v = 0
                    if HAS_Q_POS and (not HAS_KV_POS):
                        qlim_v = T.min(qlim_v, qpos_v)
                        if qpos_v < 0:
                            qact_v = 0
                    if CHECK_CAUSAL_QI:
                        qlim_v = T.min(qlim_v, q_i)
                meta_sh[0] = qp_v
                meta_sh[1] = qpos_v
                meta_sh[2] = qseg_v
                meta_sh[3] = qact_v
                meta_sh[4] = qlim_v
                meta_sh[5] = 0
                meta_sh[6] = 0
                meta_sh[7] = 0
                meta_sh[8] = 0
            T.sync_threads()

            q_phys_val = meta_sh[0]
            q_pos_val = meta_sh[1]
            q_seg_val = meta_sh[2]
            q_active = meta_sh[3]
            q_lim_val = meta_sh[4]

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
            if USE_PIPELINED:
                # Step 0: Top-level parallel full-K_BLOCKS first_bad + last_any scan.
                # Kept at kernel scope so ScanBad_sh/ScanLast_sh die before Step 1.
                for _scan in T.serial(q_active):
                    my_bad_v = K_BLOCKS
                    my_last_v = -1
                    for s_it in T.serial(T.ceildiv(K_BLOCKS, THR)):
                        k_slot = s_it * THR + tid
                        if k_slot < K_BLOCKS:
                            st = BlockStarts[row, idx_h, k_slot]
                            in_rng = (st >= 0) & (st <= q_lim_val)
                            my_last_v = T.if_then_else(in_rng, T.max(my_last_v, k_slot), my_last_v)
                            full_v = T.if_then_else(in_rng & ((st + BS - 1) <= q_lim_val), 1, 0)
                            if CHECK_TOK_MASKS:
                                chk_t = T.if_then_else((my_bad_v == K_BLOCKS) & (full_v != 0), 1, 0)
                                for _ct in T.serial(chk_t):
                                    for r_b in T.serial(BS):
                                        tk_r = T.min(T.max(st + r_b, 0), KV - 1)
                                        if HAS_KEY_VALID:
                                            full_v = T.if_then_else(KeyValid[b, tk_r] == 0, 0, full_v)
                                        if HAS_SEG:
                                            kvseg_v = KVSeg[b, tk_r]
                                            full_v = T.if_then_else((kvseg_v != q_seg_val) | (kvseg_v < 0), 0, full_v)
                                        if CHECK_CAUSAL_KVPOS:
                                            full_v = T.if_then_else(KVPos[b, tk_r] > q_pos_val, 0, full_v)
                            my_bad_v = T.if_then_else((my_bad_v == K_BLOCKS) & (full_v == 0), k_slot, my_bad_v)
                    ScanBad_sh[tid] = my_bad_v
                    ScanLast_sh[tid] = my_last_v
                    T.sync_threads()

                    if tid == 0:
                        fb_v = K_BLOCKS
                        la_v = -1
                        for t_i in T.serial(THR):
                            fb_v = T.min(fb_v, ScanBad_sh[t_i])
                            la_v = T.max(la_v, ScanLast_sh[t_i])
                        nf_v = fb_v // blks_per_bn
                        hp_v = T.if_then_else(nf_v >= NUM_STAGES, 1, 0)
                        pb_v = T.if_then_else(hp_v != 0, nf_v * blks_per_bn, 0)
                        rb_v = T.max(0, (la_v + 1) - pb_v)
                        meta_sh[5] = nf_v
                        meta_sh[6] = hp_v
                        meta_sh[7] = pb_v
                        meta_sh[8] = rb_v
                    T.sync_threads()

                n_full_tiles = meta_sh[5]
                has_pipe = meta_sh[6]
                pipe_blks = meta_sh[7]
                rem_blks = meta_sh[8]

                # Step 1: Hot unbroken multi-stage T.Pipelined 128-bit cp.async + in-register STE.
                # Disjoint from Step 2 & Phase 2 so KV_rem_sh/dS_f32_sh/P_f32_sh reuse K_sh/V_sh SMEM.
                for _hp in T.serial(has_pipe):
                    for t_step in T.Pipelined(n_full_tiles, num_stages=NUM_STAGES):
                        for j, d in T.Parallel(BN, D_PAD):
                            slot_p = t_step * blks_per_bn + (j >> BS_SHIFT)
                            tk_i32 = BlockStarts[row, idx_h, slot_p] + (j & BS_MASK)
                            if use_int64_k:
                                K_sh[j, d] = K[b, T.Cast("int64", tk_i32), kv_h, d]
                            else:
                                K_sh[j, d] = K[b, tk_i32, kv_h, d]
                        for j, d in T.Parallel(BN, DV_PAD):
                            slot_p = t_step * blks_per_bn + (j >> BS_SHIFT)
                            tk_i32 = BlockStarts[row, idx_h, slot_p] + (j & BS_MASK)
                            if use_int64_v:
                                V_sh[j, d] = V[b, T.Cast("int64", tk_i32), kv_h, d]
                            else:
                                V_sh[j, d] = V[b, tk_i32, kv_h, d]

                        T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                        T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                        for h, j in T.Parallel(BH, BN):
                            p_val = T.if_then_else(
                                lse_ok_sh[h] != 0, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0
                            )
                            ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                            dS_sh[h, j] = T.Cast(ts, ds_val)
                            if HAS_STE:
                                dP_frag[h, j] = ds_val
                        if HAS_STE:
                            T.reduce_sum(dP_frag, col_sum_frag, dim=0, clear=True)
                            for j in T.Parallel(BN):
                                ColSum_sh[j] = col_sum_frag[j]
                        T.sync_threads()

                        T.gemm(dS_sh, K_sh, dQ_acc)

                        if STE_ALIGNED:
                            for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                bi = idx * THR + tid
                                bi_s = T.min(bi, blks_per_bn - 1)
                                slot_b = t_step * blks_per_bn + bi_s
                                bsum_v = 0.0
                                for r in T.serial(BS):
                                    bsum_v = bsum_v + ColSum_sh[T.min(bi_s * BS + r, BN - 1)]
                                if (bi < blks_per_bn) & (bsum_v != 0.0):
                                    if STE_DIRECT:
                                        dSte_out[row, idx_h, slot_b] = bsum_v
                                    else:
                                        T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                T.sync_threads()

                # Step 2: Exact masked remainder loop using single shared KV_rem_sh (V then K).
                rem_end = pipe_blks + rem_blks
                rem_tiles = T.ceildiv(rem_blks, blks_per_bn)
                for r_step in T.serial(rem_tiles):
                    b_tile_base = pipe_blks + r_step * blks_per_bn
                    for idx in T.serial(bn_iters):
                        j = idx * THR + tid
                        k_slot = b_tile_base + (j >> BS_SHIFT)
                        in_tok = (j < BN) & (k_slot < rem_end) & (k_slot < K_BLOCKS)
                        st_r = BlockStarts[row, idx_h, T.min(k_slot, K_BUF - 1)]
                        tok_v = st_r + (j & BS_MASK)
                        ok_v = T.if_then_else(in_tok & (st_r >= 0) & (tok_v >= 0) & (tok_v < KV), 1, 0)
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
                        TokIdx0_sh[j] = T.if_then_else(ok_v != 0, safe_tok_v, 0)
                        TokValid0_sh[j] = ok_v
                        if HAS_STE:
                            TokSlot0_sh[j] = T.if_then_else(in_tok & (st_r >= 0), k_slot, -1)
                    T.sync_threads()

                    any_v = 0
                    for j in T.serial(BN):
                        any_v = any_v | TokValid0_sh[j]
                    for _rt in T.serial(T.if_then_else(any_v != 0, 1, 0)):
                        for j, d in T.Parallel(BN, DV_PAD):
                            ok = TokValid0_sh[j] != 0
                            if use_int64_v:
                                tk = T.Cast("int64", TokIdx0_sh[j])
                                KV_rem_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                            else:
                                KV_rem_sh[j, d] = T.if_then_else(ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                        T.sync_threads()

                        T.gemm(dO_sh, KV_rem_sh, dP_frag, transpose_B=True, clear_accum=True)
                        T.sync_threads()

                        for j, d in T.Parallel(BN, D_PAD):
                            ok = TokValid0_sh[j] != 0
                            if use_int64_k:
                                tk = T.Cast("int64", TokIdx0_sh[j])
                                KV_rem_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                            else:
                                KV_rem_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                        T.sync_threads()

                        T.gemm(Q_sh, KV_rem_sh, S_frag, transpose_B=True, clear_accum=True)
                        for h, j in T.Parallel(BH, BN):
                            ok_hj = (lse_ok_sh[h] != 0) & (TokValid0_sh[j] != 0)
                            p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                            ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                            dS_sh[h, j] = T.Cast(ts, ds_val)
                            if HAS_STE:
                                dP_frag[h, j] = ds_val
                        if HAS_STE:
                            T.reduce_sum(dP_frag, col_sum_frag, dim=0, clear=True)
                            for j in T.Parallel(BN):
                                ColSum_sh[j] = col_sum_frag[j]
                        T.sync_threads()

                        if STE_ALIGNED:
                            for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                bi = idx * THR + tid
                                bi_s = T.min(bi, blks_per_bn - 1)
                                slot_b = TokSlot0_sh[T.min(bi_s * BS, BN - 1)]
                                bsum_v = 0.0
                                for r in T.serial(BS):
                                    bsum_v = bsum_v + ColSum_sh[T.min(bi_s * BS + r, BN - 1)]
                                if (bi < blks_per_bn) & (slot_b >= 0) & (bsum_v != 0.0):
                                    if STE_DIRECT:
                                        dSte_out[row, idx_h, slot_b] = bsum_v
                                    else:
                                        T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)

                        T.gemm(dS_sh, KV_rem_sh, dQ_acc)
                    T.sync_threads()
            else:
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

                        # Fast 2-level all-thread compaction of RawStarts_sh -> ValidStarts_sh / ValidSlot_sh.
                        cnt_v = 0
                        for s_k in T.serial(ITEMS_PER_THR):
                            rv = RawStarts_sh[tid * ITEMS_PER_THR + s_k]
                            cnt_v = cnt_v + T.if_then_else(rv >= 0, 1, 0)
                        ChunkSum_sh[tid] = cnt_v
                        T.sync_threads()

                        if tid < SCAN_GRP:
                            gsum_v = 0
                            for k_w in T.serial(SCAN_W):
                                ChunkOff_sh[tid * SCAN_W + k_w] = gsum_v
                                gsum_v = gsum_v + ChunkSum_sh[tid * SCAN_W + k_w]
                            GrpSum_sh[tid] = gsum_v
                        T.sync_threads()

                        base_v = ChunkOff_sh[tid]
                        run_v = 0
                        for g_i in T.serial(SCAN_GRP):
                            cs_v = GrpSum_sh[g_i]
                            base_v = base_v + T.if_then_else(g_i < my_grp, cs_v, 0)
                            run_v = run_v + cs_v

                        for s_k in T.serial(ITEMS_PER_THR):
                            kp_l = tid * ITEMS_PER_THR + s_k
                            st_v = RawStarts_sh[kp_l]
                            if st_v >= 0:
                                c_slot = T.min(T.max(base_v, 0), CHUNK_PAD - 1)
                                ValidStarts_sh[c_slot] = st_v
                                if HAS_STE:
                                    ValidSlot_sh[c_slot] = c_idx * CHUNK_BLK + kp_l
                                base_v = base_v + 1
                        T.sync_threads()

                        total_toks = run_v * BS
                        num_tiles = T.ceildiv(total_toks, BN)
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                t_loc = tile_base + j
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
                                if HAS_STE:
                                    TokSlot0_sh[j] = T.if_then_else(in_tok, ValidSlot_sh[safe_bloc], -1)
                            T.sync_threads()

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
                                    dP_frag[h, j] = ds_val
                            if HAS_STE:
                                T.reduce_sum(dP_frag, col_sum_frag, dim=0, clear=True)
                                for j in T.Parallel(BN):
                                    ColSum_sh[j] = col_sum_frag[j]
                            T.sync_threads()

                            if STE_ALIGNED:
                                for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                    bi = idx * THR + tid
                                    bi_s = T.min(bi, blks_per_bn - 1)
                                    slot_b = TokSlot0_sh[T.min(bi_s * BS, BN - 1)]
                                    if (bi < blks_per_bn) & (slot_b >= 0):
                                        bsum_v = 0.0
                                        for r in T.serial(BS):
                                            bsum_v = bsum_v + ColSum_sh[T.min(bi_s * BS + r, BN - 1)]
                                        if bsum_v != 0.0:
                                            if STE_DIRECT:
                                                dSte_out[row, idx_h, slot_b] = bsum_v
                                            else:
                                                T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                            if STE_UNALIGNED:
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    slot_b = TokSlot0_sh[j]
                                    if (j < BN) & (slot_b >= 0) & (ColSum_sh[j] != 0.0):
                                        T.atomic_add(dSte_out[row, idx_h, slot_b], ColSum_sh[j])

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
                            if USE_PIPELINED:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        KV_rem_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        KV_rem_sh[j, d] = T.if_then_else(
                                            ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                        )
                                T.sync_threads()
                                T.gemm(dO_sh, KV_rem_sh, dP_frag, transpose_B=True, clear_accum=True)
                                T.sync_threads()

                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        KV_rem_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        KV_rem_sh[j, d] = T.if_then_else(
                                            ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                        )
                                T.sync_threads()
                                T.gemm(Q_sh, KV_rem_sh, S_frag, transpose_B=True, clear_accum=True)

                                for h, j in T.Parallel(BH, BN):
                                    ok_hj = (lse_ok_sh[h] != 0) & (TokValid0_sh[j] != 0)
                                    p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                    ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                    dS_sh[h, j] = T.Cast(ts, ds_val)
                                    P_f32_sh[h, j] = p_val
                                    dS_f32_sh[h, j] = ds_val
                                T.sync_threads()
                                T.gemm(dS_sh, KV_rem_sh, dQ_acc)
                            else:
                                if use_vec_bf16_k:
                                    for j, d in T.Parallel(BN, D_PAD):
                                        ok = TokValid0_sh[j] != 0
                                        if use_int64_k:
                                            tk = T.Cast("int64", TokIdx0_sh[j])
                                            K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                        else:
                                            K_sh[j, d] = T.if_then_else(
                                                ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                            )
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
                                            V_sh[j, d] = T.if_then_else(
                                                ok, V[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                            )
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
    tile_k: int = INV_TILE_K,
):
    """Build warp-parallel zero-atomic per-chunk ``tile_k``-token KV-tile query histogram ``@T.prim_func``.

    Grid: ``(NUM_CHUNKS, B * HIDX)`` (swapped if ``B * HIDX > 65535``), ``threads = 32``.
    Each warp owns one query chunk with epoch-stamped ``Seen_sh`` (zero per-query clears,
    zero bitmask arithmetic, zero integer division for ``block_size <= tile_k``).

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
    TK = int(tile_k)
    assert TK > 0 and (TK & (TK - 1)) == 0, f"tile_k must be a power of two, got {TK}"
    TK_SHIFT = TK.bit_length() - 1

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_SEG = bool(has_segments)

    QPOS_R = R if HAS_Q_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    SEG_R = R if HAS_SEG else 1

    TILES, NUM_CHUNKS, Q_CHUNK, _max_pairs = inv_index_layout(QL, KV, K_BLOCKS, BS, tile_k=TK)
    THR = 32
    TILES_PAD = _align_to(TILES, THR)
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K_BLOCKS + BLK_TILE - 1) // BLK_TILE
    TILE_ITERS = (TILES + THR - 1) // THR
    FAST_SMALL_BS = BS <= TK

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
                                    t0_v = st_v >> TK_SHIFT
                                    t1_v = bend_v >> TK_SHIFT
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
                                    t0_v = st_v >> TK_SHIFT
                                    t1_v = bend_v >> TK_SHIFT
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
    use_pipelined: bool = False,
):
    """Build zero-atomic KV-centric Tensor-Core backward ``@T.prim_func`` for ``dK`` and ``dV``.

    Grid: ``(B * NUM_GROUPS, TILES)`` (swapped if ``B * NUM_GROUPS > 65535``), where each
    CTA owns one 64-token KV tile and streams its ascending attending queries from
    ``(TileOffsets, InvQIdx, InvMask)`` in full ``BQ_BATCH * G_CHUNK == BM_QH``
    Tensor-Core MMA batches using power-of-two ``G_CHUNK = gcd(Q_PER_GROUP, BM_QH)``.

    When ``use_pipelined=True`` (Hopper/Blackwell aligned BF16), flattens
    ``(b_step, head_sub)`` into one uninterrupted 2-stage ``T.Pipelined`` loop with
    unpredicated 128-bit ``cp.async`` loads into auto-swizzled ``[2, BM_QH, D]`` SMEM,
    a single reused ``P_dS_sh`` buffer (~204 KiB SMEM <= 216 KiB budget), and
    ``threads=256`` (8 warps/CTA -> 160 accum regs/thread, zero spills, matching
    SM100 FlashAttention ``D=256`` backward).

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

    USE_PIPELINED = bool(use_pipelined) and use_vec_bf16_k and use_vec_bf16_v

    # Swizzle K_sh, V_sh (contiguous loads) and P_dS_sh / P_sh / dS_sh;
    # inside T.Pipelined, LayoutInference auto-swizzles staged [2, BM_QH, D] Q_sh/dO_sh!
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

            # 2D SMEM tiles first (1024B-aligned on SM100).
            K_sh = T.alloc_shared((BN_KV, D_PAD), ts)
            V_sh = T.alloc_shared((BN_KV, DV_PAD), ts)
            Q_sh = T.alloc_shared((BM_QH, D_PAD), ts)
            dO_sh = T.alloc_shared((BM_QH, DV_PAD), ts)
            if USE_PIPELINED:
                P_dS_sh = T.alloc_shared((BM_QH, BN_KV), ts)
                LSE_sh = T.alloc_shared((BM_QH,), accum)
                Delta_sh = T.alloc_shared((BM_QH,), accum)
                RowMask_sh = T.alloc_shared((BM_QH,), "int64")
                if NEED_KV_POS:
                    QPos_sh = T.alloc_shared((BM_QH,), "int32")
                    KVPos_sh = T.alloc_shared((BN_KV,), "int32")
                if HAS_KEY_VALID:
                    KVValid_sh = T.alloc_shared((BN_KV,), "int32")
                if HAS_SEG:
                    QSeg_sh = T.alloc_shared((BM_QH,), "int32")
                    KVSeg_sh = T.alloc_shared((BN_KV,), "int32")
            else:
                P_sh = T.alloc_shared((BM_QH, BN_KV), ts)
                dS_sh = T.alloc_shared((BM_QH, BN_KV), ts)
                RowSafeQR_sh = T.alloc_shared((64,), "int32")
                RowOk_sh = T.alloc_shared((64,), "int32")
                QMask_sh = T.alloc_shared((64,), "int64")
                LSE_sh = T.alloc_shared((64,), accum)
                Delta_sh = T.alloc_shared((64,), accum)
                LSEOk_sh = T.alloc_shared((64,), "int32")
                if NEED_KV_POS:
                    QPos_sh = T.alloc_shared((64,), "int32")
                    KVPos_sh = T.alloc_shared((64,), "int32")
                if HAS_KEY_VALID:
                    KVValid_sh = T.alloc_shared((64,), "int32")
                if HAS_SEG:
                    QSeg_sh = T.alloc_shared((64,), "int32")
                    KVSeg_sh = T.alloc_shared((64,), "int32")

            if swz_k:
                T.annotate_layout({K_sh: make_swizzled_layout(K_sh)})
            if swz_v:
                T.annotate_layout({V_sh: make_swizzled_layout(V_sh)})
            if swz_p:
                if USE_PIPELINED:
                    T.annotate_layout({P_dS_sh: make_swizzled_layout(P_dS_sh)})
                else:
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
                        tid_kv = T.min(tid, BN_KV - 1)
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

                if USE_PIPELINED:
                    # Flattened 2-stage T.Pipelined loop (loop_steps >= 2; dummy step masked via RowMask_sh=0).
                    total_steps = n_batches * HEAD_SUBS
                    loop_steps = T.max(total_steps, 2)
                    for step in T.Pipelined(loop_steps, num_stages=2):
                        b_step = step if HEAD_SUBS == 1 else (step // HEAD_SUBS)
                        head_sub = 0 if HEAD_SUBS == 1 else (step - b_step * HEAD_SUBS)
                        p_base = start_off + b_step * BQ_BATCH
                        q_head_base = grp * Q_PER_GROUP + head_sub * G_CHUNK

                        for r, d in T.Parallel(BM_QH, D_PAD):
                            p_safe = T.min(p_base + (r >> G_SHIFT), end_off - 1)
                            qr = b * QL + (
                                InvQIdx[bi, T.Cast("int64", p_safe)] if use_int64_pairs else InvQIdx[bi, p_safe]
                            )
                            qh = q_head_base + (r & G_MASK)
                            if use_int64_q:
                                Q_sh[r, d] = Q[T.Cast("int64", qr), qh, d]
                            else:
                                Q_sh[r, d] = Q[qr, qh, d]

                        for r, d in T.Parallel(BM_QH, DV_PAD):
                            p_safe = T.min(p_base + (r >> G_SHIFT), end_off - 1)
                            qr = b * QL + (
                                InvQIdx[bi, T.Cast("int64", p_safe)] if use_int64_pairs else InvQIdx[bi, p_safe]
                            )
                            qh = q_head_base + (r & G_MASK)
                            if use_int64_do:
                                dO_sh[r, d] = dO[T.Cast("int64", qr), qh, d]
                            else:
                                dO_sh[r, d] = dO[qr, qh, d]

                        for r in T.Parallel(BM_QH):
                            p_cur = p_base + (r >> G_SHIFT)
                            in_p = (step < total_steps) & (p_cur < end_off)
                            p_safe = T.min(p_cur, end_off - 1)
                            qr = b * QL + (
                                InvQIdx[bi, T.Cast("int64", p_safe)] if use_int64_pairs else InvQIdx[bi, p_safe]
                            )
                            qh = q_head_base + (r & G_MASK)
                            lse_v = LSE[qr, qh]
                            ok_l = in_p & (lse_v > neg_thresh)
                            LSE_sh[r] = T.if_then_else(ok_l, lse_v, 0.0)
                            Delta_sh[r] = T.if_then_else(ok_l, Delta[qr, qh], 0.0)
                            raw_mask = InvMask[bi, T.Cast("int64", p_safe)] if use_int64_pairs else InvMask[bi, p_safe]
                            RowMask_sh[r] = T.if_then_else(ok_l, raw_mask, T.Cast("int64", 0))
                            if NEED_KV_POS:
                                QPos_sh[r] = T.if_then_else(ok_l, QPos[qr], -1)
                            if HAS_SEG:
                                QSeg_sh[r] = T.if_then_else(ok_l, QSeg[qr], -1)

                        T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)

                        for r, j in T.Parallel(BM_QH, BN_KV):
                            bit_on = (
                                (T.Cast("uint64", RowMask_sh[r]) >> T.Cast("uint64", j)) & T.Cast("uint64", 1)
                            ) != T.Cast("uint64", 0)
                            vis_kv = (bit_on & (KVValid_sh[j] != 0)) if HAS_KEY_VALID else bit_on
                            vis_seg = (
                                vis_kv & (KVSeg_sh[j] == QSeg_sh[r]) & (KVSeg_sh[j] >= 0) & (QSeg_sh[r] >= 0)
                                if HAS_SEG
                                else vis_kv
                            )
                            vis_all = (vis_seg & (KVPos_sh[j] <= QPos_sh[r])) if NEED_KV_POS else vis_seg
                            p_val = T.if_then_else(vis_all, T.exp2(S_frag[r, j] * scale_log2e - LSE_sh[r]), 0.0)
                            S_frag[r, j] = p_val
                            P_dS_sh[r, j] = T.Cast(ts, p_val)
                        T.sync_threads()

                        T.gemm(P_dS_sh, dO_sh, dV_acc, transpose_A=True)
                        T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)
                        T.sync_threads()

                        for r, j in T.Parallel(BM_QH, BN_KV):
                            P_dS_sh[r, j] = T.Cast(ts, S_frag[r, j] * (dP_frag[r, j] - Delta_sh[r]))
                        T.sync_threads()

                        T.gemm(P_dS_sh, Q_sh, dK_acc, transpose_A=True)
                else:
                    # Stream attending queries in ascending order (non-pipelined fallback for small GPUs / unaligned D).
                    for b_step in T.serial(n_batches):
                        p_base = start_off + b_step * BQ_BATCH
                        if tid < BM_QH:
                            tid_m = T.min(tid, 63)
                            ql_t = tid >> G_SHIFT
                            p_r = p_base + ql_t
                            if p_r < end_off:
                                qi_r = InvQIdx[bi, T.Cast("int64", p_r) if use_int64_pairs else p_r]
                                RowSafeQR_sh[tid_m] = b * QL + qi_r
                                RowOk_sh[tid_m] = 1
                            else:
                                RowSafeQR_sh[tid_m] = 0
                                RowOk_sh[tid_m] = 0

                        if tid < BQ_BATCH:
                            tid_q = T.min(tid, 63)
                            p_cur = p_base + tid
                            if p_cur < end_off:
                                p_idx = T.Cast("int64", p_cur) if use_int64_pairs else p_cur
                                QMask_sh[tid_q] = InvMask[bi, p_idx]
                                if NEED_KV_POS:
                                    QPos_sh[tid_q] = QPos[b * QL + InvQIdx[bi, p_idx]]
                                if HAS_SEG:
                                    QSeg_sh[tid_q] = QSeg[b * QL + InvQIdx[bi, p_idx]]
                            else:
                                QMask_sh[tid_q] = T.Cast("int64", 0)
                                if NEED_KV_POS:
                                    QPos_sh[tid_q] = -1
                                if HAS_SEG:
                                    QSeg_sh[tid_q] = -1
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


def make_qsa_inv_scatter_128_prim_func(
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
    """Build zero-atomic ascending-q 128-token KV-tile inverted-index scatter ``@T.prim_func``.

    Emits exact 128-bit per-query token masks split into ``(OutMaskLo, OutMaskHi)``
    (each ``int64``) so Blackwell SM100 TMEM ``bwd_dkv`` operates on 128-token KV tiles
    (cutting HBM ``Q + dO`` gather traffic ~1.68x vs 64-token tiles).

    Grid: ``(NUM_CHUNKS, B * HIDX)`` (swapped if ``B * HIDX > 65535``), ``threads = 32``.

    Buffer contract (``out_idx=None``):
        Inputs: ``(BlockStarts, QPos, QPhys, QSeg, ChunkOffsets)``
        Outputs: ``(OutQIdx, OutMaskLo, OutMaskHi)``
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

    TILES, NUM_CHUNKS, Q_CHUNK, MAX_PAIRS = inv_index_layout(QL, KV, K_BLOCKS, BS, tile_k=INV_TILE_K_128)
    THR = 32
    TILES_PAD = _align_to(TILES, THR)
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K_BLOCKS + BLK_TILE - 1) // BLK_TILE
    TILE_ITERS = (TILES + THR - 1) // THR
    FAST_SMALL_BS = BS <= INV_TILE_K_128
    use_int64_pairs = (B_IDX * MAX_PAIRS) >= (1 << 30)

    swap_grid = B_IDX > 65535
    grid_x = B_IDX if swap_grid else NUM_CHUNKS
    grid_y = NUM_CHUNKS if swap_grid else B_IDX

    @T.prim_func
    def qsa_inv_scatter_128(
        BlockStarts: T.Tensor((R, HIDX, K_BLOCKS), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        ChunkOffsets: T.Tensor((B_IDX, NUM_CHUNKS, TILES), "int32"),
        OutQIdx: T.Tensor((B_IDX, MAX_PAIRS), "int32"),
        OutMaskLo: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
        OutMaskHi: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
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
            MaskLo_sh = T.alloc_shared((TILES_PAD,), "int64")
            MaskHi_sh = T.alloc_shared((TILES_PAD,), "int64")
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
            span_lo_v = T.alloc_var("int32")
            span_hi_v = T.alloc_var("int32")
            lo_hi_v = T.alloc_var("int32")
            bits_lo_v = T.alloc_var("uint64")
            bits_hi_v = T.alloc_var("uint64")
            mv_lo_v = T.alloc_var("int64")
            mv_hi_v = T.alloc_var("int64")
            pos_v = T.alloc_var("int32")

            all_ones64 = (T.Cast("uint64", 0xFFFFFFFF) << T.Cast("uint64", 32)) | T.Cast("uint64", 0xFFFFFFFF)
            zero64 = T.Cast("uint64", 0)
            one64 = T.Cast("uint64", 1)

            for idx in T.serial(TILE_ITERS):
                t = idx * THR + tid
                if t < TILES:
                    Cur_sh[t] = ChunkOffsets[bi, chunk_id, t]
                    MaskLo_sh[t] = T.Cast("int64", 0)
                    MaskHi_sh[t] = T.Cast("int64", 0)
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
                                    t0_v = st_v >> INV_TILE_SHIFT_128
                                    t1_v = bend_v >> INV_TILE_SHIFT_128
                                    if ((t0_v & 31) == tid) & (t0_v >= 0) & (t0_v < TILES):
                                        lo_v = st_v & INV_TILE_MASK_128
                                        hi_v = T.if_then_else(
                                            t1_v == t0_v, bend_v & INV_TILE_MASK_128, INV_TILE_MASK_128
                                        )
                                        span_lo_v = T.min(hi_v, 63) - lo_v + 1
                                        bits_lo_v = T.if_then_else(
                                            lo_v < 64,
                                            T.if_then_else(
                                                span_lo_v >= 64,
                                                all_ones64,
                                                ((one64 << T.Cast("uint64", span_lo_v & 63)) - one64)
                                                << T.Cast("uint64", lo_v & 63),
                                            ),
                                            zero64,
                                        )
                                        lo_hi_v = T.max(lo_v, 64) - 64
                                        span_hi_v = (hi_v - 64) - lo_hi_v + 1
                                        bits_hi_v = T.if_then_else(
                                            hi_v >= 64,
                                            T.if_then_else(
                                                span_hi_v >= 64,
                                                all_ones64,
                                                ((one64 << T.Cast("uint64", span_hi_v & 63)) - one64)
                                                << T.Cast("uint64", lo_hi_v & 63),
                                            ),
                                            zero64,
                                        )
                                        t0_s = T.max(0, T.min(t0_v, TILES - 1))
                                        MaskLo_sh[t0_s] = T.Cast("int64", T.Cast("uint64", MaskLo_sh[t0_s]) | bits_lo_v)
                                        MaskHi_sh[t0_s] = T.Cast("int64", T.Cast("uint64", MaskHi_sh[t0_s]) | bits_hi_v)
                                    if (t1_v != t0_v) & ((t1_v & 31) == tid) & (t1_v >= 0) & (t1_v < TILES):
                                        hi_v = bend_v & INV_TILE_MASK_128
                                        span_lo_v = T.min(hi_v, 63) + 1
                                        bits_lo_v = T.if_then_else(
                                            span_lo_v >= 64,
                                            all_ones64,
                                            (one64 << T.Cast("uint64", span_lo_v & 63)) - one64,
                                        )
                                        span_hi_v = (hi_v - 64) + 1
                                        bits_hi_v = T.if_then_else(
                                            hi_v >= 64,
                                            T.if_then_else(
                                                span_hi_v >= 64,
                                                all_ones64,
                                                (one64 << T.Cast("uint64", span_hi_v & 63)) - one64,
                                            ),
                                            zero64,
                                        )
                                        t1_s = T.max(0, T.min(t1_v, TILES - 1))
                                        MaskLo_sh[t1_s] = T.Cast("int64", T.Cast("uint64", MaskLo_sh[t1_s]) | bits_lo_v)
                                        MaskHi_sh[t1_s] = T.Cast("int64", T.Cast("uint64", MaskHi_sh[t1_s]) | bits_hi_v)
                        else:
                            for k in T.serial(k_len):
                                st_v = Starts_sh[k]
                                if st_v >= 0:
                                    bend_v = T.min(st_v + BS - 1, q_lim_c)
                                    t0_v = st_v >> INV_TILE_SHIFT_128
                                    t1_v = bend_v >> INV_TILE_SHIFT_128
                                    nspan_v = t1_v - t0_v + 1
                                    for dt in T.serial(nspan_v):
                                        t_v = t0_v + dt
                                        if ((t_v & 31) == tid) & (t_v >= 0) & (t_v < TILES):
                                            lo_v = T.max(st_v, t_v << INV_TILE_SHIFT_128) - (t_v << INV_TILE_SHIFT_128)
                                            hi_v = T.min(bend_v, (t_v << INV_TILE_SHIFT_128) + INV_TILE_MASK_128) - (
                                                t_v << INV_TILE_SHIFT_128
                                            )
                                            span_lo_v = T.min(hi_v, 63) - lo_v + 1
                                            bits_lo_v = T.if_then_else(
                                                lo_v < 64,
                                                T.if_then_else(
                                                    span_lo_v >= 64,
                                                    all_ones64,
                                                    ((one64 << T.Cast("uint64", span_lo_v & 63)) - one64)
                                                    << T.Cast("uint64", lo_v & 63),
                                                ),
                                                zero64,
                                            )
                                            lo_hi_v = T.max(lo_v, 64) - 64
                                            span_hi_v = (hi_v - 64) - lo_hi_v + 1
                                            bits_hi_v = T.if_then_else(
                                                hi_v >= 64,
                                                T.if_then_else(
                                                    span_hi_v >= 64,
                                                    all_ones64,
                                                    ((one64 << T.Cast("uint64", span_hi_v & 63)) - one64)
                                                    << T.Cast("uint64", lo_hi_v & 63),
                                                ),
                                                zero64,
                                            )
                                            t_s = T.max(0, T.min(t_v, TILES - 1))
                                            MaskLo_sh[t_s] = T.Cast(
                                                "int64", T.Cast("uint64", MaskLo_sh[t_s]) | bits_lo_v
                                            )
                                            MaskHi_sh[t_s] = T.Cast(
                                                "int64", T.Cast("uint64", MaskHi_sh[t_s]) | bits_hi_v
                                            )
                        T.sync_threads()

                    # Lane `tid` exclusively owns `t = idx * 32 + tid`: scatter + lazy clear.
                    for idx in T.serial(TILE_ITERS):
                        t = idx * THR + tid
                        if t < TILES:
                            mv_lo_v = MaskLo_sh[t]
                            mv_hi_v = MaskHi_sh[t]
                            if (mv_lo_v != T.Cast("int64", 0)) | (mv_hi_v != T.Cast("int64", 0)):
                                pos_v = Cur_sh[t]
                                if pos_v < MAX_PAIRS:
                                    p_idx = T.Cast("int64", pos_v) if use_int64_pairs else pos_v
                                    OutQIdx[bi, p_idx] = q_i
                                    OutMaskLo[bi, p_idx] = mv_lo_v
                                    OutMaskHi[bi, p_idx] = mv_hi_v
                                    Cur_sh[t] = pos_v + 1
                                MaskLo_sh[t] = T.Cast("int64", 0)
                                MaskHi_sh[t] = T.Cast("int64", 0)

    return qsa_inv_scatter_128


def make_qsa_block_sparse_bwd_dkv_d256_sm100_tmem_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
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
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` 128-token KV-centric ``dK/dV`` ``@T.prim_func`` for ``D = 256``.

    Grid: ``(B * NUM_GROUPS, ceildiv(KV, 128))`` (swapped if ``B * NUM_GROUPS > 65535``),
    ``threads = 256``. Tailored for Blackwell SM100/SM103 (B200/B300) Qwen4-MoE (``G = 8``)
    and Qwen4-Exp (``G = 12``):

    - **128-token KV tiles (`BN = 128`, `BM = 64`, `D = 256 = 128 + 128`)**:
      Cuts attending ``(query, tile)`` pairs ~1.68x vs 64-token tiles, slashing HBM
      ``Q + dO`` gather traffic from ~163 GB -> ~97 GB (Qwen4-Exp) / ~109 GB -> ~65 GB
      (Qwen4-MoE) and matching Blackwell ``tcgen05`` 128-row TMEM natively.
    - **Full-group head packing (`G_CHUNK = Q_PER_GROUP` when `Q_PER_GROUP <= 64`)**:
      Packs 8 queries x 8 heads = 64 rows on Qwen4-MoE (`HQ=16, HKV=2, HIDX=1`) and
      5 queries x 12 heads = 60 rows on Qwen4-Exp (`HQ=24, HKV=2, HIDX=1`) with
      `HEAD_SUBS = 1`, reading 4-6 KiB contiguous HBM bursts per query and
      eliminating 3x redundant ``InvQIdx``/``InvMask`` loads vs ``G_CHUNK = 4``.
    - **208 KiB pure-2D SMEM + 512-col TMEM (zero register spills)**:
      ``K0/K1/V0/V1 (128 KiB) + Q0/Q1/dO0/dO1 (64 KiB) + PT_dST (16 KiB) = 208 KiB``
      (all >= 16 KiB, strict 1024B multiples) and ``dK0/dK1/dV_work/ST/dPT`` in TMEM
      (peak ~208 regs/thr << 255).
    - **Order-2 ``dK``-first HBM/``tcgen05`` overlap**:
      Hides ``dO0/dO1`` HBM gather behind ``ST = K@Q^T``, hides ``ST`` drain + masked
      ``exp2`` behind ``dPT = V@dO^T``, issues ``dK0/dK1`` first to free ``Q0/Q1`` SMEM,
      and hides next-step ``Q0/Q1`` HBM prefetches behind ``dV0`` and ``dV1``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={16: 0, 17: 1}``):
        Inputs: ``(Q, K, V, dO, LSE, Delta, TileOffsets, InvQIdx, InvMaskLo, InvMaskHi,
                  QPos, KVPos, QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in)``
        Outputs: ``(dK_out, dV_out)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ts = _dtype_str(dtype)
    if ts not in ("bfloat16", "float16"):
        raise ValueError(f"SM100 TMEM bwd_dkv requires bf16/fp16, got {ts!r}.")

    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HQ = int(num_heads)
    HKV = int(num_kv_heads)
    HIDX = int(idx_heads)
    B_IDX = B * HIDX
    D = 256
    D0 = 128
    BN = INV_TILE_K_128
    BM = 64
    THR = 256
    TILES = (KV + BN - 1) // BN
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

    if Q_PER_GROUP <= BM:
        G_CHUNK = Q_PER_GROUP
        HEAD_SUBS = 1
        BQ_BATCH = BM // G_CHUNK
        ACTIVE_ROWS = BQ_BATCH * G_CHUNK
    else:
        G_CHUNK = math.gcd(Q_PER_GROUP, BM)
        HEAD_SUBS = Q_PER_GROUP // G_CHUNK
        BQ_BATCH = BM // G_CHUNK
        ACTIVE_ROWS = BM

    swap_grid = B_GRP > 65535
    grid_x = TILES if swap_grid else B_GRP
    grid_y = B_GRP if swap_grid else TILES

    kv_aligned = (KV % BN) == 0
    use_int64_q = (R * HQ * D) >= (1 << 30)
    use_int64_do = (R * HQ * D) >= (1 << 30)
    use_int64_k = (B * KV * HKV * D) >= (1 << 30)
    use_int64_v = (B * KV * HKV * D) >= (1 << 30)
    use_int64_pairs = (B_IDX * MAX_PAIRS) >= (1 << 30)

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29
    ROW_I32_SLOTS = 8 if (HAS_SEG and NEED_KV_POS) else 4
    QPOS_ROW = 4 if HAS_SEG else 3

    @T.prim_func
    def qsa_block_sparse_bwd_dkv_d256_sm100_tmem(
        Q: T.Tensor((R, HQ, D), ts),
        K: T.Tensor((B, KV, HKV, D), ts),
        V: T.Tensor((B, KV, HKV, D), ts),
        dO: T.Tensor((R, HQ, D), ts),
        LSE: T.Tensor((R, HQ), accum),
        Delta: T.Tensor((R, HQ), accum),
        TileOffsets: T.Tensor((B_IDX, TILES + 1), "int32"),
        InvQIdx: T.Tensor((B_IDX, MAX_PAIRS), "int32"),
        InvMaskLo: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
        InvMaskHi: T.Tensor((B_IDX, MAX_PAIRS), "int64"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        dK_in: T.Tensor((B, KV, HKV, D), accum),
        dV_in: T.Tensor((B, KV, HKV, D), accum),
        dK_out: T.Tensor((B, KV, HKV, D), accum),
        dV_out: T.Tensor((B, KV, HKV, D), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            tid = T.get_thread_binding(0)
            if swap_grid:
                kv_tile = bx
                bg = by
            else:
                bg = bx
                kv_tile = by
            b = bg // NUM_GROUPS
            grp = bg - b * NUM_GROUPS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            bi = b * HIDX + idx_h
            k_base = kv_tile * BN

            _dk_ref = T.alloc_fragment((1,), accum)
            _dv_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dK_in[0, 0, 0, 0]
            _dv_ref[0] = dV_in[0, 0, 0, 0]
            _opt_ref = T.alloc_fragment((1,), "int32")
            _opt_ref[0] = QPhys[0]
            if not NEED_KV_POS:
                _opt_ref[0] = QPos[0]
                _opt_ref[0] = KVPos[0, 0]
            if not HAS_KEY_VALID:
                _opt_ref[0] = KeyValid[0, 0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]
                _opt_ref[0] = KVSeg[0, 0]

            # 2D SMEM tiles FIRST (all >= 16 KiB, strict 1024B multiples; 208 KiB),
            # followed by tiny 1D per-row/per-KV metadata buffers (2.25-4.25 KiB; <= 212.25 KiB total).
            # Staging per-row metadata in 1D SMEM eliminates non-affine `i // G_CHUNK` and
            # indirect `InvQIdx`/`LSE`/`Delta` loads from `T.Parallel(BN, BM)`, keeping every
            # buffer index affine for arbitrary `G_CHUNK` (including non-power-of-two `G=12`).
            K0_sh = T.alloc_shared((BN, D0), ts)
            K1_sh = T.alloc_shared((BN, D0), ts)
            V0_sh = T.alloc_shared((BN, D0), ts)
            V1_sh = T.alloc_shared((BN, D0), ts)
            Q0_sh = T.alloc_shared((BM, D0), ts)
            Q1_sh = T.alloc_shared((BM, D0), ts)
            dO0_sh = T.alloc_shared((BM, D0), ts)
            dO1_sh = T.alloc_shared((BM, D0), ts)
            PT_dST_sh = T.alloc_shared((BN, BM), ts)
            # Auxiliary metadata packed into exact 1024B-multiple buffers so
            # MergeSharedMemoryAllocations keeps all tcgen05 SWIZZLE_128B tiles 1024B-aligned.
            # Mask_sh: [0]=MaskLo, [1]=MaskHi (2 * 64 * 8 = 1024B).
            # RowF32_sh: [0]=LSE, [1]=Delta (4 * 64 * 4 = 1024B).
            # RowI32_sh: [0]=RowQR, [1]=RowQH, [2]=RowOk, [3]=QSeg/QPos, [4]=QPos (1024B or 2048B).
            Mask_sh = T.alloc_shared((2, BM), "int64")
            RowF32_sh = T.alloc_shared((4, BM), accum)
            RowI32_sh = T.alloc_shared((ROW_I32_SLOTS, BM), "int32")
            if HAS_KEY_VALID or HAS_SEG or NEED_KV_POS:
                # KVMeta_sh: [0]=KVValid, [1]=KVSeg, [2]=KVPos (4 * 128 * 4 = 2048B).
                KVMeta_sh = T.alloc_shared((4, BN), "int32")

            # Blackwell 128-row TMEM accumulators (128-col buffers first; 512 cols <= 512).
            dK0_tmem = T.alloc_tmem((BN, D0), accum)
            dK1_tmem = T.alloc_tmem((BN, D0), accum)
            dV_work_tmem = T.alloc_tmem((BN, D0), accum)
            ST_tmem = T.alloc_tmem((BN, BM), accum)
            dPT_tmem = T.alloc_tmem((BN, BM), accum)

            mbar_s0 = T.alloc_barrier(1)
            mbar_s1 = T.alloc_barrier(1)
            mbar_dp0 = T.alloc_barrier(1)
            mbar_dp1 = T.alloc_barrier(1)
            mbar_dk0 = T.alloc_barrier(1)
            mbar_dk1 = T.alloc_barrier(1)
            mbar_dv0 = T.alloc_barrier(1)
            mbar_dv1 = T.alloc_barrier(1)

            p_s0 = T.alloc_var("int32")
            p_s0 = 0
            p_s1 = T.alloc_var("int32")
            p_s1 = 0
            p_dp0 = T.alloc_var("int32")
            p_dp0 = 0
            p_dp1 = T.alloc_var("int32")
            p_dp1 = 0
            p_dk0 = T.alloc_var("int32")
            p_dk0 = 0
            p_dk1 = T.alloc_var("int32")
            p_dk1 = 0
            p_dv0 = T.alloc_var("int32")
            p_dv0 = 0
            p_dv1 = T.alloc_var("int32")
            p_dv1 = 0

            # Register fragments (peak ~208 regs/thr << 255 at threads=256 -> zero register spills).
            dV0_acc = T.alloc_fragment((BN, D0), accum)
            dV1_acc = T.alloc_fragment((BN, D0), accum)
            dV_work_local = T.alloc_fragment((BN, D0), accum)
            ST_local = T.alloc_fragment((BN, BM), accum)
            dPT_local = T.alloc_fragment((BN, BM), accum)
            P_bf_local = T.alloc_fragment((BN, BM), ts)

            T.fill(dV0_acc, 0)
            T.fill(dV1_acc, 0)

            start_off = TileOffsets[bi, kv_tile]
            end_off = TileOffsets[bi, kv_tile + 1]
            n_pairs = T.max(0, end_off - start_off)
            has_work = T.if_then_else(n_pairs > 0, 1, 0)
            n_batches = T.ceildiv(n_pairs, BQ_BATCH)
            total_steps = n_batches * HEAD_SUBS

            for _w in T.serial(has_work):
                # Load K0/K1/V0/V1 ONCE into swizzled SMEM.
                if kv_aligned:
                    for j, d in T.Parallel(BN, D0):
                        tk_k = T.Cast("int64", k_base + j) if use_int64_k else (k_base + j)
                        tk_v = T.Cast("int64", k_base + j) if use_int64_v else (k_base + j)
                        K0_sh[j, d] = K[b, tk_k, kv_h, d]
                        K1_sh[j, d] = K[b, tk_k, kv_h, D0 + d]
                        V0_sh[j, d] = V[b, tk_v, kv_h, d]
                        V1_sh[j, d] = V[b, tk_v, kv_h, D0 + d]
                else:
                    for j, d in T.Parallel(BN, D0):
                        kj = k_base + j
                        kj_s = T.min(kj, KV - 1)
                        tk_k = T.Cast("int64", kj_s) if use_int64_k else kj_s
                        tk_v = T.Cast("int64", kj_s) if use_int64_v else kj_s
                        ok_k = kj < KV
                        K0_sh[j, d] = T.if_then_else(ok_k, K[b, tk_k, kv_h, d], T.Cast(ts, 0.0))
                        K1_sh[j, d] = T.if_then_else(ok_k, K[b, tk_k, kv_h, D0 + d], T.Cast(ts, 0.0))
                        V0_sh[j, d] = T.if_then_else(ok_k, V[b, tk_v, kv_h, d], T.Cast(ts, 0.0))
                        V1_sh[j, d] = T.if_then_else(ok_k, V[b, tk_v, kv_h, D0 + d], T.Cast(ts, 0.0))

                if HAS_KEY_VALID or HAS_SEG or NEED_KV_POS:
                    if tid < BN:
                        tk_meta = k_base + tid
                        safe_tkm = T.min(tk_meta, KV - 1)
                        if HAS_KEY_VALID:
                            KVMeta_sh[0, tid] = T.if_then_else(tk_meta < KV, KeyValid[b, safe_tkm], 0)
                        if HAS_SEG:
                            KVMeta_sh[1, tid] = T.if_then_else(tk_meta < KV, KVSeg[b, safe_tkm], -1)
                        if NEED_KV_POS:
                            KVMeta_sh[2, tid] = T.if_then_else(tk_meta < KV, KVPos[b, safe_tkm], KV + 1)

                # Prologue: stage step=0 row metadata into 1024B-aligned SMEM, then preload Q0/Q1.
                q_head_0 = grp * Q_PER_GROUP
                if tid < BM:
                    ql0 = tid // G_CHUNK
                    hl0 = tid - ql0 * G_CHUNK
                    p_cur0 = start_off + ql0
                    in_r0 = (tid < ACTIVE_ROWS) & (p_cur0 < end_off)
                    p_safe0 = T.min(p_cur0, end_off - 1)
                    p_idx0 = T.Cast("int64", p_safe0) if use_int64_pairs else p_safe0
                    qr0 = b * QL + InvQIdx[bi, p_idx0]
                    qh0 = T.min(q_head_0 + hl0, HQ - 1)
                    lse0 = LSE[qr0, qh0]
                    ok0 = in_r0 & (lse0 > neg_thresh)
                    RowI32_sh[0, tid] = qr0
                    RowI32_sh[1, tid] = qh0
                    RowI32_sh[2, tid] = T.if_then_else(ok0, 1, 0)
                    RowF32_sh[0, tid] = T.if_then_else(ok0, lse0, 0.0)
                    RowF32_sh[1, tid] = T.if_then_else(ok0, Delta[qr0, qh0], 0.0)
                    Mask_sh[0, tid] = T.if_then_else(ok0, InvMaskLo[bi, p_idx0], T.Cast("int64", 0))
                    Mask_sh[1, tid] = T.if_then_else(ok0, InvMaskHi[bi, p_idx0], T.Cast("int64", 0))
                    if HAS_SEG:
                        RowI32_sh[3, tid] = T.if_then_else(ok0, QSeg[qr0], -1)
                    if NEED_KV_POS:
                        RowI32_sh[QPOS_ROW, tid] = T.if_then_else(ok0, QPos[qr0], -1)
                T.sync_threads()

                for i, d in T.Parallel(BM, D0):
                    ok_r0 = RowI32_sh[2, i] != 0
                    qr0_i = T.Cast("int64", RowI32_sh[0, i]) if use_int64_q else RowI32_sh[0, i]
                    qh0_i = RowI32_sh[1, i]
                    Q0_sh[i, d] = T.if_then_else(ok_r0, Q[qr0_i, qh0_i, d], T.Cast(ts, 0.0))
                    Q1_sh[i, d] = T.if_then_else(ok_r0, Q[qr0_i, qh0_i, D0 + d], T.Cast(ts, 0.0))
                T.sync_threads()

                for step in T.serial(total_steps):
                    next_step = step + 1
                    has_next = T.if_then_else(next_step < total_steps, 1, 0)
                    b_step_n = next_step if HEAD_SUBS == 1 else (next_step // HEAD_SUBS)
                    head_sub_n = 0 if HEAD_SUBS == 1 else (next_step - b_step_n * HEAD_SUBS)
                    p_base_n = start_off + b_step_n * BQ_BATCH
                    q_head_base_n = grp * Q_PER_GROUP + head_sub_n * G_CHUNK

                    # Phase A: Issue ST = K0@Q0^T + K1@Q1^T and overlap dO0/dO1 HBM gather!
                    T.tcgen05_gemm(K0_sh, Q0_sh, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s0[0])
                    T.tcgen05_gemm(K1_sh, Q1_sh, ST_tmem, transpose_B=True, clear_accum=False, mbar=mbar_s1[0])

                    for i, d in T.Parallel(BM, D0):
                        ok_r = RowI32_sh[2, i] != 0
                        do_i = T.Cast("int64", RowI32_sh[0, i]) if use_int64_do else RowI32_sh[0, i]
                        qh = RowI32_sh[1, i]
                        dO0_sh[i, d] = T.if_then_else(ok_r, dO[do_i, qh, d], T.Cast(ts, 0.0))
                        dO1_sh[i, d] = T.if_then_else(ok_r, dO[do_i, qh, D0 + d], T.Cast(ts, 0.0))
                    T.sync_threads()

                    # Phase B: Issue dPT = V0@dO0^T + V1@dO1^T and overlap ST drain + masked exp2!
                    T.tcgen05_gemm(V0_sh, dO0_sh, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp0[0])
                    T.tcgen05_gemm(V1_sh, dO1_sh, dPT_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dp1[0])

                    T.mbarrier_wait_parity(mbar_s0[0], p_s0)
                    p_s0 = p_s0 ^ 1
                    T.mbarrier_wait_parity(mbar_s1[0], p_s1)
                    p_s1 = p_s1 ^ 1
                    T.copy(ST_tmem, ST_local)

                    for j, i in T.Parallel(BN, BM):
                        m_word = T.if_then_else(j < 64, Mask_sh[0, i], Mask_sh[1, i])
                        bit_on = (
                            (T.Cast("uint64", m_word) >> T.Cast("uint64", j & 63)) & T.Cast("uint64", 1)
                        ) != T.Cast("uint64", 0)
                        vis_0 = bit_on if kv_aligned else (((k_base + j) < KV) & bit_on)
                        vis_kv = (vis_0 & (KVMeta_sh[0, j] != 0)) if HAS_KEY_VALID else vis_0
                        vis_seg = (
                            vis_kv
                            & (KVMeta_sh[1, j] == RowI32_sh[3, i])
                            & (KVMeta_sh[1, j] >= 0)
                            & (RowI32_sh[3, i] >= 0)
                            if HAS_SEG
                            else vis_kv
                        )
                        vis_all = (vis_seg & (KVMeta_sh[2, j] <= RowI32_sh[QPOS_ROW, i])) if NEED_KV_POS else vis_seg
                        s_exp = T.if_then_else(vis_all, ST_local[j, i] * scale_log2e - RowF32_sh[0, i], -1000.0)
                        p_val = T.if_then_else(vis_all, T.exp2(s_exp), 0.0)
                        ST_local[j, i] = p_val
                        P_bf_local[j, i] = T.Cast(ts, p_val)

                    T.mbarrier_wait_parity(mbar_dp0[0], p_dp0)
                    p_dp0 = p_dp0 ^ 1
                    T.mbarrier_wait_parity(mbar_dp1[0], p_dp1)
                    p_dp1 = p_dp1 ^ 1
                    T.sync_threads()
                    T.copy(dPT_tmem, dPT_local)

                    for j, i in T.Parallel(BN, BM):
                        PT_dST_sh[j, i] = T.Cast(ts, ST_local[j, i] * (dPT_local[j, i] - RowF32_sh[1, i]))
                    T.sync_threads()

                    # Phase C: Issue dK0/dK1 FIRST directly into TMEM (freeing Q0/Q1),
                    # and overlap next_step metadata staging behind dK0/dK1!
                    T.tcgen05_gemm(PT_dST_sh, Q0_sh, dK0_tmem, clear_accum=(step == 0), mbar=mbar_dk0[0])
                    T.tcgen05_gemm(PT_dST_sh, Q1_sh, dK1_tmem, clear_accum=(step == 0), mbar=mbar_dk1[0])
                    for _nxm in T.serial(has_next):
                        if tid < BM:
                            ql_n = tid // G_CHUNK
                            hl_n = tid - ql_n * G_CHUNK
                            p_cur_n = p_base_n + ql_n
                            in_rn = (tid < ACTIVE_ROWS) & (p_cur_n < end_off)
                            p_safe_n = T.min(p_cur_n, end_off - 1)
                            p_idx_n = T.Cast("int64", p_safe_n) if use_int64_pairs else p_safe_n
                            qr_n = b * QL + InvQIdx[bi, p_idx_n]
                            qh_n = T.min(q_head_base_n + hl_n, HQ - 1)
                            lse_n = LSE[qr_n, qh_n]
                            ok_n = in_rn & (lse_n > neg_thresh)
                            RowI32_sh[0, tid] = qr_n
                            RowI32_sh[1, tid] = qh_n
                            RowI32_sh[2, tid] = T.if_then_else(ok_n, 1, 0)
                            RowF32_sh[0, tid] = T.if_then_else(ok_n, lse_n, 0.0)
                            RowF32_sh[1, tid] = T.if_then_else(ok_n, Delta[qr_n, qh_n], 0.0)
                            Mask_sh[0, tid] = T.if_then_else(ok_n, InvMaskLo[bi, p_idx_n], T.Cast("int64", 0))
                            Mask_sh[1, tid] = T.if_then_else(ok_n, InvMaskHi[bi, p_idx_n], T.Cast("int64", 0))
                            if HAS_SEG:
                                RowI32_sh[3, tid] = T.if_then_else(ok_n, QSeg[qr_n], -1)
                            if NEED_KV_POS:
                                RowI32_sh[QPOS_ROW, tid] = T.if_then_else(ok_n, QPos[qr_n], -1)
                    T.mbarrier_wait_parity(mbar_dk0[0], p_dk0)
                    p_dk0 = p_dk0 ^ 1
                    T.mbarrier_wait_parity(mbar_dk1[0], p_dk1)
                    p_dk1 = p_dk1 ^ 1
                    T.sync_threads()

                    # Phase D: Write P -> PT_dST_sh, run dV0/dV1 and overlap next-step Q0/Q1 HBM prefetch!
                    for j, i in T.Parallel(BN, BM):
                        PT_dST_sh[j, i] = P_bf_local[j, i]
                    T.sync_threads()

                    T.tcgen05_gemm(PT_dST_sh, dO0_sh, dV_work_tmem, clear_accum=True, mbar=mbar_dv0[0])
                    for _nx0 in T.serial(has_next):
                        for i, d in T.Parallel(BM, D0):
                            ok_rn = RowI32_sh[2, i] != 0
                            qr_ni = T.Cast("int64", RowI32_sh[0, i]) if use_int64_q else RowI32_sh[0, i]
                            qh_n = RowI32_sh[1, i]
                            Q0_sh[i, d] = T.if_then_else(ok_rn, Q[qr_ni, qh_n, d], T.Cast(ts, 0.0))
                    T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                    p_dv0 = p_dv0 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV0_acc[j, d] = dV0_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                    T.tcgen05_gemm(PT_dST_sh, dO1_sh, dV_work_tmem, clear_accum=True, mbar=mbar_dv1[0])
                    for _nx1 in T.serial(has_next):
                        for i, d in T.Parallel(BM, D0):
                            ok_rn = RowI32_sh[2, i] != 0
                            qr_ni = T.Cast("int64", RowI32_sh[0, i]) if use_int64_q else RowI32_sh[0, i]
                            qh_n = RowI32_sh[1, i]
                            Q1_sh[i, d] = T.if_then_else(ok_rn, Q[qr_ni, qh_n, D0 + d], T.Cast(ts, 0.0))
                    T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                    p_dv1 = p_dv1 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV1_acc[j, d] = dV1_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                # Epilogue (active tile): store dV0/dV1 from registers, then drain dK0/dK1 from TMEM.
                if KV_REPEAT == 1:
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_v else tok_j
                            if HAS_TAILS:
                                dV_out[b, tk, kv_h, d] = dV_in[b, tk, kv_h, d] + dV0_acc[j, d]
                                dV_out[b, tk, kv_h, D0 + d] = dV_in[b, tk, kv_h, D0 + d] + dV1_acc[j, d]
                            else:
                                dV_out[b, tk, kv_h, d] = dV0_acc[j, d]
                                dV_out[b, tk, kv_h, D0 + d] = dV1_acc[j, d]
                    T.copy(dK0_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_k else tok_j
                            if HAS_TAILS:
                                dK_out[b, tk, kv_h, d] = dK_in[b, tk, kv_h, d] + dV_work_local[j, d] * scale_f
                            else:
                                dK_out[b, tk, kv_h, d] = dV_work_local[j, d] * scale_f
                    T.sync_threads()
                    T.copy(dK1_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_k else tok_j
                            if HAS_TAILS:
                                dK_out[b, tk, kv_h, D0 + d] = dK_in[b, tk, kv_h, D0 + d] + dV_work_local[j, d] * scale_f
                            else:
                                dK_out[b, tk, kv_h, D0 + d] = dV_work_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_v else tok_j
                            T.atomic_add(dV_out[b, tk, kv_h, d], dV0_acc[j, d])
                            T.atomic_add(dV_out[b, tk, kv_h, D0 + d], dV1_acc[j, d])
                    T.copy(dK0_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_k else tok_j
                            T.atomic_add(dK_out[b, tk, kv_h, d], dV_work_local[j, d] * scale_f)
                    T.sync_threads()
                    T.copy(dK1_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk = T.Cast("int64", tok_j) if use_int64_k else tok_j
                            T.atomic_add(dK_out[b, tk, kv_h, D0 + d], dV_work_local[j, d] * scale_f)

            # Empty KV tile epilogue when output buffers were not pre-zeroed.
            if KV_REPEAT == 1 and (not HAS_TAILS):
                for _nw in T.serial(1 - has_work):
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            tk_k = T.Cast("int64", tok_j) if use_int64_k else tok_j
                            tk_v = T.Cast("int64", tok_j) if use_int64_v else tok_j
                            dK_out[b, tk_k, kv_h, d] = 0.0
                            dK_out[b, tk_k, kv_h, D0 + d] = 0.0
                            dV_out[b, tk_v, kv_h, d] = 0.0
                            dV_out[b, tk_v, kv_h, D0 + d] = 0.0

    return qsa_block_sparse_bwd_dkv_d256_sm100_tmem


def make_qsa_build_tile_mask_128_prim_func(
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
    has_tails: bool = False,
    tail_width: int = 0,
):
    """Build coalesced per-tile 128-bit query masks ``(MaskLo, MaskHi, BlockHasMask)``.

    Replaces the 3-launch inverted-index build (``inv_count + inv_scan + inv_scatter``)
    with ONE zero-atomic 64-thread kernel for TMA-direct ``BN = 128`` SM100 TMEM
    kernels (``CuteQsaFwd256``, ``CuteQsaBwdDQ256``, and ``CuteQsaBwdDKV256``).
    Grid ``(NUM_QB, B_IDX * ceildiv(TILES, 64))`` assigns each CTA 64 consecutive
    queries and 64 consecutive KV tiles (~75 KiB padded SMEM -> 3 CTAs/SM, 2,048 CTAs
    at ``S = 32768``): skips strictly causal upper-triangle tile chunks with zero
    ``BlockStarts`` reads, stages 128-byte coalesced ``BlockStarts`` across 2 warps,
    accumulates per-query 128-bit tile masks (optionally ORing ``TailIndices`` when
    ``has_tails=True``), flushes coalesced 512-byte stores into ``MaskLo/MaskHi``,
    and emits a 4-bit 16-query sub-block activity mask in ``BlockHasMask`` (non-zero
    iff any of the 64 queries attends the tile; bits 0..3 correspond to 16-query slices).

    Buffer contract (``out_idx=None``):
        Inputs: ``(BlockStarts, QPos, QPhys, QSeg, TailIndices)``
        Outputs: ``(MaskLo, MaskHi, BlockHasMask)``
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
    HAS_TAILS = bool(has_tails) and int(tail_width) > 0
    T_TAIL = int(tail_width) if HAS_TAILS else 0
    T_BUF = max(1, T_TAIL)
    FAST_CAUSAL_SKIP = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)

    QPOS_R = R if HAS_Q_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    SEG_R = R if HAS_SEG else 1
    TAIL_R = R if HAS_TAILS else 1
    TAIL_H = HIDX if HAS_TAILS else 1

    TILES = (KV + INV_TILE_K_128 - 1) // INV_TILE_K_128
    NUM_QB = (QL + 63) // 64
    T_CHUNK = 64
    NUM_T_CHUNKS = (TILES + T_CHUNK - 1) // T_CHUNK
    B_IDX_TC = B_IDX * NUM_T_CHUNKS
    THR = 64
    BLK_TILE = 32
    BLK_CHUNKS = (K_BLOCKS + BLK_TILE - 1) // BLK_TILE
    FAST_SMALL_BS = BS <= INV_TILE_K_128

    swap_grid = B_IDX_TC > 65535
    grid_x = B_IDX_TC if swap_grid else NUM_QB
    grid_y = NUM_QB if swap_grid else B_IDX_TC

    @T.prim_func
    def qsa_build_tile_mask_128(
        BlockStarts: T.Tensor((R, HIDX, K_BLOCKS), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        TailIndices: T.Tensor((TAIL_R, TAIL_H, T_BUF), "int32"),
        MaskLo: T.Tensor((B_IDX, TILES, QL), "int64"),
        MaskHi: T.Tensor((B_IDX, TILES, QL), "int64"),
        BlockHasMask: T.Tensor((B_IDX, TILES, NUM_QB), "int32"),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                bi_tc = bx
                qb = by
            else:
                qb = bx
                bi_tc = by
            tid = T.get_thread_binding(0)
            warp_id = tid >> 5
            lane = tid & 31
            bi = bi_tc // NUM_T_CHUNKS
            t_chunk = bi_tc - bi * NUM_T_CHUNKS
            b = bi // HIDX
            idx_h = bi - b * HIDX
            q_base = qb * 64
            t_base = t_chunk * T_CHUNK
            t_end = T.min(t_base + T_CHUNK, TILES)
            q_i = q_base + tid
            row = b * QL + T.min(q_i, QL - 1)

            _opt_ref = T.alloc_fragment((1,), "int32")
            if not HAS_Q_POS:
                _opt_ref[0] = QPos[0]
            if not HAS_Q_PHYS:
                _opt_ref[0] = QPhys[0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]
            if not HAS_TAILS:
                _opt_ref[0] = TailIndices[0, 0, 0]

            # 1-thread-per-query padded 2D SMEM (75.2 KiB -> 3 CTAs/SM, zero bank conflicts,
            # zero atomics, 100% active threads across all 64 queries in parallel).
            MaskLo_sh = T.alloc_shared((T_CHUNK, 65), "int64")
            MaskHi_sh = T.alloc_shared((T_CHUNK, 65), "int64")
            Starts_sh = T.alloc_shared((64, BLK_TILE + 1), "int32")
            qlim_sh = T.alloc_shared((64,), "int32")
            qact_sh = T.alloc_shared((64,), "int32")

            qlim_v = T.alloc_var("int32")
            qact_v = T.alloc_var("int32")
            st_ld = T.alloc_var("int32")
            st_v = T.alloc_var("int32")
            bend_v = T.alloc_var("int32")
            nspan_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            span_lo_v = T.alloc_var("int32")
            span_hi_v = T.alloc_var("int32")
            lo_hi_v = T.alloc_var("int32")
            bits_lo_v = T.alloc_var("uint64")
            bits_hi_v = T.alloc_var("uint64")
            any_v = T.alloc_var("int32")

            all_ones64 = (T.Cast("uint64", 0xFFFFFFFF) << T.Cast("uint64", 32)) | T.Cast("uint64", 0xFFFFFFFF)
            zero64 = T.Cast("uint64", 0)
            one64 = T.Cast("uint64", 1)

            for t_loc in T.serial(T_CHUNK):
                MaskLo_sh[t_loc, tid] = T.Cast("int64", 0)
                MaskHi_sh[t_loc, tid] = T.Cast("int64", 0)

            qlim_v = KV - 1
            qact_v = T.if_then_else(q_i < QL, 1, 0)
            if HAS_SEG:
                if (qact_v != 0) & (QSeg[row] < 0):
                    qact_v = 0
            if CAUSAL:
                if HAS_Q_PHYS:
                    qlim_v = T.min(qlim_v, QPhys[row])
                    if (qact_v != 0) & (QPhys[row] < 0):
                        qact_v = 0
                if HAS_Q_POS and (not HAS_KV_POS):
                    qlim_v = T.min(qlim_v, QPos[row])
                    if (qact_v != 0) & (QPos[row] < 0):
                        qact_v = 0
                elif (not HAS_Q_POS) and (not HAS_Q_PHYS):
                    qlim_v = T.min(qlim_v, q_i)
            qlim_sh[tid] = qlim_v
            qact_sh[tid] = qact_v
            T.sync_threads()

            q_lim_c = qlim_sh[tid]
            do_scan = T.if_then_else((t_base << INV_TILE_SHIFT_128) <= (q_base + 63), 1, 0) if FAST_CAUSAL_SKIP else 1

            for _sc in T.serial(do_scan):
                for bc in T.serial(BLK_CHUNKS):
                    base_k = bc * BLK_TILE
                    k_len = T.min(BLK_TILE, K_BLOCKS - base_k)
                    # Coalesced 128-byte loads of 32 consecutive BlockStarts per query across 2 warps.
                    for q_step in T.serial(32):
                        q_l = warp_id * 32 + q_step
                        q_g_ld = q_base + q_l
                        row_ld = b * QL + T.min(q_g_ld, QL - 1)
                        if (qact_sh[q_l] != 0) & (lane < k_len):
                            st_ld = BlockStarts[row_ld, idx_h, base_k + lane]
                            Starts_sh[q_l, lane] = T.if_then_else((st_ld >= 0) & (st_ld <= qlim_sh[q_l]), st_ld, -1)
                        else:
                            Starts_sh[q_l, lane] = -1
                    T.sync_threads()

                    if FAST_SMALL_BS:
                        for k in T.serial(k_len):
                            st_v = Starts_sh[tid, k]
                            if st_v >= 0:
                                bend_v = T.min(st_v + BS - 1, q_lim_c)
                                t0_s = st_v >> INV_TILE_SHIFT_128
                                t1_s = bend_v >> INV_TILE_SHIFT_128
                                if (t0_s >= t_base) & (t0_s < t_end):
                                    tl0 = T.min(T.max(t0_s - t_base, 0), T_CHUNK - 1)
                                    lo_v = st_v & INV_TILE_MASK_128
                                    hi_v = T.if_then_else(t1_s == t0_s, bend_v & INV_TILE_MASK_128, INV_TILE_MASK_128)
                                    span_lo_v = T.min(hi_v, 63) - lo_v + 1
                                    bits_lo_v = T.if_then_else(
                                        lo_v < 64,
                                        T.if_then_else(
                                            span_lo_v >= 64,
                                            all_ones64,
                                            ((one64 << T.Cast("uint64", span_lo_v & 63)) - one64)
                                            << T.Cast("uint64", lo_v & 63),
                                        ),
                                        zero64,
                                    )
                                    lo_hi_v = T.max(lo_v, 64) - 64
                                    span_hi_v = (hi_v - 64) - lo_hi_v + 1
                                    bits_hi_v = T.if_then_else(
                                        hi_v >= 64,
                                        T.if_then_else(
                                            span_hi_v >= 64,
                                            all_ones64,
                                            ((one64 << T.Cast("uint64", span_hi_v & 63)) - one64)
                                            << T.Cast("uint64", lo_hi_v & 63),
                                        ),
                                        zero64,
                                    )
                                    MaskLo_sh[tl0, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskLo_sh[tl0, tid]) | bits_lo_v
                                    )
                                    MaskHi_sh[tl0, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskHi_sh[tl0, tid]) | bits_hi_v
                                    )
                                if (t1_s != t0_s) & (t1_s >= t_base) & (t1_s < t_end):
                                    tl1 = T.min(T.max(t1_s - t_base, 0), T_CHUNK - 1)
                                    hi_v = bend_v & INV_TILE_MASK_128
                                    span_lo_v = T.min(hi_v, 63) + 1
                                    bits_lo_v = T.if_then_else(
                                        span_lo_v >= 64,
                                        all_ones64,
                                        (one64 << T.Cast("uint64", span_lo_v & 63)) - one64,
                                    )
                                    span_hi_v = (hi_v - 64) + 1
                                    bits_hi_v = T.if_then_else(
                                        hi_v >= 64,
                                        T.if_then_else(
                                            span_hi_v >= 64,
                                            all_ones64,
                                            (one64 << T.Cast("uint64", span_hi_v & 63)) - one64,
                                        ),
                                        zero64,
                                    )
                                    MaskLo_sh[tl1, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskLo_sh[tl1, tid]) | bits_lo_v
                                    )
                                    MaskHi_sh[tl1, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskHi_sh[tl1, tid]) | bits_hi_v
                                    )
                    else:
                        for k in T.serial(k_len):
                            st_v = Starts_sh[tid, k]
                            if st_v >= 0:
                                bend_v = T.min(st_v + BS - 1, q_lim_c)
                                t0_s = T.max(st_v >> INV_TILE_SHIFT_128, t_base)
                                t1_s = T.min(bend_v >> INV_TILE_SHIFT_128, t_end - 1)
                                nspan_v = T.max(0, t1_s - t0_s + 1)
                                for dt in T.serial(nspan_v):
                                    t_s = t0_s + dt
                                    tl_s = T.min(T.max(t_s - t_base, 0), T_CHUNK - 1)
                                    lo_v = T.max(st_v, t_s << INV_TILE_SHIFT_128) - (t_s << INV_TILE_SHIFT_128)
                                    hi_v = T.min(bend_v, (t_s << INV_TILE_SHIFT_128) + INV_TILE_MASK_128) - (
                                        t_s << INV_TILE_SHIFT_128
                                    )
                                    span_lo_v = T.min(hi_v, 63) - lo_v + 1
                                    bits_lo_v = T.if_then_else(
                                        lo_v < 64,
                                        T.if_then_else(
                                            span_lo_v >= 64,
                                            all_ones64,
                                            ((one64 << T.Cast("uint64", span_lo_v & 63)) - one64)
                                            << T.Cast("uint64", lo_v & 63),
                                        ),
                                        zero64,
                                    )
                                    lo_hi_v = T.max(lo_v, 64) - 64
                                    span_hi_v = (hi_v - 64) - lo_hi_v + 1
                                    bits_hi_v = T.if_then_else(
                                        hi_v >= 64,
                                        T.if_then_else(
                                            span_hi_v >= 64,
                                            all_ones64,
                                            ((one64 << T.Cast("uint64", span_hi_v & 63)) - one64)
                                            << T.Cast("uint64", lo_hi_v & 63),
                                        ),
                                        zero64,
                                    )
                                    MaskLo_sh[tl_s, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskLo_sh[tl_s, tid]) | bits_lo_v
                                    )
                                    MaskHi_sh[tl_s, tid] = T.Cast(
                                        "int64", T.Cast("uint64", MaskHi_sh[tl_s, tid]) | bits_hi_v
                                    )
                    T.sync_threads()

                if HAS_TAILS:
                    if qact_sh[tid] != 0:
                        for r_t in T.serial(T_TAIL):
                            tk_t = TailIndices[row, idx_h, r_t]
                            if (tk_t >= 0) & (tk_t <= q_lim_c):
                                t_ts = tk_t >> INV_TILE_SHIFT_128
                                if (t_ts >= t_base) & (t_ts < t_end):
                                    tl_t = T.min(T.max(t_ts - t_base, 0), T_CHUNK - 1)
                                    loc_t = tk_t & INV_TILE_MASK_128
                                    if loc_t < 64:
                                        MaskLo_sh[tl_t, tid] = T.Cast(
                                            "int64",
                                            T.Cast("uint64", MaskLo_sh[tl_t, tid]) | (one64 << T.Cast("uint64", loc_t)),
                                        )
                                    else:
                                        MaskHi_sh[tl_t, tid] = T.Cast(
                                            "int64",
                                            T.Cast("uint64", MaskHi_sh[tl_t, tid])
                                            | (one64 << T.Cast("uint64", loc_t - 64)),
                                        )
                    T.sync_threads()

            # Coalesced 512-byte stores of all 64 consecutive queries per tile into MaskLo/MaskHi.
            for t_loc in T.serial(T_CHUNK):
                t_g = t_base + t_loc
                if (t_g < TILES) & (q_i < QL):
                    MaskLo[bi, t_g, q_i] = MaskLo_sh[t_loc, tid]
                    MaskHi[bi, t_g, q_i] = MaskHi_sh[t_loc, tid]
            T.sync_threads()

            # Parallel per-tile 4-bit (16-Q sub-block) activity mask across all 64 queries in qb.
            t_g_out = t_base + tid
            if t_g_out < TILES:
                any_v = 0
                for q_loc in T.serial(64):
                    if ((q_base + q_loc) < QL) & (
                        (MaskLo_sh[tid, q_loc] != T.Cast("int64", 0)) | (MaskHi_sh[tid, q_loc] != T.Cast("int64", 0))
                    ):
                        any_v = any_v | (1 << (q_loc >> 4))
                BlockHasMask[bi, t_g_out, qb] = any_v

    return qsa_build_tile_mask_128


def make_qsa_block_sparse_bwd_dkv_tma_d256_sm100_tmem_prim_func(
    *,
    batch: int,
    q_len: int,
    kv_len: int,
    num_heads: int,
    num_kv_heads: int,
    idx_heads: int,
    has_tails: bool,
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    dtype,
    g_splits: int = 1,
):
    """Build TMA-direct Blackwell SM100 TMEM + ``tcgen05`` ``dK/dV`` ``@T.prim_func`` for ``D = 256``.

    Mirrors the proven ~1,100 TF/s ``flash_attn_bwd_dkv_gqa_d256_sm100_tmem``
    architecture on B300:
    - **100% hardware Blackwell TMA ``T.copy``** for ``K, V, Q, dO`` (zero
      indirect ``InvQIdx`` gathers, zero synchronous ``LDG->STS`` stalls).
    - **208 KiB pure-2D SMEM ONLY** (zero 1D SMEM buffers) + **512-col TMEM**
      + **208 regs/thr** zero-spill register schedule.
    - **Back-to-back 4-GEMM ``ST + dPT`` ``tcgen05`` issue** and exact 64/64
      full tiles for BOTH ``G = 8`` (Qwen4-MoE) and ``G = 12`` (Qwen4-Exp).
    - **Coalesced 128-bit ``MaskLo/MaskHi [B_IDX, TILES, QL]``** (L1-cached
      across all ``G`` heads) + ``BlockHasMask`` empty-query-block skip so
      clustered/sparse query blocks execute zero TMA loads and zero GEMMs.
    - Optional ``g_splits > 1`` splits ``Q_PER_GROUP`` across CTAs (e.g.
      ``GS = 2`` -> 1,024 CTAs on 148 SMs, < 1.8% causal tail overhead).

    Buffer contract (``out_idx=None``, ``input_output_aliases={15: 0, 16: 1}``):
        Inputs: ``(Q, K, V, dO, LSE, Delta, MaskLo, MaskHi, BlockHasMask,
                  QPos, KVPos, QPhys, KeyValid, QSeg, KVSeg, dK_in, dV_in)``
        Outputs: ``(dK_out, dV_out)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ts = _dtype_str(dtype)
    if ts not in ("bfloat16", "float16"):
        raise ValueError(f"SM100 TMEM TMA bwd_dkv requires bf16/fp16, got {ts!r}.")

    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    KV = int(kv_len)
    HQ = int(num_heads)
    HKV = int(num_kv_heads)
    HIDX = int(idx_heads)
    B_IDX = B * HIDX
    D = 256
    D0 = 128
    BN = INV_TILE_K_128
    BM = 64
    THR = 256
    TILES = (KV + BN - 1) // BN
    NUM_QB = (QL + BM - 1) // BM

    HAS_TAILS = bool(has_tails)
    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    NEED_KV_POS = CAUSAL and HAS_KV_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_KEY_VALID = bool(has_key_valid)
    HAS_SEG = bool(has_segments)
    FAST_CAUSAL_START = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)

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
    GS = int(g_splits)
    if Q_PER_GROUP % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide Q_PER_GROUP ({Q_PER_GROUP}).")
    G_SUB = Q_PER_GROUP // GS
    H_GRID = NUM_GROUPS * GS
    USE_ATOMIC = (KV_REPEAT > 1) or (GS > 1)

    nq_aligned = (QL % BM) == 0
    nk_aligned = (KV % BN) == 0

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_bwd_dkv_tma_d256_sm100_tmem(
        Q: T.Tensor((B, QL, HQ, D), ts),
        K: T.Tensor((B, KV, HKV, D), ts),
        V: T.Tensor((B, KV, HKV, D), ts),
        dO: T.Tensor((B, QL, HQ, D), ts),
        LSE: T.Tensor((R, HQ), accum),
        Delta: T.Tensor((R, HQ), accum),
        MaskLo: T.Tensor((B_IDX, TILES, QL), "int64"),
        MaskHi: T.Tensor((B_IDX, TILES, QL), "int64"),
        BlockHasMask: T.Tensor((B_IDX, TILES, NUM_QB), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        dK_in: T.Tensor((B, KV, HKV, D), accum),
        dV_in: T.Tensor((B, KV, HKV, D), accum),
        dK_out: T.Tensor((B, KV, HKV, D), accum),
        dV_out: T.Tensor((B, KV, HKV, D), accum),
    ):
        with T.Kernel(H_GRID, TILES, B, threads=THR) as (h_idx, kx, bz):
            T.use_swizzle(panel_size=16)
            if GS == 1:
                grp = h_idx
                g_base = grp * Q_PER_GROUP
            else:
                grp = h_idx // GS
                gs_id = h_idx - grp * GS
                g_base = grp * Q_PER_GROUP + gs_id * G_SUB
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            bi = bz * HIDX + idx_h
            k_base = kx * BN

            _dk_ref = T.alloc_fragment((1,), accum)
            _dv_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dK_in[0, 0, 0, 0]
            _dv_ref[0] = dV_in[0, 0, 0, 0]
            _opt_ref = T.alloc_fragment((1,), "int32")
            _opt_ref[0] = QPhys[0]
            if not NEED_KV_POS:
                _opt_ref[0] = QPos[0]
                _opt_ref[0] = KVPos[0, 0]
            if not HAS_KEY_VALID:
                _opt_ref[0] = KeyValid[0, 0]
            if not HAS_SEG:
                _opt_ref[0] = QSeg[0]
                _opt_ref[0] = KVSeg[0, 0]

            # 2D SMEM tiles ONLY (all >= 16 KiB, strict 1024B multiples; total 208 KiB <= 208 KiB).
            K0_shared = T.alloc_shared((BN, D0), ts)
            K1_shared = T.alloc_shared((BN, D0), ts)
            V0_shared = T.alloc_shared((BN, D0), ts)
            V1_shared = T.alloc_shared((BN, D0), ts)
            Q0_shared = T.alloc_shared((BM, D0), ts)
            Q1_shared = T.alloc_shared((BM, D0), ts)
            dO0_shared = T.alloc_shared((BM, D0), ts)
            dO1_shared = T.alloc_shared((BM, D0), ts)
            PT_dST_shared = T.alloc_shared((BN, BM), ts)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; 512 cols <= 512).
            dK0_tmem = T.alloc_tmem((BN, D0), accum)
            dK1_tmem = T.alloc_tmem((BN, D0), accum)
            dV_work_tmem = T.alloc_tmem((BN, D0), accum)
            ST_tmem = T.alloc_tmem((BN, BM), accum)
            dPT_tmem = T.alloc_tmem((BN, BM), accum)

            mbar_s0 = T.alloc_barrier(1)
            mbar_dp0 = T.alloc_barrier(1)
            mbar_s1 = T.alloc_barrier(1)
            mbar_dp1 = T.alloc_barrier(1)
            mbar_dv0 = T.alloc_barrier(1)
            mbar_dv1 = T.alloc_barrier(1)
            mbar_dk0 = T.alloc_barrier(1)
            mbar_dk1 = T.alloc_barrier(1)
            p_s0 = T.alloc_var("int32")
            p_s0 = 0
            p_dp0 = T.alloc_var("int32")
            p_dp0 = 0
            p_s1 = T.alloc_var("int32")
            p_s1 = 0
            p_dp1 = T.alloc_var("int32")
            p_dp1 = 0
            p_dv0 = T.alloc_var("int32")
            p_dv0 = 0
            p_dv1 = T.alloc_var("int32")
            p_dv1 = 0
            p_dk0 = T.alloc_var("int32")
            p_dk0 = 0
            p_dk1 = T.alloc_var("int32")
            p_dk1 = 0
            dk_init = T.alloc_var("int32")
            dk_init = 0

            # Proven zero-spill register fragments (peak 208 regs/thr << 255 at threads=256).
            dV0_acc = T.alloc_fragment((BN, D0), accum)
            dV1_acc = T.alloc_fragment((BN, D0), accum)
            dV_work_local = T.alloc_fragment((BN, D0), accum)
            ST_local = T.alloc_fragment((BN, BM), accum)
            dPT_local = T.alloc_fragment((BN, BM), accum)
            dST_local = T.alloc_fragment((BN, BM), ts)

            T.fill(dV0_acc, 0)
            T.fill(dV1_acc, 0)

            # Hardware TMA load of K0/K1/V0/V1 ONCE per CTA.
            if nk_aligned:
                T.copy(K[bz, k_base : k_base + BN, kv_h, 0:D0], K0_shared)
                T.copy(K[bz, k_base : k_base + BN, kv_h, D0:D], K1_shared)
                T.copy(V[bz, k_base : k_base + BN, kv_h, 0:D0], V0_shared)
                T.copy(V[bz, k_base : k_base + BN, kv_h, D0:D], V1_shared)
            else:
                for j, d in T.Parallel(BN, D0):
                    kj = k_base + j
                    if kj < KV:
                        K0_shared[j, d] = K[bz, kj, kv_h, d]
                        K1_shared[j, d] = K[bz, kj, kv_h, D0 + d]
                        V0_shared[j, d] = V[bz, kj, kv_h, d]
                        V1_shared[j, d] = V[bz, kj, kv_h, D0 + d]
                    else:
                        K0_shared[j, d] = T.Cast(ts, 0.0)
                        K1_shared[j, d] = T.Cast(ts, 0.0)
                        V0_shared[j, d] = T.Cast(ts, 0.0)
                        V1_shared[j, d] = T.Cast(ts, 0.0)

            if FAST_CAUSAL_START:
                qb_start = T.min(NUM_QB - 1, k_base // BM)
            else:
                qb_start = 0
            num_qb_run = T.max(0, NUM_QB - qb_start)

            for q_step in T.serial(num_qb_run):
                qb = NUM_QB - 1 - q_step
                q_base = qb * BM
                qb_act = T.if_then_else(BlockHasMask[bi, kx, qb] != 0, 1, 0)
                for _act in T.serial(qb_act):
                    for g_loc in T.serial(G_SUB):
                        by_h = g_base + g_loc

                        # Hardware TMA load of Q0/Q1/dO0/dO1!
                        if nq_aligned:
                            T.copy(Q[bz, q_base : q_base + BM, by_h, 0:D0], Q0_shared)
                            T.copy(Q[bz, q_base : q_base + BM, by_h, D0:D], Q1_shared)
                            T.copy(dO[bz, q_base : q_base + BM, by_h, 0:D0], dO0_shared)
                            T.copy(dO[bz, q_base : q_base + BM, by_h, D0:D], dO1_shared)
                        else:
                            for i, d in T.Parallel(BM, D0):
                                qi = q_base + i
                                if qi < QL:
                                    Q0_shared[i, d] = Q[bz, qi, by_h, d]
                                    Q1_shared[i, d] = Q[bz, qi, by_h, D0 + d]
                                    dO0_shared[i, d] = dO[bz, qi, by_h, d]
                                    dO1_shared[i, d] = dO[bz, qi, by_h, D0 + d]
                                else:
                                    Q0_shared[i, d] = T.Cast(ts, 0.0)
                                    Q1_shared[i, d] = T.Cast(ts, 0.0)
                                    dO0_shared[i, d] = T.Cast(ts, 0.0)
                                    dO1_shared[i, d] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        # Back-to-back 4-GEMM tcgen05 issue: ST = K@Q^T, dPT = V@dO^T.
                        T.tcgen05_gemm(
                            K0_shared, Q0_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s0[0]
                        )
                        T.tcgen05_gemm(
                            K1_shared, Q1_shared, ST_tmem, transpose_B=True, clear_accum=False, mbar=mbar_s1[0]
                        )
                        T.tcgen05_gemm(
                            V0_shared, dO0_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp0[0]
                        )
                        T.tcgen05_gemm(
                            V1_shared, dO1_shared, dPT_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dp1[0]
                        )
                        T.mbarrier_wait_parity(mbar_s0[0], p_s0)
                        p_s0 = p_s0 ^ 1
                        T.mbarrier_wait_parity(mbar_s1[0], p_s1)
                        p_s1 = p_s1 ^ 1
                        T.copy(ST_tmem, ST_local)
                        T.mbarrier_wait_parity(mbar_dp0[0], p_dp0)
                        p_dp0 = p_dp0 ^ 1
                        T.mbarrier_wait_parity(mbar_dp1[0], p_dp1)
                        p_dp1 = p_dp1 ^ 1
                        T.sync_threads()
                        T.copy(dPT_tmem, dPT_local)

                        # Coalesced 128-bit MaskLo/MaskHi + L1 LSE/Delta -> P & dS.
                        for j, i in T.Parallel(BN, BM):
                            qi = q_base + i
                            qi_c = qi if nq_aligned else T.min(qi, QL - 1)
                            qr = bz * QL + qi_c
                            lv = LSE[qr, by_h] if nq_aligned else T.if_then_else(qi < QL, LSE[qr, by_h], 0.0)
                            dv_s = Delta[qr, by_h] if nq_aligned else T.if_then_else(qi < QL, Delta[qr, by_h], 0.0)
                            m_word = T.if_then_else(j < 64, MaskLo[bi, kx, qi_c], MaskHi[bi, kx, qi_c])
                            bit_on = (
                                (T.Cast("uint64", m_word) >> T.Cast("uint64", j & 63)) & T.Cast("uint64", 1)
                            ) != T.Cast("uint64", 0)
                            tok_j = k_base + j
                            safe_tj = tok_j if nk_aligned else T.min(tok_j, KV - 1)
                            v0 = (lv > neg_thresh) & bit_on
                            v1 = v0 if nq_aligned else (v0 & (qi < QL))
                            v2 = v1 if nk_aligned else (v1 & (tok_j < KV))
                            v3 = (v2 & (KeyValid[bz, safe_tj] != 0)) if HAS_KEY_VALID else v2
                            v4 = (
                                v3 & (KVSeg[bz, safe_tj] == QSeg[qr]) & (KVSeg[bz, safe_tj] >= 0) & (QSeg[qr] >= 0)
                                if HAS_SEG
                                else v3
                            )
                            valid_all = (v4 & (KVPos[bz, safe_tj] <= QPos[qr])) if NEED_KV_POS else v4
                            p_val = T.exp2(
                                T.if_then_else(valid_all, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum))
                            )
                            ST_local[j, i] = p_val
                            dPT_local[j, i] = p_val * (dPT_local[j, i] - dv_s)

                        for j, i in T.Parallel(BN, BM):
                            PT_dST_shared[j, i] = T.Cast(ts, ST_local[j, i])
                            dST_local[j, i] = T.Cast(ts, dPT_local[j, i])
                        T.sync_threads()

                        # GEMM 3a & 3b: dV0 += PT @ dO0, dV1 += PT @ dO1 through dV_work_tmem -> dV0/dV1_acc.
                        T.tcgen05_gemm(PT_dST_shared, dO0_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv0[0])
                        T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                        p_dv0 = p_dv0 ^ 1
                        T.sync_threads()
                        T.copy(dV_work_tmem, dV_work_local)
                        for j, d in T.Parallel(BN, D0):
                            dV0_acc[j, d] = dV0_acc[j, d] + dV_work_local[j, d]
                        T.sync_threads()

                        T.tcgen05_gemm(PT_dST_shared, dO1_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv1[0])
                        T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                        p_dv1 = p_dv1 ^ 1
                        T.sync_threads()
                        T.copy(dV_work_tmem, dV_work_local)
                        for j, d in T.Parallel(BN, D0):
                            dV1_acc[j, d] = dV1_acc[j, d] + dV_work_local[j, d]
                        T.sync_threads()

                        # Reuse PT_dST_shared for dST and run GEMM 4a & 4b: dK0 += dST @ Q0, dK1 += dST @ Q1.
                        for j, i in T.Parallel(BN, BM):
                            PT_dST_shared[j, i] = dST_local[j, i]
                        T.sync_threads()
                        T.tcgen05_gemm(PT_dST_shared, Q0_shared, dK0_tmem, clear_accum=(dk_init == 0), mbar=mbar_dk0[0])
                        T.tcgen05_gemm(PT_dST_shared, Q1_shared, dK1_tmem, clear_accum=(dk_init == 0), mbar=mbar_dk1[0])
                        dk_init = 1
                        T.mbarrier_wait_parity(mbar_dk0[0], p_dk0)
                        p_dk0 = p_dk0 ^ 1
                        T.mbarrier_wait_parity(mbar_dk1[0], p_dk1)
                        p_dk1 = p_dk1 ^ 1
                        T.sync_threads()

            # Epilogue: write active tile (or zero when empty & non-aliased).
            for _has_dk in T.serial(dk_init):
                if USE_ATOMIC:
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            T.atomic_add(dV_out[bz, tok_j, kv_h, d], dV0_acc[j, d])
                            T.atomic_add(dV_out[bz, tok_j, kv_h, D0 + d], dV1_acc[j, d])
                    T.copy(dK0_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            T.atomic_add(dK_out[bz, tok_j, kv_h, d], dV_work_local[j, d] * scale_f)
                    T.sync_threads()
                    T.copy(dK1_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            T.atomic_add(dK_out[bz, tok_j, kv_h, D0 + d], dV_work_local[j, d] * scale_f)
                else:
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            if HAS_TAILS:
                                dV_out[bz, tok_j, kv_h, d] = dV_in[bz, tok_j, kv_h, d] + dV0_acc[j, d]
                                dV_out[bz, tok_j, kv_h, D0 + d] = dV_in[bz, tok_j, kv_h, D0 + d] + dV1_acc[j, d]
                            else:
                                dV_out[bz, tok_j, kv_h, d] = dV0_acc[j, d]
                                dV_out[bz, tok_j, kv_h, D0 + d] = dV1_acc[j, d]
                    T.copy(dK0_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            if HAS_TAILS:
                                dK_out[bz, tok_j, kv_h, d] = dK_in[bz, tok_j, kv_h, d] + dV_work_local[j, d] * scale_f
                            else:
                                dK_out[bz, tok_j, kv_h, d] = dV_work_local[j, d] * scale_f
                    T.sync_threads()
                    T.copy(dK1_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            if HAS_TAILS:
                                dK_out[bz, tok_j, kv_h, D0 + d] = (
                                    dK_in[bz, tok_j, kv_h, D0 + d] + dV_work_local[j, d] * scale_f
                                )
                            else:
                                dK_out[bz, tok_j, kv_h, D0 + d] = dV_work_local[j, d] * scale_f

            if (not USE_ATOMIC) and (not HAS_TAILS):
                for _no_dk in T.serial(1 - dk_init):
                    for j, d in T.Parallel(BN, D0):
                        tok_j = k_base + j
                        if tok_j < KV:
                            dK_out[bz, tok_j, kv_h, d] = 0.0
                            dK_out[bz, tok_j, kv_h, D0 + d] = 0.0
                            dV_out[bz, tok_j, kv_h, d] = 0.0
                            dV_out[bz, tok_j, kv_h, D0 + d] = 0.0

    return qsa_block_sparse_bwd_dkv_tma_d256_sm100_tmem
