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

"""Blackwell SM100/Hopper TileLang ``@T.prim_func`` factories for QSA block-gathered sparse attention.

Implements strictly ``O(S * k_blocks * block_size)`` per-query grouped-head
block-gather sparse attention (forward + fused backward with exact FP32
straight-through ``selected_block_scores`` gradients) with zero ``O(S^2)``
tensors and zero ``lax.scan`` iterations:

1. :func:`make_qsa_block_sparse_fwd_prim_func`:
   BF16/FP16 Tensor-Core grouped-head block-gather forward with on-device ``-1``
   block compaction, coalesced 128-bit ``D``-contiguous K/V gathers, exact
   causal / padding / packed-segment / tail-token visibility, and exact IEEE
   FP32 base-2 online softmax.
2. :func:`make_qsa_block_sparse_bwd_prim_func`:
   BF16/FP16 Tensor-Core fused backward computing race-free ``dQ`` in FP32
   fragments, SMEM-staged coalesced ``T.atomic_add`` for separate ``dK`` and
   ``dV``, and exact unscaled FP32 straight-through block gradients ``dSte``.
3. :func:`make_qsa_block_sparse_fwd_fp32_prim_func` /
   :func:`make_qsa_block_sparse_bwd_fp32_prim_func`:
   Exact IEEE-754 FP32 forward and backward kernels avoiding TF32 10-bit
   truncation for ``float32`` inputs and finite-difference gradient verification.
4. :func:`make_qsa_block_sparse_bwd_delta_prim_func`,
   :func:`make_qsa_block_sparse_zero_fill_prim_func`, and
   :func:`make_qsa_block_sparse_cast_prim_func`:
   Native TileLang support kernels keeping ``_impl.py`` free of JAX compute.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import math

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:
    T = None


def _dtype_str(dtype) -> str:
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang qsa_block_sparse_attention: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _next_pow2(x: int) -> int:
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _align_to(x: int, multiple: int) -> int:
    return max(int(multiple), ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple))


def _align_head_dim(dim: int) -> int:
    """Align head/value dim for Tensor-Core MMA warp divisibility (16, 32, or multiple of 64)."""
    d = int(dim)
    if d <= 16:
        return 16
    if d <= 32:
        return 32
    return _align_to(d, 64)


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    eb = _elem_bytes(ts)
    row_bytes = int(cols) * eb
    total_bytes = int(rows) * row_bytes
    return (
        int(rows) >= 16
        and int(cols) >= 16
        and (int(cols) % 16 == 0)
        and (row_bytes == 64 or (row_bytes >= 128 and row_bytes % 128 == 0))
        and total_bytes >= 1024
        and (total_bytes % 1024 == 0)
    )


def make_qsa_block_sparse_fwd_prim_func(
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
    save_lse: bool = False,
    use_pingpong: bool = True,
):
    """Build grouped-head BF16/FP16 Tensor-Core QSA block-sparse forward ``@T.prim_func``.

    Grid: ``(B * Q, NUM_HEAD_GROUPS)`` (or swapped if ``NUM_HEAD_GROUPS > 65535``) so
    all query CTAs for one KV head execute consecutively on a 33.5 MiB L2 working set.
    When ``use_pingpong=True`` (~110 KiB SMEM -> 2 CTAs/SM on B300), double-buffers
    ``K0_sh``/``K1_sh`` and overlaps ``V_sh`` gathers with ``Q @ K`` + softmax and
    ``K[next]`` gathers with ``P @ V`` using only 2 ``T.sync_threads()`` barriers/tile.

    Buffer contract (``out_idx=None``):
        Inputs: ``(Q, K, V, BlockStarts, TailIndices, QPos, KVPos, QPhys, KeyValid, QSeg, KVSeg)``
        Outputs: ``(Out, LSE)``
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

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_KEY_VALID = bool(has_key_valid)
    HAS_SEG = bool(has_segments)
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)
    SAVE_LSE = bool(save_lse)

    QPOS_R = R if HAS_Q_POS else 1
    KVPOS_B = B if HAS_KV_POS else 1
    KVPOS_K = KV if HAS_KV_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    KVAL_B = B if HAS_KEY_VALID else 1
    KVAL_K = KV if HAS_KEY_VALID else 1
    SEG_R = R if HAS_SEG else 1
    KVSEG_B = B if HAS_SEG else 1
    KVSEG_K = KV if HAS_SEG else 1
    LSE_R = R if SAVE_LSE else 1
    LSE_H = HQ if SAVE_LSE else 1

    NUM_GROUPS = math.lcm(HIDX, HKV)
    Q_PER_GROUP = HQ // NUM_GROUPS
    KV_REPEAT = NUM_GROUPS // HKV
    IDX_REPEAT = NUM_GROUPS // HIDX

    BH = int(block_h)
    BN = int(block_n)
    THR = int(threads)
    HEAD_SUBS = (Q_PER_GROUP + BH - 1) // BH
    NUM_HEAD_GROUPS = NUM_GROUPS * HEAD_SUBS
    USE_PINGPONG = bool(use_pingpong)
    TOK_CAP = max(64, _align_to(BN, THR))
    H_CAP = max(64, BH)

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

    # Swizzle Q_sh, P_sh, and vectorized 2D K_sh/V_sh tiles to eliminate SMEM bank conflicts.
    swz_q = _can_swizzle_2d(BH, D_PAD, ts)
    swz_k = use_vec_bf16_k and _can_swizzle_2d(BN, D_PAD, ts)
    swz_v = use_vec_bf16_v and _can_swizzle_2d(BN, DV_PAD, ts)
    swz_p = _can_swizzle_2d(BH, BN, ts)
    if swz_q or swz_k or swz_v or swz_p:
        from tilelang.layout import make_swizzled_layout

    CHUNK_BLK = 256
    CHUNK_PAD = 256
    ITEMS_PER_THR = CHUNK_BLK // THR
    chunk_blk_iters = CHUNK_BLK // THR
    bn_iters = (BN + THR - 1) // THR
    q_flat_iters = (BH * D_PAD + THR - 1) // THR
    k_flat_iters = (BN * D_PAD + THR - 1) // THR
    v_flat_iters = (BN * DV_PAD + THR - 1) // THR
    static_num_chunks = (K_BLOCKS + CHUNK_BLK - 1) // CHUNK_BLK if K_BLOCKS > 0 else 0
    tail_num_tiles = (T_TAIL + BN - 1) // BN if HAS_TAILS else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_fwd(
        Q: T.Tensor((R, HQ, D), ts),
        K: T.Tensor((B, KV, HKV, D), ts),
        V: T.Tensor((B, KV, HKV, DV), ts),
        BlockStarts: T.Tensor((R, HIDX, K_BUF), "int32"),
        TailIndices: T.Tensor((TAIL_R, TAIL_H, T_BUF), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        Out: T.Tensor((R, HQ, DV), ts),
        LSE: T.Tensor((LSE_R, LSE_H), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                hg = bx
                row = by
            else:
                row = bx
                hg = by
            tid = T.get_thread_binding(0)

            # Touch optional/unused buffers so TVM-FFI keeps every declared parameter live.
            _opt_ref = T.alloc_fragment((1,), "int32")
            if K_BLOCKS == 0:
                _opt_ref[0] = BlockStarts[0, 0, 0]
            if not HAS_TAILS:
                _opt_ref[0] = TailIndices[0, 0, 0]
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
            if not SAVE_LSE:
                if (row == 0) & (hg == 0) & (tid == 0):
                    LSE[0, 0] = 0.0

            # Allocate 2D SMEM tiles first (1024-byte aligned on SM100).
            # Total SMEM with USE_PINGPONG=True (BH=16, BN=64, D=256): ~109.9 KiB -> 2 CTAs/SM on B300!
            K0_sh = T.alloc_shared((BN, D_PAD), ts)
            if USE_PINGPONG:
                K1_sh = T.alloc_shared((BN, D_PAD), ts)
            V_sh = T.alloc_shared((BN, DV_PAD), ts)
            Q_sh = T.alloc_shared((BH, D_PAD), ts)
            P_sh = T.alloc_shared((BH, BN), ts)

            # Compact 1D SMEM buffers.
            # meta_sh[0..3]: [q_phys_lim, q_pos_val, q_seg_val, q_active]
            meta_sh = T.alloc_shared((32,), "int32")
            RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ChunkSum_sh = T.alloc_shared((THR,), "int32")
            TokIdx0_sh = T.alloc_shared((TOK_CAP,), "int32")
            TokValid0_sh = T.alloc_shared((TOK_CAP,), "int32")
            if USE_PINGPONG:
                TokIdx1_sh = T.alloc_shared((TOK_CAP,), "int32")
                TokValid1_sh = T.alloc_shared((TOK_CAP,), "int32")
            alpha_sh = T.alloc_shared((H_CAP,), accum)
            inv_l_sh = T.alloc_shared((H_CAP,), accum)

            S_frag = T.alloc_fragment((BH, BN), accum)
            O_acc = T.alloc_fragment((BH, DV_PAD), accum)
            m_local = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)

            if swz_q:
                T.annotate_layout({Q_sh: make_swizzled_layout(Q_sh)})
            if swz_k:
                T.annotate_layout({K0_sh: make_swizzled_layout(K0_sh)})
                if USE_PINGPONG:
                    T.annotate_layout({K1_sh: make_swizzled_layout(K1_sh)})
            if swz_v:
                T.annotate_layout({V_sh: make_swizzled_layout(V_sh)})
            if swz_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

            b = row // QL
            q_i = row - b * QL
            grp = hg // HEAD_SUBS
            head_sub = hg - grp * HEAD_SUBS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            q_head_base = grp * Q_PER_GROUP + head_sub * BH
            q_head_limit = (grp + 1) * Q_PER_GROUP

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

            T.clear(O_acc)
            T.fill(m_local, neg_inf)
            T.fill(l_local, 0.0)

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
                T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 1: Selected blocks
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

                    # All-thread parallel compaction of RawStarts_sh[0..255] -> ValidStarts_sh
                    # (100% ThreadSync-safe: uniform reads separated from conditional writes by T.sync_threads()).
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
                        st_v = RawStarts_sh[tid * ITEMS_PER_THR + s_k]
                        T.sync_threads()
                        if st_v >= 0:
                            ValidStarts_sh[T.min(T.max(base_v, 0), CHUNK_PAD - 1)] = st_v
                            base_v = base_v + 1
                        T.sync_threads()

                    num_tiles = T.ceildiv(total_toks, BN)

                    if USE_PINGPONG:
                        has_tiles = T.if_then_else(num_tiles > 0, 1, 0)
                        n_pairs = num_tiles // 2
                        has_odd = num_tiles - n_pairs * 2
                        for _pt in T.serial(has_tiles):
                            # Prologue: prepare Tok0 and gather K0_sh for tile 0 (100% uniform!).
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                in_tok = (j < BN) & (j < total_toks)
                                t_safe = T.min(j, total_toks - 1)
                                b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                tok_v = ValidStarts_sh[T.min(b_loc, CHUNK_PAD - 1)] + r_loc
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

                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            # Steady-state pair-unrolled 2-stage ping-pong (2 barriers per tile!).
                            for pair in T.serial(n_pairs):
                                t1_base = (pair * 2 + 1) * BN
                                t2_base = (pair * 2 + 2) * BN
                                has_t2 = T.if_then_else((pair * 2 + 2) < num_tiles, 1, 0)

                                # --- Step A: tile 2*pair (K0_sh / Tok0) ---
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

                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    t_loc = t1_base + j
                                    in_tok = (j < BN) & (t_loc < total_toks)
                                    t_safe = T.min(t_loc, total_toks - 1)
                                    b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                    r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                    tok_v = ValidStarts_sh[T.min(b_loc, CHUNK_PAD - 1)] + r_loc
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

                                T.gemm(Q_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)
                                for h, j in T.Parallel(BH, BN):
                                    qh = q_head_base + h
                                    v_hj = (TokValid0_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                    S_frag[h, j] = T.if_then_else(v_hj, S_frag[h, j] * scale_log2e, neg_inf)
                                T.reduce_max(S_frag, row_max, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    m_old = m_local[h]
                                    m_new = T.max(m_old, row_max[h])
                                    m_local[h] = m_new
                                    shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                    shift[h] = shift_v
                                    a_v = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                    alpha[h] = a_v
                                    alpha_sh[h] = a_v
                                for h, j in T.Parallel(BH, BN):
                                    p_val = T.if_then_else(
                                        S_frag[h, j] > neg_thresh, T.exp2(S_frag[h, j] - shift[h]), 0.0
                                    )
                                    S_frag[h, j] = p_val
                                    P_sh[h, j] = T.Cast(ts, p_val)
                                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                                T.sync_threads()

                                if use_vec_bf16_k:
                                    for j, d in T.Parallel(BN, D_PAD):
                                        ok = TokValid1_sh[j] != 0
                                        if use_int64_k:
                                            tk = T.Cast("int64", TokIdx1_sh[j])
                                            K1_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                        else:
                                            K1_sh[j, d] = T.if_then_else(
                                                ok, K[b, TokIdx1_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                            )
                                else:
                                    for idx in T.serial(k_flat_iters):
                                        flat = idx * THR + tid
                                        j = flat // D_PAD
                                        d = flat - j * D_PAD
                                        ok_kd = (TokValid1_sh[j] != 0) & (d < D)
                                        d_safe = T.min(d, D - 1)
                                        if use_int64_k:
                                            tk = T.Cast("int64", TokIdx1_sh[j])
                                            K1_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                        else:
                                            K1_sh[j, d] = T.if_then_else(
                                                ok_kd, K[b, TokIdx1_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                            )

                                for h, d in T.Parallel(BH, DV_PAD):
                                    O_acc[h, d] = O_acc[h, d] * alpha_sh[h]
                                T.gemm(P_sh, V_sh, O_acc)
                                T.sync_threads()

                                # --- Step B: tile 2*pair+1 (K1_sh / Tok1) ---
                                if use_vec_bf16_v:
                                    for j, d in T.Parallel(BN, DV_PAD):
                                        ok = TokValid1_sh[j] != 0
                                        if use_int64_v:
                                            tk = T.Cast("int64", TokIdx1_sh[j])
                                            V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                        else:
                                            V_sh[j, d] = T.if_then_else(
                                                ok, V[b, TokIdx1_sh[j], kv_h, d], T.Cast(ts, 0.0)
                                            )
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

                                for _t2p in T.serial(has_t2):
                                    for idx in T.serial(bn_iters):
                                        j = idx * THR + tid
                                        t_loc = t2_base + j
                                        in_tok = (j < BN) & (t_loc < total_toks)
                                        t_safe = T.min(t_loc, total_toks - 1)
                                        b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                        r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                        tok_v = ValidStarts_sh[T.min(b_loc, CHUNK_PAD - 1)] + r_loc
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

                                T.gemm(Q_sh, K1_sh, S_frag, transpose_B=True, clear_accum=True)
                                for h, j in T.Parallel(BH, BN):
                                    qh = q_head_base + h
                                    v_hj = (TokValid1_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                    S_frag[h, j] = T.if_then_else(v_hj, S_frag[h, j] * scale_log2e, neg_inf)
                                T.reduce_max(S_frag, row_max, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    m_old = m_local[h]
                                    m_new = T.max(m_old, row_max[h])
                                    m_local[h] = m_new
                                    shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                    shift[h] = shift_v
                                    a_v = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                    alpha[h] = a_v
                                    alpha_sh[h] = a_v
                                for h, j in T.Parallel(BH, BN):
                                    p_val = T.if_then_else(
                                        S_frag[h, j] > neg_thresh, T.exp2(S_frag[h, j] - shift[h]), 0.0
                                    )
                                    S_frag[h, j] = p_val
                                    P_sh[h, j] = T.Cast(ts, p_val)
                                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                                T.sync_threads()

                                for _k0n in T.serial(has_t2):
                                    if use_vec_bf16_k:
                                        for j, d in T.Parallel(BN, D_PAD):
                                            ok = TokValid0_sh[j] != 0
                                            if use_int64_k:
                                                tk = T.Cast("int64", TokIdx0_sh[j])
                                                K0_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                            else:
                                                K0_sh[j, d] = T.if_then_else(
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
                                                K0_sh[j, d] = T.if_then_else(
                                                    ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0)
                                                )
                                            else:
                                                K0_sh[j, d] = T.if_then_else(
                                                    ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                                )

                                for h, d in T.Parallel(BH, DV_PAD):
                                    O_acc[h, d] = O_acc[h, d] * alpha_sh[h]
                                T.gemm(P_sh, V_sh, O_acc)
                                T.sync_threads()

                            # Optional trailing odd tile (always resides in K0_sh / Tok0).
                            for _odd in T.serial(has_odd):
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

                                T.gemm(Q_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)
                                for h, j in T.Parallel(BH, BN):
                                    qh = q_head_base + h
                                    v_hj = (TokValid0_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                    S_frag[h, j] = T.if_then_else(v_hj, S_frag[h, j] * scale_log2e, neg_inf)
                                T.reduce_max(S_frag, row_max, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    m_old = m_local[h]
                                    m_new = T.max(m_old, row_max[h])
                                    m_local[h] = m_new
                                    shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                    shift[h] = shift_v
                                    a_v = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                    alpha[h] = a_v
                                    alpha_sh[h] = a_v
                                for h, j in T.Parallel(BH, BN):
                                    p_val = T.if_then_else(
                                        S_frag[h, j] > neg_thresh, T.exp2(S_frag[h, j] - shift[h]), 0.0
                                    )
                                    S_frag[h, j] = p_val
                                    P_sh[h, j] = T.Cast(ts, p_val)
                                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                                T.sync_threads()

                                for h, d in T.Parallel(BH, DV_PAD):
                                    O_acc[h, d] = O_acc[h, d] * alpha_sh[h]
                                T.gemm(P_sh, V_sh, O_acc)
                                T.sync_threads()
                    else:
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                t_loc = tile_base + j
                                in_tok = (j < BN) & (t_loc < total_toks)
                                t_safe = T.min(t_loc, total_toks - 1)
                                b_loc = (t_safe >> BS_SHIFT) if bs_is_pow2 else (t_safe // BS)
                                r_loc = (t_safe & BS_MASK) if bs_is_pow2 else (t_safe - b_loc * BS)
                                tok_v = ValidStarts_sh[T.min(b_loc, CHUNK_PAD - 1)] + r_loc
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

                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            # Overlap V_sh gather with Q @ K0 + softmax before the P @ V barrier (0 extra SMEM!).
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

                            T.gemm(Q_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                qh = q_head_base + h
                                v_hj = (TokValid0_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                S_frag[h, j] = T.if_then_else(v_hj, S_frag[h, j] * scale_log2e, neg_inf)

                            T.reduce_max(S_frag, row_max, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                m_old = m_local[h]
                                m_new = T.max(m_old, row_max[h])
                                m_local[h] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[h] = shift_v
                                a_v = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                alpha[h] = a_v
                                alpha_sh[h] = a_v
                            for h, j in T.Parallel(BH, BN):
                                p_val = T.if_then_else(S_frag[h, j] > neg_thresh, T.exp2(S_frag[h, j] - shift[h]), 0.0)
                                S_frag[h, j] = p_val
                                P_sh[h, j] = T.Cast(ts, p_val)
                            T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                            T.sync_threads()
                            for h, d in T.Parallel(BH, DV_PAD):
                                O_acc[h, d] = O_acc[h, d] * alpha_sh[h]
                            T.gemm(P_sh, V_sh, O_acc)
                            T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 2: Optional trailing incomplete-block tokens
            # ------------------------------------------------------------------
            if HAS_TAILS:
                for _wt in T.serial(q_active):
                    for t_step in T.serial(tail_num_tiles):
                        tile_base = t_step * BN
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
                        t_lim = T.min(BN, T_TAIL - tile_base)
                        for j in T.serial(t_lim):
                            any_v = any_v | TokValid0_sh[j]
                        has_tail_tile = T.if_then_else(any_v != 0, 1, 0)

                        for _ht in T.serial(has_tail_tile):
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid0_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(ok, K[b, TokIdx0_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    ok_kd = (TokValid0_sh[j] != 0) & (d < D)
                                    d_safe = T.min(d, D - 1)
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx0_sh[j])
                                        K0_sh[j, d] = T.if_then_else(ok_kd, K[b, tk, kv_h, d_safe], T.Cast(ts, 0.0))
                                    else:
                                        K0_sh[j, d] = T.if_then_else(
                                            ok_kd, K[b, TokIdx0_sh[j], kv_h, d_safe], T.Cast(ts, 0.0)
                                        )
                            T.sync_threads()

                            # Overlap V_sh gather with Q @ K0 + softmax before the P @ V barrier (0 extra SMEM!).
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

                            T.gemm(Q_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                qh = q_head_base + h
                                v_hj = (TokValid0_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                                S_frag[h, j] = T.if_then_else(v_hj, S_frag[h, j] * scale_log2e, neg_inf)

                            T.reduce_max(S_frag, row_max, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                m_old = m_local[h]
                                m_new = T.max(m_old, row_max[h])
                                m_local[h] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[h] = shift_v
                                a_v = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                alpha[h] = a_v
                                alpha_sh[h] = a_v
                            for h, j in T.Parallel(BH, BN):
                                p_val = T.if_then_else(S_frag[h, j] > neg_thresh, T.exp2(S_frag[h, j] - shift[h]), 0.0)
                                S_frag[h, j] = p_val
                                P_sh[h, j] = T.Cast(ts, p_val)
                            T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                            T.sync_threads()
                            for h, d in T.Parallel(BH, DV_PAD):
                                O_acc[h, d] = O_acc[h, d] * alpha_sh[h]
                            T.gemm(P_sh, V_sh, O_acc)
                            T.sync_threads()

            # ------------------------------------------------------------------
            # Epilogue: normalize Out and emit base-2 LSE
            # ------------------------------------------------------------------
            for h in T.Parallel(BH):
                il = T.if_then_else(l_local[h] > 0.0, 1.0 / T.max(l_local[h], 1.0e-30), 0.0)
                inv_l_sh[h] = T.if_then_else(q_active != 0, il, 0.0)
                if SAVE_LSE:
                    qh = q_head_base + h
                    if (qh < q_head_limit) & (qh < HQ):
                        LSE[row, qh] = T.if_then_else(
                            (q_active != 0) & (l_local[h] > 0.0),
                            m_local[h] + T.log2(T.max(l_local[h], 1.0e-30)),
                            neg_inf,
                        )
            T.sync_threads()
            for h, d in T.Parallel(BH, DV_PAD):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ) & (d < DV):
                    Out[row, qh, d] = T.Cast(ts, O_acc[h, d] * inv_l_sh[h])

    return qsa_block_sparse_fwd


def make_qsa_block_sparse_bwd_prim_func(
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
    """Build grouped-head BF16/FP16 Tensor-Core QSA block-sparse fused backward ``@T.prim_func``.

    Computes exact ``(dQ, dK, dV, dSte)`` in a single pass per CTA:
    * ``dQ`` accumulated race-free in FP32 fragments and written scaled once.
    * ``dK = scale * dS^T @ Q`` and ``dV = P^T @ dO`` staged through FP32 SMEM
      and accumulated via coalesced ``T.atomic_add``.
    * ``dSte[b, idx_h, q, blk] = sum_{h in group(idx_h)} sum_{valid tok in blk} dS``
      (exact unscaled FP32 straight-through block gradient; tail tokens excluded).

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
    STAGE_D = max(D_PAD, DV_PAD)
    SAME_D_DV = D_PAD == DV_PAD
    K_BLOCKS = int(k_blocks)
    K_BUF = max(1, K_BLOCKS)
    BS = int(block_size)

    HAS_TAILS = bool(has_tails) and int(tail_width) > 0
    T_TAIL = int(tail_width) if HAS_TAILS else 0
    T_BUF = max(1, T_TAIL)
    TAIL_R = R if HAS_TAILS else 1
    TAIL_H = HIDX if HAS_TAILS else 1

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
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)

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

    swap_grid = R > 65535
    grid_x = R if swap_grid else NUM_HEAD_GROUPS
    grid_y = NUM_HEAD_GROUPS if swap_grid else R

    d_aligned = D == D_PAD
    dv_aligned = DV == DV_PAD
    use_vec_bf16_k = d_aligned and (ts == "bfloat16")
    use_vec_bf16_v = dv_aligned and (ts == "bfloat16")
    use_int64_k = (B * KV * HKV * D) >= (1 << 30)
    use_int64_v = (B * KV * HKV * DV) >= (1 << 30)
    ste_block_aligned = HAS_STE and (BN % BS == 0) and (BS <= BN)
    blks_per_bn = BN // BS if ste_block_aligned else 1

    CHUNK_BLK = 256
    CHUNK_PAD = 256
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
    def qsa_block_sparse_bwd(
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
        dK_in: T.Tensor((B, KV, HKV, D), accum),
        dV_in: T.Tensor((B, KV, HKV, DV), accum),
        dSte_in: T.Tensor((STE_R, STE_H, STE_K), accum),
        dQ: T.Tensor((R, HQ, D), ts),
        dK_out: T.Tensor((B, KV, HKV, D), accum),
        dV_out: T.Tensor((B, KV, HKV, DV), accum),
        dSte_out: T.Tensor((STE_R, STE_H, STE_K), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                row = bx
                hg = by
            else:
                hg = bx
                row = by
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

            # Allocate 2D SMEM tiles first (1024-byte aligned on SM100).
            Q_sh = T.alloc_shared((BH, D_PAD), ts)
            dO_sh = T.alloc_shared((BH, DV_PAD), ts)
            K_sh = T.alloc_shared((BN, D_PAD), ts)
            V_sh = T.alloc_shared((BN, DV_PAD), ts)
            P_sh = T.alloc_shared((BH, BN), ts)
            dS_sh = T.alloc_shared((BH, BN), ts)
            Stage_sh = T.alloc_shared((BN, STAGE_D), accum)
            if HAS_STE:
                dS_f32_sh = T.alloc_shared((BH, BN), accum)
                ColSum_sh = T.alloc_shared((256,), accum)

            meta_sh = T.alloc_shared((256,), "int32")
            RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidSlot_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            TokIdx_sh = T.alloc_shared((256,), "int32")
            TokValid_sh = T.alloc_shared((256,), "int32")
            TokSlot_sh = T.alloc_shared((256,), "int32")
            LSE_sh = T.alloc_shared((256,), accum)
            Delta_sh = T.alloc_shared((256,), accum)
            lse_ok_sh = T.alloc_shared((256,), "int32")

            S_frag = T.alloc_fragment((BH, BN), accum)
            dP_frag = T.alloc_fragment((BH, BN), accum)
            dQ_acc = T.alloc_fragment((BH, D_PAD), accum)
            dK_frag = T.alloc_fragment((BN, D_PAD), accum)
            if not SAME_D_DV:
                dV_frag = T.alloc_fragment((BN, DV_PAD), accum)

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
            csum_v = T.alloc_var(accum)
            bsum_v = T.alloc_var(accum)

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

            # Load LSE / Delta into SMEM once per CTA (no fragment layout constraints).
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
            # Phase 1: Selected blocks (with exact FP32 dSte)
            # ------------------------------------------------------------------
            if K_BLOCKS > 0:
                for _work in T.serial(q_active):
                    for c_idx in T.serial(static_num_chunks):
                        for idx in T.serial(chunk_blk_iters):
                            kp = idx * THR + tid
                            if kp < CHUNK_BLK:
                                k_slot = c_idx * CHUNK_BLK + kp
                                if k_slot < K_BLOCKS:
                                    st = BlockStarts[row, idx_h, k_slot]
                                    ok_v = T.if_then_else((st >= 0) & (st < KV), 1, 0)
                                    if CHECK_CAUSAL_PHYS:
                                        ok_v = T.if_then_else(st > q_phys_val, 0, ok_v)
                                    if CHECK_CAUSAL_QPOS:
                                        ok_v = T.if_then_else(st > q_pos_val, 0, ok_v)
                                    if CHECK_CAUSAL_QI:
                                        ok_v = T.if_then_else(st > q_i, 0, ok_v)
                                    RawStarts_sh[kp] = T.if_then_else(ok_v != 0, st, -1)
                                else:
                                    RawStarts_sh[kp] = -1
                        T.sync_threads()

                        if tid == 0:
                            cnt_v = 0
                            for kp in T.serial(CHUNK_BLK):
                                st_v = RawStarts_sh[kp]
                                if st_v >= 0:
                                    c_slot = cnt_v & (CHUNK_PAD - 1)
                                    ValidStarts_sh[c_slot] = st_v
                                    ValidSlot_sh[c_slot] = c_idx * CHUNK_BLK + kp
                                    cnt_v = cnt_v + 1
                            meta_sh[4] = cnt_v * BS
                        T.sync_threads()

                        total_toks = meta_sh[4]
                        num_tiles = T.ceildiv(total_toks, BN)
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                if j < BN:
                                    t_loc = tile_base + j
                                    if t_loc < total_toks:
                                        b_loc = t_loc // BS
                                        r_loc = t_loc - b_loc * BS
                                        safe_bloc = T.min(b_loc, CHUNK_PAD - 1)
                                        tok_v = ValidStarts_sh[safe_bloc] + r_loc
                                        ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                        TokIdx_sh[j] = safe_tok_v
                                        TokValid_sh[j] = ok_v
                                        TokSlot_sh[j] = ValidSlot_sh[safe_bloc]
                                    else:
                                        TokIdx_sh[j] = 0
                                        TokValid_sh[j] = 0
                                        TokSlot_sh[j] = -1
                            T.sync_threads()

                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D_PAD:
                                        j = flat // D_PAD
                                        d = flat - j * D_PAD
                                        if (TokValid_sh[j] != 0) & (d < D):
                                            if use_int64_k:
                                                K_sh[j, d] = K[b, T.Cast("int64", TokIdx_sh[j]), kv_h, d]
                                            else:
                                                K_sh[j, d] = K[b, TokIdx_sh[j], kv_h, d]
                                        else:
                                            K_sh[j, d] = T.Cast(ts, 0.0)

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * DV_PAD:
                                        j = flat // DV_PAD
                                        d = flat - j * DV_PAD
                                        if (TokValid_sh[j] != 0) & (d < DV):
                                            if use_int64_v:
                                                V_sh[j, d] = V[b, T.Cast("int64", TokIdx_sh[j]), kv_h, d]
                                            else:
                                                V_sh[j, d] = V[b, TokIdx_sh[j], kv_h, d]
                                        else:
                                            V_sh[j, d] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                P_sh[h, j] = T.Cast(ts, p_val)
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                                if HAS_STE:
                                    dS_f32_sh[h, j] = ds_val
                            T.sync_threads()

                            # Exact FP32 straight-through block gradient: sum_{h in group, r in block} dS
                            if HAS_STE:
                                for idx in T.serial(bn_iters):
                                    j = idx * THR + tid
                                    if j < BN:
                                        csum_v = 0.0
                                        if TokValid_sh[j] != 0:
                                            for h in T.serial(q_head_cnt):
                                                csum_v = csum_v + dS_f32_sh[h, j]
                                        ColSum_sh[j] = csum_v
                                T.sync_threads()
                                if ste_block_aligned:
                                    for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                        bi = idx * THR + tid
                                        slot_b = TokSlot_sh[T.min(bi * BS, BN - 1)]
                                        if (bi < blks_per_bn) & (slot_b >= 0):
                                            bsum_v = 0.0
                                            for r in T.serial(BS):
                                                bsum_v = bsum_v + ColSum_sh[bi * BS + r]
                                            if bsum_v != 0.0:
                                                T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                                else:
                                    for idx in T.serial(bn_iters):
                                        j = idx * THR + tid
                                        if j < BN:
                                            slot_b = TokSlot_sh[j]
                                            if (slot_b >= 0) & (ColSum_sh[j] != 0.0):
                                                T.atomic_add(dSte_out[row, idx_h, slot_b], ColSum_sh[j])

                            # Race-free dQ accumulation
                            T.gemm(dS_sh, K_sh, dQ_acc)

                            # dK = scale * dS^T @ Q -> Stage_sh -> coalesced atomic_add
                            T.gemm(dS_sh, Q_sh, dK_frag, transpose_A=True, clear_accum=True)
                            for j, d in T.Parallel(BN, D_PAD):
                                Stage_sh[j, d] = dK_frag[j, d] * scale_f
                            T.sync_threads()
                            for idx in T.serial(k_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if (TokValid_sh[j] != 0) & (d < D):
                                        if use_int64_k:
                                            tk_i64 = T.Cast("int64", TokIdx_sh[j])
                                            T.atomic_add(dK_out[b, tk_i64, kv_h, d], Stage_sh[j, d])
                                        else:
                                            T.atomic_add(dK_out[b, TokIdx_sh[j], kv_h, d], Stage_sh[j, d])
                            T.sync_threads()

                            # dV = P^T @ dO -> Stage_sh -> coalesced atomic_add
                            if SAME_D_DV:
                                T.gemm(P_sh, dO_sh, dK_frag, transpose_A=True, clear_accum=True)
                                for j, d in T.Parallel(BN, DV_PAD):
                                    Stage_sh[j, d] = dK_frag[j, d]
                            else:
                                T.gemm(P_sh, dO_sh, dV_frag, transpose_A=True, clear_accum=True)
                                for j, d in T.Parallel(BN, DV_PAD):
                                    Stage_sh[j, d] = dV_frag[j, d]
                            T.sync_threads()
                            for idx in T.serial(v_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    if (TokValid_sh[j] != 0) & (d < DV):
                                        if use_int64_v:
                                            tk_i64 = T.Cast("int64", TokIdx_sh[j])
                                            T.atomic_add(dV_out[b, tk_i64, kv_h, d], Stage_sh[j, d])
                                        else:
                                            T.atomic_add(dV_out[b, TokIdx_sh[j], kv_h, d], Stage_sh[j, d])
                            T.sync_threads()

            # ------------------------------------------------------------------
            # Phase 2: Optional trailing tokens (zero STE contribution)
            # ------------------------------------------------------------------
            if HAS_TAILS:
                for _wt in T.serial(q_active):
                    for t_step in T.serial(tail_num_tiles):
                        tile_base = t_step * BN
                        for idx in T.serial(bn_iters):
                            j = idx * THR + tid
                            if j < BN:
                                t_loc = tile_base + j
                                if t_loc < T_TAIL:
                                    tok_v = TailIndices[row, idx_h, t_loc]
                                    ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                    TokIdx_sh[j] = safe_tok_v
                                    TokValid_sh[j] = ok_v
                                else:
                                    TokIdx_sh[j] = 0
                                    TokValid_sh[j] = 0
                        T.sync_threads()

                        if tid == 0:
                            any_v = 0
                            t_lim = T.min(BN, T_TAIL - tile_base)
                            for j in T.serial(t_lim):
                                if TokValid_sh[j] != 0:
                                    any_v = 1
                            meta_sh[5] = any_v
                        T.sync_threads()

                        has_tail_tile = meta_sh[5]
                        for _ht in T.serial(has_tail_tile):
                            if use_vec_bf16_k:
                                for j, d in T.Parallel(BN, D_PAD):
                                    ok = TokValid_sh[j] != 0
                                    if use_int64_k:
                                        tk = T.Cast("int64", TokIdx_sh[j])
                                        K_sh[j, d] = T.if_then_else(ok, K[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        K_sh[j, d] = T.if_then_else(ok, K[b, TokIdx_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(k_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D_PAD:
                                        j = flat // D_PAD
                                        d = flat - j * D_PAD
                                        if (TokValid_sh[j] != 0) & (d < D):
                                            if use_int64_k:
                                                K_sh[j, d] = K[b, T.Cast("int64", TokIdx_sh[j]), kv_h, d]
                                            else:
                                                K_sh[j, d] = K[b, TokIdx_sh[j], kv_h, d]
                                        else:
                                            K_sh[j, d] = T.Cast(ts, 0.0)

                            if use_vec_bf16_v:
                                for j, d in T.Parallel(BN, DV_PAD):
                                    ok = TokValid_sh[j] != 0
                                    if use_int64_v:
                                        tk = T.Cast("int64", TokIdx_sh[j])
                                        V_sh[j, d] = T.if_then_else(ok, V[b, tk, kv_h, d], T.Cast(ts, 0.0))
                                    else:
                                        V_sh[j, d] = T.if_then_else(ok, V[b, TokIdx_sh[j], kv_h, d], T.Cast(ts, 0.0))
                            else:
                                for idx in T.serial(v_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * DV_PAD:
                                        j = flat // DV_PAD
                                        d = flat - j * DV_PAD
                                        if (TokValid_sh[j] != 0) & (d < DV):
                                            if use_int64_v:
                                                V_sh[j, d] = V[b, T.Cast("int64", TokIdx_sh[j]), kv_h, d]
                                            else:
                                                V_sh[j, d] = V[b, TokIdx_sh[j], kv_h, d]
                                        else:
                                            V_sh[j, d] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True, clear_accum=True)
                            T.gemm(dO_sh, V_sh, dP_frag, transpose_B=True, clear_accum=True)

                            for h, j in T.Parallel(BH, BN):
                                ok_hj = (lse_ok_sh[h] != 0) & (TokValid_sh[j] != 0)
                                p_val = T.if_then_else(ok_hj, T.exp2(S_frag[h, j] * scale_log2e - LSE_sh[h]), 0.0)
                                ds_val = p_val * (dP_frag[h, j] - Delta_sh[h])
                                P_sh[h, j] = T.Cast(ts, p_val)
                                dS_sh[h, j] = T.Cast(ts, ds_val)
                            T.sync_threads()

                            T.gemm(dS_sh, K_sh, dQ_acc)

                            T.gemm(dS_sh, Q_sh, dK_frag, transpose_A=True, clear_accum=True)
                            for j, d in T.Parallel(BN, D_PAD):
                                Stage_sh[j, d] = dK_frag[j, d] * scale_f
                            T.sync_threads()
                            for idx in T.serial(k_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if (TokValid_sh[j] != 0) & (d < D):
                                        if use_int64_k:
                                            tk_i64 = T.Cast("int64", TokIdx_sh[j])
                                            T.atomic_add(dK_out[b, tk_i64, kv_h, d], Stage_sh[j, d])
                                        else:
                                            T.atomic_add(dK_out[b, TokIdx_sh[j], kv_h, d], Stage_sh[j, d])
                            T.sync_threads()

                            if SAME_D_DV:
                                T.gemm(P_sh, dO_sh, dK_frag, transpose_A=True, clear_accum=True)
                                for j, d in T.Parallel(BN, DV_PAD):
                                    Stage_sh[j, d] = dK_frag[j, d]
                            else:
                                T.gemm(P_sh, dO_sh, dV_frag, transpose_A=True, clear_accum=True)
                                for j, d in T.Parallel(BN, DV_PAD):
                                    Stage_sh[j, d] = dV_frag[j, d]
                            T.sync_threads()
                            for idx in T.serial(v_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    if (TokValid_sh[j] != 0) & (d < DV):
                                        if use_int64_v:
                                            tk_i64 = T.Cast("int64", TokIdx_sh[j])
                                            T.atomic_add(dV_out[b, tk_i64, kv_h, d], Stage_sh[j, d])
                                        else:
                                            T.atomic_add(dV_out[b, TokIdx_sh[j], kv_h, d], Stage_sh[j, d])
                            T.sync_threads()

            # Epilogue: write scaled dQ
            for h, d in T.Parallel(BH, D_PAD):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ) & (d < D):
                    dQ[row, qh, d] = T.Cast(ts, dQ_acc[h, d] * scale_f)

    return qsa_block_sparse_bwd


def make_qsa_block_sparse_fwd_fp32_prim_func(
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
    causal: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    has_q_phys: bool,
    has_key_valid: bool,
    has_segments: bool,
    softmax_scale: float,
    block_h: int = 16,
    block_n: int = 32,
    threads: int = 128,
    save_lse: bool = False,
):
    """Build exact IEEE-754 ``float32`` QSA block-sparse forward ``@T.prim_func``.

    Avoids TF32 10-bit mantissa truncation for ``float32`` inputs (matching XLA
    ``Precision.HIGHEST`` to ``~1e-6``).
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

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
    D_PAD = _align_to(D, 16)
    DV_PAD = _align_to(DV, 16)
    K_BLOCKS = int(k_blocks)
    K_BUF = max(1, K_BLOCKS)
    BS = int(block_size)

    HAS_TAILS = bool(has_tails) and int(tail_width) > 0
    T_TAIL = int(tail_width) if HAS_TAILS else 0
    T_BUF = max(1, T_TAIL)
    TAIL_R = R if HAS_TAILS else 1
    TAIL_H = HIDX if HAS_TAILS else 1

    CAUSAL = bool(causal)
    HAS_Q_POS = bool(has_q_pos)
    HAS_KV_POS = bool(has_kv_pos) and HAS_Q_POS
    HAS_Q_PHYS = bool(has_q_phys)
    HAS_KEY_VALID = bool(has_key_valid)
    HAS_SEG = bool(has_segments)
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)
    SAVE_LSE = bool(save_lse)

    QPOS_R = R if HAS_Q_POS else 1
    KVPOS_B = B if HAS_KV_POS else 1
    KVPOS_K = KV if HAS_KV_POS else 1
    QPHYS_R = R if HAS_Q_PHYS else 1
    KVAL_B = B if HAS_KEY_VALID else 1
    KVAL_K = KV if HAS_KEY_VALID else 1
    SEG_R = R if HAS_SEG else 1
    KVSEG_B = B if HAS_SEG else 1
    KVSEG_K = KV if HAS_SEG else 1
    LSE_R = R if SAVE_LSE else 1
    LSE_H = HQ if SAVE_LSE else 1

    NUM_GROUPS = math.lcm(HIDX, HKV)
    Q_PER_GROUP = HQ // NUM_GROUPS
    KV_REPEAT = NUM_GROUPS // HKV
    IDX_REPEAT = NUM_GROUPS // HIDX

    BH = int(block_h)
    BN = int(block_n)
    THR = int(threads)
    HEAD_SUBS = (Q_PER_GROUP + BH - 1) // BH
    NUM_HEAD_GROUPS = NUM_GROUPS * HEAD_SUBS

    swap_grid = R > 65535
    grid_x = R if swap_grid else NUM_HEAD_GROUPS
    grid_y = NUM_HEAD_GROUPS if swap_grid else R

    CHUNK_BLK = 256
    CHUNK_PAD = 256
    static_num_chunks = (K_BLOCKS + CHUNK_BLK - 1) // CHUNK_BLK if K_BLOCKS > 0 else 0
    tail_num_tiles = (T_TAIL + BN - 1) // BN if HAS_TAILS else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_fwd_fp32(
        Q: T.Tensor((R, HQ, D), accum),
        K: T.Tensor((B, KV, HKV, D), accum),
        V: T.Tensor((B, KV, HKV, DV), accum),
        BlockStarts: T.Tensor((R, HIDX, K_BUF), "int32"),
        TailIndices: T.Tensor((TAIL_R, TAIL_H, T_BUF), "int32"),
        QPos: T.Tensor((QPOS_R,), "int32"),
        KVPos: T.Tensor((KVPOS_B, KVPOS_K), "int32"),
        QPhys: T.Tensor((QPHYS_R,), "int32"),
        KeyValid: T.Tensor((KVAL_B, KVAL_K), "int32"),
        QSeg: T.Tensor((SEG_R,), "int32"),
        KVSeg: T.Tensor((KVSEG_B, KVSEG_K), "int32"),
        Out: T.Tensor((R, HQ, DV), accum),
        LSE: T.Tensor((LSE_R, LSE_H), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                row = bx
                hg = by
            else:
                hg = bx
                row = by
            tid = T.get_thread_binding(0)

            _opt_ref = T.alloc_fragment((1,), "int32")
            if K_BLOCKS == 0:
                _opt_ref[0] = BlockStarts[0, 0, 0]
            if not HAS_TAILS:
                _opt_ref[0] = TailIndices[0, 0, 0]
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
            if not SAVE_LSE:
                if (row == 0) & (hg == 0) & (tid == 0):
                    LSE[0, 0] = 0.0

            Q_sh = T.alloc_shared((BH, D_PAD), accum)
            K_sh = T.alloc_shared((BN, D_PAD), accum)
            V_sh = T.alloc_shared((BN, DV_PAD), accum)
            O_sh = T.alloc_shared((BH, DV_PAD), accum)
            S_sh = T.alloc_shared((BH, BN), accum)
            P_sh = T.alloc_shared((BH, BN), accum)

            meta_sh = T.alloc_shared((256,), "int32")
            RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            TokIdx_sh = T.alloc_shared((256,), "int32")
            TokValid_sh = T.alloc_shared((256,), "int32")
            m_sh = T.alloc_shared((256,), accum)
            l_sh = T.alloc_shared((256,), accum)
            alpha_sh = T.alloc_shared((256,), accum)

            b = row // QL
            q_i = row - b * QL
            grp = hg // HEAD_SUBS
            head_sub = hg - grp * HEAD_SUBS
            kv_h = grp // KV_REPEAT
            idx_h = grp // IDX_REPEAT
            q_head_base = grp * Q_PER_GROUP + head_sub * BH
            q_head_limit = (grp + 1) * Q_PER_GROUP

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
            dot_v = T.alloc_var(accum)
            m_old_v = T.alloc_var(accum)
            m_new_v = T.alloc_var(accum)
            shift_v = T.alloc_var(accum)
            a_v = T.alloc_var(accum)
            rsum_v = T.alloc_var(accum)
            pv_v = T.alloc_var(accum)
            il_v = T.alloc_var(accum)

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
            for idx in T.serial(T.ceildiv(BH * DV_PAD, THR)):
                flat = idx * THR + tid
                if flat < BH * DV_PAD:
                    O_sh[flat // DV_PAD, flat - (flat // DV_PAD) * DV_PAD] = 0.0
            if tid < BH:
                m_sh[tid] = neg_inf
                l_sh[tid] = 0.0
                alpha_sh[tid] = 0.0
            T.sync_threads()

            q_phys_val = meta_sh[0]
            q_pos_val = meta_sh[1]
            q_seg_val = meta_sh[2]
            q_active = meta_sh[3]

            for _q in T.serial(q_active):
                for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                    flat = idx * THR + tid
                    if flat < BH * D_PAD:
                        h = flat // D_PAD
                        d = flat - h * D_PAD
                        qh = q_head_base + h
                        if (qh < q_head_limit) & (qh < HQ) & (d < D):
                            Q_sh[h, d] = Q[row, qh, d]
                        else:
                            Q_sh[h, d] = 0.0
                T.sync_threads()

            if K_BLOCKS > 0:
                for _work in T.serial(q_active):
                    for c_idx in T.serial(static_num_chunks):
                        for idx in T.serial(T.ceildiv(CHUNK_BLK, THR)):
                            kp = idx * THR + tid
                            if kp < CHUNK_BLK:
                                k_slot = c_idx * CHUNK_BLK + kp
                                if k_slot < K_BLOCKS:
                                    st = BlockStarts[row, idx_h, k_slot]
                                    ok_v = T.if_then_else((st >= 0) & (st < KV), 1, 0)
                                    if CHECK_CAUSAL_PHYS:
                                        ok_v = T.if_then_else(st > q_phys_val, 0, ok_v)
                                    if CHECK_CAUSAL_QPOS:
                                        ok_v = T.if_then_else(st > q_pos_val, 0, ok_v)
                                    if CHECK_CAUSAL_QI:
                                        ok_v = T.if_then_else(st > q_i, 0, ok_v)
                                    RawStarts_sh[kp] = T.if_then_else(ok_v != 0, st, -1)
                                else:
                                    RawStarts_sh[kp] = -1
                        T.sync_threads()

                        if tid == 0:
                            cnt_v = 0
                            for kp in T.serial(CHUNK_BLK):
                                st_v = RawStarts_sh[kp]
                                if st_v >= 0:
                                    ValidStarts_sh[cnt_v & (CHUNK_PAD - 1)] = st_v
                                    cnt_v = cnt_v + 1
                            meta_sh[4] = cnt_v * BS
                        T.sync_threads()

                        total_toks = meta_sh[4]
                        num_tiles = T.ceildiv(total_toks, BN)
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(T.ceildiv(BN, THR)):
                                j = idx * THR + tid
                                if j < BN:
                                    t_loc = tile_base + j
                                    if t_loc < total_toks:
                                        b_loc = t_loc // BS
                                        r_loc = t_loc - b_loc * BS
                                        tok_v = ValidStarts_sh[T.min(b_loc, CHUNK_PAD - 1)] + r_loc
                                        ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                        TokIdx_sh[j] = safe_tok_v
                                        TokValid_sh[j] = ok_v
                                    else:
                                        TokIdx_sh[j] = 0
                                        TokValid_sh[j] = 0
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    K_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < D),
                                        K[b, TokIdx_sh[j], kv_h, T.min(d, D - 1)],
                                        0.0,
                                    )
                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    V_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < DV),
                                        V[b, TokIdx_sh[j], kv_h, T.min(d, DV - 1)],
                                        0.0,
                                    )
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * BN, THR)):
                                flat = idx * THR + tid
                                if flat < BH * BN:
                                    h = flat // BN
                                    j = flat - h * BN
                                    qh = q_head_base + h
                                    if (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ):
                                        dot_v = 0.0
                                        for d in T.serial(D):
                                            dot_v = dot_v + Q_sh[h, d] * K_sh[j, d]
                                        S_sh[h, j] = dot_v * scale_log2e
                                    else:
                                        S_sh[h, j] = neg_inf
                            T.sync_threads()

                            if tid < BH:
                                m_old_v = m_sh[tid]
                                m_new_v = m_old_v
                                for j in T.serial(BN):
                                    m_new_v = T.max(m_new_v, S_sh[tid, j])
                                m_sh[tid] = m_new_v
                                shift_v = T.if_then_else(m_new_v > neg_thresh, m_new_v, 0.0)
                                a_v = T.if_then_else(m_old_v > neg_thresh, T.exp2(m_old_v - shift_v), 0.0)
                                alpha_sh[tid] = a_v
                                rsum_v = 0.0
                                for j in T.serial(BN):
                                    pv_v = T.if_then_else(S_sh[tid, j] > neg_thresh, T.exp2(S_sh[tid, j] - shift_v), 0.0)
                                    P_sh[tid, j] = pv_v
                                    rsum_v = rsum_v + pv_v
                                l_sh[tid] = l_sh[tid] * a_v + rsum_v
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BH * DV_PAD:
                                    h = flat // DV_PAD
                                    d = flat - h * DV_PAD
                                    if d < DV:
                                        dot_v = O_sh[h, d] * alpha_sh[h]
                                        for j in T.serial(BN):
                                            dot_v = dot_v + P_sh[h, j] * V_sh[j, d]
                                        O_sh[h, d] = dot_v
                            T.sync_threads()

            if HAS_TAILS:
                for _wt in T.serial(q_active):
                    for t_step in T.serial(tail_num_tiles):
                        tile_base = t_step * BN
                        for idx in T.serial(T.ceildiv(BN, THR)):
                            j = idx * THR + tid
                            if j < BN:
                                t_loc = tile_base + j
                                if t_loc < T_TAIL:
                                    tok_v = TailIndices[row, idx_h, t_loc]
                                    ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                    TokIdx_sh[j] = safe_tok_v
                                    TokValid_sh[j] = ok_v
                                else:
                                    TokIdx_sh[j] = 0
                                    TokValid_sh[j] = 0
                        T.sync_threads()

                        if tid == 0:
                            any_v = 0
                            t_lim = T.min(BN, T_TAIL - tile_base)
                            for j in T.serial(t_lim):
                                if TokValid_sh[j] != 0:
                                    any_v = 1
                            meta_sh[5] = any_v
                        T.sync_threads()

                        has_tail_tile = meta_sh[5]
                        for _ht in T.serial(has_tail_tile):
                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    K_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < D),
                                        K[b, TokIdx_sh[j], kv_h, T.min(d, D - 1)],
                                        0.0,
                                    )
                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    V_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < DV),
                                        V[b, TokIdx_sh[j], kv_h, T.min(d, DV - 1)],
                                        0.0,
                                    )
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * BN, THR)):
                                flat = idx * THR + tid
                                if flat < BH * BN:
                                    h = flat // BN
                                    j = flat - h * BN
                                    qh = q_head_base + h
                                    if (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ):
                                        dot_v = 0.0
                                        for d in T.serial(D):
                                            dot_v = dot_v + Q_sh[h, d] * K_sh[j, d]
                                        S_sh[h, j] = dot_v * scale_log2e
                                    else:
                                        S_sh[h, j] = neg_inf
                            T.sync_threads()

                            if tid < BH:
                                m_old_v = m_sh[tid]
                                m_new_v = m_old_v
                                for j in T.serial(BN):
                                    m_new_v = T.max(m_new_v, S_sh[tid, j])
                                m_sh[tid] = m_new_v
                                shift_v = T.if_then_else(m_new_v > neg_thresh, m_new_v, 0.0)
                                a_v = T.if_then_else(m_old_v > neg_thresh, T.exp2(m_old_v - shift_v), 0.0)
                                alpha_sh[tid] = a_v
                                rsum_v = 0.0
                                for j in T.serial(BN):
                                    pv_v = T.if_then_else(S_sh[tid, j] > neg_thresh, T.exp2(S_sh[tid, j] - shift_v), 0.0)
                                    P_sh[tid, j] = pv_v
                                    rsum_v = rsum_v + pv_v
                                l_sh[tid] = l_sh[tid] * a_v + rsum_v
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BH * DV_PAD:
                                    h = flat // DV_PAD
                                    d = flat - h * DV_PAD
                                    if d < DV:
                                        dot_v = O_sh[h, d] * alpha_sh[h]
                                        for j in T.serial(BN):
                                            dot_v = dot_v + P_sh[h, j] * V_sh[j, d]
                                        O_sh[h, d] = dot_v
                            T.sync_threads()

            if tid < BH:
                il_v = T.if_then_else((q_active != 0) & (l_sh[tid] > 0.0), 1.0 / T.max(l_sh[tid], 1.0e-30), 0.0)
                alpha_sh[tid] = il_v
                if SAVE_LSE:
                    qh = q_head_base + tid
                    if (qh < q_head_limit) & (qh < HQ):
                        LSE[row, qh] = T.if_then_else(
                            (q_active != 0) & (l_sh[tid] > 0.0),
                            m_sh[tid] + T.log2(T.max(l_sh[tid], 1.0e-30)),
                            neg_inf,
                        )
            T.sync_threads()
            for idx in T.serial(T.ceildiv(BH * DV_PAD, THR)):
                flat = idx * THR + tid
                if flat < BH * DV_PAD:
                    h = flat // DV_PAD
                    d = flat - h * DV_PAD
                    qh = q_head_base + h
                    if (qh < q_head_limit) & (qh < HQ) & (d < DV):
                        Out[row, qh, d] = O_sh[h, d] * alpha_sh[h]

    return qsa_block_sparse_fwd_fp32


def make_qsa_block_sparse_bwd_fp32_prim_func(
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
    block_h: int = 16,
    block_n: int = 32,
    threads: int = 128,
):
    """Build exact IEEE-754 ``float32`` QSA block-sparse fused backward ``@T.prim_func``."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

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
    D_PAD = _align_to(D, 16)
    DV_PAD = _align_to(DV, 16)
    K_BLOCKS = int(k_blocks)
    K_BUF = max(1, K_BLOCKS)
    BS = int(block_size)

    HAS_TAILS = bool(has_tails) and int(tail_width) > 0
    T_TAIL = int(tail_width) if HAS_TAILS else 0
    T_BUF = max(1, T_TAIL)
    TAIL_R = R if HAS_TAILS else 1
    TAIL_H = HIDX if HAS_TAILS else 1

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
    CHECK_CAUSAL_PHYS = CAUSAL and HAS_Q_PHYS
    CHECK_CAUSAL_KVPOS = CAUSAL and HAS_Q_POS and HAS_KV_POS
    CHECK_CAUSAL_QPOS = CAUSAL and HAS_Q_POS and (not HAS_KV_POS)
    CHECK_CAUSAL_QI = CAUSAL and (not HAS_Q_POS) and (not HAS_Q_PHYS)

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

    swap_grid = R > 65535
    grid_x = R if swap_grid else NUM_HEAD_GROUPS
    grid_y = NUM_HEAD_GROUPS if swap_grid else R

    CHUNK_BLK = 256
    CHUNK_PAD = 256
    static_num_chunks = (K_BLOCKS + CHUNK_BLK - 1) // CHUNK_BLK if K_BLOCKS > 0 else 0
    tail_num_tiles = (T_TAIL + BN - 1) // BN if HAS_TAILS else 0
    ste_block_aligned = HAS_STE and (BN % BS == 0) and (BS <= BN)
    blks_per_bn = BN // BS if ste_block_aligned else 1

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def qsa_block_sparse_bwd_fp32(
        Q: T.Tensor((R, HQ, D), accum),
        K: T.Tensor((B, KV, HKV, D), accum),
        V: T.Tensor((B, KV, HKV, DV), accum),
        dO: T.Tensor((R, HQ, DV), accum),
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
        dK_in: T.Tensor((B, KV, HKV, D), accum),
        dV_in: T.Tensor((B, KV, HKV, DV), accum),
        dSte_in: T.Tensor((STE_R, STE_H, STE_K), accum),
        dQ: T.Tensor((R, HQ, D), accum),
        dK_out: T.Tensor((B, KV, HKV, D), accum),
        dV_out: T.Tensor((B, KV, HKV, DV), accum),
        dSte_out: T.Tensor((STE_R, STE_H, STE_K), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                row = bx
                hg = by
            else:
                hg = bx
                row = by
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

            Q_sh = T.alloc_shared((BH, D_PAD), accum)
            dO_sh = T.alloc_shared((BH, DV_PAD), accum)
            K_sh = T.alloc_shared((BN, D_PAD), accum)
            V_sh = T.alloc_shared((BN, DV_PAD), accum)
            dQ_sh = T.alloc_shared((BH, D_PAD), accum)
            P_sh = T.alloc_shared((BH, BN), accum)
            dS_sh = T.alloc_shared((BH, BN), accum)

            meta_sh = T.alloc_shared((256,), "int32")
            RawStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidStarts_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            ValidSlot_sh = T.alloc_shared((CHUNK_PAD,), "int32")
            TokIdx_sh = T.alloc_shared((256,), "int32")
            TokValid_sh = T.alloc_shared((256,), "int32")
            TokSlot_sh = T.alloc_shared((256,), "int32")
            LSE_sh = T.alloc_shared((256,), accum)
            Delta_sh = T.alloc_shared((256,), accum)
            lse_ok_sh = T.alloc_shared((256,), "int32")
            if HAS_STE:
                ColSum_sh = T.alloc_shared((256,), accum)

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
            s_v = T.alloc_var(accum)
            dp_v = T.alloc_var(accum)
            p_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            csum_v = T.alloc_var(accum)
            bsum_v = T.alloc_var(accum)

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
            for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                flat = idx * THR + tid
                if flat < BH * D_PAD:
                    dQ_sh[flat // D_PAD, flat - (flat // D_PAD) * D_PAD] = 0.0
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

            for _q in T.serial(q_active):
                for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                    flat = idx * THR + tid
                    if flat < BH * D_PAD:
                        h = flat // D_PAD
                        d = flat - h * D_PAD
                        qh = q_head_base + h
                        Q_sh[h, d] = T.if_then_else(
                            (qh < q_head_limit) & (qh < HQ) & (d < D),
                            Q[row, T.min(qh, HQ - 1), T.min(d, D - 1)],
                            0.0,
                        )
                for idx in T.serial(T.ceildiv(BH * DV_PAD, THR)):
                    flat = idx * THR + tid
                    if flat < BH * DV_PAD:
                        h = flat // DV_PAD
                        d = flat - h * DV_PAD
                        qh = q_head_base + h
                        dO_sh[h, d] = T.if_then_else(
                            (qh < q_head_limit) & (qh < HQ) & (d < DV),
                            dO[row, T.min(qh, HQ - 1), T.min(d, DV - 1)],
                            0.0,
                        )
            T.sync_threads()

            if K_BLOCKS > 0:
                for _work in T.serial(q_active):
                    for c_idx in T.serial(static_num_chunks):
                        for idx in T.serial(T.ceildiv(CHUNK_BLK, THR)):
                            kp = idx * THR + tid
                            if kp < CHUNK_BLK:
                                k_slot = c_idx * CHUNK_BLK + kp
                                if k_slot < K_BLOCKS:
                                    st = BlockStarts[row, idx_h, k_slot]
                                    ok_v = T.if_then_else((st >= 0) & (st < KV), 1, 0)
                                    if CHECK_CAUSAL_PHYS:
                                        ok_v = T.if_then_else(st > q_phys_val, 0, ok_v)
                                    if CHECK_CAUSAL_QPOS:
                                        ok_v = T.if_then_else(st > q_pos_val, 0, ok_v)
                                    if CHECK_CAUSAL_QI:
                                        ok_v = T.if_then_else(st > q_i, 0, ok_v)
                                    RawStarts_sh[kp] = T.if_then_else(ok_v != 0, st, -1)
                                else:
                                    RawStarts_sh[kp] = -1
                        T.sync_threads()

                        if tid == 0:
                            cnt_v = 0
                            for kp in T.serial(CHUNK_BLK):
                                st_v = RawStarts_sh[kp]
                                if st_v >= 0:
                                    c_slot = cnt_v & (CHUNK_PAD - 1)
                                    ValidStarts_sh[c_slot] = st_v
                                    ValidSlot_sh[c_slot] = c_idx * CHUNK_BLK + kp
                                    cnt_v = cnt_v + 1
                            meta_sh[4] = cnt_v * BS
                        T.sync_threads()

                        total_toks = meta_sh[4]
                        num_tiles = T.ceildiv(total_toks, BN)
                        for t_step in T.serial(num_tiles):
                            tile_base = t_step * BN
                            for idx in T.serial(T.ceildiv(BN, THR)):
                                j = idx * THR + tid
                                if j < BN:
                                    t_loc = tile_base + j
                                    if t_loc < total_toks:
                                        b_loc = t_loc // BS
                                        r_loc = t_loc - b_loc * BS
                                        safe_bloc = T.min(b_loc, CHUNK_PAD - 1)
                                        tok_v = ValidStarts_sh[safe_bloc] + r_loc
                                        ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                        TokIdx_sh[j] = safe_tok_v
                                        TokValid_sh[j] = ok_v
                                        TokSlot_sh[j] = ValidSlot_sh[safe_bloc]
                                    else:
                                        TokIdx_sh[j] = 0
                                        TokValid_sh[j] = 0
                                        TokSlot_sh[j] = -1
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    K_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < D),
                                        K[b, TokIdx_sh[j], kv_h, T.min(d, D - 1)],
                                        0.0,
                                    )
                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    V_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < DV),
                                        V[b, TokIdx_sh[j], kv_h, T.min(d, DV - 1)],
                                        0.0,
                                    )
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * BN, THR)):
                                flat = idx * THR + tid
                                if flat < BH * BN:
                                    h = flat // BN
                                    j = flat - h * BN
                                    if (lse_ok_sh[h] != 0) & (TokValid_sh[j] != 0):
                                        s_v = 0.0
                                        for d in T.serial(D):
                                            s_v = s_v + Q_sh[h, d] * K_sh[j, d]
                                        dp_v = 0.0
                                        for d in T.serial(DV):
                                            dp_v = dp_v + dO_sh[h, d] * V_sh[j, d]
                                        p_v = T.exp2(s_v * scale_log2e - LSE_sh[h])
                                        P_sh[h, j] = p_v
                                        dS_sh[h, j] = p_v * (dp_v - Delta_sh[h])
                                    else:
                                        P_sh[h, j] = 0.0
                                        dS_sh[h, j] = 0.0
                            T.sync_threads()

                            if HAS_STE:
                                for idx in T.serial(T.ceildiv(BN, THR)):
                                    j = idx * THR + tid
                                    if j < BN:
                                        csum_v = 0.0
                                        if TokValid_sh[j] != 0:
                                            for h in T.serial(q_head_cnt):
                                                csum_v = csum_v + dS_sh[h, j]
                                        ColSum_sh[j] = csum_v
                                T.sync_threads()
                                if ste_block_aligned:
                                    for idx in T.serial(T.ceildiv(blks_per_bn, THR)):
                                        bi = idx * THR + tid
                                        slot_b = TokSlot_sh[T.min(bi * BS, BN - 1)]
                                        if (bi < blks_per_bn) & (slot_b >= 0):
                                            bsum_v = 0.0
                                            for r in T.serial(BS):
                                                bsum_v = bsum_v + ColSum_sh[bi * BS + r]
                                            if bsum_v != 0.0:
                                                T.atomic_add(dSte_out[row, idx_h, slot_b], bsum_v)
                                else:
                                    for idx in T.serial(T.ceildiv(BN, THR)):
                                        j = idx * THR + tid
                                        if j < BN:
                                            slot_b = TokSlot_sh[j]
                                            if (slot_b >= 0) & (ColSum_sh[j] != 0.0):
                                                T.atomic_add(dSte_out[row, idx_h, slot_b], ColSum_sh[j])

                            for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BH * D_PAD:
                                    h = flat // D_PAD
                                    d = flat - h * D_PAD
                                    if d < D:
                                        acc_v = dQ_sh[h, d]
                                        for j in T.serial(BN):
                                            acc_v = acc_v + dS_sh[h, j] * K_sh[j, d]
                                        dQ_sh[h, d] = acc_v

                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if (TokValid_sh[j] != 0) & (d < D):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            acc_v = acc_v + dS_sh[h, j] * Q_sh[h, d]
                                        if acc_v != 0.0:
                                            T.atomic_add(dK_out[b, TokIdx_sh[j], kv_h, d], acc_v * scale_f)

                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    if (TokValid_sh[j] != 0) & (d < DV):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            acc_v = acc_v + P_sh[h, j] * dO_sh[h, d]
                                        if acc_v != 0.0:
                                            T.atomic_add(dV_out[b, TokIdx_sh[j], kv_h, d], acc_v)
                            T.sync_threads()

            if HAS_TAILS:
                for _wt in T.serial(q_active):
                    for t_step in T.serial(tail_num_tiles):
                        tile_base = t_step * BN
                        for idx in T.serial(T.ceildiv(BN, THR)):
                            j = idx * THR + tid
                            if j < BN:
                                t_loc = tile_base + j
                                if t_loc < T_TAIL:
                                    tok_v = TailIndices[row, idx_h, t_loc]
                                    ok_v = T.if_then_else((tok_v >= 0) & (tok_v < KV), 1, 0)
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
                                    TokIdx_sh[j] = safe_tok_v
                                    TokValid_sh[j] = ok_v
                                else:
                                    TokIdx_sh[j] = 0
                                    TokValid_sh[j] = 0
                        T.sync_threads()

                        if tid == 0:
                            any_v = 0
                            t_lim = T.min(BN, T_TAIL - tile_base)
                            for j in T.serial(t_lim):
                                if TokValid_sh[j] != 0:
                                    any_v = 1
                            meta_sh[5] = any_v
                        T.sync_threads()

                        has_tail_tile = meta_sh[5]
                        for _ht in T.serial(has_tail_tile):
                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    K_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < D),
                                        K[b, TokIdx_sh[j], kv_h, T.min(d, D - 1)],
                                        0.0,
                                    )
                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    V_sh[j, d] = T.if_then_else(
                                        (TokValid_sh[j] != 0) & (d < DV),
                                        V[b, TokIdx_sh[j], kv_h, T.min(d, DV - 1)],
                                        0.0,
                                    )
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * BN, THR)):
                                flat = idx * THR + tid
                                if flat < BH * BN:
                                    h = flat // BN
                                    j = flat - h * BN
                                    if (lse_ok_sh[h] != 0) & (TokValid_sh[j] != 0):
                                        s_v = 0.0
                                        for d in T.serial(D):
                                            s_v = s_v + Q_sh[h, d] * K_sh[j, d]
                                        dp_v = 0.0
                                        for d in T.serial(DV):
                                            dp_v = dp_v + dO_sh[h, d] * V_sh[j, d]
                                        p_v = T.exp2(s_v * scale_log2e - LSE_sh[h])
                                        P_sh[h, j] = p_v
                                        dS_sh[h, j] = p_v * (dp_v - Delta_sh[h])
                                    else:
                                        P_sh[h, j] = 0.0
                                        dS_sh[h, j] = 0.0
                            T.sync_threads()

                            for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BH * D_PAD:
                                    h = flat // D_PAD
                                    d = flat - h * D_PAD
                                    if d < D:
                                        acc_v = dQ_sh[h, d]
                                        for j in T.serial(BN):
                                            acc_v = acc_v + dS_sh[h, j] * K_sh[j, d]
                                        dQ_sh[h, d] = acc_v

                            for idx in T.serial(T.ceildiv(BN * D_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * D_PAD:
                                    j = flat // D_PAD
                                    d = flat - j * D_PAD
                                    if (TokValid_sh[j] != 0) & (d < D):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            acc_v = acc_v + dS_sh[h, j] * Q_sh[h, d]
                                        if acc_v != 0.0:
                                            T.atomic_add(dK_out[b, TokIdx_sh[j], kv_h, d], acc_v * scale_f)

                            for idx in T.serial(T.ceildiv(BN * DV_PAD, THR)):
                                flat = idx * THR + tid
                                if flat < BN * DV_PAD:
                                    j = flat // DV_PAD
                                    d = flat - j * DV_PAD
                                    if (TokValid_sh[j] != 0) & (d < DV):
                                        acc_v = 0.0
                                        for h in T.serial(q_head_cnt):
                                            acc_v = acc_v + P_sh[h, j] * dO_sh[h, d]
                                        if acc_v != 0.0:
                                            T.atomic_add(dV_out[b, TokIdx_sh[j], kv_h, d], acc_v)
                            T.sync_threads()

            for idx in T.serial(T.ceildiv(BH * D_PAD, THR)):
                flat = idx * THR + tid
                if flat < BH * D_PAD:
                    h = flat // D_PAD
                    d = flat - h * D_PAD
                    qh = q_head_base + h
                    if (qh < q_head_limit) & (qh < HQ) & (d < D):
                        dQ[row, qh, d] = dQ_sh[h, d] * scale_f

    return qsa_block_sparse_bwd_fp32


def make_qsa_block_sparse_bwd_delta_prim_func(
    *,
    num_rows: int,
    num_heads: int,
    value_dim: int,
    dtype,
    threads: int = 128,
):
    """Build backward preprocess kernel ``Delta[r, h] = sum_d O[r, h, d] * dO[r, h, d]``."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ts = _dtype_str(dtype)
    accum = "float32"
    R, H, DV = int(num_rows), int(num_heads), int(value_dim)
    BR = 16
    BD = 64
    d_tiles = (DV + BD - 1) // BD

    @T.prim_func
    def qsa_block_sparse_bwd_delta(
        O: T.Tensor((R, H, DV), ts),
        dO: T.Tensor((R, H, DV), ts),
        Delta: T.Tensor((R, H), accum),
    ):
        with T.Kernel(T.ceildiv(R, BR), H, threads=threads) as (rx, hx):
            prod = T.alloc_fragment((BR, BD), accum)
            row_tmp = T.alloc_fragment((BR,), accum)
            acc = T.alloc_fragment((BR,), accum)
            T.fill(acc, 0.0)
            for dt in T.serial(d_tiles):
                for i, j in T.Parallel(BR, BD):
                    r_idx = rx * BR + i
                    d_idx = dt * BD + j
                    ok = (r_idx < R) & (d_idx < DV)
                    rr = T.min(r_idx, R - 1)
                    dd = T.min(d_idx, DV - 1)
                    o_v = T.Cast(accum, O[rr, hx, dd])
                    do_v = T.Cast(accum, dO[rr, hx, dd])
                    prod[i, j] = T.if_then_else(ok, o_v * do_v, 0.0)
                T.reduce_sum(prod, row_tmp, dim=1, clear=True)
                for i in T.Parallel(BR):
                    acc[i] = acc[i] + row_tmp[i]
            for i in T.Parallel(BR):
                r_idx = rx * BR + i
                if r_idx < R:
                    Delta[r_idx, hx] = acc[i]

    return qsa_block_sparse_bwd_delta


def make_qsa_block_sparse_zero_fill_prim_func(*, n_elems: int, anchor_dtype, threads: int = 256):
    """Build a 1D float32 zero-init kernel anchored to the input's device."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    ats = _dtype_str(anchor_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def qsa_block_sparse_zero_fill(
        Anchor: T.Tensor((1,), ats),
        Out: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            _ref = T.alloc_fragment((1,), ats)
            _ref[0] = Anchor[0]
            for i in T.Parallel(BN):
                idx = bx * BN + i
                if idx < N:
                    Out[idx] = 0.0

    return qsa_block_sparse_zero_fill


def make_qsa_block_sparse_cast_prim_func(*, n_elems: int, in_dtype, out_dtype, threads: int = 256):
    """Build a 1D dtype-cast kernel for backward gradient outputs."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_sparse_attention kernels.")

    in_ts = _dtype_str(in_dtype)
    out_ts = _dtype_str(out_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def qsa_block_sparse_cast(
        A: T.Tensor((N,), in_ts),
        B: T.Tensor((N,), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            tid = T.get_thread_binding(0)
            for s in T.serial(T.ceildiv(BN, threads)):
                idx = bx * BN + s * threads + tid
                if idx < N:
                    B[idx] = T.Cast(out_ts, A[idx])

    return qsa_block_sparse_cast
