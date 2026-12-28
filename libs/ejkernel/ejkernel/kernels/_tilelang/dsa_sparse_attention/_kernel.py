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

"""Native TileLang ``@T.prim_func`` kernels for pool-bitmap block-sparse DSA attention.

Provides true block-skipping sparse MLA forward and fused sparse backward on
Blackwell SM100 / Hopper GPUs with zero ``O(S^2)`` tensors and zero JAX-side
compute:

1. :func:`make_pack_pool_bits_prim_func`:
   Packs ``[B, S, P]`` bool/uint8 pool masks into ``[B, S, ceil(P/32)]`` int32
   bitmaps on-device (skipped completely when callers pass pre-packed words).
2. :func:`make_build_active_blocks_prim_func`:
   Builds compact per-query-tile active KV-block lists ``(ActiveCount, ActiveList)``
   directly on-device for ``"sparse"``, ``"dense"``, and ``"budget:B"`` modes
   (using exact SWAR popcount + tie-breaking to later block for ``budget:B``).
3. :func:`make_dsa_sparse_fwd_prim_func`:
   True block-skipping Tensor-Core sparse forward over ``ActiveList``. Evaluates
   exact pool-bitmap + tail-key set semantics and causal cut per tile using
   4-word SMEM bitmap caching, FP32 online log2 softmax, and direct ``K == V``
   SMEM reuse, emitting ``(O, LSE)``.
4. :func:`make_dsa_sparse_bwd_prim_func`:
   Fused block-skipping Tensor-Core sparse backward over ``ActiveList``.
   Computes race-free ``dQ``, SMEM-staged coalesced ``T.atomic_add`` for
   ``dLatent = dK + dV``, and exact straight-through pool gradient ``dStePool``
   summed across heads and open keys per pool (including open tail keys).
5. Supporting native kernels: :func:`make_bwd_delta_prim_func`,
   :func:`make_zero_fill_prim_func`, and :func:`make_cast_prim_func`.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import jax.numpy as jnp
import tilelang
import tilelang.language as T


def _dtype_str(dtype) -> str:
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang dsa_sparse_attention: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _can_swizzle(rows: int, cols: int, ts: str) -> bool:
    row_bytes = cols * _elem_bytes(ts)
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and ((rows * row_bytes) % 1024 == 0)


def _split_head_dim(head_dim: int, ts: str) -> tuple[int, int, int, int, int]:
    """Split ``head_dim <= 768`` into 1..3 SM100-aligned slices of width <= 256."""
    step = 16 if ts == "float32" else 32
    d = int(head_dim)
    if d <= 256:
        d0 = max(step, ((d + step - 1) // step) * step)
        return d0, 1, d0, step, step
    if d <= 512:
        d1 = max(step, ((d - 256 + step - 1) // step) * step)
        return 256 + d1, 2, 256, d1, step
    if d <= 768:
        d2 = max(step, ((d - 512 + step - 1) // step) * step)
        return 512 + d2, 3, 256, 256, d2
    raise ValueError(f"dsa_sparse_attention TileLang supports head_dim <= 768, got {head_dim}")


def make_pack_pool_bits_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_pools: int,
    threads: int = 128,
):
    """Pack ``[B, S, P]`` uint8 pool mask into ``[B, S, ceildiv(P, 32)]`` int32 words."""
    B, S, P = int(batch), int(seq_len), int(num_pools)
    W = max(1, (P + 31) // 32)
    BS = 32

    @T.prim_func
    def pack_pool_bits(
        PoolMaskU8: T.Tensor((B, S, P), "uint8"),
        PoolBits: T.Tensor((B, S, W), "int32"),
    ):
        with T.Kernel(W, T.ceildiv(S, BS), B, threads=threads) as (wx, sx, bz):
            tid = T.get_thread_binding(0)
            word_u = T.alloc_var("uint32")
            for idx in T.serial(T.ceildiv(BS, threads)):
                si = idx * threads + tid
                s_idx = sx * BS + si
                if (si < BS) & (s_idx < S):
                    word_u = T.Cast("uint32", 0)
                    base_p = wx * 32
                    for bit in T.serial(32):
                        p_idx = base_p + bit
                        if p_idx < P:
                            if PoolMaskU8[bz, s_idx, p_idx] != T.Cast("uint8", 0):
                                word_u = word_u | (T.Cast("uint32", 1) << T.Cast("uint32", bit))
                    PoolBits[bz, s_idx, wx] = T.Cast("int32", word_u)

    return pack_pool_bits


def make_build_active_blocks_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    block_q: int,
    block_kv: int,
    bm: int,
    bn: int,
    mode_kind: str,
    budget: int = 0,
    threads: int = 128,
):
    """Build per-query-tile active KV-block lists ``(ActiveCount, ActiveList)`` on GPU.

    * ``mode_kind == "sparse"``: fine ``(BM, BN)`` block-skipping directly from
      ``PoolBits`` and ``Tails``.
    * ``mode_kind == "dense"``: all causal ``BN`` tiles up to the query tile's
      diagonal.
    * ``mode_kind == "budget"``: exact logical ``(block_q, block_kv)`` ranking
      by selected-key weight (SWAR popcount * kpool + tail hits, ties to later
      block), keeping the top ``budget`` logical kv-blocks and expanding them
      into ascending causal ``BN`` tiles.

    Buffer contract (``out_idx=None``):
        ``(PoolBits, Tails, ActiveCount, ActiveList)``
    """
    B, S, W = int(batch), int(seq_len), int(num_words)
    HAS_TAILS = bool(has_tails)
    T_TAILS = int(num_tails) if HAS_TAILS else 1
    TAIL_B = B if HAS_TAILS else 1
    TAIL_S = S if HAS_TAILS else 1
    KPOOL = int(kpool)
    BQ = int(block_q)
    BKV = int(block_kv)
    BM = int(bm)
    BN = int(bn)
    N_BM = (S + BM - 1) // BM
    N_BN = (S + BN - 1) // BN
    N_KB = (S + BKV - 1) // BKV
    WORDS_PER_KB = (BKV // KPOOL) // 32
    BN_PER_KB = BKV // BN
    BUDGET = int(budget)
    IS_SPARSE = mode_kind == "sparse"
    IS_DENSE = mode_kind == "dense"
    IS_BUDGET = mode_kind == "budget"
    nkb_pad = max(256, ((N_KB + 255) // 256) * 256)

    @T.prim_func
    def build_active_blocks(
        PoolBits: T.Tensor((B, S, W), "int32"),
        Tails: T.Tensor((TAIL_B, TAIL_S, T_TAILS), "int32"),
        ActiveCount: T.Tensor((B, N_BM), "int32"),
        ActiveList: T.Tensor((B, N_BM, N_BN), "int32"),
    ):
        with T.Kernel(N_BM, B, threads=threads) as (qm, bz):
            tid = T.get_thread_binding(0)

            _pb_ref = T.alloc_fragment((1,), "int32")
            _tl_ref = T.alloc_fragment((1,), "int32")
            _pb_ref[0] = PoolBits[bz, 0, 0]
            _tl_ref[0] = Tails[0, 0, 0]

            q_start = qm * BM
            q_end = T.min(q_start + BM, S)
            max_bn = T.min(N_BN - 1, (q_end - 1) // BN)
            num_causal_bn = max_bn + 1

            if IS_DENSE:
                if tid == 0:
                    ActiveCount[bz, qm] = num_causal_bn
                for idx in T.serial(T.ceildiv(N_BN, threads)):
                    bi = idx * threads + tid
                    if bi < N_BN:
                        ActiveList[bz, qm, bi] = T.if_then_else(bi < num_causal_bn, bi, N_BN)

            elif IS_SPARSE:
                chunk_act_sh = T.alloc_shared((256,), "int32")
                cnt_sh = T.alloc_shared((256,), "int32")
                hit_v = T.alloc_var("int32")
                cnt_v = T.alloc_var("int32")

                if tid == 0:
                    cnt_sh[0] = 0
                T.sync_threads()

                for c_idx in T.serial(T.ceildiv(num_causal_bn, threads)):
                    bi = c_idx * threads + tid
                    hit_v = 0
                    if bi < num_causal_bn:
                        k_start = bi * BN
                        k_end = T.min(k_start + BN, S) - 1
                        p_lo = k_start // KPOOL
                        p_hi = k_end // KPOOL
                        w_lo = p_lo // 32
                        w_hi = T.min(W - 1, p_hi // 32)
                        s_begin = T.max(q_start, k_start)
                        for s_off in T.serial(q_end - s_begin):
                            if hit_v == 0:
                                s_cur = s_begin + s_off
                                if w_lo <= w_hi:
                                    for w_off in T.serial(w_hi - w_lo + 1):
                                        if hit_v == 0:
                                            w_cur = w_lo + w_off
                                            bit_lo = T.max(0, p_lo - w_cur * 32)
                                            bit_hi = T.min(31, p_hi - w_cur * 32)
                                            width_b = bit_hi - bit_lo + 1
                                            mask_u = (
                                                T.Cast("uint32", 0xFFFFFFFF) >> T.Cast("uint32", 32 - width_b)
                                            ) << T.Cast("uint32", bit_lo)
                                            if (T.Cast("uint32", PoolBits[bz, s_cur, w_cur]) & mask_u) != T.Cast(
                                                "uint32", 0
                                            ):
                                                hit_v = 1
                                if HAS_TAILS and (hit_v == 0):
                                    for t_i in T.serial(T_TAILS):
                                        tk = Tails[bz, s_cur, t_i]
                                        if (tk >= k_start) & (tk <= k_end) & (tk <= s_cur):
                                            hit_v = 1
                    chunk_act_sh[tid] = hit_v
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = cnt_sh[0]
                        c_end = T.min(threads, num_causal_bn - c_idx * threads)
                        for j in T.serial(c_end):
                            if chunk_act_sh[j] != 0:
                                ActiveList[bz, qm, cnt_v] = c_idx * threads + j
                                cnt_v = cnt_v + 1
                        cnt_sh[0] = cnt_v
                    T.sync_threads()

                if tid == 0:
                    ActiveCount[bz, qm] = cnt_sh[0]
                for idx in T.serial(T.ceildiv(N_BN, threads)):
                    slot = idx * threads + tid
                    if (slot >= cnt_sh[0]) & (slot < N_BN):
                        ActiveList[bz, qm, slot] = N_BN

            elif IS_BUDGET:
                wt_sh = T.alloc_shared((nkb_pad,), "int32")
                keep_sh = T.alloc_shared((nkb_pad,), "int32")
                cnt_sh = T.alloc_shared((256,), "int32")

                qb = q_start // BQ
                qb_s0 = qb * BQ
                qb_s1 = T.min((qb + 1) * BQ, S)
                qb_last = (qb + 1) * BQ - 1

                w_acc = T.alloc_var("int32")
                x_u = T.alloc_var("uint32")
                best_k = T.alloc_var("int32")
                best_w = T.alloc_var("int32")
                cnt_v = T.alloc_var("int32")

                for idx in T.serial(T.ceildiv(N_KB, threads)):
                    kb_i = idx * threads + tid
                    if kb_i < N_KB:
                        w_acc = 0
                        if kb_i * BKV <= qb_last:
                            for s_off in T.serial(qb_s1 - qb_s0):
                                s_cur = qb_s0 + s_off
                                for w_off in T.serial(WORDS_PER_KB):
                                    w_cur = kb_i * WORDS_PER_KB + w_off
                                    if w_cur < W:
                                        x_u = T.Cast("uint32", PoolBits[bz, s_cur, w_cur])
                                        x_u = x_u - ((x_u >> T.Cast("uint32", 1)) & T.Cast("uint32", 0x55555555))
                                        x_u = (x_u & T.Cast("uint32", 0x33333333)) + (
                                            (x_u >> T.Cast("uint32", 2)) & T.Cast("uint32", 0x33333333)
                                        )
                                        x_u = (x_u + (x_u >> T.Cast("uint32", 4))) & T.Cast("uint32", 0x0F0F0F0F)
                                        w_acc = (
                                            w_acc
                                            + T.Cast(
                                                "int32",
                                                (x_u * T.Cast("uint32", 0x01010101)) >> T.Cast("uint32", 24),
                                            )
                                            * KPOOL
                                        )
                                if HAS_TAILS:
                                    for t_i in T.serial(T_TAILS):
                                        tk = Tails[bz, s_cur, t_i]
                                        if (tk >= 0) & ((tk // BKV) == kb_i):
                                            w_acc = w_acc + 1
                        wt_sh[kb_i] = w_acc
                        keep_sh[kb_i] = 0
                T.sync_threads()

                if tid == 0:
                    k_lim = T.min(BUDGET, N_KB)
                    for _pick in T.serial(k_lim):
                        best_k = -1
                        best_w = 0
                        # Scan descending so ties break in favor of the later block id (matches np_budget_tables).
                        for rk in T.serial(N_KB):
                            kb_i = N_KB - 1 - rk
                            if (keep_sh[kb_i] == 0) & (wt_sh[kb_i] > best_w):
                                best_w = wt_sh[kb_i]
                                best_k = kb_i
                        if best_k >= 0:
                            keep_sh[best_k] = 1

                    cnt_v = 0
                    for kb_i in T.serial(N_KB):
                        if keep_sh[kb_i] != 0:
                            bn0 = kb_i * BN_PER_KB
                            bn1 = T.min(bn0 + BN_PER_KB, num_causal_bn)
                            if bn0 < bn1:
                                for b_off in T.serial(bn1 - bn0):
                                    ActiveList[bz, qm, cnt_v] = bn0 + b_off
                                    cnt_v = cnt_v + 1
                    cnt_sh[0] = cnt_v
                    ActiveCount[bz, qm] = cnt_v
                T.sync_threads()

                for idx in T.serial(T.ceildiv(N_BN, threads)):
                    slot = idx * threads + tid
                    if (slot >= cnt_sh[0]) & (slot < N_BN):
                        ActiveList[bz, qm, slot] = N_BN

    return build_active_blocks


def make_dsa_sparse_fwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    bm: int,
    bn: int,
    softmax_scale: float,
    dtype,
    threads: int = 128,
):
    """Build the true block-skipping Tensor-Core sparse forward ``@T.prim_func``.

    Grid: ``(ceildiv(S, BM), H, B)`` with ``T.use_swizzle(panel_size=16)`` so
    all ``H`` heads share ``Latent`` hot in L2 cache. Streams ONLY the active
    blocks in ``ActiveList[bz, qm, 0 .. ActiveCount[bz, qm] - 1]``, reuses
    ``K*_sh`` directly for ``PV``, and evaluates exact pool-bitmap + tail-key
    set semantics with FP32 online log2 softmax.

    Buffer contract (``out_idx=None``):
        ``(Q, Latent, PoolBits, Tails, ActiveCount, ActiveList, Out, LSE)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, S, D = int(batch), int(num_heads), int(seq_len), int(head_dim)
    W = int(num_words)
    HAS_TAILS = bool(has_tails)
    T_TAILS = int(num_tails) if HAS_TAILS else 1
    TAIL_B = B if HAS_TAILS else 1
    TAIL_S = S if HAS_TAILS else 1
    KPOOL = int(kpool)
    BM, BN = int(bm), int(bn)
    N_BM = (S + BM - 1) // BM
    N_BN = (S + BN - 1) // BN

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D, ts)
    d_aligned = D == D_PAD
    s_bm_aligned = (S % BM) == 0
    s_bn_aligned = (S % BN) == 0

    swz_q0 = _can_swizzle(BM, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle(BM, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle(BM, D2, ts)
    swz_k0 = _can_swizzle(BN, D0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle(BN, D1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle(BN, D2, ts)
    swz_p = _can_swizzle(BM, BN, ts)

    q_tcopy = s_bm_aligned and d_aligned and swz_q0 and (n_slices < 2 or swz_q1) and (n_slices < 3 or swz_q2)
    k_tcopy = s_bn_aligned and d_aligned and swz_k0 and (n_slices < 2 or swz_k1) and (n_slices < 3 or swz_k2)

    # Pad auxiliary SMEM arrays to 1024-byte multiples for SM100 swizzled alignment.
    bm_w = max(64, BM)
    bm_t = max(32, BM)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BM >= num_warps * 16) and ((BM % (num_warps * 16)) == 0)
    )

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_sparse_fwd(
        Q: T.Tensor((B, H, S, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        PoolBits: T.Tensor((B, S, W), "int32"),
        Tails: T.Tensor((TAIL_B, TAIL_S, T_TAILS), "int32"),
        ActiveCount: T.Tensor((B, N_BM), "int32"),
        ActiveList: T.Tensor((B, N_BM, N_BN), "int32"),
        Out: T.Tensor((B, H, S, D), ts),
        LSE: T.Tensor((B, H, S), accum),
    ):
        with T.Kernel(N_BM, H, B, threads=threads) as (qm_raw, hx, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            # Launch heaviest (later causal) query tiles first for tail-latency balance.
            qm = N_BM - 1 - qm_raw

            if not HAS_TAILS:
                _t_ref = T.alloc_fragment((1,), "int32")
                _t_ref[0] = Tails[0, 0, 0]

            Q0_sh = T.alloc_shared((BM, D0), ts)
            K0_sh = T.alloc_shared((BN, D0), ts)
            O0_acc = T.alloc_fragment((BM, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BM, D1), ts)
                K1_sh = T.alloc_shared((BN, D1), ts)
                O1_acc = T.alloc_fragment((BM, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BM, D2), ts)
                K2_sh = T.alloc_shared((BN, D2), ts)
                O2_acc = T.alloc_fragment((BM, D2), accum)

            P_sh = T.alloc_shared((BM, BN), ts)
            Words_sh = T.alloc_shared((bm_w, 4), "int32")
            if HAS_TAILS:
                Tails_sh = T.alloc_shared((bm_t, 8), "int32")
            if not use_full_row:
                alpha_sh = T.alloc_shared((256,), accum)
                inv_l_sh = T.alloc_shared((256,), accum)

            S_frag = T.alloc_fragment((BM, BN), accum)
            m_run = T.alloc_fragment((BM,), accum)
            m_prev = T.alloc_fragment((BM,), accum)
            l_run = T.alloc_fragment((BM,), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            shift = T.alloc_fragment((BM,), accum)
            alpha = T.alloc_fragment((BM,), accum)
            inv_l = T.alloc_fragment((BM,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
            if swz_q2:
                T.annotate_layout({Q2_sh: tilelang.layout.make_swizzled_layout(Q2_sh)})
            if swz_k0:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
            if swz_k1:
                T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})
            if swz_k2:
                T.annotate_layout({K2_sh: tilelang.layout.make_swizzled_layout(K2_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            active_cnt = T.min(T.max(ActiveCount[bz, qm], 0), N_BN)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(active_cnt > 0, 1, 0)

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)
            T.fill(m_run, neg_inf)
            T.fill(l_run, 0.0)

            for _q in T.serial(has_work):
                if q_tcopy:
                    if n_slices == 1:
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, :], Q0_sh, disable_tma=True)
                    else:
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 0:D0], Q0_sh, disable_tma=True)
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 256 : 256 + D1], Q1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 512 : 512 + D2], Q2_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BM * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BM * D0:
                            i = flat // D0
                            d = flat - i * D0
                            s_i = qm * BM + i
                            if (s_i < S) & (d < D):
                                Q0_sh[i, d] = Q[bz, hx, s_i, d]
                            else:
                                Q0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BM * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BM * D1:
                                i = flat // D1
                                d = flat - i * D1
                                s_i = qm * BM + i
                                gd = 256 + d
                                if (s_i < S) & (gd < D):
                                    Q1_sh[i, d] = Q[bz, hx, s_i, gd]
                                else:
                                    Q1_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BM * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BM * D2:
                                i = flat // D2
                                d = flat - i * D2
                                s_i = qm * BM + i
                                gd = 512 + d
                                if (s_i < S) & (gd < D):
                                    Q2_sh[i, d] = Q[bz, hx, s_i, gd]
                                else:
                                    Q2_sh[i, d] = T.Cast(ts, 0.0)

                if HAS_TAILS:
                    for idx in T.serial(T.ceildiv(BM * T_TAILS, threads)):
                        flat = idx * threads + tid
                        if flat < BM * T_TAILS:
                            i = flat // T_TAILS
                            t = flat - i * T_TAILS
                            s_i = qm * BM + i
                            Tails_sh[i, t] = T.if_then_else(s_i < S, Tails[bz, T.min(s_i, S - 1), t], -1)
                T.sync_threads()

            for step in T.serial(active_cnt):
                kb = T.min(T.max(ActiveList[bz, qm, step], 0), N_BN - 1)
                k_base = kb * BN
                w0 = (k_base // KPOOL) // 32

                # Load <= 4 pool-bitmap words per query row into SMEM
                for idx in T.serial(T.ceildiv(BM * 4, threads)):
                    flat = idx * threads + tid
                    if flat < BM * 4:
                        i = flat // 4
                        wo = flat - i * 4
                        s_i = qm * BM + i
                        w_g = w0 + wo
                        Words_sh[i, wo] = T.if_then_else(
                            (s_i < S) & (w_g < W),
                            PoolBits[bz, T.min(s_i, S - 1), T.min(w_g, W - 1)],
                            0,
                        )

                # Load K == V latent tile
                if k_tcopy:
                    if n_slices == 1:
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, :], K0_sh, disable_tma=True)
                    else:
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 0:D0], K0_sh, disable_tma=True)
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 256 : 256 + D1], K1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 512 : 512 + D2], K2_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BN * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BN * D0:
                            j = flat // D0
                            d = flat - j * D0
                            k_j = k_base + j
                            if (k_j < S) & (d < D):
                                K0_sh[j, d] = Latent[bz, k_j, d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BN * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BN * D1:
                                j = flat // D1
                                d = flat - j * D1
                                k_j = k_base + j
                                gd = 256 + d
                                if (k_j < S) & (gd < D):
                                    K1_sh[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BN * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BN * D2:
                                j = flat // D2
                                d = flat - j * D2
                                k_j = k_base + j
                                gd = 512 + d
                                if (k_j < S) & (gd < D):
                                    K2_sh[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K2_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                # QK^T on Tensor Cores
                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)

                # Exact pool-bitmap + tail-key set semantics & causal mask
                for i, j in T.Parallel(BM, BN):
                    s_i = qm * BM + i
                    k_j = k_base + j
                    p_g = k_j // KPOOL
                    w_g = p_g // 32
                    bit_g = p_g - w_g * 32
                    w_loc = T.min(T.max(w_g - w0, 0), 3)
                    w_val = T.if_then_else(w_g < W, Words_sh[i, w_loc], 0)
                    p_open = ((T.Cast("uint32", w_val) >> T.Cast("uint32", bit_g)) & T.Cast("uint32", 1)) != T.Cast(
                        "uint32", 0
                    )
                    if HAS_TAILS:
                        t_open = T.if_then_else(Tails_sh[i, 0] == k_j, 1, 0)
                        if T_TAILS >= 2:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 1] == k_j, 1, 0)
                        if T_TAILS >= 3:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 2] == k_j, 1, 0)
                        if T_TAILS >= 4:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 3] == k_j, 1, 0)
                        if T_TAILS >= 5:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 4] == k_j, 1, 0)
                        if T_TAILS >= 6:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 5] == k_j, 1, 0)
                        if T_TAILS >= 7:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 6] == k_j, 1, 0)
                        if T_TAILS >= 8:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 7] == k_j, 1, 0)
                        is_open = (s_i < S) & (k_j < S) & (k_j <= s_i) & (p_open | (t_open != 0))
                    else:
                        is_open = (s_i < S) & (k_j < S) & (k_j <= s_i) & p_open
                    S_frag[i, j] = T.if_then_else(is_open, S_frag[i, j] * scale_log2e, neg_inf)

                # Online FP32 log2 softmax
                T.copy(m_run, m_prev)
                T.reduce_max(S_frag, m_run, dim=1, clear=False)
                for i in T.Parallel(BM):
                    shift[i] = T.if_then_else(m_run[i] > neg_thresh, m_run[i], 0.0)
                    alpha[i] = T.if_then_else(m_prev[i] > neg_thresh, T.exp2(m_prev[i] - shift[i]), 0.0)
                for i, j in T.Parallel(BM, BN):
                    S_frag[i, j] = T.if_then_else(S_frag[i, j] > neg_thresh, T.exp2(S_frag[i, j] - shift[i]), 0.0)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_run[i] = l_run[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BM, BN):
                    P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                if not use_full_row:
                    for i in T.Parallel(BM):
                        alpha_sh[i] = alpha[i]
                T.sync_threads()

                if use_full_row:
                    for i, d in T.Parallel(BM, D0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BM, D1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BM, D2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha[i]
                    # PV on Tensor Cores reusing K*_sh directly
                    T.gemm(P_sh, K0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    for i, d in T.Parallel(BM, D0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BM, D1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BM, D2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha_sh[i]
                    # PV on Tensor Cores reusing K*_sh directly
                    T.gemm(P_sh, K0_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc)
                T.sync_threads()

            # Epilogue: write Out (0.0 for empty rows) and base-2 LSE
            for i in T.Parallel(BM):
                inv_l[i] = T.if_then_else(l_run[i] > 0.0, 1.0 / T.max(l_run[i], 1.0e-30), 0.0)
                if not use_full_row:
                    inv_l_sh[i] = inv_l[i]
                s_i = qm * BM + i
                if s_i < S:
                    LSE[bz, hx, s_i] = T.if_then_else(
                        l_run[i] > 0.0,
                        m_run[i] + T.log2(T.max(l_run[i], 1.0e-30)),
                        neg_inf,
                    )
            if not use_full_row:
                T.sync_threads()
            for i, d in T.Parallel(BM, D0):
                s_i = qm * BM + i
                if (s_i < S) & (d < D):
                    if use_full_row:
                        Out[bz, hx, s_i, d] = T.Cast(ts, O0_acc[i, d] * inv_l[i])
                    else:
                        Out[bz, hx, s_i, d] = T.Cast(ts, O0_acc[i, d] * inv_l_sh[i])
            if n_slices >= 2:
                for i, d in T.Parallel(BM, D1):
                    s_i = qm * BM + i
                    gd = 256 + d
                    if (s_i < S) & (gd < D):
                        if use_full_row:
                            Out[bz, hx, s_i, gd] = T.Cast(ts, O1_acc[i, d] * inv_l[i])
                        else:
                            Out[bz, hx, s_i, gd] = T.Cast(ts, O1_acc[i, d] * inv_l_sh[i])
            if n_slices >= 3:
                for i, d in T.Parallel(BM, D2):
                    s_i = qm * BM + i
                    gd = 512 + d
                    if (s_i < S) & (gd < D):
                        if use_full_row:
                            Out[bz, hx, s_i, gd] = T.Cast(ts, O2_acc[i, d] * inv_l[i])
                        else:
                            Out[bz, hx, s_i, gd] = T.Cast(ts, O2_acc[i, d] * inv_l_sh[i])

    return dsa_sparse_fwd


def make_dsa_sparse_bwd_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    num_ste_pools: int,
    has_ste: bool,
    bm: int,
    bn: int,
    softmax_scale: float,
    dtype,
    threads: int = 128,
):
    """Build the fused block-skipping Tensor-Core sparse backward ``@T.prim_func``.

    Computes exact ``(dQ, dLatent, dStePool)`` in a single pass over the active
    ``(qm, kb)`` blocks:

    * ``dQ`` accumulated race-free in fp32 fragments.
    * ``dLatent = scale * dS^T @ Q + P^T @ dO`` staged through 1024B-aligned fp32
      SMEM and accumulated via coalesced ``T.atomic_add``.
    * ``dStePool[b, s, p] = sum_{h} sum_{k in pool p, k open} dS[b, h, s, k]``
      (unscaled logit gradient, matching the straight-through contract).

    Buffer contract (``out_idx=None``, ``input_output_aliases={9: 1, 10: 2}``):
        Inputs: ``(Q, Latent, dO, LSE, Delta, PoolBits, Tails, ActiveCount, ActiveList, dLatent_in, dStePool_in)``
        Outputs: ``(dQ, dLatent_out, dStePool_out)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, S, D = int(batch), int(num_heads), int(seq_len), int(head_dim)
    W = int(num_words)
    HAS_TAILS = bool(has_tails)
    T_TAILS = int(num_tails) if HAS_TAILS else 1
    TAIL_B = B if HAS_TAILS else 1
    TAIL_S = S if HAS_TAILS else 1
    HAS_STE = bool(has_ste)
    P_STE = int(num_ste_pools) if HAS_STE else 1
    STE_B = B if HAS_STE else 1
    STE_S = S if HAS_STE else 1
    KPOOL = int(kpool)
    BM, BN = int(bm), int(bn)
    N_BM = (S + BM - 1) // BM
    N_BN = (S + BN - 1) // BN

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D, ts)
    d_aligned = D == D_PAD
    s_bm_aligned = (S % BM) == 0
    s_bn_aligned = (S % BN) == 0
    reuse_d1_frag = (n_slices >= 2) and (D1 == D0)
    reuse_d2_frag = (n_slices >= 3) and (D2 == D0)
    swz_q0 = _can_swizzle(BM, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle(BM, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle(BM, D2, ts)
    swz_k0 = _can_swizzle(BN, D0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle(BN, D1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle(BN, D2, ts)
    q_tcopy = s_bm_aligned and d_aligned and swz_q0 and (n_slices < 2 or swz_q1) and (n_slices < 3 or swz_q2)
    k_tcopy = s_bn_aligned and d_aligned and swz_k0 and (n_slices < 2 or swz_k1) and (n_slices < 3 or swz_k2)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BM >= num_warps * 16) and ((BM % (num_warps * 16)) == 0)
    )

    bm_w = max(64, BM)
    bm_t = max(32, BM)
    max_p_in_tile = min(BN, (BN + KPOOL - 1) // KPOOL + 1)

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_sparse_bwd(
        Q: T.Tensor((B, H, S, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        dO: T.Tensor((B, H, S, D), ts),
        LSE: T.Tensor((B, H, S), accum),
        Delta: T.Tensor((B, H, S), accum),
        PoolBits: T.Tensor((B, S, W), "int32"),
        Tails: T.Tensor((TAIL_B, TAIL_S, T_TAILS), "int32"),
        ActiveCount: T.Tensor((B, N_BM), "int32"),
        ActiveList: T.Tensor((B, N_BM, N_BN), "int32"),
        dLatent_in: T.Tensor((B, S, D), accum),
        dStePool_in: T.Tensor((STE_B, STE_S, P_STE), accum),
        dQ: T.Tensor((B, H, S, D), ts),
        dLatent_out: T.Tensor((B, S, D), accum),
        dStePool_out: T.Tensor((STE_B, STE_S, P_STE), accum),
    ):
        with T.Kernel(N_BM, H, B, threads=threads) as (qm_raw, hx, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qm = N_BM - 1 - qm_raw

            _dlat_ref = T.alloc_fragment((1,), accum)
            _dste_ref = T.alloc_fragment((1,), accum)
            _dlat_ref[0] = dLatent_in[0, 0, 0]
            _dste_ref[0] = dStePool_in[0, 0, 0]
            if not HAS_TAILS:
                _t_ref = T.alloc_fragment((1,), "int32")
                _t_ref[0] = Tails[0, 0, 0]
            if not HAS_STE:
                if (qm_raw == 0) & (hx == 0) & (bz == 0) & (tid == 0):
                    dStePool_out[0, 0, 0] = 0.0

            Q0_sh = T.alloc_shared((BM, D0), ts)
            dO0_sh = T.alloc_shared((BM, D0), ts)
            K0_sh = T.alloc_shared((BN, D0), ts)
            dQ0_acc = T.alloc_fragment((BM, D0), accum)
            dL0_frag = T.alloc_fragment((BN, D0), accum)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BM, D1), ts)
                dO1_sh = T.alloc_shared((BM, D1), ts)
                K1_sh = T.alloc_shared((BN, D1), ts)
                dQ1_acc = T.alloc_fragment((BM, D1), accum)
                if not reuse_d1_frag:
                    dL1_frag = T.alloc_fragment((BN, D1), accum)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BM, D2), ts)
                dO2_sh = T.alloc_shared((BM, D2), ts)
                K2_sh = T.alloc_shared((BN, D2), ts)
                dQ2_acc = T.alloc_fragment((BM, D2), accum)
                if not reuse_d2_frag:
                    dL2_frag = T.alloc_fragment((BN, D2), accum)

            P_sh = T.alloc_shared((BM, BN), ts)
            dS_sh = T.alloc_shared((BM, BN), ts)
            Stage_sh = T.alloc_shared((BN, D0), accum)
            if HAS_STE:
                dS_f32_sh = T.alloc_shared((BM, BN), accum)
                psum_v = T.alloc_var(accum)

            Words_sh = T.alloc_shared((bm_w, 4), "int32")
            if HAS_TAILS:
                Tails_sh = T.alloc_shared((bm_t, 8), "int32")

            S_frag = T.alloc_fragment((BM, BN), accum)
            dP_frag = T.alloc_fragment((BM, BN), accum)
            LSE_frag = T.alloc_fragment((BM,), accum)
            Delta_frag = T.alloc_fragment((BM,), accum)
            lse_ok_frag = T.alloc_fragment((BM,), "int32")

            active_cnt = T.min(T.max(ActiveCount[bz, qm], 0), N_BN)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(active_cnt > 0, 1, 0)

            T.fill(dQ0_acc, 0.0)
            if n_slices >= 2:
                T.fill(dQ1_acc, 0.0)
            if n_slices >= 3:
                T.fill(dQ2_acc, 0.0)

            for _q in T.serial(has_work):
                if q_tcopy:
                    if n_slices == 1:
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, :], Q0_sh, disable_tma=True)
                        T.copy(dO[bz, hx, qm * BM : (qm + 1) * BM, :], dO0_sh, disable_tma=True)
                    else:
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 0:D0], Q0_sh, disable_tma=True)
                        T.copy(dO[bz, hx, qm * BM : (qm + 1) * BM, 0:D0], dO0_sh, disable_tma=True)
                        T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 256 : 256 + D1], Q1_sh, disable_tma=True)
                        T.copy(dO[bz, hx, qm * BM : (qm + 1) * BM, 256 : 256 + D1], dO1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q[bz, hx, qm * BM : (qm + 1) * BM, 512 : 512 + D2], Q2_sh, disable_tma=True)
                            T.copy(dO[bz, hx, qm * BM : (qm + 1) * BM, 512 : 512 + D2], dO2_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BM * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BM * D0:
                            i = flat // D0
                            d = flat - i * D0
                            s_i = qm * BM + i
                            if (s_i < S) & (d < D):
                                Q0_sh[i, d] = Q[bz, hx, s_i, d]
                                dO0_sh[i, d] = dO[bz, hx, s_i, d]
                            else:
                                Q0_sh[i, d] = T.Cast(ts, 0.0)
                                dO0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BM * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BM * D1:
                                i = flat // D1
                                d = flat - i * D1
                                s_i = qm * BM + i
                                gd = 256 + d
                                if (s_i < S) & (gd < D):
                                    Q1_sh[i, d] = Q[bz, hx, s_i, gd]
                                    dO1_sh[i, d] = dO[bz, hx, s_i, gd]
                                else:
                                    Q1_sh[i, d] = T.Cast(ts, 0.0)
                                    dO1_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BM * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BM * D2:
                                i = flat // D2
                                d = flat - i * D2
                                s_i = qm * BM + i
                                gd = 512 + d
                                if (s_i < S) & (gd < D):
                                    Q2_sh[i, d] = Q[bz, hx, s_i, gd]
                                    dO2_sh[i, d] = dO[bz, hx, s_i, gd]
                                else:
                                    Q2_sh[i, d] = T.Cast(ts, 0.0)
                                    dO2_sh[i, d] = T.Cast(ts, 0.0)

                for i in T.Parallel(BM):
                    s_i = qm * BM + i
                    ss = T.min(s_i, S - 1)
                    lse_v = LSE[bz, hx, ss]
                    ok_s = (s_i < S) & (lse_v > neg_thresh)
                    LSE_frag[i] = T.if_then_else(ok_s, lse_v, 0.0)
                    Delta_frag[i] = T.if_then_else(ok_s, Delta[bz, hx, ss], 0.0)
                    lse_ok_frag[i] = T.if_then_else(ok_s, 1, 0)

                if HAS_TAILS:
                    for idx in T.serial(T.ceildiv(BM * T_TAILS, threads)):
                        flat = idx * threads + tid
                        if flat < BM * T_TAILS:
                            i = flat // T_TAILS
                            t = flat - i * T_TAILS
                            s_i = qm * BM + i
                            Tails_sh[i, t] = T.if_then_else(s_i < S, Tails[bz, T.min(s_i, S - 1), t], -1)
                T.sync_threads()

            for step in T.serial(active_cnt):
                kb = T.min(T.max(ActiveList[bz, qm, step], 0), N_BN - 1)
                k_base = kb * BN
                w0 = (k_base // KPOOL) // 32

                for idx in T.serial(T.ceildiv(BM * 4, threads)):
                    flat = idx * threads + tid
                    if flat < BM * 4:
                        i = flat // 4
                        wo = flat - i * 4
                        s_i = qm * BM + i
                        w_g = w0 + wo
                        Words_sh[i, wo] = T.if_then_else(
                            (s_i < S) & (w_g < W),
                            PoolBits[bz, T.min(s_i, S - 1), T.min(w_g, W - 1)],
                            0,
                        )

                if k_tcopy:
                    if n_slices == 1:
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, :], K0_sh, disable_tma=True)
                    else:
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 0:D0], K0_sh, disable_tma=True)
                        T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 256 : 256 + D1], K1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Latent[bz, kb * BN : (kb + 1) * BN, 512 : 512 + D2], K2_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BN * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BN * D0:
                            j = flat // D0
                            d = flat - j * D0
                            k_j = k_base + j
                            if (k_j < S) & (d < D):
                                K0_sh[j, d] = Latent[bz, k_j, d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BN * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BN * D1:
                                j = flat // D1
                                d = flat - j * D1
                                k_j = k_base + j
                                gd = 256 + d
                                if (k_j < S) & (gd < D):
                                    K1_sh[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BN * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BN * D2:
                                j = flat // D2
                                d = flat - j * D2
                                k_j = k_base + j
                                gd = 512 + d
                                if (k_j < S) & (gd < D):
                                    K2_sh[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K2_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                    T.clear(dP_frag)
                    T.gemm(dO0_sh, K0_sh, dP_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(dO1_sh, K1_sh, dP_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(dO2_sh, K2_sh, dP_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)

                    T.clear(dP_frag)
                    T.gemm(dO0_sh, K0_sh, dP_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(dO1_sh, K1_sh, dP_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(dO2_sh, K2_sh, dP_frag, transpose_B=True)

                for i, j in T.Parallel(BM, BN):
                    s_i = qm * BM + i
                    k_j = k_base + j
                    p_g = k_j // KPOOL
                    w_g = p_g // 32
                    bit_g = p_g - w_g * 32
                    w_loc = T.min(T.max(w_g - w0, 0), 3)
                    w_val = T.if_then_else(w_g < W, Words_sh[i, w_loc], 0)
                    p_open = ((T.Cast("uint32", w_val) >> T.Cast("uint32", bit_g)) & T.Cast("uint32", 1)) != T.Cast(
                        "uint32", 0
                    )
                    if HAS_TAILS:
                        t_open = T.if_then_else(Tails_sh[i, 0] == k_j, 1, 0)
                        if T_TAILS >= 2:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 1] == k_j, 1, 0)
                        if T_TAILS >= 3:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 2] == k_j, 1, 0)
                        if T_TAILS >= 4:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 3] == k_j, 1, 0)
                        if T_TAILS >= 5:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 4] == k_j, 1, 0)
                        if T_TAILS >= 6:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 5] == k_j, 1, 0)
                        if T_TAILS >= 7:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 6] == k_j, 1, 0)
                        if T_TAILS >= 8:
                            t_open = t_open | T.if_then_else(Tails_sh[i, 7] == k_j, 1, 0)
                        is_open = (lse_ok_frag[i] != 0) & (s_i < S) & (k_j < S) & (k_j <= s_i) & (p_open | (t_open != 0))
                    else:
                        is_open = (lse_ok_frag[i] != 0) & (s_i < S) & (k_j < S) & (k_j <= s_i) & p_open
                    p_val = T.if_then_else(is_open, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                    ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                    P_sh[i, j] = T.Cast(ts, p_val)
                    dS_sh[i, j] = T.Cast(ts, ds_val)
                    if HAS_STE:
                        dS_f32_sh[i, j] = ds_val
                T.sync_threads()

                # Straight-through pool cotangent: sum_h sum_{k in pool p} dS (unscaled)
                if HAS_STE:
                    p_first = k_base // KPOOL
                    for idx in T.serial(T.ceildiv(BM * max_p_in_tile, threads)):
                        flat = idx * threads + tid
                        if flat < BM * max_p_in_tile:
                            i = flat // max_p_in_tile
                            p_off = flat - i * max_p_in_tile
                            s_i = qm * BM + i
                            p_g = p_first + p_off
                            k_lo = T.max(0, p_g * KPOOL - k_base)
                            k_hi = T.min(BN, (p_g + 1) * KPOOL - k_base)
                            if (s_i < S) & (p_g < P_STE) & (k_lo < k_hi):
                                psum_v = 0.0
                                for j_off in T.serial(k_hi - k_lo):
                                    psum_v = psum_v + dS_f32_sh[i, k_lo + j_off]
                                if psum_v != 0.0:
                                    T.atomic_add(dStePool_out[bz, s_i, p_g], psum_v)

                # Race-free dQ accumulation
                if use_full_row:
                    T.gemm(dS_sh, K0_sh, dQ0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(dS_sh, K1_sh, dQ1_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(dS_sh, K2_sh, dQ2_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(dS_sh, K0_sh, dQ0_acc)
                    if n_slices >= 2:
                        T.gemm(dS_sh, K1_sh, dQ1_acc)
                    if n_slices >= 3:
                        T.gemm(dS_sh, K2_sh, dQ2_acc)

                # dLatent = scale * dS^T @ Q + P^T @ dO per slice -> Stage_sh -> coalesced atomic_add
                T.clear(dL0_frag)
                T.gemm(dS_sh, Q0_sh, dL0_frag, transpose_A=True)
                for j, d in T.Parallel(BN, D0):
                    dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                T.gemm(P_sh, dO0_sh, dL0_frag, transpose_A=True)
                for j, d in T.Parallel(BN, D0):
                    Stage_sh[j, d] = dL0_frag[j, d]
                T.sync_threads()
                for idx in T.serial(T.ceildiv(BN * D0, threads)):
                    flat = idx * threads + tid
                    if flat < BN * D0:
                        j = flat // D0
                        d = flat - j * D0
                        k_j = k_base + j
                        if (k_j < S) & (d < D):
                            T.atomic_add(dLatent_out[bz, k_j, d], Stage_sh[j, d])
                T.sync_threads()

                if n_slices >= 2:
                    if reuse_d1_frag:
                        T.clear(dL0_frag)
                        T.gemm(dS_sh, Q1_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D1):
                            dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                        T.gemm(P_sh, dO1_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D1):
                            Stage_sh[j, d] = dL0_frag[j, d]
                    else:
                        T.clear(dL1_frag)
                        T.gemm(dS_sh, Q1_sh, dL1_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D1):
                            dL1_frag[j, d] = dL1_frag[j, d] * scale_f
                        T.gemm(P_sh, dO1_sh, dL1_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D1):
                            Stage_sh[j, d] = dL1_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BN * D1, threads)):
                        flat = idx * threads + tid
                        if flat < BN * D1:
                            j = flat // D1
                            d = flat - j * D1
                            k_j = k_base + j
                            gd = 256 + d
                            if (k_j < S) & (gd < D):
                                T.atomic_add(dLatent_out[bz, k_j, gd], Stage_sh[j, d])
                    T.sync_threads()

                if n_slices >= 3:
                    if reuse_d2_frag:
                        T.clear(dL0_frag)
                        T.gemm(dS_sh, Q2_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D2):
                            dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                        T.gemm(P_sh, dO2_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D2):
                            Stage_sh[j, d] = dL0_frag[j, d]
                    else:
                        T.clear(dL2_frag)
                        T.gemm(dS_sh, Q2_sh, dL2_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D2):
                            dL2_frag[j, d] = dL2_frag[j, d] * scale_f
                        T.gemm(P_sh, dO2_sh, dL2_frag, transpose_A=True)
                        for j, d in T.Parallel(BN, D2):
                            Stage_sh[j, d] = dL2_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BN * D2, threads)):
                        flat = idx * threads + tid
                        if flat < BN * D2:
                            j = flat // D2
                            d = flat - j * D2
                            k_j = k_base + j
                            gd = 512 + d
                            if (k_j < S) & (gd < D):
                                T.atomic_add(dLatent_out[bz, k_j, gd], Stage_sh[j, d])
                    T.sync_threads()

            # Epilogue: write scaled dQ
            for i, d in T.Parallel(BM, D0):
                s_i = qm * BM + i
                if (s_i < S) & (d < D):
                    dQ[bz, hx, s_i, d] = T.Cast(ts, dQ0_acc[i, d] * scale_f)
            if n_slices >= 2:
                for i, d in T.Parallel(BM, D1):
                    s_i = qm * BM + i
                    gd = 256 + d
                    if (s_i < S) & (gd < D):
                        dQ[bz, hx, s_i, gd] = T.Cast(ts, dQ1_acc[i, d] * scale_f)
            if n_slices >= 3:
                for i, d in T.Parallel(BM, D2):
                    s_i = qm * BM + i
                    gd = 512 + d
                    if (s_i < S) & (gd < D):
                        dQ[bz, hx, s_i, gd] = T.Cast(ts, dQ2_acc[i, d] * scale_f)

    return dsa_sparse_bwd


def make_dsa_sparse_fwd_fp32_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    bm: int,
    bn: int,
    softmax_scale: float,
    threads: int = 128,
):
    """Build an exact IEEE-754 ``float32`` block-skipping sparse forward ``@T.prim_func``.

    Avoids TF32 10-bit mantissa truncation from ``T.gemm`` on ``float32`` inputs
    (matching XLA ``Precision.HIGHEST`` to ``~1e-6``) using explicit thread-indexed
    SMEM-tiled FP32 FMA contractions over ``ActiveList``.

    Buffer contract (``out_idx=None``):
        ``(Q, Latent, PoolBits, Tails, ActiveCount, ActiveList, Out, LSE)``
    """
    accum = "float32"
    B, H, S, D = int(batch), int(num_heads), int(seq_len), int(head_dim)
    W = int(num_words)
    HAS_TAILS = bool(has_tails)
    T_TAILS = int(num_tails) if HAS_TAILS else 1
    TAIL_B = B if HAS_TAILS else 1
    TAIL_S = S if HAS_TAILS else 1
    KPOOL = int(kpool)
    BM, BN = int(bm), int(bn)
    N_BM = (S + BM - 1) // BM
    N_BN = (S + BN - 1) // BN
    BD = 64
    D_CHUNKS = (D + BD - 1) // BD
    D_SH = max(64, ((D + 15) // 16) * 16)
    bm_w = max(64, BM)
    bm_t = max(32, BM)

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_sparse_fwd_fp32(
        Q: T.Tensor((B, H, S, D), accum),
        Latent: T.Tensor((B, S, D), accum),
        PoolBits: T.Tensor((B, S, W), "int32"),
        Tails: T.Tensor((TAIL_B, TAIL_S, T_TAILS), "int32"),
        ActiveCount: T.Tensor((B, N_BM), "int32"),
        ActiveList: T.Tensor((B, N_BM, N_BN), "int32"),
        Out: T.Tensor((B, H, S, D), accum),
        LSE: T.Tensor((B, H, S), accum),
    ):
        with T.Kernel(N_BM, H, B, threads=threads) as (qm_raw, hx, bz):
            tid = T.get_thread_binding(0)
            qm = N_BM - 1 - qm_raw

            if not HAS_TAILS:
                _t_ref = T.alloc_fragment((1,), "int32")
                _t_ref[0] = Tails[0, 0, 0]

            Q_c = T.alloc_shared((BM, BD), accum)
            K_c = T.alloc_shared((BN, BD), accum)
            O_sh = T.alloc_shared((BM, D_SH), accum)
            S_sh = T.alloc_shared((BM, BN), accum)
            P_sh = T.alloc_shared((BM, BN), accum)
            Words_sh = T.alloc_shared((bm_w, 4), "int32")
            if HAS_TAILS:
                Tails_sh = T.alloc_shared((bm_t, 8), "int32")
            m_run_sh = T.alloc_shared((256,), accum)
            l_run_sh = T.alloc_shared((256,), accum)
            alpha_sh = T.alloc_shared((256,), accum)

            acc_v = T.alloc_var(accum)
            m_old_v = T.alloc_var(accum)
            m_new_v = T.alloc_var(accum)
            shift_v = T.alloc_var(accum)
            alpha_v = T.alloc_var(accum)
            rsum_v = T.alloc_var(accum)
            sv_v = T.alloc_var(accum)
            pv_v = T.alloc_var(accum)
            lr_v = T.alloc_var(accum)

            active_cnt = T.min(T.max(ActiveCount[bz, qm], 0), N_BN)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(active_cnt > 0, 1, 0)

            for idx in T.serial(T.ceildiv(BM * D_SH, threads)):
                flat = idx * threads + tid
                if flat < BM * D_SH:
                    i = flat // D_SH
                    d = flat - i * D_SH
                    O_sh[i, d] = 0.0
            if tid < BM:
                m_run_sh[tid] = neg_inf
                l_run_sh[tid] = 0.0
                alpha_sh[tid] = 0.0

            for _q in T.serial(has_work):
                if D_CHUNKS == 1:
                    for idx in T.serial(T.ceildiv(BM * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BD:
                            i = flat // BD
                            d = flat - i * BD
                            s_i = qm * BM + i
                            if (s_i < S) & (d < D):
                                Q_c[i, d] = Q[bz, hx, s_i, d]
                            else:
                                Q_c[i, d] = 0.0
                if HAS_TAILS:
                    for idx in T.serial(T.ceildiv(BM * T_TAILS, threads)):
                        flat = idx * threads + tid
                        if flat < BM * T_TAILS:
                            i = flat // T_TAILS
                            t = flat - i * T_TAILS
                            s_i = qm * BM + i
                            Tails_sh[i, t] = T.if_then_else(s_i < S, Tails[bz, T.min(s_i, S - 1), t], -1)
            T.sync_threads()

            for step in T.serial(active_cnt):
                kb = T.min(T.max(ActiveList[bz, qm, step], 0), N_BN - 1)
                k_base = kb * BN
                w0 = (k_base // KPOOL) // 32

                for idx in T.serial(T.ceildiv(BM * 4, threads)):
                    flat = idx * threads + tid
                    if flat < BM * 4:
                        i = flat // 4
                        wo = flat - i * 4
                        s_i = qm * BM + i
                        w_g = w0 + wo
                        Words_sh[i, wo] = T.if_then_else(
                            (s_i < S) & (w_g < W),
                            PoolBits[bz, T.min(s_i, S - 1), T.min(w_g, W - 1)],
                            0,
                        )
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        S_sh[i, j] = 0.0
                T.sync_threads()

                # Exact IEEE FP32 QK^T
                for d_blk in T.serial(D_CHUNKS):
                    d0 = d_blk * BD
                    if D_CHUNKS > 1:
                        for idx in T.serial(T.ceildiv(BM * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BM * BD:
                                i = flat // BD
                                d = flat - i * BD
                                s_i = qm * BM + i
                                gd = d0 + d
                                if (s_i < S) & (gd < D):
                                    Q_c[i, d] = Q[bz, hx, s_i, gd]
                                else:
                                    Q_c[i, d] = 0.0
                    for idx in T.serial(T.ceildiv(BN * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BN * BD:
                            j = flat // BD
                            d = flat - j * BD
                            k_j = k_base + j
                            gd = d0 + d
                            if (k_j < S) & (gd < D):
                                K_c[j, d] = Latent[bz, k_j, gd]
                            else:
                                K_c[j, d] = 0.0
                    T.sync_threads()

                    for idx in T.serial(T.ceildiv(BM * BN, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BN:
                            i = flat // BN
                            j = flat - i * BN
                            acc_v = S_sh[i, j]
                            for dk in T.serial(BD):
                                acc_v = acc_v + Q_c[i, dk] * K_c[j, dk]
                            S_sh[i, j] = acc_v
                    T.sync_threads()

                # Exact pool-bitmap + tail-key set semantics & causal mask
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        s_i = qm * BM + i
                        k_j = k_base + j
                        p_g = k_j // KPOOL
                        w_g = p_g // 32
                        bit_g = p_g - w_g * 32
                        w_loc = T.min(T.max(w_g - w0, 0), 3)
                        w_val = T.if_then_else(w_g < W, Words_sh[i, w_loc], 0)
                        p_open = ((T.Cast("uint32", w_val) >> T.Cast("uint32", bit_g)) & T.Cast("uint32", 1)) != T.Cast(
                            "uint32", 0
                        )
                        if HAS_TAILS:
                            t_open = T.if_then_else(Tails_sh[i, 0] == k_j, 1, 0)
                            if T_TAILS >= 2:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 1] == k_j, 1, 0)
                            if T_TAILS >= 3:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 2] == k_j, 1, 0)
                            if T_TAILS >= 4:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 3] == k_j, 1, 0)
                            if T_TAILS >= 5:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 4] == k_j, 1, 0)
                            if T_TAILS >= 6:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 5] == k_j, 1, 0)
                            if T_TAILS >= 7:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 6] == k_j, 1, 0)
                            if T_TAILS >= 8:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 7] == k_j, 1, 0)
                            is_open = (s_i < S) & (k_j < S) & (k_j <= s_i) & (p_open | (t_open != 0))
                        else:
                            is_open = (s_i < S) & (k_j < S) & (k_j <= s_i) & p_open
                        S_sh[i, j] = T.if_then_else(is_open, S_sh[i, j] * scale_log2e, neg_inf)
                T.sync_threads()

                # Online IEEE FP32 log2 softmax (1 thread per query row; uniform barrier follows)
                if tid < BM:
                    m_old_v = m_run_sh[tid]
                    m_new_v = m_old_v
                    for j in T.serial(BN):
                        sv_v = S_sh[tid, j]
                        if sv_v > m_new_v:
                            m_new_v = sv_v
                    shift_v = T.if_then_else(m_new_v > neg_thresh, m_new_v, 0.0)
                    alpha_v = T.if_then_else(m_old_v > neg_thresh, T.exp2(m_old_v - shift_v), 0.0)
                    rsum_v = 0.0
                    for j in T.serial(BN):
                        sv_v = S_sh[tid, j]
                        pv_v = T.if_then_else(sv_v > neg_thresh, T.exp2(sv_v - shift_v), 0.0)
                        P_sh[tid, j] = pv_v
                        rsum_v = rsum_v + pv_v
                    m_run_sh[tid] = m_new_v
                    l_run_sh[tid] = l_run_sh[tid] * alpha_v + rsum_v
                    alpha_sh[tid] = alpha_v
                T.sync_threads()

                # Exact IEEE FP32 PV update
                for d_blk in T.serial(D_CHUNKS):
                    d0 = d_blk * BD
                    if D_CHUNKS > 1:
                        for idx in T.serial(T.ceildiv(BN * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BN * BD:
                                j = flat // BD
                                d = flat - j * BD
                                k_j = k_base + j
                                gd = d0 + d
                                if (k_j < S) & (gd < D):
                                    K_c[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K_c[j, d] = 0.0
                        T.sync_threads()

                    for idx in T.serial(T.ceildiv(BM * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BD:
                            i = flat // BD
                            d = flat - i * BD
                            gd = d0 + d
                            if gd < D:
                                acc_v = O_sh[i, gd] * alpha_sh[i]
                                for j in T.serial(BN):
                                    acc_v = acc_v + P_sh[i, j] * K_c[j, d]
                                O_sh[i, gd] = acc_v
                    T.sync_threads()

            # Epilogue: exact 0.0 for empty rows and base-2 LSE
            if tid < BM:
                lr_v = l_run_sh[tid]
                alpha_sh[tid] = T.if_then_else(lr_v > 0.0, 1.0 / T.max(lr_v, 1.0e-30), 0.0)
                s_i = qm * BM + tid
                if s_i < S:
                    LSE[bz, hx, s_i] = T.if_then_else(
                        lr_v > 0.0,
                        m_run_sh[tid] + T.log2(T.max(lr_v, 1.0e-30)),
                        neg_inf,
                    )
            T.sync_threads()

            for idx in T.serial(T.ceildiv(BM * D, threads)):
                flat = idx * threads + tid
                if flat < BM * D:
                    i = flat // D
                    d = flat - i * D
                    s_i = qm * BM + i
                    if s_i < S:
                        Out[bz, hx, s_i, d] = O_sh[i, d] * alpha_sh[i]

    return dsa_sparse_fwd_fp32


def make_dsa_sparse_bwd_fp32_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    num_words: int,
    num_tails: int,
    has_tails: bool,
    kpool: int,
    num_ste_pools: int,
    has_ste: bool,
    bm: int,
    bn: int,
    softmax_scale: float,
    threads: int = 128,
):
    """Build an exact IEEE-754 ``float32`` block-skipping sparse backward ``@T.prim_func``.

    Avoids TF32 mantissa truncation on ``float32`` inputs (matching XLA
    ``Precision.HIGHEST`` gradients to ``~1e-6``) using SMEM-tiled FP32 FMA
    contractions over ``ActiveList``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={9: 1, 10: 2}``):
        Inputs: ``(Q, Latent, dO, LSE, Delta, PoolBits, Tails, ActiveCount, ActiveList, dLatent_in, dStePool_in)``
        Outputs: ``(dQ, dLatent_out, dStePool_out)``
    """
    accum = "float32"
    B, H, S, D = int(batch), int(num_heads), int(seq_len), int(head_dim)
    W = int(num_words)
    HAS_TAILS = bool(has_tails)
    T_TAILS = int(num_tails) if HAS_TAILS else 1
    TAIL_B = B if HAS_TAILS else 1
    TAIL_S = S if HAS_TAILS else 1
    HAS_STE = bool(has_ste)
    P_STE = int(num_ste_pools) if HAS_STE else 1
    STE_B = B if HAS_STE else 1
    STE_S = S if HAS_STE else 1
    KPOOL = int(kpool)
    BM, BN = int(bm), int(bn)
    N_BM = (S + BM - 1) // BM
    N_BN = (S + BN - 1) // BN
    BD = 64
    D_CHUNKS = (D + BD - 1) // BD
    D_SH = max(64, ((D + 15) // 16) * 16)
    bm_w = max(64, BM)
    bm_t = max(32, BM)
    max_p_in_tile = min(BN, (BN + KPOOL - 1) // KPOOL + 1)

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_sparse_bwd_fp32(
        Q: T.Tensor((B, H, S, D), accum),
        Latent: T.Tensor((B, S, D), accum),
        dO: T.Tensor((B, H, S, D), accum),
        LSE: T.Tensor((B, H, S), accum),
        Delta: T.Tensor((B, H, S), accum),
        PoolBits: T.Tensor((B, S, W), "int32"),
        Tails: T.Tensor((TAIL_B, TAIL_S, T_TAILS), "int32"),
        ActiveCount: T.Tensor((B, N_BM), "int32"),
        ActiveList: T.Tensor((B, N_BM, N_BN), "int32"),
        dLatent_in: T.Tensor((B, S, D), accum),
        dStePool_in: T.Tensor((STE_B, STE_S, P_STE), accum),
        dQ: T.Tensor((B, H, S, D), accum),
        dLatent_out: T.Tensor((B, S, D), accum),
        dStePool_out: T.Tensor((STE_B, STE_S, P_STE), accum),
    ):
        with T.Kernel(N_BM, H, B, threads=threads) as (qm_raw, hx, bz):
            tid = T.get_thread_binding(0)
            qm = N_BM - 1 - qm_raw

            _dlat_ref = T.alloc_fragment((1,), accum)
            _dste_ref = T.alloc_fragment((1,), accum)
            _dlat_ref[0] = dLatent_in[0, 0, 0]
            _dste_ref[0] = dStePool_in[0, 0, 0]
            if not HAS_TAILS:
                _t_ref = T.alloc_fragment((1,), "int32")
                _t_ref[0] = Tails[0, 0, 0]
            if not HAS_STE:
                if (qm_raw == 0) & (hx == 0) & (bz == 0) & (tid == 0):
                    dStePool_out[0, 0, 0] = 0.0

            Q_c = T.alloc_shared((BM, BD), accum)
            dO_c = T.alloc_shared((BM, BD), accum)
            K_c = T.alloc_shared((BN, BD), accum)
            dQ_sh = T.alloc_shared((BM, D_SH), accum)
            S_sh = T.alloc_shared((BM, BN), accum)
            dP_sh = T.alloc_shared((BM, BN), accum)
            P_sh = T.alloc_shared((BM, BN), accum)
            dS_sh = T.alloc_shared((BM, BN), accum)
            Words_sh = T.alloc_shared((bm_w, 4), "int32")
            if HAS_TAILS:
                Tails_sh = T.alloc_shared((bm_t, 8), "int32")
            LSE_sh = T.alloc_shared((256,), accum)
            Delta_sh = T.alloc_shared((256,), accum)
            LseOk_sh = T.alloc_shared((256,), "int32")

            s_acc = T.alloc_var(accum)
            dp_acc = T.alloc_var(accum)
            dq_acc = T.alloc_var(accum)
            dk_acc = T.alloc_var(accum)
            dv_acc = T.alloc_var(accum)
            dl_v = T.alloc_var(accum)
            if HAS_STE:
                psum_v = T.alloc_var(accum)

            active_cnt = T.min(T.max(ActiveCount[bz, qm], 0), N_BN)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(active_cnt > 0, 1, 0)

            for idx in T.serial(T.ceildiv(BM * D_SH, threads)):
                flat = idx * threads + tid
                if flat < BM * D_SH:
                    i = flat // D_SH
                    d = flat - i * D_SH
                    dQ_sh[i, d] = 0.0

            for _q in T.serial(has_work):
                if D_CHUNKS == 1:
                    for idx in T.serial(T.ceildiv(BM * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BD:
                            i = flat // BD
                            d = flat - i * BD
                            s_i = qm * BM + i
                            if (s_i < S) & (d < D):
                                Q_c[i, d] = Q[bz, hx, s_i, d]
                                dO_c[i, d] = dO[bz, hx, s_i, d]
                            else:
                                Q_c[i, d] = 0.0
                                dO_c[i, d] = 0.0
                if tid < BM:
                    s_i = qm * BM + tid
                    ss = T.min(s_i, S - 1)
                    lse_v = LSE[bz, hx, ss]
                    ok_s = (s_i < S) & (lse_v > neg_thresh)
                    LSE_sh[tid] = T.if_then_else(ok_s, lse_v, 0.0)
                    Delta_sh[tid] = T.if_then_else(ok_s, Delta[bz, hx, ss], 0.0)
                    LseOk_sh[tid] = T.if_then_else(ok_s, 1, 0)
                if HAS_TAILS:
                    for idx in T.serial(T.ceildiv(BM * T_TAILS, threads)):
                        flat = idx * threads + tid
                        if flat < BM * T_TAILS:
                            i = flat // T_TAILS
                            t = flat - i * T_TAILS
                            s_i = qm * BM + i
                            Tails_sh[i, t] = T.if_then_else(s_i < S, Tails[bz, T.min(s_i, S - 1), t], -1)
            T.sync_threads()

            for step in T.serial(active_cnt):
                kb = T.min(T.max(ActiveList[bz, qm, step], 0), N_BN - 1)
                k_base = kb * BN
                w0 = (k_base // KPOOL) // 32

                for idx in T.serial(T.ceildiv(BM * 4, threads)):
                    flat = idx * threads + tid
                    if flat < BM * 4:
                        i = flat // 4
                        wo = flat - i * 4
                        s_i = qm * BM + i
                        w_g = w0 + wo
                        Words_sh[i, wo] = T.if_then_else(
                            (s_i < S) & (w_g < W),
                            PoolBits[bz, T.min(s_i, S - 1), T.min(w_g, W - 1)],
                            0,
                        )
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        S_sh[i, j] = 0.0
                        dP_sh[i, j] = 0.0
                T.sync_threads()

                # Exact IEEE FP32 S = Q @ K^T and dP = dO @ K^T
                for d_blk in T.serial(D_CHUNKS):
                    d0 = d_blk * BD
                    if D_CHUNKS > 1:
                        for idx in T.serial(T.ceildiv(BM * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BM * BD:
                                i = flat // BD
                                d = flat - i * BD
                                s_i = qm * BM + i
                                gd = d0 + d
                                if (s_i < S) & (gd < D):
                                    Q_c[i, d] = Q[bz, hx, s_i, gd]
                                    dO_c[i, d] = dO[bz, hx, s_i, gd]
                                else:
                                    Q_c[i, d] = 0.0
                                    dO_c[i, d] = 0.0
                    for idx in T.serial(T.ceildiv(BN * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BN * BD:
                            j = flat // BD
                            d = flat - j * BD
                            k_j = k_base + j
                            gd = d0 + d
                            if (k_j < S) & (gd < D):
                                K_c[j, d] = Latent[bz, k_j, gd]
                            else:
                                K_c[j, d] = 0.0
                    T.sync_threads()

                    for idx in T.serial(T.ceildiv(BM * BN, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BN:
                            i = flat // BN
                            j = flat - i * BN
                            s_acc = S_sh[i, j]
                            dp_acc = dP_sh[i, j]
                            for dk in T.serial(BD):
                                kv_v = K_c[j, dk]
                                s_acc = s_acc + Q_c[i, dk] * kv_v
                                dp_acc = dp_acc + dO_c[i, dk] * kv_v
                            S_sh[i, j] = s_acc
                            dP_sh[i, j] = dp_acc
                    T.sync_threads()

                # Recompute exact P and unscaled dS = P * (dP - Delta)
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        s_i = qm * BM + i
                        k_j = k_base + j
                        p_g = k_j // KPOOL
                        w_g = p_g // 32
                        bit_g = p_g - w_g * 32
                        w_loc = T.min(T.max(w_g - w0, 0), 3)
                        w_val = T.if_then_else(w_g < W, Words_sh[i, w_loc], 0)
                        p_open = ((T.Cast("uint32", w_val) >> T.Cast("uint32", bit_g)) & T.Cast("uint32", 1)) != T.Cast(
                            "uint32", 0
                        )
                        if HAS_TAILS:
                            t_open = T.if_then_else(Tails_sh[i, 0] == k_j, 1, 0)
                            if T_TAILS >= 2:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 1] == k_j, 1, 0)
                            if T_TAILS >= 3:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 2] == k_j, 1, 0)
                            if T_TAILS >= 4:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 3] == k_j, 1, 0)
                            if T_TAILS >= 5:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 4] == k_j, 1, 0)
                            if T_TAILS >= 6:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 5] == k_j, 1, 0)
                            if T_TAILS >= 7:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 6] == k_j, 1, 0)
                            if T_TAILS >= 8:
                                t_open = t_open | T.if_then_else(Tails_sh[i, 7] == k_j, 1, 0)
                            is_open = (
                                (LseOk_sh[i] != 0) & (s_i < S) & (k_j < S) & (k_j <= s_i) & (p_open | (t_open != 0))
                            )
                        else:
                            is_open = (LseOk_sh[i] != 0) & (s_i < S) & (k_j < S) & (k_j <= s_i) & p_open
                        p_val = T.if_then_else(is_open, T.exp2(S_sh[i, j] * scale_log2e - LSE_sh[i]), 0.0)
                        ds_val = p_val * (dP_sh[i, j] - Delta_sh[i])
                        P_sh[i, j] = p_val
                        dS_sh[i, j] = ds_val
                T.sync_threads()

                # Straight-through pool cotangent
                if HAS_STE:
                    p_first = k_base // KPOOL
                    for idx in T.serial(T.ceildiv(BM * max_p_in_tile, threads)):
                        flat = idx * threads + tid
                        if flat < BM * max_p_in_tile:
                            i = flat // max_p_in_tile
                            p_off = flat - i * max_p_in_tile
                            s_i = qm * BM + i
                            p_g = p_first + p_off
                            k_lo = T.max(0, p_g * KPOOL - k_base)
                            k_hi = T.min(BN, (p_g + 1) * KPOOL - k_base)
                            if (s_i < S) & (p_g < P_STE) & (k_lo < k_hi):
                                psum_v = 0.0
                                for j_off in T.serial(k_hi - k_lo):
                                    psum_v = psum_v + dS_sh[i, k_lo + j_off]
                                if psum_v != 0.0:
                                    T.atomic_add(dStePool_out[bz, s_i, p_g], psum_v)

                # Exact IEEE FP32 dQ and dLatent = scale * dS^T @ Q + P^T @ dO
                for d_blk in T.serial(D_CHUNKS):
                    d0 = d_blk * BD
                    if D_CHUNKS > 1:
                        for idx in T.serial(T.ceildiv(BM * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BM * BD:
                                i = flat // BD
                                d = flat - i * BD
                                s_i = qm * BM + i
                                gd = d0 + d
                                if (s_i < S) & (gd < D):
                                    Q_c[i, d] = Q[bz, hx, s_i, gd]
                                    dO_c[i, d] = dO[bz, hx, s_i, gd]
                                else:
                                    Q_c[i, d] = 0.0
                                    dO_c[i, d] = 0.0
                        for idx in T.serial(T.ceildiv(BN * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BN * BD:
                                j = flat // BD
                                d = flat - j * BD
                                k_j = k_base + j
                                gd = d0 + d
                                if (k_j < S) & (gd < D):
                                    K_c[j, d] = Latent[bz, k_j, gd]
                                else:
                                    K_c[j, d] = 0.0
                        T.sync_threads()

                    for idx in T.serial(T.ceildiv(BM * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BM * BD:
                            i = flat // BD
                            d = flat - i * BD
                            gd = d0 + d
                            if gd < D:
                                dq_acc = dQ_sh[i, gd]
                                for j in T.serial(BN):
                                    dq_acc = dq_acc + dS_sh[i, j] * K_c[j, d]
                                dQ_sh[i, gd] = dq_acc

                    for idx in T.serial(T.ceildiv(BN * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BN * BD:
                            j = flat // BD
                            d = flat - j * BD
                            k_j = k_base + j
                            gd = d0 + d
                            if (k_j < S) & (gd < D):
                                dk_acc = 0.0
                                dv_acc = 0.0
                                for i in T.serial(BM):
                                    dk_acc = dk_acc + dS_sh[i, j] * Q_c[i, d]
                                    dv_acc = dv_acc + P_sh[i, j] * dO_c[i, d]
                                dl_v = dk_acc * scale_f + dv_acc
                                if dl_v != 0.0:
                                    T.atomic_add(dLatent_out[bz, k_j, gd], dl_v)
                    T.sync_threads()

            # Epilogue: write scaled dQ
            for idx in T.serial(T.ceildiv(BM * D, threads)):
                flat = idx * threads + tid
                if flat < BM * D:
                    i = flat // D
                    d = flat - i * D
                    s_i = qm * BM + i
                    if s_i < S:
                        dQ[bz, hx, s_i, d] = dQ_sh[i, d] * scale_f

    return dsa_sparse_bwd_fp32


def make_bwd_delta_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype,
    threads: int = 128,
):
    """Build backward preprocess kernel ``Delta[b, h, s] = sum_d O[b, h, s, d] * dO[b, h, s, d]``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, H, S, D = int(batch), int(num_heads), int(seq_len), int(head_dim)
    BS_TILE = 16
    BD = 64
    d_tiles = (D + BD - 1) // BD

    @T.prim_func
    def dsa_sparse_bwd_delta(
        O: T.Tensor((B, H, S, D), ts),
        dO: T.Tensor((B, H, S, D), ts),
        Delta: T.Tensor((B, H, S), accum),
    ):
        with T.Kernel(H, T.ceildiv(S, BS_TILE), B, threads=threads) as (hx, sx, bz):
            prod = T.alloc_fragment((BS_TILE, BD), accum)
            row_tmp = T.alloc_fragment((BS_TILE,), accum)
            acc = T.alloc_fragment((BS_TILE,), accum)
            T.fill(acc, 0.0)
            for dt in T.serial(d_tiles):
                for i, j in T.Parallel(BS_TILE, BD):
                    s_idx = sx * BS_TILE + i
                    d_idx = dt * BD + j
                    ok = (s_idx < S) & (d_idx < D)
                    ss = T.min(s_idx, S - 1)
                    dd = T.min(d_idx, D - 1)
                    o_v = T.Cast(accum, O[bz, hx, ss, dd])
                    do_v = T.Cast(accum, dO[bz, hx, ss, dd])
                    prod[i, j] = T.if_then_else(ok, o_v * do_v, 0.0)
                T.reduce_sum(prod, row_tmp, dim=1, clear=True)
                for i in T.Parallel(BS_TILE):
                    acc[i] = acc[i] + row_tmp[i]
            for i in T.Parallel(BS_TILE):
                s_idx = sx * BS_TILE + i
                if s_idx < S:
                    Delta[bz, hx, s_idx] = acc[i]

    return dsa_sparse_bwd_delta


def make_zero_fill_prim_func(*, n_elems: int, anchor_dtype, threads: int = 256):
    """Build a native 1D float32 zero-init kernel anchored to the caller's device."""
    ats = _dtype_str(anchor_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def dsa_sparse_zero_fill(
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

    return dsa_sparse_zero_fill


def make_cast_prim_func(*, n_elems: int, in_dtype, out_dtype, threads: int = 256):
    """Build a native 1D dtype-cast kernel."""
    in_ts = _dtype_str(in_dtype)
    out_ts = _dtype_str(out_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def dsa_sparse_cast(
        A: T.Tensor((N,), in_ts),
        B: T.Tensor((N,), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            tid = T.get_thread_binding(0)
            _in_r = T.alloc_fragment((1,), in_ts)
            _out_r = T.alloc_fragment((1,), out_ts)
            for s in T.serial(T.ceildiv(BN, threads)):
                idx = bx * BN + s * threads + tid
                if idx < N:
                    B[idx] = T.Cast(out_ts, A[idx])

    return dsa_sparse_cast
