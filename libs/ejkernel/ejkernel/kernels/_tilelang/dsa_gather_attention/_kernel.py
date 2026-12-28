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

"""Native TileLang ``@T.prim_func`` kernels for single-pass Flash-DSA gather attention.

Designed for Blackwell B300 (SM100) and Hopper (SM90) GPUs:

* **Zero ``Scores``/``Prob`` HBM materialization**: fused online softmax in
  ``float32`` with ``T.exp2``, pre-scaled ``scale * log2(e)``, and in-place
  ``S_frag`` probability reuse (eliminating separate ``P_frag`` registers and
  redundant BF16 residual PV GEMMs).
* **Pooled 128-bit ``T.copy`` fast path** (``make_dsa_gather_fwd_pooled_prim_func``):
  when ``kpool in (16, 32, 64)``, ``seq_kv % kpool == 0``, and ``head_dim % 16 == 0``,
  reshapes ``Latent`` zero-copy to ``[B * num_pools, kpool, D]`` and loads full
  pools via hardware ``T.copy`` directly into swizzled SMEM. For ``kpool == 16``,
  batches two pools per online-softmax step to double memory-level parallelism
  and halve barriers and accumulator rescales.
* **Parallel coalesced index filtering & register compaction**: all CTA threads
  load and validate ``Indices`` in parallel into SMEM, then ``tid == 0``
  compacts from SMEM with a register counter (zero serial HBM reads).
* **Clean ``D`` slicing up to 768** (including ``D = 128``, ``D = 512`` 2x256,
  and ``D = 576`` 256 + 256 + 64) plus general ``D > 768`` tiling and
  B300-tuned Split-K with fused empty-split-skipping LSE combine.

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
        raise TypeError(f"Unsupported dtype for tile-lang dsa_gather_attention: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _can_swizzle(rows: int, cols: int, ts: str) -> bool:
    row_bytes = cols * _elem_bytes(ts)
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and ((rows * row_bytes) % 1024 == 0)


def _split_head_dim(head_dim: int) -> tuple[int, int, int, int, int]:
    """Return ``(d_pad, n_slices, d0, d1, d2)`` for ``head_dim <= 768``."""
    d_pad = max(16, ((int(head_dim) + 15) // 16) * 16)
    if d_pad <= 256:
        return d_pad, 1, d_pad, 16, 16
    if d_pad <= 512:
        return d_pad, 2, 256, d_pad - 256, 16
    if d_pad <= 768:
        return d_pad, 3, 256, 256, d_pad - 512
    raise ValueError(f"make_dsa_gather_fwd_prim_func supports D <= 768, got {head_dim}")


def make_dsa_gather_fwd_pooled_prim_func(
    *,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int,
    num_splits: int = 1,
    threads: int = 128,
    save_lse: bool = False,
):
    """Build the pooled 128-bit ``T.copy`` Flash-DSA forward ``@T.prim_func``.

    Requires ``kpool in (16, 32, 64)``, ``seq_kv % kpool == 0``, ``head_dim <= 768``,
    and ``head_dim % 16 == 0``. Expects ``Latent`` as a zero-copy 3D pool view
    ``[B * (S // kpool), kpool, D]``.

    When ``kpool == 16``, pairs two pools per step (32 keys per online-softmax
    update) issuing back-to-back ``T.copy`` loads into swizzled SMEM buffers
    for 2x memory-level parallelism and 2x fewer barriers and rescales.

    Grid: ``(B * N, ceildiv(H, BH), SPLITS)``.

    Buffer contract (``out_idx=None``):
        ``(Q, LatentPools, Indices, Positions, Out, PeakPart, DenomPart)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    out_ts = ts if num_splits == 1 else accum

    B = int(batch)
    N = int(seq_q)
    R = B * N
    S = int(seq_kv)
    H = int(num_heads)
    D = int(head_dim)
    K_SEL = int(num_selected)
    K_BUF = max(1, K_SEL)
    KPOOL = int(kpool)
    NUM_POOLS = S // KPOOL
    TOTAL_POOLS = B * NUM_POOLS
    POS_LEN = R if has_positions else 1
    BH = int(block_h)
    SPLITS = int(num_splits)
    SAVE_LSE = bool(save_lse)
    STAT_R = R if (SPLITS > 1 or SAVE_LSE) else 1
    STAT_H = H if (SPLITS > 1 or SAVE_LSE) else 1
    STAT_S = SPLITS if SPLITS > 1 else 1

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    if D != D_PAD:
        raise ValueError(f"make_dsa_gather_fwd_pooled_prim_func requires D % 16 == 0, got {D}")

    heads_aligned = (H % BH) == 0
    pair_mode = KPOOL == 16

    swz_q0 = _can_swizzle(BH, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle(BH, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle(BH, D2, ts)
    swz_k0 = _can_swizzle(KPOOL, D0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle(KPOOL, D1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle(KPOOL, D2, ts)
    swz_p = _can_swizzle(BH, KPOOL, ts)

    max_p_split = max(1, (K_SEL + SPLITS - 1) // SPLITS) if K_SEL > 0 else 1
    chunk_p = min(max_p_split, 256)
    chunk_p_pad = max(256, ((chunk_p + 255) // 256) * 256)
    num_chunks = (max_p_split + chunk_p - 1) // chunk_p if K_SEL > 0 else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_fwd_pooled(
        Q: T.Tensor((R, H, D), ts),
        Latent: T.Tensor((TOTAL_POOLS, KPOOL, D), ts),
        Indices: T.Tensor((R, K_BUF), "int32"),
        Positions: T.Tensor((POS_LEN,), "int32"),
        Out: T.Tensor((R, H, SPLITS, D), out_ts),
        PeakPart: T.Tensor((STAT_R, STAT_H, STAT_S), accum),
        DenomPart: T.Tensor((STAT_R, STAT_H, STAT_S), accum),
    ):
        with T.Kernel(R, T.ceildiv(H, BH), SPLITS, threads=threads) as (row, hy, part):
            tid = T.get_thread_binding(0)
            b = row // N
            n = row - b * N
            batch_pool_base = b * NUM_POOLS

            if has_positions:
                pos = Positions[row]
            else:
                pos = n
            has_pos = T.alloc_var("int32")
            has_pos = T.if_then_else(pos >= 0, 1, 0)

            cnt_v = T.alloc_var("int32")
            n_valid = T.alloc_var("int32")
            n_pairs = T.alloc_var("int32")
            has_odd = T.alloc_var("int32")
            has_tail = T.alloc_var("int32")

            Q0_sh = T.alloc_shared((BH, D0), ts)
            K0a_sh = T.alloc_shared((KPOOL, D0), ts)
            O0_acc = T.alloc_fragment((BH, D0), accum)
            if pair_mode:
                K0b_sh = T.alloc_shared((KPOOL, D0), ts)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                K1a_sh = T.alloc_shared((KPOOL, D1), ts)
                O1_acc = T.alloc_fragment((BH, D1), accum)
                if pair_mode:
                    K1b_sh = T.alloc_shared((KPOOL, D1), ts)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                K2a_sh = T.alloc_shared((KPOOL, D2), ts)
                O2_acc = T.alloc_fragment((BH, D2), accum)
                if pair_mode:
                    K2b_sh = T.alloc_shared((KPOOL, D2), ts)

            S_a = T.alloc_fragment((BH, KPOOL), accum)
            P_a_sh = T.alloc_shared((BH, KPOOL), ts)
            if pair_mode:
                S_b = T.alloc_fragment((BH, KPOOL), accum)
                P_b_sh = T.alloc_shared((BH, KPOOL), ts)
                row_sum_b = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
            if swz_q2:
                T.annotate_layout({Q2_sh: tilelang.layout.make_swizzled_layout(Q2_sh)})
            if swz_k0:
                T.annotate_layout({K0a_sh: tilelang.layout.make_swizzled_layout(K0a_sh)})
                if pair_mode:
                    T.annotate_layout({K0b_sh: tilelang.layout.make_swizzled_layout(K0b_sh)})
            if swz_k1:
                T.annotate_layout({K1a_sh: tilelang.layout.make_swizzled_layout(K1a_sh)})
                if pair_mode:
                    T.annotate_layout({K1b_sh: tilelang.layout.make_swizzled_layout(K1b_sh)})
            if swz_k2:
                T.annotate_layout({K2a_sh: tilelang.layout.make_swizzled_layout(K2a_sh)})
                if pair_mode:
                    T.annotate_layout({K2b_sh: tilelang.layout.make_swizzled_layout(K2b_sh)})
            if swz_p:
                T.annotate_layout({P_a_sh: tilelang.layout.make_swizzled_layout(P_a_sh)})
                if pair_mode:
                    T.annotate_layout({P_b_sh: tilelang.layout.make_swizzled_layout(P_b_sh)})

            m_local = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            inv_denom = T.alloc_fragment((BH,), accum)

            raw_pids_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_pools_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_count_sh = T.alloc_shared((256,), "int32")

            if heads_aligned:
                for _q in T.serial(has_pos):
                    if n_slices == 1:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, :], Q0_sh, disable_tma=True)
                    else:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 0:D0], Q0_sh, disable_tma=True)
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 256 : 256 + D1], Q1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q[row, hy * BH : (hy + 1) * BH, 512 : 512 + D2], Q2_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * D0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * D0:
                        i = flat // D0
                        d = flat - i * D0
                        h_idx = hy * BH + i
                        if (pos >= 0) & (h_idx < H):
                            Q0_sh[i, d] = Q[row, h_idx, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for idx in T.serial(T.ceildiv(BH * D1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D1:
                            i = flat // D1
                            d = flat - i * D1
                            h_idx = hy * BH + i
                            if (pos >= 0) & (h_idx < H):
                                Q1_sh[i, d] = Q[row, h_idx, 256 + d]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for idx in T.serial(T.ceildiv(BH * D2, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D2:
                            i = flat // D2
                            d = flat - i * D2
                            h_idx = hy * BH + i
                            if (pos >= 0) & (h_idx < H):
                                Q2_sh[i, d] = Q[row, h_idx, 512 + d]
                            else:
                                Q2_sh[i, d] = T.Cast(ts, 0.0)

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)
            T.fill(m_local, neg_inf)
            T.fill(l_local, 0.0)
            T.sync_threads()

            if K_SEL > 0:
                for c_idx in T.serial(num_chunks):
                    for idx in T.serial(T.ceildiv(chunk_p, threads)):
                        kp = idx * threads + tid
                        if kp < chunk_p:
                            k_slot = part + (c_idx * chunk_p + kp) * SPLITS
                            if (pos >= 0) & (k_slot < K_SEL):
                                pid = Indices[row, k_slot]
                                ok_p = (pid >= 0) & (pid < NUM_POOLS) & (pid * KPOOL + (KPOOL - 1) <= pos)
                                raw_pids_sh[kp] = T.if_then_else(ok_p, pid, -1)
                            else:
                                raw_pids_sh[kp] = -1
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = 0
                        for kp in T.serial(chunk_p):
                            pv = raw_pids_sh[kp]
                            if pv >= 0:
                                valid_pools_sh[cnt_v] = pv
                                cnt_v = cnt_v + 1
                        valid_count_sh[0] = cnt_v
                    T.sync_threads()

                    n_valid = valid_count_sh[0]

                    if pair_mode:
                        n_pairs = n_valid // 2
                        has_odd = n_valid - n_pairs * 2

                        for pair_idx in T.serial(n_pairs):
                            pa_pair = batch_pool_base + valid_pools_sh[pair_idx * 2]
                            pb_pair = batch_pool_base + valid_pools_sh[pair_idx * 2 + 1]
                            if n_slices == 1:
                                T.copy(Latent[pa_pair, :, :], K0a_sh, disable_tma=True)
                                T.copy(Latent[pb_pair, :, :], K0b_sh, disable_tma=True)
                            else:
                                T.copy(Latent[pa_pair, :, 0:D0], K0a_sh, disable_tma=True)
                                T.copy(Latent[pb_pair, :, 0:D0], K0b_sh, disable_tma=True)
                                T.copy(Latent[pa_pair, :, 256 : 256 + D1], K1a_sh, disable_tma=True)
                                T.copy(Latent[pb_pair, :, 256 : 256 + D1], K1b_sh, disable_tma=True)
                                if n_slices >= 3:
                                    T.copy(Latent[pa_pair, :, 512 : 512 + D2], K2a_sh, disable_tma=True)
                                    T.copy(Latent[pb_pair, :, 512 : 512 + D2], K2b_sh, disable_tma=True)
                            T.sync_threads()

                            T.clear(S_a)
                            T.clear(S_b)
                            T.gemm(Q0_sh, K0a_sh, S_a, transpose_B=True)
                            T.gemm(Q0_sh, K0b_sh, S_b, transpose_B=True)
                            if n_slices >= 2:
                                T.gemm(Q1_sh, K1a_sh, S_a, transpose_B=True)
                                T.gemm(Q1_sh, K1b_sh, S_b, transpose_B=True)
                            if n_slices >= 3:
                                T.gemm(Q2_sh, K2a_sh, S_a, transpose_B=True)
                                T.gemm(Q2_sh, K2b_sh, S_b, transpose_B=True)

                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = S_a[i, j] * scale_log2e
                                S_b[i, j] = S_b[i, j] * scale_log2e

                            T.copy(m_local, m_prev)
                            T.reduce_max(S_a, m_local, dim=1, clear=False)
                            T.reduce_max(S_b, m_local, dim=1, clear=False)
                            for i in T.Parallel(BH):
                                shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                                alpha[i] = T.if_then_else(
                                    m_prev[i] > neg_thresh,
                                    T.exp2(m_prev[i] - shift[i]),
                                    0.0,
                                )
                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = T.exp2(S_a[i, j] - shift[i])
                                S_b[i, j] = T.exp2(S_b[i, j] - shift[i])
                            T.reduce_sum(S_a, row_sum, dim=1, clear=True)
                            T.reduce_sum(S_b, row_sum_b, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                l_local[i] = l_local[i] * alpha[i] + row_sum[i] + row_sum_b[i]

                            for i, d in T.Parallel(BH, D0):
                                O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                            if n_slices >= 2:
                                for i, d in T.Parallel(BH, D1):
                                    O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                            if n_slices >= 3:
                                for i, d in T.Parallel(BH, D2):
                                    O2_acc[i, d] = O2_acc[i, d] * alpha[i]

                            for i, j in T.Parallel(BH, KPOOL):
                                P_a_sh[i, j] = T.Cast(ts, S_a[i, j])
                                P_b_sh[i, j] = T.Cast(ts, S_b[i, j])
                            T.sync_threads()

                            T.gemm(P_a_sh, K0a_sh, O0_acc)
                            T.gemm(P_b_sh, K0b_sh, O0_acc)
                            if n_slices >= 2:
                                T.gemm(P_a_sh, K1a_sh, O1_acc)
                                T.gemm(P_b_sh, K1b_sh, O1_acc)
                            if n_slices >= 3:
                                T.gemm(P_a_sh, K2a_sh, O2_acc)
                                T.gemm(P_b_sh, K2b_sh, O2_acc)
                            T.sync_threads()

                        for _odd in T.serial(has_odd):
                            pa_odd = batch_pool_base + valid_pools_sh[n_valid - 1]
                            if n_slices == 1:
                                T.copy(Latent[pa_odd, :, :], K0a_sh, disable_tma=True)
                            else:
                                T.copy(Latent[pa_odd, :, 0:D0], K0a_sh, disable_tma=True)
                                T.copy(Latent[pa_odd, :, 256 : 256 + D1], K1a_sh, disable_tma=True)
                                if n_slices >= 3:
                                    T.copy(Latent[pa_odd, :, 512 : 512 + D2], K2a_sh, disable_tma=True)
                            T.sync_threads()

                            T.clear(S_a)
                            T.gemm(Q0_sh, K0a_sh, S_a, transpose_B=True)
                            if n_slices >= 2:
                                T.gemm(Q1_sh, K1a_sh, S_a, transpose_B=True)
                            if n_slices >= 3:
                                T.gemm(Q2_sh, K2a_sh, S_a, transpose_B=True)

                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = S_a[i, j] * scale_log2e

                            T.copy(m_local, m_prev)
                            T.reduce_max(S_a, m_local, dim=1, clear=False)
                            for i in T.Parallel(BH):
                                shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                                alpha[i] = T.if_then_else(
                                    m_prev[i] > neg_thresh,
                                    T.exp2(m_prev[i] - shift[i]),
                                    0.0,
                                )
                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = T.exp2(S_a[i, j] - shift[i])
                            T.reduce_sum(S_a, row_sum, dim=1, clear=True)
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

                            for i, j in T.Parallel(BH, KPOOL):
                                P_a_sh[i, j] = T.Cast(ts, S_a[i, j])
                            T.sync_threads()

                            T.gemm(P_a_sh, K0a_sh, O0_acc)
                            if n_slices >= 2:
                                T.gemm(P_a_sh, K1a_sh, O1_acc)
                            if n_slices >= 3:
                                T.gemm(P_a_sh, K2a_sh, O2_acc)
                            T.sync_threads()
                    else:
                        for p_idx in T.serial(n_valid):
                            pa_single = batch_pool_base + valid_pools_sh[p_idx]
                            if n_slices == 1:
                                T.copy(Latent[pa_single, :, :], K0a_sh, disable_tma=True)
                            else:
                                T.copy(Latent[pa_single, :, 0:D0], K0a_sh, disable_tma=True)
                                T.copy(Latent[pa_single, :, 256 : 256 + D1], K1a_sh, disable_tma=True)
                                if n_slices >= 3:
                                    T.copy(Latent[pa_single, :, 512 : 512 + D2], K2a_sh, disable_tma=True)
                            T.sync_threads()

                            T.clear(S_a)
                            T.gemm(Q0_sh, K0a_sh, S_a, transpose_B=True)
                            if n_slices >= 2:
                                T.gemm(Q1_sh, K1a_sh, S_a, transpose_B=True)
                            if n_slices >= 3:
                                T.gemm(Q2_sh, K2a_sh, S_a, transpose_B=True)

                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = S_a[i, j] * scale_log2e

                            T.copy(m_local, m_prev)
                            T.reduce_max(S_a, m_local, dim=1, clear=False)
                            for i in T.Parallel(BH):
                                shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                                alpha[i] = T.if_then_else(
                                    m_prev[i] > neg_thresh,
                                    T.exp2(m_prev[i] - shift[i]),
                                    0.0,
                                )
                            for i, j in T.Parallel(BH, KPOOL):
                                S_a[i, j] = T.exp2(S_a[i, j] - shift[i])
                            T.reduce_sum(S_a, row_sum, dim=1, clear=True)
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

                            for i, j in T.Parallel(BH, KPOOL):
                                P_a_sh[i, j] = T.Cast(ts, S_a[i, j])
                            T.sync_threads()

                            T.gemm(P_a_sh, K0a_sh, O0_acc)
                            if n_slices >= 2:
                                T.gemm(P_a_sh, K1a_sh, O1_acc)
                            if n_slices >= 3:
                                T.gemm(P_a_sh, K2a_sh, O2_acc)
                            T.sync_threads()

            if include_tail:
                safe_pos = T.max(pos, 0)
                rem = safe_pos % KPOOL
                own_pool = safe_pos // KPOOL
                tail_len_v = T.if_then_else(
                    (pos >= 0) & (part == 0) & (rem != (KPOOL - 1)) & (own_pool < NUM_POOLS),
                    rem + 1,
                    0,
                )
                has_tail = T.if_then_else(tail_len_v > 0, 1, 0)
                for _t in T.serial(has_tail):
                    pa_tail = batch_pool_base + T.min(own_pool, NUM_POOLS - 1)
                    if n_slices == 1:
                        T.copy(Latent[pa_tail, :, :], K0a_sh, disable_tma=True)
                    else:
                        T.copy(Latent[pa_tail, :, 0:D0], K0a_sh, disable_tma=True)
                        T.copy(Latent[pa_tail, :, 256 : 256 + D1], K1a_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Latent[pa_tail, :, 512 : 512 + D2], K2a_sh, disable_tma=True)
                    T.sync_threads()

                    T.clear(S_a)
                    T.gemm(Q0_sh, K0a_sh, S_a, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1a_sh, S_a, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2a_sh, S_a, transpose_B=True)

                    for i, j in T.Parallel(BH, KPOOL):
                        S_a[i, j] = T.if_then_else(
                            j < tail_len_v,
                            S_a[i, j] * scale_log2e,
                            neg_inf,
                        )

                    T.copy(m_local, m_prev)
                    T.reduce_max(S_a, m_local, dim=1, clear=False)
                    for i in T.Parallel(BH):
                        shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                        alpha[i] = T.if_then_else(
                            m_prev[i] > neg_thresh,
                            T.exp2(m_prev[i] - shift[i]),
                            0.0,
                        )
                    for i, j in T.Parallel(BH, KPOOL):
                        S_a[i, j] = T.if_then_else(
                            S_a[i, j] > neg_thresh,
                            T.exp2(S_a[i, j] - shift[i]),
                            0.0,
                        )
                    T.reduce_sum(S_a, row_sum, dim=1, clear=True)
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

                    for i, j in T.Parallel(BH, KPOOL):
                        P_a_sh[i, j] = T.Cast(ts, S_a[i, j])
                    T.sync_threads()

                    T.gemm(P_a_sh, K0a_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_a_sh, K1a_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_a_sh, K2a_sh, O2_acc)
                    T.sync_threads()

            if SPLITS == 1:
                for i in T.Parallel(BH):
                    inv_denom[i] = T.if_then_else(l_local[i] > 0.0, 1.0 / T.max(l_local[i], 1.0e-30), 0.0)
                    if SAVE_LSE:
                        h_idx = hy * BH + i
                        if h_idx < H:
                            PeakPart[row, h_idx, 0] = T.if_then_else(
                                l_local[i] > 0.0,
                                m_local[i] + T.log2(T.max(l_local[i], 1.0e-30)),
                                neg_inf,
                            )
                for i, d in T.Parallel(BH, D0):
                    h_idx = hy * BH + i
                    if h_idx < H:
                        Out[row, h_idx, 0, d] = T.Cast(out_ts, O0_acc[i, d] * inv_denom[i])
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, D1):
                        h_idx = hy * BH + i
                        if h_idx < H:
                            Out[row, h_idx, 0, 256 + d] = T.Cast(out_ts, O1_acc[i, d] * inv_denom[i])
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, D2):
                        h_idx = hy * BH + i
                        if h_idx < H:
                            Out[row, h_idx, 0, 512 + d] = T.Cast(out_ts, O2_acc[i, d] * inv_denom[i])
            else:
                for i in T.Parallel(BH):
                    h_idx = hy * BH + i
                    if h_idx < H:
                        PeakPart[row, h_idx, part] = m_local[i]
                        DenomPart[row, h_idx, part] = l_local[i]
                for i, d in T.Parallel(BH, D0):
                    h_idx = hy * BH + i
                    if h_idx < H:
                        Out[row, h_idx, part, d] = O0_acc[i, d]
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, D1):
                        h_idx = hy * BH + i
                        if h_idx < H:
                            Out[row, h_idx, part, 256 + d] = O1_acc[i, d]
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, D2):
                        h_idx = hy * BH + i
                        if h_idx < H:
                            Out[row, h_idx, part, 512 + d] = O2_acc[i, d]

    return dsa_gather_fwd_pooled


def make_dsa_gather_fwd_prim_func(
    *,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    num_splits: int = 1,
    num_stages: int = 2,
    threads: int = 256,
    save_lse: bool = False,
):
    """Build the general single-pass Flash-DSA gather forward ``@T.prim_func``.

    Supports arbitrary ``kpool >= 1``, unaligned ``seq_kv``, ``fp32``, and
    ``head_dim <= 768`` via 1, 2, or 3 ``T.gemm`` slices of width up to 256.
    Uses parallel coalesced index loading + SMEM register compaction,
    precomputed per-step ``KeyRow_sh``/``KeyValid_sh`` tables, in-place
    ``S_frag`` probability reuse, and zero redundant BF16 residual GEMMs.

    Grid: ``(B * N, ceildiv(H, BH), SPLITS)``.

    Buffer contract (``out_idx=None``):
        ``(Q, Latent, Indices, Positions, Out, PeakPart, DenomPart)``
    """
    _ = num_stages
    ts = _dtype_str(dtype)
    accum = "float32"
    out_ts = ts if num_splits == 1 else accum

    B = int(batch)
    N = int(seq_q)
    R = B * N
    S = int(seq_kv)
    H = int(num_heads)
    D = int(head_dim)
    K_SEL = int(num_selected)
    K_BUF = max(1, K_SEL)
    KPOOL = int(kpool)
    POS_LEN = R if has_positions else 1
    BH = int(block_h)
    BK = int(block_k)
    SPLITS = int(num_splits)
    SAVE_LSE = bool(save_lse)
    STAT_R = R if (SPLITS > 1 or SAVE_LSE) else 1
    STAT_H = H if (SPLITS > 1 or SAVE_LSE) else 1
    STAT_S = SPLITS if SPLITS > 1 else 1

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    heads_aligned = (H % BH) == 0

    swz_d0 = _can_swizzle(BH, D0, ts)
    swz_d1 = (n_slices >= 2) and _can_swizzle(BH, D1, ts)
    swz_d2 = (n_slices >= 3) and _can_swizzle(BH, D2, ts)
    swz_p = _can_swizzle(BH, BK, ts)

    max_p_split = max(1, (K_SEL + SPLITS - 1) // SPLITS) if K_SEL > 0 else 1
    chunk_p = min(max_p_split, 256)
    chunk_p_pad = max(256, ((chunk_p + 255) // 256) * 256)
    bk_pad = max(256, ((BK + 255) // 256) * 256)
    num_chunks = (max_p_split + chunk_p - 1) // chunk_p if K_SEL > 0 else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_fwd(
        Q: T.Tensor((R, H, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        Indices: T.Tensor((R, K_BUF), "int32"),
        Positions: T.Tensor((POS_LEN,), "int32"),
        Out: T.Tensor((R, H, SPLITS, D), out_ts),
        PeakPart: T.Tensor((STAT_R, STAT_H, STAT_S), accum),
        DenomPart: T.Tensor((STAT_R, STAT_H, STAT_S), accum),
    ):
        with T.Kernel(R, T.ceildiv(H, BH), SPLITS, threads=threads) as (row, hy, part):
            tid = T.get_thread_binding(0)
            b = row // N
            n = row - b * N

            if has_positions:
                pos = Positions[row]
            else:
                pos = n
            has_pos = T.alloc_var("int32")
            has_pos = T.if_then_else(pos >= 0, 1, 0)
            cnt_v = T.alloc_var("int32")
            n_valid = T.alloc_var("int32")

            Q0_sh = T.alloc_shared((BH, D0), ts)
            K0_sh = T.alloc_shared((BK, D0), ts)
            O0_acc = T.alloc_fragment((BH, D0), accum)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                K1_sh = T.alloc_shared((BK, D1), ts)
                O1_acc = T.alloc_fragment((BH, D1), accum)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                K2_sh = T.alloc_shared((BK, D2), ts)
                O2_acc = T.alloc_fragment((BH, D2), accum)

            S_frag = T.alloc_fragment((BH, BK), accum)
            P_sh = T.alloc_shared((BH, BK), ts)

            if swz_d0:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
            if swz_d1:
                T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
            if swz_d2:
                T.annotate_layout({Q2_sh: tilelang.layout.make_swizzled_layout(Q2_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            m_local = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            inv_denom = T.alloc_fragment((BH,), accum)

            raw_pids_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_pools_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_count_sh = T.alloc_shared((256,), "int32")
            KeyRow_sh = T.alloc_shared((bk_pad,), "int32")
            KeyValid_sh = T.alloc_shared((bk_pad,), "int32")

            if heads_aligned and d_aligned:
                for _q in T.serial(has_pos):
                    if n_slices == 1:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, :], Q0_sh, disable_tma=True)
                    else:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 0:D0], Q0_sh, disable_tma=True)
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 256 : 256 + D1], Q1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q[row, hy * BH : (hy + 1) * BH, 512 : 512 + D2], Q2_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * D0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * D0:
                        i = flat // D0
                        d = flat - i * D0
                        h_idx = hy * BH + i
                        if (pos >= 0) & (h_idx < H) & (d < D):
                            Q0_sh[i, d] = Q[row, h_idx, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for idx in T.serial(T.ceildiv(BH * D1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D1:
                            i = flat // D1
                            d = flat - i * D1
                            h_idx = hy * BH + i
                            gd = 256 + d
                            if (pos >= 0) & (h_idx < H) & (gd < D):
                                Q1_sh[i, d] = Q[row, h_idx, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for idx in T.serial(T.ceildiv(BH * D2, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D2:
                            i = flat // D2
                            d = flat - i * D2
                            h_idx = hy * BH + i
                            gd = 512 + d
                            if (pos >= 0) & (h_idx < H) & (gd < D):
                                Q2_sh[i, d] = Q[row, h_idx, gd]
                            else:
                                Q2_sh[i, d] = T.Cast(ts, 0.0)

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)
            T.fill(m_local, neg_inf)
            T.fill(l_local, 0.0)
            T.sync_threads()

            if K_SEL > 0:
                for c_idx in T.serial(num_chunks):
                    for idx in T.serial(T.ceildiv(chunk_p, threads)):
                        kp = idx * threads + tid
                        if kp < chunk_p:
                            k_slot = part + (c_idx * chunk_p + kp) * SPLITS
                            if (pos >= 0) & (k_slot < K_SEL):
                                pid = Indices[row, k_slot]
                                ok_p = (pid >= 0) & (pid * KPOOL + (KPOOL - 1) <= pos)
                                raw_pids_sh[kp] = T.if_then_else(ok_p, pid, -1)
                            else:
                                raw_pids_sh[kp] = -1
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = 0
                        for kp in T.serial(chunk_p):
                            pv = raw_pids_sh[kp]
                            if pv >= 0:
                                valid_pools_sh[cnt_v] = pv
                                cnt_v = cnt_v + 1
                        valid_count_sh[0] = cnt_v
                    T.sync_threads()

                    n_valid = valid_count_sh[0]
                    total_keys = n_valid * KPOOL
                    for step in T.serial(T.ceildiv(total_keys, BK)):
                        for idx in T.serial(T.ceildiv(BK, threads)):
                            i = idx * threads + tid
                            if i < BK:
                                g_key = step * BK + i
                                p_slot = g_key // KPOOL
                                kk = g_key - p_slot * KPOOL
                                in_v = p_slot < n_valid
                                safe_slot = T.if_then_else(in_v, p_slot, 0)
                                pid_v = valid_pools_sh[safe_slot]
                                KeyRow_sh[i] = T.min(T.max(pid_v * KPOOL + kk, 0), S - 1)
                                KeyValid_sh[i] = T.if_then_else(in_v, 1, 0)
                        T.sync_threads()

                        for idx in T.serial(T.ceildiv(BK * D0, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D0:
                                i = flat // D0
                                d = flat - i * D0
                                row_k = KeyRow_sh[i]
                                ok = KeyValid_sh[i] != 0
                                if d_aligned:
                                    K0_sh[i, d] = T.if_then_else(ok, Latent[b, row_k, d], T.Cast(ts, 0.0))
                                else:
                                    K0_sh[i, d] = T.if_then_else(
                                        ok & (d < D),
                                        Latent[b, row_k, T.min(d, D - 1)],
                                        T.Cast(ts, 0.0),
                                    )
                        if n_slices >= 2:
                            for idx in T.serial(T.ceildiv(BK * D1, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D1:
                                    i = flat // D1
                                    d = flat - i * D1
                                    row_k = KeyRow_sh[i]
                                    ok = KeyValid_sh[i] != 0
                                    gd = 256 + d
                                    if d_aligned:
                                        K1_sh[i, d] = T.if_then_else(ok, Latent[b, row_k, gd], T.Cast(ts, 0.0))
                                    else:
                                        K1_sh[i, d] = T.if_then_else(
                                            ok & (gd < D),
                                            Latent[b, row_k, T.min(gd, D - 1)],
                                            T.Cast(ts, 0.0),
                                        )
                        if n_slices >= 3:
                            for idx in T.serial(T.ceildiv(BK * D2, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D2:
                                    i = flat // D2
                                    d = flat - i * D2
                                    row_k = KeyRow_sh[i]
                                    ok = KeyValid_sh[i] != 0
                                    gd = 512 + d
                                    if d_aligned:
                                        K2_sh[i, d] = T.if_then_else(ok, Latent[b, row_k, gd], T.Cast(ts, 0.0))
                                    else:
                                        K2_sh[i, d] = T.if_then_else(
                                            ok & (gd < D),
                                            Latent[b, row_k, T.min(gd, D - 1)],
                                            T.Cast(ts, 0.0),
                                        )
                        T.sync_threads()

                        T.clear(S_frag)
                        T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)

                        for i, j in T.Parallel(BH, BK):
                            g_key = step * BK + j
                            S_frag[i, j] = T.if_then_else(
                                g_key < total_keys,
                                S_frag[i, j] * scale_log2e,
                                neg_inf,
                            )

                        T.copy(m_local, m_prev)
                        T.reduce_max(S_frag, m_local, dim=1, clear=False)
                        for i in T.Parallel(BH):
                            shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                            alpha[i] = T.if_then_else(
                                m_prev[i] > neg_thresh,
                                T.exp2(m_prev[i] - shift[i]),
                                0.0,
                            )
                        for i, j in T.Parallel(BH, BK):
                            S_frag[i, j] = T.if_then_else(
                                S_frag[i, j] > neg_thresh,
                                T.exp2(S_frag[i, j] - shift[i]),
                                0.0,
                            )
                        T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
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

                        for i, j in T.Parallel(BH, BK):
                            P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                        T.sync_threads()
                        T.gemm(P_sh, K0_sh, O0_acc)
                        if n_slices >= 2:
                            T.gemm(P_sh, K1_sh, O1_acc)
                        if n_slices >= 3:
                            T.gemm(P_sh, K2_sh, O2_acc)
                        T.sync_threads()

            if include_tail:
                safe_pos = T.max(pos, 0)
                rem = safe_pos % KPOOL
                own_pool = safe_pos // KPOOL
                tail_len = T.if_then_else((pos >= 0) & (part == 0) & (rem != (KPOOL - 1)), rem + 1, 0)
                for t_step in T.serial(T.ceildiv(tail_len, BK)):
                    for idx in T.serial(T.ceildiv(BK * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * D0:
                            i = flat // D0
                            d = flat - i * D0
                            kk = t_step * BK + i
                            if (kk < tail_len) & (d < D):
                                safe_k = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                                K0_sh[i, d] = Latent[b, safe_k, d]
                            else:
                                K0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BK * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D1:
                                i = flat // D1
                                d = flat - i * D1
                                kk = t_step * BK + i
                                gd = 256 + d
                                if (kk < tail_len) & (gd < D):
                                    safe_k = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                                    K1_sh[i, d] = Latent[b, safe_k, gd]
                                else:
                                    K1_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BK * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D2:
                                i = flat // D2
                                d = flat - i * D2
                                kk = t_step * BK + i
                                gd = 512 + d
                                if (kk < tail_len) & (gd < D):
                                    safe_k = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                                    K2_sh[i, d] = Latent[b, safe_k, gd]
                                else:
                                    K2_sh[i, d] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    T.clear(S_frag)
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)

                    for i, j in T.Parallel(BH, BK):
                        kk = t_step * BK + j
                        S_frag[i, j] = T.if_then_else(
                            kk < tail_len,
                            S_frag[i, j] * scale_log2e,
                            neg_inf,
                        )

                    T.copy(m_local, m_prev)
                    T.reduce_max(S_frag, m_local, dim=1, clear=False)
                    for i in T.Parallel(BH):
                        shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                        alpha[i] = T.if_then_else(
                            m_prev[i] > neg_thresh,
                            T.exp2(m_prev[i] - shift[i]),
                            0.0,
                        )
                    for i, j in T.Parallel(BH, BK):
                        S_frag[i, j] = T.if_then_else(
                            S_frag[i, j] > neg_thresh,
                            T.exp2(S_frag[i, j] - shift[i]),
                            0.0,
                        )
                    T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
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

                    for i, j in T.Parallel(BH, BK):
                        P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                    T.sync_threads()
                    T.gemm(P_sh, K0_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc)
                    T.sync_threads()

            if SPLITS == 1:
                for i in T.Parallel(BH):
                    inv_denom[i] = T.if_then_else(l_local[i] > 0.0, 1.0 / T.max(l_local[i], 1.0e-30), 0.0)
                    if SAVE_LSE:
                        h_idx = hy * BH + i
                        if h_idx < H:
                            PeakPart[row, h_idx, 0] = T.if_then_else(
                                l_local[i] > 0.0,
                                m_local[i] + T.log2(T.max(l_local[i], 1.0e-30)),
                                neg_inf,
                            )
                for i, d in T.Parallel(BH, D0):
                    h_idx = hy * BH + i
                    if (h_idx < H) & (d < D):
                        Out[row, h_idx, 0, d] = T.Cast(out_ts, O0_acc[i, d] * inv_denom[i])
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, D1):
                        h_idx = hy * BH + i
                        gd = 256 + d
                        if (h_idx < H) & (gd < D):
                            Out[row, h_idx, 0, gd] = T.Cast(out_ts, O1_acc[i, d] * inv_denom[i])
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, D2):
                        h_idx = hy * BH + i
                        gd = 512 + d
                        if (h_idx < H) & (gd < D):
                            Out[row, h_idx, 0, gd] = T.Cast(out_ts, O2_acc[i, d] * inv_denom[i])
            else:
                for i in T.Parallel(BH):
                    h_idx = hy * BH + i
                    if h_idx < H:
                        PeakPart[row, h_idx, part] = m_local[i]
                        DenomPart[row, h_idx, part] = l_local[i]
                for i, d in T.Parallel(BH, D0):
                    h_idx = hy * BH + i
                    if (h_idx < H) & (d < D):
                        Out[row, h_idx, part, d] = O0_acc[i, d]
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, D1):
                        h_idx = hy * BH + i
                        gd = 256 + d
                        if (h_idx < H) & (gd < D):
                            Out[row, h_idx, part, gd] = O1_acc[i, d]
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, D2):
                        h_idx = hy * BH + i
                        gd = 512 + d
                        if (h_idx < H) & (gd < D):
                            Out[row, h_idx, part, gd] = O2_acc[i, d]

    return dsa_gather_fwd


def make_dsa_gather_fwd_large_d_prim_func(
    *,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int = 32,
    block_k: int = 32,
    block_d: int = 128,
    threads: int = 128,
    save_lse: bool = False,
):
    """Build a general ``D``-tiled Flash-DSA forward ``@T.prim_func`` for ``head_dim > 768``.

    Grid: ``(B * N, ceildiv(H, BH), ceildiv(D, BD))``. Each CTA computes full
    QK dot products across ``D`` in ``BD`` chunks and accumulates PV for its
    own ``BD`` output slice, keeping SMEM and register pressure bounded for
    arbitrary ``head_dim``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    N = int(seq_q)
    R = B * N
    S = int(seq_kv)
    H = int(num_heads)
    D = int(head_dim)
    K_SEL = int(num_selected)
    K_BUF = max(1, K_SEL)
    KPOOL = int(kpool)
    POS_LEN = R if has_positions else 1
    BH = int(block_h)
    BK = int(block_k)
    BD = int(block_d)
    d_tiles = (D + BD - 1) // BD
    SAVE_LSE = bool(save_lse)
    LSE_R = R if SAVE_LSE else 1
    LSE_H = H if SAVE_LSE else 1

    chunk_p = min(max(1, K_SEL), 256)
    chunk_p_pad = max(256, ((chunk_p + 255) // 256) * 256)
    bk_pad = max(256, ((BK + 255) // 256) * 256)
    num_chunks = (K_SEL + chunk_p - 1) // chunk_p if K_SEL > 0 else 0

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_fwd_large_d(
        Q: T.Tensor((R, H, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        Indices: T.Tensor((R, K_BUF), "int32"),
        Positions: T.Tensor((POS_LEN,), "int32"),
        Out: T.Tensor((R, H, D), ts),
        LSE: T.Tensor((LSE_R, LSE_H), accum),
    ):
        with T.Kernel(R, T.ceildiv(H, BH), T.ceildiv(D, BD), threads=threads) as (row, hy, dx):
            tid = T.get_thread_binding(0)
            b = row // N
            n = row - b * N

            if has_positions:
                pos = Positions[row]
            else:
                pos = n
            cnt_v = T.alloc_var("int32")
            n_valid = T.alloc_var("int32")

            Q_sh = T.alloc_shared((BH, BD), ts)
            K_sh = T.alloc_shared((BK, BD), ts)
            V_sh = T.alloc_shared((BK, BD), ts)
            S_frag = T.alloc_fragment((BH, BK), accum)
            P_sh = T.alloc_shared((BH, BK), ts)
            O_acc = T.alloc_fragment((BH, BD), accum)
            m_local = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            inv_denom = T.alloc_fragment((BH,), accum)
            raw_pids_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_pools_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_count_sh = T.alloc_shared((256,), "int32")
            KeyRow_sh = T.alloc_shared((bk_pad,), "int32")
            KeyValid_sh = T.alloc_shared((bk_pad,), "int32")

            T.fill(O_acc, 0.0)
            T.fill(m_local, neg_inf)
            T.fill(l_local, 0.0)

            if K_SEL > 0:
                for c_idx in T.serial(num_chunks):
                    for idx in T.serial(T.ceildiv(chunk_p, threads)):
                        kp = idx * threads + tid
                        if kp < chunk_p:
                            k_slot = c_idx * chunk_p + kp
                            if (pos >= 0) & (k_slot < K_SEL):
                                pid = Indices[row, k_slot]
                                ok_p = (pid >= 0) & (pid * KPOOL + (KPOOL - 1) <= pos)
                                raw_pids_sh[kp] = T.if_then_else(ok_p, pid, -1)
                            else:
                                raw_pids_sh[kp] = -1
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = 0
                        for kp in T.serial(chunk_p):
                            pv = raw_pids_sh[kp]
                            if pv >= 0:
                                valid_pools_sh[cnt_v] = pv
                                cnt_v = cnt_v + 1
                        valid_count_sh[0] = cnt_v
                    T.sync_threads()

                    n_valid = valid_count_sh[0]
                    total_keys = n_valid * KPOOL
                    for step in T.serial(T.ceildiv(total_keys, BK)):
                        for idx in T.serial(T.ceildiv(BK, threads)):
                            i = idx * threads + tid
                            if i < BK:
                                g_key = step * BK + i
                                p_slot = g_key // KPOOL
                                kk = g_key - p_slot * KPOOL
                                in_v = p_slot < n_valid
                                safe_slot = T.if_then_else(in_v, p_slot, 0)
                                pid_v = valid_pools_sh[safe_slot]
                                KeyRow_sh[i] = T.min(T.max(pid_v * KPOOL + kk, 0), S - 1)
                                KeyValid_sh[i] = T.if_then_else(in_v, 1, 0)
                        T.sync_threads()

                        T.clear(S_frag)
                        for dt in T.serial(d_tiles):
                            for idx in T.serial(T.ceildiv(BH * BD, threads)):
                                flat = idx * threads + tid
                                if flat < BH * BD:
                                    i = flat // BD
                                    d = flat - i * BD
                                    h_idx = hy * BH + i
                                    gd = dt * BD + d
                                    if (h_idx < H) & (gd < D):
                                        Q_sh[i, d] = Q[row, h_idx, gd]
                                    else:
                                        Q_sh[i, d] = T.Cast(ts, 0.0)
                            for idx in T.serial(T.ceildiv(BK * BD, threads)):
                                flat = idx * threads + tid
                                if flat < BK * BD:
                                    i = flat // BD
                                    d = flat - i * BD
                                    gd = dt * BD + d
                                    K_sh[i, d] = T.if_then_else(
                                        (KeyValid_sh[i] != 0) & (gd < D),
                                        Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                        T.Cast(ts, 0.0),
                                    )
                            T.sync_threads()
                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True)
                            T.sync_threads()

                        for i, j in T.Parallel(BH, BK):
                            g_key = step * BK + j
                            S_frag[i, j] = T.if_then_else(
                                g_key < total_keys,
                                S_frag[i, j] * scale_log2e,
                                neg_inf,
                            )
                        T.copy(m_local, m_prev)
                        T.reduce_max(S_frag, m_local, dim=1, clear=False)
                        for i in T.Parallel(BH):
                            shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                            alpha[i] = T.if_then_else(
                                m_prev[i] > neg_thresh,
                                T.exp2(m_prev[i] - shift[i]),
                                0.0,
                            )
                        for i, j in T.Parallel(BH, BK):
                            S_frag[i, j] = T.if_then_else(
                                S_frag[i, j] > neg_thresh,
                                T.exp2(S_frag[i, j] - shift[i]),
                                0.0,
                            )
                        T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BH, BD):
                            O_acc[i, d] = O_acc[i, d] * alpha[i]

                        for idx in T.serial(T.ceildiv(BK * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BD:
                                i = flat // BD
                                d = flat - i * BD
                                gd = dx * BD + d
                                V_sh[i, d] = T.if_then_else(
                                    (KeyValid_sh[i] != 0) & (gd < D),
                                    Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )
                        for i, j in T.Parallel(BH, BK):
                            P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                        T.sync_threads()
                        T.gemm(P_sh, V_sh, O_acc)
                        T.sync_threads()

            if include_tail:
                safe_pos = T.max(pos, 0)
                rem = safe_pos % KPOOL
                own_pool = safe_pos // KPOOL
                tail_len = T.if_then_else((pos >= 0) & (rem != (KPOOL - 1)), rem + 1, 0)
                for t_step in T.serial(T.ceildiv(tail_len, BK)):
                    T.clear(S_frag)
                    for dt in T.serial(d_tiles):
                        for idx in T.serial(T.ceildiv(BH * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * BD:
                                i = flat // BD
                                d = flat - i * BD
                                h_idx = hy * BH + i
                                gd = dt * BD + d
                                if (h_idx < H) & (gd < D):
                                    Q_sh[i, d] = Q[row, h_idx, gd]
                                else:
                                    Q_sh[i, d] = T.Cast(ts, 0.0)
                        for idx in T.serial(T.ceildiv(BK * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BD:
                                i = flat // BD
                                d = flat - i * BD
                                kk = t_step * BK + i
                                gd = dt * BD + d
                                if (kk < tail_len) & (gd < D):
                                    safe_k = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                                    K_sh[i, d] = Latent[b, safe_k, gd]
                                else:
                                    K_sh[i, d] = T.Cast(ts, 0.0)
                        T.sync_threads()
                        T.gemm(Q_sh, K_sh, S_frag, transpose_B=True)
                        T.sync_threads()

                    for i, j in T.Parallel(BH, BK):
                        kk = t_step * BK + j
                        S_frag[i, j] = T.if_then_else(
                            kk < tail_len,
                            S_frag[i, j] * scale_log2e,
                            neg_inf,
                        )
                    T.copy(m_local, m_prev)
                    T.reduce_max(S_frag, m_local, dim=1, clear=False)
                    for i in T.Parallel(BH):
                        shift[i] = T.if_then_else(m_local[i] > neg_thresh, m_local[i], 0.0)
                        alpha[i] = T.if_then_else(
                            m_prev[i] > neg_thresh,
                            T.exp2(m_prev[i] - shift[i]),
                            0.0,
                        )
                    for i, j in T.Parallel(BH, BK):
                        S_frag[i, j] = T.if_then_else(
                            S_frag[i, j] > neg_thresh,
                            T.exp2(S_frag[i, j] - shift[i]),
                            0.0,
                        )
                    T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BH):
                        l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                    for i, d in T.Parallel(BH, BD):
                        O_acc[i, d] = O_acc[i, d] * alpha[i]

                    T.clear(V_sh)
                    for i, d in T.Parallel(BK, BD):
                        kk = t_step * BK + i
                        in_t = kk < tail_len
                        safe_k = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                        gd = dx * BD + d
                        if in_t & (gd < D):
                            V_sh[i, d] = Latent[b, safe_k, T.min(gd, D - 1)]
                    for i, j in T.Parallel(BH, BK):
                        P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                    T.sync_threads()
                    T.gemm(P_sh, V_sh, O_acc)
                    T.sync_threads()

            for i in T.Parallel(BH):
                inv_denom[i] = T.if_then_else(l_local[i] > 0.0, 1.0 / T.max(l_local[i], 1.0e-30), 0.0)
                if SAVE_LSE:
                    h_idx = hy * BH + i
                    if (dx == 0) & (h_idx < H):
                        LSE[row, h_idx] = T.if_then_else(
                            l_local[i] > 0.0,
                            m_local[i] + T.log2(T.max(l_local[i], 1.0e-30)),
                            neg_inf,
                        )
            for i, d in T.Parallel(BH, BD):
                h_idx = hy * BH + i
                gd = dx * BD + d
                if (h_idx < H) & (gd < D):
                    Out[row, h_idx, gd] = T.Cast(ts, O_acc[i, d] * inv_denom[i])

    return dsa_gather_fwd_large_d


def make_dsa_gather_splitk_reduce_prim_func(
    *,
    num_rows: int,
    num_heads: int,
    head_dim: int,
    num_splits: int,
    dtype,
    block_d: int = 128,
    threads: int = 128,
    save_lse: bool = False,
):
    """Build the fused TileLang Split-K LSE combine ``@T.prim_func``.

    Grid: ``(num_rows, num_heads, ceildiv(D, BD))``.

    Merges ``num_splits`` unnormalized partial outputs with their log2 peaks
    and denominators in ``float32``, skipping empty splits with zero HBM reads,
    emitting zero when all splits are empty, and optionally writing base-2 ``LSE``
    for ``custom_vjp`` backward.

    Buffer contract (``out_idx=None``):
        ``(OutPart, PeakPart, DenomPart, Out, LSE)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    R = int(num_rows)
    H = int(num_heads)
    D = int(head_dim)
    SPLITS = int(num_splits)
    SPLITS_PAD = max(256, ((SPLITS + 255) // 256) * 256)
    BD = int(block_d)
    SAVE_LSE = bool(save_lse)
    LSE_R = R if SAVE_LSE else 1
    LSE_H = H if SAVE_LSE else 1
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_splitk_reduce(
        OutPart: T.Tensor((R, H, SPLITS, D), accum),
        PeakPart: T.Tensor((R, H, SPLITS), accum),
        DenomPart: T.Tensor((R, H, SPLITS), accum),
        Out: T.Tensor((R, H, D), ts),
        LSE: T.Tensor((LSE_R, LSE_H), accum),
    ):
        with T.Kernel(R, H, T.ceildiv(D, BD), threads=threads) as (rx, hx, dx):
            tid = T.get_thread_binding(0)
            weights = T.alloc_shared((SPLITS_PAD,), accum)
            active_sh = T.alloc_shared((SPLITS_PAD,), "int32")
            inv_denom_sh = T.alloc_shared((256,), accum)
            acc = T.alloc_fragment((BD,), accum)

            gmax_v = T.alloc_var("float32")
            total_d_v = T.alloc_var("float32")
            run_split = T.alloc_var("int32")

            if tid == 0:
                gmax_v = neg_inf
                for s in T.serial(SPLITS):
                    gmax_v = T.max(gmax_v, PeakPart[rx, hx, s])

                total_d_v = 0.0
                for s in T.serial(SPLITS):
                    ps = PeakPart[rx, hx, s]
                    ds = DenomPart[rx, hx, s]
                    ok_s = (gmax_v > neg_thresh) & (ps > neg_thresh) & (ds > 0.0)
                    w = T.if_then_else(ok_s, T.exp2(ps - gmax_v), 0.0)
                    weights[s] = w
                    active_sh[s] = T.if_then_else(ok_s, 1, 0)
                    total_d_v = total_d_v + w * ds

                inv_denom_sh[0] = T.if_then_else(
                    total_d_v > 0.0,
                    1.0 / T.max(total_d_v, 1.0e-30),
                    0.0,
                )
                if SAVE_LSE:
                    if dx == 0:
                        LSE[rx, hx] = T.if_then_else(
                            total_d_v > 0.0,
                            gmax_v + T.log2(T.max(total_d_v, 1.0e-30)),
                            neg_inf,
                        )
            T.sync_threads()

            T.fill(acc, 0.0)
            for s in T.serial(SPLITS):
                run_split = active_sh[s]
                ws = weights[s]
                for _run in T.serial(run_split):
                    for d in T.Parallel(BD):
                        gd = dx * BD + d
                        if gd < D:
                            acc[d] = acc[d] + ws * OutPart[rx, hx, s, gd]

            inv_d = inv_denom_sh[0]
            for d in T.Parallel(BD):
                gd = dx * BD + d
                if gd < D:
                    Out[rx, hx, gd] = T.Cast(ts, acc[d] * inv_d)

    return dsa_gather_splitk_reduce


def make_dsa_gather_bwd_delta_prim_func(
    *,
    num_rows: int,
    num_heads: int,
    head_dim: int,
    dtype,
    threads: int = 128,
):
    """Build backward preprocess kernel ``Delta[r, h] = sum_d O[r, h, d] * dO[r, h, d]``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    R, H, D = int(num_rows), int(num_heads), int(head_dim)
    BR = 16
    BD = 64
    d_tiles = (D + BD - 1) // BD

    @T.prim_func
    def dsa_gather_bwd_delta(
        O: T.Tensor((R, H, D), ts),
        dO: T.Tensor((R, H, D), ts),
        Delta: T.Tensor((R, H), accum),
    ):
        with T.Kernel(H, T.ceildiv(R, BR), threads=threads) as (hx, rx):
            prod = T.alloc_fragment((BR, BD), accum)
            row_tmp = T.alloc_fragment((BR,), accum)
            acc = T.alloc_fragment((BR,), accum)
            T.fill(acc, 0.0)
            for dt in T.serial(d_tiles):
                for i, j in T.Parallel(BR, BD):
                    r_idx = rx * BR + i
                    d_idx = dt * BD + j
                    ok = (r_idx < R) & (d_idx < D)
                    rr = T.min(r_idx, R - 1)
                    dd = T.min(d_idx, D - 1)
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

    return dsa_gather_bwd_delta


def make_dsa_gather_zero_fill_prim_func(*, n_elems: int, anchor_dtype, threads: int = 256):
    """Build a 1D float32 zero-init kernel anchored to the input's device."""
    ats = _dtype_str(anchor_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def dsa_gather_zero_fill(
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

    return dsa_gather_zero_fill


def make_dsa_gather_cast_prim_func(*, n_elems: int, in_dtype, out_dtype, threads: int = 256):
    """Build a 1D dtype-cast kernel for backward gradient outputs."""
    in_ts = _dtype_str(in_dtype)
    out_ts = _dtype_str(out_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def dsa_gather_cast(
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

    return dsa_gather_cast


def make_dsa_gather_bwd_prim_func(
    *,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int = 32,
    block_k: int = 32,
    threads: int = 128,
):
    """Build the fused Tensor-Core backward ``@T.prim_func`` for ``dsa_gather_attention`` (``D <= 768``).

    Computes exact ``dQ`` (race-free in fp32 fragments) and ``dLatent = dK + dV``
    (via 1024B-aligned fp32 SMEM staging + coalesced ``T.atomic_add`` into
    zero-initialized aliased ``dLatent_in``).

    Buffer contract (``out_idx=None``, ``input_output_aliases={7: 1}``):
        Inputs: ``(Q, Latent, dO, LSE, Delta, Indices, Positions, dLatent_in)``
        Outputs: ``(dQ, dLatent_out)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    N = int(seq_q)
    R = B * N
    S = int(seq_kv)
    H = int(num_heads)
    D = int(head_dim)
    K_SEL = int(num_selected)
    K_BUF = max(1, K_SEL)
    KPOOL = int(kpool)
    POS_LEN = R if has_positions else 1
    BH = int(block_h)
    BK = int(block_k)

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D)
    d_aligned = D == D_PAD
    heads_aligned = (H % BH) == 0
    reuse_d1_frag = (n_slices >= 2) and (D1 == D0)
    reuse_d2_frag = (n_slices >= 3) and (D2 == D0)
    chunk_p = min(max(1, K_SEL), 256)
    chunk_p_pad = max(256, ((chunk_p + 255) // 256) * 256)
    bk_pad = max(256, ((BK + 255) // 256) * 256)
    num_chunks = (K_SEL + chunk_p - 1) // chunk_p if K_SEL > 0 else 0

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_bwd(
        Q: T.Tensor((R, H, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        dO: T.Tensor((R, H, D), ts),
        LSE: T.Tensor((R, H), accum),
        Delta: T.Tensor((R, H), accum),
        Indices: T.Tensor((R, K_BUF), "int32"),
        Positions: T.Tensor((POS_LEN,), "int32"),
        dLatent_in: T.Tensor((B, S, D), accum),
        dQ: T.Tensor((R, H, D), ts),
        dLatent_out: T.Tensor((B, S, D), accum),
    ):
        with T.Kernel(R, T.ceildiv(H, BH), threads=threads) as (row, hy):
            tid = T.get_thread_binding(0)
            b = row // N
            n = row - b * N

            _dlat_ref = T.alloc_fragment((1,), accum)
            _dlat_ref[0] = dLatent_in[0, 0, 0]

            if has_positions:
                pos = Positions[row]
            else:
                pos = n
            has_pos = T.alloc_var("int32")
            has_pos = T.if_then_else(pos >= 0, 1, 0)
            cnt_v = T.alloc_var("int32")
            n_valid = T.alloc_var("int32")

            Q0_sh = T.alloc_shared((BH, D0), ts)
            dO0_sh = T.alloc_shared((BH, D0), ts)
            K0_sh = T.alloc_shared((BK, D0), ts)
            dQ0_acc = T.alloc_fragment((BH, D0), accum)
            dL0_frag = T.alloc_fragment((BK, D0), accum)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                dO1_sh = T.alloc_shared((BH, D1), ts)
                K1_sh = T.alloc_shared((BK, D1), ts)
                dQ1_acc = T.alloc_fragment((BH, D1), accum)
                if not reuse_d1_frag:
                    dL1_frag = T.alloc_fragment((BK, D1), accum)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                dO2_sh = T.alloc_shared((BH, D2), ts)
                K2_sh = T.alloc_shared((BK, D2), ts)
                dQ2_acc = T.alloc_fragment((BH, D2), accum)
                if not reuse_d2_frag:
                    dL2_frag = T.alloc_fragment((BK, D2), accum)

            P_sh = T.alloc_shared((BH, BK), ts)
            dS_sh = T.alloc_shared((BH, BK), ts)
            Stage_sh = T.alloc_shared((BK, D0), accum)

            raw_pids_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_pools_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_count_sh = T.alloc_shared((256,), "int32")
            KeyRow_sh = T.alloc_shared((bk_pad,), "int32")
            KeyValid_sh = T.alloc_shared((bk_pad,), "int32")

            S_frag = T.alloc_fragment((BH, BK), accum)
            dP_frag = T.alloc_fragment((BH, BK), accum)
            LSE_frag = T.alloc_fragment((BH,), accum)
            Delta_frag = T.alloc_fragment((BH,), accum)
            lse_ok_frag = T.alloc_fragment((BH,), "int32")

            if heads_aligned and d_aligned:
                for _q in T.serial(has_pos):
                    if n_slices == 1:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, :], Q0_sh, disable_tma=True)
                        T.copy(dO[row, hy * BH : (hy + 1) * BH, :], dO0_sh, disable_tma=True)
                    else:
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 0:D0], Q0_sh, disable_tma=True)
                        T.copy(dO[row, hy * BH : (hy + 1) * BH, 0:D0], dO0_sh, disable_tma=True)
                        T.copy(Q[row, hy * BH : (hy + 1) * BH, 256 : 256 + D1], Q1_sh, disable_tma=True)
                        T.copy(dO[row, hy * BH : (hy + 1) * BH, 256 : 256 + D1], dO1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q[row, hy * BH : (hy + 1) * BH, 512 : 512 + D2], Q2_sh, disable_tma=True)
                            T.copy(dO[row, hy * BH : (hy + 1) * BH, 512 : 512 + D2], dO2_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * D0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * D0:
                        i = flat // D0
                        d = flat - i * D0
                        h_idx = hy * BH + i
                        if (pos >= 0) & (h_idx < H) & (d < D):
                            Q0_sh[i, d] = Q[row, h_idx, d]
                            dO0_sh[i, d] = dO[row, h_idx, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                            dO0_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for idx in T.serial(T.ceildiv(BH * D1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D1:
                            i = flat // D1
                            d = flat - i * D1
                            h_idx = hy * BH + i
                            gd = 256 + d
                            if (pos >= 0) & (h_idx < H) & (gd < D):
                                Q1_sh[i, d] = Q[row, h_idx, gd]
                                dO1_sh[i, d] = dO[row, h_idx, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)
                                dO1_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for idx in T.serial(T.ceildiv(BH * D2, threads)):
                        flat = idx * threads + tid
                        if flat < BH * D2:
                            i = flat // D2
                            d = flat - i * D2
                            h_idx = hy * BH + i
                            gd = 512 + d
                            if (pos >= 0) & (h_idx < H) & (gd < D):
                                Q2_sh[i, d] = Q[row, h_idx, gd]
                                dO2_sh[i, d] = dO[row, h_idx, gd]
                            else:
                                Q2_sh[i, d] = T.Cast(ts, 0.0)
                                dO2_sh[i, d] = T.Cast(ts, 0.0)

            for i in T.Parallel(BH):
                h_idx = hy * BH + i
                hs = T.min(h_idx, H - 1)
                lse_v = LSE[row, hs]
                ok_h = (pos >= 0) & (h_idx < H) & (lse_v > neg_thresh)
                LSE_frag[i] = T.if_then_else(ok_h, lse_v, 0.0)
                Delta_frag[i] = T.if_then_else(ok_h, Delta[row, hs], 0.0)
                lse_ok_frag[i] = T.if_then_else(ok_h, 1, 0)

            T.fill(dQ0_acc, 0.0)
            if n_slices >= 2:
                T.fill(dQ1_acc, 0.0)
            if n_slices >= 3:
                T.fill(dQ2_acc, 0.0)
            T.sync_threads()

            if K_SEL > 0:
                for c_idx in T.serial(num_chunks):
                    for idx in T.serial(T.ceildiv(chunk_p, threads)):
                        kp = idx * threads + tid
                        if kp < chunk_p:
                            k_slot = c_idx * chunk_p + kp
                            if (pos >= 0) & (k_slot < K_SEL):
                                pid = Indices[row, k_slot]
                                ok_p = (pid >= 0) & (pid * KPOOL + (KPOOL - 1) <= pos)
                                raw_pids_sh[kp] = T.if_then_else(ok_p, pid, -1)
                            else:
                                raw_pids_sh[kp] = -1
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = 0
                        for kp in T.serial(chunk_p):
                            pv = raw_pids_sh[kp]
                            if pv >= 0:
                                valid_pools_sh[cnt_v] = pv
                                cnt_v = cnt_v + 1
                        valid_count_sh[0] = cnt_v
                    T.sync_threads()

                    n_valid = valid_count_sh[0]
                    total_keys = n_valid * KPOOL
                    for step in T.serial(T.ceildiv(total_keys, BK)):
                        for idx in T.serial(T.ceildiv(BK, threads)):
                            i = idx * threads + tid
                            if i < BK:
                                g_key = step * BK + i
                                p_slot = g_key // KPOOL
                                kk = g_key - p_slot * KPOOL
                                in_v = p_slot < n_valid
                                safe_slot = T.if_then_else(in_v, p_slot, 0)
                                pid_v = valid_pools_sh[safe_slot]
                                KeyRow_sh[i] = T.min(T.max(pid_v * KPOOL + kk, 0), S - 1)
                                KeyValid_sh[i] = T.if_then_else(in_v, 1, 0)
                        T.sync_threads()

                        for idx in T.serial(T.ceildiv(BK * D0, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D0:
                                i = flat // D0
                                d = flat - i * D0
                                ok = (KeyValid_sh[i] != 0) & (d < D)
                                K0_sh[i, d] = T.if_then_else(
                                    ok, Latent[b, KeyRow_sh[i], T.min(d, D - 1)], T.Cast(ts, 0.0)
                                )
                        if n_slices >= 2:
                            for idx in T.serial(T.ceildiv(BK * D1, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D1:
                                    i = flat // D1
                                    d = flat - i * D1
                                    gd = 256 + d
                                    ok = (KeyValid_sh[i] != 0) & (gd < D)
                                    K1_sh[i, d] = T.if_then_else(
                                        ok, Latent[b, KeyRow_sh[i], T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                        if n_slices >= 3:
                            for idx in T.serial(T.ceildiv(BK * D2, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D2:
                                    i = flat // D2
                                    d = flat - i * D2
                                    gd = 512 + d
                                    ok = (KeyValid_sh[i] != 0) & (gd < D)
                                    K2_sh[i, d] = T.if_then_else(
                                        ok, Latent[b, KeyRow_sh[i], T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                    )
                        T.sync_threads()

                        T.clear(S_frag)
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

                        for i, j in T.Parallel(BH, BK):
                            ok_ij = (lse_ok_frag[i] != 0) & (KeyValid_sh[j] != 0)
                            p_val = T.if_then_else(ok_ij, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                            ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                            P_sh[i, j] = T.Cast(ts, p_val)
                            dS_sh[i, j] = T.Cast(ts, ds_val)
                        T.sync_threads()

                        T.gemm(dS_sh, K0_sh, dQ0_acc)
                        if n_slices >= 2:
                            T.gemm(dS_sh, K1_sh, dQ1_acc)
                        if n_slices >= 3:
                            T.gemm(dS_sh, K2_sh, dQ2_acc)

                        # dLatent = scale * dS^T @ Q + P^T @ dO per slice -> Stage_sh -> coalesced atomic_add
                        T.clear(dL0_frag)
                        T.gemm(dS_sh, Q0_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, D0):
                            dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                        T.gemm(P_sh, dO0_sh, dL0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, D0):
                            Stage_sh[j, d] = dL0_frag[j, d]
                        T.sync_threads()
                        for idx in T.serial(T.ceildiv(BK * D0, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D0:
                                j = flat // D0
                                d = flat - j * D0
                                if (KeyValid_sh[j] != 0) & (d < D):
                                    T.atomic_add(dLatent_out[b, KeyRow_sh[j], d], Stage_sh[j, d])
                        T.sync_threads()

                        if n_slices >= 2:
                            if reuse_d1_frag:
                                T.clear(dL0_frag)
                                T.gemm(dS_sh, Q1_sh, dL0_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D1):
                                    dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                                T.gemm(P_sh, dO1_sh, dL0_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D1):
                                    Stage_sh[j, d] = dL0_frag[j, d]
                            else:
                                T.clear(dL1_frag)
                                T.gemm(dS_sh, Q1_sh, dL1_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D1):
                                    dL1_frag[j, d] = dL1_frag[j, d] * scale_f
                                T.gemm(P_sh, dO1_sh, dL1_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D1):
                                    Stage_sh[j, d] = dL1_frag[j, d]
                            T.sync_threads()
                            for idx in T.serial(T.ceildiv(BK * D1, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D1:
                                    j = flat // D1
                                    d = flat - j * D1
                                    gd = 256 + d
                                    if (KeyValid_sh[j] != 0) & (gd < D):
                                        T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                            T.sync_threads()

                        if n_slices >= 3:
                            if reuse_d2_frag:
                                T.clear(dL0_frag)
                                T.gemm(dS_sh, Q2_sh, dL0_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D2):
                                    dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                                T.gemm(P_sh, dO2_sh, dL0_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D2):
                                    Stage_sh[j, d] = dL0_frag[j, d]
                            else:
                                T.clear(dL2_frag)
                                T.gemm(dS_sh, Q2_sh, dL2_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D2):
                                    dL2_frag[j, d] = dL2_frag[j, d] * scale_f
                                T.gemm(P_sh, dO2_sh, dL2_frag, transpose_A=True)
                                for j, d in T.Parallel(BK, D2):
                                    Stage_sh[j, d] = dL2_frag[j, d]
                            T.sync_threads()
                            for idx in T.serial(T.ceildiv(BK * D2, threads)):
                                flat = idx * threads + tid
                                if flat < BK * D2:
                                    j = flat // D2
                                    d = flat - j * D2
                                    gd = 512 + d
                                    if (KeyValid_sh[j] != 0) & (gd < D):
                                        T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                            T.sync_threads()

            if include_tail:
                safe_pos = T.max(pos, 0)
                rem = safe_pos % KPOOL
                own_pool = safe_pos // KPOOL
                tail_len = T.if_then_else((pos >= 0) & (rem != (KPOOL - 1)), rem + 1, 0)
                for t_step in T.serial(T.ceildiv(tail_len, BK)):
                    for idx in T.serial(T.ceildiv(BK, threads)):
                        i = idx * threads + tid
                        if i < BK:
                            kk = t_step * BK + i
                            in_t = kk < tail_len
                            KeyRow_sh[i] = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                            KeyValid_sh[i] = T.if_then_else(in_t, 1, 0)
                    T.sync_threads()

                    for idx in T.serial(T.ceildiv(BK * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * D0:
                            i = flat // D0
                            d = flat - i * D0
                            ok = (KeyValid_sh[i] != 0) & (d < D)
                            K0_sh[i, d] = T.if_then_else(ok, Latent[b, KeyRow_sh[i], T.min(d, D - 1)], T.Cast(ts, 0.0))
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BK * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D1:
                                i = flat // D1
                                d = flat - i * D1
                                gd = 256 + d
                                ok = (KeyValid_sh[i] != 0) & (gd < D)
                                K1_sh[i, d] = T.if_then_else(
                                    ok, Latent[b, KeyRow_sh[i], T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                )
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BK * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D2:
                                i = flat // D2
                                d = flat - i * D2
                                gd = 512 + d
                                ok = (KeyValid_sh[i] != 0) & (gd < D)
                                K2_sh[i, d] = T.if_then_else(
                                    ok, Latent[b, KeyRow_sh[i], T.min(gd, D - 1)], T.Cast(ts, 0.0)
                                )
                    T.sync_threads()

                    T.clear(S_frag)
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

                    for i, j in T.Parallel(BH, BK):
                        ok_ij = (lse_ok_frag[i] != 0) & (KeyValid_sh[j] != 0)
                        p_val = T.if_then_else(ok_ij, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                        ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                        P_sh[i, j] = T.Cast(ts, p_val)
                        dS_sh[i, j] = T.Cast(ts, ds_val)
                    T.sync_threads()

                    T.gemm(dS_sh, K0_sh, dQ0_acc)
                    if n_slices >= 2:
                        T.gemm(dS_sh, K1_sh, dQ1_acc)
                    if n_slices >= 3:
                        T.gemm(dS_sh, K2_sh, dQ2_acc)

                    T.clear(dL0_frag)
                    T.gemm(dS_sh, Q0_sh, dL0_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, D0):
                        dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                    T.gemm(P_sh, dO0_sh, dL0_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, D0):
                        Stage_sh[j, d] = dL0_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * D0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * D0:
                            j = flat // D0
                            d = flat - j * D0
                            if (KeyValid_sh[j] != 0) & (d < D):
                                T.atomic_add(dLatent_out[b, KeyRow_sh[j], d], Stage_sh[j, d])
                    T.sync_threads()

                    if n_slices >= 2:
                        if reuse_d1_frag:
                            T.clear(dL0_frag)
                            T.gemm(dS_sh, Q1_sh, dL0_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D1):
                                dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                            T.gemm(P_sh, dO1_sh, dL0_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D1):
                                Stage_sh[j, d] = dL0_frag[j, d]
                        else:
                            T.clear(dL1_frag)
                            T.gemm(dS_sh, Q1_sh, dL1_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D1):
                                dL1_frag[j, d] = dL1_frag[j, d] * scale_f
                            T.gemm(P_sh, dO1_sh, dL1_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D1):
                                Stage_sh[j, d] = dL1_frag[j, d]
                        T.sync_threads()
                        for idx in T.serial(T.ceildiv(BK * D1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D1:
                                j = flat // D1
                                d = flat - j * D1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < D):
                                    T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                        T.sync_threads()

                    if n_slices >= 3:
                        if reuse_d2_frag:
                            T.clear(dL0_frag)
                            T.gemm(dS_sh, Q2_sh, dL0_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D2):
                                dL0_frag[j, d] = dL0_frag[j, d] * scale_f
                            T.gemm(P_sh, dO2_sh, dL0_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D2):
                                Stage_sh[j, d] = dL0_frag[j, d]
                        else:
                            T.clear(dL2_frag)
                            T.gemm(dS_sh, Q2_sh, dL2_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D2):
                                dL2_frag[j, d] = dL2_frag[j, d] * scale_f
                            T.gemm(P_sh, dO2_sh, dL2_frag, transpose_A=True)
                            for j, d in T.Parallel(BK, D2):
                                Stage_sh[j, d] = dL2_frag[j, d]
                        T.sync_threads()
                        for idx in T.serial(T.ceildiv(BK * D2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * D2:
                                j = flat // D2
                                d = flat - j * D2
                                gd = 512 + d
                                if (KeyValid_sh[j] != 0) & (gd < D):
                                    T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                        T.sync_threads()

            for i, d in T.Parallel(BH, D0):
                h_idx = hy * BH + i
                if (h_idx < H) & (d < D):
                    dQ[row, h_idx, d] = T.Cast(ts, dQ0_acc[i, d] * scale_f)
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    h_idx = hy * BH + i
                    gd = 256 + d
                    if (h_idx < H) & (gd < D):
                        dQ[row, h_idx, gd] = T.Cast(ts, dQ1_acc[i, d] * scale_f)
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    h_idx = hy * BH + i
                    gd = 512 + d
                    if (h_idx < H) & (gd < D):
                        dQ[row, h_idx, gd] = T.Cast(ts, dQ2_acc[i, d] * scale_f)

    return dsa_gather_bwd


def make_dsa_gather_bwd_large_d_prim_func(
    *,
    batch: int,
    seq_q: int,
    seq_kv: int,
    num_heads: int,
    head_dim: int,
    num_selected: int,
    kpool: int,
    has_positions: bool,
    include_tail: bool,
    softmax_scale: float,
    dtype,
    block_h: int = 32,
    block_k: int = 32,
    block_d: int = 128,
    threads: int = 128,
):
    """Build a general ``D``-tiled backward ``@T.prim_func`` for ``dsa_gather_attention`` (``D > 768``)."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    N = int(seq_q)
    R = B * N
    S = int(seq_kv)
    H = int(num_heads)
    D = int(head_dim)
    K_SEL = int(num_selected)
    K_BUF = max(1, K_SEL)
    KPOOL = int(kpool)
    POS_LEN = R if has_positions else 1
    BH = int(block_h)
    BK = int(block_k)
    BD = int(block_d)
    d_tiles = (D + BD - 1) // BD
    chunk_p = min(max(1, K_SEL), 256)
    chunk_p_pad = max(256, ((chunk_p + 255) // 256) * 256)
    bk_pad = max(256, ((BK + 255) // 256) * 256)
    num_chunks = (K_SEL + chunk_p - 1) // chunk_p if K_SEL > 0 else 0

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def dsa_gather_bwd_large_d(
        Q: T.Tensor((R, H, D), ts),
        Latent: T.Tensor((B, S, D), ts),
        dO: T.Tensor((R, H, D), ts),
        LSE: T.Tensor((R, H), accum),
        Delta: T.Tensor((R, H), accum),
        Indices: T.Tensor((R, K_BUF), "int32"),
        Positions: T.Tensor((POS_LEN,), "int32"),
        dLatent_in: T.Tensor((B, S, D), accum),
        dQ: T.Tensor((R, H, D), ts),
        dLatent_out: T.Tensor((B, S, D), accum),
    ):
        with T.Kernel(R, T.ceildiv(H, BH), T.ceildiv(D, BD), threads=threads) as (row, hy, dx):
            tid = T.get_thread_binding(0)
            b = row // N
            n = row - b * N

            _dlat_ref = T.alloc_fragment((1,), accum)
            _dlat_ref[0] = dLatent_in[0, 0, 0]

            if has_positions:
                pos = Positions[row]
            else:
                pos = n
            cnt_v = T.alloc_var("int32")
            n_valid = T.alloc_var("int32")

            Q_sh = T.alloc_shared((BH, BD), ts)
            dO_sh = T.alloc_shared((BH, BD), ts)
            K_sh = T.alloc_shared((BK, BD), ts)
            P_sh = T.alloc_shared((BH, BK), ts)
            dS_sh = T.alloc_shared((BH, BK), ts)
            Stage_sh = T.alloc_shared((BK, BD), accum)
            S_frag = T.alloc_fragment((BH, BK), accum)
            dP_frag = T.alloc_fragment((BH, BK), accum)
            dQ_acc = T.alloc_fragment((BH, BD), accum)
            dL_frag = T.alloc_fragment((BK, BD), accum)
            LSE_frag = T.alloc_fragment((BH,), accum)
            Delta_frag = T.alloc_fragment((BH,), accum)
            lse_ok_frag = T.alloc_fragment((BH,), "int32")
            raw_pids_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_pools_sh = T.alloc_shared((chunk_p_pad,), "int32")
            valid_count_sh = T.alloc_shared((256,), "int32")
            KeyRow_sh = T.alloc_shared((bk_pad,), "int32")
            KeyValid_sh = T.alloc_shared((bk_pad,), "int32")

            for i in T.Parallel(BH):
                h_idx = hy * BH + i
                hs = T.min(h_idx, H - 1)
                lse_v = LSE[row, hs]
                ok_h = (pos >= 0) & (h_idx < H) & (lse_v > neg_thresh)
                LSE_frag[i] = T.if_then_else(ok_h, lse_v, 0.0)
                Delta_frag[i] = T.if_then_else(ok_h, Delta[row, hs], 0.0)
                lse_ok_frag[i] = T.if_then_else(ok_h, 1, 0)
            T.fill(dQ_acc, 0.0)
            T.sync_threads()

            if K_SEL > 0:
                for c_idx in T.serial(num_chunks):
                    for idx in T.serial(T.ceildiv(chunk_p, threads)):
                        kp = idx * threads + tid
                        if kp < chunk_p:
                            k_slot = c_idx * chunk_p + kp
                            if (pos >= 0) & (k_slot < K_SEL):
                                pid = Indices[row, k_slot]
                                ok_p = (pid >= 0) & (pid * KPOOL + (KPOOL - 1) <= pos)
                                raw_pids_sh[kp] = T.if_then_else(ok_p, pid, -1)
                            else:
                                raw_pids_sh[kp] = -1
                    T.sync_threads()

                    if tid == 0:
                        cnt_v = 0
                        for kp in T.serial(chunk_p):
                            pv = raw_pids_sh[kp]
                            if pv >= 0:
                                valid_pools_sh[cnt_v] = pv
                                cnt_v = cnt_v + 1
                        valid_count_sh[0] = cnt_v
                    T.sync_threads()

                    n_valid = valid_count_sh[0]
                    total_keys = n_valid * KPOOL
                    for step in T.serial(T.ceildiv(total_keys, BK)):
                        for idx in T.serial(T.ceildiv(BK, threads)):
                            i = idx * threads + tid
                            if i < BK:
                                g_key = step * BK + i
                                p_slot = g_key // KPOOL
                                kk = g_key - p_slot * KPOOL
                                in_v = p_slot < n_valid
                                safe_slot = T.if_then_else(in_v, p_slot, 0)
                                pid_v = valid_pools_sh[safe_slot]
                                KeyRow_sh[i] = T.min(T.max(pid_v * KPOOL + kk, 0), S - 1)
                                KeyValid_sh[i] = T.if_then_else(in_v, 1, 0)
                        T.sync_threads()

                        T.clear(S_frag)
                        T.clear(dP_frag)
                        for dt in T.serial(d_tiles):
                            for idx in T.serial(T.ceildiv(BH * BD, threads)):
                                flat = idx * threads + tid
                                if flat < BH * BD:
                                    i = flat // BD
                                    d = flat - i * BD
                                    h_idx = hy * BH + i
                                    gd = dt * BD + d
                                    if (h_idx < H) & (gd < D):
                                        Q_sh[i, d] = Q[row, h_idx, gd]
                                        dO_sh[i, d] = dO[row, h_idx, gd]
                                    else:
                                        Q_sh[i, d] = T.Cast(ts, 0.0)
                                        dO_sh[i, d] = T.Cast(ts, 0.0)
                            for idx in T.serial(T.ceildiv(BK * BD, threads)):
                                flat = idx * threads + tid
                                if flat < BK * BD:
                                    i = flat // BD
                                    d = flat - i * BD
                                    gd = dt * BD + d
                                    K_sh[i, d] = T.if_then_else(
                                        (KeyValid_sh[i] != 0) & (gd < D),
                                        Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                        T.Cast(ts, 0.0),
                                    )
                            T.sync_threads()
                            T.gemm(Q_sh, K_sh, S_frag, transpose_B=True)
                            T.gemm(dO_sh, K_sh, dP_frag, transpose_B=True)
                            T.sync_threads()

                        for i, j in T.Parallel(BH, BK):
                            ok_ij = (lse_ok_frag[i] != 0) & (KeyValid_sh[j] != 0)
                            p_val = T.if_then_else(ok_ij, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                            ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                            P_sh[i, j] = T.Cast(ts, p_val)
                            dS_sh[i, j] = T.Cast(ts, ds_val)

                        for idx in T.serial(T.ceildiv(BH * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * BD:
                                i = flat // BD
                                d = flat - i * BD
                                h_idx = hy * BH + i
                                gd = dx * BD + d
                                if (h_idx < H) & (gd < D):
                                    Q_sh[i, d] = Q[row, h_idx, gd]
                                    dO_sh[i, d] = dO[row, h_idx, gd]
                                else:
                                    Q_sh[i, d] = T.Cast(ts, 0.0)
                                    dO_sh[i, d] = T.Cast(ts, 0.0)
                        for idx in T.serial(T.ceildiv(BK * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BD:
                                i = flat // BD
                                d = flat - i * BD
                                gd = dx * BD + d
                                K_sh[i, d] = T.if_then_else(
                                    (KeyValid_sh[i] != 0) & (gd < D),
                                    Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )
                        T.sync_threads()

                        T.gemm(dS_sh, K_sh, dQ_acc)
                        T.clear(dL_frag)
                        T.gemm(dS_sh, Q_sh, dL_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, BD):
                            dL_frag[j, d] = dL_frag[j, d] * scale_f
                        T.gemm(P_sh, dO_sh, dL_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, BD):
                            Stage_sh[j, d] = dL_frag[j, d]
                        T.sync_threads()
                        for idx in T.serial(T.ceildiv(BK * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BD:
                                j = flat // BD
                                d = flat - j * BD
                                gd = dx * BD + d
                                if (KeyValid_sh[j] != 0) & (gd < D):
                                    T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                        T.sync_threads()

            if include_tail:
                safe_pos = T.max(pos, 0)
                rem = safe_pos % KPOOL
                own_pool = safe_pos // KPOOL
                tail_len = T.if_then_else((pos >= 0) & (rem != (KPOOL - 1)), rem + 1, 0)
                for t_step in T.serial(T.ceildiv(tail_len, BK)):
                    for idx in T.serial(T.ceildiv(BK, threads)):
                        i = idx * threads + tid
                        if i < BK:
                            kk = t_step * BK + i
                            KeyRow_sh[i] = T.min(T.max(own_pool * KPOOL + kk, 0), S - 1)
                            KeyValid_sh[i] = T.if_then_else(kk < tail_len, 1, 0)
                    T.sync_threads()

                    T.clear(S_frag)
                    T.clear(dP_frag)
                    for dt in T.serial(d_tiles):
                        for idx in T.serial(T.ceildiv(BH * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * BD:
                                i = flat // BD
                                d = flat - i * BD
                                h_idx = hy * BH + i
                                gd = dt * BD + d
                                if (h_idx < H) & (gd < D):
                                    Q_sh[i, d] = Q[row, h_idx, gd]
                                    dO_sh[i, d] = dO[row, h_idx, gd]
                                else:
                                    Q_sh[i, d] = T.Cast(ts, 0.0)
                                    dO_sh[i, d] = T.Cast(ts, 0.0)
                        for idx in T.serial(T.ceildiv(BK * BD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BD:
                                i = flat // BD
                                d = flat - i * BD
                                gd = dt * BD + d
                                K_sh[i, d] = T.if_then_else(
                                    (KeyValid_sh[i] != 0) & (gd < D),
                                    Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                    T.Cast(ts, 0.0),
                                )
                        T.sync_threads()
                        T.gemm(Q_sh, K_sh, S_frag, transpose_B=True)
                        T.gemm(dO_sh, K_sh, dP_frag, transpose_B=True)
                        T.sync_threads()

                    for i, j in T.Parallel(BH, BK):
                        ok_ij = (lse_ok_frag[i] != 0) & (KeyValid_sh[j] != 0)
                        p_val = T.if_then_else(ok_ij, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                        ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                        P_sh[i, j] = T.Cast(ts, p_val)
                        dS_sh[i, j] = T.Cast(ts, ds_val)

                    for idx in T.serial(T.ceildiv(BH * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * BD:
                            i = flat // BD
                            d = flat - i * BD
                            h_idx = hy * BH + i
                            gd = dx * BD + d
                            if (h_idx < H) & (gd < D):
                                Q_sh[i, d] = Q[row, h_idx, gd]
                                dO_sh[i, d] = dO[row, h_idx, gd]
                            else:
                                Q_sh[i, d] = T.Cast(ts, 0.0)
                                dO_sh[i, d] = T.Cast(ts, 0.0)
                    for idx in T.serial(T.ceildiv(BK * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BK * BD:
                            i = flat // BD
                            d = flat - i * BD
                            gd = dx * BD + d
                            K_sh[i, d] = T.if_then_else(
                                (KeyValid_sh[i] != 0) & (gd < D),
                                Latent[b, KeyRow_sh[i], T.min(gd, D - 1)],
                                T.Cast(ts, 0.0),
                            )
                    T.sync_threads()

                    T.gemm(dS_sh, K_sh, dQ_acc)
                    T.clear(dL_frag)
                    T.gemm(dS_sh, Q_sh, dL_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, BD):
                        dL_frag[j, d] = dL_frag[j, d] * scale_f
                    T.gemm(P_sh, dO_sh, dL_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, BD):
                        Stage_sh[j, d] = dL_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * BD, threads)):
                        flat = idx * threads + tid
                        if flat < BK * BD:
                            j = flat // BD
                            d = flat - j * BD
                            gd = dx * BD + d
                            if (KeyValid_sh[j] != 0) & (gd < D):
                                T.atomic_add(dLatent_out[b, KeyRow_sh[j], gd], Stage_sh[j, d])
                    T.sync_threads()

            for i, d in T.Parallel(BH, BD):
                h_idx = hy * BH + i
                gd = dx * BD + d
                if (h_idx < H) & (gd < D):
                    dQ[row, h_idx, gd] = T.Cast(ts, dQ_acc[i, d] * scale_f)

    return dsa_gather_bwd_large_d
