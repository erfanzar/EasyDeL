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

"""Native TileLang kernels for DeepSeek Sparse Attention (DSA).

Designed for Blackwell B300 (SM100/SM103) and Hopper (SM90) GPUs. All
computation runs natively inside ``@T.prim_func`` kernels with zero JAX-side
``einsum`` / ``scan`` / ``top_k`` orchestration:

* :func:`make_dsa_indexer_prim_func` - 2D-tiled Lightning Indexer with
  ``T.use_swizzle(10)``, causal upper-triangle early-skip, SM100 1024-byte
  aligned SMEM, and ``T.Pipelined`` head accumulation.
* :func:`make_topk_indices_prim_func` - zero-atomic 8-pass radix-select top-k
  kernel that directly emits compact ``(B, S, K_eff)`` int32 selected KV
  indices and per-row valid counts ``(B, S)`` (eliminating the dense
  ``(B, 1, S, S)`` bias mask in the sparse regime), using a single-read
  SMEM-cached fast path for ``S <= 4096`` and a streaming path for ``S > 4096``.
* :func:`make_absorbed_sparse_mla_fwd_prim_func` and
  :func:`make_absorbed_sparse_mla_bwd_prim_func` - true ``O(S * K)``
  Tensor-Core sparse MLA in absorbed KV-latent space (sharing the compact
  ``(B, S, L)`` latent across all ``H_Q`` query heads even under MHA
  ``H_Q == H_KV``), with fused RoPE tails (all 3 ``b_q``/``b_k`` modes),
  ``T.exp2`` online softmax, race-free ``dQ``, and SMEM-staged coalesced fp32
  ``T.atomic_add`` for ``dKV`` / ``db_k`` / ``db_q``.
* :func:`make_sparse_mla_fwd_prim_func` and
  :func:`make_sparse_mla_bwd_prim_func` - true ``O(S * K)`` Tensor-Core sparse
  MLA in decompressed ``(K_r, V_r)`` space (optimal for MQA/large-GQA when
  ``G >= 16`` and ``D_nope + D_v < L``, or when ``L > 768``), natively
  supporting ``D_v != D_nope`` and fused RoPE tails with zero pad/crop
  kernels.
* :func:`make_head_proj_prim_func` and :func:`make_head_proj_dw_prim_func` -
  batched per-KV-head Tensor-Core GEMMs for absorbed MLA projections
  (``Q_abs``, ``O``, ``dQ_nope``, ``dO_abs``, ``dW_kc``, ``dW_vc``).
* :func:`make_matmul_prim_func` - Blackwell SM100 pipelined ``(M, K) @ (K, N)``
  GEMM with ``T.use_swizzle(10)`` and native ``transpose_a``/``transpose_b``
  flags.
* Supporting native kernels: :func:`make_bwd_delta_prim_func`,
  :func:`make_zero_fill_prim_func`, :func:`make_concat_lastdim_prim_func`,
  :func:`make_topk_bias_prim_func`, :func:`make_add_prim_func`,
  :func:`make_cast_prim_func`, :func:`make_pad_lastdim_prim_func`,
  :func:`make_crop_lastdim_prim_func`, :func:`make_pack_shared_tail_prim_func`,
  and :func:`make_reduce_shared_tail_prim_func`.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang
    0.1.9 resolves factory-local shape and dtype annotations at
    function-definition time.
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
        raise TypeError(f"Unsupported dtype for tile-lang deepseek_attn: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _can_swizzle(rows: int, cols: int, ts: str) -> bool:
    elem_bytes = _elem_bytes(ts)
    row_bytes = cols * elem_bytes
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and ((rows * row_bytes) % 1024 == 0)


def _align_dim(dim: int, ts: str) -> int:
    """Align a head/latent dim so ``16 * dim * elem_bytes`` is a 1024B multiple."""
    step = 16 if ts == "float32" else 32
    return max(step, ((int(dim) + step - 1) // step) * step)


def _split_dim_3(dim: int, ts: str) -> tuple[int, int, int, int, int]:
    """Split ``dim <= 768`` into 1..3 SM100-aligned slices of width <= 256."""
    step = 16 if ts == "float32" else 32
    d = int(dim)
    if d <= 256:
        d0 = max(step, ((d + step - 1) // step) * step)
        return d0, 1, d0, step, step
    if d <= 512:
        d1 = max(step, ((d - 256 + step - 1) // step) * step)
        return 256 + d1, 2, 256, d1, step
    if d <= 768:
        d2 = max(step, ((d - 512 + step - 1) // step) * step)
        return 512 + d2, 3, 256, 256, d2
    raise ValueError(f"Expected dim <= 768, got {dim}")


def _split_dim_2(dim: int, ts: str) -> tuple[int, int, int, int]:
    """Split ``dim <= 512`` into 1..2 SM100-aligned slices of width <= 256."""
    step = 16 if ts == "float32" else 32
    d = int(dim)
    if d <= 256:
        d0 = max(step, ((d + step - 1) // step) * step)
        return d0, 1, d0, step
    if d <= 512:
        d1 = max(step, ((d - 256 + step - 1) // step) * step)
        return 256 + d1, 2, 256, d1
    raise ValueError(f"Expected dim <= 512, got {dim}")


def make_dsa_indexer_prim_func(
    *,
    batch: int,
    seq_len: int,
    index_heads: int,
    index_head_dim: int,
    block_t: int,
    block_s: int,
    index_scale: float,
    causal: bool,
    dtype,
    iw_dtype=None,
    threads: int = 128,
    num_stages: int = 2,
    write_future_neg_inf: bool = False,
    kv_len: int | None = None,
):
    """Build the 2D-tiled Blackwell SM100 Lightning-Indexer ``@T.prim_func``.

    Grid: ``(ceildiv(KV, BS), ceildiv(Q, BT), B)`` with ``T.use_swizzle(16)``.
    Supports both prefill (``Q == KV``) and decode (``Q <= KV``, where query
    ``t`` sits at absolute position ``(KV - Q) + t``). Strictly-future CTAs
    skip all GEMMs and exit immediately unless ``write_future_neg_inf=True``.

    Returns:
        ``@T.prim_func`` with buffers ``(QI, KI, IW, Score)``.
    """
    ts = _dtype_str(dtype)
    iw_ts = _dtype_str(dtype if iw_dtype is None else iw_dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV = int(seq_len if kv_len is None else kv_len)
    q_offset = KV - Q
    HI, DI = int(index_heads), int(index_head_dim)
    BT, BS = int(block_t), int(block_s)
    DI_PAD = _align_dim(DI, ts)
    di_aligned = DI == DI_PAD
    iscale = float(index_scale)
    swz_qi = di_aligned and _can_swizzle(BT, DI_PAD, ts)
    swz_ki = di_aligned and _can_swizzle(BS, DI_PAD, ts)
    use_tcopy_qi = swz_qi and ((Q % BT) == 0)
    use_tcopy_ki = swz_ki and ((KV % BS) == 0)
    cache_iw = HI <= 128
    align_h = max(1, 256 // BT)
    HI_PAD = ((HI + align_h - 1) // align_h) * align_h if cache_iw else align_h
    single_head = HI == 1
    stages = max(1, min(int(num_stages), HI)) if not single_head else 1

    @T.prim_func
    def dsa_indexer(
        QI: T.Tensor((B, Q, HI, DI), ts),
        KI: T.Tensor((B, KV, DI), ts),
        IW: T.Tensor((B, Q, HI), iw_ts),
        Score: T.Tensor((B, Q, KV), accum),
    ):
        with T.Kernel(T.ceildiv(KV, BS), T.ceildiv(Q, BT), B, threads=threads) as (sb, tx, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            qi_sh = T.alloc_shared((BT, DI_PAD), ts)
            ki_sh = T.alloc_shared((BS, DI_PAD), ts)
            if swz_qi:
                T.annotate_layout({qi_sh: tilelang.layout.make_swizzled_layout(qi_sh)})
            if swz_ki:
                T.annotate_layout({ki_sh: tilelang.layout.make_swizzled_layout(ki_sh)})
            if cache_iw:
                # Strict 1024-byte multiple so SM100 TMA-swizzled tiles stay aligned.
                iw_sh = T.alloc_shared((BT, HI_PAD), accum)

            raw = T.alloc_fragment((BT, BS), accum)
            acc = T.alloc_fragment((BT, BS), accum)
            iw_loc = T.alloc_fragment((BT,), accum)

            is_active = T.alloc_var("int32")
            if causal:
                is_active = T.if_then_else(sb * BS < q_offset + (tx + 1) * BT, 1, 0)
            else:
                is_active = 1

            for _a in T.serial(is_active):
                if cache_iw:
                    for t, h in T.Parallel(BT, HI):
                        t_idx = T.min(tx * BT + t, Q - 1)
                        iw_sh[t, h] = T.Cast(accum, IW[bz, t_idx, h])
                if use_tcopy_ki:
                    T.copy(KI[bz, sb * BS : (sb + 1) * BS, :], ki_sh)
                else:
                    for idx in T.serial(T.ceildiv(BS * DI_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BS * DI_PAD:
                            s = flat // DI_PAD
                            d = flat - s * DI_PAD
                            s_idx = sb * BS + s
                            if (s_idx < KV) & (d < DI):
                                ki_sh[s, d] = KI[bz, s_idx, d]
                            else:
                                ki_sh[s, d] = T.Cast(ts, 0.0)
            T.sync_threads()

            if single_head:
                for _a in T.serial(is_active):
                    if use_tcopy_qi:
                        T.copy(QI[bz, tx * BT : (tx + 1) * BT, 0, :], qi_sh)
                    else:
                        for idx in T.serial(T.ceildiv(BT * DI_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BT * DI_PAD:
                                t = flat // DI_PAD
                                d = flat - t * DI_PAD
                                t_idx = tx * BT + t
                                if (t_idx < Q) & (d < DI):
                                    qi_sh[t, d] = QI[bz, t_idx, 0, d]
                                else:
                                    qi_sh[t, d] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.clear(raw)
                    T.gemm(qi_sh, ki_sh, raw, transpose_B=True)
                    for t, s in T.Parallel(BT, BS):
                        t_idx = tx * BT + t
                        s_idx = sb * BS + s
                        val = iw_sh[t, 0] * T.max(raw[t, s] * iscale, 0.0)
                        if (t_idx < Q) & (s_idx < KV):
                            if causal:
                                Score[bz, t_idx, s_idx] = T.if_then_else(
                                    s_idx <= q_offset + t_idx, val, -T.infinity(accum)
                                )
                            else:
                                Score[bz, t_idx, s_idx] = val
            else:
                T.clear(acc)
                # Guard T.Pipelined inside T.serial(is_active) so future causal CTAs never
                # enter T.Pipelined with a dynamic 0 trip count on SM100.
                for _a in T.serial(is_active):
                    if (stages >= 2) and use_tcopy_qi and use_tcopy_ki and (BT >= 64):
                        for h in T.Pipelined(HI, num_stages=stages):
                            T.copy(QI[bz, tx * BT : (tx + 1) * BT, h, :], qi_sh)
                            T.clear(raw)
                            T.gemm(qi_sh, ki_sh, raw, transpose_B=True)
                            if cache_iw:
                                for t, s in T.Parallel(BT, BS):
                                    acc[t, s] = acc[t, s] + iw_sh[t, h] * T.max(raw[t, s] * iscale, 0.0)
                            else:
                                for t in T.Parallel(BT):
                                    iw_loc[t] = T.Cast(accum, IW[bz, T.min(tx * BT + t, Q - 1), h])
                                for t, s in T.Parallel(BT, BS):
                                    acc[t, s] = acc[t, s] + iw_loc[t] * T.max(raw[t, s] * iscale, 0.0)
                    else:
                        for h in T.serial(HI):
                            if use_tcopy_qi:
                                T.copy(QI[bz, tx * BT : (tx + 1) * BT, h, :], qi_sh)
                            else:
                                for idx in T.serial(T.ceildiv(BT * DI_PAD, threads)):
                                    flat = idx * threads + tid
                                    if flat < BT * DI_PAD:
                                        t = flat // DI_PAD
                                        d = flat - t * DI_PAD
                                        t_idx = tx * BT + t
                                        if (t_idx < Q) & (d < DI):
                                            qi_sh[t, d] = QI[bz, t_idx, h, d]
                                        else:
                                            qi_sh[t, d] = T.Cast(ts, 0.0)
                            T.sync_threads()
                            T.clear(raw)
                            T.gemm(qi_sh, ki_sh, raw, transpose_B=True)
                            if cache_iw:
                                for t, s in T.Parallel(BT, BS):
                                    acc[t, s] = acc[t, s] + iw_sh[t, h] * T.max(raw[t, s] * iscale, 0.0)
                            else:
                                for t in T.Parallel(BT):
                                    iw_loc[t] = T.Cast(accum, IW[bz, T.min(tx * BT + t, Q - 1), h])
                                for t, s in T.Parallel(BT, BS):
                                    acc[t, s] = acc[t, s] + iw_loc[t] * T.max(raw[t, s] * iscale, 0.0)
                            T.sync_threads()

                for _w in T.serial(is_active):
                    for t, s in T.Parallel(BT, BS):
                        t_idx = tx * BT + t
                        s_idx = sb * BS + s
                        if (t_idx < Q) & (s_idx < KV):
                            if causal:
                                Score[bz, t_idx, s_idx] = T.if_then_else(
                                    s_idx <= q_offset + t_idx, acc[t, s], -T.infinity(accum)
                                )
                            else:
                                Score[bz, t_idx, s_idx] = acc[t, s]

            if causal and write_future_neg_inf:
                is_future = T.if_then_else(is_active == 0, 1, 0)
                for _f in T.serial(is_future):
                    for t, s in T.Parallel(BT, BS):
                        t_idx = tx * BT + t
                        s_idx = sb * BS + s
                        if (t_idx < Q) & (s_idx < KV):
                            Score[bz, t_idx, s_idx] = -T.infinity(accum)

    return dsa_indexer


def make_topk_indices_prim_func(
    *,
    batch: int,
    seq_len: int,
    index_topk: int,
    causal: bool,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build a native ``O(KV)``-per-row radix-select top-k indices ``@T.prim_func``.

    Supports both prefill (``Q == KV``) and decode (``Q <= KV``, where query
    ``tq`` sits at absolute position ``self_pos = (KV - Q) + tq``). Directly
    emits compact ascending, duplicate-free selected KV indices
    ``OutIds (B, Q, K_eff)`` and per-row valid counts ``ValidCount (B, Q)``,
    matching the XLA reference bit-for-bit including lowest-index tie-breaking
    and forced self-attention.

    Returns:
        ``@T.prim_func`` with buffers ``(ScoreBits, OutIds, ValidCount)``.
    """
    B = int(batch)
    Q = int(seq_len)
    KV = int(seq_len if kv_len is None else kv_len)
    q_offset = KV - Q
    KTOP = max(0, min(int(index_topk), KV))
    K_EFF = 1 if KTOP == 0 else min(KTOP + 1, KV)
    BT = 128
    assert int(threads) == BT, f"make_topk_indices_prim_func requires threads==128, got {threads}"

    if KTOP == 0:

        @T.prim_func
        def topk_indices_self_only(
            ScoreBits: T.Tensor((B, Q, KV), "int32"),
            OutIds: T.Tensor((B, Q, K_EFF), "int32"),
            ValidCount: T.Tensor((B, Q), "int32"),
        ):
            with T.Kernel(Q, B, threads=threads) as (tq, bz):
                tid = T.get_thread_binding(0)
                _sb_ref = T.alloc_fragment((1,), "int32")
                _sb_ref[0] = ScoreBits[bz, tq, 0]
                if tid == 0:
                    OutIds[bz, tq, 0] = q_offset + tq
                    ValidCount[bz, tq] = 1

        return topk_indices_self_only

    cache_row_in_smem = KV <= 4096
    KV_PAD = ((KV + 255) // 256) * 256

    if cache_row_in_smem:

        @T.prim_func
        def topk_indices_smem(
            ScoreBits: T.Tensor((B, Q, KV), "int32"),
            OutIds: T.Tensor((B, Q, K_EFF), "int32"),
            ValidCount: T.Tensor((B, Q), "int32"),
        ):
            with T.Kernel(Q, B, threads=threads) as (tq, bz):
                tid = T.get_thread_binding(0)

                keys_all_sh = T.alloc_shared((KV_PAD,), "int32")
                gt_sh = T.alloc_shared((BT,), "int32")
                eq_sh = T.alloc_shared((BT,), "int32")
                sel_sh = T.alloc_shared((BT,), "int32")
                scan_a = T.alloc_shared((BT,), "int32")
                scan_b = T.alloc_shared((BT,), "int32")

                partial_sh = T.alloc_shared((16, 8), "int32")
                bin_counts_sh = T.alloc_shared((16,), "int32")

                prefix_sh = T.alloc_shared((1,), "int32")
                rem_k_sh = T.alloc_shared((1,), "int32")
                found_sh = T.alloc_shared((1,), "int32")
                ties_seen_sh = T.alloc_shared((1,), "int32")
                out_written_sh = T.alloc_shared((1,), "int32")

                cnt_reg = T.alloc_var("int32")
                pref_reg = T.alloc_var("int32")
                rem_k_reg = T.alloc_var("int32")

                max_pos = 0x7FFFFFFF
                exp_inf = 0x7F800000
                min_key = -0x7FFFFFFF
                bin_id = tid // 8
                lane = tid - bin_id * 8

                self_pos = q_offset + tq
                if causal:
                    active_len = self_pos + 1
                else:
                    active_len = KV
                active_tiles = T.ceildiv(active_len, BT)

                is_small_v = T.alloc_var("int32")
                is_large_v = T.alloc_var("int32")
                need_ties_v = T.alloc_var("int32")
                skip_ties_v = T.alloc_var("int32")
                has_sel_v = T.alloc_var("int32")
                is_small_v = T.if_then_else(active_len <= KTOP, 1, 0)
                is_large_v = T.if_then_else(active_len > KTOP, 1, 0)

                for _sm in T.serial(is_small_v):
                    if tid == 0:
                        ValidCount[bz, tq] = active_len
                    for p_tile in T.serial(T.ceildiv(K_EFF, BT)):
                        slot = p_tile * BT + tid
                        if slot < K_EFF:
                            OutIds[bz, tq, slot] = T.if_then_else(slot < active_len, slot, -1)

                for _lg in T.serial(is_large_v):
                    # Single coalesced HBM/L2 load + IEEE-to-key transform into SMEM
                    for tile in T.serial(active_tiles):
                        sk = tile * BT + tid
                        if sk < active_len:
                            u = ScoreBits[bz, tq, sk]
                            mag = u & max_pos
                            is_nan = mag > exp_inf
                            keys_all_sh[sk] = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                    T.sync_threads()

                    # Pass 0: sign + top 3 bits (zero barriers inside tile loop)
                    cnt_reg = 0
                    for tile in T.serial(active_tiles):
                        base = tile * BT + lane * 16
                        for s in T.serial(16):
                            sk = base + s
                            if sk < active_len:
                                nib = ((keys_all_sh[sk] >> 28) + 8) & 15
                                if nib == bin_id:
                                    cnt_reg = cnt_reg + 1
                    partial_sh[bin_id, lane] = cnt_reg
                    T.sync_threads()

                    if tid < 16:
                        bin_counts_sh[tid] = (
                            partial_sh[tid, 0]
                            + partial_sh[tid, 1]
                            + partial_sh[tid, 2]
                            + partial_sh[tid, 3]
                            + partial_sh[tid, 4]
                            + partial_sh[tid, 5]
                            + partial_sh[tid, 6]
                            + partial_sh[tid, 7]
                        )
                    T.sync_threads()

                    if tid == 0:
                        rem_k_sh[0] = KTOP
                        found_sh[0] = 0
                        prefix_sh[0] = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_sh[0] == 0:
                                cnt = bin_counts_sh[b_idx]
                                if cnt >= rem_k_sh[0]:
                                    prefix_sh[0] = b_idx - 8
                                    found_sh[0] = 1
                                else:
                                    rem_k_sh[0] = rem_k_sh[0] - cnt
                    T.sync_threads()

                    # Passes 1..7: nibbles 6 down to 0 (zero barriers inside tile loop)
                    for p in T.serial(7):
                        shift_i = 24 - 4 * p
                        prev_shift_i = 28 - 4 * p
                        pref_reg = prefix_sh[0]
                        cnt_reg = 0
                        for tile in T.serial(active_tiles):
                            base = tile * BT + lane * 16
                            for s in T.serial(16):
                                sk = base + s
                                if sk < active_len:
                                    key = keys_all_sh[sk]
                                    if ((key >> prev_shift_i) == pref_reg) & (((key >> shift_i) & 15) == bin_id):
                                        cnt_reg = cnt_reg + 1
                        partial_sh[bin_id, lane] = cnt_reg
                        T.sync_threads()

                        if tid < 16:
                            bin_counts_sh[tid] = (
                                partial_sh[tid, 0]
                                + partial_sh[tid, 1]
                                + partial_sh[tid, 2]
                                + partial_sh[tid, 3]
                                + partial_sh[tid, 4]
                                + partial_sh[tid, 5]
                                + partial_sh[tid, 6]
                                + partial_sh[tid, 7]
                            )
                        T.sync_threads()

                        if tid == 0:
                            found_sh[0] = 0
                            for rb in T.serial(16):
                                b_idx = 15 - rb
                                if found_sh[0] == 0:
                                    cnt = bin_counts_sh[b_idx]
                                    if cnt >= rem_k_sh[0]:
                                        prefix_sh[0] = T.Cast(
                                            "int32",
                                            (T.Cast("uint32", prefix_sh[0]) << T.Cast("uint32", 4))
                                            | T.Cast("uint32", b_idx),
                                        )
                                        found_sh[0] = 1
                                    else:
                                        rem_k_sh[0] = rem_k_sh[0] - cnt
                        T.sync_threads()

                    # Ascending emit & compaction pass with exact lowest-index tie-breaking
                    # and deduplicated forced self-attend (sk == self_pos)
                    if tid == 0:
                        ties_seen_sh[0] = 0
                        out_written_sh[0] = 0
                    T.sync_threads()

                    pref_reg = prefix_sh[0]
                    rem_k_reg = rem_k_sh[0]

                    for tile in T.serial(active_tiles):
                        sk = tile * BT + tid
                        in_a = sk < active_len
                        key = T.if_then_else(in_a, keys_all_sh[T.min(sk, KV_PAD - 1)], 0)
                        gt_sh[tid] = T.if_then_else(in_a & (key > pref_reg), 1, 0)
                        eq_sh[tid] = T.if_then_else(in_a & (key == pref_reg), 1, 0)
                        T.sync_threads()

                        need_ties_v = T.if_then_else(ties_seen_sh[0] < rem_k_reg, 1, 0)
                        skip_ties_v = T.if_then_else(ties_seen_sh[0] >= rem_k_reg, 1, 0)
                        for _nt in T.serial(need_ties_v):
                            scan_a[tid] = eq_sh[tid]
                            T.sync_threads()
                            scan_b[tid] = T.if_then_else(tid >= 1, scan_a[tid] + scan_a[T.max(tid - 1, 0)], scan_a[tid])
                            T.sync_threads()
                            scan_a[tid] = T.if_then_else(tid >= 2, scan_b[tid] + scan_b[T.max(tid - 2, 0)], scan_b[tid])
                            T.sync_threads()
                            scan_b[tid] = T.if_then_else(tid >= 4, scan_a[tid] + scan_a[T.max(tid - 4, 0)], scan_a[tid])
                            T.sync_threads()
                            scan_a[tid] = T.if_then_else(tid >= 8, scan_b[tid] + scan_b[T.max(tid - 8, 0)], scan_b[tid])
                            T.sync_threads()
                            scan_b[tid] = T.if_then_else(
                                tid >= 16, scan_a[tid] + scan_a[T.max(tid - 16, 0)], scan_a[tid]
                            )
                            T.sync_threads()
                            scan_a[tid] = T.if_then_else(
                                tid >= 32, scan_b[tid] + scan_b[T.max(tid - 32, 0)], scan_b[tid]
                            )
                            T.sync_threads()
                            scan_b[tid] = T.if_then_else(
                                tid >= 64, scan_a[tid] + scan_a[T.max(tid - 64, 0)], scan_a[tid]
                            )
                            T.sync_threads()

                            keep_eq = (eq_sh[tid] != 0) & ((ties_seen_sh[0] + scan_b[tid]) <= rem_k_reg)
                            sel_sh[tid] = T.if_then_else((gt_sh[tid] != 0) | keep_eq | (in_a & (sk == self_pos)), 1, 0)
                            T.sync_threads()
                            if tid == 0:
                                ties_seen_sh[0] = ties_seen_sh[0] + scan_b[BT - 1]
                            T.sync_threads()

                        for _st in T.serial(skip_ties_v):
                            sel_sh[tid] = T.if_then_else((gt_sh[tid] != 0) | (in_a & (sk == self_pos)), 1, 0)
                            T.sync_threads()

                        scan_a[tid] = sel_sh[tid]
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 1, scan_a[tid] + scan_a[T.max(tid - 1, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 2, scan_b[tid] + scan_b[T.max(tid - 2, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 4, scan_a[tid] + scan_a[T.max(tid - 4, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 8, scan_b[tid] + scan_b[T.max(tid - 8, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 16, scan_a[tid] + scan_a[T.max(tid - 16, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 32, scan_b[tid] + scan_b[T.max(tid - 32, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 64, scan_a[tid] + scan_a[T.max(tid - 64, 0)], scan_a[tid])
                        T.sync_threads()

                        has_sel_v = T.if_then_else(scan_b[BT - 1] > 0, 1, 0)
                        for _hs in T.serial(has_sel_v):
                            if sel_sh[tid] != 0:
                                slot = out_written_sh[0] + scan_b[tid] - 1
                                if slot < K_EFF:
                                    OutIds[bz, tq, slot] = sk
                            T.sync_threads()
                            if tid == 0:
                                out_written_sh[0] = out_written_sh[0] + scan_b[BT - 1]
                            T.sync_threads()

                    T.sync_threads()
                    if tid == 0:
                        ValidCount[bz, tq] = T.min(out_written_sh[0], K_EFF)
                    for p_tile in T.serial(T.ceildiv(K_EFF, BT)):
                        slot = p_tile * BT + tid
                        if (slot >= out_written_sh[0]) & (slot < K_EFF):
                            OutIds[bz, tq, slot] = -1

        return topk_indices_smem

    @T.prim_func
    def topk_indices_stream(
        ScoreBits: T.Tensor((B, Q, KV), "int32"),
        OutIds: T.Tensor((B, Q, K_EFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
    ):
        with T.Kernel(Q, B, threads=threads) as (tq, bz):
            tid = T.get_thread_binding(0)

            keys_sh = T.alloc_shared((BT,), "int32")
            valid_sh = T.alloc_shared((BT,), "int32")
            gt_sh = T.alloc_shared((BT,), "int32")
            eq_sh = T.alloc_shared((BT,), "int32")
            sel_sh = T.alloc_shared((BT,), "int32")
            scan_a = T.alloc_shared((BT,), "int32")
            scan_b = T.alloc_shared((BT,), "int32")

            partial_sh = T.alloc_shared((16, 8), "int32")
            bin_counts_sh = T.alloc_shared((16,), "int32")

            prefix_sh = T.alloc_shared((1,), "int32")
            rem_k_sh = T.alloc_shared((1,), "int32")
            found_sh = T.alloc_shared((1,), "int32")
            ties_seen_sh = T.alloc_shared((1,), "int32")
            out_written_sh = T.alloc_shared((1,), "int32")

            pref_reg = T.alloc_var("int32")
            rem_k_reg = T.alloc_var("int32")

            max_pos = 0x7FFFFFFF
            exp_inf = 0x7F800000
            min_key = -0x7FFFFFFF
            bin_id = tid // 8
            lane = tid - bin_id * 8

            self_pos = q_offset + tq
            if causal:
                active_len = self_pos + 1
            else:
                active_len = KV
            active_tiles = T.ceildiv(active_len, BT)

            is_small_v = T.alloc_var("int32")
            is_large_v = T.alloc_var("int32")
            need_ties_v = T.alloc_var("int32")
            skip_ties_v = T.alloc_var("int32")
            has_sel_v = T.alloc_var("int32")
            is_small_v = T.if_then_else(active_len <= KTOP, 1, 0)
            is_large_v = T.if_then_else(active_len > KTOP, 1, 0)

            for _sm in T.serial(is_small_v):
                if tid == 0:
                    ValidCount[bz, tq] = active_len
                for p_tile in T.serial(T.ceildiv(K_EFF, BT)):
                    slot = p_tile * BT + tid
                    if slot < K_EFF:
                        OutIds[bz, tq, slot] = T.if_then_else(slot < active_len, slot, -1)

            for _lg in T.serial(is_large_v):
                # Pass 0
                partial_sh[bin_id, lane] = 0
                T.sync_threads()
                for tile in T.serial(active_tiles):
                    sk = tile * BT + tid
                    in_a = sk < active_len
                    u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, KV - 1)], 0)
                    mag = u & max_pos
                    is_nan = mag > exp_inf
                    key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                    keys_sh[tid] = key
                    valid_sh[tid] = T.if_then_else(in_a, 1, 0)
                    T.sync_threads()
                    for s in T.serial(16):
                        jj = lane * 16 + s
                        nib = ((keys_sh[jj] >> 28) + 8) & 15
                        partial_sh[bin_id, lane] = partial_sh[bin_id, lane] + T.if_then_else(
                            (valid_sh[jj] != 0) & (nib == bin_id), 1, 0
                        )
                    T.sync_threads()

                if tid < 16:
                    bin_counts_sh[tid] = (
                        partial_sh[tid, 0]
                        + partial_sh[tid, 1]
                        + partial_sh[tid, 2]
                        + partial_sh[tid, 3]
                        + partial_sh[tid, 4]
                        + partial_sh[tid, 5]
                        + partial_sh[tid, 6]
                        + partial_sh[tid, 7]
                    )
                T.sync_threads()

                if tid == 0:
                    rem_k_sh[0] = KTOP
                    found_sh[0] = 0
                    prefix_sh[0] = 0
                    for rb in T.serial(16):
                        b_idx = 15 - rb
                        if found_sh[0] == 0:
                            cnt = bin_counts_sh[b_idx]
                            if cnt >= rem_k_sh[0]:
                                prefix_sh[0] = b_idx - 8
                                found_sh[0] = 1
                            else:
                                rem_k_sh[0] = rem_k_sh[0] - cnt
                T.sync_threads()

                # Passes 1..7
                for p in T.serial(7):
                    shift_i = 24 - 4 * p
                    prev_shift_i = 28 - 4 * p
                    pref_reg = prefix_sh[0]
                    partial_sh[bin_id, lane] = 0
                    T.sync_threads()
                    for tile in T.serial(active_tiles):
                        sk = tile * BT + tid
                        in_a = sk < active_len
                        u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, KV - 1)], 0)
                        mag = u & max_pos
                        is_nan = mag > exp_inf
                        key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                        match = in_a & ((key >> prev_shift_i) == pref_reg)
                        keys_sh[tid] = key
                        valid_sh[tid] = T.if_then_else(match, 1, 0)
                        T.sync_threads()
                        for s in T.serial(16):
                            jj = lane * 16 + s
                            nib = (keys_sh[jj] >> shift_i) & 15
                            partial_sh[bin_id, lane] = partial_sh[bin_id, lane] + T.if_then_else(
                                (valid_sh[jj] != 0) & (nib == bin_id), 1, 0
                            )
                        T.sync_threads()

                    if tid < 16:
                        bin_counts_sh[tid] = (
                            partial_sh[tid, 0]
                            + partial_sh[tid, 1]
                            + partial_sh[tid, 2]
                            + partial_sh[tid, 3]
                            + partial_sh[tid, 4]
                            + partial_sh[tid, 5]
                            + partial_sh[tid, 6]
                            + partial_sh[tid, 7]
                        )
                    T.sync_threads()

                    if tid == 0:
                        found_sh[0] = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_sh[0] == 0:
                                cnt = bin_counts_sh[b_idx]
                                if cnt >= rem_k_sh[0]:
                                    prefix_sh[0] = T.Cast(
                                        "int32",
                                        (T.Cast("uint32", prefix_sh[0]) << T.Cast("uint32", 4))
                                        | T.Cast("uint32", b_idx),
                                    )
                                    found_sh[0] = 1
                                else:
                                    rem_k_sh[0] = rem_k_sh[0] - cnt
                    T.sync_threads()

                # Ascending emit & compaction pass
                if tid == 0:
                    ties_seen_sh[0] = 0
                    out_written_sh[0] = 0
                T.sync_threads()

                pref_reg = prefix_sh[0]
                rem_k_reg = rem_k_sh[0]

                for tile in T.serial(active_tiles):
                    sk = tile * BT + tid
                    in_a = sk < active_len
                    u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, KV - 1)], 0)
                    mag = u & max_pos
                    is_nan = mag > exp_inf
                    key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                    gt_sh[tid] = T.if_then_else(in_a & (key > pref_reg), 1, 0)
                    eq_sh[tid] = T.if_then_else(in_a & (key == pref_reg), 1, 0)
                    T.sync_threads()

                    need_ties_v = T.if_then_else(ties_seen_sh[0] < rem_k_reg, 1, 0)
                    skip_ties_v = T.if_then_else(ties_seen_sh[0] >= rem_k_reg, 1, 0)
                    for _nt in T.serial(need_ties_v):
                        scan_a[tid] = eq_sh[tid]
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 1, scan_a[tid] + scan_a[T.max(tid - 1, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 2, scan_b[tid] + scan_b[T.max(tid - 2, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 4, scan_a[tid] + scan_a[T.max(tid - 4, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 8, scan_b[tid] + scan_b[T.max(tid - 8, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 16, scan_a[tid] + scan_a[T.max(tid - 16, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 32, scan_b[tid] + scan_b[T.max(tid - 32, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 64, scan_a[tid] + scan_a[T.max(tid - 64, 0)], scan_a[tid])
                        T.sync_threads()

                        keep_eq = (eq_sh[tid] != 0) & ((ties_seen_sh[0] + scan_b[tid]) <= rem_k_reg)
                        sel_sh[tid] = T.if_then_else((gt_sh[tid] != 0) | keep_eq | (in_a & (sk == self_pos)), 1, 0)
                        T.sync_threads()
                        if tid == 0:
                            ties_seen_sh[0] = ties_seen_sh[0] + scan_b[BT - 1]
                        T.sync_threads()

                    for _st in T.serial(skip_ties_v):
                        sel_sh[tid] = T.if_then_else((gt_sh[tid] != 0) | (in_a & (sk == self_pos)), 1, 0)
                        T.sync_threads()

                    scan_a[tid] = sel_sh[tid]
                    T.sync_threads()
                    scan_b[tid] = T.if_then_else(tid >= 1, scan_a[tid] + scan_a[T.max(tid - 1, 0)], scan_a[tid])
                    T.sync_threads()
                    scan_a[tid] = T.if_then_else(tid >= 2, scan_b[tid] + scan_b[T.max(tid - 2, 0)], scan_b[tid])
                    T.sync_threads()
                    scan_b[tid] = T.if_then_else(tid >= 4, scan_a[tid] + scan_a[T.max(tid - 4, 0)], scan_a[tid])
                    T.sync_threads()
                    scan_a[tid] = T.if_then_else(tid >= 8, scan_b[tid] + scan_b[T.max(tid - 8, 0)], scan_b[tid])
                    T.sync_threads()
                    scan_b[tid] = T.if_then_else(tid >= 16, scan_a[tid] + scan_a[T.max(tid - 16, 0)], scan_a[tid])
                    T.sync_threads()
                    scan_a[tid] = T.if_then_else(tid >= 32, scan_b[tid] + scan_b[T.max(tid - 32, 0)], scan_b[tid])
                    T.sync_threads()
                    scan_b[tid] = T.if_then_else(tid >= 64, scan_a[tid] + scan_a[T.max(tid - 64, 0)], scan_a[tid])
                    T.sync_threads()

                    has_sel_v = T.if_then_else(scan_b[BT - 1] > 0, 1, 0)
                    for _hs in T.serial(has_sel_v):
                        if sel_sh[tid] != 0:
                            slot = out_written_sh[0] + scan_b[tid] - 1
                            if slot < K_EFF:
                                OutIds[bz, tq, slot] = sk
                        T.sync_threads()
                        if tid == 0:
                            out_written_sh[0] = out_written_sh[0] + scan_b[BT - 1]
                        T.sync_threads()

                T.sync_threads()
                if tid == 0:
                    ValidCount[bz, tq] = T.min(out_written_sh[0], K_EFF)
                for p_tile in T.serial(T.ceildiv(K_EFF, BT)):
                    slot = p_tile * BT + tid
                    if (slot >= out_written_sh[0]) & (slot < K_EFF):
                        OutIds[bz, tq, slot] = -1

    return topk_indices_stream


def make_matmul_prim_func(
    *,
    m: int,
    k: int,
    n: int,
    block_m: int,
    block_n: int,
    block_k: int,
    dtype,
    out_dtype,
    threads: int = 128,
    num_stages: int = 3,
    transpose_a: bool = False,
    transpose_b: bool = False,
):
    """Build a Blackwell SM100 pipelined ``(M, K) @ (K, N) -> (M, N)`` GEMM.

    Supports ``T.use_swizzle(10)``, multi-stage ``T.Pipelined`` execution, and
    native ``transpose_a`` / ``transpose_b`` so backward contractions run
    without materializing separate XLA transpose kernels.

    Returns:
        ``@T.prim_func`` with buffers ``(A, B, C)``.
    """
    ts = _dtype_str(dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"
    M, K, N = int(m), int(k), int(n)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    ta = bool(transpose_a)
    tb = bool(transpose_b)
    a_shape = (K, M) if ta else (M, K)
    b_shape = (N, K) if tb else (K, N)
    k_ragged = (K % BK) != 0
    mn_aligned = ((M % BM) == 0) and ((N % BN) == 0)

    if k_ragged:
        BK_R = 16
        a_elems = BM * BK_R
        b_elems = BK_R * BN
        a_steps = (a_elems + threads - 1) // threads
        b_steps = (b_elems + threads - 1) // threads

        @T.prim_func
        def matmul_ragged(
            A: T.Tensor(a_shape, ts),
            B: T.Tensor(b_shape, ts),
            C: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (nx, mx):
                tid = T.get_thread_binding(0)
                A_sh = T.alloc_shared((BM, BK_R), accum)
                B_sh = T.alloc_shared((BK_R, BN), accum)
                C_loc = T.alloc_fragment((BM, BN), accum)
                T.clear(C_loc)
                for kb in T.serial(T.ceildiv(K, BK_R)):
                    k0 = kb * BK_R
                    for s in T.serial(a_steps):
                        idx = s * threads + tid
                        if idx < a_elems:
                            r = idx // BK_R
                            c = idx - r * BK_R
                            gm = mx * BM + r
                            gk = k0 + c
                            if ta:
                                A_sh[r, c] = T.if_then_else(
                                    (gm < M) & (gk < K),
                                    T.Cast(accum, A[T.min(gk, K - 1), T.min(gm, M - 1)]),
                                    0.0,
                                )
                            else:
                                A_sh[r, c] = T.if_then_else(
                                    (gm < M) & (gk < K),
                                    T.Cast(accum, A[T.min(gm, M - 1), T.min(gk, K - 1)]),
                                    0.0,
                                )
                    for s in T.serial(b_steps):
                        idx = s * threads + tid
                        if idx < b_elems:
                            r = idx // BN
                            c = idx - r * BN
                            gk = k0 + r
                            gn = nx * BN + c
                            if tb:
                                B_sh[r, c] = T.if_then_else(
                                    (gk < K) & (gn < N),
                                    T.Cast(accum, B[T.min(gn, N - 1), T.min(gk, K - 1)]),
                                    0.0,
                                )
                            else:
                                B_sh[r, c] = T.if_then_else(
                                    (gk < K) & (gn < N),
                                    T.Cast(accum, B[T.min(gk, K - 1), T.min(gn, N - 1)]),
                                    0.0,
                                )
                    T.sync_threads()
                    for kk in T.serial(BK_R):
                        for i, j in T.Parallel(BM, BN):
                            C_loc[i, j] = C_loc[i, j] + A_sh[i, kk] * B_sh[kk, j]
                    T.sync_threads()
                for i, j in T.Parallel(BM, BN):
                    gm = mx * BM + i
                    gn = nx * BN + j
                    if (gm < M) & (gn < N):
                        C[gm, gn] = T.Cast(out_ts, C_loc[i, j])

        return matmul_ragged

    a_sh_shape = (BK, BM) if ta else (BM, BK)
    b_sh_shape = (BN, BK) if tb else (BK, BN)
    k_tiles = K // BK
    stages = max(1, min(int(num_stages), k_tiles))
    eb = _elem_bytes(ts)
    use_tma_pipe = (
        (k_tiles >= 2)
        and (stages >= 2)
        and (int(threads) >= 128)
        and _can_swizzle(a_sh_shape[0], a_sh_shape[1], ts)
        and _can_swizzle(b_sh_shape[0], b_sh_shape[1], ts)
        and ((a_shape[1] * eb) % 16 == 0)
        and ((b_shape[1] * eb) % 16 == 0)
    )

    if not use_tma_pipe:
        m_aligned = (M % BM) == 0
        n_aligned = (N % BN) == 0

        @T.prim_func
        def matmul_serial(
            A: T.Tensor(a_shape, ts),
            B: T.Tensor(b_shape, ts),
            C: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (nx, mx):
                tid = T.get_thread_binding(0)
                A_sh = T.alloc_shared(a_sh_shape, ts)
                B_sh = T.alloc_shared(b_sh_shape, ts)
                C_loc = T.alloc_fragment((BM, BN), accum)
                T.clear(C_loc)
                for kk in T.serial(k_tiles):
                    k0 = kk * BK
                    if ta:
                        if m_aligned:
                            for r, c in T.Parallel(BK, BM):
                                A_sh[r, c] = A[k0 + r, mx * BM + c]
                        else:
                            for idx in T.serial(T.ceildiv(BK * BM, threads)):
                                flat = idx * threads + tid
                                if flat < BK * BM:
                                    r = flat // BM
                                    c = flat - r * BM
                                    gm = mx * BM + c
                                    if gm < M:
                                        A_sh[r, c] = A[k0 + r, gm]
                                    else:
                                        A_sh[r, c] = T.Cast(ts, 0.0)
                    else:
                        if m_aligned:
                            for r, c in T.Parallel(BM, BK):
                                A_sh[r, c] = A[mx * BM + r, k0 + c]
                        else:
                            for idx in T.serial(T.ceildiv(BM * BK, threads)):
                                flat = idx * threads + tid
                                if flat < BM * BK:
                                    r = flat // BK
                                    c = flat - r * BK
                                    gm = mx * BM + r
                                    if gm < M:
                                        A_sh[r, c] = A[gm, k0 + c]
                                    else:
                                        A_sh[r, c] = T.Cast(ts, 0.0)
                    if tb:
                        if n_aligned:
                            for r, c in T.Parallel(BN, BK):
                                B_sh[r, c] = B[nx * BN + r, k0 + c]
                        else:
                            for idx in T.serial(T.ceildiv(BN * BK, threads)):
                                flat = idx * threads + tid
                                if flat < BN * BK:
                                    r = flat // BK
                                    c = flat - r * BK
                                    gn = nx * BN + r
                                    if gn < N:
                                        B_sh[r, c] = B[gn, k0 + c]
                                    else:
                                        B_sh[r, c] = T.Cast(ts, 0.0)
                    else:
                        if n_aligned:
                            for r, c in T.Parallel(BK, BN):
                                B_sh[r, c] = B[k0 + r, nx * BN + c]
                        else:
                            for idx in T.serial(T.ceildiv(BK * BN, threads)):
                                flat = idx * threads + tid
                                if flat < BK * BN:
                                    r = flat // BN
                                    c = flat - r * BN
                                    gn = nx * BN + c
                                    if gn < N:
                                        B_sh[r, c] = B[k0 + r, gn]
                                    else:
                                        B_sh[r, c] = T.Cast(ts, 0.0)
                    T.sync_threads()
                    T.gemm(A_sh, B_sh, C_loc, transpose_A=ta, transpose_B=tb)
                    T.sync_threads()
                for i, j in T.Parallel(BM, BN):
                    gm = mx * BM + i
                    gn = nx * BN + j
                    if (gm < M) & (gn < N):
                        C[gm, gn] = T.Cast(out_ts, C_loc[i, j])

        return matmul_serial

    @T.prim_func
    def matmul(
        A: T.Tensor(a_shape, ts),
        B: T.Tensor(b_shape, ts),
        C: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (nx, mx):
            T.use_swizzle(panel_size=10)
            A_sh = T.alloc_shared(a_sh_shape, ts)
            B_sh = T.alloc_shared(b_sh_shape, ts)
            C_loc = T.alloc_fragment((BM, BN), accum)
            T.clear(C_loc)
            for kk in T.Pipelined(k_tiles, num_stages=stages):
                if ta:
                    T.copy(A[kk * BK : (kk + 1) * BK, mx * BM : (mx + 1) * BM], A_sh)
                else:
                    T.copy(A[mx * BM : (mx + 1) * BM, kk * BK : (kk + 1) * BK], A_sh)
                if tb:
                    T.copy(B[nx * BN : (nx + 1) * BN, kk * BK : (kk + 1) * BK], B_sh)
                else:
                    T.copy(B[kk * BK : (kk + 1) * BK, nx * BN : (nx + 1) * BN], B_sh)
                T.gemm(A_sh, B_sh, C_loc, transpose_A=ta, transpose_B=tb)
            if mn_aligned:
                T.copy(C_loc, C[mx * BM : (mx + 1) * BM, nx * BN : (nx + 1) * BN])
            else:
                for i, j in T.Parallel(BM, BN):
                    gm = mx * BM + i
                    gn = nx * BN + j
                    if (gm < M) & (gn < N):
                        C[gm, gn] = T.Cast(out_ts, C_loc[i, j])

    return matmul


def make_head_proj_prim_func(
    *,
    bs_total: int,
    num_q_heads: int,
    num_kv_heads: int,
    in_dim: int,
    in_stride: int,
    out_dim: int,
    transpose_w: bool,
    block_m: int,
    block_n: int,
    block_k: int,
    dtype,
    out_dtype,
    threads: int = 128,
    num_stages: int = 2,
):
    """Build a batched per-KV-head Tensor-Core projection ``@T.prim_func``.

    Computes for each ``h_kv in 0 .. H_KV - 1`` and ``g in 0 .. G - 1``
    (``h = h_kv * G + g``):

    * ``transpose_w=True`` (``W: (N_out, H_KV, K_dim)``):
      ``Y[bs, h, n] = sum_{k=0}^{K_dim-1} X[bs, h, k] * W[n, h_kv, k]``
      (used for ``Q_abs = Q_nope @ W_kc^T`` and ``dO_abs = dO @ W_vc^T``).
    * ``transpose_w=False`` (``W: (K_dim, H_KV, N_out)``):
      ``Y[bs, h, n] = sum_{k=0}^{K_dim-1} X[bs, h, k] * W[k, h_kv, n]``
      (used for ``O = O_abs @ W_vc`` and ``dQ_nope = dQ_abs @ W_kc``).

    Supports ``in_stride >= in_dim`` so RoPE Mode-1 queries
    ``(B*S, H_Q, D_nope + D_rope)`` are projected directly with zero slice copy.

    Returns:
        ``@T.prim_func`` with buffers ``(X, W, Y)``.
    """
    ts = _dtype_str(dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"
    BS_TOT = int(bs_total)
    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    M_TOT = BS_TOT * G
    K_DIM = int(in_dim)
    K_STRIDE = int(in_stride)
    N_OUT = int(out_dim)
    tw = bool(transpose_w)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    w_shape = (N_OUT, HKV, K_DIM) if tw else (K_DIM, HKV, N_OUT)
    w_sh_shape = (BN, BK) if tw else (BK, BN)
    k_tiles = (K_DIM + BK - 1) // BK
    stages = max(1, min(int(num_stages), k_tiles))
    g_is_one = G == 1
    m_aligned = (M_TOT % BM) == 0
    k_aligned = (K_DIM % BK) == 0
    n_aligned = (N_OUT % BN) == 0
    use_pipe = (k_tiles >= 2) and (stages >= 2) and (int(threads) >= 128) and m_aligned and k_aligned and n_aligned

    @T.prim_func
    def head_proj(
        X: T.Tensor((BS_TOT, HQ, K_STRIDE), ts),
        W: T.Tensor(w_shape, ts),
        Y: T.Tensor((BS_TOT, HQ, N_OUT), out_ts),
    ):
        with T.Kernel(T.ceildiv(M_TOT, BM), T.ceildiv(N_OUT, BN), HKV, threads=threads) as (mx, nx, h_kv):
            tid = T.get_thread_binding(0)
            X_sh = T.alloc_shared((BM, BK), ts)
            W_sh = T.alloc_shared(w_sh_shape, ts)
            C_loc = T.alloc_fragment((BM, BN), accum)
            T.clear(C_loc)

            if use_pipe:
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    k_base = ko * BK
                    for i, kk in T.Parallel(BM, BK):
                        m_idx = mx * BM + i
                        k_idx = k_base + kk
                        if g_is_one:
                            bs_i = m_idx
                            h_i = h_kv
                        else:
                            bs_i = m_idx // G
                            h_i = h_kv * G + (m_idx - bs_i * G)
                        X_sh[i, kk] = X[bs_i, h_i, k_idx]

                    if tw:
                        for j, kk in T.Parallel(BN, BK):
                            n_idx = nx * BN + j
                            k_idx = k_base + kk
                            W_sh[j, kk] = W[n_idx, h_kv, k_idx]
                    else:
                        for kk, j in T.Parallel(BK, BN):
                            k_idx = k_base + kk
                            n_idx = nx * BN + j
                            W_sh[kk, j] = W[k_idx, h_kv, n_idx]

                    T.gemm(X_sh, W_sh, C_loc, transpose_B=tw)
            else:
                for ko in T.serial(k_tiles):
                    k_base = ko * BK
                    if m_aligned and k_aligned:
                        for i, kk in T.Parallel(BM, BK):
                            m_idx = mx * BM + i
                            k_idx = k_base + kk
                            if g_is_one:
                                bs_i = m_idx
                                h_i = h_kv
                            else:
                                bs_i = m_idx // G
                                h_i = h_kv * G + (m_idx - bs_i * G)
                            X_sh[i, kk] = X[bs_i, h_i, k_idx]
                    else:
                        for idx in T.serial(T.ceildiv(BM * BK, threads)):
                            flat = idx * threads + tid
                            if flat < BM * BK:
                                i = flat // BK
                                kk = flat - i * BK
                                m_idx = mx * BM + i
                                k_idx = k_base + kk
                                if (m_idx < M_TOT) & (k_idx < K_DIM):
                                    if g_is_one:
                                        X_sh[i, kk] = X[m_idx, h_kv, k_idx]
                                    else:
                                        bs_i = m_idx // G
                                        h_i = h_kv * G + (m_idx - bs_i * G)
                                        X_sh[i, kk] = X[bs_i, h_i, k_idx]
                                else:
                                    X_sh[i, kk] = T.Cast(ts, 0.0)

                    if tw:
                        if n_aligned and k_aligned:
                            for j, kk in T.Parallel(BN, BK):
                                W_sh[j, kk] = W[nx * BN + j, h_kv, k_base + kk]
                        else:
                            for idx in T.serial(T.ceildiv(BN * BK, threads)):
                                flat = idx * threads + tid
                                if flat < BN * BK:
                                    j = flat // BK
                                    kk = flat - j * BK
                                    n_idx = nx * BN + j
                                    k_idx = k_base + kk
                                    if (n_idx < N_OUT) & (k_idx < K_DIM):
                                        W_sh[j, kk] = W[n_idx, h_kv, k_idx]
                                    else:
                                        W_sh[j, kk] = T.Cast(ts, 0.0)
                    else:
                        if k_aligned and n_aligned:
                            for kk, j in T.Parallel(BK, BN):
                                W_sh[kk, j] = W[k_base + kk, h_kv, nx * BN + j]
                        else:
                            for idx in T.serial(T.ceildiv(BK * BN, threads)):
                                flat = idx * threads + tid
                                if flat < BK * BN:
                                    kk = flat // BN
                                    j = flat - kk * BN
                                    k_idx = k_base + kk
                                    n_idx = nx * BN + j
                                    if (k_idx < K_DIM) & (n_idx < N_OUT):
                                        W_sh[kk, j] = W[k_idx, h_kv, n_idx]
                                    else:
                                        W_sh[kk, j] = T.Cast(ts, 0.0)

                    T.sync_threads()
                    T.gemm(X_sh, W_sh, C_loc, transpose_B=tw)
                    T.sync_threads()

            for i, j in T.Parallel(BM, BN):
                m_idx = mx * BM + i
                n_idx = nx * BN + j
                if (m_idx < M_TOT) & (n_idx < N_OUT):
                    if g_is_one:
                        Y[m_idx, h_kv, n_idx] = T.Cast(out_ts, C_loc[i, j])
                    else:
                        bs_i = m_idx // G
                        h_i = h_kv * G + (m_idx - bs_i * G)
                        Y[bs_i, h_i, n_idx] = T.Cast(out_ts, C_loc[i, j])

    return head_proj


def make_head_proj_dw_prim_func(
    *,
    bs_total: int,
    num_q_heads: int,
    num_kv_heads: int,
    dim_a: int,
    dim_b: int,
    dim_b_stride: int,
    block_m: int,
    block_n: int,
    block_k: int,
    dtype,
    out_dtype,
    threads: int = 128,
    num_stages: int = 2,
):
    """Build a batched per-KV-head weight-gradient Tensor-Core GEMM.

    Computes ``dW[a, h_kv, b] = sum_{bs, g} A[bs, h_kv*G + g, a] * B[bs, h_kv*G + g, b]``
    for ``dW_kc`` and ``dW_vc`` directly on Tensor Cores via
    ``T.gemm(A_sh, B_sh, C_loc, transpose_A=True)``.

    Returns:
        ``@T.prim_func`` with buffers ``(A, B, dW)``.
    """
    ts = _dtype_str(dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"
    BS_TOT = int(bs_total)
    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    M_TOT = BS_TOT * G
    DA = int(dim_a)
    DB = int(dim_b)
    DB_STRIDE = int(dim_b_stride)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    k_tiles = (M_TOT + BK - 1) // BK
    stages = max(1, min(int(num_stages), k_tiles))
    g_is_one = G == 1
    m_aligned = (M_TOT % BK) == 0
    a_aligned = (DA % BM) == 0
    b_aligned = (DB % BN) == 0
    use_pipe = (k_tiles >= 2) and (stages >= 2) and (int(threads) >= 128) and m_aligned and a_aligned and b_aligned

    @T.prim_func
    def head_proj_dw(
        A: T.Tensor((BS_TOT, HQ, DA), ts),
        B: T.Tensor((BS_TOT, HQ, DB_STRIDE), ts),
        dW: T.Tensor((DA, HKV, DB), out_ts),
    ):
        with T.Kernel(T.ceildiv(DB, BN), T.ceildiv(DA, BM), HKV, threads=threads) as (nx, mx, h_kv):
            tid = T.get_thread_binding(0)
            A_sh = T.alloc_shared((BK, BM), ts)
            B_sh = T.alloc_shared((BK, BN), ts)
            C_loc = T.alloc_fragment((BM, BN), accum)
            T.clear(C_loc)

            if use_pipe:
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    m_base = ko * BK
                    for kk, i in T.Parallel(BK, BM):
                        m_idx = m_base + kk
                        a_idx = mx * BM + i
                        if g_is_one:
                            bs_i = m_idx
                            h_i = h_kv
                        else:
                            bs_i = m_idx // G
                            h_i = h_kv * G + (m_idx - bs_i * G)
                        A_sh[kk, i] = A[bs_i, h_i, a_idx]

                    for kk, j in T.Parallel(BK, BN):
                        m_idx = m_base + kk
                        b_idx = nx * BN + j
                        if g_is_one:
                            bs_i = m_idx
                            h_i = h_kv
                        else:
                            bs_i = m_idx // G
                            h_i = h_kv * G + (m_idx - bs_i * G)
                        B_sh[kk, j] = B[bs_i, h_i, b_idx]

                    T.gemm(A_sh, B_sh, C_loc, transpose_A=True)
            else:
                for ko in T.serial(k_tiles):
                    m_base = ko * BK
                    if m_aligned and a_aligned:
                        for kk, i in T.Parallel(BK, BM):
                            m_idx = m_base + kk
                            a_idx = mx * BM + i
                            if g_is_one:
                                bs_i = m_idx
                                h_i = h_kv
                            else:
                                bs_i = m_idx // G
                                h_i = h_kv * G + (m_idx - bs_i * G)
                            A_sh[kk, i] = A[bs_i, h_i, a_idx]
                    else:
                        for idx in T.serial(T.ceildiv(BK * BM, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BM:
                                kk = flat // BM
                                i = flat - kk * BM
                                m_idx = m_base + kk
                                a_idx = mx * BM + i
                                if (m_idx < M_TOT) & (a_idx < DA):
                                    if g_is_one:
                                        A_sh[kk, i] = A[m_idx, h_kv, a_idx]
                                    else:
                                        bs_i = m_idx // G
                                        h_i = h_kv * G + (m_idx - bs_i * G)
                                        A_sh[kk, i] = A[bs_i, h_i, a_idx]
                                else:
                                    A_sh[kk, i] = T.Cast(ts, 0.0)

                    if m_aligned and b_aligned:
                        for kk, j in T.Parallel(BK, BN):
                            m_idx = m_base + kk
                            b_idx = nx * BN + j
                            if g_is_one:
                                bs_i = m_idx
                                h_i = h_kv
                            else:
                                bs_i = m_idx // G
                                h_i = h_kv * G + (m_idx - bs_i * G)
                            B_sh[kk, j] = B[bs_i, h_i, b_idx]
                    else:
                        for idx in T.serial(T.ceildiv(BK * BN, threads)):
                            flat = idx * threads + tid
                            if flat < BK * BN:
                                kk = flat // BN
                                j = flat - kk * BN
                                m_idx = m_base + kk
                                b_idx = nx * BN + j
                                if (m_idx < M_TOT) & (b_idx < DB):
                                    if g_is_one:
                                        B_sh[kk, j] = B[m_idx, h_kv, b_idx]
                                    else:
                                        bs_i = m_idx // G
                                        h_i = h_kv * G + (m_idx - bs_i * G)
                                        B_sh[kk, j] = B[bs_i, h_i, b_idx]
                                else:
                                    B_sh[kk, j] = T.Cast(ts, 0.0)

                    T.sync_threads()
                    T.gemm(A_sh, B_sh, C_loc, transpose_A=True)
                    T.sync_threads()

            for i, j in T.Parallel(BM, BN):
                a_idx = mx * BM + i
                b_idx = nx * BN + j
                if (a_idx < DA) & (b_idx < DB):
                    dW[a_idx, h_kv, b_idx] = T.Cast(out_ts, C_loc[i, j])

    return head_proj_dw


def make_absorbed_sparse_mla_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    latent_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the ``O(Q * K)`` Tensor-Core Absorbed Sparse MLA Forward ``@T.prim_func``.

    All ``H_Q`` query heads share the single compact latent tensor ``KV (B, KV_LEN, L)``
    (and optional shared ``K_pe (B, KV_LEN, D_rope)``), enabling full ``BH = 64``
    Tensor-Core GEMMs and 100% L2-resident KV reuse even when ``H_Q == H_KV``.
    Uses ``T.use_swizzle(panel_size=16)``, swizzled ``Q*_sh`` and ``K*_sh`` SMEM,
    unpredicated 128-bit vectorized KV gathers, and direct ``K*_sh`` reuse for ``PV``.

    Returns:
        ``@T.prim_func`` with buffers
        ``(Q_abs, KV, SelectedIds, ValidCount, Q_pe, K_pe, O_abs, LSE)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    L = int(latent_dim)
    KEFF = int(k_eff)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    QPE_OFF = int(q_pe_offset) if RMODE == 1 else 0
    QPE_B = B if RMODE != 0 else 1
    QPE_Q = Q if RMODE != 0 else 1
    QPE_H = int(q_pe_heads) if RMODE != 0 else 1
    QPE_D = int(q_pe_stride) if RMODE != 0 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    BH = int(block_h)
    BK = int(block_k)
    num_hg = (HQ + BH - 1) // BH
    swap_grid = Q > 65535
    grid_x = Q if swap_grid else num_hg
    grid_y = num_hg if swap_grid else Q

    L_PAD, n_slices, L0, L1, L2 = _split_dim_3(L, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    heads_aligned = (HQ % BH) == 0
    l_aligned = L == L_PAD
    l_min_slice = L0 if n_slices == 1 else (min(L0, L1) if n_slices == 2 else min(L0, L1, L2))
    use_q_tcopy = heads_aligned and l_aligned and _can_swizzle(BH, l_min_slice, ts)
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)

    swz_q0 = _can_swizzle(BH, L0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle(BH, L1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle(BH, L2, ts)
    swz_k0 = _can_swizzle(BK, L0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle(BK, L1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle(BK, L2, ts)
    swz_qpe = (RMODE != 0) and _can_swizzle(BH, DR_PAD, ts)
    swz_kpe = (RMODE != 0) and _can_swizzle(BK, DR_PAD, ts)
    swz_p = _can_swizzle(BH, BK, ts)

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    idx_buf = max(256, ((BK + 255) // 256) * 256)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BH >= num_warps * 16) and ((BH % (num_warps * 16)) == 0)
    )

    @T.prim_func
    def absorbed_sparse_mla_fwd(
        Q_abs: T.Tensor((B, Q, HQ, L), ts),
        KV: T.Tensor((B, KV_LEN, L), ts),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_H, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        O_abs: T.Tensor((B, Q, HQ, L), ts),
        LSE: T.Tensor((B, Q, HQ), accum),
    ):
        with T.Kernel(grid_x, grid_y, B, threads=threads) as (bx, by, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            if swap_grid:
                qx_raw = bx
                hg = by
            else:
                qx_raw = by
                hg = bx
            if causal:
                qx = Q - 1 - qx_raw
            else:
                qx = qx_raw

            if RMODE == 0:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0, 0]
                _kpe_ref[0] = K_pe[0, 0, 0]

            Q0_sh = T.alloc_shared((BH, L0), ts)
            K0_sh = T.alloc_shared((BK, L0), ts)
            O0_acc = T.alloc_fragment((BH, L0), accum)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, L1), ts)
                K1_sh = T.alloc_shared((BK, L1), ts)
                O1_acc = T.alloc_fragment((BH, L1), accum)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, L2), ts)
                K2_sh = T.alloc_shared((BK, L2), ts)
                O2_acc = T.alloc_fragment((BH, L2), accum)

            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)

            P_sh = T.alloc_shared((BH, BK), ts)
            # Padded to a 1024-byte multiple (256 int32s) for SM100 alignment.
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")
            if not use_full_row:
                alpha_sh = T.alloc_shared((256,), accum)
                inv_l_sh = T.alloc_shared((256,), accum)

            S_frag = T.alloc_fragment((BH, BK), accum)
            m_run = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_run = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            inv_l = T.alloc_fragment((BH,), accum)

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
            if swz_qpe:
                T.annotate_layout({Q_pe_sh: tilelang.layout.make_swizzled_layout(Q_pe_sh)})
            if swz_kpe:
                T.annotate_layout({K_pe_sh: tilelang.layout.make_swizzled_layout(K_pe_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            # Load Q_abs (and optional Q_pe) once per CTA
            if use_q_tcopy:
                if n_slices == 1:
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, :], Q0_sh, disable_tma=True)
                else:
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 0:L0], Q0_sh, disable_tma=True)
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 256 : 256 + L1], Q1_sh, disable_tma=True)
                    if n_slices >= 3:
                        T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 512 : 512 + L2], Q2_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * L0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * L0:
                        i = flat // L0
                        d = flat - i * L0
                        h = hg * BH + i
                        if (h < HQ) & (d < L):
                            Q0_sh[i, d] = Q_abs[bz, qx, h, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for idx in T.serial(T.ceildiv(BH * L1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * L1:
                            i = flat // L1
                            d = flat - i * L1
                            h = hg * BH + i
                            gd = 256 + d
                            if (h < HQ) & (gd < L):
                                Q1_sh[i, d] = Q_abs[bz, qx, h, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for idx in T.serial(T.ceildiv(BH * L2, threads)):
                        flat = idx * threads + tid
                        if flat < BH * L2:
                            i = flat // L2
                            d = flat - i * L2
                            h = hg * BH + i
                            gd = 512 + d
                            if (h < HQ) & (gd < L):
                                Q2_sh[i, d] = Q_abs[bz, qx, h, gd]
                            else:
                                Q2_sh[i, d] = T.Cast(ts, 0.0)

            if RMODE == 1:
                if heads_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, hg * BH + i, QPE_OFF + r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            h = hg * BH + i
                            if (h < HQ) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, h, QPE_OFF + r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)
            elif RMODE == 2:
                if heads_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            h = hg * BH + i
                            if (h < HQ) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)
            T.fill(m_run, neg_inf)
            T.fill(l_run, 0.0)
            T.sync_threads()

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            num_steps = T.ceildiv(n_valid, BK)

            for step in T.serial(num_steps):
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                # Gather KV latent tile (128-bit vectorized unpredicated loads into swizzled SMEM)
                if l_aligned:
                    for j, d in T.Parallel(BK, L0):
                        K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                    if n_slices >= 2:
                        for j, d in T.Parallel(BK, L1):
                            K1_sh[j, d] = KV[bz, KeyRow_sh[j], 256 + d]
                    if n_slices >= 3:
                        for j, d in T.Parallel(BK, L2):
                            K2_sh[j, d] = KV[bz, KeyRow_sh[j], 512 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * L0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * L0:
                            j = flat // L0
                            d = flat - j * L0
                            if (KeyValid_sh[j] != 0) & (d < L):
                                K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BK * L1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L1:
                                j = flat // L1
                                d = flat - j * L1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K1_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BK * L2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L2:
                                j = flat // L2
                                d = flat - j * L2
                                gd = 512 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K2_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K2_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)
                T.sync_threads()

                # NaN-safe invalid-row zeroing on aligned fast paths (skipped in 1 cycle on full tiles)
                if l_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if l_aligned:
                                for idx in T.serial(T.ceildiv(L0, threads)):
                                    d = idx * threads + tid
                                    if d < L0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 2:
                                    for idx in T.serial(T.ceildiv(L1, threads)):
                                        d = idx * threads + tid
                                        if d < L1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 3:
                                    for idx in T.serial(T.ceildiv(L2, threads)):
                                        d = idx * threads + tid
                                        if d < L2:
                                            K2_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                # QK^T on Tensor Cores
                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                # Online log2 softmax
                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(KeyValid_sh[j] != 0, S_frag[i, j] * scale_log2e, neg_inf)
                T.copy(m_run, m_prev)
                T.reduce_max(S_frag, m_run, dim=1, clear=False)
                for i in T.Parallel(BH):
                    shift[i] = T.if_then_else(m_run[i] > neg_thresh, m_run[i], 0.0)
                    alpha[i] = T.if_then_else(m_prev[i] > neg_thresh, T.exp2(m_prev[i] - shift[i]), 0.0)
                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(S_frag[i, j] > neg_thresh, T.exp2(S_frag[i, j] - shift[i]), 0.0)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                for i in T.Parallel(BH):
                    l_run[i] = l_run[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BH, BK):
                    P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                if not use_full_row:
                    for i in T.Parallel(BH):
                        alpha_sh[i] = alpha[i]
                T.sync_threads()

                if use_full_row:
                    for i, d in T.Parallel(BH, L0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BH, L1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BH, L2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha[i]
                else:
                    for i, d in T.Parallel(BH, L0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BH, L1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BH, L2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha_sh[i]

                # PV on Tensor Cores reusing K*_sh directly
                if use_full_row:
                    T.gemm(P_sh, K0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(P_sh, K0_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc)
                T.sync_threads()

            for i in T.Parallel(BH):
                inv_l[i] = T.if_then_else(l_run[i] > 0.0, 1.0 / T.max(l_run[i], 1.0e-30), 0.0)
                if not use_full_row:
                    inv_l_sh[i] = inv_l[i]
                h = hg * BH + i
                if h < HQ:
                    LSE[bz, qx, h] = T.if_then_else(
                        l_run[i] > 0.0,
                        m_run[i] + T.log2(T.max(l_run[i], 1.0e-30)),
                        neg_inf,
                    )
            if not use_full_row:
                T.sync_threads()
            for i, d in T.Parallel(BH, L0):
                h = hg * BH + i
                if (h < HQ) & (d < L):
                    if use_full_row:
                        O_abs[bz, qx, h, d] = T.Cast(ts, O0_acc[i, d] * inv_l[i])
                    else:
                        O_abs[bz, qx, h, d] = T.Cast(ts, O0_acc[i, d] * inv_l_sh[i])
            if n_slices >= 2:
                for i, d in T.Parallel(BH, L1):
                    h = hg * BH + i
                    gd = 256 + d
                    if (h < HQ) & (gd < L):
                        if use_full_row:
                            O_abs[bz, qx, h, gd] = T.Cast(ts, O1_acc[i, d] * inv_l[i])
                        else:
                            O_abs[bz, qx, h, gd] = T.Cast(ts, O1_acc[i, d] * inv_l_sh[i])
            if n_slices >= 3:
                for i, d in T.Parallel(BH, L2):
                    h = hg * BH + i
                    gd = 512 + d
                    if (h < HQ) & (gd < L):
                        if use_full_row:
                            O_abs[bz, qx, h, gd] = T.Cast(ts, O2_acc[i, d] * inv_l[i])
                        else:
                            O_abs[bz, qx, h, gd] = T.Cast(ts, O2_acc[i, d] * inv_l_sh[i])

    return absorbed_sparse_mla_fwd


def make_absorbed_sparse_mla_splitk_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    latent_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    num_splits: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the Blackwell SM100 Split-K grouped-head Absorbed Sparse MLA decode ``@T.prim_func``.

    Grid: ``(num_hg, num_splits, B * Q)`` with ``T.use_swizzle(panel_size=16)`` so
    small-``Q`` decode (`Q = 1..64, topk = 128..2048`) launches 128-1024 active CTAs
    across Blackwell's 148 SMs while reading each gathered ``KV`` + ``K_pe`` entry ONCE
    across all ``BH`` query heads. Emits unnormalized FP32 ``O_partial`` alongside exact
    base-2 ``M_partial`` and ``L_partial`` for :func:`make_sparse_mla_splitk_combine_prim_func`.

    Buffer contract (``out_idx=None``):
        Inputs: ``(Q_abs, KV, SelectedIds, ValidCount, Q_pe, K_pe)``
        Outputs: ``(O_partial, M_partial, L_partial)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    L = int(latent_dim)
    KEFF = int(k_eff)
    SPLITS = int(num_splits)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    QPE_OFF = int(q_pe_offset) if RMODE == 1 else 0
    QPE_B = B if RMODE != 0 else 1
    QPE_Q = Q if RMODE != 0 else 1
    QPE_H = int(q_pe_heads) if RMODE != 0 else 1
    QPE_D = int(q_pe_stride) if RMODE != 0 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    BH = int(block_h)
    BK = int(block_k)
    num_hg = (HQ + BH - 1) // BH

    L_PAD, n_slices, L0, L1, L2 = _split_dim_3(L, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    heads_aligned = (HQ % BH) == 0
    l_aligned = L == L_PAD
    l_min_slice = L0 if n_slices == 1 else (min(L0, L1) if n_slices == 2 else min(L0, L1, L2))
    use_q_tcopy = heads_aligned and l_aligned and _can_swizzle(BH, l_min_slice, ts)
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)

    swz_q0 = _can_swizzle(BH, L0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle(BH, L1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle(BH, L2, ts)
    swz_k0 = _can_swizzle(BK, L0, ts)
    swz_k1 = (n_slices >= 2) and _can_swizzle(BK, L1, ts)
    swz_k2 = (n_slices >= 3) and _can_swizzle(BK, L2, ts)
    swz_qpe = (RMODE != 0) and _can_swizzle(BH, DR_PAD, ts)
    swz_kpe = (RMODE != 0) and _can_swizzle(BK, DR_PAD, ts)
    swz_p = _can_swizzle(BH, BK, ts)

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    idx_buf = max(256, ((BK + 255) // 256) * 256)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BH >= num_warps * 16) and ((BH % (num_warps * 16)) == 0)
    )

    @T.prim_func
    def absorbed_sparse_mla_splitk_fwd(
        Q_abs: T.Tensor((B, Q, HQ, L), ts),
        KV: T.Tensor((B, KV_LEN, L), ts),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_H, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        O_partial: T.Tensor((B, Q, HQ, SPLITS, L), accum),
        M_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
        L_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
    ):
        with T.Kernel(num_hg, SPLITS, B * Q, threads=threads) as (hg, sp, bq):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            bz = bq // Q
            qx = bq - bz * Q

            if RMODE == 0:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0, 0]
                _kpe_ref[0] = K_pe[0, 0, 0]

            Q0_sh = T.alloc_shared((BH, L0), ts)
            K0_sh = T.alloc_shared((BK, L0), ts)
            O0_acc = T.alloc_fragment((BH, L0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, L1), ts)
                K1_sh = T.alloc_shared((BK, L1), ts)
                O1_acc = T.alloc_fragment((BH, L1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, L2), ts)
                K2_sh = T.alloc_shared((BK, L2), ts)
                O2_acc = T.alloc_fragment((BH, L2), accum)
            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)

            P_sh = T.alloc_shared((BH, BK), ts)
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")
            if not use_full_row:
                alpha_sh = T.alloc_shared((256,), accum)

            S_frag = T.alloc_fragment((BH, BK), accum)
            m_run = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_run = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)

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
            if swz_qpe:
                T.annotate_layout({Q_pe_sh: tilelang.layout.make_swizzled_layout(Q_pe_sh)})
            if swz_kpe:
                T.annotate_layout({K_pe_sh: tilelang.layout.make_swizzled_layout(K_pe_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            total_blocks = T.ceildiv(n_valid, BK)
            blocks_per_split = T.ceildiv(total_blocks, SPLITS)
            b_start = sp * blocks_per_split
            b_end = T.min(total_blocks, b_start + blocks_per_split)
            n_steps = T.max(0, b_end - b_start)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(n_steps > 0, 1, 0)

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)
            T.fill(m_run, neg_inf)
            T.fill(l_run, 0.0)

            for _q in T.serial(has_work):
                if use_q_tcopy:
                    if n_slices == 1:
                        T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, :], Q0_sh, disable_tma=True)
                    else:
                        T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 0:L0], Q0_sh, disable_tma=True)
                        T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 256 : 256 + L1], Q1_sh, disable_tma=True)
                        if n_slices >= 3:
                            T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 512 : 512 + L2], Q2_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BH * L0, threads)):
                        flat = idx * threads + tid
                        if flat < BH * L0:
                            i = flat // L0
                            d = flat - i * L0
                            h = hg * BH + i
                            if (h < HQ) & (d < L):
                                Q0_sh[i, d] = Q_abs[bz, qx, h, d]
                            else:
                                Q0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BH * L1, threads)):
                            flat = idx * threads + tid
                            if flat < BH * L1:
                                i = flat // L1
                                d = flat - i * L1
                                h = hg * BH + i
                                gd = 256 + d
                                if (h < HQ) & (gd < L):
                                    Q1_sh[i, d] = Q_abs[bz, qx, h, gd]
                                else:
                                    Q1_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BH * L2, threads)):
                            flat = idx * threads + tid
                            if flat < BH * L2:
                                i = flat // L2
                                d = flat - i * L2
                                h = hg * BH + i
                                gd = 512 + d
                                if (h < HQ) & (gd < L):
                                    Q2_sh[i, d] = Q_abs[bz, qx, h, gd]
                                else:
                                    Q2_sh[i, d] = T.Cast(ts, 0.0)

                if RMODE == 1:
                    if heads_aligned and dr_aligned:
                        for i, r in T.Parallel(BH, DR_PAD):
                            Q_pe_sh[i, r] = Q_pe[bz, qx, hg * BH + i, QPE_OFF + r]
                    else:
                        for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DR_PAD:
                                i = flat // DR_PAD
                                r = flat - i * DR_PAD
                                h = hg * BH + i
                                if (h < HQ) & (r < DR):
                                    Q_pe_sh[i, r] = Q_pe[bz, qx, h, QPE_OFF + r]
                                else:
                                    Q_pe_sh[i, r] = T.Cast(ts, 0.0)
                elif RMODE == 2:
                    if heads_aligned and dr_aligned:
                        for i, r in T.Parallel(BH, DR_PAD):
                            Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                    else:
                        for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DR_PAD:
                                i = flat // DR_PAD
                                r = flat - i * DR_PAD
                                h = hg * BH + i
                                if (h < HQ) & (r < DR):
                                    Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                                else:
                                    Q_pe_sh[i, r] = T.Cast(ts, 0.0)
                T.sync_threads()

            for st in T.serial(n_steps):
                step = b_start + st
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                if l_aligned:
                    for j, d in T.Parallel(BK, L0):
                        K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                    if n_slices >= 2:
                        for j, d in T.Parallel(BK, L1):
                            K1_sh[j, d] = KV[bz, KeyRow_sh[j], 256 + d]
                    if n_slices >= 3:
                        for j, d in T.Parallel(BK, L2):
                            K2_sh[j, d] = KV[bz, KeyRow_sh[j], 512 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * L0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * L0:
                            j = flat // L0
                            d = flat - j * L0
                            if (KeyValid_sh[j] != 0) & (d < L):
                                K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BK * L1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L1:
                                j = flat // L1
                                d = flat - j * L1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K1_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BK * L2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L2:
                                j = flat // L2
                                d = flat - j * L2
                                gd = 512 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K2_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K2_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)
                T.sync_threads()

                if l_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if l_aligned:
                                for idx in T.serial(T.ceildiv(L0, threads)):
                                    d = idx * threads + tid
                                    if d < L0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 2:
                                    for idx in T.serial(T.ceildiv(L1, threads)):
                                        d = idx * threads + tid
                                        if d < L1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 3:
                                    for idx in T.serial(T.ceildiv(L2, threads)):
                                        d = idx * threads + tid
                                        if d < L2:
                                            K2_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_slices >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if n_slices >= 3:
                        T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(KeyValid_sh[j] != 0, S_frag[i, j] * scale_log2e, neg_inf)
                T.copy(m_run, m_prev)
                T.reduce_max(S_frag, m_run, dim=1, clear=False)
                for i in T.Parallel(BH):
                    shift[i] = T.if_then_else(m_run[i] > neg_thresh, m_run[i], 0.0)
                    alpha[i] = T.if_then_else(m_prev[i] > neg_thresh, T.exp2(m_prev[i] - shift[i]), 0.0)
                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(S_frag[i, j] > neg_thresh, T.exp2(S_frag[i, j] - shift[i]), 0.0)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                for i in T.Parallel(BH):
                    l_run[i] = l_run[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BH, BK):
                    P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                if not use_full_row:
                    for i in T.Parallel(BH):
                        alpha_sh[i] = alpha[i]
                T.sync_threads()

                if use_full_row:
                    for i, d in T.Parallel(BH, L0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BH, L1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BH, L2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha[i]
                    T.gemm(P_sh, K0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    for i, d in T.Parallel(BH, L0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                    if n_slices >= 2:
                        for i, d in T.Parallel(BH, L1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                    if n_slices >= 3:
                        for i, d in T.Parallel(BH, L2):
                            O2_acc[i, d] = O2_acc[i, d] * alpha_sh[i]
                    T.gemm(P_sh, K0_sh, O0_acc)
                    if n_slices >= 2:
                        T.gemm(P_sh, K1_sh, O1_acc)
                    if n_slices >= 3:
                        T.gemm(P_sh, K2_sh, O2_acc)
                T.sync_threads()

            # Write exact FP32 split statistics (M_partial, L_partial) and unnormalized O_partial
            for i in T.Parallel(BH):
                h = hg * BH + i
                if h < HQ:
                    M_partial[bz, qx, h, sp] = T.if_then_else(l_run[i] > 0.0, m_run[i], neg_inf)
                    L_partial[bz, qx, h, sp] = l_run[i]
            for _w in T.serial(has_work):
                for i, d in T.Parallel(BH, L0):
                    h = hg * BH + i
                    if (h < HQ) & (d < L):
                        O_partial[bz, qx, h, sp, d] = O0_acc[i, d]
                if n_slices >= 2:
                    for i, d in T.Parallel(BH, L1):
                        h = hg * BH + i
                        gd = 256 + d
                        if (h < HQ) & (gd < L):
                            O_partial[bz, qx, h, sp, gd] = O1_acc[i, d]
                if n_slices >= 3:
                    for i, d in T.Parallel(BH, L2):
                        h = hg * BH + i
                        gd = 512 + d
                        if (h < HQ) & (gd < L):
                            O_partial[bz, qx, h, sp, gd] = O2_acc[i, d]

    return absorbed_sparse_mla_splitk_fwd


def make_absorbed_sparse_mla_bwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    latent_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    q_pe_offset: int,
    q_pe_heads: int,
    q_pe_stride: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the ``O(Q * K)`` Tensor-Core Absorbed Sparse MLA Backward ``@T.prim_func``.

    Uses ``T.use_swizzle(panel_size=16)`` and unpredicated 128-bit vectorized KV gathers
    on aligned latent dims, computing race-free ``dQ_abs`` / ``dQ_pe`` and SMEM-staged
    coalesced fp32 ``T.atomic_add`` for ``dKV`` / ``db_k`` / ``db_q``.

    Buffer contract (``out_idx=None``,
    ``input_output_aliases={9: 1, 10: 3, 11: 4}``):
        Inputs: ``(Q_abs, KV, dO_abs, LSE, Delta, SelectedIds, ValidCount, Q_pe, K_pe, dKV_in, db_k_in, db_q_in)``
        Outputs: ``(dQ_abs, dKV_out, dQ_pe, db_k_out, db_q_out)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    L = int(latent_dim)
    KEFF = int(k_eff)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    QPE_OFF = int(q_pe_offset) if RMODE == 1 else 0
    QPE_B = B if RMODE != 0 else 1
    QPE_Q = Q if RMODE != 0 else 1
    QPE_H = int(q_pe_heads) if RMODE != 0 else 1
    QPE_D = int(q_pe_stride) if RMODE != 0 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    DQPE_B = B if RMODE == 1 else 1
    DQPE_Q = Q if RMODE == 1 else 1
    DQPE_H = HQ if RMODE == 1 else 1
    DQPE_D = DR if RMODE == 1 else 1

    DBK_B = B if RMODE != 0 else 1
    DBK_KV = KV_LEN if RMODE != 0 else 1
    DBK_D = DR if RMODE != 0 else 1

    DBQ_B = B if RMODE == 2 else 1
    DBQ_Q = Q if RMODE == 2 else 1
    DBQ_D = DR if RMODE == 2 else 1

    BH = int(block_h)
    BK = int(block_k)
    num_hg = (HQ + BH - 1) // BH
    swap_grid = Q > 65535
    grid_x = Q if swap_grid else num_hg
    grid_y = num_hg if swap_grid else Q

    L_PAD, n_slices, L0, L1, L2 = _split_dim_3(L, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    heads_aligned = (HQ % BH) == 0
    l_aligned = L == L_PAD
    l_min_slice = L0 if n_slices == 1 else (min(L0, L1) if n_slices == 2 else min(L0, L1, L2))
    use_q_tcopy = heads_aligned and l_aligned and _can_swizzle(BH, l_min_slice, ts)
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)
    reuse_l1_frag = (n_slices >= 2) and (L1 == L0)
    reuse_l2_frag = (n_slices >= 3) and (L2 == L0)
    dkv_sh_cols = max(L0, DR_PAD if RMODE != 0 else L0)
    idx_buf = max(256, ((BK + 255) // 256) * 256)

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def absorbed_sparse_mla_bwd(
        Q_abs: T.Tensor((B, Q, HQ, L), ts),
        KV: T.Tensor((B, KV_LEN, L), ts),
        dO_abs: T.Tensor((B, Q, HQ, L), ts),
        LSE: T.Tensor((B, Q, HQ), accum),
        Delta: T.Tensor((B, Q, HQ), accum),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_H, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        dKV_in: T.Tensor((B, KV_LEN, L), accum),
        db_k_in: T.Tensor((DBK_B, DBK_KV, DBK_D), accum),
        db_q_in: T.Tensor((DBQ_B, DBQ_Q, DBQ_D), accum),
        dQ_abs: T.Tensor((B, Q, HQ, L), ts),
        dKV_out: T.Tensor((B, KV_LEN, L), accum),
        dQ_pe: T.Tensor((DQPE_B, DQPE_Q, DQPE_H, DQPE_D), ts),
        db_k_out: T.Tensor((DBK_B, DBK_KV, DBK_D), accum),
        db_q_out: T.Tensor((DBQ_B, DBQ_Q, DBQ_D), accum),
    ):
        with T.Kernel(grid_x, grid_y, B, threads=threads) as (bx, by, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            if swap_grid:
                qx_raw = bx
                hg = by
            else:
                qx_raw = by
                hg = bx
            if causal:
                qx = Q - 1 - qx_raw
            else:
                qx = qx_raw

            _dkv_in_ref = T.alloc_fragment((1,), accum)
            _dbk_in_ref = T.alloc_fragment((1,), accum)
            _dbq_in_ref = T.alloc_fragment((1,), accum)
            _dkv_in_ref[0] = dKV_in[0, 0, 0]
            _dbk_in_ref[0] = db_k_in[0, 0, 0]
            _dbq_in_ref[0] = db_q_in[0, 0, 0]
            if RMODE == 0:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0, 0]
                _kpe_ref[0] = K_pe[0, 0, 0]
                if (bx == 0) & (by == 0) & (bz == 0) & (tid == 0):
                    dQ_pe[0, 0, 0, 0] = T.Cast(ts, 0.0)
                    db_k_out[0, 0, 0] = 0.0
                    db_q_out[0, 0, 0] = 0.0
            elif RMODE == 1:
                if (bx == 0) & (by == 0) & (bz == 0) & (tid == 0):
                    db_q_out[0, 0, 0] = 0.0
            elif RMODE == 2:
                if (bx == 0) & (by == 0) & (bz == 0) & (tid == 0):
                    dQ_pe[0, 0, 0, 0] = T.Cast(ts, 0.0)

            Q0_sh = T.alloc_shared((BH, L0), ts)
            dO0_sh = T.alloc_shared((BH, L0), ts)
            K0_sh = T.alloc_shared((BK, L0), ts)
            dQ0_acc = T.alloc_fragment((BH, L0), accum)
            dKV0_frag = T.alloc_fragment((BK, L0), accum)

            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, L1), ts)
                dO1_sh = T.alloc_shared((BH, L1), ts)
                K1_sh = T.alloc_shared((BK, L1), ts)
                dQ1_acc = T.alloc_fragment((BH, L1), accum)
                if not reuse_l1_frag:
                    dKV1_frag = T.alloc_fragment((BK, L1), accum)

            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, L2), ts)
                dO2_sh = T.alloc_shared((BH, L2), ts)
                K2_sh = T.alloc_shared((BK, L2), ts)
                dQ2_acc = T.alloc_fragment((BH, L2), accum)
                if not reuse_l2_frag:
                    dKV2_frag = T.alloc_fragment((BK, L2), accum)

            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)
                dQ_pe_acc = T.alloc_fragment((BH, DR_PAD), accum)
                dbk_frag = T.alloc_fragment((BK, DR_PAD), accum)
                if RMODE == 2:
                    dQ_pe_sh = T.alloc_shared((BH, DR_PAD), accum)

            P_sh = T.alloc_shared((BH, BK), ts)
            dS_sh = T.alloc_shared((BH, BK), ts)
            dKV_sh = T.alloc_shared((BK, dkv_sh_cols), accum)
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")

            S_frag = T.alloc_fragment((BH, BK), accum)
            dP_frag = T.alloc_fragment((BH, BK), accum)
            LSE_frag = T.alloc_fragment((BH,), accum)
            Delta_frag = T.alloc_fragment((BH,), accum)
            if RMODE == 2:
                col_sum = T.alloc_var(accum)

            # Load Q_abs, dO_abs, LSE, Delta, and optional Q_pe once per CTA
            if use_q_tcopy:
                if n_slices == 1:
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, :], Q0_sh, disable_tma=True)
                    T.copy(dO_abs[bz, qx, hg * BH : (hg + 1) * BH, :], dO0_sh, disable_tma=True)
                else:
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 0:L0], Q0_sh, disable_tma=True)
                    T.copy(dO_abs[bz, qx, hg * BH : (hg + 1) * BH, 0:L0], dO0_sh, disable_tma=True)
                    T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 256 : 256 + L1], Q1_sh, disable_tma=True)
                    T.copy(dO_abs[bz, qx, hg * BH : (hg + 1) * BH, 256 : 256 + L1], dO1_sh, disable_tma=True)
                    if n_slices >= 3:
                        T.copy(Q_abs[bz, qx, hg * BH : (hg + 1) * BH, 512 : 512 + L2], Q2_sh, disable_tma=True)
                        T.copy(dO_abs[bz, qx, hg * BH : (hg + 1) * BH, 512 : 512 + L2], dO2_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * L0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * L0:
                        i = flat // L0
                        d = flat - i * L0
                        h = hg * BH + i
                        if (h < HQ) & (d < L):
                            Q0_sh[i, d] = Q_abs[bz, qx, h, d]
                            dO0_sh[i, d] = dO_abs[bz, qx, h, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                            dO0_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 2:
                    for idx in T.serial(T.ceildiv(BH * L1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * L1:
                            i = flat // L1
                            d = flat - i * L1
                            h = hg * BH + i
                            gd = 256 + d
                            if (h < HQ) & (gd < L):
                                Q1_sh[i, d] = Q_abs[bz, qx, h, gd]
                                dO1_sh[i, d] = dO_abs[bz, qx, h, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)
                                dO1_sh[i, d] = T.Cast(ts, 0.0)
                if n_slices >= 3:
                    for idx in T.serial(T.ceildiv(BH * L2, threads)):
                        flat = idx * threads + tid
                        if flat < BH * L2:
                            i = flat // L2
                            d = flat - i * L2
                            h = hg * BH + i
                            gd = 512 + d
                            if (h < HQ) & (gd < L):
                                Q2_sh[i, d] = Q_abs[bz, qx, h, gd]
                                dO2_sh[i, d] = dO_abs[bz, qx, h, gd]
                            else:
                                Q2_sh[i, d] = T.Cast(ts, 0.0)
                                dO2_sh[i, d] = T.Cast(ts, 0.0)

            if RMODE == 1:
                if heads_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, hg * BH + i, QPE_OFF + r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            h = hg * BH + i
                            if (h < HQ) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, h, QPE_OFF + r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)
            elif RMODE == 2:
                if heads_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            h = hg * BH + i
                            if (h < HQ) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, 0, r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)

            for i in T.Parallel(BH):
                h = hg * BH + i
                hs = T.min(h, HQ - 1)
                lse_v = LSE[bz, qx, hs]
                LSE_frag[i] = T.if_then_else((h < HQ) & (lse_v > neg_thresh), lse_v, 0.0)
                Delta_frag[i] = T.if_then_else(h < HQ, Delta[bz, qx, hs], 0.0)

            T.fill(dQ0_acc, 0.0)
            if n_slices >= 2:
                T.fill(dQ1_acc, 0.0)
            if n_slices >= 3:
                T.fill(dQ2_acc, 0.0)
            if RMODE != 0:
                T.fill(dQ_pe_acc, 0.0)
            T.sync_threads()

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            num_steps = T.ceildiv(n_valid, BK)

            for step in T.serial(num_steps):
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                # Gather KV (and K_pe) via unpredicated 128-bit vectorized loads when aligned
                if l_aligned:
                    for j, d in T.Parallel(BK, L0):
                        K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                    if n_slices >= 2:
                        for j, d in T.Parallel(BK, L1):
                            K1_sh[j, d] = KV[bz, KeyRow_sh[j], 256 + d]
                    if n_slices >= 3:
                        for j, d in T.Parallel(BK, L2):
                            K2_sh[j, d] = KV[bz, KeyRow_sh[j], 512 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * L0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * L0:
                            j = flat // L0
                            d = flat - j * L0
                            if (KeyValid_sh[j] != 0) & (d < L):
                                K0_sh[j, d] = KV[bz, KeyRow_sh[j], d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(T.ceildiv(BK * L1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L1:
                                j = flat // L1
                                d = flat - j * L1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K1_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(T.ceildiv(BK * L2, threads)):
                            flat = idx * threads + tid
                            if flat < BK * L2:
                                j = flat // L2
                                d = flat - j * L2
                                gd = 512 + d
                                if (KeyValid_sh[j] != 0) & (gd < L):
                                    K2_sh[j, d] = KV[bz, KeyRow_sh[j], gd]
                                else:
                                    K2_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)
                T.sync_threads()

                if l_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if l_aligned:
                                for idx in T.serial(T.ceildiv(L0, threads)):
                                    d = idx * threads + tid
                                    if d < L0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 2:
                                    for idx in T.serial(T.ceildiv(L1, threads)):
                                        d = idx * threads + tid
                                        if d < L1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 3:
                                    for idx in T.serial(T.ceildiv(L2, threads)):
                                        d = idx * threads + tid
                                        if d < L2:
                                            K2_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                # Recompute S and dP on Tensor Cores
                T.clear(S_frag)
                T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                if n_slices >= 2:
                    T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                if n_slices >= 3:
                    T.gemm(Q2_sh, K2_sh, S_frag, transpose_B=True)
                if RMODE != 0:
                    T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                T.clear(dP_frag)
                T.gemm(dO0_sh, K0_sh, dP_frag, transpose_B=True)
                if n_slices >= 2:
                    T.gemm(dO1_sh, K1_sh, dP_frag, transpose_B=True)
                if n_slices >= 3:
                    T.gemm(dO2_sh, K2_sh, dP_frag, transpose_B=True)

                # Compute P and unscaled dS = P * (dP - Delta), masking invalid heads & keys
                for i, j in T.Parallel(BH, BK):
                    h_ok = (hg * BH + i) < HQ
                    k_ok = KeyValid_sh[j] != 0
                    p_val = T.if_then_else(h_ok & k_ok, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                    ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                    P_sh[i, j] = T.Cast(ts, p_val)
                    dS_sh[i, j] = T.Cast(ts, ds_val)
                T.sync_threads()

                # Accumulate dQ_abs (and dQ_pe) in registers (race-free)
                T.gemm(dS_sh, K0_sh, dQ0_acc)
                if n_slices >= 2:
                    T.gemm(dS_sh, K1_sh, dQ1_acc)
                if n_slices >= 3:
                    T.gemm(dS_sh, K2_sh, dQ2_acc)
                if RMODE != 0:
                    T.gemm(dS_sh, K_pe_sh, dQ_pe_acc)

                # Compute dKV = scale * dS^T @ Q_abs + P^T @ dO_abs per slice -> SMEM -> atomic_add
                T.clear(dKV0_frag)
                T.gemm(dS_sh, Q0_sh, dKV0_frag, transpose_A=True)
                for j, d in T.Parallel(BK, L0):
                    dKV0_frag[j, d] = dKV0_frag[j, d] * scale_f
                T.gemm(P_sh, dO0_sh, dKV0_frag, transpose_A=True)
                for j, d in T.Parallel(BK, L0):
                    dKV_sh[j, d] = dKV0_frag[j, d]
                T.sync_threads()
                for idx in T.serial(T.ceildiv(BK * L0, threads)):
                    flat = idx * threads + tid
                    if flat < BK * L0:
                        j = flat // L0
                        d = flat - j * L0
                        if (KeyValid_sh[j] != 0) & (d < L):
                            T.atomic_add(dKV_out[bz, KeyRow_sh[j], d], dKV_sh[j, d])
                T.sync_threads()

                if n_slices >= 2:
                    if reuse_l1_frag:
                        T.clear(dKV0_frag)
                        T.gemm(dS_sh, Q1_sh, dKV0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L1):
                            dKV0_frag[j, d] = dKV0_frag[j, d] * scale_f
                        T.gemm(P_sh, dO1_sh, dKV0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L1):
                            dKV_sh[j, d] = dKV0_frag[j, d]
                    else:
                        T.clear(dKV1_frag)
                        T.gemm(dS_sh, Q1_sh, dKV1_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L1):
                            dKV1_frag[j, d] = dKV1_frag[j, d] * scale_f
                        T.gemm(P_sh, dO1_sh, dKV1_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L1):
                            dKV_sh[j, d] = dKV1_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * L1, threads)):
                        flat = idx * threads + tid
                        if flat < BK * L1:
                            j = flat // L1
                            d = flat - j * L1
                            gd = 256 + d
                            if (KeyValid_sh[j] != 0) & (gd < L):
                                T.atomic_add(dKV_out[bz, KeyRow_sh[j], gd], dKV_sh[j, d])
                    T.sync_threads()

                if n_slices >= 3:
                    if reuse_l2_frag:
                        T.clear(dKV0_frag)
                        T.gemm(dS_sh, Q2_sh, dKV0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L2):
                            dKV0_frag[j, d] = dKV0_frag[j, d] * scale_f
                        T.gemm(P_sh, dO2_sh, dKV0_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L2):
                            dKV_sh[j, d] = dKV0_frag[j, d]
                    else:
                        T.clear(dKV2_frag)
                        T.gemm(dS_sh, Q2_sh, dKV2_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L2):
                            dKV2_frag[j, d] = dKV2_frag[j, d] * scale_f
                        T.gemm(P_sh, dO2_sh, dKV2_frag, transpose_A=True)
                        for j, d in T.Parallel(BK, L2):
                            dKV_sh[j, d] = dKV2_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * L2, threads)):
                        flat = idx * threads + tid
                        if flat < BK * L2:
                            j = flat // L2
                            d = flat - j * L2
                            gd = 512 + d
                            if (KeyValid_sh[j] != 0) & (gd < L):
                                T.atomic_add(dKV_out[bz, KeyRow_sh[j], gd], dKV_sh[j, d])
                    T.sync_threads()

                if RMODE != 0:
                    T.clear(dbk_frag)
                    T.gemm(dS_sh, Q_pe_sh, dbk_frag, transpose_A=True)
                    for j, r in T.Parallel(BK, DR_PAD):
                        dKV_sh[j, r] = dbk_frag[j, r] * scale_f
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * DR, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DR:
                            j = flat // DR
                            r = flat - j * DR
                            if KeyValid_sh[j] != 0:
                                T.atomic_add(db_k_out[bz, KeyRow_sh[j], r], dKV_sh[j, r])
                    T.sync_threads()

            # Epilogue: write dQ_abs (scaled), plus dQ_pe (Mode 1) or db_q (Mode 2)
            for i, d in T.Parallel(BH, L0):
                h = hg * BH + i
                if (h < HQ) & (d < L):
                    dQ_abs[bz, qx, h, d] = T.Cast(ts, dQ0_acc[i, d] * scale_f)
            if n_slices >= 2:
                for i, d in T.Parallel(BH, L1):
                    h = hg * BH + i
                    gd = 256 + d
                    if (h < HQ) & (gd < L):
                        dQ_abs[bz, qx, h, gd] = T.Cast(ts, dQ1_acc[i, d] * scale_f)
            if n_slices >= 3:
                for i, d in T.Parallel(BH, L2):
                    h = hg * BH + i
                    gd = 512 + d
                    if (h < HQ) & (gd < L):
                        dQ_abs[bz, qx, h, gd] = T.Cast(ts, dQ2_acc[i, d] * scale_f)

            if RMODE == 1:
                for i, r in T.Parallel(BH, DR_PAD):
                    h = hg * BH + i
                    if (h < HQ) & (r < DR):
                        dQ_pe[bz, qx, h, r] = T.Cast(ts, dQ_pe_acc[i, r] * scale_f)
            elif RMODE == 2:
                for i, r in T.Parallel(BH, DR_PAD):
                    h = hg * BH + i
                    dQ_pe_sh[i, r] = T.if_then_else((h < HQ) & (r < DR), dQ_pe_acc[i, r] * scale_f, 0.0)
                T.sync_threads()
                for idx in T.serial(T.ceildiv(DR, threads)):
                    r = idx * threads + tid
                    if r < DR:
                        col_sum = 0.0
                        for i in T.serial(BH):
                            col_sum = col_sum + dQ_pe_sh[i, r]
                        T.atomic_add(db_q_out[bz, qx, r], col_sum)

    return absorbed_sparse_mla_bwd


def make_sparse_mla_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    qk_nope_dim: int,
    v_head_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the ``O(Q * K)`` Tensor-Core Decompressed Sparse MLA Forward ``@T.prim_func``.

    Groups ``BH`` query heads sharing the same KV head ``h_kv`` per CTA
    (grid ``(H_KV * ceildiv(G, BH), Q, B)``) with ``T.use_swizzle(panel_size=16)``,
    swizzled ``Q/K/V/P`` SMEM, unpredicated 128-bit vectorized K/V gathers, native
    ``D_v != D_nope``, and all 3 RoPE modes.

    Returns:
        ``@T.prim_func`` with buffers
        ``(Q, K, V, SelectedIds, ValidCount, Q_pe, K_pe, O, LSE)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    DN = int(qk_nope_dim)
    DV = int(v_head_dim)
    KEFF = int(k_eff)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    DQ = (DN + DR) if RMODE == 1 else DN

    QPE_B = B if RMODE == 2 else 1
    QPE_Q = Q if RMODE == 2 else 1
    QPE_D = DR if RMODE == 2 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    BH = int(block_h)
    BK = int(block_k)
    g_tiles = (G + BH - 1) // BH
    h_grid = HKV * g_tiles
    swap_grid = Q > 65535
    grid_x = Q if swap_grid else h_grid
    grid_y = h_grid if swap_grid else Q

    DN_PAD, n_dn, DN0, DN1 = _split_dim_2(DN, ts)
    DV_PAD, n_dv, DV0, DV1 = _split_dim_2(DV, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    g_aligned = (G % BH) == 0
    dn_aligned = DN == DN_PAD
    dv_aligned = DV == DV_PAD
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)
    q_direct_tcopy = g_aligned and dn_aligned and (RMODE != 1)

    swz_q0 = _can_swizzle(BH, DN0, ts)
    swz_q1 = (n_dn >= 2) and _can_swizzle(BH, DN1, ts)
    swz_k0 = _can_swizzle(BK, DN0, ts)
    swz_k1 = (n_dn >= 2) and _can_swizzle(BK, DN1, ts)
    swz_v0 = _can_swizzle(BK, DV0, ts)
    swz_v1 = (n_dv >= 2) and _can_swizzle(BK, DV1, ts)
    swz_qpe = (RMODE != 0) and _can_swizzle(BH, DR_PAD, ts)
    swz_kpe = (RMODE != 0) and _can_swizzle(BK, DR_PAD, ts)
    swz_p = _can_swizzle(BH, BK, ts)

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    idx_buf = max(256, ((BK + 255) // 256) * 256)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BH >= num_warps * 16) and ((BH % (num_warps * 16)) == 0)
    )

    @T.prim_func
    def sparse_mla_fwd(
        Q_in: T.Tensor((B, Q, HQ, DQ), ts),
        K: T.Tensor((B, KV_LEN, HKV, DN), ts),
        V: T.Tensor((B, KV_LEN, HKV, DV), ts),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        O: T.Tensor((B, Q, HQ, DV), ts),
        LSE: T.Tensor((B, Q, HQ), accum),
    ):
        with T.Kernel(grid_x, grid_y, B, threads=threads) as (bx, by, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            if swap_grid:
                qx_raw = bx
                hg_tot = by
            else:
                qx_raw = by
                hg_tot = bx
            if causal:
                qx = Q - 1 - qx_raw
            else:
                qx = qx_raw

            h_kv = hg_tot // g_tiles
            gg = hg_tot - h_kv * g_tiles
            h_base = h_kv * G + gg * BH

            if RMODE != 2:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0]
            if RMODE == 0:
                _kpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref[0] = K_pe[0, 0, 0]

            Q0_sh = T.alloc_shared((BH, DN0), ts)
            K0_sh = T.alloc_shared((BK, DN0), ts)
            if n_dn >= 2:
                Q1_sh = T.alloc_shared((BH, DN1), ts)
                K1_sh = T.alloc_shared((BK, DN1), ts)

            V0_sh = T.alloc_shared((BK, DV0), ts)
            O0_acc = T.alloc_fragment((BH, DV0), accum)
            if n_dv >= 2:
                V1_sh = T.alloc_shared((BK, DV1), ts)
                O1_acc = T.alloc_fragment((BH, DV1), accum)

            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)

            P_sh = T.alloc_shared((BH, BK), ts)
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")
            if not use_full_row:
                alpha_sh = T.alloc_shared((256,), accum)
                inv_l_sh = T.alloc_shared((256,), accum)

            S_frag = T.alloc_fragment((BH, BK), accum)
            m_run = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_run = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            inv_l = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
            if swz_k0:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
            if swz_k1:
                T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})
            if swz_v0:
                T.annotate_layout({V0_sh: tilelang.layout.make_swizzled_layout(V0_sh)})
            if swz_v1:
                T.annotate_layout({V1_sh: tilelang.layout.make_swizzled_layout(V1_sh)})
            if swz_qpe:
                T.annotate_layout({Q_pe_sh: tilelang.layout.make_swizzled_layout(Q_pe_sh)})
            if swz_kpe:
                T.annotate_layout({K_pe_sh: tilelang.layout.make_swizzled_layout(K_pe_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            # Load Q_nope (and optional Q_pe) once per CTA
            if q_direct_tcopy:
                if n_dn == 1:
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, :], Q0_sh, disable_tma=True)
                else:
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, 0:DN0], Q0_sh, disable_tma=True)
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, 256 : 256 + DN1], Q1_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * DN0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * DN0:
                        i = flat // DN0
                        d = flat - i * DN0
                        g_loc = gg * BH + i
                        h = h_base + i
                        if (g_loc < G) & (d < DN):
                            Q0_sh[i, d] = Q_in[bz, qx, h, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                if n_dn >= 2:
                    for idx in T.serial(T.ceildiv(BH * DN1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DN1:
                            i = flat // DN1
                            d = flat - i * DN1
                            g_loc = gg * BH + i
                            h = h_base + i
                            gd = 256 + d
                            if (g_loc < G) & (gd < DN):
                                Q1_sh[i, d] = Q_in[bz, qx, h, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)

            if RMODE == 1:
                if g_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_in[bz, qx, h_base + i, DN + r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            g_loc = gg * BH + i
                            h = h_base + i
                            if (g_loc < G) & (r < DR):
                                Q_pe_sh[i, r] = Q_in[bz, qx, h, DN + r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)
            elif RMODE == 2:
                if g_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            g_loc = gg * BH + i
                            if (g_loc < G) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)

            T.fill(O0_acc, 0.0)
            if n_dv >= 2:
                T.fill(O1_acc, 0.0)
            T.fill(m_run, neg_inf)
            T.fill(l_run, 0.0)
            T.sync_threads()

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            num_steps = T.ceildiv(n_valid, BK)

            for step in T.serial(num_steps):
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                # Gather K, K_pe, and V via unpredicated 128-bit vectorized loads when aligned
                if dn_aligned:
                    for j, d in T.Parallel(BK, DN0):
                        K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                    if n_dn >= 2:
                        for j, d in T.Parallel(BK, DN1):
                            K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DN0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DN0:
                            j = flat // DN0
                            d = flat - j * DN0
                            if (KeyValid_sh[j] != 0) & (d < DN):
                                K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dn >= 2:
                        for idx in T.serial(T.ceildiv(BK * DN1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DN1:
                                j = flat // DN1
                                d = flat - j * DN1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DN):
                                    K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)

                if dv_aligned:
                    for j, d in T.Parallel(BK, DV0):
                        V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                    if n_dv >= 2:
                        for j, d in T.Parallel(BK, DV1):
                            V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DV0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DV0:
                            j = flat // DV0
                            d = flat - j * DV0
                            if (KeyValid_sh[j] != 0) & (d < DV):
                                V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                V0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dv >= 2:
                        for idx in T.serial(T.ceildiv(BK * DV1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DV1:
                                j = flat // DV1
                                d = flat - j * DV1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DV):
                                    V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    V1_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                if dn_aligned or dv_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if dn_aligned:
                                for idx in T.serial(T.ceildiv(DN0, threads)):
                                    d = idx * threads + tid
                                    if d < DN0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dn >= 2:
                                    for idx in T.serial(T.ceildiv(DN1, threads)):
                                        d = idx * threads + tid
                                        if d < DN1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                            if dv_aligned:
                                for idx in T.serial(T.ceildiv(DV0, threads)):
                                    d = idx * threads + tid
                                    if d < DV0:
                                        V0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dv >= 2:
                                    for idx in T.serial(T.ceildiv(DV1, threads)):
                                        d = idx * threads + tid
                                        if d < DV1:
                                            V1_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                # QK^T on Tensor Cores
                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_dn >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_dn >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(KeyValid_sh[j] != 0, S_frag[i, j] * scale_log2e, neg_inf)
                T.copy(m_run, m_prev)
                T.reduce_max(S_frag, m_run, dim=1, clear=False)
                for i in T.Parallel(BH):
                    shift[i] = T.if_then_else(m_run[i] > neg_thresh, m_run[i], 0.0)
                    alpha[i] = T.if_then_else(m_prev[i] > neg_thresh, T.exp2(m_prev[i] - shift[i]), 0.0)
                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(S_frag[i, j] > neg_thresh, T.exp2(S_frag[i, j] - shift[i]), 0.0)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                for i in T.Parallel(BH):
                    l_run[i] = l_run[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BH, BK):
                    P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                if not use_full_row:
                    for i in T.Parallel(BH):
                        alpha_sh[i] = alpha[i]
                T.sync_threads()

                if use_full_row:
                    for i, d in T.Parallel(BH, DV0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                    if n_dv >= 2:
                        for i, d in T.Parallel(BH, DV1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                    T.gemm(P_sh, V0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_dv >= 2:
                        T.gemm(P_sh, V1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    for i, d in T.Parallel(BH, DV0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                    if n_dv >= 2:
                        for i, d in T.Parallel(BH, DV1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                    T.gemm(P_sh, V0_sh, O0_acc)
                    if n_dv >= 2:
                        T.gemm(P_sh, V1_sh, O1_acc)
                T.sync_threads()

            for i in T.Parallel(BH):
                inv_l[i] = T.if_then_else(l_run[i] > 0.0, 1.0 / T.max(l_run[i], 1.0e-30), 0.0)
                if not use_full_row:
                    inv_l_sh[i] = inv_l[i]
                g_loc = gg * BH + i
                h = h_base + i
                if g_loc < G:
                    LSE[bz, qx, h] = T.if_then_else(
                        l_run[i] > 0.0,
                        m_run[i] + T.log2(T.max(l_run[i], 1.0e-30)),
                        neg_inf,
                    )
            if not use_full_row:
                T.sync_threads()
            for i, d in T.Parallel(BH, DV0):
                g_loc = gg * BH + i
                h = h_base + i
                if (g_loc < G) & (d < DV):
                    if use_full_row:
                        O[bz, qx, h, d] = T.Cast(ts, O0_acc[i, d] * inv_l[i])
                    else:
                        O[bz, qx, h, d] = T.Cast(ts, O0_acc[i, d] * inv_l_sh[i])
            if n_dv >= 2:
                for i, d in T.Parallel(BH, DV1):
                    g_loc = gg * BH + i
                    h = h_base + i
                    gd = 256 + d
                    if (g_loc < G) & (gd < DV):
                        if use_full_row:
                            O[bz, qx, h, gd] = T.Cast(ts, O1_acc[i, d] * inv_l[i])
                        else:
                            O[bz, qx, h, gd] = T.Cast(ts, O1_acc[i, d] * inv_l_sh[i])

    return sparse_mla_fwd


def make_sparse_mla_splitk_fwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    qk_nope_dim: int,
    v_head_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    dtype,
    block_h: int,
    block_k: int,
    num_splits: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the Blackwell SM100 Split-K Decompressed Sparse MLA decode ``@T.prim_func``.

    Grid: ``(h_grid, num_splits, B * Q)`` with ``T.use_swizzle(panel_size=16)``,
    handling arbitrary ``v_head_dim != qk_nope_dim`` and all 3 RoPE modes natively.

    Buffer contract (``out_idx=None``):
        Inputs: ``(Q_in, K, V, SelectedIds, ValidCount, Q_pe, K_pe)``
        Outputs: ``(O_partial, M_partial, L_partial)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    DN = int(qk_nope_dim)
    DV = int(v_head_dim)
    KEFF = int(k_eff)
    SPLITS = int(num_splits)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    DQ = (DN + DR) if RMODE == 1 else DN

    QPE_B = B if RMODE == 2 else 1
    QPE_Q = Q if RMODE == 2 else 1
    QPE_D = DR if RMODE == 2 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    BH = int(block_h)
    BK = int(block_k)
    g_tiles = (G + BH - 1) // BH
    h_grid = HKV * g_tiles

    DN_PAD, n_dn, DN0, DN1 = _split_dim_2(DN, ts)
    DV_PAD, n_dv, DV0, DV1 = _split_dim_2(DV, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    g_aligned = (G % BH) == 0
    dn_aligned = DN == DN_PAD
    dv_aligned = DV == DV_PAD
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)
    q_direct_tcopy = g_aligned and dn_aligned and (RMODE != 1)

    swz_q0 = _can_swizzle(BH, DN0, ts)
    swz_q1 = (n_dn >= 2) and _can_swizzle(BH, DN1, ts)
    swz_k0 = _can_swizzle(BK, DN0, ts)
    swz_k1 = (n_dn >= 2) and _can_swizzle(BK, DN1, ts)
    swz_v0 = _can_swizzle(BK, DV0, ts)
    swz_v1 = (n_dv >= 2) and _can_swizzle(BK, DV1, ts)
    swz_qpe = (RMODE != 0) and _can_swizzle(BH, DR_PAD, ts)
    swz_kpe = (RMODE != 0) and _can_swizzle(BK, DR_PAD, ts)
    swz_p = _can_swizzle(BH, BK, ts)

    log2e = 1.4426950408889634
    scale_log2e = float(softmax_scale) * log2e
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    idx_buf = max(256, ((BK + 255) // 256) * 256)
    num_warps = int(threads) // 32
    use_full_row = (
        (int(threads) >= 32) and ((int(threads) % 32) == 0) and (BH >= num_warps * 16) and ((BH % (num_warps * 16)) == 0)
    )

    @T.prim_func
    def sparse_mla_splitk_fwd(
        Q_in: T.Tensor((B, Q, HQ, DQ), ts),
        K: T.Tensor((B, KV_LEN, HKV, DN), ts),
        V: T.Tensor((B, KV_LEN, HKV, DV), ts),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        O_partial: T.Tensor((B, Q, HQ, SPLITS, DV), accum),
        M_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
        L_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
    ):
        with T.Kernel(h_grid, SPLITS, B * Q, threads=threads) as (hg_tot, sp, bq):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            bz = bq // Q
            qx = bq - bz * Q

            h_kv = hg_tot // g_tiles
            gg = hg_tot - h_kv * g_tiles
            h_base = h_kv * G + gg * BH

            if RMODE != 2:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0]
            if RMODE == 0:
                _kpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref[0] = K_pe[0, 0, 0]

            Q0_sh = T.alloc_shared((BH, DN0), ts)
            K0_sh = T.alloc_shared((BK, DN0), ts)
            if n_dn >= 2:
                Q1_sh = T.alloc_shared((BH, DN1), ts)
                K1_sh = T.alloc_shared((BK, DN1), ts)
            V0_sh = T.alloc_shared((BK, DV0), ts)
            O0_acc = T.alloc_fragment((BH, DV0), accum)
            if n_dv >= 2:
                V1_sh = T.alloc_shared((BK, DV1), ts)
                O1_acc = T.alloc_fragment((BH, DV1), accum)
            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)

            P_sh = T.alloc_shared((BH, BK), ts)
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")
            if not use_full_row:
                alpha_sh = T.alloc_shared((256,), accum)

            S_frag = T.alloc_fragment((BH, BK), accum)
            m_run = T.alloc_fragment((BH,), accum)
            m_prev = T.alloc_fragment((BH,), accum)
            l_run = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
            if swz_k0:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
            if swz_k1:
                T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})
            if swz_v0:
                T.annotate_layout({V0_sh: tilelang.layout.make_swizzled_layout(V0_sh)})
            if swz_v1:
                T.annotate_layout({V1_sh: tilelang.layout.make_swizzled_layout(V1_sh)})
            if swz_qpe:
                T.annotate_layout({Q_pe_sh: tilelang.layout.make_swizzled_layout(Q_pe_sh)})
            if swz_kpe:
                T.annotate_layout({K_pe_sh: tilelang.layout.make_swizzled_layout(K_pe_sh)})
            if swz_p:
                T.annotate_layout({P_sh: tilelang.layout.make_swizzled_layout(P_sh)})

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            total_blocks = T.ceildiv(n_valid, BK)
            blocks_per_split = T.ceildiv(total_blocks, SPLITS)
            b_start = sp * blocks_per_split
            b_end = T.min(total_blocks, b_start + blocks_per_split)
            n_steps = T.max(0, b_end - b_start)
            has_work = T.alloc_var("int32")
            has_work = T.if_then_else(n_steps > 0, 1, 0)

            T.fill(O0_acc, 0.0)
            if n_dv >= 2:
                T.fill(O1_acc, 0.0)
            T.fill(m_run, neg_inf)
            T.fill(l_run, 0.0)

            for _q in T.serial(has_work):
                if q_direct_tcopy:
                    if n_dn == 1:
                        T.copy(Q_in[bz, qx, h_base : h_base + BH, :], Q0_sh, disable_tma=True)
                    else:
                        T.copy(Q_in[bz, qx, h_base : h_base + BH, 0:DN0], Q0_sh, disable_tma=True)
                        T.copy(Q_in[bz, qx, h_base : h_base + BH, 256 : 256 + DN1], Q1_sh, disable_tma=True)
                else:
                    for idx in T.serial(T.ceildiv(BH * DN0, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DN0:
                            i = flat // DN0
                            d = flat - i * DN0
                            g_loc = gg * BH + i
                            h = h_base + i
                            if (g_loc < G) & (d < DN):
                                Q0_sh[i, d] = Q_in[bz, qx, h, d]
                            else:
                                Q0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_dn >= 2:
                        for idx in T.serial(T.ceildiv(BH * DN1, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DN1:
                                i = flat // DN1
                                d = flat - i * DN1
                                g_loc = gg * BH + i
                                h = h_base + i
                                gd = 256 + d
                                if (g_loc < G) & (gd < DN):
                                    Q1_sh[i, d] = Q_in[bz, qx, h, gd]
                                else:
                                    Q1_sh[i, d] = T.Cast(ts, 0.0)

                if RMODE == 1:
                    if g_aligned and dr_aligned:
                        for i, r in T.Parallel(BH, DR_PAD):
                            Q_pe_sh[i, r] = Q_in[bz, qx, h_base + i, DN + r]
                    else:
                        for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DR_PAD:
                                i = flat // DR_PAD
                                r = flat - i * DR_PAD
                                g_loc = gg * BH + i
                                h = h_base + i
                                if (g_loc < G) & (r < DR):
                                    Q_pe_sh[i, r] = Q_in[bz, qx, h, DN + r]
                                else:
                                    Q_pe_sh[i, r] = T.Cast(ts, 0.0)
                elif RMODE == 2:
                    if g_aligned and dr_aligned:
                        for i, r in T.Parallel(BH, DR_PAD):
                            Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                    else:
                        for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BH * DR_PAD:
                                i = flat // DR_PAD
                                r = flat - i * DR_PAD
                                g_loc = gg * BH + i
                                if (g_loc < G) & (r < DR):
                                    Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                                else:
                                    Q_pe_sh[i, r] = T.Cast(ts, 0.0)
                T.sync_threads()

            for st in T.serial(n_steps):
                step = b_start + st
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                if dn_aligned:
                    for j, d in T.Parallel(BK, DN0):
                        K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                    if n_dn >= 2:
                        for j, d in T.Parallel(BK, DN1):
                            K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DN0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DN0:
                            j = flat // DN0
                            d = flat - j * DN0
                            if (KeyValid_sh[j] != 0) & (d < DN):
                                K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dn >= 2:
                        for idx in T.serial(T.ceildiv(BK * DN1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DN1:
                                j = flat // DN1
                                d = flat - j * DN1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DN):
                                    K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)

                if dv_aligned:
                    for j, d in T.Parallel(BK, DV0):
                        V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                    if n_dv >= 2:
                        for j, d in T.Parallel(BK, DV1):
                            V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DV0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DV0:
                            j = flat // DV0
                            d = flat - j * DV0
                            if (KeyValid_sh[j] != 0) & (d < DV):
                                V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                V0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dv >= 2:
                        for idx in T.serial(T.ceildiv(BK * DV1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DV1:
                                j = flat // DV1
                                d = flat - j * DV1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DV):
                                    V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    V1_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                if dn_aligned or dv_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if dn_aligned:
                                for idx in T.serial(T.ceildiv(DN0, threads)):
                                    d = idx * threads + tid
                                    if d < DN0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dn >= 2:
                                    for idx in T.serial(T.ceildiv(DN1, threads)):
                                        d = idx * threads + tid
                                        if d < DN1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                            if dv_aligned:
                                for idx in T.serial(T.ceildiv(DV0, threads)):
                                    d = idx * threads + tid
                                    if d < DV0:
                                        V0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dv >= 2:
                                    for idx in T.serial(T.ceildiv(DV1, threads)):
                                        d = idx * threads + tid
                                        if d < DV1:
                                            V1_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                T.clear(S_frag)
                if use_full_row:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if n_dn >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if n_dn >= 2:
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if RMODE != 0:
                        T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(KeyValid_sh[j] != 0, S_frag[i, j] * scale_log2e, neg_inf)
                T.copy(m_run, m_prev)
                T.reduce_max(S_frag, m_run, dim=1, clear=False)
                for i in T.Parallel(BH):
                    shift[i] = T.if_then_else(m_run[i] > neg_thresh, m_run[i], 0.0)
                    alpha[i] = T.if_then_else(m_prev[i] > neg_thresh, T.exp2(m_prev[i] - shift[i]), 0.0)
                for i, j in T.Parallel(BH, BK):
                    S_frag[i, j] = T.if_then_else(S_frag[i, j] > neg_thresh, T.exp2(S_frag[i, j] - shift[i]), 0.0)
                T.reduce_sum(S_frag, row_sum, dim=1, clear=True)
                for i in T.Parallel(BH):
                    l_run[i] = l_run[i] * alpha[i] + row_sum[i]

                for i, j in T.Parallel(BH, BK):
                    P_sh[i, j] = T.Cast(ts, S_frag[i, j])
                if not use_full_row:
                    for i in T.Parallel(BH):
                        alpha_sh[i] = alpha[i]
                T.sync_threads()

                if use_full_row:
                    for i, d in T.Parallel(BH, DV0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha[i]
                    if n_dv >= 2:
                        for i, d in T.Parallel(BH, DV1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha[i]
                    T.gemm(P_sh, V0_sh, O0_acc, policy=T.GemmWarpPolicy.FullRow)
                    if n_dv >= 2:
                        T.gemm(P_sh, V1_sh, O1_acc, policy=T.GemmWarpPolicy.FullRow)
                else:
                    for i, d in T.Parallel(BH, DV0):
                        O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                    if n_dv >= 2:
                        for i, d in T.Parallel(BH, DV1):
                            O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                    T.gemm(P_sh, V0_sh, O0_acc)
                    if n_dv >= 2:
                        T.gemm(P_sh, V1_sh, O1_acc)
                T.sync_threads()

            for i in T.Parallel(BH):
                g_loc = gg * BH + i
                h = h_base + i
                if g_loc < G:
                    M_partial[bz, qx, h, sp] = T.if_then_else(l_run[i] > 0.0, m_run[i], neg_inf)
                    L_partial[bz, qx, h, sp] = l_run[i]
            for _w in T.serial(has_work):
                for i, d in T.Parallel(BH, DV0):
                    g_loc = gg * BH + i
                    h = h_base + i
                    if (g_loc < G) & (d < DV):
                        O_partial[bz, qx, h, sp, d] = O0_acc[i, d]
                if n_dv >= 2:
                    for i, d in T.Parallel(BH, DV1):
                        g_loc = gg * BH + i
                        h = h_base + i
                        gd = 256 + d
                        if (g_loc < G) & (gd < DV):
                            O_partial[bz, qx, h, sp, gd] = O1_acc[i, d]

    return sparse_mla_splitk_fwd


def make_sparse_mla_splitk_combine_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    num_splits: int,
    out_dim: int,
    dtype,
    threads: int = 128,
):
    """Build the fused exact FP32 base-2 LSE combine ``@T.prim_func`` for Split-K decode.

    Grid: ``(ceildiv(D, 128), HQ, B * Q)``. Computes exact global max ``m_global`` and
    active split weights ``w_sp = exp2(M_partial[sp] - m_global)`` once per CTA into
    1024B-aligned SMEM (skipping empty splits where ``L_partial <= 0`` with zero
    ``O_partial`` reads), and writes both ``O (B, Q, HQ, D)`` in ``dtype`` and base-2
    ``LSE (B, Q, HQ)`` in FP32 so ``custom_vjp`` backward works identically on Split-K!

    Buffer contract (``out_idx=None``):
        Inputs: ``(O_partial, M_partial, L_partial)``
        Outputs: ``(O, LSE)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, Q, HQ, SPLITS, D = int(batch), int(seq_len), int(num_q_heads), int(num_splits), int(out_dim)
    BD = int(threads)
    sp_buf = max(256, ((SPLITS + 255) // 256) * 256)
    neg_inf = -1.0e30

    @T.prim_func
    def sparse_mla_splitk_combine(
        O_partial: T.Tensor((B, Q, HQ, SPLITS, D), accum),
        M_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
        L_partial: T.Tensor((B, Q, HQ, SPLITS), accum),
        O: T.Tensor((B, Q, HQ, D), ts),
        LSE: T.Tensor((B, Q, HQ), accum),
    ):
        with T.Kernel(T.ceildiv(D, BD), HQ, B * Q, threads=threads) as (dx, hx, bq):
            tid = T.get_thread_binding(0)
            bz = bq // Q
            qx = bq - bz * Q
            d = dx * BD + tid

            W_sh = T.alloc_shared((sp_buf,), accum)
            Active_sp_sh = T.alloc_shared((sp_buf,), "int32")
            Meta_f_sh = T.alloc_shared((256,), accum)
            Meta_i_sh = T.alloc_shared((256,), "int32")

            m_glob = T.alloc_var(accum)
            l_glob = T.alloc_var(accum)
            n_act = T.alloc_var("int32")
            o_acc = T.alloc_var(accum)
            inv_l = T.alloc_var(accum)

            if tid == 0:
                m_glob = neg_inf
                n_act = 0
                for sp in T.serial(SPLITS):
                    l_s = L_partial[bz, qx, hx, sp]
                    if l_s > 0.0:
                        m_s = M_partial[bz, qx, hx, sp]
                        if m_s > m_glob:
                            m_glob = m_s
                        Active_sp_sh[n_act] = sp
                        n_act = n_act + 1
                l_glob = 0.0
                for k in T.serial(n_act):
                    sp = Active_sp_sh[k]
                    w_s = T.exp2(M_partial[bz, qx, hx, sp] - m_glob)
                    W_sh[k] = w_s
                    l_glob = l_glob + L_partial[bz, qx, hx, sp] * w_s
                Meta_i_sh[0] = n_act
                Meta_f_sh[0] = T.if_then_else(l_glob > 0.0, 1.0 / T.max(l_glob, 1.0e-30), 0.0)
                if dx == 0:
                    LSE[bz, qx, hx] = T.if_then_else(
                        l_glob > 0.0,
                        m_glob + T.log2(T.max(l_glob, 1.0e-30)),
                        neg_inf,
                    )
            T.sync_threads()

            if d < D:
                o_acc = 0.0
                n_act = Meta_i_sh[0]
                inv_l = Meta_f_sh[0]
                for k in T.serial(n_act):
                    sp = Active_sp_sh[k]
                    o_acc = o_acc + O_partial[bz, qx, hx, sp, d] * W_sh[k]
                O[bz, qx, hx, d] = T.Cast(ts, o_acc * inv_l)

    return sparse_mla_splitk_combine


def make_sparse_mla_bwd_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    qk_nope_dim: int,
    v_head_dim: int,
    k_eff: int,
    rope_mode: int,
    rope_dim: int,
    softmax_scale: float,
    causal: bool,
    dtype,
    block_h: int,
    block_k: int,
    threads: int = 128,
    kv_len: int | None = None,
):
    """Build the ``O(Q * K)`` Tensor-Core Decompressed Sparse MLA Backward ``@T.prim_func``.

    Buffer contract (``out_idx=None``,
    ``input_output_aliases={10: 1, 11: 2, 12: 3, 13: 4}``):
        Inputs: ``(Q_in, K, V, dO, LSE, Delta, SelectedIds, ValidCount, Q_pe, K_pe, dK_in, dV_in, db_k_in, db_q_in)``
        Outputs: ``(dQ, dK_out, dV_out, db_k_out, db_q_out)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    Q = int(seq_len)
    KV_LEN = int(seq_len if kv_len is None else kv_len)
    HQ = int(num_q_heads)
    HKV = int(num_kv_heads)
    G = HQ // HKV
    DN = int(qk_nope_dim)
    DV = int(v_head_dim)
    KEFF = int(k_eff)
    RMODE = int(rope_mode)
    DR = int(rope_dim) if RMODE != 0 else 1
    DQ = (DN + DR) if RMODE == 1 else DN

    QPE_B = B if RMODE == 2 else 1
    QPE_Q = Q if RMODE == 2 else 1
    QPE_D = DR if RMODE == 2 else 1
    KPE_B = B if RMODE != 0 else 1
    KPE_KV = KV_LEN if RMODE != 0 else 1
    KPE_D = DR if RMODE != 0 else 1

    DBK_B = B if RMODE != 0 else 1
    DBK_KV = KV_LEN if RMODE != 0 else 1
    DBK_D = DR if RMODE != 0 else 1
    DBQ_B = B if RMODE == 2 else 1
    DBQ_Q = Q if RMODE == 2 else 1
    DBQ_D = DR if RMODE == 2 else 1

    BH = int(block_h)
    BK = int(block_k)
    g_tiles = (G + BH - 1) // BH
    h_grid = HKV * g_tiles
    swap_grid = Q > 65535
    grid_x = Q if swap_grid else h_grid
    grid_y = h_grid if swap_grid else Q

    DN_PAD, n_dn, DN0, DN1 = _split_dim_2(DN, ts)
    DV_PAD, n_dv, DV0, DV1 = _split_dim_2(DV, ts)
    DR_PAD = _align_dim(DR, ts) if RMODE != 0 else _align_dim(1, ts)
    g_aligned = (G % BH) == 0
    dn_aligned = DN == DN_PAD
    dv_aligned = DV == DV_PAD
    dr_aligned = (RMODE != 0) and (DR == DR_PAD)
    dn_min_slice = DN0 if n_dn == 1 else min(DN0, DN1)
    dv_min_slice = DV0 if n_dv == 1 else min(DV0, DV1)
    q_direct_tcopy = g_aligned and dn_aligned and (RMODE != 1) and _can_swizzle(BH, dn_min_slice, ts)
    do_direct_tcopy = g_aligned and dv_aligned and _can_swizzle(BH, dv_min_slice, ts)

    stage_cols = max(DN0, DV0, DR_PAD if RMODE != 0 else DN0)
    idx_buf = max(256, ((BK + 255) // 256) * 256)

    log2e = 1.4426950408889634
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * log2e
    neg_thresh = -1.0e29

    @T.prim_func
    def sparse_mla_bwd(
        Q_in: T.Tensor((B, Q, HQ, DQ), ts),
        K: T.Tensor((B, KV_LEN, HKV, DN), ts),
        V: T.Tensor((B, KV_LEN, HKV, DV), ts),
        dO: T.Tensor((B, Q, HQ, DV), ts),
        LSE: T.Tensor((B, Q, HQ), accum),
        Delta: T.Tensor((B, Q, HQ), accum),
        SelectedIds: T.Tensor((B, Q, KEFF), "int32"),
        ValidCount: T.Tensor((B, Q), "int32"),
        Q_pe: T.Tensor((QPE_B, QPE_Q, QPE_D), ts),
        K_pe: T.Tensor((KPE_B, KPE_KV, KPE_D), ts),
        dK_in: T.Tensor((B, KV_LEN, HKV, DN), accum),
        dV_in: T.Tensor((B, KV_LEN, HKV, DV), accum),
        db_k_in: T.Tensor((DBK_B, DBK_KV, DBK_D), accum),
        db_q_in: T.Tensor((DBQ_B, DBQ_Q, DBQ_D), accum),
        dQ: T.Tensor((B, Q, HQ, DQ), ts),
        dK_out: T.Tensor((B, KV_LEN, HKV, DN), accum),
        dV_out: T.Tensor((B, KV_LEN, HKV, DV), accum),
        db_k_out: T.Tensor((DBK_B, DBK_KV, DBK_D), accum),
        db_q_out: T.Tensor((DBQ_B, DBQ_Q, DBQ_D), accum),
    ):
        with T.Kernel(grid_x, grid_y, B, threads=threads) as (bx, by, bz):
            T.use_swizzle(panel_size=16)
            tid = T.get_thread_binding(0)
            if swap_grid:
                qx_raw = bx
                hg_tot = by
            else:
                qx_raw = by
                hg_tot = bx
            if causal:
                qx = Q - 1 - qx_raw
            else:
                qx = qx_raw

            h_kv = hg_tot // g_tiles
            gg = hg_tot - h_kv * g_tiles
            h_base = h_kv * G + gg * BH

            _dk_ref = T.alloc_fragment((1,), accum)
            _dv_ref = T.alloc_fragment((1,), accum)
            _dbk_ref = T.alloc_fragment((1,), accum)
            _dbq_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dK_in[0, 0, 0, 0]
            _dv_ref[0] = dV_in[0, 0, 0, 0]
            _dbk_ref[0] = db_k_in[0, 0, 0]
            _dbq_ref[0] = db_q_in[0, 0, 0]
            if RMODE != 2:
                _qpe_ref = T.alloc_fragment((1,), ts)
                _qpe_ref[0] = Q_pe[0, 0, 0]
                if (bx == 0) & (by == 0) & (bz == 0) & (tid == 0):
                    db_q_out[0, 0, 0] = 0.0
            if RMODE == 0:
                _kpe_ref = T.alloc_fragment((1,), ts)
                _kpe_ref[0] = K_pe[0, 0, 0]
                if (bx == 0) & (by == 0) & (bz == 0) & (tid == 0):
                    db_k_out[0, 0, 0] = 0.0

            Q0_sh = T.alloc_shared((BH, DN0), ts)
            K0_sh = T.alloc_shared((BK, DN0), ts)
            dQ0_acc = T.alloc_fragment((BH, DN0), accum)
            dK0_frag = T.alloc_fragment((BK, DN0), accum)
            if n_dn >= 2:
                Q1_sh = T.alloc_shared((BH, DN1), ts)
                K1_sh = T.alloc_shared((BK, DN1), ts)
                dQ1_acc = T.alloc_fragment((BH, DN1), accum)
                dK1_frag = T.alloc_fragment((BK, DN1), accum)

            dO0_sh = T.alloc_shared((BH, DV0), ts)
            V0_sh = T.alloc_shared((BK, DV0), ts)
            dV0_frag = T.alloc_fragment((BK, DV0), accum)
            if n_dv >= 2:
                dO1_sh = T.alloc_shared((BH, DV1), ts)
                V1_sh = T.alloc_shared((BK, DV1), ts)
                dV1_frag = T.alloc_fragment((BK, DV1), accum)

            if RMODE != 0:
                Q_pe_sh = T.alloc_shared((BH, DR_PAD), ts)
                K_pe_sh = T.alloc_shared((BK, DR_PAD), ts)
                dQ_pe_acc = T.alloc_fragment((BH, DR_PAD), accum)
                dbk_frag = T.alloc_fragment((BK, DR_PAD), accum)
                if RMODE == 2:
                    dQ_pe_sh = T.alloc_shared((BH, DR_PAD), accum)

            P_sh = T.alloc_shared((BH, BK), ts)
            dS_sh = T.alloc_shared((BH, BK), ts)
            Stage_sh = T.alloc_shared((BK, stage_cols), accum)
            KeyRow_sh = T.alloc_shared((idx_buf,), "int32")
            KeyValid_sh = T.alloc_shared((idx_buf,), "int32")

            S_frag = T.alloc_fragment((BH, BK), accum)
            dP_frag = T.alloc_fragment((BH, BK), accum)
            LSE_frag = T.alloc_fragment((BH,), accum)
            Delta_frag = T.alloc_fragment((BH,), accum)
            if RMODE == 2:
                col_sum = T.alloc_var(accum)

            # Load Q, dO, LSE, Delta, Q_pe once per CTA
            if q_direct_tcopy:
                if n_dn == 1:
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, :], Q0_sh, disable_tma=True)
                else:
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, 0:DN0], Q0_sh, disable_tma=True)
                    T.copy(Q_in[bz, qx, h_base : h_base + BH, 256 : 256 + DN1], Q1_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * DN0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * DN0:
                        i = flat // DN0
                        d = flat - i * DN0
                        g_loc = gg * BH + i
                        h = h_base + i
                        if (g_loc < G) & (d < DN):
                            Q0_sh[i, d] = Q_in[bz, qx, h, d]
                        else:
                            Q0_sh[i, d] = T.Cast(ts, 0.0)
                if n_dn >= 2:
                    for idx in T.serial(T.ceildiv(BH * DN1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DN1:
                            i = flat // DN1
                            d = flat - i * DN1
                            g_loc = gg * BH + i
                            h = h_base + i
                            gd = 256 + d
                            if (g_loc < G) & (gd < DN):
                                Q1_sh[i, d] = Q_in[bz, qx, h, gd]
                            else:
                                Q1_sh[i, d] = T.Cast(ts, 0.0)

            if do_direct_tcopy:
                if n_dv == 1:
                    T.copy(dO[bz, qx, h_base : h_base + BH, :], dO0_sh, disable_tma=True)
                else:
                    T.copy(dO[bz, qx, h_base : h_base + BH, 0:DV0], dO0_sh, disable_tma=True)
                    T.copy(dO[bz, qx, h_base : h_base + BH, 256 : 256 + DV1], dO1_sh, disable_tma=True)
            else:
                for idx in T.serial(T.ceildiv(BH * DV0, threads)):
                    flat = idx * threads + tid
                    if flat < BH * DV0:
                        i = flat // DV0
                        d = flat - i * DV0
                        g_loc = gg * BH + i
                        h = h_base + i
                        if (g_loc < G) & (d < DV):
                            dO0_sh[i, d] = dO[bz, qx, h, d]
                        else:
                            dO0_sh[i, d] = T.Cast(ts, 0.0)
                if n_dv >= 2:
                    for idx in T.serial(T.ceildiv(BH * DV1, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DV1:
                            i = flat // DV1
                            d = flat - i * DV1
                            g_loc = gg * BH + i
                            h = h_base + i
                            gd = 256 + d
                            if (g_loc < G) & (gd < DV):
                                dO1_sh[i, d] = dO[bz, qx, h, gd]
                            else:
                                dO1_sh[i, d] = T.Cast(ts, 0.0)

            if RMODE == 1:
                if g_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_in[bz, qx, h_base + i, DN + r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            g_loc = gg * BH + i
                            h = h_base + i
                            if (g_loc < G) & (r < DR):
                                Q_pe_sh[i, r] = Q_in[bz, qx, h, DN + r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)
            elif RMODE == 2:
                if g_aligned and dr_aligned:
                    for i, r in T.Parallel(BH, DR_PAD):
                        Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                else:
                    for idx in T.serial(T.ceildiv(BH * DR_PAD, threads)):
                        flat = idx * threads + tid
                        if flat < BH * DR_PAD:
                            i = flat // DR_PAD
                            r = flat - i * DR_PAD
                            g_loc = gg * BH + i
                            if (g_loc < G) & (r < DR):
                                Q_pe_sh[i, r] = Q_pe[bz, qx, r]
                            else:
                                Q_pe_sh[i, r] = T.Cast(ts, 0.0)

            for i in T.Parallel(BH):
                g_loc = gg * BH + i
                hs = T.min(h_base + i, HQ - 1)
                lse_v = LSE[bz, qx, hs]
                LSE_frag[i] = T.if_then_else((g_loc < G) & (lse_v > neg_thresh), lse_v, 0.0)
                Delta_frag[i] = T.if_then_else(g_loc < G, Delta[bz, qx, hs], 0.0)

            T.fill(dQ0_acc, 0.0)
            if n_dn >= 2:
                T.fill(dQ1_acc, 0.0)
            if RMODE != 0:
                T.fill(dQ_pe_acc, 0.0)
            T.sync_threads()

            n_valid = T.min(T.max(ValidCount[bz, qx], 0), KEFF)
            num_steps = T.ceildiv(n_valid, BK)

            for step in T.serial(num_steps):
                for idx in T.serial(T.ceildiv(BK, threads)):
                    j = idx * threads + tid
                    if j < BK:
                        slot = step * BK + j
                        if slot < n_valid:
                            kid = SelectedIds[bz, qx, slot]
                            ok = (kid >= 0) & (kid < KV_LEN)
                            KeyRow_sh[j] = T.if_then_else(ok, kid, 0)
                            KeyValid_sh[j] = T.if_then_else(ok, 1, 0)
                        else:
                            KeyRow_sh[j] = 0
                            KeyValid_sh[j] = 0
                T.sync_threads()

                # Gather K, K_pe, V via unpredicated 128-bit vectorized loads when aligned
                if dn_aligned:
                    for j, d in T.Parallel(BK, DN0):
                        K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                    if n_dn >= 2:
                        for j, d in T.Parallel(BK, DN1):
                            K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DN0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DN0:
                            j = flat // DN0
                            d = flat - j * DN0
                            if (KeyValid_sh[j] != 0) & (d < DN):
                                K0_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                K0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dn >= 2:
                        for idx in T.serial(T.ceildiv(BK * DN1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DN1:
                                j = flat // DN1
                                d = flat - j * DN1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DN):
                                    K1_sh[j, d] = K[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    K1_sh[j, d] = T.Cast(ts, 0.0)

                if RMODE != 0:
                    if dr_aligned:
                        for j, r in T.Parallel(BK, DR_PAD):
                            K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                    else:
                        for idx in T.serial(T.ceildiv(BK * DR_PAD, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DR_PAD:
                                j = flat // DR_PAD
                                r = flat - j * DR_PAD
                                if (KeyValid_sh[j] != 0) & (r < DR):
                                    K_pe_sh[j, r] = K_pe[bz, KeyRow_sh[j], r]
                                else:
                                    K_pe_sh[j, r] = T.Cast(ts, 0.0)

                if dv_aligned:
                    for j, d in T.Parallel(BK, DV0):
                        V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                    if n_dv >= 2:
                        for j, d in T.Parallel(BK, DV1):
                            V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, 256 + d]
                else:
                    for idx in T.serial(T.ceildiv(BK * DV0, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DV0:
                            j = flat // DV0
                            d = flat - j * DV0
                            if (KeyValid_sh[j] != 0) & (d < DV):
                                V0_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, d]
                            else:
                                V0_sh[j, d] = T.Cast(ts, 0.0)
                    if n_dv >= 2:
                        for idx in T.serial(T.ceildiv(BK * DV1, threads)):
                            flat = idx * threads + tid
                            if flat < BK * DV1:
                                j = flat // DV1
                                d = flat - j * DV1
                                gd = 256 + d
                                if (KeyValid_sh[j] != 0) & (gd < DV):
                                    V1_sh[j, d] = V[bz, KeyRow_sh[j], h_kv, gd]
                                else:
                                    V1_sh[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                if dn_aligned or dv_aligned or (RMODE != 0 and dr_aligned):
                    for j in T.serial(BK):
                        if KeyValid_sh[j] == 0:
                            if dn_aligned:
                                for idx in T.serial(T.ceildiv(DN0, threads)):
                                    d = idx * threads + tid
                                    if d < DN0:
                                        K0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dn >= 2:
                                    for idx in T.serial(T.ceildiv(DN1, threads)):
                                        d = idx * threads + tid
                                        if d < DN1:
                                            K1_sh[j, d] = T.Cast(ts, 0.0)
                            if dv_aligned:
                                for idx in T.serial(T.ceildiv(DV0, threads)):
                                    d = idx * threads + tid
                                    if d < DV0:
                                        V0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_dv >= 2:
                                    for idx in T.serial(T.ceildiv(DV1, threads)):
                                        d = idx * threads + tid
                                        if d < DV1:
                                            V1_sh[j, d] = T.Cast(ts, 0.0)
                            if RMODE != 0 and dr_aligned:
                                for idx in T.serial(T.ceildiv(DR_PAD, threads)):
                                    r = idx * threads + tid
                                    if r < DR_PAD:
                                        K_pe_sh[j, r] = T.Cast(ts, 0.0)
                    T.sync_threads()

                # Recompute S and dP
                T.clear(S_frag)
                T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                if n_dn >= 2:
                    T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                if RMODE != 0:
                    T.gemm(Q_pe_sh, K_pe_sh, S_frag, transpose_B=True)

                T.clear(dP_frag)
                T.gemm(dO0_sh, V0_sh, dP_frag, transpose_B=True)
                if n_dv >= 2:
                    T.gemm(dO1_sh, V1_sh, dP_frag, transpose_B=True)

                for i, j in T.Parallel(BH, BK):
                    h_ok = (gg * BH + i) < G
                    k_ok = KeyValid_sh[j] != 0
                    p_val = T.if_then_else(h_ok & k_ok, T.exp2(S_frag[i, j] * scale_log2e - LSE_frag[i]), 0.0)
                    ds_val = p_val * (dP_frag[i, j] - Delta_frag[i])
                    P_sh[i, j] = T.Cast(ts, p_val)
                    dS_sh[i, j] = T.Cast(ts, ds_val)
                T.sync_threads()

                # Race-free dQ accumulation
                T.gemm(dS_sh, K0_sh, dQ0_acc)
                if n_dn >= 2:
                    T.gemm(dS_sh, K1_sh, dQ1_acc)
                if RMODE != 0:
                    T.gemm(dS_sh, K_pe_sh, dQ_pe_acc)

                # dV = P^T @ dO -> Stage_sh -> coalesced atomic_add
                T.clear(dV0_frag)
                T.gemm(P_sh, dO0_sh, dV0_frag, transpose_A=True)
                for j, d in T.Parallel(BK, DV0):
                    Stage_sh[j, d] = dV0_frag[j, d]
                T.sync_threads()
                for idx in T.serial(T.ceildiv(BK * DV0, threads)):
                    flat = idx * threads + tid
                    if flat < BK * DV0:
                        j = flat // DV0
                        d = flat - j * DV0
                        if (KeyValid_sh[j] != 0) & (d < DV):
                            T.atomic_add(dV_out[bz, KeyRow_sh[j], h_kv, d], Stage_sh[j, d])
                T.sync_threads()

                if n_dv >= 2:
                    T.clear(dV1_frag)
                    T.gemm(P_sh, dO1_sh, dV1_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, DV1):
                        Stage_sh[j, d] = dV1_frag[j, d]
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * DV1, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DV1:
                            j = flat // DV1
                            d = flat - j * DV1
                            gd = 256 + d
                            if (KeyValid_sh[j] != 0) & (gd < DV):
                                T.atomic_add(dV_out[bz, KeyRow_sh[j], h_kv, gd], Stage_sh[j, d])
                    T.sync_threads()

                # dK = scale * dS^T @ Q_nope -> Stage_sh -> coalesced atomic_add
                T.clear(dK0_frag)
                T.gemm(dS_sh, Q0_sh, dK0_frag, transpose_A=True)
                for j, d in T.Parallel(BK, DN0):
                    Stage_sh[j, d] = dK0_frag[j, d] * scale_f
                T.sync_threads()
                for idx in T.serial(T.ceildiv(BK * DN0, threads)):
                    flat = idx * threads + tid
                    if flat < BK * DN0:
                        j = flat // DN0
                        d = flat - j * DN0
                        if (KeyValid_sh[j] != 0) & (d < DN):
                            T.atomic_add(dK_out[bz, KeyRow_sh[j], h_kv, d], Stage_sh[j, d])
                T.sync_threads()

                if n_dn >= 2:
                    T.clear(dK1_frag)
                    T.gemm(dS_sh, Q1_sh, dK1_frag, transpose_A=True)
                    for j, d in T.Parallel(BK, DN1):
                        Stage_sh[j, d] = dK1_frag[j, d] * scale_f
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * DN1, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DN1:
                            j = flat // DN1
                            d = flat - j * DN1
                            gd = 256 + d
                            if (KeyValid_sh[j] != 0) & (gd < DN):
                                T.atomic_add(dK_out[bz, KeyRow_sh[j], h_kv, gd], Stage_sh[j, d])
                    T.sync_threads()

                if RMODE != 0:
                    T.clear(dbk_frag)
                    T.gemm(dS_sh, Q_pe_sh, dbk_frag, transpose_A=True)
                    for j, r in T.Parallel(BK, DR_PAD):
                        Stage_sh[j, r] = dbk_frag[j, r] * scale_f
                    T.sync_threads()
                    for idx in T.serial(T.ceildiv(BK * DR, threads)):
                        flat = idx * threads + tid
                        if flat < BK * DR:
                            j = flat // DR
                            r = flat - j * DR
                            if KeyValid_sh[j] != 0:
                                T.atomic_add(db_k_out[bz, KeyRow_sh[j], r], Stage_sh[j, r])
                    T.sync_threads()

            # Epilogue: write dQ (including fused Mode 1 dQ_rope!) and Mode 2 db_q
            for i, d in T.Parallel(BH, DN0):
                g_loc = gg * BH + i
                h = h_base + i
                if (g_loc < G) & (d < DN):
                    dQ[bz, qx, h, d] = T.Cast(ts, dQ0_acc[i, d] * scale_f)
            if n_dn >= 2:
                for i, d in T.Parallel(BH, DN1):
                    g_loc = gg * BH + i
                    h = h_base + i
                    gd = 256 + d
                    if (g_loc < G) & (gd < DN):
                        dQ[bz, qx, h, gd] = T.Cast(ts, dQ1_acc[i, d] * scale_f)
            if RMODE == 1:
                for i, r in T.Parallel(BH, DR_PAD):
                    g_loc = gg * BH + i
                    h = h_base + i
                    if (g_loc < G) & (r < DR):
                        dQ[bz, qx, h, DN + r] = T.Cast(ts, dQ_pe_acc[i, r] * scale_f)
            elif RMODE == 2:
                for i, r in T.Parallel(BH, DR_PAD):
                    g_loc = gg * BH + i
                    dQ_pe_sh[i, r] = T.if_then_else((g_loc < G) & (r < DR), dQ_pe_acc[i, r] * scale_f, 0.0)
                T.sync_threads()
                for idx in T.serial(T.ceildiv(DR, threads)):
                    r = idx * threads + tid
                    if r < DR:
                        col_sum = 0.0
                        for i in T.serial(BH):
                            col_sum = col_sum + dQ_pe_sh[i, r]
                        T.atomic_add(db_q_out[bz, qx, r], col_sum)

    return sparse_mla_bwd


def make_bwd_delta_prim_func(
    *,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype,
    threads: int = 128,
):
    """Build a fast streaming backward preprocess kernel ``Delta = sum_d O * dO``.

    Returns:
        ``@T.prim_func`` with buffers ``(O, dO, Delta)``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, D = int(batch), int(seq_len), int(num_heads), int(head_dim)
    BS_TILE = 16
    BD = 64
    d_tiles = (D + BD - 1) // BD

    @T.prim_func
    def bwd_delta(
        O: T.Tensor((B, S, H, D), ts),
        dO: T.Tensor((B, S, H, D), ts),
        Delta: T.Tensor((B, S, H), accum),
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
                    o_v = T.Cast(accum, O[bz, ss, hx, dd])
                    do_v = T.Cast(accum, dO[bz, ss, hx, dd])
                    prod[i, j] = T.if_then_else(ok, o_v * do_v, 0.0)
                T.reduce_sum(prod, row_tmp, dim=1, clear=True)
                for i in T.Parallel(BS_TILE):
                    acc[i] = acc[i] + row_tmp[i]
            for i in T.Parallel(BS_TILE):
                s_idx = sx * BS_TILE + i
                if s_idx < S:
                    Delta[bz, s_idx, hx] = acc[i]

    return bwd_delta


def make_zero_fill_prim_func(
    *,
    n_elems: int,
    anchor_dtype,
    threads: int = 256,
):
    """Build a native 1D float32 zero-initialization kernel for atomic buffers.

    Accepts a 1-element device-anchor tensor so JAX preserves single-device /
    ``shard_map`` placement without calling ``jnp.zeros``.
    """
    ats = _dtype_str(anchor_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def zero_fill(
        Anchor: T.Tensor((1,), ats),
        Out: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            _a_ref = T.alloc_fragment((1,), ats)
            _a_ref[0] = Anchor[0]
            for i in T.Parallel(BN):
                idx = bx * BN + i
                if idx < N:
                    Out[idx] = 0.0

    return zero_fill


def make_concat_lastdim_prim_func(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    dim_a: int,
    dim_b: int,
    dtype,
    block_d: int = 32,
    threads: int = 128,
):
    """Build a native 4D last-dimension concatenation kernel ``[A | B]``."""
    ts = _dtype_str(dtype)
    B, S, H, DA, DB = int(batch), int(seq_len), int(heads), int(dim_a), int(dim_b)
    DO = DA + DB
    BD = int(block_d)

    @T.prim_func
    def concat_lastdim(
        A: T.Tensor((B, S, H, DA), ts),
        B_in: T.Tensor((B, S, H, DB), ts),
        O: T.Tensor((B, S, H, DO), ts),
    ):
        with T.Kernel(T.ceildiv(DO, BD), H, B * S, threads=threads) as (dx, h, bs):
            tid = T.get_thread_binding(0)
            _dtype_ref = T.alloc_fragment((1,), ts)
            b = bs // S
            s = bs - b * S
            for idx in T.serial(T.ceildiv(BD, threads)):
                d = idx * threads + tid
                if d < BD:
                    od = dx * BD + d
                    if od < DO:
                        if od < DA:
                            O[b, s, h, od] = A[b, s, h, od]
                        else:
                            O[b, s, h, od] = B_in[b, s, h, od - DA]

    return concat_lastdim


def make_add_prim_func(
    *,
    m: int,
    n: int,
    dtype,
    block_m: int,
    block_n: int,
    threads: int = 128,
):
    """Build a native elementwise add kernel for DeepSeek glue reductions."""
    ts = _dtype_str(dtype)
    M, N = int(m), int(n)
    BM, BN = int(block_m), int(block_n)
    mn_aligned = ((M % BM) == 0) and ((N % BN) == 0)

    @T.prim_func
    def add(
        A: T.Tensor((M, N), ts),
        B: T.Tensor((M, N), ts),
        C: T.Tensor((M, N), ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (nx, mx):
            tid = T.get_thread_binding(0)
            _dtype_ref = T.alloc_fragment((1,), ts)
            if mn_aligned:
                for i, j in T.Parallel(BM, BN):
                    gm = mx * BM + i
                    gn = nx * BN + j
                    C[gm, gn] = A[gm, gn] + B[gm, gn]
            else:
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        gm = mx * BM + i
                        gn = nx * BN + j
                        if (gm < M) & (gn < N):
                            C[gm, gn] = A[gm, gn] + B[gm, gn]

    return add


def make_cast_prim_func(
    *,
    m: int,
    n: int,
    in_dtype,
    out_dtype,
    block_m: int,
    block_n: int,
    threads: int = 128,
):
    """Build a native 2D dtype-cast kernel for DeepSeek glue tensors."""
    in_ts = _dtype_str(in_dtype)
    out_ts = _dtype_str(out_dtype)
    M, N = int(m), int(n)
    BM, BN = int(block_m), int(block_n)
    mn_aligned = ((M % BM) == 0) and ((N % BN) == 0)

    @T.prim_func
    def cast(
        A: T.Tensor((M, N), in_ts),
        B: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (nx, mx):
            tid = T.get_thread_binding(0)
            _in_ref = T.alloc_fragment((1,), in_ts)
            _out_ref = T.alloc_fragment((1,), out_ts)
            if mn_aligned:
                for i, j in T.Parallel(BM, BN):
                    gm = mx * BM + i
                    gn = nx * BN + j
                    B[gm, gn] = T.Cast(out_ts, A[gm, gn])
            else:
                for idx in T.serial(T.ceildiv(BM * BN, threads)):
                    flat = idx * threads + tid
                    if flat < BM * BN:
                        i = flat // BN
                        j = flat - i * BN
                        gm = mx * BM + i
                        gn = nx * BN + j
                        if (gm < M) & (gn < N):
                            B[gm, gn] = T.Cast(out_ts, A[gm, gn])

    return cast


def make_pad_lastdim_prim_func(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    in_dim: int,
    out_dim: int,
    dtype,
    block_d: int = 32,
    threads: int = 128,
):
    """Build a native 4D last-dimension zero-pad kernel."""
    ts = _dtype_str(dtype)
    B, S, H, DI, DO = int(batch), int(seq_len), int(heads), int(in_dim), int(out_dim)
    BD = int(block_d)

    @T.prim_func
    def pad_lastdim(
        A: T.Tensor((B, S, H, DI), ts),
        O: T.Tensor((B, S, H, DO), ts),
    ):
        with T.Kernel(T.ceildiv(DO, BD), H, B * S, threads=threads) as (dx, h, bs):
            tid = T.get_thread_binding(0)
            _dtype_ref = T.alloc_fragment((1,), ts)
            _shape_ref = T.alloc_fragment((1,), "int32")
            _shape_ref[0] = DI
            b = bs // S
            s = bs - b * S
            for idx in T.serial(T.ceildiv(BD, threads)):
                d = idx * threads + tid
                if d < BD:
                    od = dx * BD + d
                    if od < DO:
                        if od < DI:
                            O[b, s, h, od] = A[b, s, h, od]
                        else:
                            O[b, s, h, od] = T.Cast(ts, 0.0)

    return pad_lastdim


def make_crop_lastdim_prim_func(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    in_dim: int,
    out_dim: int,
    dtype,
    block_d: int = 32,
    threads: int = 128,
):
    """Build a native 4D last-dimension crop kernel."""
    ts = _dtype_str(dtype)
    B, S, H, DI, DO = int(batch), int(seq_len), int(heads), int(in_dim), int(out_dim)
    BD = int(block_d)

    @T.prim_func
    def crop_lastdim(
        A: T.Tensor((B, S, H, DI), ts),
        O: T.Tensor((B, S, H, DO), ts),
    ):
        with T.Kernel(T.ceildiv(DO, BD), H, B * S, threads=threads) as (dx, h, bs):
            tid = T.get_thread_binding(0)
            _dtype_ref = T.alloc_fragment((1,), ts)
            _shape_ref = T.alloc_fragment((1,), "int32")
            _shape_ref[0] = DI
            b = bs // S
            s = bs - b * S
            for idx in T.serial(T.ceildiv(BD, threads)):
                d = idx * threads + tid
                if d < BD:
                    od = dx * BD + d
                    if od < DO:
                        O[b, s, h, od] = A[b, s, h, od]

    return crop_lastdim


def make_pack_shared_tail_prim_func(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    main_dim: int,
    tail_dim: int,
    out_dim: int,
    dtype,
    block_d: int = 32,
    threads: int = 128,
):
    """Build a native pack kernel for per-head main plus head-shared tail."""
    ts = _dtype_str(dtype)
    B, S, H, DM, DT, DO = int(batch), int(seq_len), int(heads), int(main_dim), int(tail_dim), int(out_dim)
    BD = int(block_d)

    @T.prim_func
    def pack_shared_tail(
        Main: T.Tensor((B, S, H, DM), ts),
        Tail: T.Tensor((B, S, DT), ts),
        O: T.Tensor((B, S, H, DO), ts),
    ):
        with T.Kernel(T.ceildiv(DO, BD), H, B * S, threads=threads) as (dx, h, bs):
            tid = T.get_thread_binding(0)
            _dtype_ref = T.alloc_fragment((1,), ts)
            b = bs // S
            s = bs - b * S
            for idx in T.serial(T.ceildiv(BD, threads)):
                d = idx * threads + tid
                if d < BD:
                    od = dx * BD + d
                    if od < DO:
                        if od < DM:
                            O[b, s, h, od] = Main[b, s, h, od]
                        elif od < DM + DT:
                            O[b, s, h, od] = Tail[b, s, od - DM]
                        else:
                            O[b, s, h, od] = T.Cast(ts, 0.0)

    return pack_shared_tail


def make_reduce_shared_tail_prim_func(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    main_dim: int,
    tail_dim: int,
    in_dim: int,
    dtype,
    block_d: int = 32,
    threads: int = 128,
):
    """Build a native head-reduction kernel for shared RoPE tails."""
    ts = _dtype_str(dtype)
    accum = "float32"
    B, S, H, DM, DT, DI = int(batch), int(seq_len), int(heads), int(main_dim), int(tail_dim), int(in_dim)
    BD = int(block_d)

    @T.prim_func
    def reduce_shared_tail(
        G: T.Tensor((B, S, H, DI), ts),
        TailGrad: T.Tensor((B, S, DT), ts),
    ):
        with T.Kernel(T.ceildiv(DT, BD), S, B, threads=threads) as (dx, s, b):
            tid = T.get_thread_binding(0)
            acc = T.alloc_var(accum)
            _dtype_ref = T.alloc_fragment((1,), ts)
            _shape_ref = T.alloc_fragment((1,), "int32")
            _shape_ref[0] = DI
            for idx in T.serial(T.ceildiv(BD, threads)):
                d = idx * threads + tid
                if d < BD:
                    td = dx * BD + d
                    if td < DT:
                        acc = 0.0
                        for h in T.serial(H):
                            acc = acc + T.Cast(accum, G[b, s, h, DM + td])
                        TailGrad[b, s, td] = T.Cast(ts, acc)

    return reduce_shared_tail


def make_topk_bias_prim_func(
    *,
    batch: int,
    seq_len: int,
    index_topk: int,
    block_s: int,
    causal: bool,
    threads: int = 128,
):
    """Build an ``O(S)``-per-row radix-select top-k additive-bias kernel for DSA.

    Retained as a safe fallback for extreme dimensions (``L > 768`` and
    ``max(D_nope, D_v) > 512``) where dense FlashAttention handles arbitrary
    head dims. Standard sparse workloads use :func:`make_topk_indices_prim_func`
    and never materialize a ``(B, 1, S, S)`` bias mask.

    Returns:
        ``@T.prim_func`` with buffers ``(ScoreBits, Bias)``.
    """
    _ = block_s
    accum = "float32"
    B, S = int(batch), int(seq_len)
    KTOP = max(0, min(int(index_topk), S))
    BT = 128
    total_tiles = (S + BT - 1) // BT

    if KTOP == 0 or KTOP >= S:
        keep_all_active = KTOP >= S

        @T.prim_func
        def topk_bias_trivial(
            ScoreBits: T.Tensor((B, S, S), "int32"),
            Bias: T.Tensor((B, 1, S, S), accum),
        ):
            with T.Kernel(S, B, threads=threads) as (tq, bz):
                _sb_ref = T.alloc_fragment((1,), "int32")
                _sb_ref[0] = ScoreBits[bz, tq, 0]
                for tile in T.serial(total_tiles):
                    for j in T.Parallel(BT):
                        sk = tile * BT + j
                        if sk < S:
                            if keep_all_active:
                                if causal:
                                    Bias[bz, 0, tq, sk] = T.if_then_else(sk <= tq, 0.0, -1.0e30)
                                else:
                                    Bias[bz, 0, tq, sk] = 0.0
                            else:
                                Bias[bz, 0, tq, sk] = T.if_then_else(sk == tq, 0.0, -1.0e30)

        return topk_bias_trivial

    @T.prim_func
    def topk_bias(
        ScoreBits: T.Tensor((B, S, S), "int32"),
        Bias: T.Tensor((B, 1, S, S), accum),
    ):
        with T.Kernel(S, B, threads=threads) as (tq, bz):
            tid = T.get_thread_binding(0)

            keys_sh = T.alloc_shared((BT,), "int32")
            valid_sh = T.alloc_shared((BT,), "int32")
            gt_sh = T.alloc_shared((BT,), "int32")
            eq_sh = T.alloc_shared((BT,), "int32")
            scan_a = T.alloc_shared((BT,), "int32")
            scan_b = T.alloc_shared((BT,), "int32")

            partial_sh = T.alloc_shared((16, 8), "int32")
            bin_counts_sh = T.alloc_shared((16,), "int32")

            prefix_sh = T.alloc_shared((1,), "int32")
            rem_k_sh = T.alloc_shared((1,), "int32")
            found_sh = T.alloc_shared((1,), "int32")
            ties_seen_sh = T.alloc_shared((1,), "int32")

            max_pos = 0x7FFFFFFF
            exp_inf = 0x7F800000
            min_key = -0x7FFFFFFF
            bin_id = tid // 8
            lane = tid - bin_id * 8

            if causal:
                active_len = tq + 1
            else:
                active_len = S
            active_tiles = T.ceildiv(active_len, BT)

            is_small_v = T.alloc_var("int32")
            is_large_v = T.alloc_var("int32")
            need_ties_v = T.alloc_var("int32")
            skip_ties_v = T.alloc_var("int32")
            is_small_v = T.if_then_else(active_len <= KTOP, 1, 0)
            is_large_v = T.if_then_else(active_len > KTOP, 1, 0)

            for _sm in T.serial(is_small_v):
                for tile in T.serial(total_tiles):
                    sk = tile * BT + tid
                    if sk < S:
                        Bias[bz, 0, tq, sk] = T.if_then_else(sk < active_len, 0.0, -1.0e30)

            for _lg in T.serial(is_large_v):
                partial_sh[bin_id, lane] = 0
                T.sync_threads()
                for tile in T.serial(active_tiles):
                    sk = tile * BT + tid
                    in_a = sk < active_len
                    u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, S - 1)], 0)
                    mag = u & max_pos
                    is_nan = mag > exp_inf
                    key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                    keys_sh[tid] = key
                    valid_sh[tid] = T.if_then_else(in_a, 1, 0)
                    T.sync_threads()
                    for s in T.serial(16):
                        jj = lane * 16 + s
                        nib = ((keys_sh[jj] >> 28) + 8) & 15
                        partial_sh[bin_id, lane] = partial_sh[bin_id, lane] + T.if_then_else(
                            (valid_sh[jj] != 0) & (nib == bin_id), 1, 0
                        )
                    T.sync_threads()

                if tid < 16:
                    bin_counts_sh[tid] = (
                        partial_sh[tid, 0]
                        + partial_sh[tid, 1]
                        + partial_sh[tid, 2]
                        + partial_sh[tid, 3]
                        + partial_sh[tid, 4]
                        + partial_sh[tid, 5]
                        + partial_sh[tid, 6]
                        + partial_sh[tid, 7]
                    )
                T.sync_threads()

                if tid == 0:
                    rem_k_sh[0] = KTOP
                    found_sh[0] = 0
                    prefix_sh[0] = 0
                    for rb in T.serial(16):
                        b_idx = 15 - rb
                        if found_sh[0] == 0:
                            cnt = bin_counts_sh[b_idx]
                            if cnt >= rem_k_sh[0]:
                                prefix_sh[0] = b_idx - 8
                                found_sh[0] = 1
                            else:
                                rem_k_sh[0] = rem_k_sh[0] - cnt
                T.sync_threads()

                for p in T.serial(7):
                    shift_i = 24 - 4 * p
                    prev_shift_i = 28 - 4 * p
                    partial_sh[bin_id, lane] = 0
                    T.sync_threads()
                    for tile in T.serial(active_tiles):
                        sk = tile * BT + tid
                        in_a = sk < active_len
                        u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, S - 1)], 0)
                        mag = u & max_pos
                        is_nan = mag > exp_inf
                        key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                        match = in_a & ((key >> prev_shift_i) == prefix_sh[0])
                        keys_sh[tid] = key
                        valid_sh[tid] = T.if_then_else(match, 1, 0)
                        T.sync_threads()
                        for s in T.serial(16):
                            jj = lane * 16 + s
                            nib = (keys_sh[jj] >> shift_i) & 15
                            partial_sh[bin_id, lane] = partial_sh[bin_id, lane] + T.if_then_else(
                                (valid_sh[jj] != 0) & (nib == bin_id), 1, 0
                            )
                        T.sync_threads()

                    if tid < 16:
                        bin_counts_sh[tid] = (
                            partial_sh[tid, 0]
                            + partial_sh[tid, 1]
                            + partial_sh[tid, 2]
                            + partial_sh[tid, 3]
                            + partial_sh[tid, 4]
                            + partial_sh[tid, 5]
                            + partial_sh[tid, 6]
                            + partial_sh[tid, 7]
                        )
                    T.sync_threads()

                    if tid == 0:
                        found_sh[0] = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_sh[0] == 0:
                                cnt = bin_counts_sh[b_idx]
                                if cnt >= rem_k_sh[0]:
                                    prefix_sh[0] = T.Cast(
                                        "int32",
                                        (T.Cast("uint32", prefix_sh[0]) << T.Cast("uint32", 4))
                                        | T.Cast("uint32", b_idx),
                                    )
                                    found_sh[0] = 1
                                else:
                                    rem_k_sh[0] = rem_k_sh[0] - cnt
                    T.sync_threads()

                if tid == 0:
                    ties_seen_sh[0] = 0
                T.sync_threads()

                for tile in T.serial(active_tiles):
                    sk = tile * BT + tid
                    in_a = sk < active_len
                    u = T.if_then_else(in_a, ScoreBits[bz, tq, T.min(sk, S - 1)], 0)
                    mag = u & max_pos
                    is_nan = mag > exp_inf
                    key = T.if_then_else(is_nan, min_key, T.if_then_else(u < 0, -mag, u))
                    gt_sh[tid] = T.if_then_else(in_a & (key > prefix_sh[0]), 1, 0)
                    eq_sh[tid] = T.if_then_else(in_a & (key == prefix_sh[0]), 1, 0)
                    T.sync_threads()

                    need_ties_v = T.if_then_else(ties_seen_sh[0] < rem_k_sh[0], 1, 0)
                    skip_ties_v = T.if_then_else(ties_seen_sh[0] >= rem_k_sh[0], 1, 0)
                    for _nt in T.serial(need_ties_v):
                        scan_a[tid] = eq_sh[tid]
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 1, scan_a[tid] + scan_a[T.max(tid - 1, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 2, scan_b[tid] + scan_b[T.max(tid - 2, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 4, scan_a[tid] + scan_a[T.max(tid - 4, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 8, scan_b[tid] + scan_b[T.max(tid - 8, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 16, scan_a[tid] + scan_a[T.max(tid - 16, 0)], scan_a[tid])
                        T.sync_threads()
                        scan_a[tid] = T.if_then_else(tid >= 32, scan_b[tid] + scan_b[T.max(tid - 32, 0)], scan_b[tid])
                        T.sync_threads()
                        scan_b[tid] = T.if_then_else(tid >= 64, scan_a[tid] + scan_a[T.max(tid - 64, 0)], scan_a[tid])
                        T.sync_threads()

                        if sk < S:
                            keep_eq = (eq_sh[tid] != 0) & ((ties_seen_sh[0] + scan_b[tid]) <= rem_k_sh[0])
                            keep = (gt_sh[tid] != 0) | keep_eq | (sk == tq)
                            Bias[bz, 0, tq, sk] = T.if_then_else(keep, 0.0, -1.0e30)
                        T.sync_threads()
                        if tid == 0:
                            ties_seen_sh[0] = ties_seen_sh[0] + scan_b[BT - 1]
                        T.sync_threads()

                    for _st in T.serial(skip_ties_v):
                        if sk < S:
                            keep = (gt_sh[tid] != 0) | (sk == tq)
                            Bias[bz, 0, tq, sk] = T.if_then_else(keep, 0.0, -1.0e30)
                        T.sync_threads()

                if causal:
                    for tile_rem in T.serial(total_tiles - active_tiles):
                        tile = active_tiles + tile_rem
                        sk = tile * BT + tid
                        if sk < S:
                            Bias[bz, 0, tq, sk] = -1.0e30

    return topk_bias
