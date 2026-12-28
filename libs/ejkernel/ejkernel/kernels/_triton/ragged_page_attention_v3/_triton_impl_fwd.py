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

"""Ragged paged attention v3 with inline KV cache updates for Triton.

This module implements an advanced paged attention variant that performs
KV cache updates inline with attention computation using a 5D packed
KV cache format.

Core Algorithm:
--------------
1. Stock path: scatter active tokens (strictly masked by ``distribution[2]``)
   into the paged KV cache via 2D ``lax.GatherScatterMode.FILL_OR_DROP`` so
   padded tokens and invalid pages never corrupt live cache slots, then run
   ``_rpa_v3_attn_fwd`` over the updated cache.
2. Explicit opt-in grouped GQA decode path (``tile_m == 16`` via
   ``GroupedGQADecodeConfig``):
   - In-place aliased Triton KV-cache write (``_grouped_gqa_kv_write``)
     bitwise-identical to ``_kv_update_scatter``.
   - Grouped GQA decode (``_grouped_gqa_decode``) supporting arbitrary GQA
     ratios (``1 <= GQA_RATIO <= 64``), adaptive split-K across KV tiles,
     pre-scaled ``Q * scale * log2(e)`` with base-2 online softmax, exact
     ``sliding_window`` / ``logits_soft_cap`` / ``softmax_aux``, and explicit
     padding-row zeroing (no ``zeroed_outputs`` memset).
   - Fused Triton split-K reduction (``_grouped_gqa_splitk_reduce``) when
     ``NUM_SPLITS > 1``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import triton
import triton.language as tl
from jax import lax

from ejkernel.callib import triton_call

DEFAULT_MASK_VALUE = -2.381976426469702e38


def _align_to(x: int, multiple: int) -> int:
    """Round up x to the nearest multiple of the given alignment value."""
    return ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _dtype_packing(dtype: jnp.dtype) -> int:
    """Determine the packing factor (elements per 32-bit word) for a given dtype."""
    bw = jnp.dtype(dtype).itemsize * 8
    if bw not in (16, 32):
        raise ValueError(f"Only 16/32-bit floats supported for packing, got {dtype} ({bw} bits).")
    return 32 // bw


def _merge_kv(
    keys: jax.Array,
    values: jax.Array,
    *,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
) -> jax.Array:
    """Interleave and pack keys and values into the 4D cache slot format."""
    if keys.shape != values.shape or keys.dtype != values.dtype:
        raise ValueError("keys/values mismatch")
    total_tokens, num_kv_heads, head_dim = map(int, keys.shape)
    pack = _dtype_packing(keys.dtype)
    if kv_pair_in_head_dim:
        padded_heads = _align_to(num_kv_heads, pack)
        kv = jnp.pad(
            jnp.concatenate([keys, values], axis=-1),
            ((0, 0), (0, padded_heads - num_kv_heads), (0, 0)),
            constant_values=0,
        )
        return kv.reshape(total_tokens, padded_heads // pack, pack, head_dim * 2)

    num_kv_heads_x2 = _align_to(num_kv_heads * 2, pack)
    kv = jnp.pad(
        jnp.concatenate([keys, values], axis=-1).reshape(total_tokens, num_kv_heads * 2, head_dim),
        (
            (0, 0),
            (0, num_kv_heads_x2 - num_kv_heads * 2),
            (0, head_dim_padded - head_dim),
        ),
        constant_values=0,
    ).reshape(total_tokens, num_kv_heads_x2 // pack, pack, head_dim_padded)
    return kv


@triton.jit
def _tanh_safe(x):
    """Overflow-safe tanh(x) computed via exp2(-2 * log2(e) * |x|)."""
    NEG_TWO_LOG2E: tl.constexpr = -2.8853900817779268
    ax = tl.abs(x)
    z = tl.math.exp2(NEG_TWO_LOG2E * ax)
    t = (1.0 - z) / (1.0 + z)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _rpa_v3_attn_fwd(
    q_ptr,
    kv_ptr,
    block_tables_ptr,
    kv_lens_ptr,
    cu_q_lens_ptr,
    distribution_ptr,
    sink_ptr,
    softmax_scale,
    logits_soft_cap,
    sliding_window,
    q_scale,
    k_scale,
    v_scale,
    head_dim,
    q_stride_m,
    q_stride_h,
    q_stride_d,
    kv_stride_p,
    kv_stride_s,
    kv_stride_c,
    kv_stride_d,
    bt_stride_s,
    bt_stride_p,
    o_stride_m,
    o_stride_h,
    o_stride_d,
    o_ptr,
    NUM_REPEATS: tl.constexpr,
    TOTAL_TOKENS: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    PAGES_PER_SEQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_NPAGES: tl.constexpr,
    KV_BLOCK_TOKENS: tl.constexpr,
    KV_BLOCK_TOKENS_PADDED: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    KV_PAIR_IN_HEAD_DIM: tl.constexpr,
    USE_FP32_IEEE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_SLIDING: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_K_SCALE: tl.constexpr,
    HAS_V_SCALE: tl.constexpr,
):
    """Ragged paged attention v3 forward Triton kernel."""
    pid_qb = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)

    num_seqs = tl.load(distribution_ptr + 2).to(tl.int32)
    if pid_s >= num_seqs:
        return

    q_start = tl.load(cu_q_lens_ptr + pid_s).to(tl.int32)
    q_end = tl.load(cu_q_lens_ptr + pid_s + 1).to(tl.int32)
    if (q_start < 0) | (q_end > TOTAL_TOKENS) | (q_end <= q_start):
        return
    q_len = q_end - q_start
    if pid_qb * BLOCK_M >= q_len:
        return

    kv_len = tl.load(kv_lens_ptr + pid_s).to(tl.int64)
    if kv_len <= 0:
        return
    # Cap reads only: rebasing the query would change both causal and sliding-window bounds.
    context_len = kv_len - q_len
    read_limit = tl.minimum(kv_len, PAGES_PER_SEQ * PAGE_SIZE)

    qpos_lo = pid_qb * BLOCK_M
    qpos_hi = tl.minimum(qpos_lo + BLOCK_M - 1, q_len - 1)
    offs_m = qpos_lo + tl.arange(0, BLOCK_M)
    row_mask = offs_m < q_len

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_d64 = offs_d.to(tl.int64)
    d_mask = offs_d < head_dim

    pid_h64 = pid_h.to(tl.int64)
    q_tok64 = tl.where(row_mask, q_start.to(tl.int64) + offs_m, 0)
    q_ptrs = q_ptr + q_tok64[:, None] * q_stride_m + pid_h64 * q_stride_h + offs_d64[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=row_mask[:, None] & d_mask[None, :], other=0.0)
    if HAS_Q_SCALE:
        q = (q.to(tl.float32) / q_scale).to(kv_ptr.dtype.element_ty)
    elif q.dtype != kv_ptr.dtype.element_ty:
        q = q.to(kv_ptr.dtype.element_ty)

    kv_head = pid_h // NUM_REPEATS
    kv_head64 = kv_head.to(tl.int64)
    if KV_PAIR_IN_HEAD_DIM:
        k_c_off = kv_head64 * kv_stride_c
        v_c_off = kv_head64 * kv_stride_c
        v_d_offs64 = (offs_d + head_dim).to(tl.int64) * kv_stride_d
    else:
        k_c_off = (2 * kv_head64) * kv_stride_c
        v_c_off = (2 * kv_head64 + 1) * kv_stride_c
        v_d_offs64 = offs_d64 * kv_stride_d
    k_d_offs64 = offs_d64 * kv_stride_d

    row_idx = tl.where(row_mask, context_len + offs_m, 0)
    if HAS_SLIDING:
        left_bound = tl.maximum(row_idx - sliding_window + 1, 0)
    else:
        left_bound = tl.zeros([BLOCK_M], tl.int32)

    if HAS_SINK:
        sink_val = tl.load(sink_ptr + pid_h).to(tl.float32)
        m = tl.full([BLOCK_M], sink_val, tl.float32)
        l = tl.full([BLOCK_M], 1.0, tl.float32)
    else:
        m = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], tl.float32)

    max_kv = tl.minimum(context_len + qpos_hi + 1, read_limit)
    end_pages = ((tl.maximum(max_kv, 0) + PAGE_SIZE - 1) // PAGE_SIZE).to(tl.int32)
    if HAS_SLIDING:
        min_key = tl.maximum(context_len + qpos_lo - sliding_window + 1, 0)
        start_page = tl.minimum(min_key // PAGE_SIZE, end_pages).to(tl.int32)
    else:
        start_page = 0

    offs_k = tl.arange(0, KV_BLOCK_TOKENS_PADDED).to(tl.int32)
    in_tile = offs_k < KV_BLOCK_TOKENS
    bt_row_base = pid_s.to(tl.int64) * bt_stride_s

    for page_base in range(start_page, end_pages, BLOCK_NPAGES):
        kv_pos = page_base.to(tl.int64) * PAGE_SIZE + offs_k
        page_idx = page_base + (offs_k // PAGE_SIZE)
        off_in_page = (offs_k % PAGE_SIZE).to(tl.int64)

        bt_mask = in_tile & (page_idx >= 0) & (page_idx < PAGES_PER_SEQ) & (kv_pos < read_limit)
        safe_idx = tl.where(bt_mask, page_idx, 0).to(tl.int64)
        bt_ptrs = block_tables_ptr + bt_row_base + safe_idx * bt_stride_p
        page_id = tl.load(bt_ptrs, mask=bt_mask, other=-1).to(tl.int64)
        # Missing pages must contribute neither values nor softmax mass.
        kv_valid = bt_mask & (page_id >= 0) & (page_id < NUM_PAGES)
        safe_page = tl.where(kv_valid, page_id, 0)
        base_page = kv_ptr + safe_page[:, None] * kv_stride_p + off_in_page[:, None] * kv_stride_s
        k_ptrs = base_page + k_c_off + k_d_offs64[None, :]
        v_ptrs = base_page + v_c_off + v_d_offs64[None, :]

        kv_load_mask = kv_valid[:, None] & d_mask[None, :]
        k_block = tl.load(k_ptrs, mask=kv_load_mask, other=0.0)
        v_block = tl.load(v_ptrs, mask=kv_load_mask, other=0.0)

        if USE_FP32_IEEE:
            logits = tl.dot(q, tl.trans(k_block), input_precision="ieee", out_dtype=tl.float32) * softmax_scale
        else:
            logits = tl.dot(q, tl.trans(k_block), out_dtype=tl.float32) * softmax_scale
        if HAS_K_SCALE:
            logits = logits * k_scale
        if HAS_Q_SCALE:
            logits = logits * q_scale
        if HAS_SOFTCAP:
            logits = logits_soft_cap * _tanh_safe(logits / logits_soft_cap)

        allowed = (kv_pos[None, :] <= row_idx[:, None]) & (kv_pos[None, :] >= left_bound[:, None])
        mask = row_mask[:, None] & kv_valid[None, :] & allowed
        logits_masked = tl.where(mask, logits, float("-inf"))

        block_max = tl.max(logits_masked, axis=1)
        has_any = block_max > float("-inf")
        new_m = tl.where(has_any, tl.maximum(m, block_max), m)
        exp_m = tl.where(has_any & (m > float("-inf")), tl.exp(m - new_m), tl.where(has_any, 0.0, 1.0))

        exp_logits = tl.where(mask, tl.exp(tl.where(mask, logits - new_m[:, None], float("-inf"))), 0.0)
        l = exp_m * l + tl.sum(exp_logits, axis=1)

        if USE_FP32_IEEE:
            pv = tl.dot(exp_logits.to(v_block.dtype), v_block, input_precision="ieee", out_dtype=tl.float32)
        else:
            pv = tl.dot(exp_logits.to(v_block.dtype), v_block, out_dtype=tl.float32)

        acc = exp_m[:, None] * acc + pv
        m = new_m

    l_safe = tl.where(l > 0.0, l, 1.0)
    out = acc / l_safe[:, None]
    if HAS_V_SCALE:
        out = out * v_scale

    o_ptrs = o_ptr + q_tok64[:, None] * o_stride_m + pid_h64 * o_stride_h + offs_d64[None, :] * o_stride_d
    tl.store(o_ptrs, out.to(o_ptr.dtype.element_ty), mask=row_mask[:, None] & d_mask[None, :])


@triton.jit
def _grouped_gqa_kv_write(
    keys_ptr,
    values_ptr,
    in_kv_ptr,
    kv_lens_ptr,
    block_tables_ptr,
    query_start_loc_ptr,
    distribution_ptr,
    out_kv_ptr,
    TOTAL_TOKENS: tl.constexpr,
    MAX_NUM_SEQS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    COMBINED_HEADS: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    PAGES_PER_SEQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_HEAD_DIM_PADDED: tl.constexpr,
    BLOCK_D_PADDED: tl.constexpr,
    KV_PAIR_IN_HEAD_DIM: tl.constexpr,
):
    """In-place aliased Triton KV-cache scatter for pure-decode batches.

    Bitwise identical to ``_kv_update_scatter`` for the 5D packed RPA v3 layout
    ``[num_pages, page_size, hx2_per_pack, pack, head_dim_padded]`` (for BF16/FP16
    interleaved: ``[num_pages, page_size, num_kv_heads, 2, head_dim_padded]``,
    with dim 2 = kv_head and dim 3 = (K, V) pair). Inactive sequences, padding
    tokens, and out-of-range page/slot indices are dropped untouched.
    """
    seq = tl.program_id(0)
    ch = tl.program_id(1)

    num_seqs = tl.load(distribution_ptr + 2).to(tl.int32)
    num_seqs = tl.minimum(tl.maximum(num_seqs, 0), MAX_NUM_SEQS)
    if seq >= num_seqs:
        return

    active_tokens = tl.load(query_start_loc_ptr + num_seqs).to(tl.int32)
    q_start = tl.load(query_start_loc_ptr + seq).to(tl.int32)
    q_end = tl.load(query_start_loc_ptr + seq + 1).to(tl.int32)
    if (q_start < 0) | (q_start >= active_tokens) | (q_start >= q_end) | (q_end > TOTAL_TOKENS):
        return

    kv_len = tl.load(kv_lens_ptr + seq).to(tl.int64)
    if kv_len <= 0:
        return
    # Pure-decode guarantees q_end == q_start + 1 so pos_in_kv == kv_len - 1.
    pos_in_kv = kv_len - (q_end.to(tl.int64) - q_start.to(tl.int64))
    if (pos_in_kv < 0) | (pos_in_kv >= kv_len):
        return

    page_idx_in_seq = pos_in_kv // PAGE_SIZE
    if (page_idx_in_seq < 0) | (page_idx_in_seq >= PAGES_PER_SEQ):
        return
    page_offset = pos_in_kv - page_idx_in_seq * PAGE_SIZE
    physical_page = tl.load(block_tables_ptr + seq.to(tl.int64) * PAGES_PER_SEQ + page_idx_in_seq).to(tl.int64)
    if (physical_page < 0) | (physical_page >= NUM_PAGES):
        return

    slot64 = physical_page * PAGE_SIZE + page_offset
    tok64 = q_start.to(tl.int64)
    ch64 = ch.to(tl.int64)

    if KV_PAIR_IN_HEAD_DIM:
        # Layout: [slot, ch, 128] where 0..63 is K and 64..127 is V (head_dim == 64).
        dst_slot = (slot64 * COMBINED_HEADS + ch64) * KV_HEAD_DIM_PADDED
        if ch < NUM_KV_HEADS:
            offs_h = tl.arange(0, 64)
            offs_h64 = offs_h.to(tl.int64)
            src_off = (tok64 * NUM_KV_HEADS + ch64) * HEAD_DIM + offs_h64
            k_vec = tl.load(keys_ptr + src_off)
            v_vec = tl.load(values_ptr + src_off)
            tl.store(out_kv_ptr + dst_slot + offs_h64, k_vec)
            tl.store(out_kv_ptr + dst_slot + HEAD_DIM + offs_h64, v_vec)
        else:
            offs_pad = tl.arange(0, 128).to(tl.int64)
            tl.store(out_kv_ptr + dst_slot + offs_pad, tl.zeros((128,), dtype=out_kv_ptr.dtype.element_ty))
    else:
        # Interleaved layout: [slot, kv_head, K/V, head_dim_padded].
        offs_d = tl.arange(0, BLOCK_D_PADDED)
        offs_d64 = offs_d.to(tl.int64)
        d_src_mask = offs_d < HEAD_DIM
        d_dst_mask = offs_d < KV_HEAD_DIM_PADDED
        src_off = (tok64 * NUM_KV_HEADS + ch64) * HEAD_DIM + offs_d64
        k_vec = tl.load(keys_ptr + src_off, mask=d_src_mask, other=0.0)
        v_vec = tl.load(values_ptr + src_off, mask=d_src_mask, other=0.0)
        dst_base = (slot64 * COMBINED_HEADS + 2 * ch64) * KV_HEAD_DIM_PADDED + offs_d64
        tl.store(out_kv_ptr + dst_base, k_vec, mask=d_dst_mask)
        tl.store(out_kv_ptr + dst_base + KV_HEAD_DIM_PADDED, v_vec, mask=d_dst_mask)


@triton.jit
def _grouped_gqa_decode(
    q_ptr,
    kv_ptr,
    tables_ptr,
    lens_ptr,
    starts_ptr,
    distribution_ptr,
    sink_ptr,
    softmax_scale,
    logits_soft_cap,
    sliding_window,
    out_ptr,
    partial_m_ptr,
    partial_l_ptr,
    TOTAL_TOKENS: tl.constexpr,
    MAX_NUM_SEQS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COMBINED_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_HEAD_DIM_PADDED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    PAGES_PER_SEQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    KV_PAIR_IN_HEAD_DIM: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_SLIDING: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    """Grouped GQA decode kernel with arbitrary GQA ratio and adaptive split-K.

    One CTA owns ``(seq, kv_head, split_id)``, packing all ``GQA_RATIO`` query heads
    of ``kv_head`` into the M dimension (padded to ``BLOCK_H = max(16, next_pow2(GQA_RATIO))``)
    so both ``QK^T`` and ``PV`` execute on BF16/FP16 Tensor Cores while reading each
    KV page once per KV head.
    """
    LOG2E: tl.constexpr = 1.4426950408889634

    seq = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head64 = kv_head.to(tl.int64)

    active = tl.load(distribution_ptr + 2).to(tl.int32)
    active = tl.minimum(tl.maximum(active, 0), MAX_NUM_SEQS)

    offs_h = tl.arange(0, BLOCK_H)
    h_mask = offs_h < GQA_RATIO
    q_heads = kv_head * GQA_RATIO + offs_h
    q_heads64 = q_heads.to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    offs_d64 = offs_d.to(tl.int64)
    q_mask = h_mask[:, None] & d_mask[None, :]

    if NUM_SPLITS == 1:
        # Explicitly zero unowned leading/trailing padding tokens so zeroed_outputs is unneeded.
        a_start = tl.minimum(tl.maximum(tl.load(starts_ptr).to(tl.int32), 0), TOTAL_TOKENS)
        a_end = tl.minimum(tl.maximum(tl.load(starts_ptr + active).to(tl.int32), a_start), TOTAL_TOKENS)
        if (a_start > 0) | (a_end < TOTAL_TOKENS):
            zeros_o = tl.zeros((BLOCK_H, BLOCK_D), dtype=out_ptr.dtype.element_ty)
            tok_l = seq
            while tok_l < a_start:
                z_off = (tok_l.to(tl.int64) * NUM_Q_HEADS + q_heads64[:, None]) * HEAD_DIM + offs_d64[None, :]
                tl.store(out_ptr + z_off, zeros_o, mask=q_mask)
                tok_l += MAX_NUM_SEQS
            tok_r = a_end + seq
            while tok_r < TOTAL_TOKENS:
                z_off = (tok_r.to(tl.int64) * NUM_Q_HEADS + q_heads64[:, None]) * HEAD_DIM + offs_d64[None, :]
                tl.store(out_ptr + z_off, zeros_o, mask=q_mask)
                tok_r += MAX_NUM_SEQS

    if seq >= active:
        return

    token = tl.load(starts_ptr + seq).to(tl.int64)
    if (token < 0) | (token >= TOTAL_TOKENS):
        return

    q_offsets = (token * NUM_Q_HEADS + q_heads64[:, None]) * HEAD_DIM + offs_d64[None, :]

    kv_len_raw = tl.load(lens_ptr + seq).to(tl.int64)
    if kv_len_raw <= 0:
        if NUM_SPLITS == 1:
            tl.store(out_ptr + q_offsets, tl.zeros((BLOCK_H, BLOCK_D), dtype=out_ptr.dtype.element_ty), mask=q_mask)
        return

    # Cap reads only: rebasing the query would change sliding-window bounds.
    read_limit = tl.minimum(kv_len_raw, PAGES_PER_SEQ * PAGE_SIZE)
    if HAS_SLIDING:
        left_bound = tl.maximum(kv_len_raw - sliding_window, 0)
    else:
        left_bound = tl.zeros((), dtype=tl.int64)

    start_tile = (left_bound // BLOCK_N).to(tl.int32)
    end_tile = ((read_limit + BLOCK_N - 1) // BLOCK_N).to(tl.int32)
    total_tiles = tl.maximum(end_tile - start_tile, 0)

    if NUM_SPLITS > 1:
        if total_tiles <= 0:
            return
        tiles_per_split = tl.maximum((total_tiles + NUM_SPLITS - 1) // NUM_SPLITS, 1)
        split_tile_start = start_tile + split_id * tiles_per_split
        if split_tile_start >= end_tile:
            return
        split_tile_end = tl.minimum(split_tile_start + tiles_per_split, end_tile)
    else:
        split_tile_start = start_tile
        split_tile_end = end_tile

    if GQA_RATIO == BLOCK_H and HEAD_DIM == BLOCK_D:
        q = tl.load(q_ptr + q_offsets)
    else:
        q = tl.load(q_ptr + q_offsets, mask=q_mask, other=0.0)

    if not HAS_SOFTCAP:
        # Fold softmax_scale * LOG2E into Q once before the K/V loop.
        q = (q.to(tl.float32) * (softmax_scale * LOG2E)).to(kv_ptr.dtype.element_ty)
    elif q.dtype != kv_ptr.dtype.element_ty:
        q = q.to(kv_ptr.dtype.element_ty)

    if HAS_SINK and (NUM_SPLITS == 1 or split_id == 0):
        m = tl.load(sink_ptr + q_heads, mask=h_mask, other=float("-inf")).to(tl.float32) * LOG2E
        denom = tl.where(h_mask, 1.0, 0.0)
    else:
        m = tl.full((BLOCK_H,), float("-inf"), tl.float32)
        denom = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    table = tables_ptr + seq.to(tl.int64) * PAGES_PER_SEQ
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)

    for tile_idx in range(split_tile_start, split_tile_end):
        base = tile_idx.to(tl.int64) * BLOCK_N
        pos = base + offs_n
        live = pos < read_limit
        if HAS_SLIDING:
            live = live & (pos >= left_bound)

        if PAGE_SIZE >= BLOCK_N and PAGE_SIZE % BLOCK_N == 0:
            logical = base // PAGE_SIZE
            b_in = (logical >= 0) & (logical < PAGES_PER_SEQ)
            p0 = tl.load(table + tl.where(b_in, logical, 0), mask=b_in, other=-1).to(tl.int64)
            p_valid = b_in & (p0 >= 0) & (p0 < NUM_PAGES)
            valid = live & p_valid
            slot = tl.where(p_valid, p0, 0) * PAGE_SIZE + (base % PAGE_SIZE) + offs_n
        elif BLOCK_N == 2 * PAGE_SIZE:
            b0 = tile_idx.to(tl.int64) * 2
            b1 = b0 + 1
            b0_in = (b0 >= 0) & (b0 < PAGES_PER_SEQ)
            b1_in = (b1 >= 0) & (b1 < PAGES_PER_SEQ) & ((base + PAGE_SIZE) < read_limit)
            p0 = tl.load(table + tl.where(b0_in, b0, 0), mask=b0_in, other=-1).to(tl.int64)
            p1 = tl.load(table + tl.where(b1_in, b1, 0), mask=b1_in, other=-1).to(tl.int64)
            is_first = offs_n < PAGE_SIZE
            page_id = tl.where(is_first, p0, p1)
            valid = live & (page_id >= 0) & (page_id < NUM_PAGES)
            off_in_page = tl.where(is_first, offs_n, offs_n - PAGE_SIZE)
            slot = tl.where(valid, page_id, 0) * PAGE_SIZE + off_in_page
        elif BLOCK_N == 4 * PAGE_SIZE:
            b0 = tile_idx.to(tl.int64) * 4
            b1 = b0 + 1
            b2 = b0 + 2
            b3 = b0 + 3
            b0_in = (b0 >= 0) & (b0 < PAGES_PER_SEQ)
            b1_in = (b1 >= 0) & (b1 < PAGES_PER_SEQ) & ((base + PAGE_SIZE) < read_limit)
            b2_in = (b2 >= 0) & (b2 < PAGES_PER_SEQ) & ((base + 2 * PAGE_SIZE) < read_limit)
            b3_in = (b3 >= 0) & (b3 < PAGES_PER_SEQ) & ((base + 3 * PAGE_SIZE) < read_limit)
            p0 = tl.load(table + tl.where(b0_in, b0, 0), mask=b0_in, other=-1).to(tl.int64)
            p1 = tl.load(table + tl.where(b1_in, b1, 0), mask=b1_in, other=-1).to(tl.int64)
            p2 = tl.load(table + tl.where(b2_in, b2, 0), mask=b2_in, other=-1).to(tl.int64)
            p3 = tl.load(table + tl.where(b3_in, b3, 0), mask=b3_in, other=-1).to(tl.int64)
            p01 = tl.where(offs_n < PAGE_SIZE, p0, p1)
            p23 = tl.where(offs_n < 3 * PAGE_SIZE, p2, p3)
            page_id = tl.where(offs_n < 2 * PAGE_SIZE, p01, p23)
            valid = live & (page_id >= 0) & (page_id < NUM_PAGES)
            off_in_page = offs_n % PAGE_SIZE
            slot = tl.where(valid, page_id, 0) * PAGE_SIZE + off_in_page
        else:
            logical = pos // PAGE_SIZE
            b_in = live & (logical >= 0) & (logical < PAGES_PER_SEQ)
            page_id = tl.load(table + tl.where(b_in, logical, 0), mask=b_in, other=-1).to(tl.int64)
            valid = b_in & (page_id >= 0) & (page_id < NUM_PAGES)
            slot = tl.where(valid, page_id, 0) * PAGE_SIZE + (pos % PAGE_SIZE)

        if KV_PAIR_IN_HEAD_DIM:
            base_off = (slot[:, None] * COMBINED_HEADS + kv_head64) * KV_HEAD_DIM_PADDED + offs_d64[None, :]
            v_off = base_off + HEAD_DIM
        else:
            base_off = (slot[:, None] * COMBINED_HEADS + 2 * kv_head64) * KV_HEAD_DIM_PADDED + offs_d64[None, :]
            v_off = base_off + KV_HEAD_DIM_PADDED

        if HEAD_DIM == BLOCK_D:
            k = tl.load(kv_ptr + base_off, mask=valid[:, None], other=0.0)
            v = tl.load(kv_ptr + v_off, mask=valid[:, None], other=0.0)
        else:
            kv_mask = valid[:, None] & d_mask[None, :]
            k = tl.load(kv_ptr + base_off, mask=kv_mask, other=0.0)
            v = tl.load(kv_ptr + v_off, mask=kv_mask, other=0.0)

        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        if HAS_SOFTCAP:
            scores = _tanh_safe((scores * softmax_scale) / logits_soft_cap) * logits_soft_cap * LOG2E
        scores = tl.where(valid[None, :], scores, float("-inf"))

        m_blk = tl.max(scores, axis=1)
        has_any = m_blk > float("-inf")
        new_m = tl.where(has_any, tl.maximum(m, m_blk), m)
        rescale_cond = has_any & (m > float("-inf"))
        alpha = tl.where(
            rescale_cond,
            tl.math.exp2(tl.where(rescale_cond, m - new_m, 0.0)),
            tl.where(has_any, 0.0, 1.0),
        )
        p = tl.where(
            valid[None, :],
            tl.math.exp2(tl.where(valid[None, :], scores - new_m[:, None], float("-inf"))),
            0.0,
        )
        denom = denom * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
        m = new_m

    if NUM_SPLITS == 1:
        result = acc / tl.where(denom > 0.0, denom, 1.0)[:, None]
        if GQA_RATIO == BLOCK_H and HEAD_DIM == BLOCK_D:
            tl.store(out_ptr + q_offsets, result.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + q_offsets, result.to(out_ptr.dtype.element_ty), mask=q_mask)
    else:
        seq64 = seq.to(tl.int64)
        split64 = split_id.to(tl.int64)
        p_out_off = (
            (seq64 * NUM_Q_HEADS + q_heads64[:, None]) * (NUM_SPLITS * BLOCK_D) + split64 * BLOCK_D + offs_d64[None, :]
        )
        tl.store(out_ptr + p_out_off, acc, mask=q_mask)
        p_ml_off = (seq64 * NUM_Q_HEADS + q_heads64) * NUM_SPLITS + split64
        tl.store(partial_m_ptr + p_ml_off, m, mask=h_mask)
        tl.store(partial_l_ptr + p_ml_off, denom, mask=h_mask)


@triton.jit
def _grouped_gqa_splitk_reduce(
    partial_out_ptr,
    partial_m_ptr,
    partial_l_ptr,
    lens_ptr,
    starts_ptr,
    distribution_ptr,
    sliding_window,
    out_ptr,
    MAX_NUM_SEQS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGES_PER_SEQ: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_SPLITS_PADDED: tl.constexpr,
    HAS_SLIDING: tl.constexpr,
):
    """Fuse split-K partial accumulators into final output and zero padding rows."""
    tok = tl.program_id(0)
    head = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK_D)
    offs_d64 = offs_d.to(tl.int64)
    d_mask = offs_d < HEAD_DIM
    out_off = (tok.to(tl.int64) * NUM_Q_HEADS + head.to(tl.int64)) * HEAD_DIM + offs_d64

    active = tl.minimum(tl.maximum(tl.load(distribution_ptr + 2).to(tl.int32), 0), MAX_NUM_SEQS)
    active_start = tl.load(starts_ptr).to(tl.int32)
    active_end = tl.load(starts_ptr + active).to(tl.int32)
    if (tok < active_start) | (tok >= active_end):
        tl.store(out_ptr + out_off, tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty), mask=d_mask)
        return

    seq = tok - active_start
    kv_len_raw = tl.load(lens_ptr + seq).to(tl.int64)
    if kv_len_raw <= 0:
        tl.store(out_ptr + out_off, tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty), mask=d_mask)
        return

    read_limit = tl.minimum(kv_len_raw, PAGES_PER_SEQ * PAGE_SIZE)
    if HAS_SLIDING:
        left_bound = tl.maximum(kv_len_raw - sliding_window, 0)
    else:
        left_bound = tl.zeros((), dtype=tl.int64)

    start_tile = (left_bound // BLOCK_N).to(tl.int32)
    end_tile = ((read_limit + BLOCK_N - 1) // BLOCK_N).to(tl.int32)
    total_tiles = tl.maximum(end_tile - start_tile, 0)
    if total_tiles <= 0:
        tl.store(out_ptr + out_off, tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty), mask=d_mask)
        return

    tiles_per_split = tl.maximum((total_tiles + NUM_SPLITS - 1) // NUM_SPLITS, 1)
    act_splits = tl.minimum((total_tiles + tiles_per_split - 1) // tiles_per_split, NUM_SPLITS)

    offs_s = tl.arange(0, NUM_SPLITS_PADDED)
    s_mask = (offs_s < act_splits) & (offs_s < NUM_SPLITS)
    offs_s64 = offs_s.to(tl.int64)

    base_ml = (seq.to(tl.int64) * NUM_Q_HEADS + head.to(tl.int64)) * NUM_SPLITS + offs_s64
    m_s = tl.load(partial_m_ptr + base_ml, mask=s_mask, other=float("-inf"))
    l_s = tl.load(partial_l_ptr + base_ml, mask=s_mask, other=0.0)
    m_all = tl.max(m_s, axis=0)

    valid_s = s_mask & (m_s > float("-inf")) & (m_all > float("-inf"))
    scale_s = tl.where(
        valid_s,
        tl.math.exp2(tl.where(valid_s, m_s - m_all, float("-inf"))),
        0.0,
    )
    l_all = tl.sum(l_s * scale_s, axis=0)

    base_out = (
        (seq.to(tl.int64) * NUM_Q_HEADS + head.to(tl.int64)) * (NUM_SPLITS * BLOCK_D)
        + offs_s64[:, None] * BLOCK_D
        + offs_d64[None, :]
    )
    acc_s = tl.load(partial_out_ptr + base_out, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
    acc_all = tl.sum(acc_s * scale_s[:, None], axis=0)
    out = tl.where(l_all > 0.0, acc_all / tl.where(l_all > 0.0, l_all, 1.0), 0.0)
    tl.store(out_ptr + out_off, out.to(out_ptr.dtype.element_ty), mask=d_mask)


def _contig_strides_3(shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Compute contiguous strides for a 3D tensor shape (M, H, D)."""
    _m, h, d = map(int, shape)
    return (h * d, d, 1)


def _contig_strides_4(shape: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Compute contiguous strides for a 4D tensor shape (P, S, C, D)."""
    _p, s, c, d = map(int, shape)
    return (s * c * d, c * d, d, 1)


def _select_grouped_gqa_schedule(
    *,
    max_num_seqs: int,
    num_kv_heads: int,
    pages_per_seq: int,
    page_size: int,
    block_h: int,
    block_d: int,
) -> tuple[int, int]:
    """Select ``(block_n, num_splits)`` for B300 occupancy and split-K parallelism."""
    max_kv_tokens = pages_per_seq * page_size
    large_batch_low_ctas = max_num_seqs >= 64 and max_num_seqs * num_kv_heads <= 256
    if large_batch_low_ctas and block_d <= 128 and block_h <= 16:
        block_n = 64
    else:
        block_n = 32

    if max_kv_tokens <= 64 or max_num_seqs >= 64:
        raw_splits = 1
    elif max_num_seqs <= 2:
        raw_splits = 16
    elif max_num_seqs <= 8:
        raw_splits = 8
    elif max_num_seqs <= 32:
        raw_splits = 4
    else:
        raw_splits = 2

    max_useful_splits = max(1, (max_kv_tokens + block_n - 1) // block_n)
    num_splits = min(raw_splits, max_useful_splits)
    return block_n, num_splits


def _kv_update_scatter(
    *,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    kv_pair_in_head_dim: bool,
) -> jax.Array:
    """Scatter only active key-value pairs into the paged KV cache.

    Padded tokens beyond ``query_start_loc[distribution[2]]`` (or belonging to
    inactive sequences ``s >= distribution[2]``) are mapped to an out-of-bounds
    page and dropped via ``lax.GatherScatterMode.FILL_OR_DROP``, preventing any
    cache slot corruption.
    """
    total_tokens, _num_kv_heads, _head_dim = map(int, keys.shape)
    num_pages, page_size, _hx2_per_pack, _pack, head_dim_padded = map(int, kv_cache.shape)

    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs

    merged_kv = _merge_kv(
        keys,
        values,
        head_dim_padded=head_dim_padded,
        kv_pair_in_head_dim=kv_pair_in_head_dim,
    )

    num_seqs = jnp.clip(distribution[2], jnp.int32(0), jnp.int32(max_num_seqs))
    active_tokens = query_start_loc[num_seqs]

    t_idx = jnp.arange(total_tokens, dtype=jnp.int32)
    s_idx = jnp.searchsorted(query_start_loc, t_idx, side="right") - jnp.int32(1)
    s_idx_clipped = jnp.clip(s_idx, jnp.int32(0), jnp.int32(max_num_seqs - 1))

    q_start = query_start_loc[s_idx_clipped]
    q_end = query_start_loc[s_idx_clipped + 1]
    kv_len = jnp.maximum(kv_lens[s_idx_clipped], 0)
    # Saturate inactive offsets before arithmetic, even for an INT32_MAX context.
    pos_in_kv = kv_len - (jnp.maximum(q_end, t_idx) - t_idx)
    page_idx_in_seq, page_offset = jnp.divmod(jnp.maximum(pos_in_kv, 0), jnp.int32(page_size))
    safe_idx = jnp.minimum(page_idx_in_seq, pages_per_seq - 1)
    physical_page = block_tables.reshape(max_num_seqs, pages_per_seq)[s_idx_clipped, safe_idx]

    token_valid = (
        (t_idx < active_tokens)
        & (s_idx >= jnp.int32(0))
        & (s_idx < num_seqs)
        & (q_start >= 0)
        & (q_start <= t_idx)
        & (t_idx < q_end)
        & (q_end <= total_tokens)
        & (pos_in_kv >= jnp.int32(0))
        & (pos_in_kv < kv_len)
        & (page_idx_in_seq >= jnp.int32(0))
        & (page_idx_in_seq < jnp.int32(pages_per_seq))
        & (physical_page >= jnp.int32(0))
        & (physical_page < jnp.int32(num_pages))
    )

    # Keep page and offset separate: a flattened slot or its drop sentinel can wrap int32.
    scatter_page = jnp.where(token_valid, physical_page, jnp.int32(num_pages))
    scatter_idx = jnp.stack((scatter_page, page_offset), axis=1)
    dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(1, 2, 3),
        inserted_window_dims=(0, 1),
        scatter_dims_to_operand_dims=(0, 1),
    )
    return lax.scatter(
        kv_cache,
        scatter_idx,
        merged_kv,
        dnums,
        mode=lax.GatherScatterMode.FILL_OR_DROP,
    )


def ragged_paged_attention_triton(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    softmax_aux: jax.Array | None = None,
    *,
    softmax_scale: float = 1.0,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    tile_m: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute ragged paged attention v3 with inline KV cache update."""
    del vmem_limit_bytes

    if softmax_scale is None:
        softmax_scale = queries.shape[-1] ** -0.5

    if queries.ndim != 3 or keys.ndim != 3 or values.ndim != 3:
        raise ValueError("queries/keys/values must be rank-3 arrays")
    if keys.shape != values.shape:
        raise ValueError("keys and values must have the same shape")
    if queries.shape[0] != keys.shape[0] or queries.shape[2] != keys.shape[2]:
        raise ValueError("queries/keys/values must agree on (total_tokens, head_dim)")
    if kv_cache.ndim != 5:
        raise ValueError("kv_cache must be rank-5")
    if kv_lens.dtype != jnp.int32 or block_tables.dtype != jnp.int32 or query_start_loc.dtype != jnp.int32:
        raise ValueError("kv_lens/block_tables/query_start_loc must be int32")
    if query_start_loc.shape != (kv_lens.shape[0] + 1,):
        raise ValueError("query_start_loc must have shape (max_num_seqs + 1,)")
    if distribution.dtype != jnp.int32 or distribution.shape != (3,):
        raise ValueError("distribution must be int32 with shape (3,)")
    if kv_cache.dtype != keys.dtype:
        raise ValueError("kv_cache dtype must match keys/values dtype for the Triton implementation")

    total_tokens, num_q_heads, head_dim = map(int, queries.shape)
    _num_pages, page_size, hx2_per_pack, pack, head_dim_padded = map(int, kv_cache.shape)
    max_num_seqs = int(kv_lens.shape[0])
    if not (max_num_seqs and total_tokens and _num_pages and page_size and block_tables.shape[0]):
        return jnp.zeros_like(queries), kv_cache
    if int(block_tables.shape[0]) % max_num_seqs != 0:
        raise ValueError("block_tables length must be divisible by max_num_seqs")
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs
    if max(_num_pages, page_size, pages_per_seq, max_num_seqs, total_tokens) > 2**31 - 1:
        raise ValueError("RPA v3 page, offset and token indices and the scatter drop sentinel must fit int32")

    num_kv_heads = int(keys.shape[1])
    if num_q_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    num_repeats = num_q_heads // num_kv_heads

    combined_heads = hx2_per_pack * pack
    expected_pack = _dtype_packing(kv_cache.dtype)
    if pack != expected_pack:
        raise ValueError(f"kv_cache packing mismatch: got pack={pack}, expected={expected_pack}")
    if page_size % pack != 0:
        raise ValueError("page_size must be divisible by kv_packing")

    expected_h64 = _align_to(num_kv_heads, pack)
    expected_interleaved = _align_to(num_kv_heads * 2, pack)
    kv_pair_in_head_dim = head_dim == 64 and combined_heads == expected_h64
    if not kv_pair_in_head_dim and combined_heads != expected_interleaved:
        raise ValueError(
            f"kv_cache head packing mismatch: combined_heads={combined_heads}, "
            f"expected={expected_h64 if head_dim == 64 else expected_interleaved} "
            f"(num_kv_heads={num_kv_heads}, head_dim={head_dim}, pack={pack})"
        )
    if head_dim_padded < head_dim or head_dim_padded != _align_to(head_dim, 128):
        raise ValueError("kv_cache head_dim_padded must equal align_to(head_dim, 128)")

    use_fp32_ieee = kv_cache.dtype == jnp.float32
    raw_block_m = (64 if use_fp32_ieee else 128) if num_queries_per_block is None else int(num_queries_per_block)
    block_m = max(triton.next_power_of_2(raw_block_m), 16)

    raw_block_npages = (4 if use_fp32_ieee else 16) if num_kv_pages_per_block is None else int(num_kv_pages_per_block)
    block_npages = max(1, min(pages_per_seq, raw_block_npages, 32))

    block_dmodel = max(triton.next_power_of_2(head_dim), 16)
    kv_block_tokens = block_npages * page_size
    kv_block_tokens_padded = max(triton.next_power_of_2(kv_block_tokens), 16)
    if use_fp32_ieee and num_kv_pages_per_block is None:
        while block_npages > 1 and kv_block_tokens_padded * block_dmodel > 8192:
            block_npages = max(1, block_npages // 2)
            kv_block_tokens = block_npages * page_size
            kv_block_tokens_padded = max(triton.next_power_of_2(kv_block_tokens), 16)

    if head_dim < 16:
        raise ValueError(f"ragged_page_attention_v3 (triton) requires head_dim>=16; got head_dim={head_dim}.")

    q_sm, q_sh, q_sd = _contig_strides_3(queries.shape)
    kv_sp, kv_ss, kv_sc, kv_sd = _contig_strides_4((_num_pages, page_size, combined_heads, head_dim_padded))
    bt_ss, bt_sp = pages_per_seq, 1
    o_sm, o_sh, o_sd = _contig_strides_3(queries.shape)

    qblocks_max = math.ceil(total_tokens / block_m)

    has_sink = softmax_aux is not None
    if softmax_aux is None:
        softmax_aux_arr = jnp.zeros((1,), dtype=jnp.float32)
    else:
        if softmax_aux.shape != (num_q_heads,):
            raise ValueError("softmax_aux must have shape (num_q_heads,)")
        softmax_aux_arr = softmax_aux.astype(jnp.float32)

    has_sliding = sliding_window is not None and int(sliding_window) > 0
    sliding_window_val = int(sliding_window) if has_sliding else 0

    has_softcap = logits_soft_cap is not None and float(logits_soft_cap) > 0.0
    logits_soft_cap_val = float(logits_soft_cap) if has_softcap else 0.0

    has_q_scale = q_scale is not None
    q_scale_val = float(q_scale or 1.0)

    has_k_scale = k_scale is not None
    k_scale_val = float(k_scale or 1.0)

    has_v_scale = v_scale is not None
    v_scale_val = float(v_scale or 1.0)

    resolved_warps = 4 if num_warps is None else int(num_warps)
    resolved_stages = (1 if use_fp32_ieee else 2) if num_stages is None else int(num_stages)

    out_shape = [jax.ShapeDtypeStruct(queries.shape, queries.dtype)]
    metaparams = dict(
        NUM_REPEATS=num_repeats,
        TOTAL_TOKENS=total_tokens,
        NUM_PAGES=_num_pages,
        PAGES_PER_SEQ=pages_per_seq,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        BLOCK_NPAGES=block_npages,
        KV_BLOCK_TOKENS=kv_block_tokens,
        KV_BLOCK_TOKENS_PADDED=kv_block_tokens_padded,
        BLOCK_DMODEL=block_dmodel,
        KV_PAIR_IN_HEAD_DIM=bool(kv_pair_in_head_dim),
        USE_FP32_IEEE=bool(use_fp32_ieee),
        HAS_SINK=bool(has_sink),
        HAS_SLIDING=bool(has_sliding),
        HAS_SOFTCAP=bool(has_softcap),
        HAS_Q_SCALE=bool(has_q_scale),
        HAS_K_SCALE=bool(has_k_scale),
        HAS_V_SCALE=bool(has_v_scale),
        num_warps=resolved_warps,
        num_stages=resolved_stages,
    )

    def original(cache_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        updated_cache = _kv_update_scatter(
            keys=keys,
            values=values,
            kv_cache=cache_in,
            kv_lens=kv_lens,
            block_tables=block_tables,
            query_start_loc=query_start_loc,
            distribution=distribution,
            kv_pair_in_head_dim=kv_pair_in_head_dim,
        )
        kv_pages = updated_cache.reshape(_num_pages, page_size, combined_heads, head_dim_padded)
        (out,) = triton_call(
            queries,
            kv_pages,
            block_tables,
            kv_lens,
            query_start_loc,
            distribution,
            softmax_aux_arr,
            float(softmax_scale),
            float(logits_soft_cap_val),
            int(sliding_window_val),
            float(q_scale_val),
            float(k_scale_val),
            float(v_scale_val),
            int(head_dim),
            int(q_sm),
            int(q_sh),
            int(q_sd),
            int(kv_sp),
            int(kv_ss),
            int(kv_sc),
            int(kv_sd),
            int(bt_ss),
            int(bt_sp),
            int(o_sm),
            int(o_sh),
            int(o_sd),
            kernel=_rpa_v3_attn_fwd,
            out_shape=out_shape,
            zeroed_outputs=(0,),
            grid=lambda META: (qblocks_max, num_q_heads, max_num_seqs),
            name="ejkernel::triton::ragged_page_attention_v3_fwd",
            **metaparams,
        )
        return out, updated_cache

    grouped_eligible = (
        tile_m == 16
        and 1 <= num_repeats <= 64
        and 16 <= head_dim <= 256
        and queries.dtype in (jnp.bfloat16, jnp.float16)
        and queries.dtype == keys.dtype == values.dtype == kv_cache.dtype
        and page_size in (16, 32, 64, 128)
        and pages_per_seq > 0
        and pages_per_seq * page_size <= 2**31 - 1
        and not (has_q_scale or has_k_scale or has_v_scale)
        and chunk_prefill_size is None
    )

    if grouped_eligible:
        # eSurge uses [decode_end, prefill_end, active]. Verify actual packed lengths too;
        # neither the static bucket size nor distribution alone proves one token per row.
        active = distribution[2]
        lengths = query_start_loc[1:] - query_start_loc[:-1]
        decode_only = (
            (active >= 0)
            & (active <= max_num_seqs)
            & jnp.all(distribution == active)
            & jnp.all((jnp.arange(max_num_seqs, dtype=jnp.int32) >= active) | (lengths == 1))
        )

        block_h = max(16, int(triton.next_power_of_2(num_repeats)))
        block_d = max(16, int(triton.next_power_of_2(head_dim)))
        block_d_padded = max(16, int(triton.next_power_of_2(head_dim_padded)))
        block_n, num_splits = _select_grouped_gqa_schedule(
            max_num_seqs=max_num_seqs,
            num_kv_heads=num_kv_heads,
            pages_per_seq=pages_per_seq,
            page_size=page_size,
            block_h=block_h,
            block_d=block_d,
        )
        num_splits_padded = max(1, int(triton.next_power_of_2(num_splits)))
        kv_write_heads = combined_heads if kv_pair_in_head_dim else num_kv_heads
        grouped_warps = 4 if num_warps is None else int(num_warps)
        grouped_stages = 2 if num_stages is None else int(num_stages)

        def grouped(cache_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            with jax.named_scope("grouped_gqa_kv_write"):
                (updated_cache,) = triton_call(
                    keys,
                    values,
                    cache_in,
                    kv_lens,
                    block_tables,
                    query_start_loc,
                    distribution,
                    kernel=_grouped_gqa_kv_write,
                    out_shape=[jax.ShapeDtypeStruct(cache_in.shape, cache_in.dtype)],
                    input_output_aliases={2: 0},
                    grid=(max_num_seqs, kv_write_heads),
                    name="ejkernel::triton::grouped_gqa_kv_write",
                    TOTAL_TOKENS=total_tokens,
                    MAX_NUM_SEQS=max_num_seqs,
                    NUM_KV_HEADS=num_kv_heads,
                    COMBINED_HEADS=combined_heads,
                    NUM_PAGES=_num_pages,
                    PAGES_PER_SEQ=pages_per_seq,
                    PAGE_SIZE=page_size,
                    HEAD_DIM=head_dim,
                    KV_HEAD_DIM_PADDED=head_dim_padded,
                    BLOCK_D_PADDED=block_d_padded,
                    KV_PAIR_IN_HEAD_DIM=bool(kv_pair_in_head_dim),
                    num_warps=2,
                    num_stages=1,
                )

            kv_pages = updated_cache.reshape(_num_pages, page_size, combined_heads, head_dim_padded)

            if num_splits == 1:
                decode_out_shape = (
                    jax.ShapeDtypeStruct(queries.shape, queries.dtype),
                    jax.ShapeDtypeStruct((1,), jnp.float32),
                    jax.ShapeDtypeStruct((1,), jnp.float32),
                )
            else:
                decode_out_shape = (
                    jax.ShapeDtypeStruct((max_num_seqs, num_q_heads, num_splits, block_d), jnp.float32),
                    jax.ShapeDtypeStruct((max_num_seqs, num_q_heads, num_splits), jnp.float32),
                    jax.ShapeDtypeStruct((max_num_seqs, num_q_heads, num_splits), jnp.float32),
                )

            with jax.named_scope("grouped_gqa_decode"):
                decode_out, partial_m, partial_l = triton_call(
                    queries,
                    kv_pages,
                    block_tables,
                    kv_lens,
                    query_start_loc,
                    distribution,
                    softmax_aux_arr,
                    float(softmax_scale),
                    float(logits_soft_cap_val),
                    int(sliding_window_val),
                    kernel=_grouped_gqa_decode,
                    out_shape=decode_out_shape,
                    grid=(max_num_seqs, num_kv_heads, num_splits),
                    name="ejkernel::triton::grouped_gqa_decode",
                    TOTAL_TOKENS=total_tokens,
                    MAX_NUM_SEQS=max_num_seqs,
                    NUM_Q_HEADS=num_q_heads,
                    NUM_KV_HEADS=num_kv_heads,
                    GQA_RATIO=num_repeats,
                    BLOCK_H=block_h,
                    COMBINED_HEADS=combined_heads,
                    HEAD_DIM=head_dim,
                    KV_HEAD_DIM_PADDED=head_dim_padded,
                    BLOCK_D=block_d,
                    NUM_PAGES=_num_pages,
                    PAGES_PER_SEQ=pages_per_seq,
                    PAGE_SIZE=page_size,
                    BLOCK_N=block_n,
                    NUM_SPLITS=num_splits,
                    KV_PAIR_IN_HEAD_DIM=bool(kv_pair_in_head_dim),
                    HAS_SINK=bool(has_sink),
                    HAS_SLIDING=bool(has_sliding),
                    HAS_SOFTCAP=bool(has_softcap),
                    num_warps=grouped_warps,
                    num_stages=grouped_stages,
                )

            if num_splits == 1:
                return decode_out, updated_cache

            with jax.named_scope("grouped_gqa_splitk_reduce"):
                (out,) = triton_call(
                    decode_out,
                    partial_m,
                    partial_l,
                    kv_lens,
                    query_start_loc,
                    distribution,
                    int(sliding_window_val),
                    kernel=_grouped_gqa_splitk_reduce,
                    out_shape=out_shape,
                    grid=(total_tokens, num_q_heads),
                    name="ejkernel::triton::grouped_gqa_splitk_reduce",
                    MAX_NUM_SEQS=max_num_seqs,
                    NUM_Q_HEADS=num_q_heads,
                    HEAD_DIM=head_dim,
                    BLOCK_D=block_d,
                    PAGES_PER_SEQ=pages_per_seq,
                    PAGE_SIZE=page_size,
                    BLOCK_N=block_n,
                    NUM_SPLITS=num_splits,
                    NUM_SPLITS_PADDED=num_splits_padded,
                    HAS_SLIDING=bool(has_sliding),
                    num_warps=4,
                    num_stages=1,
                )
            return out, updated_cache

        return lax.cond(decode_only, grouped, original, kv_cache)

    return original(kv_cache)
