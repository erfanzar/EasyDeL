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

"""Unified attention kernels supporting both prefill and decode phases.

This module implements a unified attention mechanism that handles both
prefill (processing multiple query tokens) and decode (single token
generation) phases with a shared kernel architecture.

Kernel Variants:
---------------
_unified_attention_2d:
    Standard 2D attention kernel for prefill and high-batch decode.
    Processes query blocks against the full KV context using compile-time
    constant strides for 128-bit coalesced ``[TILE_SIZE, HEAD_SIZE_PADDED]``
    K/V loads, pre-scaled ``Q * scale * log2(e)`` with base-2 online softmax,
    zero-dead-CTA token-indexed pure decode with an unmasked pipelined interior
    loop, and explicit padding zeroing (no extra memset).

_unified_attention_3d:
    Segmented 3D Split-K kernel for decode workloads targeting peak Blackwell
    B300 HBM3e bandwidth across all 148 SMs. Splits KV context into segments
    processed in parallel with ``TILE_SIZE=64`` (including the 4-block
    page-table fast path for ``BLOCK_SIZE=16``), unmasked pipelined interior
    tiles, and automatic SM/L2-aware segment sizing, then reduces to final
    output.

_reduce_segments:
    Reduction kernel for 3D attention. Combines segment-level outputs using
    numerically stable base-2 log-sum-exp weighted averaging.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from ejkernel.callib import triton_call

_SMEM_BUDGET_BYTES = 160 * 1024
_SMEM_BUDGET_HOPPER_BLACKWELL_BYTES = 196 * 1024
_SMEM_BUDGET_SMALL_GPU_BYTES = 99 * 1024


@functools.lru_cache(maxsize=1)
def _get_smem_budget_bytes() -> int:
    """Return a safe per-CTA SMEM budget for the active NVIDIA GPU architecture."""
    try:
        if jax.default_backend() != "gpu":
            return _SMEM_BUDGET_BYTES
        devices = jax.devices("gpu")
        cc_int: int | None = None
        if devices:
            cc = getattr(devices[0], "compute_capability", None)
            if cc is not None:
                if isinstance(cc, str) and "." in cc:
                    major, minor = cc.split(".", 1)
                    cc_int = int(major) * 10 + int(minor[:1] or 0)
                elif isinstance(cc, tuple) and len(cc) >= 2:
                    cc_int = int(cc[0]) * 10 + int(cc[1])
                else:
                    cc_int = round(cc * 10) if isinstance(cc, float) else int(cc)
                    if cc_int < 20:
                        cc_int *= 10
        if cc_int is None:
            from ejkernel.callib._triton_call import _get_cuda_compute_capability

            cc_int = _get_cuda_compute_capability(0)
        if cc_int >= 90:
            return _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES
        if cc_int == 80:
            return _SMEM_BUDGET_BYTES
        return _SMEM_BUDGET_SMALL_GPU_BYTES
    except Exception:
        return _SMEM_BUDGET_BYTES


@triton.jit
def _cdiv(x, y):
    """Compute ceiling division of x by y in Triton device code."""
    return (x + y - 1) // y


@triton.jit
def _apply_softcap(scores, cap):
    """Apply overflow-safe logit soft-capping via ``exp(-2|x|)`` tanh.

    Computes ``cap * tanh(scores / cap)`` without overflowing ``exp(s)`` for
    large ``|s| > 88.7`` (where naive ``(exp(s) - exp(-s)) / (exp(s) + exp(-s))``
    produces ``inf / inf = NaN``).
    """
    NEG_TWO_LOG2E: tl.constexpr = -2.8853900817779268
    s = scores / cap
    ax = tl.abs(s)
    z = tl.math.exp2(NEG_TWO_LOG2E * ax)
    t = (1.0 - z) / (1.0 + z)
    return cap * tl.where(s >= 0.0, t, -t)


@triton.jit
def _find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    """Find the sequence index that owns a given query position via binary search."""
    # triton_call specializes integer 1 as a constexpr. Materialize both loop bounds
    # as scalar tensors before casting, even when num_seqs is not a runtime argument.
    left = tl.zeros((), dtype=tl.int32)
    right = (left + num_seqs).to(tl.int32)
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid).to(tl.int32)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@triton.jit
def _load_paged_kv_tile(
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    block_table_offset,
    j,
    offs_t,
    dim_mask,
    k_head_off,
    v_head_off,
    max_seq_prefix_len,
    BT_STRIDE: tl.constexpr,
    STRIDE_K_0: tl.constexpr,
    STRIDE_K_1: tl.constexpr,
    STRIDE_V_0: tl.constexpr,
    STRIDE_V_1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    UNMASKED: tl.constexpr,
    EVICT_KV: tl.constexpr = False,
):
    """Load coalesced ``[TILE_SIZE, HEAD_SIZE_PADDED]`` K and V tiles from paged cache."""
    if UNMASKED:
        if BLOCK_SIZE >= TILE_SIZE and BLOCK_SIZE % TILE_SIZE == 0:
            logical_block = (j * TILE_SIZE) // BLOCK_SIZE
            physical_block_idx = tl.load(block_tables_ptr + block_table_offset + logical_block.to(tl.int64)).to(tl.int64)
            if BLOCK_SIZE == TILE_SIZE:
                within_block = offs_t.to(tl.int64)
            else:
                within_block = ((j * TILE_SIZE) % BLOCK_SIZE + offs_t).to(tl.int64)
            blk_off_k = physical_block_idx * STRIDE_K_0
            k_offset = within_block[:, None] * STRIDE_K_1 + k_head_off
            if STRIDE_K_0 == STRIDE_V_0 and STRIDE_K_1 == STRIDE_V_1:
                blk_off_v = blk_off_k
                v_offset = k_offset
            else:
                blk_off_v = physical_block_idx * STRIDE_V_0
                v_offset = within_block[:, None] * STRIDE_V_1 + v_head_off
            k_base_ptr = key_cache_ptr + blk_off_k
            v_base_ptr = value_cache_ptr + blk_off_v
        elif TILE_SIZE == 2 * BLOCK_SIZE:
            b0 = j * 2
            b1 = b0 + 1
            p0 = tl.load(block_tables_ptr + block_table_offset + b0.to(tl.int64)).to(tl.int64)
            p1 = tl.load(block_tables_ptr + block_table_offset + b1.to(tl.int64)).to(tl.int64)
            is_first = offs_t < BLOCK_SIZE
            physical_block_idx = tl.where(is_first, p0, p1)
            within_block = tl.where(is_first, offs_t, offs_t - BLOCK_SIZE).to(tl.int64)
            k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
            if STRIDE_K_0 == STRIDE_V_0 and STRIDE_K_1 == STRIDE_V_1:
                v_offset = k_offset
            else:
                v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
            k_base_ptr = key_cache_ptr
            v_base_ptr = value_cache_ptr
        elif TILE_SIZE == 4 * BLOCK_SIZE:
            b0 = j * 4
            p0 = tl.load(block_tables_ptr + block_table_offset + b0.to(tl.int64)).to(tl.int64)
            p1 = tl.load(block_tables_ptr + block_table_offset + (b0 + 1).to(tl.int64)).to(tl.int64)
            p2 = tl.load(block_tables_ptr + block_table_offset + (b0 + 2).to(tl.int64)).to(tl.int64)
            p3 = tl.load(block_tables_ptr + block_table_offset + (b0 + 3).to(tl.int64)).to(tl.int64)
            p01 = tl.where(offs_t < BLOCK_SIZE, p0, p1)
            p23 = tl.where(offs_t < 3 * BLOCK_SIZE, p2, p3)
            physical_block_idx = tl.where(offs_t < 2 * BLOCK_SIZE, p01, p23)
            within_block = (offs_t % BLOCK_SIZE).to(tl.int64)
            k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
            if STRIDE_K_0 == STRIDE_V_0 and STRIDE_K_1 == STRIDE_V_1:
                v_offset = k_offset
            else:
                v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
            k_base_ptr = key_cache_ptr
            v_base_ptr = value_cache_ptr
        else:
            seq_offset = j * TILE_SIZE + offs_t
            logical_block = seq_offset // BLOCK_SIZE
            physical_block_idx = tl.load(block_tables_ptr + block_table_offset + logical_block.to(tl.int64)).to(tl.int64)
            within_block = (seq_offset % BLOCK_SIZE).to(tl.int64)
            k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
            if STRIDE_K_0 == STRIDE_V_0 and STRIDE_K_1 == STRIDE_V_1:
                v_offset = k_offset
            else:
                v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
            k_base_ptr = key_cache_ptr
            v_base_ptr = value_cache_ptr

        if HEAD_SIZE == HEAD_SIZE_PADDED:
            if EVICT_KV:
                k = tl.load(k_base_ptr + k_offset, eviction_policy="evict_first")
                v = tl.load(v_base_ptr + v_offset, eviction_policy="evict_first")
            else:
                k = tl.load(k_base_ptr + k_offset)
                v = tl.load(v_base_ptr + v_offset)
        else:
            if EVICT_KV:
                k = tl.load(k_base_ptr + k_offset, mask=dim_mask[None, :], other=0.0, eviction_policy="evict_first")
                v = tl.load(v_base_ptr + v_offset, mask=dim_mask[None, :], other=0.0, eviction_policy="evict_first")
            else:
                k = tl.load(k_base_ptr + k_offset, mask=dim_mask[None, :], other=0.0)
                v = tl.load(v_base_ptr + v_offset, mask=dim_mask[None, :], other=0.0)
        return k, v

    seq_offset = j * TILE_SIZE + offs_t
    tile_mask = seq_offset < max_seq_prefix_len

    if BLOCK_SIZE >= TILE_SIZE and BLOCK_SIZE % TILE_SIZE == 0:
        logical_block = (j * TILE_SIZE) // BLOCK_SIZE
        bt_valid = logical_block < BT_STRIDE
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + logical_block.to(tl.int64),
            mask=bt_valid,
            other=0,
        ).to(tl.int64)
        within_block = ((j * TILE_SIZE) % BLOCK_SIZE + offs_t).to(tl.int64)
        k_offset = physical_block_idx * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
        v_offset = physical_block_idx * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
        load_tile_mask = tile_mask & bt_valid
    elif TILE_SIZE == 2 * BLOCK_SIZE:
        b0 = j * 2
        b1 = b0 + 1
        b0_valid = b0 < BT_STRIDE
        b1_valid = (b1 < BT_STRIDE) & ((j * TILE_SIZE + BLOCK_SIZE) < max_seq_prefix_len)
        p0 = tl.load(block_tables_ptr + block_table_offset + b0.to(tl.int64), mask=b0_valid, other=0).to(tl.int64)
        p1 = tl.load(block_tables_ptr + block_table_offset + b1.to(tl.int64), mask=b1_valid, other=0).to(tl.int64)
        is_first = offs_t < BLOCK_SIZE
        physical_block_idx = tl.where(is_first, p0, p1)
        within_block = tl.where(is_first, offs_t, offs_t - BLOCK_SIZE).to(tl.int64)
        k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
        v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
        load_tile_mask = tile_mask & tl.where(is_first, b0_valid, b1_valid)
    elif TILE_SIZE == 4 * BLOCK_SIZE:
        b0 = j * 4
        b1 = b0 + 1
        b2 = b0 + 2
        b3 = b0 + 3
        b0_valid = b0 < BT_STRIDE
        b1_valid = (b1 < BT_STRIDE) & ((j * TILE_SIZE + BLOCK_SIZE) < max_seq_prefix_len)
        b2_valid = (b2 < BT_STRIDE) & ((j * TILE_SIZE + 2 * BLOCK_SIZE) < max_seq_prefix_len)
        b3_valid = (b3 < BT_STRIDE) & ((j * TILE_SIZE + 3 * BLOCK_SIZE) < max_seq_prefix_len)
        p0 = tl.load(block_tables_ptr + block_table_offset + b0.to(tl.int64), mask=b0_valid, other=0).to(tl.int64)
        p1 = tl.load(block_tables_ptr + block_table_offset + b1.to(tl.int64), mask=b1_valid, other=0).to(tl.int64)
        p2 = tl.load(block_tables_ptr + block_table_offset + b2.to(tl.int64), mask=b2_valid, other=0).to(tl.int64)
        p3 = tl.load(block_tables_ptr + block_table_offset + b3.to(tl.int64), mask=b3_valid, other=0).to(tl.int64)
        p01 = tl.where(offs_t < BLOCK_SIZE, p0, p1)
        p23 = tl.where(offs_t < 3 * BLOCK_SIZE, p2, p3)
        v01 = tl.where(offs_t < BLOCK_SIZE, b0_valid, b1_valid)
        v23 = tl.where(offs_t < 3 * BLOCK_SIZE, b2_valid, b3_valid)
        in_lo = offs_t < 2 * BLOCK_SIZE
        physical_block_idx = tl.where(in_lo, p01, p23)
        within_block = (offs_t % BLOCK_SIZE).to(tl.int64)
        k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
        v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
        load_tile_mask = tile_mask & tl.where(in_lo, v01, v23)
    else:
        logical_block = seq_offset // BLOCK_SIZE
        bt_mask = tile_mask & (logical_block < BT_STRIDE)
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + logical_block.to(tl.int64),
            mask=bt_mask,
            other=0,
        ).to(tl.int64)
        within_block = (seq_offset % BLOCK_SIZE).to(tl.int64)
        k_offset = physical_block_idx[:, None] * STRIDE_K_0 + within_block[:, None] * STRIDE_K_1 + k_head_off
        v_offset = physical_block_idx[:, None] * STRIDE_V_0 + within_block[:, None] * STRIDE_V_1 + v_head_off
        load_tile_mask = bt_mask

    if HEAD_SIZE == HEAD_SIZE_PADDED:
        if EVICT_KV:
            k = tl.load(key_cache_ptr + k_offset, mask=load_tile_mask[:, None], other=0.0, eviction_policy="evict_first")
            v = tl.load(
                value_cache_ptr + v_offset, mask=load_tile_mask[:, None], other=0.0, eviction_policy="evict_first"
            )
        else:
            k = tl.load(key_cache_ptr + k_offset, mask=load_tile_mask[:, None], other=0.0)
            v = tl.load(value_cache_ptr + v_offset, mask=load_tile_mask[:, None], other=0.0)
    else:
        kv_mask = load_tile_mask[:, None] & dim_mask[None, :]
        if EVICT_KV:
            k = tl.load(key_cache_ptr + k_offset, mask=kv_mask, other=0.0, eviction_policy="evict_first")
            v = tl.load(value_cache_ptr + v_offset, mask=kv_mask, other=0.0, eviction_policy="evict_first")
        else:
            k = tl.load(key_cache_ptr + k_offset, mask=kv_mask, other=0.0)
            v = tl.load(value_cache_ptr + v_offset, mask=kv_mask, other=0.0)
    return k, v


@triton.jit
def _unified_attention_2d(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    qq_bias_ptr,
    query_start_len_ptr,
    scale,
    softcap,
    num_seqs,
    out_ptr,
    BT_STRIDE: tl.constexpr,
    STRIDE_Q_0: tl.constexpr,
    STRIDE_Q_1: tl.constexpr,
    STRIDE_O_0: tl.constexpr,
    STRIDE_O_1: tl.constexpr,
    QQ_BIAS_STRIDE_0: tl.constexpr,
    STRIDE_K_0: tl.constexpr,
    STRIDE_K_1: tl.constexpr,
    STRIDE_K_2: tl.constexpr,
    STRIDE_V_0: tl.constexpr,
    STRIDE_V_1: tl.constexpr,
    STRIDE_V_2: tl.constexpr,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    USE_QQ_BIAS: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
    USE_FP32_IEEE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TOTAL_TOKENS: tl.constexpr,
    TOTAL_NUM_Q_BLOCKS: tl.constexpr,
    IS_PURE_DECODE: tl.constexpr,
):
    """Standard 2D unified attention kernel for prefill and high-batch decode."""
    LOG2E: tl.constexpr = 1.4426950408889634

    pid_m = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    kv_head_idx64 = kv_head_idx.to(tl.int64)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_SIZE_PADDED), HEAD_SIZE_PADDED), HEAD_SIZE_PADDED)
    offs_d64 = offs_d.to(tl.int64)
    offs_t = tl.arange(0, TILE_SIZE)
    dim_mask = (offs_d < HEAD_SIZE).to(tl.int1)

    k_head_off = kv_head_idx64 * STRIDE_K_2 + offs_d64[None, :]
    v_head_off = kv_head_idx64 * STRIDE_V_2 + offs_d64[None, :]

    if IS_PURE_DECODE:
        tok_idx = pid_m
        query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m
        query_mask_1 = (offs_m < num_queries_per_kv) & (query_offset_1 < num_query_heads)
        row_valid = query_mask_1.to(tl.int1)
        output_offset = (
            tok_idx.to(tl.int64) * STRIDE_O_0 + query_offset_1.to(tl.int64)[:, None] * STRIDE_O_1 + offs_d64[None, :]
        )

        start_0 = tl.minimum(tl.maximum(tl.load(query_start_len_ptr).to(tl.int32), 0), TOTAL_TOKENS)
        active_tokens = tl.minimum(
            tl.maximum(tl.load(query_start_len_ptr + num_seqs).to(tl.int32), start_0),
            TOTAL_TOKENS,
        )
        if (tok_idx < start_0) | (tok_idx >= active_tokens):
            tl.store(
                out_ptr + output_offset,
                tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=out_ptr.dtype.element_ty),
                mask=dim_mask[None, :] & row_valid[:, None],
            )
            return

        in_range = tok_idx < num_seqs
        s_start = tl.load(query_start_len_ptr + tok_idx, mask=in_range, other=-1).to(tl.int32)
        s_stop = tl.load(query_start_len_ptr + tok_idx + 1, mask=in_range, other=-1).to(tl.int32)
        if in_range & (s_start == tok_idx) & (s_stop == tok_idx + 1):
            seq_idx = tok_idx
            query_pos_s = tl.zeros((), dtype=tl.int32)
            cur_batch_query_len = tl.full((), 1, dtype=tl.int32)
        else:
            seq_idx = _find_seq_idx(query_start_len_ptr, tok_idx, num_seqs, BLOCK_Q, False)
            cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx).to(tl.int32)
            cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1).to(tl.int32)
            query_pos_s = tok_idx - cur_batch_in_all_start_index
            cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
        if seq_len <= 0:
            tl.store(
                out_ptr + output_offset,
                tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=out_ptr.dtype.element_ty),
                mask=dim_mask[None, :] & row_valid[:, None],
            )
            return

        query_offset = (
            tok_idx.to(tl.int64) * STRIDE_Q_0 + query_offset_1.to(tl.int64)[:, None] * STRIDE_Q_1 + offs_d64[None, :]
        )
        q = tl.load(query_ptr + query_offset, mask=dim_mask[None, :] & row_valid[:, None], other=0.0)
        if not USE_SOFTCAP:
            q = (q.to(tl.float32) * (scale * LOG2E)).to(key_cache_ptr.dtype.element_ty)
        elif q.dtype != key_cache_ptr.dtype.element_ty:
            q = q.to(key_cache_ptr.dtype.element_ty)

        block_table_offset = seq_idx.to(tl.int64) * BT_STRIDE
        if USE_SINKS:
            m_prev = tl.load(sink_ptr + query_offset_1, mask=query_mask_1, other=float("-inf")).to(tl.float32) * LOG2E
            l_prev = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        else:
            m_prev = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

        context_len = seq_len - cur_batch_query_len
        if USE_ALIBI_SLOPES:
            alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0).to(tl.float32) * LOG2E
        if USE_QQ_BIAS:
            qq_bias_row_ptr = qq_bias_ptr + query_pos_s.to(tl.int64) * QQ_BIAS_STRIDE_0
            q_in_qq = query_pos_s < QQ_BIAS_STRIDE_0

        max_seq_prefix_len = tl.minimum(tl.maximum(context_len + query_pos_s + 1, 0), seq_len)
        num_tiles = _cdiv(max_seq_prefix_len, TILE_SIZE)
        if SLIDING_WINDOW > 0:
            min_seq_pos = tl.maximum(0, context_len + query_pos_s - SLIDING_WINDOW + 1)
            tile_start = tl.minimum(min_seq_pos // TILE_SIZE, num_tiles)
            full_tile_start = (min_seq_pos + TILE_SIZE - 1) // TILE_SIZE
        else:
            min_seq_pos = 0
            tile_start = 0
            full_tile_start = 0
        tile_end = num_tiles
        tile_start = tl.minimum(tile_start, tile_end)
        full_tile_end = tl.minimum(max_seq_prefix_len // TILE_SIZE, (BT_STRIDE * BLOCK_SIZE) // TILE_SIZE)

        inner_begin = tl.minimum(tl.maximum(tile_start, full_tile_start), tile_end)
        inner_end = tl.maximum(inner_begin, tl.minimum(tile_end, full_tile_end))

        # 1) Leading sliding-window partial tile (compile-time eliminated when SLIDING_WINDOW == 0).
        if SLIDING_WINDOW > 0:
            for j in range(tile_start, inner_begin):
                seq_offset = j * TILE_SIZE + offs_t
                k, v = _load_paged_kv_tile(
                    key_cache_ptr,
                    value_cache_ptr,
                    block_tables_ptr,
                    block_table_offset,
                    j,
                    offs_t,
                    dim_mask,
                    k_head_off,
                    v_head_off,
                    max_seq_prefix_len,
                    BT_STRIDE,
                    STRIDE_K_0,
                    STRIDE_K_1,
                    STRIDE_V_0,
                    STRIDE_V_1,
                    BLOCK_SIZE,
                    TILE_SIZE,
                    HEAD_SIZE,
                    HEAD_SIZE_PADDED,
                    False,
                    True,
                )
                if USE_FP32_IEEE:
                    scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
                else:
                    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
                if USE_SOFTCAP:
                    scores = _apply_softcap(scores * scale, softcap) * LOG2E
                if USE_ALIBI_SLOPES:
                    scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
                if USE_QQ_BIAS:
                    key_rel_pos = seq_offset - context_len
                    is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
                    qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
                    scores += qqb.to(tl.float32)[None, :] * LOG2E
                valid_mask = (
                    row_valid[:, None]
                    & (seq_offset[None, :] >= min_seq_pos)
                    & (seq_offset[None, :] < max_seq_prefix_len)
                )
                scores_masked = tl.where(valid_mask, scores, float("-inf"))
                m_blk = tl.max(scores_masked, axis=1)
                has_any = m_blk > float("-inf")
                m_curr = tl.where(has_any, tl.maximum(m_prev, m_blk), m_prev)
                rescale_cond = has_any & (m_prev > float("-inf"))
                alpha = tl.where(
                    rescale_cond,
                    tl.math.exp2(tl.where(rescale_cond, m_prev - m_curr, 0.0)),
                    tl.where(has_any, 0.0, 1.0),
                )
                p = tl.where(
                    valid_mask,
                    tl.math.exp2(tl.where(valid_mask, scores - m_curr[:, None], float("-inf"))),
                    0.0,
                )
                l_curr = tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                if USE_FP32_IEEE:
                    acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
                else:
                    acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
                l_prev = l_prev * alpha + l_curr
                m_prev = m_curr

        # 2) Main branch-free, unmasked pipelined interior KV loop.
        for j in range(inner_begin, inner_end):
            k, v = _load_paged_kv_tile(
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                block_table_offset,
                j,
                offs_t,
                dim_mask,
                k_head_off,
                v_head_off,
                max_seq_prefix_len,
                BT_STRIDE,
                STRIDE_K_0,
                STRIDE_K_1,
                STRIDE_V_0,
                STRIDE_V_1,
                BLOCK_SIZE,
                TILE_SIZE,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
                True,
                True,
            )
            if USE_FP32_IEEE:
                scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
            else:
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            if USE_SOFTCAP:
                scores = _apply_softcap(scores * scale, softcap) * LOG2E
            if USE_ALIBI_SLOPES:
                seq_offset = j * TILE_SIZE + offs_t
                scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
            if USE_QQ_BIAS:
                key_rel_pos = j * TILE_SIZE + offs_t - context_len
                is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
                qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
                scores += qqb.to(tl.float32)[None, :] * LOG2E
            m_blk = tl.max(scores, axis=1)
            m_curr = tl.maximum(m_prev, m_blk)
            alpha = tl.where(m_prev > float("-inf"), tl.math.exp2(m_prev - m_curr), 0.0)
            p = tl.math.exp2(scores - m_curr[:, None])
            l_curr = tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if USE_FP32_IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
            l_prev = l_prev * alpha + l_curr
            m_prev = m_curr

        # 3) Trailing partial tile (0 iterations when seq_len is divisible by TILE_SIZE).
        for j in range(inner_end, tile_end):
            seq_offset = j * TILE_SIZE + offs_t
            k, v = _load_paged_kv_tile(
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                block_table_offset,
                j,
                offs_t,
                dim_mask,
                k_head_off,
                v_head_off,
                max_seq_prefix_len,
                BT_STRIDE,
                STRIDE_K_0,
                STRIDE_K_1,
                STRIDE_V_0,
                STRIDE_V_1,
                BLOCK_SIZE,
                TILE_SIZE,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
                False,
                True,
            )
            if USE_FP32_IEEE:
                scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
            else:
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            if USE_SOFTCAP:
                scores = _apply_softcap(scores * scale, softcap) * LOG2E
            if USE_ALIBI_SLOPES:
                scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
            if USE_QQ_BIAS:
                key_rel_pos = seq_offset - context_len
                is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
                qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
                scores += qqb.to(tl.float32)[None, :] * LOG2E
            seq_mask = seq_offset[None, :] < max_seq_prefix_len
            if SLIDING_WINDOW > 0:
                seq_mask = seq_mask & (seq_offset[None, :] >= min_seq_pos)
            valid_mask = row_valid[:, None] & seq_mask
            scores_masked = tl.where(valid_mask, scores, float("-inf"))
            m_blk = tl.max(scores_masked, axis=1)
            has_any = m_blk > float("-inf")
            m_curr = tl.where(has_any, tl.maximum(m_prev, m_blk), m_prev)
            rescale_cond = has_any & (m_prev > float("-inf"))
            alpha = tl.where(
                rescale_cond,
                tl.math.exp2(tl.where(rescale_cond, m_prev - m_curr, 0.0)),
                tl.where(has_any, 0.0, 1.0),
            )
            p = tl.where(
                valid_mask,
                tl.math.exp2(tl.where(valid_mask, scores - m_curr[:, None], float("-inf"))),
                0.0,
            )
            l_curr = tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if USE_FP32_IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
            l_prev = l_prev * alpha + l_curr
            m_prev = m_curr

        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        acc = acc / l_safe[:, None]
        tl.store(
            out_ptr + output_offset,
            acc.to(out_ptr.dtype.element_ty),
            mask=dim_mask[None, :] & row_valid[:, None],
        )
    else:
        # Mixed / Prefill 2D path (IS_PURE_DECODE == False).
        q_block_global_idx = pid_m

        # Zero any unowned leading/trailing padding tokens outside [start_0, active_tokens)
        # so the caller does not need a separate zeroed_outputs memset kernel.
        start_0 = tl.minimum(tl.maximum(tl.load(query_start_len_ptr).to(tl.int32), 0), TOTAL_TOKENS)
        active_tokens = tl.minimum(
            tl.maximum(tl.load(query_start_len_ptr + num_seqs).to(tl.int32), start_0),
            TOTAL_TOKENS,
        )
        if (start_0 > 0) | (active_tokens < TOTAL_TOKENS):
            h_mask_z = (offs_m < num_queries_per_kv) & ((kv_head_idx * num_queries_per_kv + offs_m) < num_query_heads)
            zeros_z = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=out_ptr.dtype.element_ty)
            head_z64 = (kv_head_idx * num_queries_per_kv + offs_m).to(tl.int64)
            z_mask = h_mask_z[:, None] & dim_mask[None, :]
            tok_l = q_block_global_idx
            while tok_l < start_0:
                z_off = tok_l.to(tl.int64) * STRIDE_O_0 + head_z64[:, None] * STRIDE_O_1 + offs_d64[None, :]
                tl.store(out_ptr + z_off, zeros_z, mask=z_mask)
                tok_l += TOTAL_NUM_Q_BLOCKS
            tok_r = active_tokens + q_block_global_idx
            while tok_r < TOTAL_TOKENS:
                z_off = tok_r.to(tl.int64) * STRIDE_O_0 + head_z64[:, None] * STRIDE_O_1 + offs_d64[None, :]
                tl.store(out_ptr + z_off, zeros_z, mask=z_mask)
                tok_r += TOTAL_NUM_Q_BLOCKS

        seq_idx = _find_seq_idx(query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True)
        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx).to(tl.int32)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1).to(tl.int32)
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        q_block_start_idx = cur_batch_in_all_start_index // BLOCK_Q + seq_idx
        q_block_local_idx = q_block_global_idx - q_block_start_idx

        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return

        query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
        query_offset = (
            query_offset_0.to(tl.int64)[:, None] * STRIDE_Q_0
            + query_offset_1.to(tl.int64)[:, None] * STRIDE_Q_1
            + offs_d64[None, :]
        )

        query_mask_0 = (query_pos < cur_batch_query_len).to(tl.int1)
        query_mask_1 = (query_offset_1 < num_query_heads).to(tl.int1)
        row_valid = query_mask_0 & query_mask_1

        q = tl.load(
            query_ptr + query_offset,
            mask=dim_mask[None, :] & row_valid[:, None],
            other=0.0,
        )
        if not USE_SOFTCAP:
            q = (q.to(tl.float32) * (scale * LOG2E)).to(key_cache_ptr.dtype.element_ty)
        elif q.dtype != key_cache_ptr.dtype.element_ty:
            q = q.to(key_cache_ptr.dtype.element_ty)

        block_table_offset = seq_idx.to(tl.int64) * BT_STRIDE

        if USE_SINKS:
            m_prev = tl.load(sink_ptr + query_offset_1, mask=query_mask_1, other=float("-inf")).to(tl.float32) * LOG2E
            l_prev = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        else:
            m_prev = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)

        acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

        seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
        context_len = seq_len - cur_batch_query_len

        if USE_ALIBI_SLOPES:
            alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0).to(tl.float32) * LOG2E

        if USE_QQ_BIAS:
            qq_bias_row_ptrs = qq_bias_ptr + query_pos.to(tl.int64)[:, None] * QQ_BIAS_STRIDE_0

        max_seq_prefix_len = (context_len + q_block_local_idx * BLOCK_Q + (BLOCK_M - 1) // num_queries_per_kv + 1).to(
            tl.int32
        )
        max_seq_prefix_len = tl.minimum(tl.maximum(max_seq_prefix_len, 0), tl.maximum(seq_len, 0))
        num_tiles = _cdiv(max_seq_prefix_len, TILE_SIZE)

        tile_start = 0
        tile_end = num_tiles
        if SLIDING_WINDOW > 0:
            qpos_lo = q_block_local_idx * BLOCK_Q
            qpos_hi = tl.minimum(qpos_lo + (BLOCK_M - 1) // num_queries_per_kv, cur_batch_query_len - 1)

            first_allowed_key = context_len + qpos_lo - SLIDING_WINDOW + 1
            last_allowed_key = context_len + qpos_hi
            tile_start = tl.minimum(tl.maximum(0, first_allowed_key // TILE_SIZE), num_tiles)
            tile_end = tl.minimum(tl.maximum(0, (last_allowed_key // TILE_SIZE) + 1), num_tiles)

        for j in range(tile_start, tile_end):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < max_seq_prefix_len

            k, v = _load_paged_kv_tile(
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                block_table_offset,
                j,
                offs_t,
                dim_mask,
                k_head_off,
                v_head_off,
                max_seq_prefix_len,
                BT_STRIDE,
                STRIDE_K_0,
                STRIDE_K_1,
                STRIDE_V_0,
                STRIDE_V_1,
                BLOCK_SIZE,
                TILE_SIZE,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
                False,
            )

            if USE_FP32_IEEE:
                scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
            else:
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)

            if USE_SOFTCAP:
                scores = _apply_softcap(scores * scale, softcap) * LOG2E

            if USE_ALIBI_SLOPES:
                scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]

            if USE_QQ_BIAS:
                key_rel_pos = seq_offset - context_len
                is_query_key = (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
                qqb = tl.load(
                    qq_bias_row_ptrs + key_rel_pos.to(tl.int64)[None, :],
                    mask=query_mask_0[:, None] & is_query_key[None, :],
                    other=0.0,
                )
                scores += qqb.to(tl.float32) * LOG2E

            seq_mask = tile_mask[None, :] & (seq_offset[None, :] < context_len + query_pos[:, None] + 1)
            if SLIDING_WINDOW > 0:
                seq_mask = seq_mask & ((context_len + query_pos[:, None] - seq_offset[None, :]) < SLIDING_WINDOW)

            valid_mask = row_valid[:, None] & seq_mask
            scores_masked = tl.where(valid_mask, scores, float("-inf"))

            m_blk = tl.max(scores_masked, axis=1)
            has_any = m_blk > float("-inf")
            m_curr = tl.where(has_any, tl.maximum(m_prev, m_blk), m_prev)

            rescale_cond = has_any & (m_prev > float("-inf"))
            alpha = tl.where(
                rescale_cond,
                tl.math.exp2(tl.where(rescale_cond, m_prev - m_curr, 0.0)),
                tl.where(has_any, 0.0, 1.0),
            )
            p = tl.where(
                valid_mask,
                tl.math.exp2(tl.where(valid_mask, scores - m_curr[:, None], float("-inf"))),
                0.0,
            )
            l_curr = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]
            if USE_FP32_IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)

            l_prev = l_prev * alpha + l_curr
            m_prev = m_curr

        l_safe = tl.where(l_prev > 0.0, l_prev, 1.0)
        acc = acc / l_safe[:, None]

        output_offset = (
            query_offset_0.to(tl.int64)[:, None] * STRIDE_O_0
            + query_offset_1.to(tl.int64)[:, None] * STRIDE_O_1
            + offs_d64[None, :]
        )
        tl.store(
            out_ptr + output_offset,
            acc.to(out_ptr.dtype.element_ty),
            mask=dim_mask[None, :] & row_valid[:, None],
        )


@triton.jit
def _unified_attention_3d(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    qq_bias_ptr,
    query_start_len_ptr,
    scale,
    softcap,
    num_seqs,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    BT_STRIDE: tl.constexpr,
    STRIDE_Q_0: tl.constexpr,
    STRIDE_Q_1: tl.constexpr,
    QQ_BIAS_STRIDE_0: tl.constexpr,
    STRIDE_K_0: tl.constexpr,
    STRIDE_K_1: tl.constexpr,
    STRIDE_K_2: tl.constexpr,
    STRIDE_V_0: tl.constexpr,
    STRIDE_V_1: tl.constexpr,
    STRIDE_V_2: tl.constexpr,
    num_query_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_ALIBI_SLOPES: tl.constexpr,
    USE_QQ_BIAS: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
    USE_FP32_IEEE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    TOTAL_TOKENS: tl.constexpr,
):
    """Segmented 3D Split-K unified attention kernel for decode workloads.

    1D rasterized grid ``(total_tokens * num_kv_heads * num_segments,)`` with
    ``kv_head_idx`` fastest, then ``segm_idx``, then ``tok_idx`` so peer KV heads
    co-read shared 16 KB pages/DRAM rows simultaneously and sibling segments
    coalesce partial ``segm_output`` writes in L2 (zero dead CTAs, no 65535 dim cap).
    """
    LOG2E: tl.constexpr = 1.4426950408889634

    pid = tl.program_id(0)
    kv_head_idx = pid % num_kv_heads
    pid_st = pid // num_kv_heads
    segm_idx = pid_st % NUM_SEGMENTS_PER_SEQ
    tok_idx = pid_st // NUM_SEGMENTS_PER_SEQ
    kv_head_idx64 = kv_head_idx.to(tl.int64)

    start_0 = tl.minimum(tl.maximum(tl.load(query_start_len_ptr).to(tl.int32), 0), TOTAL_TOKENS)
    active_tokens = tl.minimum(
        tl.maximum(tl.load(query_start_len_ptr + num_seqs).to(tl.int32), start_0),
        TOTAL_TOKENS,
    )
    if (tok_idx < start_0) | (tok_idx >= active_tokens):
        return

    in_range = tok_idx < num_seqs
    s_start = tl.load(query_start_len_ptr + tok_idx, mask=in_range, other=-1).to(tl.int32)
    s_stop = tl.load(query_start_len_ptr + tok_idx + 1, mask=in_range, other=-1).to(tl.int32)
    if in_range & (s_start == tok_idx) & (s_stop == tok_idx + 1):
        seq_idx = tok_idx
        query_pos_s = tl.zeros((), dtype=tl.int32)
        cur_batch_query_len = tl.full((), 1, dtype=tl.int32)
    else:
        seq_idx = _find_seq_idx(query_start_len_ptr, tok_idx, num_seqs, BLOCK_Q, False)
        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx).to(tl.int32)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1).to(tl.int32)
        query_pos_s = tok_idx - cur_batch_in_all_start_index
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    if seq_len <= 0:
        return
    tiles_per_segment = _cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_SIZE_PADDED), HEAD_SIZE_PADDED), HEAD_SIZE_PADDED)
    offs_d64 = offs_d.to(tl.int64)
    offs_t = tl.arange(0, TILE_SIZE)

    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m
    query_mask_1 = (offs_m < num_queries_per_kv) & (query_offset_1 < num_query_heads)
    row_valid = query_mask_1.to(tl.int1)
    dim_mask = (offs_d < HEAD_SIZE).to(tl.int1)

    query_offset = (
        tok_idx.to(tl.int64) * STRIDE_Q_0 + query_offset_1.to(tl.int64)[:, None] * STRIDE_Q_1 + offs_d64[None, :]
    )
    q = tl.load(query_ptr + query_offset, mask=dim_mask[None, :] & row_valid[:, None], other=0.0)
    if not USE_SOFTCAP:
        q = (q.to(tl.float32) * (scale * LOG2E)).to(key_cache_ptr.dtype.element_ty)
    elif q.dtype != key_cache_ptr.dtype.element_ty:
        q = q.to(key_cache_ptr.dtype.element_ty)

    block_table_offset = seq_idx.to(tl.int64) * BT_STRIDE

    if USE_SINKS and segm_idx == 0:
        m_prev = tl.load(sink_ptr + query_offset_1, mask=query_mask_1, other=float("-inf")).to(tl.float32) * LOG2E
        l_prev = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    else:
        m_prev = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)

    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len

    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0).to(tl.float32) * LOG2E

    if USE_QQ_BIAS:
        qq_bias_row_ptr = qq_bias_ptr + query_pos_s.to(tl.int64) * QQ_BIAS_STRIDE_0
        q_in_qq = query_pos_s < QQ_BIAS_STRIDE_0

    max_seq_prefix_len = tl.minimum(tl.maximum(context_len + query_pos_s + 1, 0), seq_len)
    num_tiles = _cdiv(max_seq_prefix_len, TILE_SIZE)

    segm_begin = segm_idx * tiles_per_segment
    segm_end = tl.minimum((segm_idx + 1) * tiles_per_segment, num_tiles)

    if SLIDING_WINDOW > 0:
        min_seq_pos = tl.maximum(0, context_len + query_pos_s - SLIDING_WINDOW + 1)
        win_tile_start = min_seq_pos // TILE_SIZE
        segm_begin = tl.minimum(tl.maximum(segm_begin, win_tile_start), segm_end)
        full_tile_start = (min_seq_pos + TILE_SIZE - 1) // TILE_SIZE
    else:
        min_seq_pos = 0
        segm_begin = tl.minimum(segm_begin, segm_end)
        full_tile_start = 0

    full_tile_end = tl.minimum(max_seq_prefix_len // TILE_SIZE, (BT_STRIDE * BLOCK_SIZE) // TILE_SIZE)
    inner_begin = tl.minimum(tl.maximum(segm_begin, full_tile_start), segm_end)
    inner_end = tl.maximum(inner_begin, tl.minimum(segm_end, full_tile_end))

    k_head_off = kv_head_idx64 * STRIDE_K_2 + offs_d64[None, :]
    v_head_off = kv_head_idx64 * STRIDE_V_2 + offs_d64[None, :]

    # 1) Leading sliding-window partial tile (compile-time eliminated when SLIDING_WINDOW == 0).
    if SLIDING_WINDOW > 0:
        for j in range(segm_begin, inner_begin):
            seq_offset = j * TILE_SIZE + offs_t
            k, v = _load_paged_kv_tile(
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                block_table_offset,
                j,
                offs_t,
                dim_mask,
                k_head_off,
                v_head_off,
                max_seq_prefix_len,
                BT_STRIDE,
                STRIDE_K_0,
                STRIDE_K_1,
                STRIDE_V_0,
                STRIDE_V_1,
                BLOCK_SIZE,
                TILE_SIZE,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
                False,
                True,
            )
            if USE_FP32_IEEE:
                scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
            else:
                scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            if USE_SOFTCAP:
                scores = _apply_softcap(scores * scale, softcap) * LOG2E
            if USE_ALIBI_SLOPES:
                scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
            if USE_QQ_BIAS:
                key_rel_pos = seq_offset - context_len
                is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
                qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
                scores += qqb.to(tl.float32)[None, :] * LOG2E
            valid_mask = (
                row_valid[:, None] & (seq_offset[None, :] >= min_seq_pos) & (seq_offset[None, :] < max_seq_prefix_len)
            )
            scores_masked = tl.where(valid_mask, scores, float("-inf"))
            m_blk = tl.max(scores_masked, axis=1)
            has_any = m_blk > float("-inf")
            m_curr = tl.where(has_any, tl.maximum(m_prev, m_blk), m_prev)
            rescale_cond = has_any & (m_prev > float("-inf"))
            alpha = tl.where(
                rescale_cond,
                tl.math.exp2(tl.where(rescale_cond, m_prev - m_curr, 0.0)),
                tl.where(has_any, 0.0, 1.0),
            )
            p = tl.where(
                valid_mask,
                tl.math.exp2(tl.where(valid_mask, scores - m_curr[:, None], float("-inf"))),
                0.0,
            )
            l_curr = tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            if USE_FP32_IEEE:
                acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
            l_prev = l_prev * alpha + l_curr
            m_prev = m_curr

    # 2) Main branch-free, unmasked pipelined interior KV loop.
    for j in range(inner_begin, inner_end):
        k, v = _load_paged_kv_tile(
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr,
            block_table_offset,
            j,
            offs_t,
            dim_mask,
            k_head_off,
            v_head_off,
            max_seq_prefix_len,
            BT_STRIDE,
            STRIDE_K_0,
            STRIDE_K_1,
            STRIDE_V_0,
            STRIDE_V_1,
            BLOCK_SIZE,
            TILE_SIZE,
            HEAD_SIZE,
            HEAD_SIZE_PADDED,
            True,
            True,
        )
        if USE_FP32_IEEE:
            scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
        else:
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        if USE_SOFTCAP:
            scores = _apply_softcap(scores * scale, softcap) * LOG2E
        if USE_ALIBI_SLOPES:
            seq_offset = j * TILE_SIZE + offs_t
            scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
        if USE_QQ_BIAS:
            key_rel_pos = j * TILE_SIZE + offs_t - context_len
            is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
            qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
            scores += qqb.to(tl.float32)[None, :] * LOG2E
        m_blk = tl.max(scores, axis=1)
        m_curr = tl.maximum(m_prev, m_blk)
        alpha = tl.where(m_prev > float("-inf"), tl.math.exp2(m_prev - m_curr), 0.0)
        p = tl.math.exp2(scores - m_curr[:, None])
        l_curr = tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if USE_FP32_IEEE:
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
        l_prev = l_prev * alpha + l_curr
        m_prev = m_curr

    # 3) Trailing partial tile (0 iterations when seq_len is divisible by TILE_SIZE).
    for j in range(inner_end, segm_end):
        seq_offset = j * TILE_SIZE + offs_t
        k, v = _load_paged_kv_tile(
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr,
            block_table_offset,
            j,
            offs_t,
            dim_mask,
            k_head_off,
            v_head_off,
            max_seq_prefix_len,
            BT_STRIDE,
            STRIDE_K_0,
            STRIDE_K_1,
            STRIDE_V_0,
            STRIDE_V_1,
            BLOCK_SIZE,
            TILE_SIZE,
            HEAD_SIZE,
            HEAD_SIZE_PADDED,
            False,
            True,
        )
        if USE_FP32_IEEE:
            scores = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
        else:
            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        if USE_SOFTCAP:
            scores = _apply_softcap(scores * scale, softcap) * LOG2E
        if USE_ALIBI_SLOPES:
            scores += alibi_slope[:, None] * (seq_offset - context_len).to(tl.float32)[None, :]
        if USE_QQ_BIAS:
            key_rel_pos = seq_offset - context_len
            is_qk = q_in_qq & (key_rel_pos >= 0) & (key_rel_pos < QQ_BIAS_STRIDE_0)
            qqb = tl.load(qq_bias_row_ptr + key_rel_pos.to(tl.int64), mask=is_qk, other=0.0)
            scores += qqb.to(tl.float32)[None, :] * LOG2E
        seq_mask = seq_offset[None, :] < max_seq_prefix_len
        if SLIDING_WINDOW > 0:
            seq_mask = seq_mask & (seq_offset[None, :] >= min_seq_pos)
        valid_mask = row_valid[:, None] & seq_mask
        scores_masked = tl.where(valid_mask, scores, float("-inf"))
        m_blk = tl.max(scores_masked, axis=1)
        has_any = m_blk > float("-inf")
        m_curr = tl.where(has_any, tl.maximum(m_prev, m_blk), m_prev)
        rescale_cond = has_any & (m_prev > float("-inf"))
        alpha = tl.where(
            rescale_cond,
            tl.math.exp2(tl.where(rescale_cond, m_prev - m_curr, 0.0)),
            tl.where(has_any, 0.0, 1.0),
        )
        p = tl.where(
            valid_mask,
            tl.math.exp2(tl.where(valid_mask, scores - m_curr[:, None], float("-inf"))),
            0.0,
        )
        l_curr = tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if USE_FP32_IEEE:
            acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee", out_dtype=tl.float32)
        else:
            acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
        l_prev = l_prev * alpha + l_curr
        m_prev = m_curr

    tok_idx64 = tok_idx.to(tl.int64)
    segm_output_offset = (
        tok_idx64 * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + query_offset_1[:, None].to(tl.int64) * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + segm_idx.to(tl.int64) * HEAD_SIZE_PADDED
        + offs_d64[None, :]
    )
    tl.store(
        segm_output_ptr + segm_output_offset,
        acc,
        mask=dim_mask[None, :] & row_valid[:, None],
    )

    segm_offset = (
        tok_idx64 * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_offset_1.to(tl.int64) * NUM_SEGMENTS_PER_SEQ
        + segm_idx.to(tl.int64)
    )
    tl.store(segm_max_ptr + segm_offset, m_prev, mask=row_valid)
    tl.store(segm_expsum_ptr + segm_offset, l_prev, mask=row_valid)


@triton.jit
def _reduce_segments(
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    num_seqs,
    out_ptr,
    STRIDE_O_0: tl.constexpr,
    STRIDE_O_1: tl.constexpr,
    num_query_heads: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    NUM_SEGMENTS_PADDED: tl.constexpr,
    IS_PURE_DECODE: tl.constexpr,
):
    """Reduce segment-level outputs from the 3D kernel into final attention output."""
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_SIZE_PADDED), HEAD_SIZE_PADDED), HEAD_SIZE_PADDED)
    offs_d64 = offs_d.to(tl.int64)
    dim_mask = (offs_d < HEAD_SIZE).to(tl.int1)
    out_offset = query_token_idx.to(tl.int64) * STRIDE_O_0 + query_head_idx.to(tl.int64) * STRIDE_O_1 + offs_d64

    start_0 = tl.load(query_start_len_ptr).to(tl.int32)
    active_tokens = tl.load(query_start_len_ptr + num_seqs).to(tl.int32)
    if (query_token_idx < start_0) | (query_token_idx >= active_tokens):
        tl.store(
            out_ptr + out_offset,
            tl.zeros([HEAD_SIZE_PADDED], dtype=out_ptr.dtype.element_ty),
            mask=dim_mask,
        )
        return

    if IS_PURE_DECODE:
        in_range = query_token_idx < num_seqs
        s_start = tl.load(query_start_len_ptr + query_token_idx, mask=in_range, other=-1).to(tl.int32)
        s_stop = tl.load(query_start_len_ptr + query_token_idx + 1, mask=in_range, other=-1).to(tl.int32)
        if in_range & (s_start == query_token_idx) & (s_stop == query_token_idx + 1):
            seq_idx = query_token_idx
        else:
            seq_idx = _find_seq_idx(query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False)
    else:
        seq_idx = _find_seq_idx(query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False)

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    if seq_len <= 0:
        tl.store(
            out_ptr + out_offset,
            tl.zeros([HEAD_SIZE_PADDED], dtype=out_ptr.dtype.element_ty),
            mask=dim_mask,
        )
        return

    tiles_per_segment = tl.maximum(_cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE), 1)
    act_num_segments = tl.minimum(_cdiv(seq_len, tiles_per_segment * TILE_SIZE), NUM_SEGMENTS_PER_SEQ)

    offs_seg = tl.arange(0, NUM_SEGMENTS_PADDED)
    segm_mask = (offs_seg < act_num_segments) & (offs_seg < NUM_SEGMENTS_PER_SEQ)

    segm_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx.to(tl.int64) * NUM_SEGMENTS_PER_SEQ
        + offs_seg.to(tl.int64)
    )
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    overall_max = tl.max(segm_max, axis=0)

    # segm_max is already stored in log2-space by _unified_attention_3d.
    valid_max = segm_mask & (segm_max > float("-inf")) & (overall_max > float("-inf"))
    segm_scale = tl.where(
        valid_max,
        tl.math.exp2(tl.where(valid_max, segm_max - overall_max, float("-inf"))),
        0.0,
    )

    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_expsum = segm_expsum * segm_scale
    overall_expsum = tl.sum(segm_expsum, axis=0)

    segm_output_offset = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + query_head_idx.to(tl.int64) * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + offs_seg.to(tl.int64)[:, None] * HEAD_SIZE_PADDED
        + offs_d64[None, :]
    )
    segm_output = tl.load(segm_output_ptr + segm_output_offset, mask=segm_mask[:, None] & dim_mask[None, :], other=0.0)
    segm_output = segm_output * segm_scale[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    acc = tl.where(overall_expsum > 0.0, acc_sum / tl.where(overall_expsum > 0.0, overall_expsum, 1.0), 0.0)

    tl.store(out_ptr + out_offset, acc.to(out_ptr.dtype.element_ty), mask=dim_mask)


def _select_decode_stages(
    *,
    num_stages: int | None,
    decode_only: bool,
    use_fp32_ieee: bool,
    block_m: int,
    tile_size: int,
    head_size_padded: int,
    elem_bytes: int,
    smem_budget: int,
) -> int:
    """Choose SMEM-safe software-pipeline stages for paged KV gather."""

    def _smem_bytes(stages: int) -> int:
        return (block_m * head_size_padded + 2 * stages * tile_size * head_size_padded) * elem_bytes

    if num_stages is None:
        if not use_fp32_ieee and block_m <= 16 and head_size_padded <= 128:
            # On Hopper/Blackwell (SM90+, 228 KB SMEM/SM), TILE_SIZE=32 with 4 stages
            # uses only 68 KB/CTA (3 resident CTAs/SM) and deeply overlaps dependent
            # block_table -> KV HBM3e gathers.
            if decode_only and tile_size <= 32 and smem_budget >= _SMEM_BUDGET_HOPPER_BLACKWELL_BYTES:
                target = 4
            else:
                target = 3
        else:
            target = 2
    else:
        target = int(num_stages)

    while target > 2 and _smem_bytes(target) > smem_budget:
        target -= 1
    return max(1, target)


def unified_attention_triton(
    *,
    queries: jax.Array,
    key_cache: jax.Array,
    value_cache: jax.Array,
    block_tables: jax.Array,
    kv_lens: jax.Array,
    query_start_loc: jax.Array,
    softmax_scale: float | None,
    causal: bool,
    sliding_window: int | None,
    logits_soft_cap: float | None,
    seq_threshold_3d: int | None,
    num_par_softmax_segments: int | None,
    alibi_slopes: jax.Array | None,
    qq_bias: jax.Array | None,
    softmax_aux: jax.Array | None,
    num_warps: int | None,
    num_stages: int | None,
) -> jax.Array:
    """Launch unified attention Triton kernels for prefill and decode phases."""
    if not causal:
        raise NotImplementedError("unified_attention_triton only supports causal attention.")

    if queries.ndim != 3:
        raise ValueError("queries must be rank-3: [total_tokens, num_q_heads, head_dim]")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("key_cache/value_cache must be rank-4: [num_blocks, block_size, num_kv_heads, head_dim]")
    if key_cache.shape != value_cache.shape:
        raise ValueError("key_cache and value_cache must have the same shape")

    if query_start_loc.dtype != jnp.int32 or kv_lens.dtype != jnp.int32 or block_tables.dtype != jnp.int32:
        raise ValueError("query_start_loc/kv_lens/block_tables must be int32")

    total_tokens, num_query_heads, head_size = map(int, queries.shape)
    _num_blocks, block_size, num_kv_heads, head_size_kv = map(int, key_cache.shape)
    if head_size_kv != head_size:
        raise ValueError("head_dim mismatch between queries and KV cache")
    if num_query_heads % num_kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads (GQA)")

    num_seqs, max_blocks_per_seq = map(int, block_tables.shape)
    if query_start_loc.shape[0] != num_seqs + 1 or kv_lens.shape[0] != num_seqs:
        raise ValueError("query_start_loc must be [num_seqs+1] and kv_lens must be [num_seqs]")

    if total_tokens == 0 or num_seqs == 0:
        return jnp.zeros_like(queries)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_size)

    use_alibi = alibi_slopes is not None
    use_qq_bias = qq_bias is not None
    use_sinks = softmax_aux is not None

    if use_alibi:
        if alibi_slopes.shape != (num_query_heads,):
            raise ValueError("alibi_slopes must have shape (num_q_heads,)")
        alibi_slopes = alibi_slopes.astype(jnp.float32)
    else:
        alibi_slopes = jnp.zeros((1,), dtype=jnp.float32)

    if use_qq_bias:
        if qq_bias.ndim != 2 or qq_bias.shape[0] != qq_bias.shape[1]:
            raise ValueError("qq_bias must be square [num_query_tokens, num_query_tokens]")
        qq_bias = qq_bias.astype(jnp.float32)
        qq_bias_stride_0 = int(qq_bias.shape[1])
    else:
        qq_bias = jnp.zeros((1, 1), dtype=jnp.float32)
        qq_bias_stride_0 = 0

    if use_sinks:
        if softmax_aux.shape != (num_query_heads,):
            raise ValueError("softmax_aux must have shape (num_q_heads,)")
        softmax_aux = softmax_aux.astype(jnp.float32)
    else:
        softmax_aux = jnp.zeros((1,), dtype=jnp.float32)

    num_queries_per_kv = num_query_heads // num_kv_heads
    block_m = 16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
    block_q = block_m // num_queries_per_kv

    total_num_q_blocks = total_tokens // block_q + num_seqs

    head_size_padded = max(16, triton.next_power_of_2(head_size))
    use_fp32_ieee = key_cache.dtype == jnp.float32
    elem_bytes = jnp.dtype(key_cache.dtype).itemsize
    smem_budget = _get_smem_budget_bytes()

    q_stride_0 = num_query_heads * head_size
    q_stride_1 = head_size
    o_stride_0 = q_stride_0
    o_stride_1 = q_stride_1

    bt_stride = max_blocks_per_seq
    k_stride_0 = block_size * num_kv_heads * head_size
    k_stride_1 = num_kv_heads * head_size
    k_stride_2 = head_size
    v_stride_0 = k_stride_0
    v_stride_1 = k_stride_1
    v_stride_2 = k_stride_2

    if sliding_window is None:
        sliding_window_val = 0
    else:
        sliding_window_val = int(sliding_window)
        if sliding_window_val <= 0:
            sliding_window_val = 0

    if logits_soft_cap is None:
        logits_soft_cap_val = 0.0
    else:
        logits_soft_cap_val = float(logits_soft_cap)

    decode_only = total_tokens <= num_seqs
    max_kv_tokens = max_blocks_per_seq * block_size
    base_ctas = total_tokens * num_kv_heads

    explicitly_disable_3d = (
        (not decode_only)
        or (seq_threshold_3d is not None and int(seq_threshold_3d) <= 0)
        or (num_par_softmax_segments is not None and int(num_par_softmax_segments) <= 1)
    )
    caller_allows_3d = not explicitly_disable_3d and (seq_threshold_3d is None or num_seqs <= int(seq_threshold_3d))
    caller_triggers_3d = not explicitly_disable_3d and seq_threshold_3d is not None and num_seqs <= int(seq_threshold_3d)
    caller_explicit_segments = caller_allows_3d and num_par_softmax_segments is not None
    auto_triggers_3d = (
        not explicitly_disable_3d
        and seq_threshold_3d is None
        and ((base_ctas < 1024 and max_kv_tokens >= 512) or (base_ctas < 128 and max_kv_tokens >= 256))
    )

    num_segments = 1
    if caller_explicit_segments:
        num_segments = int(num_par_softmax_segments)
    elif caller_triggers_3d or auto_triggers_3d:
        # Target ~1024-2048 active CTAs on 148-SM Blackwell B300 for HBM3e saturation
        # while keeping the FP32 partial accumulator L2-resident (<= 32 MiB) and
        # avoiding SM starvation at tiny batches (B=1..4, H_kv=2 -> base_ctas=2..8).
        target_ctas = 1024 if base_ctas <= 8 else 2048
        target_segments = max(2, int(triton.next_power_of_2((target_ctas + base_ctas - 1) // max(1, base_ctas))))
        if base_ctas <= 8:
            min_tokens_per_seg = 64
            cap_segments = 128
        elif base_ctas <= 32:
            min_tokens_per_seg = 128
            cap_segments = 64
        else:
            min_tokens_per_seg = 256
            cap_segments = 32
        max_useful_segments = max(1, max_kv_tokens // min_tokens_per_seg)
        num_segments = min(target_segments, cap_segments, max_useful_segments)
        partial_slice_bytes = total_tokens * num_query_heads * head_size_padded * 4
        while num_segments > 2 and num_segments * partial_slice_bytes > 32 * 1024 * 1024:
            num_segments //= 2

    use_2d = explicitly_disable_3d or (num_segments <= 1)

    if use_2d:
        if head_size_padded <= 128 and not use_fp32_ieee and block_m <= 16:
            tile_size_2d = 32 if (decode_only and block_size == 32) else 64
        else:
            tile_size_2d = 32
        if num_warps is None:
            warps_2d = 4 if block_m <= 16 else (8 if head_size_padded >= 128 else 4)
        else:
            warps_2d = min(int(num_warps), 4) if (decode_only and block_m <= 16) else int(num_warps)
        stages_2d = _select_decode_stages(
            num_stages=num_stages,
            decode_only=decode_only,
            use_fp32_ieee=use_fp32_ieee,
            block_m=block_m,
            tile_size=tile_size_2d,
            head_size_padded=head_size_padded,
            elem_bytes=elem_bytes,
            smem_budget=smem_budget,
        )
        grid_m_2d = total_tokens if decode_only else total_num_q_blocks

        metaparams_2d = dict(
            BT_STRIDE=int(bt_stride),
            STRIDE_Q_0=int(q_stride_0),
            STRIDE_Q_1=int(q_stride_1),
            STRIDE_O_0=int(o_stride_0),
            STRIDE_O_1=int(o_stride_1),
            QQ_BIAS_STRIDE_0=int(qq_bias_stride_0),
            STRIDE_K_0=int(k_stride_0),
            STRIDE_K_1=int(k_stride_1),
            STRIDE_K_2=int(k_stride_2),
            STRIDE_V_0=int(v_stride_0),
            STRIDE_V_1=int(v_stride_1),
            STRIDE_V_2=int(v_stride_2),
            num_query_heads=num_query_heads,
            num_queries_per_kv=num_queries_per_kv,
            BLOCK_SIZE=block_size,
            TILE_SIZE=tile_size_2d,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=head_size_padded,
            USE_ALIBI_SLOPES=bool(use_alibi),
            USE_QQ_BIAS=bool(use_qq_bias),
            USE_SOFTCAP=bool(logits_soft_cap_val > 0),
            USE_SINKS=bool(use_sinks),
            USE_FP32_IEEE=bool(use_fp32_ieee),
            SLIDING_WINDOW=int(sliding_window_val),
            BLOCK_Q=int(block_q),
            BLOCK_M=int(block_m),
            TOTAL_TOKENS=int(total_tokens),
            TOTAL_NUM_Q_BLOCKS=int(total_num_q_blocks),
            IS_PURE_DECODE=bool(decode_only),
            num_warps=warps_2d,
            num_stages=stages_2d,
        )

        (out,) = jax.named_call(triton_call, name="unified_attention")(
            queries,
            key_cache,
            value_cache,
            softmax_aux,
            block_tables,
            kv_lens,
            alibi_slopes,
            qq_bias,
            query_start_loc,
            float(softmax_scale),
            float(logits_soft_cap_val),
            int(num_seqs),
            kernel=_unified_attention_2d,
            out_shape=[jax.ShapeDtypeStruct(queries.shape, queries.dtype)],
            grid=lambda META: (int(grid_m_2d), int(num_kv_heads)),
            name="ejkernel::triton::unified_attention_2d",
            **metaparams_2d,
        )
        return out

    tokens_per_seg = max_kv_tokens // max(1, num_segments)
    if head_size_padded <= 128 and not use_fp32_ieee and block_m <= 16:
        # When page_size == 32, TILE_SIZE=32 hits the 1-block uniform-scalar fast path
        # (eliminating 2-block vector gather & 64-wide int64 multiply), doubles loop trip
        # count per CTA, and lifts B300 occupancy from 2 CTAs/SM (100 KB) to 3-4 CTAs/SM.
        if block_size == 32:
            tile_size_3d = 32
        else:
            tile_size_3d = 64 if tokens_per_seg >= 256 else 32
    elif head_size_padded <= 128 and not use_fp32_ieee:
        tile_size_3d = 32
    else:
        tile_size_3d = 16

    warps_3d = 4 if num_warps is None else (min(int(num_warps), 4) if block_m <= 16 else int(num_warps))
    stages_3d = _select_decode_stages(
        num_stages=num_stages,
        decode_only=True,
        use_fp32_ieee=use_fp32_ieee,
        block_m=block_m,
        tile_size=tile_size_3d,
        head_size_padded=head_size_padded,
        elem_bytes=elem_bytes,
        smem_budget=smem_budget,
    )

    num_segments_padded = max(1, int(triton.next_power_of_2(num_segments)))
    if num_segments_padded <= 16 and head_size_padded <= 128:
        reduce_warps = 2
    elif num_segments_padded >= 64 and head_size_padded >= 128:
        reduce_warps = 8
    else:
        reduce_warps = min(warps_3d, 4)

    segm_out_shape = jax.ShapeDtypeStruct((total_tokens, num_query_heads, num_segments, head_size_padded), jnp.float32)
    segm_ml_shape = jax.ShapeDtypeStruct((total_tokens, num_query_heads, num_segments), jnp.float32)

    metaparams_3d = dict(
        BT_STRIDE=int(bt_stride),
        STRIDE_Q_0=int(q_stride_0),
        STRIDE_Q_1=int(q_stride_1),
        QQ_BIAS_STRIDE_0=int(qq_bias_stride_0),
        STRIDE_K_0=int(k_stride_0),
        STRIDE_K_1=int(k_stride_1),
        STRIDE_K_2=int(k_stride_2),
        STRIDE_V_0=int(v_stride_0),
        STRIDE_V_1=int(v_stride_1),
        STRIDE_V_2=int(v_stride_2),
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=num_queries_per_kv,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size_3d,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=head_size_padded,
        USE_ALIBI_SLOPES=bool(use_alibi),
        USE_QQ_BIAS=bool(use_qq_bias),
        USE_SOFTCAP=bool(logits_soft_cap_val > 0),
        USE_SINKS=bool(use_sinks),
        USE_FP32_IEEE=bool(use_fp32_ieee),
        SLIDING_WINDOW=int(sliding_window_val),
        BLOCK_Q=int(block_q),
        BLOCK_M=int(block_m),
        NUM_SEGMENTS_PER_SEQ=num_segments,
        TOTAL_TOKENS=int(total_tokens),
        num_warps=warps_3d,
        num_stages=stages_3d,
    )

    segm_output, segm_max, segm_expsum = jax.named_call(triton_call, name="unified_attention")(
        queries,
        key_cache,
        value_cache,
        softmax_aux,
        block_tables,
        kv_lens,
        alibi_slopes,
        qq_bias,
        query_start_loc,
        float(softmax_scale),
        float(logits_soft_cap_val),
        int(num_seqs),
        kernel=_unified_attention_3d,
        out_shape=(segm_out_shape, segm_ml_shape, segm_ml_shape),
        grid=lambda META: (int(total_tokens) * int(num_kv_heads) * int(num_segments),),
        name="ejkernel::triton::unified_attention_3d",
        **metaparams_3d,
    )

    metaparams_reduce = dict(
        STRIDE_O_0=int(o_stride_0),
        STRIDE_O_1=int(o_stride_1),
        num_query_heads=num_query_heads,
        TILE_SIZE=tile_size_3d,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=head_size_padded,
        BLOCK_Q=int(block_q),
        NUM_SEGMENTS_PER_SEQ=num_segments,
        NUM_SEGMENTS_PADDED=num_segments_padded,
        IS_PURE_DECODE=bool(decode_only),
        num_warps=reduce_warps,
        num_stages=1,
    )

    (out,) = jax.named_call(triton_call, name="unified_attention")(
        segm_output,
        segm_max,
        segm_expsum,
        kv_lens,
        query_start_loc,
        int(num_seqs),
        kernel=_reduce_segments,
        out_shape=[jax.ShapeDtypeStruct(queries.shape, queries.dtype)],
        grid=lambda META: (int(total_tokens), int(num_query_heads)),
        name="ejkernel::triton::unified_attention_reduce_segments",
        **metaparams_reduce,
    )
    return out
