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

"""Ragged Paged Attention V3 TPU kernel implementation using Pallas.

This module provides an advanced ragged paged attention implementation for
Google TPUs, supporting mixed prefill and decode operations with optimized
KV cache management. Version 3 introduces enhanced features for production
inference workloads including sliding window attention and quantized KV cache.

Algorithm Overview:
    1. Mixed operation batching: Efficiently handles decode-only, prefill-only,
       and mixed sequences within a single kernel invocation
    2. Distribution-based scheduling: Uses a 3-tuple (decode_end, prefill_end,
       mixed_end) to partition sequences by operation type
    3. Double-buffered async DMA: Overlaps KV cache reads, query fetches, and
       output writes with computation
    4. In-place KV cache updates: Merges new K/V values directly into the
       paged cache during prefill operations
    5. Quantization support: Optional q_scale, k_scale, v_scale for INT8/FP8
       quantized inference

Key Features:
    - Mixed prefill/decode: Single kernel handles both operation types with
      optimized code paths for each
    - Chunked prefill: Processes prefill tokens in configurable chunk sizes
      for memory efficiency
    - Sliding window attention: Optional window-based masking for efficiency
      on long sequences
    - Attention sinks: Optional softmax auxiliary logits for streaming patterns
    - Logit soft capping: tanh-based capping for numerical stability
    - Quantized KV cache: Supports scaled quantization with separate k/v scales
    - Efficient memory layout: TPU-optimized packed tensor formats with
      dtype-specific packing factors

Memory Layout:
    - Queries: [num_kv_heads, max_tokens, num_q_per_kv // packing, packing, head_dim]
    - KV cache: [total_pages, page_size, num_kv_heads_x2 // packing, packing, head_dim]
    - Distribution: [3] containing (decode_end, prefill_end, mixed_end) indices

Kernel Grid:
    - Single dimension over sequences: grid = (num_seqs,)
    - Each program instance processes one complete sequence
    - Sequences are partitioned by type based on distribution array

Example:
    >>> # Mixed prefill and decode batch
    >>> output, updated_cache = ragged_paged_attention(
    ...     queries=q,                        # [max_tokens, num_q_heads, head_dim]
    ...     keys=k,                           # [max_tokens, num_kv_heads, head_dim]
    ...     values=v,                         # [max_tokens, num_kv_heads, head_dim]
    ...     kv_cache=cache,                   # Paged KV cache
    ...     kv_lens=jnp.array([128, 256, 1]), # Sequence lengths
    ...     block_tables=page_indices,        # Page lookup table
    ...     query_start_loc=jnp.array([0, 1, 33, 34]),  # Cumulative
    ...     distribution=jnp.array([1, 2, 3]),  # 1 decode, 1 prefill, 1 mixed
    ...     softmax_scale=1.0 / sqrt(head_dim),
    ...     chunk_prefill_size=32,
    ... )

Note:
    This kernel requires TPU v4 or later. For head_dim=64, use the specialized
    _pallas_impl_fwd_h64.py implementation which has optimizations for smaller
    head dimensions. The kernel automatically manages KV cache updates during
    prefill, writing new tokens to the appropriate pages.
"""

import functools
import math
from enum import Enum

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ejkernel.callib import ejit
from ejkernel.kernels._xla.ragged_page_attention_v3._sinks import pack_per_head_lanes

from ._utils import align_to, cdiv, get_dtype_packing, get_tpu_version, get_tuned_block_sizes

DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
_LOG2E = math.log2(math.e)

DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


class RpaCase(Enum):
    """Case split used to specialize decode, prefill, and mixed launches."""

    DECODE = 0
    PREFILL = 1
    MIXED = 2

    @property
    def symbol(self):
        return {
            RpaCase.DECODE: "d",
            RpaCase.PREFILL: "p",
            RpaCase.MIXED: "m",
        }[self]

    def get_range(self, distribution):
        assert distribution.shape == (3,)
        if self == RpaCase.DECODE:
            return 0, distribution[0]
        if self == RpaCase.PREFILL:
            return distribution[0], distribution[1]
        if self == RpaCase.MIXED:
            return distribution[1], distribution[2]
        raise ValueError(f"Unsupported RPA case: {self}")


def ref_ragged_paged_attention(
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
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    """Reference implementation of V3 ragged paged attention with KV cache write.

    Processes each sequence sequentially, updating the KV cache with new tokens
    and computing attention. Serves as ground truth for validating the Pallas
    kernel implementation. Supports sliding window, soft capping, quantization
    scales, and attention sinks.

    Args:
        queries: Query tokens [total_tokens, num_q_heads, head_dim].
        keys: Key tokens [total_tokens, num_kv_heads, head_dim].
        values: Value tokens [total_tokens, num_kv_heads, head_dim].
        kv_cache: Paged KV cache [num_pages, page_size, kv_heads_x2/packing, packing, head_dim].
        kv_lens: KV context lengths per sequence [max_num_seqs].
        block_tables: Flattened page table [max_num_seqs * pages_per_seq].
        query_start_loc: Cumulative query positions [max_num_seqs+1].
        distribution: Batch composition [3] (decode_end, prefill_end, total).
        softmax_aux: Optional attention sink logits [num_q_heads].
        softmax_scale: Scaling factor for QK^T.
        sliding_window: Optional window size for local attention.
        logits_soft_cap: Optional soft cap for logits.
        mask_value: Value for masked positions.
        q_scale: Optional quantization scale for queries.
        k_scale: Optional quantization scale for keys.
        v_scale: Optional quantization scale for values.

    Returns:
        Tuple of (attention_output, updated_kv_cache).
    """
    if mask_value is None:
        mask_value = DEFAULT_MASK_VALUE

    dynamic_validate_inputs(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    actual_head_dim = queries.shape[2]
    actual_num_q_heads = queries.shape[1]
    actual_num_kv_heads = keys.shape[1]
    merged_kv = merge_kv(keys, values)
    assert merged_kv.shape[-3:] == kv_cache.shape[-3:]

    _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim = kv_cache.shape
    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    assert num_kv_heads_x2 % 2 == 0
    assert actual_num_q_heads % actual_num_kv_heads == 0
    assert head_dim % 128 == 0
    assert get_dtype_packing(kv_cache.dtype) == kv_packing
    assert num_kv_heads_x2 == align_to(actual_num_kv_heads * 2, kv_packing)
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = block_tables.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    bkv_sz = None
    if sliding_window is not None:
        try:
            bkv_p, _ = get_tuned_block_sizes(
                queries.dtype,
                kv_cache.dtype,
                actual_num_q_heads,
                actual_num_kv_heads,
                actual_head_dim,
                page_size,
                queries.shape[0],
                pages_per_seq,
            )
        except NotImplementedError:
            bkv_p = 1
        bkv_sz = bkv_p * page_size
    outputs = []

    for i in range(distribution[-1]):
        q_start = query_start_loc[i]
        q_end = query_start_loc[i + 1]
        q_len = q_end - q_start

        kv_len = kv_lens[i]
        kv_start = 0
        if sliding_window is not None:
            kv_start = jnp.maximum(kv_len - q_len - sliding_window + 1, 0)
            kv_start = (kv_start // bkv_sz) * bkv_sz
        kv_len_eff = kv_len - kv_start
        indices_start = i * pages_per_seq
        start_page = kv_start // page_size
        end_page = start_page + cdiv(kv_len_eff, page_size)
        indices = block_tables[indices_start + start_page : indices_start + end_page]
        q = queries[q_start:q_end, :, :actual_head_dim]

        assert kv_len - q_len >= 0
        gathered_kv = kv_cache[indices]
        gathered_shape = gathered_kv.shape
        gathered_kv = gathered_kv.reshape(-1, *gathered_shape[-3:])
        gathered_kv = gathered_kv.at[kv_len_eff - q_len : kv_len_eff].set(merged_kv[q_start:q_end])
        kv_cache = kv_cache.at[indices].set(gathered_kv.reshape(gathered_shape))

        kv = gathered_kv.reshape(-1, num_kv_heads_x2, head_dim)[:, : actual_num_kv_heads * 2, :].reshape(
            -1, actual_num_kv_heads, head_dim * 2
        )
        kv = kv[:kv_len_eff]
        k = kv[:, :, :head_dim][:, :, :actual_head_dim]
        v = kv[:, :, head_dim:][:, :, :actual_head_dim]
        k = jnp.repeat(k, actual_num_q_heads_per_kv_head, axis=1)
        v = jnp.repeat(v, actual_num_q_heads_per_kv_head, axis=1)

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        attn = jnp.einsum("qhd,khd->hqk", q, k, preferred_element_type=jnp.float32)
        attn *= softmax_scale
        if k_scale is not None:
            attn *= k_scale
        if q_scale is not None:
            attn *= q_scale

        q_span = (kv_len - q_len) + jax.lax.broadcasted_iota(jnp.int32, attn.shape, 1)
        kv_span = kv_start + jax.lax.broadcasted_iota(jnp.int32, attn.shape, 2)
        mask = q_span < kv_span
        if sliding_window is not None:
            mask = jnp.logical_or(mask, q_span - sliding_window >= kv_span)
        if logits_soft_cap is not None:
            attn = logits_soft_cap * jnp.tanh(attn / logits_soft_cap)
        attn += jnp.where(mask, mask_value, 0.0)

        if softmax_aux is not None:
            reshaped_attention_sink = softmax_aux.reshape(actual_num_q_heads, 1, 1)
            reshaped_attention_sink = jnp.repeat(reshaped_attention_sink, q_len, axis=1)
            attn = jnp.concat([reshaped_attention_sink, attn], axis=2)
            attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)
            attn = attn[..., 1:]
        else:
            attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)

        out = jnp.einsum("hqk,khd->qhd", attn, v).astype(queries.dtype)
        if v_scale is not None:
            out *= v_scale

        outputs.append(out)

    result = jnp.concatenate(outputs, axis=0)
    return result, kv_cache


def get_smem_estimate_bytes(max_num_seqs, pages_per_seq):
    """Estimate scalar memory (SMEM) usage for the kernel's prefetched data.

    Computes the total SMEM needed for scalar prefetch arrays including
    kv_lens, block_tables, query_start_loc, distribution, and scratch
    index buffers. Each array is aligned to 128 elements with 32-bit words.

    Args:
        max_num_seqs: Maximum number of sequences in the batch.
        pages_per_seq: Maximum number of pages per sequence.

    Returns:
        Estimated SMEM usage in bytes.
    """
    total_bits = (
        align_to(max_num_seqs, 128) * 32
        + align_to(max_num_seqs * pages_per_seq, 128) * 32
        + align_to(max_num_seqs + 1, 128) * 32
        + 128 * 32
        + 128 * 32
        + 128 * 32
        + 128 * 32
    )
    return cdiv(total_bits, 8)


def get_vmem_estimate_bytes(
    actual_num_kv_heads,
    actual_num_q_heads_per_kv_head,
    actual_head_dim,
    bq_sz,
    bkv_sz,
    q_dtype,
    kv_dtype,
    *,
    num_kv_slots: int = 2,
):
    """Estimate vector memory (VMEM) usage for the kernel's scratch buffers.

    Computes the total VMEM needed for multi-buffered KV blocks,
    double-buffered query blocks, softmax accumulators (l, m), and
    the output accumulator. Used to verify the kernel fits within
    the TPU's VMEM budget.

    Args:
        actual_num_kv_heads: Number of KV attention heads.
        actual_num_q_heads_per_kv_head: Query heads per KV head (GQA ratio).
        actual_head_dim: Unpadded head dimension.
        bq_sz: Number of query tokens per block.
        bkv_sz: Number of KV tokens per block.
        q_dtype: Query dtype for packing factor calculation.
        kv_dtype: KV cache dtype for packing factor calculation.
        num_kv_slots: Number of KV ring-buffer slots in VMEM (default 2).

    Returns:
        Estimated VMEM usage in bytes.
    """
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    bkv_stride = cdiv(actual_num_kv_heads * 2, kv_packing)
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    head_dim = align_to(actual_head_dim, 128)

    # Explicit multi-buffered scratch allocations plus the live working set
    # inside the KV block loop (unpacked bk/bv + temporary mask + fp32 s/p/mask).
    kv_elem_bits = 32 // kv_packing
    total_bits = (
        (num_kv_slots * bkv_sz * bkv_stride * kv_packing * head_dim) * kv_elem_bits
        + 2 * (2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim) * (32 // q_packing)
        + 2 * (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * 128) * 32
        + (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim) * 32
        + (bkv_sz * head_dim) * (2 * kv_elem_bits + 16)
        + (3 * bq_sz * num_q_heads_per_kv_head * bkv_sz) * 32
    )
    return cdiv(total_bits, 8)


DEFAULT_SCOPED_VMEM_LIMIT_BYTES = 12 << 20
TPU_V6E_COMPILER_VMEM_LIMIT_BYTES = 96 << 20


def _effective_scoped_vmem_limit_bytes(vmem_limit_bytes: int | None, *, tpu_version: int = -1) -> int:
    """Return scoped VMEM budget for RPA v3 block clamping.

    Uses 48 MiB on >=64 MiB TPUs (v6e with 128 MiB physical VMEM, v7), 24 MiB
    on 32 MiB TPUs (v5p), and 12 MiB on 16 MiB TPUs (v4/v5e). Explicit
    ``vmem_limit_bytes`` overrides are honored up to 75% of physical VMEM.
    """
    default_limit = DEFAULT_SCOPED_VMEM_LIMIT_BYTES
    hard_cap = default_limit
    try:
        cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
        if cap >= (64 << 20):
            default_limit = 48 << 20
            hard_cap = int(cap * 0.75)
        elif cap >= (32 << 20):
            default_limit = 24 << 20
            hard_cap = int(cap * 0.75)
        elif cap > 0:
            default_limit = min(DEFAULT_SCOPED_VMEM_LIMIT_BYTES, int(cap * 0.75))
            hard_cap = default_limit
    except Exception:
        pass
    if vmem_limit_bytes is not None:
        return min(int(vmem_limit_bytes), hard_cap)
    return default_limit


def _clamp_block_sizes_to_vmem(
    *,
    actual_num_kv_heads,
    actual_num_q_heads_per_kv_head,
    actual_head_dim,
    page_size,
    q_dtype,
    kv_dtype,
    bkv_p,
    bq_sz,
    vmem_limit_bytes,
    case: RpaCase = RpaCase.MIXED,
    tpu_version: int = -1,
):
    """Clamp TPU block sizes until scratch buffers fit within scoped VMEM."""
    del case
    limit = _effective_scoped_vmem_limit_bytes(vmem_limit_bytes, tpu_version=tpu_version)

    bkv_p = max(1, int(bkv_p))
    bq_sz = max(1, int(bq_sz))

    def _estimate(cur_bkv_p: int, cur_bq_sz: int) -> int:
        return get_vmem_estimate_bytes(
            actual_num_kv_heads=actual_num_kv_heads,
            actual_num_q_heads_per_kv_head=actual_num_q_heads_per_kv_head,
            actual_head_dim=actual_head_dim,
            bq_sz=cur_bq_sz,
            bkv_sz=cur_bkv_p * page_size,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )

    estimate = _estimate(bkv_p, bq_sz)
    while estimate > limit and bkv_p > 1:
        bkv_p = max(1, bkv_p // 2)
        estimate = _estimate(bkv_p, bq_sz)
    while estimate > limit and bq_sz > 1:
        bq_sz = max(1, bq_sz // 2)
        estimate = _estimate(bkv_p, bq_sz)
    return bkv_p, bq_sz


def get_kv_cache_shape(
    total_num_pages,
    page_size,
    actual_num_kv_heads,
    actual_head_dim,
    kv_dtype,
):
    """Compute the TPU-optimized KV cache tensor shape.

    Determines the full shape of the paged KV cache with proper padding
    and packing for TPU memory layout. Keys and values are interleaved
    (num_kv_heads * 2) and packed according to dtype bit width.

    Args:
        total_num_pages: Total number of pages in the cache pool.
        page_size: Number of tokens per page.
        actual_num_kv_heads: Number of KV attention heads (before padding).
        actual_head_dim: Head dimension (before padding to 128 alignment).
        kv_dtype: KV cache dtype for packing factor calculation.

    Returns:
        Tuple of (total_num_pages, page_size, num_kv_heads_x2 // packing,
        packing, head_dim_padded).
    """
    kv_packing = get_dtype_packing(kv_dtype)
    return (
        total_num_pages,
        page_size,
        align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
        kv_packing,
        align_to(actual_head_dim, 128),
    )


def has_bank_conflicts(stride, distance=24, num_banks=32):
    """Return whether a VMEM stride is likely to trigger bank conflicts."""
    banks = set()
    for i in range(distance):
        bank = (i * stride) % num_banks
        if bank in banks:
            return True
        banks.add(bank)
    return False


def _ragged_paged_attention_kernel(*args, **kwargs):
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx)
    def _(seq_idx):
        return _ragged_paged_attention_kernel_loop(
            seq_idx,
            *args,
            **kwargs,
        )


def _ragged_paged_attention_kernel_loop(
    seq_idx,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    distribution_ref,
    sem_ids_ref,
    bo_ids_ref,
    bkv_update_ids_ref,
    first_nonempty_ref,
    q_hbm_ref,
    kv_hbm_ref,
    kv_cache_hbm_ref,
    attention_sink_ref,
    alibi_ref,
    o_hbm_ref,
    updated_kv_cache_hbm_ref,
    bkv_x2_ref,
    bq_x2_ref,
    bo_x2_ref,
    sems,
    l_ref,
    m_ref,
    acc_ref,
    *,
    softmax_scale: float,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    mask_value: float = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    chunk_size: int | None = None,
    bkv_p,
    bq_sz,
    static_q_len: int | None = None,
    case: RpaCase = RpaCase.MIXED,
    tpu_version: int = -1,
    prefetch_depth: int = 1,
):
    """Pallas TPU kernel for ragged paged attention V3 with KV cache write.

    This is the core kernel function that runs on each TPU core. Each program
    instance processes one complete sequence from the batch, performing:

    1. Double-buffered async DMA to fetch KV cache pages and query blocks
    2. Flash attention with online softmax across KV blocks
    3. In-place KV cache updates by writing new K/V tokens back to pages
    4. Double-buffered output writeback

    The kernel handles three sequence types based on the distribution array:
    - Decode sequences (seq_idx < decode_end): Single token, static q_len=1
    - Prefill sequences (decode_end <= seq_idx < prefill_end): Chunked prefill
    - Mixed sequences (prefill_end <= seq_idx < mixed_end): Variable length

    Args:
        kv_lens_ref: SMEM ref to KV context lengths [max_num_seqs].
        page_indices_ref: SMEM ref to flattened page table [max_seqs * pages_per_seq].
        cu_q_lens_ref: SMEM ref to cumulative query lengths [max_num_seqs+1].
        distribution_ref: SMEM ref to batch composition [3].
        sem_ids_ref: SMEM ref to current semaphore indices [3].
        bo_ids_ref: SMEM ref to output block tracking indices [4].
        bkv_update_ids_ref: SMEM ref to KV cache update tracking indices [6].
        q_hbm_ref: HBM ref to query tensor.
        kv_hbm_ref: HBM ref to new KV tokens tensor.
        kv_cache_hbm_ref: HBM ref to existing KV cache (input).
        attention_sink_ref: VMEM ref to attention sink logits or None.
        alibi_ref: VMEM ref ``[num_kv_heads, num_q_heads_per_kv_head, 128]`` (f32,
            slope repeated along the lane axis) or None.
        o_hbm_ref: HBM ref to output tensor.
        updated_kv_cache_hbm_ref: HBM ref to updated KV cache (output).
        bkv_x2_ref: VMEM double-buffer for KV cache blocks.
        bq_x2_ref: VMEM double-buffer for query blocks.
        bo_x2_ref: VMEM double-buffer for output blocks.
        sems: DMA semaphores [4, 2] for (bkv, bq, bo, bkv_update) x 2 buffers.
        l_ref: VMEM scratch for softmax normalizer (denominator).
        m_ref: VMEM scratch for softmax running maximum.
        acc_ref: VMEM scratch for attention output accumulator.
        softmax_scale: Scaling factor for QK^T dot products.
        sliding_window: Optional sliding window size for local attention.
        logits_soft_cap: Optional soft cap for attention logits.
        mask_value: Value used for masked (future) positions.
        q_scale: Optional quantization scale for queries.
        k_scale: Optional quantization scale for keys.
        v_scale: Optional quantization scale for values.
        chunk_prefill_size: Chunk size for prefill sequences.
        chunk_size: Optional chunked-local-attention size ``C``; a query at ``q``
            sees key ``k`` only if ``k <= q`` and ``k // C == q // C``.
        bkv_p: Number of KV pages per attention block.
        bq_sz: Number of query tokens per attention block.
    """
    assert q_hbm_ref.shape == o_hbm_ref.shape
    assert q_hbm_ref.shape[-1] == kv_cache_hbm_ref.shape[-1]
    (
        actual_num_kv_heads,
        _max_num_tokens,
        num_q_heads_per_kv_head_per_packing,
        q_packing,
        head_dim,
    ) = q_hbm_ref.shape
    (
        _total_num_pages,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        _,
    ) = kv_cache_hbm_ref.shape
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_packing * q_packing
    q_dtype = q_hbm_ref.dtype
    kv_dtype = kv_cache_hbm_ref.dtype
    assert o_hbm_ref.dtype == q_dtype
    assert get_dtype_packing(q_dtype) == q_packing
    assert get_dtype_packing(kv_dtype) == kv_packing
    assert head_dim % 128 == 0
    bkv_sz = bkv_p * page_size
    num_kv_slots = bkv_x2_ref.shape[0]
    bkv_stride = bkv_x2_ref.shape[2]
    start_seq_idx, end_seq_idx = case.get_range(distribution_ref)
    use_deep_prefetch = case == RpaCase.DECODE and prefetch_depth > 1
    use_page_aligned_sw_decode = case == RpaCase.DECODE and sliding_window is not None and chunk_size is None
    _has_annotate = hasattr(pltpu, "annotate")

    def q_len_of(s):
        return cu_q_lens_ref[s + 1] - cu_q_lens_ref[s]

    def next_nonempty_seq(idx):
        # Rows with zero scheduled tokens (budget-skipped or async-retired
        # requests) are legitimate mid-batch: they run zero block iterations,
        # so routing the fetch pipeline through them strands the next row's
        # DMA semaphore and hangs the device. O(1) lookup from precomputed SMEM table.
        in_bounds = idx < end_seq_idx
        safe_idx = jnp.minimum(idx, max_num_seqs - 1)
        return lax.select(in_bounds, jnp.minimum(first_nonempty_ref[safe_idx], end_seq_idx), end_seq_idx)

    def first_visible_kv(processed_q_len):
        # Lowest key position that can be visible to the query at ``processed_q_len``
        # under the sliding window and/or chunked-local mask. Every KV block that
        # ends before it is fully masked and is skipped (never fetched).
        # The sliding-window mask keeps ``kv_pos > q_pos - sliding_window``,
        # i.e. ``kv_pos >= q_pos - sliding_window + 1``.
        lo = 0
        if sliding_window is not None:
            lo = jnp.maximum(processed_q_len - sliding_window + 1, 0)
        if chunk_size is not None:
            lo = jnp.maximum(lo, (processed_q_len // chunk_size) * chunk_size)
        return lo

    def seq_start_page_of(s):
        if not use_page_aligned_sw_decode:
            return 0
        return first_visible_kv(kv_lens_ref[s] - 1) // page_size

    def num_bkv_decode_of(s):
        if not use_page_aligned_sw_decode:
            return cdiv(kv_lens_ref[s], bkv_sz)
        return cdiv(kv_lens_ref[s] - seq_start_page_of(s) * page_size, bkv_sz)

    def start_bkv_idx_of(s):
        if use_page_aligned_sw_decode or (sliding_window is None and chunk_size is None):
            return 0
        gap = kv_lens_ref[s] - q_len_of(s)
        return first_visible_kv(gap) // bkv_sz

    def advance_decode_block(s, b):
        is_valid = s < end_seq_idx
        safe_s = jnp.minimum(s, end_seq_idx - 1)
        next_b = b + 1
        is_last = next_b >= num_bkv_decode_of(safe_s)
        next_s = lax.select(is_last, next_nonempty_seq(s + 1), s)
        safe_next_s = jnp.minimum(next_s, end_seq_idx - 1)
        next_b = lax.select(is_last, start_bkv_idx_of(safe_next_s), next_b)
        return lax.select(is_valid, next_s, end_seq_idx), lax.select(is_valid, next_b, 0)

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len

    next_seq_after_cur = next_nonempty_seq(seq_idx + 1)
    next_seq_start_bkv_idx = 0
    if sliding_window is not None or chunk_size is not None:
        next_seq_start_bkv_idx = start_bkv_idx_of(jnp.minimum(next_seq_after_cur, end_seq_idx - 1))

    use_exp2 = logits_soft_cap is None and alibi_ref is None and attention_sink_ref is None
    use_causal_mask = case != RpaCase.DECODE

    def flash_attention_step1_qk_softmax(
        q,
        k,
        v,
        head_l_ref,
        head_m_ref,
        *,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        kv_head_idx,
    ):
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        chunk_sz = k.shape[0]
        assert k.shape == (chunk_sz, head_dim)
        assert v.shape == (chunk_sz, head_dim)
        assert k.dtype == v.dtype

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        s = jnp.matmul(q, k.T, preferred_element_type=jnp.float32)
        s_scale = float(softmax_scale) * (_LOG2E if use_exp2 else 1.0)
        if k_scale is not None:
            s_scale *= k_scale
        if q_scale is not None:
            s_scale *= q_scale
        s *= s_scale

        actual_bq_c = q.shape[0] // num_q_heads_per_kv_head
        use_int16_mask = (
            tpu_version >= 6
            and get_dtype_packing(q_dtype) != 1
            and alibi_ref is None
            and chunk_size is None
            and (chunk_sz + actual_bq_c) <= jnp.iinfo(jnp.int16).max
        )
        mask_int_ty = jnp.int16 if use_int16_mask else jnp.int32
        kv_span_limit = jnp.clip(effective_kv_len - processed_kv_len, 0, chunk_sz).astype(mask_int_ty)
        k_span_local = lax.broadcasted_iota(mask_int_ty, s.shape, 1)

        mask = k_span_local >= kv_span_limit
        if use_causal_mask:
            q_row = (lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head).astype(mask_int_ty)
            delta_q = jnp.clip(processed_q_len - processed_kv_len, -(actual_bq_c + 1), chunk_sz + 1).astype(mask_int_ty)
            q_span_local = delta_q + q_row
            mask = jnp.logical_or(mask, q_span_local < k_span_local)
            if sliding_window is not None:
                delta_sw = jnp.clip(
                    processed_q_len - processed_kv_len - sliding_window,
                    -(actual_bq_c + 1),
                    chunk_sz + 1,
                ).astype(mask_int_ty)
                mask = jnp.logical_or(mask, delta_sw + q_row >= k_span_local)
        elif sliding_window is not None:
            delta_sw = jnp.clip(
                processed_q_len - processed_kv_len - sliding_window,
                -(actual_bq_c + 1),
                chunk_sz + 1,
            ).astype(mask_int_ty)
            mask = jnp.logical_or(mask, delta_sw >= k_span_local)

        if chunk_size is not None:
            q_span_abs = processed_q_len + lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
            k_span_abs = processed_kv_len + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            mask = jnp.logical_or(mask, q_span_abs // chunk_size != k_span_abs // chunk_size)

        if logits_soft_cap is not None:
            s = logits_soft_cap * jnp.tanh(s / logits_soft_cap)
        if alibi_ref is not None:
            # Rows are laid out (query token, head-in-group); add slope_h * absolute key position.
            q_span_abs = processed_q_len + lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
            k_span_abs = processed_kv_len + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            slopes = jnp.concat([alibi_ref[kv_head_idx]] * actual_bq_c, axis=0)
            # slope * (k - q) == slope * k under softmax, but stays small at long context.
            s += broadcast_minor(slopes, s.shape) * (k_span_abs - q_span_abs).astype(jnp.float32)
        s = jnp.where(mask, mask_value, s)
        s_rowmax = jnp.max(s, axis=1, keepdims=True)

        m_prev = head_m_ref[...]
        m_curr = jnp.maximum(m_prev, s_rowmax)
        head_m_ref[...] = m_curr
        # A row with no visible key yet (mask_value=-inf, no sink) has m_curr == -inf; shift by a
        # finite 0 there so exp(-inf - 0) == 0 instead of exp(-inf - -inf) == NaN (r11 S02-1: the
        # last query block may traverse fully masked leading KV blocks to write the cache).
        m_shift = jnp.where(m_curr == -jnp.inf, 0.0, m_curr)
        if use_exp2:
            p = jnp.exp2(s - broadcast_minor(m_shift, s.shape))
            exp_m_diff = jnp.exp2(m_prev - m_shift)
        else:
            p = jnp.exp(s - broadcast_minor(m_shift, s.shape))
            exp_m_diff = jnp.exp(m_prev - m_shift)

        p_rowsum = jnp.sum(p, axis=1, keepdims=True)
        l_prev = head_l_ref[...]
        head_l_ref[...] = exp_m_diff * l_prev + p_rowsum
        return p, v, exp_m_diff

    def flash_attention_step2_pv(
        p,
        v,
        exp_m_diff,
        head_acc_ref,
    ):
        p_cast = p.astype(v.dtype) if v.dtype in (jnp.bfloat16, jnp.float16) else p
        pv = jnp.matmul(p_cast, v, preferred_element_type=jnp.float32)
        if v_scale is not None:
            pv *= v_scale
        o_prev = head_acc_ref[...]
        head_acc_ref[...] = broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False):
        sem = sems.at[0, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]

        cache_hbm_shape = kv_cache_hbm_ref.shape
        cache_hbm_ref = kv_cache_hbm_ref.reshape(cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:])
        kv_len = kv_lens_ref[seq_idx]
        kv_p_start = seq_start_page_of(seq_idx) + bkv_idx * bkv_p
        kv_len_start = kv_p_start * page_size
        q_start = cu_q_lens_ref[seq_idx]
        q_end = cu_q_lens_ref[seq_idx + 1]
        q_len = q_end - q_start

        kv_left = kv_len - kv_len_start
        kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        kv_left_frm_new = kv_left - kv_left_frm_cache
        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, bkv_sz)
        bkv_sz_frm_new = jnp.minimum(jnp.maximum(bkv_sz - kv_left_frm_cache, 0), kv_left_frm_new)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        # Skip leading cached pages strictly before first_visible_kv(kv_len - q_len)
        # on non-page-aligned paths (prefill/mixed or chunk_size).
        if not use_page_aligned_sw_decode and (sliding_window is not None or chunk_size is not None):
            skip_cache_pages = jnp.clip((first_visible_kv(kv_len - q_len) - kv_len_start) // page_size, 0, bkv_p)
            skip_cache_rows = skip_cache_pages * page_size
        else:
            skip_cache_pages = 0
            skip_cache_rows = 0

        if not wait:
            wait_update_kv_cache(bkv_sem_idx)

            @pl.when(bkv_sz_frm_cache > skip_cache_rows)
            def _fetch_bkv_from_cache():
                for i in range(bkv_p):
                    sz = jnp.clip(kv_left_frm_cache - i * page_size, 0, page_size)
                    if not use_page_aligned_sw_decode and (sliding_window is not None or chunk_size is not None):
                        sz = jnp.where(i >= skip_cache_pages, sz, 0)
                    page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                    safe_page = jnp.where(sz > 0, page_indices_ref[page_idx], 0)
                    _async_copy(
                        cache_hbm_ref.at[pl.ds(safe_page * page_size, sz)],
                        vmem_ref.at[pl.ds(i * page_size, sz)],
                        sem,
                        wait=False,
                    )

            @pl.when(bkv_sz_frm_new > 0)
            def _fetch_bkv_from_new_kv():
                new_kv_len_start = q_end - kv_left_frm_new
                _async_copy(
                    kv_hbm_ref.at[pl.ds(new_kv_len_start, bkv_sz_frm_new)],
                    vmem_ref.at[pl.ds(bkv_sz_frm_cache, bkv_sz_frm_new)],
                    sem,
                    wait=False,
                )
        else:
            total_fetched = (bkv_sz_frm_cache - skip_cache_rows) + bkv_sz_frm_new

            @pl.when(total_fetched > 0)
            def _wait_bkv_dma():
                dst = vmem_ref.at[pl.ds(0, total_fetched)]
                _async_copy(dst, dst, sem, wait=True)

        return kv_len_start + bkv_sz_frm_cache, bkv_sz_frm_new, bkv_sz_frm_cache

    def _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row, *, wait=False):
        sem = sems.at[3, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]
        bkv_id = offset // bkv_sz
        kv_p_start = offset // page_size
        kv_p_end = cdiv(offset + update_sz, page_size)
        ignore = offset % page_size
        p_ignore = kv_p_start - bkv_id * bkv_p
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        cache_hbm_shape = updated_kv_cache_hbm_ref.shape
        cache_hbm_ref = updated_kv_cache_hbm_ref.reshape(cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:])

        def loop_body(i, states):
            rem_update_sz, cur_ignore = states
            sz = jnp.minimum(page_size - cur_ignore, rem_update_sz)

            _async_copy(
                vmem_ref.at[pl.ds((p_ignore + i) * page_size + cur_ignore, sz)],
                cache_hbm_ref.at[
                    pl.ds(
                        page_indices_ref[page_indices_offset + i] * page_size + cur_ignore,
                        sz,
                    )
                ],
                sem,
                wait=False,
            )
            return rem_update_sz - sz, 0

        if not wait:
            if case == RpaCase.DECODE:
                # Decode always writes a single token into one page slot; vmem_row
                # comes directly from _fetch_bkv (bkv_sz_frm_cache) so page-aligned
                # sliding-window decode writes from the exact VMEM row.
                _async_copy(
                    vmem_ref.at[pl.ds(vmem_row, 1)],
                    cache_hbm_ref.at[pl.ds(page_indices_ref[page_indices_offset] * page_size + ignore, 1)],
                    sem,
                    wait=False,
                )
            else:
                lax.fori_loop(
                    0,
                    kv_p_end - kv_p_start,
                    loop_body,
                    (update_sz, ignore),
                    unroll=False,
                )
        else:
            dst = cache_hbm_ref.at[pl.ds(0, 1 if case == RpaCase.DECODE else update_sz)]
            _async_copy(dst, dst, sem, wait=True)

    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        vmem_ref = bq_x2_ref.at[bq_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bq_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        _async_copy(
            q_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            vmem_ref.at[:, pl.ds(0, sz)],
            sem,
            wait,
        )

    def _send_bo(seq_idx, bo_idx, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bo_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        _async_copy(
            vmem_ref.at[:, pl.ds(0, sz)],
            o_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            sem,
            wait,
        )

    def start_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

    def wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, wait=True)

    def start_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx)

    def wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx, wait=True)

    def start_send_bo(seq_idx, bo_idx, bo_sem_idx):
        bo_ids_ref[bo_sem_idx] = seq_idx
        bo_ids_ref[bo_sem_idx + 2] = bo_idx
        _send_bo(seq_idx, bo_idx, bo_sem_idx)

    def wait_send_bo(bo_sem_idx):
        old_seq_idx = bo_ids_ref[bo_sem_idx]
        old_bo_idx = bo_ids_ref[bo_sem_idx + 2]

        @pl.when(jnp.logical_and(start_seq_idx <= old_seq_idx, old_seq_idx <= seq_idx))
        def _():
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row):
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + num_kv_slots] = offset
        bkv_update_ids_ref[bkv_sem_idx + 2 * num_kv_slots] = update_sz
        bkv_update_ids_ref[bkv_sem_idx + 3 * num_kv_slots] = vmem_row
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 2 * num_kv_slots]

        @pl.when(update_sz > 0)
        def _():
            seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + num_kv_slots]
            vmem_row = bkv_update_ids_ref[bkv_sem_idx + 3 * num_kv_slots]
            bkv_update_ids_ref[bkv_sem_idx + 2 * num_kv_slots] = 0
            _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row, wait=True)

    def strided_load(ref, start, sz, step, *, dtype=None):
        assert get_dtype_packing(ref.dtype) == 1
        assert len(ref.shape) == 2
        r, l = ref.shape
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        vec = jnp.concat([ref[pl.ds(start + i, sz // step, step)] for i in range(folds)], axis=1)
        if dtype is not None:
            vec = pltpu.bitcast(vec, dtype)
        return vec

    def strided_store(ref, start, sz, step, val):
        assert get_dtype_packing(ref.dtype) == 1
        assert ref.dtype == val.dtype
        assert ref.shape == val.shape
        assert len(ref.shape) == 2
        r, l = ref.shape
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        for i in range(folds):
            ref[pl.ds(start + i, sz // step, step)] = val[:, i * 128 : (i + 1) * 128]

    def load_bq(bq_sem_idx, kv_head_idx, start, sz):
        q_ref = (
            bq_x2_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(bq_sz * num_q_heads_per_kv_head_per_packing, head_dim)
        )
        if _has_annotate:
            q_ref = pltpu.annotate(q_ref, no_hazard_no_deps=True)
        return strided_load(
            q_ref,
            start * num_q_heads_per_kv_head_per_packing,
            sz * num_q_heads_per_kv_head_per_packing,
            1,
            dtype=q_dtype,
        )

    def load_bkv(bkv_sem_idx, kv_head_idx, start, sz):
        start_row = start * bkv_stride
        span = sz * bkv_stride
        step = bkv_stride
        kv_ref = bkv_x2_ref.bitcast(jnp.uint32).at[bkv_sem_idx].reshape(bkv_sz * step, head_dim)
        if _has_annotate:
            kv_ref = pltpu.annotate(kv_ref, no_hazard_no_deps=True)

        if kv_packing == 1:
            offset = kv_head_idx * 2
            k = strided_load(kv_ref, start_row + offset, span, step, dtype=kv_dtype)
            v = strided_load(kv_ref, start_row + offset + 1, span, step, dtype=kv_dtype)
            return k, v

        if kv_packing == 2:
            kv = strided_load(kv_ref, start_row + kv_head_idx, span, step)
            k = pltpu.bitcast(kv.astype(jnp.uint16), kv_dtype)
            v = pltpu.bitcast((kv >> 16).astype(jnp.uint16), kv_dtype)
            return k, v

        num_kv_per_load = kv_packing // 2
        offset = kv_head_idx // num_kv_per_load
        kv_idx_in_load = kv_head_idx % num_kv_per_load
        kv = strided_load(kv_ref, start_row + offset, span, step)
        bitwidth = 32 // kv_packing
        repack_ty = jnp.dtype(f"uint{bitwidth}")
        shift = kv_idx_in_load * 2 * bitwidth
        k_bits = kv if shift == 0 else (kv >> shift)
        v_bits = k_bits >> bitwidth
        return (
            pltpu.bitcast(k_bits.astype(repack_ty), kv_dtype),
            pltpu.bitcast(v_bits.astype(repack_ty), kv_dtype),
        )

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])

        return jnp.concatenate([src for _ in range(target_minor // src.shape[-1])], axis=-1)[..., : shape[-1]]

    def get_start_bkv_idx(processed_q_len):
        if sliding_window is None and chunk_size is None:
            return 0
        return first_visible_kv(processed_q_len) // bkv_sz

    def process():
        if static_q_len is None:
            actual_bq_sz = bq_sz
            num_bq = cdiv(q_len, actual_bq_sz)
        else:
            actual_bq_sz = min(bq_sz, static_q_len)
            num_bq = cdiv(static_q_len, actual_bq_sz)

        def bq_start_bkv_idx(bq_idx):
            start = get_start_bkv_idx(kv_q_gap + bq_idx * actual_bq_sz)
            if sliding_window is None and chunk_size is None:
                return start
            # The LAST query block writes the new KV tokens to the cache (update_cur_bkv_to_cache),
            # so it must visit every block holding a new token, even blocks fully masked for its
            # attention by the window / chunk. Earlier query blocks keep the tight start; block 0
            # already starts at or before ``kv_q_gap``, so the next-sequence prefetch is unchanged.
            # A fully masked leading block is harmless: a finite mask value is wiped by
            # exp(mask_value - m) == 0 once the query's own (always visible) block arrives, and
            # with mask_value=-inf the flash update shifts by 0 while m == -inf (r11 S02-1), so the
            # block contributes exactly zero instead of NaN.
            return jnp.where(bq_idx == num_bq - 1, jnp.minimum(start, kv_q_gap // bkv_sz), start)

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, next_seq_after_cur, seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx, *, num_bkv):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, next_seq_after_cur, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)

            next_bq_start_bkv_idx = bq_start_bkv_idx(bq_idx + 1)
            next_bkv_idx = lax.select(is_last_bkv, next_bq_start_bkv_idx, next_bkv_idx)
            next_bkv_idx = lax.select(is_last_bq, next_seq_start_bkv_idx, next_bkv_idx)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        def compute_with_bq(bq_idx, _):
            acc_ref[...] = jnp.full_like(acc_ref, 0.0)
            if attention_sink_ref is not None:
                l_ref[...] = jnp.full_like(l_ref, 1.0)
                m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
                for kv_head_idx in range(actual_num_kv_heads):
                    sinks = attention_sink_ref[kv_head_idx]
                    m_ref.at[kv_head_idx, : actual_bq_sz * num_q_heads_per_kv_head][...] = jnp.concat(
                        [sinks] * actual_bq_sz, axis=0
                    )
            else:
                l_ref[...] = jnp.full_like(l_ref, 0.0)
                m_ref[...] = jnp.full_like(m_ref, -jnp.inf)

            processed_q_len = kv_q_gap + bq_idx * actual_bq_sz
            seq_base_kv = seq_start_page_of(seq_idx) * page_size
            start_bkv_idx = 0 if use_page_aligned_sw_decode else bq_start_bkv_idx(bq_idx)
            effective_kv_len = jnp.minimum(kv_len, processed_q_len + actual_bq_sz)
            end_bkv_idx = cdiv(effective_kv_len - seq_base_kv, bkv_sz)

            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx)

            @pl.when(next_seq_idx < end_seq_idx)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            def compute_with_bkv(bkv_idx, _):
                assert bkv_sz % kv_packing == 0
                processed_kv_len = seq_base_kv + bkv_idx * bkv_sz

                bkv_sem_idx = sem_ids_ref[1]
                if use_deep_prefetch:
                    sem_ids_ref[1] = lax.select(bkv_sem_idx == num_kv_slots - 1, 0, bkv_sem_idx + 1)
                    cur_pf_s = sem_ids_ref[4]
                    cur_pf_b = sem_ids_ref[5]
                    cur_pf_slot = sem_ids_ref[3]

                    @pl.when(cur_pf_s < end_seq_idx)
                    def prefetch_next_bkv():
                        start_fetch_bkv(cur_pf_s, cur_pf_b, cur_pf_slot)
                        ns, nb = advance_decode_block(cur_pf_s, cur_pf_b)
                        sem_ids_ref[4] = ns
                        sem_ids_ref[5] = nb
                        sem_ids_ref[3] = lax.select(cur_pf_slot == num_kv_slots - 1, 0, cur_pf_slot + 1)
                else:
                    next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                        seq_idx,
                        bq_idx,
                        bkv_idx,
                        bkv_sem_idx,
                        num_bkv=end_bkv_idx,
                    )

                    @pl.when(next_seq_idx < end_seq_idx)
                    def prefetch_next_bkv():
                        sem_ids_ref[1] = next_bkv_sem_idx
                        start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                @pl.when(bkv_idx == start_bkv_idx)
                def wait_cur_bq():
                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)

                offset, update_sz, vmem_row = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row)

                prev_kv_head = None
                prev_p = None
                prev_v = None
                prev_exp_m_diff = None

                for kv_head_idx in range(actual_num_kv_heads):
                    bk, bv = load_bkv(bkv_sem_idx, kv_head_idx, 0, bkv_sz)
                    bq = load_bq(bq_sem_idx, kv_head_idx, 0, bq_sz)
                    cur_p, cur_v, cur_exp_m_diff = flash_attention_step1_qk_softmax(
                        bq,
                        bk,
                        bv,
                        l_ref.at[kv_head_idx],
                        m_ref.at[kv_head_idx],
                        processed_q_len=processed_q_len,
                        processed_kv_len=processed_kv_len,
                        effective_kv_len=effective_kv_len,
                        kv_head_idx=kv_head_idx,
                    )
                    if prev_kv_head is not None:
                        flash_attention_step2_pv(
                            prev_p,
                            prev_v,
                            prev_exp_m_diff,
                            acc_ref.at[prev_kv_head],
                        )
                    prev_kv_head = kv_head_idx
                    prev_p = cur_p
                    prev_v = cur_v
                    prev_exp_m_diff = cur_exp_m_diff

                assert prev_kv_head is not None
                flash_attention_step2_pv(
                    prev_p,
                    prev_v,
                    prev_exp_m_diff,
                    acc_ref.at[prev_kv_head],
                )

            lax.fori_loop(start_bkv_idx, end_bkv_idx, compute_with_bkv, None, unroll=False)

            acc = acc_ref[...]
            l = broadcast_minor(l_ref[...], acc.shape)
            out = lax.div(acc, l) if q_dtype == jnp.float32 else (acc * pltpu.reciprocal(l, approx=True)).astype(q_dtype)

            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
            wait_send_bo(bo_sem_idx)

            out_ref = (
                bo_x2_ref.at[bo_sem_idx]
                .bitcast(jnp.int32)
                .reshape(
                    actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head_per_packing,
                    head_dim,
                )
            )
            out_i32 = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
            strided_store(out_ref, 0, out_ref.shape[0], 1, out_i32)

            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

        if static_q_len is not None and num_bq == 1:
            compute_with_bq(0, None)
        else:
            lax.fori_loop(0, num_bq, compute_with_bq, None, unroll=False)

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        # Zero-initialize the VMEM KV ring buffer once per kernel invocation so
        # skipped/unwritten rows are guaranteed finite (0.0), allowing step1 to
        # omit per-block V masking (0.0 * finite == 0.0).
        bkv_u32 = bkv_x2_ref.bitcast(jnp.uint32).reshape(num_kv_slots * bkv_sz * bkv_stride, head_dim)
        zero_rows = min(128, bkv_u32.shape[0])
        if bkv_u32.shape[0] % zero_rows == 0:
            zero_chunk = jnp.zeros((zero_rows, head_dim), dtype=jnp.uint32)

            def _zero_bkv_chunk(i, _):
                bkv_u32[pl.ds(i * zero_rows, zero_rows), :] = zero_chunk

            lax.fori_loop(0, bkv_u32.shape[0] // zero_rows, _zero_bkv_chunk, None)
        else:
            bkv_u32[...] = jnp.zeros_like(bkv_u32)

        first_seq_idx = next_nonempty_seq(start_seq_idx)

        if use_deep_prefetch:

            @pl.when(first_seq_idx < end_seq_idx)
            def _():
                start_fetch_bq(first_seq_idx, 0, 0)

            pf_s = first_seq_idx
            pf_b = start_bkv_idx_of(jnp.minimum(first_seq_idx, end_seq_idx - 1))
            for d in range(prefetch_depth):

                @pl.when(pf_s < end_seq_idx)
                def _pf_init(s_=pf_s, b_=pf_b, slot_=d):
                    start_fetch_bkv(s_, b_, slot_)

                pf_s, pf_b = advance_decode_block(pf_s, pf_b)

            sem_ids_ref[3] = prefetch_depth % num_kv_slots
            sem_ids_ref[4] = pf_s
            sem_ids_ref[5] = pf_b
        else:

            @pl.when(first_seq_idx < end_seq_idx)
            def _():
                start_fetch_bq(first_seq_idx, 0, 0)
                start_fetch_bkv(first_seq_idx, start_bkv_idx_of(first_seq_idx), 0)

    @pl.when(jnp.logical_and(jnp.logical_and(start_seq_idx <= seq_idx, seq_idx < end_seq_idx), q_len > 0))
    def pipeline():
        process()

    @pl.when(seq_idx == end_seq_idx - 1)
    def epilogue():
        for i in range(2):
            wait_send_bo(i)
        for i in range(num_kv_slots):
            wait_update_kv_cache(i)


def merge_kv(k: jax.Array, v: jax.Array):
    """Interleave key and value tensors into TPU-packed KV format.

    Concatenates keys and values along the head dimension, reshapes to
    interleaved KV head layout, pads to TPU alignment requirements, and
    applies dtype-specific packing.

    Args:
        k: Key tensor [max_num_tokens, actual_num_kv_heads, actual_head_dim].
        v: Value tensor [max_num_tokens, actual_num_kv_heads, actual_head_dim].
            Must have same shape and dtype as k.

    Returns:
        Merged KV tensor [max_num_tokens, num_kv_heads_x2 // packing,
        packing, head_dim_padded] ready for cache storage.
    """
    assert k.shape == v.shape
    assert k.dtype == v.dtype
    max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
    kv_packing = get_dtype_packing(k.dtype)
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2 = align_to(actual_num_kv_heads_x2, kv_packing)
    head_dim = align_to(actual_head_dim, 128)
    kv = jnp.pad(
        jnp.concat([k, v], axis=-1).reshape(max_num_tokens, actual_num_kv_heads_x2, actual_head_dim),
        (
            (0, 0),
            (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        num_kv_heads_x2 // kv_packing,
        kv_packing,
        head_dim,
    )
    return kv


def prepare_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    softmax_aux: jax.Array | None = None,
):
    """Transform query and KV tensors into TPU-optimized packed layouts.

    Reshapes and pads queries into the kernel's expected layout:
    [num_kv_heads, max_tokens, num_q_per_kv // packing, packing, head_dim].
    Merges keys and values into interleaved KV format. Optionally
    reshapes attention sink logits for the kernel.

    Args:
        q: Query tensor [max_num_tokens, actual_num_q_heads, actual_head_dim].
        k: Key tensor [max_num_tokens, actual_num_kv_heads, actual_head_dim].
        v: Value tensor [max_num_tokens, actual_num_kv_heads, actual_head_dim].
        softmax_aux: Optional attention sink logits [num_q_heads].

    Returns:
        Tuple of (q_packed, kv_merged, softmax_aux_reshaped) where
        q_packed is the TPU-layout query, kv_merged is the interleaved
        KV tensor, and softmax_aux_reshaped is the reshaped sink logits
        or None.
    """
    max_num_tokens, actual_num_q_heads, actual_head_dim = q.shape
    actual_num_kv_heads = k.shape[1]
    assert actual_num_q_heads % actual_num_kv_heads == 0
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q = (
        jnp.pad(
            q.reshape(
                max_num_tokens,
                actual_num_kv_heads,
                actual_num_q_heads_per_kv_head,
                actual_head_dim,
            ),
            (
                (0, 0),
                (0, 0),
                (0, num_q_heads_per_kv_head - actual_num_q_heads_per_kv_head),
                (0, head_dim - actual_head_dim),
            ),
            constant_values=0,
        )
        .reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head // q_packing,
            q_packing,
            head_dim,
        )
        .swapaxes(0, 1)
    )

    kv = merge_kv(k, v)

    if softmax_aux is not None:
        # Pad sinks within each KV head's query group exactly like the queries above; a plain
        # reshape to the padded group width fails (or regroups sinks across KV heads) whenever
        # packing pads the group, e.g. Hq == Hkv == 1 with bf16 queries.
        softmax_aux = pack_per_head_lanes(
            softmax_aux, actual_num_kv_heads, actual_num_q_heads_per_kv_head, num_q_heads_per_kv_head
        )

    return q, kv, softmax_aux


def prepare_outputs(
    out,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
):
    """Transform kernel output from TPU-packed layout back to standard shape.

    Reverses the layout transformation performed by prepare_inputs,
    converting from [num_kv_heads, max_tokens, q_per_kv // packing,
    packing, head_dim] back to [max_tokens, num_q_heads, head_dim],
    stripping padding in the process.

    Args:
        out: Kernel output in TPU-packed layout.
        actual_num_q_heads_per_kv_head: Unpadded query heads per KV head.
        actual_head_dim: Unpadded head dimension.

    Returns:
        Output tensor [max_num_tokens, actual_num_q_heads, actual_head_dim].
    """
    (
        actual_num_kv_heads,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = out.shape
    actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
    return (
        out.swapaxes(0, 1)
        .reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing * q_packing,
            head_dim,
        )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim]
        .reshape(max_num_tokens, actual_num_q_heads, actual_head_dim)
    )


def dynamic_validate_inputs(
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
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
):
    """Validate inputs with both static shape checks and dynamic value checks.

    Performs all static validation via static_validate_inputs, then
    additionally checks data-dependent constraints such as distribution
    ordering, sequence count limits, token count validity, and per-sequence
    q_len <= kv_len invariants. Used in the reference implementation for
    thorough correctness checking.

    Args:
        queries: Query tensor [total_tokens, num_q_heads, head_dim].
        keys: Key tensor [total_tokens, num_kv_heads, head_dim].
        values: Value tensor [total_tokens, num_kv_heads, head_dim].
        kv_cache: Paged KV cache tensor.
        kv_lens: KV context lengths [max_num_seqs].
        block_tables: Flattened page table.
        query_start_loc: Cumulative query positions [max_num_seqs+1].
        distribution: Batch composition [3].
        softmax_aux: Optional attention sink logits.
        softmax_scale: QK^T scaling factor.
        sliding_window: Optional sliding window size.
        logits_soft_cap: Optional logit soft cap.
        mask_value: Causal mask fill value.
        q_scale: Optional query quantization scale.
        k_scale: Optional key quantization scale.
        v_scale: Optional value quantization scale.
        chunk_prefill_size: Prefill chunk size.
        num_kv_pages_per_block: KV pages per kernel block.
        num_queries_per_block: Queries per kernel block.
        vmem_limit_bytes: VMEM budget limit.

    Raises:
        ValueError: If any input constraint is violated.
    """
    q, k, v = queries, keys, values
    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    max_num_tokens = q.shape[0]
    total_num_pages = kv_cache.shape[0]
    page_size = kv_cache.shape[1]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = block_tables.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs

    i, j, k = distribution
    if not (i <= j <= k):
        raise ValueError(f"Invalid distribution: {distribution=}")

    if k > max_num_seqs:
        raise ValueError(f"num_seqs={k} must be <= {max_num_seqs=}")

    if query_start_loc[k] > max_num_tokens:
        raise ValueError(f"Total q tokens {query_start_loc[k]} must be <= {max_num_tokens=}.")
    for i in range(k):
        q_len = query_start_loc[i + 1] - query_start_loc[i]
        kv_len = kv_lens[i]
        if q_len == 0:
            # Empty rows (budget-skipped or async-retired requests) are part
            # of the contract: the kernel skips them entirely.
            continue
        if not (0 < q_len <= kv_len):
            raise ValueError(f"Require 0 < {q_len=} <= {kv_len=} at sequence {i}.")
        page_cnt = cdiv(kv_len, page_size)
        if page_cnt > pages_per_seq:
            raise ValueError(
                f"Require {page_cnt=} <= {pages_per_seq=} at sequence {i} where {kv_len=} and {page_size=}."
            )
        for p in range(page_cnt):
            page_idx = block_tables[i * pages_per_seq + p]
            if not (0 <= page_idx < total_num_pages):
                raise ValueError(
                    f"Require 0 <= {page_idx=} < {total_num_pages=} at sequence {i} where {kv_len=} and {page_size=}."
                )


def static_validate_inputs(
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
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
):
    """Validate static shape and dtype constraints for the ragged paged attention kernel.

    Checks tensor shapes, dtypes, alignment requirements, and parameter
    validity without inspecting data values. Called both during kernel
    compilation and at the start of dynamic validation.

    Args:
        queries: Query tensor [total_tokens, num_q_heads, head_dim].
        keys: Key tensor [total_tokens, num_kv_heads, head_dim].
        values: Value tensor [total_tokens, num_kv_heads, head_dim].
        kv_cache: Paged KV cache tensor [pages, page_size, kv_heads_x2/pack, pack, hdim].
        kv_lens: KV context lengths [max_num_seqs].
        block_tables: Flattened page table [max_num_seqs * pages_per_seq].
        query_start_loc: Cumulative query positions [max_num_seqs+1].
        distribution: Batch composition [3].
        softmax_aux: Optional attention sink logits [num_q_heads].
        softmax_scale: QK^T scaling factor.
        sliding_window: Optional sliding window size (must be positive if set).
        logits_soft_cap: Optional logit soft cap (must be non-zero if set).
        mask_value: Causal mask fill value.
        q_scale: Optional query quantization scale.
        k_scale: Optional key quantization scale.
        v_scale: Optional value quantization scale.
        chunk_prefill_size: Prefill chunk size (must be positive if set).
        num_kv_pages_per_block: KV pages per kernel block (must be positive if set).
        num_queries_per_block: Queries per kernel block (must be positive if set).
        vmem_limit_bytes: VMEM budget limit (must be positive if set).

    Raises:
        ValueError: If any shape, dtype, or parameter constraint is violated.
    """
    q, k, v = queries, keys, values
    if not (len(q.shape) == len(k.shape) == len(v.shape) == 3):
        raise ValueError(f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}")
    if k.shape != v.shape:
        raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
    if not (q.shape[0] == k.shape[0] == v.shape[0]):
        raise ValueError(f"Expected {q.shape[0]=} to be equal to {k.shape[0]=} and {v.shape[0]=}")
    if not (q.shape[2] == k.shape[2] == v.shape[2]):
        raise ValueError(f"Expected {q.shape[2]=} to be equal to {k.shape[2]=} and {v.shape[2]=}")
    if softmax_aux is not None:
        if softmax_aux.shape[0] != q.shape[1]:
            raise ValueError(f"Expected {softmax_aux.shape[0]=} to be equal to {q.shape[1]=} (num_q_heads).")
        if softmax_aux.dtype != jnp.float32:
            raise ValueError(f"Expected {softmax_aux.dtype=} to be equal to {jnp.float32=}.")

    actual_head_dim = q.shape[2]
    actual_num_q_heads = q.shape[1]
    actual_num_kv_heads = k.shape[1]

    if actual_num_q_heads % actual_num_kv_heads != 0:
        raise ValueError(f"Expected {actual_num_q_heads=} to be divisible by {actual_num_kv_heads=}.")

    (
        _,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        head_dim,
    ) = kv_cache.shape

    if head_dim != align_to(actual_head_dim, 128):
        raise ValueError(f"Expected {head_dim=} is equal to {align_to(actual_head_dim, 128)=}")

    if not (kv_cache.dtype == k.dtype == v.dtype):
        raise ValueError(f"Expected {kv_cache.dtype=} to be equal to {k.dtype=} and {v.dtype=}.")

    if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
        raise ValueError(f"Expected {kv_cache.dtype=} to be a floating point.")
    if kv_packing != get_dtype_packing(kv_cache.dtype):
        raise ValueError(f"{kv_packing=} does not match with {kv_cache.dtype=}")

    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    if num_kv_heads_x2 % 2 != 0:
        raise ValueError(f"Combined KV heads must be divisible by 2, but got {num_kv_heads_x2}")
    if align_to(actual_num_kv_heads * 2, kv_packing) != num_kv_heads_x2:
        raise ValueError(f"Invalid {num_kv_heads_x2=}, {actual_num_kv_heads=}, {kv_packing=}")

    if not (jnp.int32 == kv_lens.dtype == block_tables.dtype == query_start_loc.dtype == distribution.dtype):
        raise ValueError(
            f"Expected int32 dtype for {kv_lens.dtype=}, {block_tables.dtype=},"
            f" {query_start_loc.dtype=}, {distribution.dtype=}"
        )

    if not (len(kv_lens.shape) == len(block_tables.shape) == len(query_start_loc.shape) == 1):
        raise ValueError(f"Expected 1D array for {kv_lens.shape=}, {block_tables.shape=}, {query_start_loc.shape=}")

    max_num_seqs = kv_lens.shape[0]
    num_page_indices = block_tables.shape[0]
    if num_page_indices % max_num_seqs != 0:
        raise ValueError(f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}.")
    if query_start_loc.shape != (max_num_seqs + 1,):
        raise ValueError(f"Expected {query_start_loc.shape=} to be ({max_num_seqs + 1},).")
    if distribution.shape != (3,):
        raise ValueError(f"Expected {distribution.shape=} to be (3,).")

    if page_size % kv_packing != 0:
        raise ValueError(f"{page_size=} must be divisible by {kv_packing=}.")
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f"{sliding_window=} must be positive.")
    if logits_soft_cap is not None and logits_soft_cap == 0.0:
        raise ValueError(f"{logits_soft_cap=} must not be 0.0.")
    if chunk_prefill_size is not None and chunk_prefill_size <= 0:
        raise ValueError(f"{chunk_prefill_size=} must be positive.")
    if num_kv_pages_per_block is not None:
        if num_kv_pages_per_block <= 0:
            raise ValueError(f"{num_kv_pages_per_block=} must be positive.")
    if num_queries_per_block is not None:
        if num_queries_per_block <= 0:
            raise ValueError(f"{num_queries_per_block=} must be positive.")
    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"{vmem_limit_bytes=} must be positive.")

    del softmax_scale
    del mask_value
    del q_scale
    del k_scale
    del v_scale


@ejit(
    static_argnames=(
        "softmax_scale",
        "sliding_window",
        "logits_soft_cap",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "vmem_limit_bytes",
        "chunk_size",
    ),
    donate_argnames=("kv_cache",),
)
def ragged_paged_attention(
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
    mask_value: float | None = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    chunk_size: int | None = None,
    alibi_slopes: jax.Array | None = None,
):
    """Ragged paged attention that supports mixed prefill and decode.

    Args:
      queries: concatenated all sequences' queries.
      keys: concatenated all sequences' keys (quantized).
      values: concatenated all sequences' values (quantized).
      kv_cache: paged KV cache with TPU-friendly shape.
      kv_lens: padded kv lengths. Only the first num_seqs values are valid.
      block_tables: flattened page indices look-up table by (seq_id, page_id).
      query_start_loc: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      softmax_aux: optional per-query-head sink logits used to bias the softmax.
      softmax_scale: the softmax scale which will be applied to the Q@K^T.
      sliding_window: the sliding window size for the attention.
      logits_soft_cap: the logit soft cap for the attention.
      mask_value: mask value for causal mask.
      q_scale: optional dequantisation scale for the query cache.
      k_scale: the scale for the key cache.
      v_scale: the scale for the value cache.
      num_kv_pages_per_block: number of kv pages to be processed in one flash
        attention block in the pallas kernel.
      num_queries_per_block: number of queries to be processed in one flash
        attention block in the pallas kernel.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      chunk_size: optional chunked-local-attention size ``C``; a query at ``q``
        sees key ``k`` only if ``k <= q`` and ``k // C == q // C``. KV blocks
        before the query's chunk start are skipped (never fetched).
      alibi_slopes: optional per-query-head ALiBi slopes ``[num_q_heads]``;
        adds ``slope_h * key_position`` to the scaled logits.

    Returns:
      The output of the attention.
    """
    q, k, v = queries, keys, values
    if chunk_size is not None and int(chunk_size) <= 0:
        raise ValueError(f"{chunk_size=} must be positive.")
    if alibi_slopes is not None and alibi_slopes.shape != (q.shape[1],):
        raise ValueError(f"Expected {alibi_slopes.shape=} to be ({q.shape[1]},).")
    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    actual_num_q_heads = q.shape[1]
    actual_head_dim = q.shape[2]
    actual_num_kv_heads = k.shape[1]

    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q, kv, softmax_aux = prepare_inputs(q, k, v, softmax_aux)
    (
        _,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = q.shape
    alibi_packed = None
    if alibi_slopes is not None:
        alibi_packed = pack_per_head_lanes(
            alibi_slopes,
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            num_q_heads_per_kv_head_per_q_packing * q_packing,
        )
    page_size = kv_cache.shape[1]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = block_tables.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_q_packing * q_packing

    try:
        tpu_version = get_tpu_version()
    except Exception:
        tpu_version = -1

    # When chunk_prefill_size is None, prefill sequences run through the mixed
    # kernel, avoiding an empty PREFILL launch on every layer.
    effective_distribution = (
        jnp.stack((distribution[0], distribution[0], distribution[2])).astype(distribution.dtype)
        if chunk_prefill_size is None
        else distribution
    )

    # Precompute O(1) next-nonempty-sequence table in XLA so the Pallas kernel
    # skips zero-token rows branchlessly without scalar while_loop barriers.
    has_tok = (query_start_loc[1:] - query_start_loc[:-1]) > 0
    seq_idx_arr = jnp.arange(max_num_seqs, dtype=jnp.int32)
    first_nonempty_from = jax.lax.associative_scan(
        jnp.minimum,
        jnp.where(has_tok, seq_idx_arr, max_num_seqs)[::-1],
    )[::-1]

    base_bkv_p, base_bq_sz = get_tuned_block_sizes(
        q.dtype,
        kv_cache.dtype,
        actual_num_q_heads,
        actual_num_kv_heads,
        head_dim,
        page_size,
        max_num_tokens,
        pages_per_seq,
    )

    def get_case_block_sizes(case: RpaCase, *, decode_target_tokens: int | None = None):
        bkv_p = base_bkv_p if num_kv_pages_per_block is None else num_kv_pages_per_block
        if case == RpaCase.DECODE:
            # Decode sequences always have static_q_len == 1; never pad Q blocks
            # beyond 1 token. When bkv_p was not explicitly sized for decode
            # (auto or paired with a multi-token prefill/mixed bq_sz > 1), use
            # larger KV blocks (VMEM-clamped below) while honoring explicit overrides.
            bq_sz = 1
            if num_kv_pages_per_block is None or (num_queries_per_block is not None and num_queries_per_block > 1):
                if decode_target_tokens is not None:
                    target_kv_tokens = decode_target_tokens
                elif tpu_version == 6:
                    # Very small decode buckets (c=1..8) split KV into smaller
                    # blocks so multi-ahead DMA prefetch overlaps HBM latency;
                    # c>=16 buckets (T>=16) stay at 2048 so kv<=1536 fits in 1 block.
                    if max_num_tokens <= 4:
                        target_kv_tokens = 256
                    elif max_num_tokens <= 8:
                        target_kv_tokens = 512
                    else:
                        target_kv_tokens = 2048
                else:
                    target_kv_tokens = 4096
                if sliding_window is not None:
                    # Page-aligned sliding-window decode aligns block 0 to the first
                    # visible page. A window of W tokens starting at an arbitrary
                    # offset within a page spans up to ceil((W - 1) / page_size) + 1
                    # pages (e.g. W=1024, page_size=128 spans 9 pages whenever
                    # kv_len % 128 != 0). Sizing bkv_p to that exact upper bound keeps
                    # EVERY decode sequence inside 1 KV block (never spilling into a
                    # 2nd iteration on 127/128 decode steps).
                    if chunk_size is None:
                        window_pages = max(1, ((int(sliding_window) + page_size - 2) // page_size) + 1)
                    else:
                        window_pages = max(1, (int(sliding_window) * 2 + page_size - 1) // page_size)
                    decode_target = min(pages_per_seq, window_pages, max(1, target_kv_tokens // page_size))
                    bkv_p = decode_target
                else:
                    decode_target = min(pages_per_seq, max(1, target_kv_tokens // page_size))
                    bkv_p = decode_target if decode_target_tokens is not None else max(bkv_p, decode_target)
        elif num_queries_per_block is not None:
            bq_sz = (
                min(num_queries_per_block, chunk_prefill_size)
                if (case == RpaCase.PREFILL and chunk_prefill_size is not None)
                else num_queries_per_block
            )
        elif case == RpaCase.PREFILL and chunk_prefill_size is not None:
            bq_sz = min(base_bq_sz, chunk_prefill_size)
        else:
            bq_sz = base_bq_sz
        return _clamp_block_sizes_to_vmem(
            actual_num_kv_heads=actual_num_kv_heads,
            actual_num_q_heads_per_kv_head=actual_num_q_heads_per_kv_head,
            actual_head_dim=actual_head_dim,
            page_size=page_size,
            q_dtype=q.dtype,
            kv_dtype=kv_cache.dtype,
            bkv_p=bkv_p,
            bq_sz=max(1, bq_sz),
            vmem_limit_bytes=vmem_limit_bytes,
            case=case,
            tpu_version=tpu_version,
        )

    def run_case(
        q,
        kv_cache,
        *,
        static_q_len: int | None,
        case: RpaCase,
        override_bkv_p: int | None = None,
    ):
        bkv_p, bq_sz = get_case_block_sizes(case)
        if override_bkv_p is not None:
            bkv_p = override_bkv_p
        bkv_sz = bkv_p * page_size
        assert bkv_sz > 0, "bkv_sz must be positive"

        compiler_vmem_limit = vmem_limit_bytes
        if compiler_vmem_limit is None:
            try:
                cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
                if cap >= (64 << 20):
                    compiler_vmem_limit = min(TPU_V6E_COMPILER_VMEM_LIMIT_BYTES, (cap * 3) // 4)
                elif cap >= (32 << 20):
                    compiler_vmem_limit = cap // 2
            except Exception:
                if tpu_version == 6:
                    compiler_vmem_limit = TPU_V6E_COMPILER_VMEM_LIMIT_BYTES

        # On DECODE (head_dim <= 256, or head_dim <= 512 on TPU v6+), prefetch
        # multiple blocks ahead using a 4-slot KV ring buffer whenever VMEM allows,
        # keeping multiple sequences' page gathers concurrently in flight in HBM.
        prefetch_depth = 1
        num_kv_slots = 2
        if case == RpaCase.DECODE and (head_dim <= 256 or (tpu_version >= 6 and head_dim <= 512)):
            scoped_limit = _effective_scoped_vmem_limit_bytes(vmem_limit_bytes, tpu_version=tpu_version)
            if compiler_vmem_limit is not None:
                scoped_limit = min(scoped_limit, compiler_vmem_limit)
            est_4 = get_vmem_estimate_bytes(
                actual_num_kv_heads=actual_num_kv_heads,
                actual_num_q_heads_per_kv_head=actual_num_q_heads_per_kv_head,
                actual_head_dim=actual_head_dim,
                bq_sz=bq_sz,
                bkv_sz=bkv_sz,
                q_dtype=q.dtype,
                kv_dtype=kv_cache.dtype,
                num_kv_slots=4,
            )
            if est_4 <= scoped_limit:
                prefetch_depth = 3 if tpu_version >= 6 else 2
                num_kv_slots = 4

        scalar_prefetches = (
            kv_lens,
            block_tables,
            query_start_loc,
            effective_distribution,
            jnp.zeros((6,), jnp.int32),
            jnp.full((4,), -1, jnp.int32),
            jnp.full((4 * num_kv_slots,), -1, jnp.int32),
            first_nonempty_from,
        )

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            None if softmax_aux is None else pl.BlockSpec(memory_space=pltpu.VMEM),
            None if alibi_packed is None else pl.BlockSpec(memory_space=pltpu.VMEM),
        ]

        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        bkv_stride = kv_cache.shape[2]
        if has_bank_conflicts(bkv_stride):
            bkv_stride += 1

        bkv_double_buf = pltpu.VMEM(
            (num_kv_slots, bkv_sz, bkv_stride, *kv_cache.shape[3:]),
            kv_cache.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (2, actual_num_kv_heads, bq_sz, *q.shape[2:]),
            q.dtype,
        )

        bo_double_buf = bq_double_buf

        l_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128),
            jnp.float32,
        )
        m_scratch = l_scratch

        acc_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim),
            jnp.float32,
        )

        scratch_shapes = [
            bkv_double_buf,
            bq_double_buf,
            bo_double_buf,
            pltpu.SemaphoreType.DMA((4, num_kv_slots)),
            l_scratch,
            m_scratch,
            acc_scratch,
        ]

        scope_name = f"RPA-{case.symbol}-blocksizeQ-{bq_sz}-blocksizeKV-{bkv_p}-pageSize-{page_size}"
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    _ragged_paged_attention_kernel,
                    softmax_scale=softmax_scale,
                    sliding_window=sliding_window,
                    logits_soft_cap=logits_soft_cap,
                    mask_value=mask_value,
                    q_scale=q_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    chunk_prefill_size=chunk_prefill_size,
                    chunk_size=chunk_size,
                    bq_sz=bq_sz,
                    bkv_p=bkv_p,
                    static_q_len=static_q_len,
                    case=case,
                    tpu_version=tpu_version,
                    prefetch_depth=prefetch_depth,
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=len(scalar_prefetches),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=(1,),
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=compiler_vmem_limit,
                    disable_bounds_checks=True,
                    disable_semaphore_checks=True,
                ),
                out_shape=[
                    jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                    jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype),
                ],
                input_output_aliases={len(scalar_prefetches): 0, len(scalar_prefetches) + 2: 1},
                name=scope_name,
            )
        )

        return kernel(*scalar_prefetches, q, kv, kv_cache, softmax_aux, alibi_packed)

    auto_decode_bkv = num_kv_pages_per_block is None or (num_queries_per_block is not None and num_queries_per_block > 1)
    use_adaptive_decode = False
    decode_bkv_short, _ = get_case_block_sizes(RpaCase.DECODE, decode_target_tokens=2048)
    decode_bkv_long, _ = get_case_block_sizes(RpaCase.DECODE, decode_target_tokens=4096)
    short_decode_limit = decode_bkv_short * page_size
    if (
        sliding_window is None
        and chunk_size is None
        and actual_head_dim <= 128
        and tpu_version >= 5
        and pages_per_seq * page_size > 2048
        and auto_decode_bkv
        and not (tpu_version >= 6 and max_num_tokens <= 8)
        and decode_bkv_long > decode_bkv_short
    ):
        use_adaptive_decode = True
    elif (
        sliding_window is None
        and chunk_size is None
        and tpu_version >= 6
        and auto_decode_bkv
        and max_num_tokens > 8
        and actual_head_dim >= 256
    ):
        # On TPU v6e with wide non-sliding heads (e.g. Gemma-4 global hd=512):
        # decode sequences with kv_len <= 2048 fit in a single bkv=16 (2048-tok) block,
        # whereas kv_len > 2048 switches to bkv=8 (1024-tok) to halve per-block DMA
        # granularity past the 2048 boundary.
        long_bkv_candidate, _ = get_case_block_sizes(RpaCase.DECODE, decode_target_tokens=1024)
        if pages_per_seq * page_size > short_decode_limit and 0 < long_bkv_candidate < decode_bkv_short:
            decode_bkv_long = long_bkv_candidate
            use_adaptive_decode = True

    if use_adaptive_decode and decode_bkv_long != decode_bkv_short:
        decode_kv_mask = jnp.arange(max_num_seqs, dtype=jnp.int32) < effective_distribution[0]
        max_decode_kv_len = jnp.max(jnp.where(decode_kv_mask, kv_lens, 0))

        def _run_decode_adaptive(ops):
            return jax.lax.cond(
                max_decode_kv_len <= short_decode_limit,
                lambda x: run_case(x[0], x[1], static_q_len=1, case=RpaCase.DECODE, override_bkv_p=decode_bkv_short),
                lambda x: run_case(x[0], x[1], static_q_len=1, case=RpaCase.DECODE, override_bkv_p=decode_bkv_long),
                ops,
            )

        output, updated_kv_cache = jax.lax.cond(
            effective_distribution[0] > 0,
            _run_decode_adaptive,
            lambda ops: ops,
            (q, kv_cache),
        )
    else:
        output, updated_kv_cache = jax.lax.cond(
            effective_distribution[0] > 0,
            lambda ops: run_case(ops[0], ops[1], static_q_len=1, case=RpaCase.DECODE),
            lambda ops: ops,
            (q, kv_cache),
        )
    if chunk_prefill_size is not None:
        output, updated_kv_cache = jax.lax.cond(
            effective_distribution[1] > effective_distribution[0],
            lambda ops: run_case(ops[0], ops[1], static_q_len=chunk_prefill_size, case=RpaCase.PREFILL),
            lambda ops: ops,
            (output, updated_kv_cache),
        )
    output, updated_kv_cache = jax.lax.cond(
        effective_distribution[2] > effective_distribution[1],
        lambda ops: run_case(ops[0], ops[1], static_q_len=None, case=RpaCase.MIXED),
        lambda ops: ops,
        (output, updated_kv_cache),
    )

    return (
        prepare_outputs(output, actual_num_q_heads_per_kv_head, actual_head_dim),
        updated_kv_cache,
    )
