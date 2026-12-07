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

"""TPU Pallas kernel for Ragged Paged Attention with Relative Bias and Per-Token Sinks.

Extends the RPA v3 double-buffered DMA + fused KV-cache write pipeline with:
    1. **Conditional case launches & O(1) nonempty-row skip**: ``DECODE``,
       ``PREFILL`` (only when ``chunk_prefill_size`` is set), and ``MIXED``
       launches are guarded by ``jax.lax.cond`` on ``effective_distribution`` so
       pure-decode steps skip empty prefill/mixed kernels, with
       ``disable_semaphore_checks=True`` matching RPA v3.
    2. **Zero-overhead far-block skip & compact hoisted relative bias**:
       KV blocks outside ``0 <= q - k < rel_extent`` run pure RPA v3 with zero
       relative-bias work. ``rel_states`` and reversed ``rel_proj`` pack
       ``d_rel`` along the sublane axis (``align_to(d_rel, 8 * q_packing)``
       instead of 128) eliminating the 8x ``d_rel=16 -> 128`` HBM/VMEM bloat.
       For DECODE (and VMEM-fitting prefill/mixed blocks), ``rel_states @ rel_proj``
       is hoisted out of the ``bkv_idx`` loop and computed once per query block
       into a sentinel-padded reversed chunk table, slicing contiguous reverse
       windows directly per KV subtile with zero redundant MXU dots.
    3. **Compact per-token ``softmax_aux`` sinks**: Packed into
       ``[cdiv(T, 128), Hkv, G_pad, 128]`` (eliminating the 128x HBM broadcast
       bloat) and loaded once per query block (at ``bkv_idx == start_bkv_idx``)
       to initialize ``m_ref``/``l_ref``.
    4. **Page-aligned sliding-window & adaptive full-attention decode blocks**:
       Sliding-window decode aligns block 0 to the first visible page so
       ``W = 1024`` fits in a single KV block; full-attention decode uses
       adaptive ``2048``/``4096`` KV blocks matching RPA v3.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ejkernel.callib import ejit
from ejkernel.kernels._xla.ragged_page_attention_v3._sinks import pack_per_head_lanes
from ejkernel.kernels._xla.ragged_page_attention_v3._xla_impl_fwd import kv_pair_in_head_dim
from ejkernel.kernels._xla.relative_bias_ragged_page_attention._xla_impl_fwd import (
    normalize_paged_sinks,
    relative_bias_ragged_page_attention_xla,
    validate_relative_bias_inputs,
)

from ..ragged_page_attention_v3._pallas_impl_fwd import (
    DEFAULT_MASK_VALUE,
    TPU_V6E_COMPILER_VMEM_LIMIT_BYTES,
    RpaCase,
    _effective_scoped_vmem_limit_bytes,
    get_vmem_estimate_bytes,
    has_bank_conflicts,
    merge_kv,
    prepare_outputs,
)
from ..ragged_page_attention_v3._utils import (
    align_to,
    cdiv,
    get_dtype_bitwidth,
    get_dtype_packing,
    get_tpu_version,
    get_tuned_block_sizes,
)

# Cap stationary VMEM footprints so large contexts fall back cleanly to streamed DMA or XLA.
_MAX_REL_PROJ_VMEM_BYTES = 4 * 1024 * 1024
_MAX_DECODE_REL_BIAS_SCR_BYTES = 8 * 1024 * 1024
_MAX_HOISTED_PREFILL_REL_BIAS_BYTES = 16 * 1024 * 1024
_MAX_STATIONARY_REL_STATES_VMEM_BYTES = 2 * 1024 * 1024
_MAX_STATIONARY_SINK_VMEM_BYTES = 1 * 1024 * 1024
_MAX_REL_BQ_SZ = 128
_MAX_PREFILL_REL_BKV_SZ = 1024


def _supports_pallas_tpu(
    queries: jax.Array,
    keys: jax.Array,
    kv_cache: jax.Array,
    rel_states: jax.Array | None,
    rel_proj: jax.Array | None,
) -> bool:
    """Return True when inputs match the TPU Pallas fast-path layout and VMEM budget."""
    actual_head_dim = int(queries.shape[2])
    actual_num_q_heads = int(queries.shape[1])
    actual_num_kv_heads = int(keys.shape[1])
    if kv_pair_in_head_dim(actual_head_dim):
        return False
    if not jnp.issubdtype(queries.dtype, jnp.floating) or get_dtype_packing(queries.dtype) not in (1, 2):
        return False
    if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
        return False
    kv_packing = int(kv_cache.shape[3])
    if kv_packing != get_dtype_packing(kv_cache.dtype):
        return False
    if int(kv_cache.shape[-1]) != align_to(actual_head_dim, 128):
        return False
    if int(kv_cache.shape[2]) * kv_packing != align_to(actual_num_kv_heads * 2, kv_packing):
        return False
    if rel_states is not None and rel_proj is not None:
        q_packing = get_dtype_packing(queries.dtype)
        g_pad = align_to(actual_num_q_heads // actual_num_kv_heads, q_packing)
        if g_pad > 128:
            return False
        d_rel = int(rel_proj.shape[0])
        rel_extent = int(rel_proj.shape[1])
        d_rel_pad = align_to(d_rel, 8 * q_packing)
        n_rel_chunks = cdiv(rel_extent, 128)
        rel_proj_bytes = n_rel_chunks * d_rel_pad * 128 * jnp.dtype(queries.dtype).itemsize
        if rel_proj_bytes > _MAX_REL_PROJ_VMEM_BYTES:
            return False
        decode_bias_scr_bytes = actual_num_kv_heads * (n_rel_chunks + 2) * align_to(g_pad, 8) * 128 * 4
        if decode_bias_scr_bytes > _MAX_DECODE_REL_BIAS_SCR_BYTES:
            return False
    return True


def _pack_q_like(
    tensor: jax.Array,
    actual_num_kv_heads: int,
    target_dtype: jnp.dtype,
) -> jax.Array:
    """Pack ``[T, Hq, D]`` into ``[Hkv, T, G_pad // q_pack, q_pack, align_to(D, 128)]``."""
    max_num_tokens, actual_num_q_heads, actual_dim = tensor.shape
    actual_g = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(target_dtype)
    g_pad = align_to(actual_g, q_packing)
    d_pad = align_to(actual_dim, 128)
    x = tensor.astype(target_dtype) if tensor.dtype != target_dtype else tensor
    return (
        jnp.pad(
            x.reshape(max_num_tokens, actual_num_kv_heads, actual_g, actual_dim),
            ((0, 0), (0, 0), (0, g_pad - actual_g), (0, d_pad - actual_dim)),
            constant_values=0,
        )
        .reshape(max_num_tokens, actual_num_kv_heads, g_pad // q_packing, q_packing, d_pad)
        .swapaxes(0, 1)
    )


def _pack_rel_states(
    rel_states: jax.Array,
    actual_num_kv_heads: int,
    g_pad: int,
    target_dtype: jnp.dtype,
) -> jax.Array:
    """Pack ``[T, Hq, d_rel]`` into compact ``[cdiv(T * G_pad, 128), Hkv, d_rel_pad, 128]``.

    Places ``d_rel_pad = align_to(d_rel, 8 * q_packing)`` on the TPU sublane
    dimension and packs 128 contiguous ``(token, head_in_group)`` rows across
    the 128-lane minor dimension, eliminating the 8x ``d_rel=16 -> 128`` bloat.
    """
    max_num_tokens, actual_num_q_heads, d_rel = rel_states.shape
    actual_g = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(target_dtype)
    d_rel_pad = align_to(d_rel, 8 * q_packing)
    x = rel_states.astype(target_dtype) if rel_states.dtype != target_dtype else rel_states
    x = x.reshape(max_num_tokens, actual_num_kv_heads, actual_g, d_rel)
    if g_pad > actual_g or d_rel_pad > d_rel:
        x = jnp.pad(
            x,
            ((0, 0), (0, 0), (0, g_pad - actual_g), (0, d_rel_pad - d_rel)),
            constant_values=0,
        )
    # [Hkv, T * G_pad, d_rel_pad]
    x = x.swapaxes(0, 1).reshape(actual_num_kv_heads, max_num_tokens * g_pad, d_rel_pad)
    total_rows = max_num_tokens * g_pad
    n_chunks = cdiv(total_rows, 128)
    padded_rows = n_chunks * 128
    if padded_rows > total_rows:
        x = jnp.pad(x, ((0, 0), (0, padded_rows - total_rows), (0, 0)), constant_values=0)
    # [n_chunks, Hkv, d_rel_pad, 128]
    return x.reshape(actual_num_kv_heads, n_chunks, 128, d_rel_pad).transpose(1, 0, 3, 2)


def _pack_rel_proj_rev(rel_proj: jax.Array, target_dtype: jnp.dtype) -> jax.Array:
    """Pack reversed ``[d_rel, R]`` into VMEM-stationary ``[n_rel_chunks, d_rel_pad, 128]``.

    Column ``j = c * 128 + lane`` holds backward distance
    ``dist = (n_rel_chunks * 128 - 1) - j`` (zero when ``dist >= R``), so
    increasing key positions index contiguously forward along ``j``.
    """
    d_rel, rel_extent = rel_proj.shape
    q_packing = get_dtype_packing(target_dtype)
    d_rel_pad = align_to(d_rel, 8 * q_packing)
    n_rel_chunks = cdiv(rel_extent, 128)
    rel_extent_pad = n_rel_chunks * 128
    pad_left = rel_extent_pad - rel_extent
    rev = rel_proj[:, ::-1].astype(target_dtype)
    padded = jnp.pad(
        rev,
        ((0, d_rel_pad - d_rel), (pad_left, 0)),
        constant_values=0,
    )
    return padded.reshape(d_rel_pad, n_rel_chunks, 128).swapaxes(0, 1)


def _pack_token_sinks(
    token_sinks_th: jax.Array,
    actual_num_kv_heads: int,
    g_pad: int,
) -> jax.Array:
    """Pack per-token fp32 sinks ``[T, Hq]`` into compact ``[cdiv(T, 128), Hkv, G_pad, 128]``."""
    max_num_tokens, actual_num_q_heads = token_sinks_th.shape
    actual_g = actual_num_q_heads // actual_num_kv_heads
    n_t_chunks = cdiv(max_num_tokens, 128)
    t_pad = n_t_chunks * 128
    sinks = token_sinks_th.astype(jnp.float32).reshape(max_num_tokens, actual_num_kv_heads, actual_g)
    if t_pad > max_num_tokens or g_pad > actual_g:
        sinks = jnp.pad(
            sinks,
            ((0, t_pad - max_num_tokens), (0, 0), (0, g_pad - actual_g)),
            constant_values=0.0,
        )
    # [n_t_chunks, Hkv, G_pad, 128]
    return sinks.reshape(n_t_chunks, 128, actual_num_kv_heads, g_pad).transpose(0, 2, 3, 1)


def _num_chunks_for_span(span_elems: int) -> int:
    """Return the maximum number of 128-wide aligned chunks touched by ``span_elems`` contiguous items."""
    if span_elems <= 1:
        return 1
    return ((span_elems - 2) // 128) + 2


def _extra_vmem_bytes(
    *,
    actual_num_kv_heads: int,
    num_q_heads_per_kv_head: int,
    bq_sz: int,
    bkv_sz: int,
    q_dtype: jnp.dtype,
    d_rel_pad: int,
    n_rel_chunks: int,
    has_rel: bool,
    rel_stationary_bytes: int,
    has_token_sink: bool,
    sink_stationary_bytes: int,
    hoist_budget_bytes: int = _MAX_HOISTED_PREFILL_REL_BIAS_BYTES,
) -> int:
    """Estimate additional VMEM bytes used by relative bias and per-token sinks."""
    total = 0
    itemsize = jnp.dtype(q_dtype).itemsize
    n_rows = bq_sz * num_q_heads_per_kv_head
    if has_rel:
        total += n_rel_chunks * d_rel_pad * 128 * itemsize
        if rel_stationary_bytes > 0:
            total += rel_stationary_bytes
        else:
            n_q_rel_chunks = _num_chunks_for_span(n_rows)
            total += 2 * n_q_rel_chunks * actual_num_kv_heads * d_rel_pad * 128 * itemsize

        hoisted_bytes = actual_num_kv_heads * (n_rel_chunks + 2) * align_to(n_rows, 8) * 128 * 4
        if bq_sz == 1 or hoisted_bytes <= hoist_budget_bytes:
            total += hoisted_bytes
        else:
            n_row_tiles = cdiv(n_rows, 128)
            total += actual_num_kv_heads * n_row_tiles * d_rel_pad * 128 * itemsize
            dist_span = (bq_sz - 1) + (bkv_sz - 1)
            n_blk_cand = min(n_rel_chunks, _num_chunks_for_span(dist_span + 1))
            total += n_blk_cand * n_rows * 128 * 4
    if has_token_sink:
        if sink_stationary_bytes > 0:
            total += sink_stationary_bytes
        else:
            n_sink_chunks = 1 if bq_sz == 1 else 2
            total += 2 * n_sink_chunks * actual_num_kv_heads * align_to(num_q_heads_per_kv_head, 8) * 128 * 4
    return total


def _clamp_block_sizes(
    *,
    actual_num_kv_heads: int,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    page_size: int,
    q_dtype: jnp.dtype,
    kv_dtype: jnp.dtype,
    bkv_p: int,
    bq_sz: int,
    vmem_limit_bytes: int | None,
    d_rel_pad: int,
    n_rel_chunks: int,
    has_rel: bool,
    rel_stationary_bytes: int,
    has_token_sink: bool,
    sink_stationary_bytes: int,
    case: RpaCase = RpaCase.MIXED,
    tpu_version: int = -1,
) -> tuple[int, int]:
    """Clamp ``(bkv_p, bq_sz)`` to fit scoped VMEM and TPU Mosaic tile alignment."""
    limit = _effective_scoped_vmem_limit_bytes(vmem_limit_bytes, tpu_version=tpu_version)
    q_packing = get_dtype_packing(q_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    pages_per_128 = (128 // page_size) if (128 % page_size == 0) else 0

    bkv_p = max(1, int(bkv_p))
    bq_sz = max(1, int(bq_sz))

    if has_rel or has_token_sink:
        bq_sz = min(bq_sz, _MAX_REL_BQ_SZ)
    if has_rel and bq_sz > 1:
        # Keep prefill/mixed bq_sz a multiple of 8 so n_rows = bq_sz * g_pad is sublane-aligned.
        bq_sz = (bq_sz // 8) * 8 if bq_sz >= 8 else 1
    if has_rel and case != RpaCase.DECODE:
        while bkv_p > 1 and bkv_p * page_size > _MAX_PREFILL_REL_BKV_SZ:
            bkv_p = max(1, bkv_p // 2)

    def _align_bkv_down(cur_bkv_p: int) -> int:
        if has_rel and pages_per_128 > 0 and cur_bkv_p > pages_per_128 and (cur_bkv_p % pages_per_128 != 0):
            return (cur_bkv_p // pages_per_128) * pages_per_128
        return cur_bkv_p

    bkv_p = _align_bkv_down(bkv_p)

    def _est(cur_bkv_p: int, cur_bq_sz: int) -> int:
        base = get_vmem_estimate_bytes(
            actual_num_kv_heads=actual_num_kv_heads,
            actual_num_q_heads_per_kv_head=actual_num_q_heads_per_kv_head,
            actual_head_dim=actual_head_dim,
            bq_sz=cur_bq_sz,
            bkv_sz=cur_bkv_p * page_size,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )
        extra = _extra_vmem_bytes(
            actual_num_kv_heads=actual_num_kv_heads,
            num_q_heads_per_kv_head=num_q_heads_per_kv_head,
            bq_sz=cur_bq_sz,
            bkv_sz=cur_bkv_p * page_size,
            q_dtype=q_dtype,
            d_rel_pad=d_rel_pad,
            n_rel_chunks=n_rel_chunks,
            has_rel=has_rel,
            rel_stationary_bytes=rel_stationary_bytes,
            has_token_sink=has_token_sink,
            sink_stationary_bytes=sink_stationary_bytes,
            hoist_budget_bytes=min(_MAX_HOISTED_PREFILL_REL_BIAS_BYTES, limit // 3),
        )
        return base + extra

    while _est(bkv_p, bq_sz) > limit and bkv_p > 1:
        next_bkv_p = max(1, bkv_p // 2)
        next_bkv_p = _align_bkv_down(next_bkv_p)
        bkv_p = next_bkv_p if next_bkv_p < bkv_p else max(1, bkv_p - 1)
    while _est(bkv_p, bq_sz) > limit and bq_sz > 1:
        next_bq = max(1, bq_sz // 2)
        if has_rel and next_bq > 1:
            next_bq = (next_bq // 8) * 8 if next_bq >= 8 else 1
        bq_sz = next_bq
    return bkv_p, bq_sz


def _relative_bias_rpa_kernel(*args, **kwargs):
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx)
    def _(seq_idx):
        return _relative_bias_rpa_kernel_loop(seq_idx, *args, **kwargs)


def _relative_bias_rpa_kernel_loop(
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
    rel_ref,
    rel_proj_ref,
    static_sink_ref,
    token_sink_ref,
    o_hbm_ref,
    updated_kv_cache_hbm_ref,
    bkv_x2_ref,
    bq_x2_ref,
    bo_x2_ref,
    sems,
    l_ref,
    m_ref,
    acc_ref,
    *extra_scratches,
    softmax_scale: float,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    mask_value: float = DEFAULT_MASK_VALUE,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    rel_extent: int = 0,
    rel_in_vmem: bool = False,
    sink_in_vmem: bool = False,
    hoist_rel_bias: bool = False,
    bkv_p: int = 1,
    bq_sz: int = 1,
    static_q_len: int | None = None,
    case: RpaCase = RpaCase.MIXED,
):
    """Per-sequence TPU Pallas kernel body for relative-bias + per-token-sink RPA."""
    extra_iter = iter(extra_scratches)
    brel_x2_ref = next(extra_iter) if (rel_ref is not None and not rel_in_vmem) else None
    rel_bias_scr = next(extra_iter) if (rel_ref is not None and hoist_rel_bias) else None
    brel_blk_scr = next(extra_iter) if (rel_ref is not None and not hoist_rel_bias) else None
    bsink_x2_ref = next(extra_iter) if (token_sink_ref is not None and not sink_in_vmem) else None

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
    start_seq_idx, end_seq_idx = case.get_range(distribution_ref)
    use_page_aligned_sw_decode = case == RpaCase.DECODE and sliding_window is not None

    n_rows_bq = bq_sz * num_q_heads_per_kv_head
    n_rel_t_chunks = int(rel_ref.shape[0]) if rel_ref is not None else 0
    d_rel_pad = int(rel_ref.shape[2]) if rel_ref is not None else 0
    n_rel_chunks = int(rel_proj_ref.shape[0]) if rel_proj_ref is not None else 0
    rel_extent_pad = n_rel_chunks * 128
    n_q_rel_chunks = _num_chunks_for_span(n_rows_bq) if rel_ref is not None else 0
    n_row_tiles = cdiv(n_rows_bq, 128) if rel_ref is not None else 0

    n_t_sink_chunks = int(token_sink_ref.shape[0]) if token_sink_ref is not None else 0
    n_q_sink_chunks = (1 if bq_sz == 1 else 2) if token_sink_ref is not None else 0

    def q_len_of(s):
        return cu_q_lens_ref[s + 1] - cu_q_lens_ref[s]

    def next_nonempty_seq(idx):
        in_bounds = idx < end_seq_idx
        safe_idx = jnp.minimum(idx, max_num_seqs - 1)
        return lax.select(in_bounds, jnp.minimum(first_nonempty_ref[safe_idx], end_seq_idx), end_seq_idx)

    def first_visible_kv(processed_q_len):
        if sliding_window is None:
            return 0
        return jnp.maximum(processed_q_len - sliding_window + 1, 0)

    def seq_start_page_of(s):
        if not use_page_aligned_sw_decode:
            return 0
        return first_visible_kv(kv_lens_ref[s] - 1) // page_size

    def start_bkv_idx_of(s):
        if use_page_aligned_sw_decode or sliding_window is None:
            return 0
        gap = kv_lens_ref[s] - q_len_of(s)
        return first_visible_kv(gap) // bkv_sz

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len

    next_seq_after_cur = next_nonempty_seq(seq_idx + 1)
    next_seq_start_bkv_idx = 0
    if sliding_window is not None:
        next_seq_start_bkv_idx = start_bkv_idx_of(jnp.minimum(next_seq_after_cur, end_seq_idx - 1))

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])
        return jnp.concatenate([src for _ in range(target_minor // src.shape[-1])], axis=-1)[..., : shape[-1]]

    def _get_rel_chunk(bq_sem_idx, kv_head_idx, rc0, offset_k):
        if rel_in_vmem:
            return rel_ref[jnp.minimum(rc0 + offset_k, n_rel_t_chunks - 1), kv_head_idx]
        assert brel_x2_ref is not None
        return brel_x2_ref[bq_sem_idx, offset_k, kv_head_idx]

    def _get_sink_chunk(bq_sem_idx, kv_head_idx, sc0, offset_k):
        if sink_in_vmem:
            return token_sink_ref[jnp.minimum(sc0 + offset_k, n_t_sink_chunks - 1), kv_head_idx]
        assert bsink_x2_ref is not None
        return bsink_x2_ref[bq_sem_idx, offset_k, kv_head_idx]

    def load_bsink_for_bq(bq_sem_idx, kv_head_idx, q_len_start):
        """Materialize ``[bq_sz * G_pad, 128]`` fp32 sinks once per query block."""
        sc0 = q_len_start >> 7
        s0 = _get_sink_chunk(bq_sem_idx, kv_head_idx, sc0, 0)  # [G_pad, 128]
        if bq_sz == 1:
            lane_idx = jnp.full((num_q_heads_per_kv_head, 128), q_len_start & 127, dtype=jnp.int32)
            return jnp.take_along_axis(s0, lane_idx, axis=1, mode="promise_in_bounds")
        s1 = _get_sink_chunk(bq_sem_idx, kv_head_idx, sc0, 1)  # [G_pad, 128]
        s0_rep = jnp.concat([s0] * bq_sz, axis=0)
        s1_rep = jnp.concat([s1] * bq_sz, axis=0)
        tok_of_row = lax.broadcasted_iota(jnp.int32, (n_rows_bq, 128), 0) // num_q_heads_per_kv_head
        t_global = q_len_start + tok_of_row
        lane_idx = t_global & 127
        v0 = jnp.take_along_axis(s0_rep, lane_idx, axis=1, mode="promise_in_bounds")
        v1 = jnp.take_along_axis(s1_rep, lane_idx, axis=1, mode="promise_in_bounds")
        return jnp.where((t_global >> 7) == sc0, v0, v1)

    def _stitch_rel_tile_f32(bq_sem_idx, kv_head_idx, rc0, rt, rem_r, cols_d, lane_rot_d, take_r0_d):
        """Extract 128 contiguous ``(token, g)`` rows starting at ``rc0 * 128 + rem_r + rt * 128``."""
        r0 = _get_rel_chunk(bq_sem_idx, kv_head_idx, rc0, rt).astype(jnp.float32)
        p0 = jnp.take_along_axis(r0, lane_rot_d, axis=1, mode="promise_in_bounds")
        if rt + 1 >= n_q_rel_chunks:
            return p0
        r1 = _get_rel_chunk(bq_sem_idx, kv_head_idx, rc0, rt + 1).astype(jnp.float32)
        p1 = jnp.take_along_axis(r1, lane_rot_d, axis=1, mode="promise_in_bounds")
        return jnp.where(take_r0_d, p0, p1)

    def prepare_rel_for_bq(bq_sem_idx, q_len_start):
        """Hoist ``rel_states`` stitching (and ``rel_states @ rel_proj_rev``) out of ``bkv_idx``."""
        row0 = q_len_start * num_q_heads_per_kv_head
        rc0 = row0 >> 7
        rem_r = row0 & 127
        cols_d = lax.broadcasted_iota(jnp.int32, (d_rel_pad, 128), 1)
        lane_rot_d = (cols_d + rem_r) & 127
        take_r0_d = cols_d < (128 - rem_r)
        rel_prec = lax.Precision.HIGHEST if q_dtype == jnp.float32 else None

        if hoist_rel_bias:
            assert rel_bias_scr is not None
            if bq_sz == 1:
                for kv_head_idx in range(actual_num_kv_heads):
                    r_tok_f32 = _stitch_rel_tile_f32(
                        bq_sem_idx, kv_head_idx, rc0, 0, rem_r, cols_d, lane_rot_d, take_r0_d
                    )
                    if num_q_heads_per_kv_head % 8 == 0:
                        r_tok_q = r_tok_f32.astype(q_dtype)
                        for c in range(n_rel_chunks):
                            dot_c = lax.dot_general(
                                r_tok_q,
                                rel_proj_ref[c],
                                (((0,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                                precision=rel_prec,
                            )
                            rel_bias_scr[kv_head_idx, 1 + c] = dot_c[:num_q_heads_per_kv_head, :]
                    else:
                        r_g_vecs = [
                            jnp.take_along_axis(
                                r_tok_f32,
                                jnp.full((d_rel_pad, 128), g, dtype=jnp.int32),
                                axis=1,
                                mode="promise_in_bounds",
                            )
                            for g in range(num_q_heads_per_kv_head)
                        ]
                        for c in range(n_rel_chunks):
                            rp_c_f32 = rel_proj_ref[c].astype(jnp.float32)
                            rows_c = [
                                jnp.sum(r_g_vecs[g] * rp_c_f32, axis=0, keepdims=True)
                                for g in range(num_q_heads_per_kv_head)
                            ]
                            rel_bias_scr[kv_head_idx, 1 + c] = (
                                rows_c[0] if num_q_heads_per_kv_head == 1 else jnp.concatenate(rows_c, axis=0)
                            )
            else:
                for kv_head_idx in range(actual_num_kv_heads):
                    r_tiles = [
                        _stitch_rel_tile_f32(
                            bq_sem_idx, kv_head_idx, rc0, rt, rem_r, cols_d, lane_rot_d, take_r0_d
                        ).astype(q_dtype)
                        for rt in range(n_row_tiles)
                    ]
                    for c in range(n_rel_chunks):
                        rp_c = rel_proj_ref[c]
                        parts = []
                        for rt in range(n_row_tiles):
                            tile_rows = min(128, n_rows_bq - rt * 128)
                            dot_c = lax.dot_general(
                                r_tiles[rt],
                                rp_c,
                                (((0,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                                precision=rel_prec,
                            )
                            if tile_rows < 128:
                                dot_c = dot_c[:tile_rows, :]
                            parts.append(dot_c)
                        rel_bias_scr[kv_head_idx, 1 + c] = (
                            parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
                        )
        else:
            assert brel_blk_scr is not None
            for kv_head_idx in range(actual_num_kv_heads):
                for rt in range(n_row_tiles):
                    brel_blk_scr[kv_head_idx, rt] = _stitch_rel_tile_f32(
                        bq_sem_idx, kv_head_idx, rc0, rt, rem_r, cols_d, lane_rot_d, take_r0_d
                    ).astype(q_dtype)

    def compute_rel_bias_block(kv_head_idx, processed_q_len, processed_kv_len):
        """Evaluate bounded backward relative bias ``[n_rows_bq, bkv_sz]``."""
        n_subtiles = cdiv(bkv_sz, 128)
        if bq_sz == 1:
            assert rel_bias_scr is not None
            j_blk = (rel_extent_pad - 1) - (processed_q_len - processed_kv_len)
            c_base = j_blk >> 7
            rem = j_blk & 127
            cols_128 = lax.broadcasted_iota(jnp.int32, (num_q_heads_per_kv_head, 128), 1)
            lane_rot = (cols_128 + rem) & 127
            take_c0 = cols_128 < (128 - rem)

            c0_chunk = rel_bias_scr[kv_head_idx, jnp.clip(c_base + 1, 0, n_rel_chunks + 1)]
            r_prev = jnp.take_along_axis(c0_chunk, lane_rot, axis=1, mode="promise_in_bounds")
            bias_parts = []
            for t in range(n_subtiles):
                c1_chunk = rel_bias_scr[kv_head_idx, jnp.clip(c_base + t + 2, 0, n_rel_chunks + 1)]
                r_cur = jnp.take_along_axis(c1_chunk, lane_rot, axis=1, mode="promise_in_bounds")
                bias_sub = jnp.where(take_c0, r_prev, r_cur)
                r_prev = r_cur
                sub_w = min(128, bkv_sz - t * 128)
                if sub_w < 128:
                    bias_sub = bias_sub[:, :sub_w]
                bias_parts.append(bias_sub)
            return bias_parts[0] if len(bias_parts) == 1 else jnp.concatenate(bias_parts, axis=1)

        q_span_128 = processed_q_len + lax.broadcasted_iota(jnp.int32, (n_rows_bq, 128), 0) // num_q_heads_per_kv_head
        cols_128 = lax.broadcasted_iota(jnp.int32, (n_rows_bq, 128), 1)

        if hoist_rel_bias:
            assert rel_bias_scr is not None
            bias_parts = []
            for t in range(n_subtiles):
                k_sub_start = processed_kv_len + t * 128
                sub_w = min(128, bkv_sz - t * 128)
                j_sub = (rel_extent_pad - 1) - (q_span_128 - (k_sub_start + cols_128))
                lane_idx = j_sub & 127
                chunk_of_j = j_sub >> 7
                in_range = jnp.logical_and(j_sub >= 0, j_sub < rel_extent_pad)

                j_sub_min = (rel_extent_pad - 1) - (processed_q_len + bq_sz - 1 - k_sub_start)
                c_sub_lo = j_sub_min >> 7
                sub_span = (bq_sz - 1) + (sub_w - 1)
                n_sub_cand = min(n_rel_chunks + 2, _num_chunks_for_span(sub_span + 1))

                bias_sub = jnp.zeros((n_rows_bq, 128), dtype=jnp.float32)
                for m in range(n_sub_cand):
                    c_m = c_sub_lo + m
                    chunk_m = rel_bias_scr[kv_head_idx, jnp.clip(c_m + 1, 0, n_rel_chunks + 1)]
                    gathered = jnp.take_along_axis(chunk_m, lane_idx, axis=1, mode="promise_in_bounds")
                    match_m = jnp.logical_and(in_range, chunk_of_j == c_m)
                    bias_sub = jnp.where(match_m, gathered, bias_sub)

                if sub_w < 128:
                    bias_sub = bias_sub[:, :sub_w]
                bias_parts.append(bias_sub)
            return bias_parts[0] if len(bias_parts) == 1 else jnp.concatenate(bias_parts, axis=1)

        assert brel_blk_scr is not None
        j_min_blk = (rel_extent_pad - 1) - (processed_q_len + bq_sz - 1 - processed_kv_len)
        c_lo_blk = jnp.maximum(j_min_blk >> 7, 0)
        dist_span = (bq_sz - 1) + (bkv_sz - 1)
        n_blk_cand = min(n_rel_chunks, _num_chunks_for_span(dist_span + 1))

        rel_prec = lax.Precision.HIGHEST if q_dtype == jnp.float32 else None
        r_tiles = [brel_blk_scr[kv_head_idx, rt] for rt in range(n_row_tiles)]
        chunk_logits = []
        for m in range(n_blk_cand):
            safe_c = jnp.clip(c_lo_blk + m, 0, n_rel_chunks - 1)
            rp_c = rel_proj_ref[safe_c]
            parts = []
            for rt in range(n_row_tiles):
                tile_rows = min(128, n_rows_bq - rt * 128)
                dot_c = lax.dot_general(
                    r_tiles[rt],
                    rp_c,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                    precision=rel_prec,
                )
                if tile_rows < 128:
                    dot_c = dot_c[:tile_rows, :]
                parts.append(dot_c)
            chunk_logits.append(parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0))

        bias_parts = []
        for t in range(n_subtiles):
            k_sub_start = processed_kv_len + t * 128
            sub_w = min(128, bkv_sz - t * 128)
            j_sub = (rel_extent_pad - 1) - (q_span_128 - (k_sub_start + cols_128))
            lane_idx = j_sub & 127
            chunk_of_j = j_sub >> 7
            in_range = jnp.logical_and(j_sub >= 0, j_sub < rel_extent_pad)

            m_limit = min(n_blk_cand, (((bq_sz - 1) + (t * 128 + sub_w - 1)) >> 7) + 2)
            bias_sub = jnp.zeros((n_rows_bq, 128), dtype=jnp.float32)
            for m in range(m_limit):
                gathered = jnp.take_along_axis(chunk_logits[m], lane_idx, axis=1, mode="promise_in_bounds")
                match_m = jnp.logical_and(in_range, chunk_of_j == (c_lo_blk + m))
                bias_sub = jnp.where(match_m, gathered, bias_sub)

            if sub_w < 128:
                bias_sub = bias_sub[:, :sub_w]
            bias_parts.append(bias_sub)
        return bias_parts[0] if len(bias_parts) == 1 else jnp.concatenate(bias_parts, axis=1)

    def flash_attention(
        q,
        k,
        v,
        *,
        add_rel_bias: bool,
        processed_q_len,
        processed_kv_len,
        kv_head_idx,
    ):
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        assert k.shape == v.shape == (bkv_sz, head_dim)
        assert k.dtype == v.dtype
        head_l_ref = l_ref.at[kv_head_idx, : q.shape[0]]
        head_m_ref = m_ref.at[kv_head_idx, : q.shape[0]]
        head_acc_ref = acc_ref.at[kv_head_idx, : q.shape[0]]

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                q = jnp.clip(q, min=float(dtype_info.min), max=float(dtype_info.max))
            q = q.astype(k.dtype)

        qk_prec = lax.Precision.HIGHEST if (q.dtype == jnp.float32 and k.dtype == jnp.float32) else None
        s = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32, precision=qk_prec)
        s *= softmax_scale
        if k_scale is not None:
            s *= k_scale
        if q_scale is not None:
            s *= q_scale

        if add_rel_bias:
            s = s + compute_rel_bias_block(kv_head_idx, processed_q_len, processed_kv_len)

        q_span = processed_q_len + lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
        k_span = processed_kv_len + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        mask = q_span < k_span
        if sliding_window is not None:
            mask = jnp.logical_or(mask, q_span - sliding_window >= k_span)

        if logits_soft_cap is not None:
            s = logits_soft_cap * jnp.tanh(s / logits_soft_cap)
        s = jnp.where(mask, mask_value, s)
        s_rowmax = jnp.max(s, axis=1, keepdims=True)

        m_prev = head_m_ref[...]
        m_curr = jnp.maximum(m_prev, s_rowmax)
        head_m_ref[...] = m_curr
        m_shift = jnp.where(m_curr == -jnp.inf, 0.0, m_curr)
        p = jnp.exp(s - broadcast_minor(m_shift, s.shape))

        pv_prec = lax.Precision.HIGHEST if v.dtype == jnp.float32 else None
        p_cast = p.astype(v.dtype) if v.dtype in (jnp.bfloat16, jnp.float16) else p
        pv = jnp.einsum("nm,md->nd", p_cast, v, preferred_element_type=jnp.float32, precision=pv_prec)
        if v_scale is not None:
            pv *= v_scale

        p_rowsum = jnp.sum(p, axis=1, keepdims=True)
        exp_m_diff = jnp.exp(m_prev - m_shift)
        l_prev = head_l_ref[...]
        head_l_ref[...] = exp_m_diff * l_prev + p_rowsum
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
        bkv_p_frm_cache = jnp.minimum(cdiv(kv_left_frm_cache, page_size), bkv_p)
        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, bkv_sz)
        bkv_sz_frm_new = jnp.minimum(jnp.maximum(bkv_sz - kv_left_frm_cache, 0), kv_left_frm_new)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        if not wait:
            wait_update_kv_cache(bkv_sem_idx)

        def loop_body(i, offset):
            sz = jnp.minimum(page_size, kv_left_frm_cache - i * page_size)
            _async_copy(
                cache_hbm_ref.at[pl.ds(page_indices_ref[page_indices_offset + i] * page_size, sz)],
                vmem_ref.at[pl.ds(i * page_size, sz)],
                sem,
                wait,
            )
            return offset + sz

        offset = lax.fori_loop(0, bkv_p_frm_cache, loop_body, 0, unroll=False)

        @pl.when(bkv_sz_frm_new > 0)
        def _fetch_bkv_from_new_kv():
            new_kv_len_start = q_end - kv_left_frm_new
            _async_copy(
                kv_hbm_ref.at[pl.ds(new_kv_len_start, bkv_sz_frm_new)],
                vmem_ref.at[pl.ds(offset, bkv_sz_frm_new)],
                sem,
                wait,
            )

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

        if case == RpaCase.DECODE:
            _async_copy(
                vmem_ref.at[pl.ds(vmem_row, 1)],
                cache_hbm_ref.at[pl.ds(page_indices_ref[page_indices_offset] * page_size + ignore, 1)],
                sem,
                wait,
            )
            return

        def loop_body(i, states):
            rem, ign = states
            sz = jnp.minimum(page_size - ign, rem)
            _async_copy(
                vmem_ref.at[pl.ds((p_ignore + i) * page_size + ign, sz)],
                cache_hbm_ref.at[pl.ds(page_indices_ref[page_indices_offset + i] * page_size + ign, sz)],
                sem,
                wait,
            )
            return rem - sz, 0

        lax.fori_loop(0, kv_p_end - kv_p_start, loop_body, (update_sz, ignore), unroll=False)

    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bq_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        _async_copy(
            q_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            bq_x2_ref.at[bq_sem_idx, :, pl.ds(0, sz)],
            sem,
            wait,
        )
        if rel_ref is not None and not rel_in_vmem and brel_x2_ref is not None:
            rc0 = (q_len_start * num_q_heads_per_kv_head) >> 7
            for k in range(n_q_rel_chunks):
                rc_k = jnp.minimum(rc0 + k, n_rel_t_chunks - 1)
                _async_copy(
                    rel_ref.at[rc_k],
                    brel_x2_ref.at[bq_sem_idx, k],
                    sem,
                    wait,
                )
        if token_sink_ref is not None and not sink_in_vmem and bsink_x2_ref is not None:
            sc0 = q_len_start >> 7
            for k in range(n_q_sink_chunks):
                sc_k = jnp.minimum(sc0 + k, n_t_sink_chunks - 1)
                _async_copy(
                    token_sink_ref.at[sc_k],
                    bsink_x2_ref.at[bq_sem_idx, k],
                    sem,
                    wait,
                )

    def _send_bo(seq_idx, bo_idx, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bo_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        _async_copy(
            bo_x2_ref.at[bo_sem_idx, :, pl.ds(0, sz)],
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
        bkv_update_ids_ref[bkv_sem_idx + 2] = offset
        bkv_update_ids_ref[bkv_sem_idx + 4] = update_sz
        bkv_update_ids_ref[bkv_sem_idx + 6] = vmem_row
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 4]

        @pl.when(update_sz > 0)
        def _():
            old_seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + 2]
            vmem_row = bkv_update_ids_ref[bkv_sem_idx + 6]
            bkv_update_ids_ref[bkv_sem_idx + 4] = 0
            _update_kv_cache(old_seq_idx, bkv_sem_idx, offset, update_sz, vmem_row, wait=True)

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

    def load_bq(bq_sem_idx, kv_head_idx):
        q_ref = (
            bq_x2_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(bq_sz * num_q_heads_per_kv_head_per_packing, head_dim)
        )
        return strided_load(q_ref, 0, bq_sz * num_q_heads_per_kv_head_per_packing, 1, dtype=q_dtype)

    def strided_load_bkv(bkv_sem_idx, start, step, *, bkv_mask):
        assert start % kv_packing == 0
        assert step % kv_packing == 0
        start //= kv_packing
        step //= kv_packing
        kv_ref = bkv_x2_ref.bitcast(jnp.uint32).at[bkv_sem_idx].reshape(bkv_sz * step, head_dim)
        sz = bkv_sz * step

        if kv_packing == 1:
            k = strided_load(kv_ref, start, sz, step, dtype=kv_dtype)
            v = strided_load(kv_ref, start + 1, sz, step, dtype=kv_dtype)
            kv_zeros = jnp.zeros_like(k)
            k = lax.select(bkv_mask, k, kv_zeros)
            v = lax.select(bkv_mask, v, kv_zeros)
            return [(k, v)]

        kv = strided_load(kv_ref, start, sz, step)
        kv = lax.select(bkv_mask, kv, jnp.zeros_like(kv))
        bitwidth = 32 // kv_packing

        def _convert_to_target_bitwidth(val, target_bitwidth: int):
            curr_dtype = val.dtype
            curr_bitwidth = get_dtype_bitwidth(curr_dtype)
            assert target_bitwidth != curr_bitwidth

            next_bitwidth = curr_bitwidth // 2
            next_dtype = jnp.dtype(f"uint{next_bitwidth}")

            left = val.astype(next_dtype)
            val_u32 = pltpu.bitcast(val, jnp.uint32)
            val_shifted = pltpu.bitcast(val_u32 >> next_bitwidth, curr_dtype)
            right = val_shifted.astype(next_dtype)

            if next_bitwidth == target_bitwidth:
                return [(pltpu.bitcast(left, kv_dtype), pltpu.bitcast(right, kv_dtype))]
            return _convert_to_target_bitwidth(left, target_bitwidth) + _convert_to_target_bitwidth(
                right, target_bitwidth
            )

        return _convert_to_target_bitwidth(kv, target_bitwidth=bitwidth)

    def get_start_bkv_idx(processed_q_len):
        if sliding_window is None:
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
            if sliding_window is None:
                return start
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
            if token_sink_ref is not None:
                l_ref[...] = jnp.full_like(l_ref, 1.0)
            elif static_sink_ref is not None:
                l_ref[...] = jnp.full_like(l_ref, 1.0)
                for kv_head_idx in range(actual_num_kv_heads):
                    sinks = static_sink_ref[kv_head_idx]
                    m_ref.at[kv_head_idx, :n_rows_bq][...] = sinks if bq_sz == 1 else jnp.concat([sinks] * bq_sz, axis=0)
            else:
                l_ref[...] = jnp.full_like(l_ref, 0.0)
                m_ref[...] = jnp.full_like(m_ref, -jnp.inf)

            q_len_start = q_start + bq_idx * actual_bq_sz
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
                actual_bkv_sz = jnp.maximum(jnp.minimum(effective_kv_len - processed_kv_len, bkv_sz), 0)
                bkv_shape = (bkv_sz, head_dim)
                bkv_pos_in_blk = lax.broadcasted_iota(jnp.int32, bkv_shape, 0)
                bkv_mask = bkv_pos_in_blk < actual_bkv_sz
                if sliding_window is not None:
                    bkv_mask = jnp.logical_and(
                        bkv_mask,
                        processed_kv_len + bkv_pos_in_blk >= first_visible_kv(processed_q_len),
                    )

                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    seq_idx, bq_idx, bkv_idx, bkv_sem_idx, num_bkv=end_bkv_idx
                )

                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bkv():
                    sem_ids_ref[1] = next_bkv_sem_idx
                    start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                @pl.when(bkv_idx == start_bkv_idx)
                def wait_cur_bq():
                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)
                    if token_sink_ref is not None:
                        for kv_head_idx in range(actual_num_kv_heads):
                            m_ref.at[kv_head_idx, :n_rows_bq][...] = load_bsink_for_bq(
                                bq_sem_idx, kv_head_idx, q_len_start
                            )
                    if rel_proj_ref is not None:
                        prepare_rel_for_bq(bq_sem_idx, q_len_start)

                offset, update_sz, vmem_row = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, vmem_row)

                num_kv_heads_x2_stride = bkv_x2_ref.shape[2] * kv_packing
                heads_per_load = max(1, kv_packing // 2)

                def _run_heads(*, add_rel_bias: bool):
                    for kv_head_start in range(0, actual_num_kv_heads, heads_per_load):
                        bkv_lst = strided_load_bkv(
                            bkv_sem_idx,
                            kv_head_start * 2,
                            num_kv_heads_x2_stride,
                            bkv_mask=bkv_mask,
                        )
                        assert len(bkv_lst) == heads_per_load
                        for i in range(heads_per_load):
                            kv_head_idx = kv_head_start + i
                            if kv_head_idx >= actual_num_kv_heads:
                                break
                            bq = load_bq(bq_sem_idx, kv_head_idx)
                            bk, bv = bkv_lst[i]
                            flash_attention(
                                bq,
                                bk,
                                bv,
                                add_rel_bias=add_rel_bias,
                                processed_q_len=processed_q_len,
                                processed_kv_len=processed_kv_len,
                                kv_head_idx=kv_head_idx,
                            )

                if rel_proj_ref is not None:
                    min_dist = processed_q_len - (processed_kv_len + bkv_sz - 1)
                    max_dist = processed_q_len + actual_bq_sz - 1 - processed_kv_len
                    has_rel_overlap = jnp.logical_and(min_dist < rel_extent, max_dist >= 0)

                    @pl.when(has_rel_overlap)
                    def _near_bkv():
                        _run_heads(add_rel_bias=True)

                    @pl.when(jnp.logical_not(has_rel_overlap))
                    def _far_bkv():
                        _run_heads(add_rel_bias=False)
                else:
                    _run_heads(add_rel_bias=False)

            lax.fori_loop(start_bkv_idx, end_bkv_idx, compute_with_bkv, None, unroll=False)

            acc = acc_ref[...]
            l = broadcast_minor(l_ref[...], acc.shape)
            out = lax.div(acc, l) if q_dtype == jnp.float32 else (acc * pltpu.reciprocal(l, approx=True)).astype(q_dtype)

            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
            wait_send_bo(bo_sem_idx)

            bo_x2_ref.at[bo_sem_idx].bitcast(jnp.int32).reshape(
                actual_num_kv_heads,
                bq_sz * num_q_heads_per_kv_head_per_packing,
                head_dim,
            )[...] = pltpu.bitcast(out, jnp.int32)

            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

        if static_q_len is not None and num_bq == 1:
            compute_with_bq(0, None)
        else:
            lax.fori_loop(0, num_bq, compute_with_bq, None, unroll=False)

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        if rel_bias_scr is not None:
            zero_chunk = jnp.zeros((n_rows_bq, 128), dtype=jnp.float32)
            for kv_head_idx in range(actual_num_kv_heads):
                rel_bias_scr[kv_head_idx, 0] = zero_chunk
                rel_bias_scr[kv_head_idx, n_rel_chunks + 1] = zero_chunk

        first_seq_idx = next_nonempty_seq(start_seq_idx)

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
            wait_update_kv_cache(i)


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
    ),
    donate_argnames=("kv_cache",),
)
def relative_bias_ragged_page_attention_tpu(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    distribution: jax.Array,
    rel_states: jax.Array | None = None,
    rel_proj: jax.Array | None = None,
    softmax_aux: jax.Array | None = None,
    *,
    softmax_scale: float | None = None,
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
) -> tuple[jax.Array, jax.Array]:
    """TPU Pallas entry point for ragged paged attention with relative bias and per-token sinks."""
    if mask_value is None:
        mask_value = DEFAULT_MASK_VALUE
    if softmax_scale is None:
        softmax_scale = float(queries.shape[-1]) ** -0.5

    validate_relative_bias_inputs(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        rel_states,
        rel_proj,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    if not _supports_pallas_tpu(queries, keys, kv_cache, rel_states, rel_proj):
        return relative_bias_ragged_page_attention_xla(
            queries,
            keys,
            values,
            kv_cache,
            kv_lens,
            block_tables,
            query_start_loc,
            distribution,
            rel_states,
            rel_proj,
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

    total_q, actual_num_q_heads, actual_head_dim = queries.shape
    actual_num_kv_heads = int(keys.shape[1])
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads

    static_sinks_h, token_sinks_th = normalize_paged_sinks(softmax_aux, total_q, actual_num_q_heads, actual_num_kv_heads)

    q_packed = _pack_q_like(queries, actual_num_kv_heads, queries.dtype)
    kv_merged = merge_kv(keys, values)
    (
        _,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = q_packed.shape
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_q_packing * q_packing

    try:
        tpu_version = get_tpu_version()
    except Exception:
        tpu_version = -1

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

    scoped_vmem_limit = _effective_scoped_vmem_limit_bytes(vmem_limit_bytes, tpu_version=tpu_version)
    if compiler_vmem_limit is not None:
        scoped_vmem_limit = min(scoped_vmem_limit, compiler_vmem_limit)

    has_rel = rel_states is not None and rel_proj is not None
    if has_rel:
        rel_extent = int(rel_proj.shape[1])
        rel_packed = _pack_rel_states(rel_states, actual_num_kv_heads, num_q_heads_per_kv_head, queries.dtype)
        rel_proj_chunks = _pack_rel_proj_rev(rel_proj, queries.dtype)
        d_rel_pad = int(rel_packed.shape[2])
        n_rel_chunks = int(rel_proj_chunks.shape[0])
        rel_packed_bytes = int(rel_packed.size) * jnp.dtype(rel_packed.dtype).itemsize
        rel_in_vmem = rel_packed_bytes <= min(_MAX_STATIONARY_REL_STATES_VMEM_BYTES, scoped_vmem_limit // 4)
        rel_stationary_bytes = rel_packed_bytes if rel_in_vmem else 0
    else:
        rel_extent = 0
        rel_packed = None
        rel_proj_chunks = None
        d_rel_pad = 0
        n_rel_chunks = 0
        rel_in_vmem = False
        rel_stationary_bytes = 0

    static_sink_packed = (
        pack_per_head_lanes(
            static_sinks_h,
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            num_q_heads_per_kv_head,
        )
        if static_sinks_h is not None
        else None
    )
    if token_sinks_th is not None:
        token_sink_packed = _pack_token_sinks(token_sinks_th, actual_num_kv_heads, num_q_heads_per_kv_head)
        sink_packed_bytes = (
            int(token_sink_packed.shape[0]) * actual_num_kv_heads * align_to(num_q_heads_per_kv_head, 8) * 128 * 4
        )
        sink_in_vmem = sink_packed_bytes <= min(_MAX_STATIONARY_SINK_VMEM_BYTES, scoped_vmem_limit // 8)
        sink_stationary_bytes = sink_packed_bytes if sink_in_vmem else 0
    else:
        token_sink_packed = None
        sink_in_vmem = False
        sink_stationary_bytes = 0

    page_size = int(kv_cache.shape[1])
    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs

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

    if num_kv_pages_per_block is not None and num_queries_per_block is not None:
        base_bkv_p, base_bq_sz = int(num_kv_pages_per_block), int(num_queries_per_block)
    else:
        try:
            base_bkv_p, base_bq_sz = get_tuned_block_sizes(
                q_packed.dtype,
                kv_cache.dtype,
                actual_num_q_heads,
                actual_num_kv_heads,
                head_dim,
                page_size,
                max_num_tokens,
                pages_per_seq,
            )
        except NotImplementedError:
            base_bkv_p = min(pages_per_seq, max(1, 128 // page_size))
            base_bq_sz = min(max_num_tokens, 16)

    def get_case_block_sizes(case: RpaCase, *, decode_target_tokens: int | None = None) -> tuple[int, int]:
        bkv_p = base_bkv_p if num_kv_pages_per_block is None else num_kv_pages_per_block
        if case == RpaCase.DECODE:
            bq_sz = 1
            if num_kv_pages_per_block is None or (num_queries_per_block is not None and num_queries_per_block > 1):
                if decode_target_tokens is not None:
                    target_kv_tokens = decode_target_tokens
                elif sliding_window is not None:
                    target_kv_tokens = max(1024, int(sliding_window) + page_size)
                elif tpu_version == 6:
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
                    # visible page; ceil((W - 1) / page_size) + 1 pages covers the entire
                    # window in 1 KV block for any kv_len % page_size alignment.
                    window_pages = max(1, ((int(sliding_window) + page_size - 2) // page_size) + 1)
                    if has_rel and 128 % page_size == 0:
                        pages_per_128 = 128 // page_size
                        aligned_window_pages = align_to(window_pages, pages_per_128)
                        if aligned_window_pages <= pages_per_seq:
                            window_pages = aligned_window_pages
                    decode_target = min(pages_per_seq, max(window_pages, max(1, 1024 // page_size)))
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
        return _clamp_block_sizes(
            actual_num_kv_heads=actual_num_kv_heads,
            actual_num_q_heads_per_kv_head=actual_num_q_heads_per_kv_head,
            actual_head_dim=actual_head_dim,
            page_size=page_size,
            q_dtype=q_packed.dtype,
            kv_dtype=kv_cache.dtype,
            bkv_p=bkv_p,
            bq_sz=max(1, bq_sz),
            vmem_limit_bytes=scoped_vmem_limit,
            d_rel_pad=d_rel_pad,
            n_rel_chunks=n_rel_chunks,
            has_rel=has_rel,
            rel_stationary_bytes=rel_stationary_bytes,
            has_token_sink=token_sink_packed is not None,
            sink_stationary_bytes=sink_stationary_bytes,
            case=case,
            tpu_version=tpu_version,
        )

    scalar_prefetches = (
        kv_lens,
        block_tables,
        query_start_loc,
        effective_distribution,
        jnp.zeros((3,), jnp.int32),
        jnp.full((4,), -1, jnp.int32),
        jnp.full((8,), -1, jnp.int32),
        first_nonempty_from,
    )

    def run_case(
        cur_q: jax.Array,
        cur_kv_cache: jax.Array,
        *,
        static_q_len: int | None,
        case: RpaCase,
        override_bkv_p: int | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        bkv_p, bq_sz = get_case_block_sizes(case)
        if override_bkv_p is not None:
            bkv_p = override_bkv_p
        bkv_sz = bkv_p * page_size
        assert bkv_sz > 0

        n_rows_bq = bq_sz * num_q_heads_per_kv_head
        hoist_rel_bias = False
        if rel_packed is not None:
            hoisted_bytes = actual_num_kv_heads * (n_rel_chunks + 2) * align_to(n_rows_bq, 8) * 128 * 4
            hoist_limit = min(_MAX_HOISTED_PREFILL_REL_BIAS_BYTES, scoped_vmem_limit // 3)
            hoist_rel_bias = (bq_sz == 1) or (hoisted_bytes <= hoist_limit)

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            None if rel_packed is None else pl.BlockSpec(memory_space=pltpu.VMEM if rel_in_vmem else pltpu.HBM),
            None if rel_proj_chunks is None else pl.BlockSpec(memory_space=pltpu.VMEM),
            None if static_sink_packed is None else pl.BlockSpec(memory_space=pltpu.VMEM),
            None if token_sink_packed is None else pl.BlockSpec(memory_space=pltpu.VMEM if sink_in_vmem else pltpu.HBM),
        ]
        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        bkv_stride = int(cur_kv_cache.shape[2])
        if has_bank_conflicts(bkv_stride):
            bkv_stride += 1

        bkv_double_buf = pltpu.VMEM((2, bkv_sz, bkv_stride, *cur_kv_cache.shape[3:]), cur_kv_cache.dtype)
        bq_double_buf = pltpu.VMEM((2, actual_num_kv_heads, bq_sz, *cur_q.shape[2:]), cur_q.dtype)
        bo_double_buf = bq_double_buf
        l_scratch = pltpu.VMEM((actual_num_kv_heads, n_rows_bq, 128), jnp.float32)
        m_scratch = l_scratch
        acc_scratch = pltpu.VMEM((actual_num_kv_heads, n_rows_bq, head_dim), jnp.float32)

        scratch_shapes = [
            bkv_double_buf,
            bq_double_buf,
            bo_double_buf,
            pltpu.SemaphoreType.DMA((4, 2)),
            l_scratch,
            m_scratch,
            acc_scratch,
        ]
        if rel_packed is not None:
            if not rel_in_vmem:
                n_q_rel_chunks = _num_chunks_for_span(n_rows_bq)
                scratch_shapes.append(
                    pltpu.VMEM((2, n_q_rel_chunks, actual_num_kv_heads, d_rel_pad, 128), rel_packed.dtype)
                )
            if hoist_rel_bias:
                scratch_shapes.append(pltpu.VMEM((actual_num_kv_heads, n_rel_chunks + 2, n_rows_bq, 128), jnp.float32))
            else:
                n_row_tiles = cdiv(n_rows_bq, 128)
                scratch_shapes.append(pltpu.VMEM((actual_num_kv_heads, n_row_tiles, d_rel_pad, 128), rel_packed.dtype))
        if token_sink_packed is not None and not sink_in_vmem:
            n_q_sink_chunks = 1 if bq_sz == 1 else 2
            scratch_shapes.append(
                pltpu.VMEM((2, n_q_sink_chunks, actual_num_kv_heads, num_q_heads_per_kv_head, 128), jnp.float32)
            )

        scope_name = f"RelBiasRPA-{case.symbol}-bq{bq_sz}-bkv{bkv_p}-p{page_size}"
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    _relative_bias_rpa_kernel,
                    softmax_scale=softmax_scale,
                    sliding_window=sliding_window,
                    logits_soft_cap=logits_soft_cap,
                    mask_value=mask_value,
                    q_scale=q_scale,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    rel_extent=rel_extent,
                    rel_in_vmem=rel_in_vmem,
                    sink_in_vmem=sink_in_vmem,
                    hoist_rel_bias=hoist_rel_bias,
                    bkv_p=bkv_p,
                    bq_sz=bq_sz,
                    static_q_len=static_q_len,
                    case=case,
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
                    jax.ShapeDtypeStruct(shape=cur_q.shape, dtype=cur_q.dtype),
                    jax.ShapeDtypeStruct(shape=cur_kv_cache.shape, dtype=cur_kv_cache.dtype),
                ],
                input_output_aliases={len(scalar_prefetches): 0, len(scalar_prefetches) + 2: 1},
                name=scope_name,
            )
        )

        return kernel(
            *scalar_prefetches,
            cur_q,
            kv_merged,
            cur_kv_cache,
            rel_packed,
            rel_proj_chunks,
            static_sink_packed,
            token_sink_packed,
        )

    auto_decode_bkv = num_kv_pages_per_block is None or (num_queries_per_block is not None and num_queries_per_block > 1)
    use_adaptive_decode = False
    decode_bkv_short, _ = get_case_block_sizes(RpaCase.DECODE, decode_target_tokens=2048)
    decode_bkv_long, _ = get_case_block_sizes(RpaCase.DECODE, decode_target_tokens=4096)
    short_decode_limit = decode_bkv_short * page_size
    if (
        sliding_window is None
        and actual_head_dim <= 128
        and tpu_version >= 5
        and pages_per_seq * page_size > 2048
        and auto_decode_bkv
        and not (tpu_version >= 6 and max_num_tokens <= 8)
        and decode_bkv_long > decode_bkv_short
    ):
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
            (q_packed, kv_cache),
        )
    else:
        output, updated_kv_cache = jax.lax.cond(
            effective_distribution[0] > 0,
            lambda ops: run_case(ops[0], ops[1], static_q_len=1, case=RpaCase.DECODE),
            lambda ops: ops,
            (q_packed, kv_cache),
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
