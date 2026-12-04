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
    1. **Zero-overhead far-block skip**: KV blocks outside ``0 <= q - k < rel_extent``
       execute pure RPA v3 with zero relative-bias compute or VMEM loads.
    2. **128-lane Toeplitz MXU + ``vperm`` relative bias**: Stationary VMEM
       ``rel_proj_chunks [n_rel_chunks, d_rel_pad128, 128]`` and double-buffered
       ``rel_states`` (DMA-overlapped on ``bq_sem``) evaluate only the unique
       128-wide chunks touched by each near KV block via MXU dots and single-cycle
       lane permutes — zero scalar gathers and zero ``[N_rows, rel_extent]`` VMEM
       materialization.
    3. **Per-token ``softmax_aux`` sinks**: Packed 128-lane aligned fp32 sinks
       DMA-overlapped on ``bq_sem`` initialize ``m_prev`` (with ``l_prev = 1.0``)
       on each query block's first KV block, alongside static 1-D per-head sinks.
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
    get_tuned_block_sizes,
)

# Cap stationary rel_proj VMEM footprint to 4 MiB (e.g. d_rel=128, R=16384 in bf16;
# Inkling 2 d_rel=16, R=1024 uses only 256 KiB).
_MAX_REL_PROJ_VMEM_BYTES = 4 * 1024 * 1024
_MAX_REL_BQ_SZ = 128
_MAX_REL_BKV_SZ = 1024
_DEFAULT_REL_DECODE_BKV_TARGET = 512


def _supports_pallas_tpu(
    queries: jax.Array,
    keys: jax.Array,
    kv_cache: jax.Array,
    rel_states: jax.Array | None,
    rel_proj: jax.Array | None,
) -> bool:
    """Return True when inputs match the TPU Pallas fast-path layout and VMEM budget."""
    actual_head_dim = int(queries.shape[2])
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
        d_rel = int(rel_proj.shape[0])
        rel_extent = int(rel_proj.shape[1])
        d_rel_pad128 = align_to(d_rel, 128)
        n_rel_chunks = cdiv(rel_extent, 128)
        rel_proj_bytes = n_rel_chunks * d_rel_pad128 * 128 * jnp.dtype(queries.dtype).itemsize
        if rel_proj_bytes > _MAX_REL_PROJ_VMEM_BYTES:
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


def _pack_rel_proj(rel_proj: jax.Array, target_dtype: jnp.dtype) -> jax.Array:
    """Pack ``[d_rel, R]`` into VMEM-stationary ``[n_rel_chunks, d_rel_pad128, 128]``."""
    d_rel, rel_extent = rel_proj.shape
    d_rel_pad128 = align_to(d_rel, 128)
    n_rel_chunks = cdiv(rel_extent, 128)
    rel_extent_pad = n_rel_chunks * 128
    padded = jnp.pad(
        rel_proj.astype(target_dtype),
        ((0, d_rel_pad128 - d_rel), (0, rel_extent_pad - rel_extent)),
        constant_values=0,
    )
    return padded.reshape(d_rel_pad128, n_rel_chunks, 128).swapaxes(0, 1)


def _pack_token_sinks(
    token_sinks_th: jax.Array,
    actual_num_kv_heads: int,
    g_pad: int,
) -> jax.Array:
    """Pack per-token fp32 sinks ``[T, Hq]`` into ``[Hkv, T, G_pad, 1, 128]``."""
    max_num_tokens, actual_num_q_heads = token_sinks_th.shape
    actual_g = actual_num_q_heads // actual_num_kv_heads
    sinks = token_sinks_th.astype(jnp.float32).reshape(max_num_tokens, actual_num_kv_heads, actual_g)
    if g_pad > actual_g:
        sinks = jnp.pad(sinks, ((0, 0), (0, 0), (0, g_pad - actual_g)), constant_values=0.0)
    sinks = sinks.swapaxes(0, 1)  # [Hkv, T, G_pad]
    return jnp.broadcast_to(sinks[..., None, None], (actual_num_kv_heads, max_num_tokens, g_pad, 1, 128))


def _extra_vmem_bytes(
    *,
    actual_num_kv_heads: int,
    num_q_heads_per_kv_head: int,
    bq_sz: int,
    bkv_sz: int,
    q_dtype: jnp.dtype,
    d_rel_pad128: int,
    n_rel_chunks: int,
    has_rel: bool,
    has_token_sink: bool,
) -> int:
    """Estimate additional VMEM bytes used by relative bias and per-token sinks."""
    total = 0
    itemsize = jnp.dtype(q_dtype).itemsize
    if has_rel:
        total += n_rel_chunks * d_rel_pad128 * 128 * itemsize
        total += 2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * d_rel_pad128 * itemsize
        dist_span = (bq_sz - 1) + (bkv_sz - 1)
        n_blk_cand = min(n_rel_chunks, 1 if dist_span == 0 else ((dist_span - 1) // 128) + 2)
        total += n_blk_cand * bq_sz * num_q_heads_per_kv_head * 128 * 4
    if has_token_sink:
        total += 2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * 128 * 4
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
    d_rel_pad128: int,
    n_rel_chunks: int,
    has_rel: bool,
    has_token_sink: bool,
) -> tuple[int, int]:
    """Clamp ``(bkv_p, bq_sz)`` to fit scoped VMEM and Toeplitz tiling constraints."""
    limit = _effective_scoped_vmem_limit_bytes(vmem_limit_bytes)
    q_packing = get_dtype_packing(q_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)

    bkv_p = max(1, int(bkv_p))
    bq_sz = max(1, int(bq_sz))
    if has_rel:
        bq_sz = min(bq_sz, _MAX_REL_BQ_SZ)
        while bkv_p > 1 and bkv_p * page_size > _MAX_REL_BKV_SZ:
            bkv_p = max(1, bkv_p // 2)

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
            d_rel_pad128=d_rel_pad128,
            n_rel_chunks=n_rel_chunks,
            has_rel=has_rel,
            has_token_sink=has_token_sink,
        )
        return base + extra

    while _est(bkv_p, bq_sz) > limit and bkv_p > 1:
        bkv_p = max(1, bkv_p // 2)
    while _est(bkv_p, bq_sz) > limit and bq_sz > 1:
        bq_sz = max(1, bq_sz // 2)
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
    q_hbm_ref,
    kv_hbm_ref,
    kv_cache_hbm_ref,
    rel_hbm_ref,
    rel_proj_ref,
    static_sink_ref,
    token_sink_hbm_ref,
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
    bkv_p: int = 1,
    bq_sz: int = 1,
    static_q_len: int | None = None,
    case: RpaCase = RpaCase.MIXED,
):
    """Per-sequence TPU Pallas kernel body for relative-bias + per-token-sink RPA."""
    extra_iter = iter(extra_scratches)
    brel_x2_ref = next(extra_iter) if rel_hbm_ref is not None else None
    bsink_x2_ref = next(extra_iter) if token_sink_hbm_ref is not None else None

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

    d_rel_pad128 = int(rel_hbm_ref.shape[-1]) if rel_hbm_ref is not None else 0
    n_rel_chunks = int(rel_proj_ref.shape[0]) if rel_proj_ref is not None else 0

    def q_len_of(s):
        return cu_q_lens_ref[s + 1] - cu_q_lens_ref[s]

    def next_nonempty_seq(idx):
        def cond(j):
            return jnp.logical_and(j < end_seq_idx, q_len_of(j) == 0)

        return lax.while_loop(cond, lambda j: j + 1, idx)

    def first_visible_kv(processed_q_len):
        if sliding_window is None:
            return 0
        return jnp.maximum(processed_q_len - sliding_window + 1, 0)

    def start_bkv_idx_of(s):
        if sliding_window is None:
            return 0
        gap = kv_lens_ref[s] - q_len_of(s)
        return first_visible_kv(gap) // bkv_sz

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len

    next_seq_start_bkv_idx = 0
    if sliding_window is not None:
        next_seq_start_bkv_idx = start_bkv_idx_of(jnp.minimum(next_nonempty_seq(seq_idx + 1), end_seq_idx - 1))

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])
        return jnp.concatenate([src for _ in range(target_minor // src.shape[-1])], axis=-1)[..., : shape[-1]]

    def compute_rel_bias_block(b_rel, processed_q_len, processed_kv_len):
        """Evaluate bounded backward relative bias ``[N_rows, bkv_sz]`` via 128-lane Toeplitz MXU + vperm."""
        n_rows = b_rel.shape[0]
        cur_bq_sz = n_rows // num_q_heads_per_kv_head
        min_d_blk = processed_q_len - (processed_kv_len + bkv_sz - 1)
        c_lo_blk = jnp.maximum(min_d_blk >> 7, 0)

        dist_span = (cur_bq_sz - 1) + (bkv_sz - 1)
        n_blk_cand = min(n_rel_chunks, 1 if dist_span == 0 else ((dist_span - 1) // 128) + 2)

        chunk_logits = []
        rel_prec = lax.Precision.HIGHEST if q_dtype == jnp.float32 else None
        for m in range(n_blk_cand):
            safe_c = jnp.clip(c_lo_blk + m, 0, n_rel_chunks - 1)
            rp_chunk = rel_proj_ref[safe_c]  # [d_rel_pad128, 128]
            chunk_logits.append(
                jnp.einsum("nd,dc->nc", b_rel, rp_chunk, preferred_element_type=jnp.float32, precision=rel_prec)
            )

        q_span_128 = processed_q_len + lax.broadcasted_iota(jnp.int32, (n_rows, 128), 0) // num_q_heads_per_kv_head
        cols_128 = lax.broadcasted_iota(jnp.int32, (n_rows, 128), 1)

        n_subtiles = cdiv(bkv_sz, 128)
        bias_parts = []
        for t in range(n_subtiles):
            k_sub_start = processed_kv_len + t * 128
            sub_w = min(128, bkv_sz - t * 128)
            dist_sub = q_span_128 - (k_sub_start + cols_128)
            lane_idx = dist_sub & 127
            chunk_of_dist = dist_sub >> 7
            in_range = jnp.logical_and(dist_sub >= 0, dist_sub < rel_extent)

            max_rel_span_t = (cur_bq_sz - 1) + (bkv_sz - 1 - t * 128)
            m_limit = min(n_blk_cand, (max_rel_span_t >> 7) + 2)

            bias_sub = jnp.zeros((n_rows, 128), dtype=jnp.float32)
            for m in range(m_limit):
                gathered = jnp.take_along_axis(chunk_logits[m], lane_idx, axis=1, mode="promise_in_bounds")
                match_m = jnp.logical_and(in_range, chunk_of_dist == (c_lo_blk + m))
                bias_sub = jnp.where(match_m, gathered, bias_sub)

            if sub_w < 128:
                bias_sub = bias_sub[:, :sub_w]
            bias_parts.append(bias_sub)

        return bias_parts[0] if len(bias_parts) == 1 else jnp.concatenate(bias_parts, axis=1)

    def flash_attention(
        q,
        k,
        v,
        b_rel,
        b_sink,
        *,
        processed_q_len,
        processed_kv_len,
        bkv_idx,
        start_bkv_idx,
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

        def load_with_init(ref, init_val):
            return jnp.where(bkv_idx == start_bkv_idx, jnp.full_like(ref, init_val), ref[...])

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

        if b_rel is not None:
            s = s + compute_rel_bias_block(b_rel, processed_q_len, processed_kv_len)

        q_span = processed_q_len + lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
        k_span = processed_kv_len + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        mask = q_span < k_span
        if sliding_window is not None:
            mask = jnp.logical_or(mask, q_span - sliding_window >= k_span)

        if logits_soft_cap is not None:
            s = logits_soft_cap * jnp.tanh(s / logits_soft_cap)
        s = jnp.where(mask, mask_value, s)
        s_rowmax = jnp.max(s, axis=1, keepdims=True)

        if b_sink is not None:
            m_prev = jnp.where(bkv_idx == start_bkv_idx, b_sink, head_m_ref[...])
        elif static_sink_ref is not None:
            sinks = static_sink_ref[kv_head_idx]
            cur_bq_sz = q.shape[0] // num_q_heads_per_kv_head
            m_prev_init = sinks if cur_bq_sz == 1 else jnp.concat([sinks] * cur_bq_sz, axis=0)
            m_prev = jnp.where(bkv_idx == start_bkv_idx, m_prev_init, head_m_ref[...])
        else:
            m_prev = load_with_init(head_m_ref, -jnp.inf)

        m_curr = jnp.maximum(m_prev, s_rowmax)
        head_m_ref[...] = m_curr
        m_shift = jnp.where(m_curr == -jnp.inf, 0.0, m_curr)
        p = jnp.exp(s - broadcast_minor(m_shift, s.shape))

        pv_prec = lax.Precision.HIGHEST if v.dtype == jnp.float32 else None
        pv = jnp.einsum("nm,md->nd", p, v, preferred_element_type=jnp.float32, precision=pv_prec)
        if v_scale is not None:
            pv *= v_scale

        p_rowsum = jnp.sum(p, axis=1, keepdims=True)
        exp_m_diff = jnp.exp(m_prev - m_shift)
        l_prev = load_with_init(head_l_ref, 1.0)
        l_curr = exp_m_diff * l_prev + p_rowsum
        head_l_ref[...] = l_curr
        o_prev = load_with_init(head_acc_ref, 0.0)
        o_curr = broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv
        head_acc_ref[...] = o_curr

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
        kv_len_start = bkv_idx * bkv_sz
        kv_p_start = bkv_idx * bkv_p
        q_start = cu_q_lens_ref[seq_idx]
        q_end = cu_q_lens_ref[seq_idx + 1]
        q_len = q_end - q_start

        kv_left = kv_len - kv_len_start
        kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        kv_left_frm_new = kv_left - kv_left_frm_cache
        bkv_p_frm_cache = jnp.minimum(cdiv(kv_left_frm_cache, page_size), bkv_p)
        bkv_sz_frm_new = jnp.minimum(jnp.maximum(bkv_sz - kv_left_frm_cache, 0), kv_left_frm_new)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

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

        return kv_len_start + offset, bkv_sz_frm_new

    def _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, *, wait=False):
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
        if rel_hbm_ref is not None and brel_x2_ref is not None:
            _async_copy(
                rel_hbm_ref.at[:, pl.ds(q_len_start, sz)],
                brel_x2_ref.at[bq_sem_idx, :, pl.ds(0, sz)],
                sem,
                wait,
            )
        if token_sink_hbm_ref is not None and bsink_x2_ref is not None:
            _async_copy(
                token_sink_hbm_ref.at[:, pl.ds(q_len_start, sz)],
                bsink_x2_ref.at[bq_sem_idx, :, pl.ds(0, sz)],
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

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz):
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + 2] = offset
        bkv_update_ids_ref[bkv_sem_idx + 4] = update_sz
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 4]

        @pl.when(update_sz > 0)
        def _():
            old_seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + 2]
            bkv_update_ids_ref[bkv_sem_idx + 4] = 0
            _update_kv_cache(old_seq_idx, bkv_sem_idx, offset, update_sz, wait=True)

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

    def load_brel(bq_sem_idx, kv_head_idx):
        assert brel_x2_ref is not None
        r_ref = (
            brel_x2_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(bq_sz * num_q_heads_per_kv_head_per_packing, d_rel_pad128)
        )
        return strided_load(r_ref, 0, bq_sz * num_q_heads_per_kv_head_per_packing, 1, dtype=q_dtype)

    def load_bsink(bq_sem_idx, kv_head_idx):
        assert bsink_x2_ref is not None
        s_ref = bsink_x2_ref.at[bq_sem_idx, kv_head_idx].reshape(bq_sz * num_q_heads_per_kv_head, 128)
        return strided_load(s_ref, 0, bq_sz * num_q_heads_per_kv_head, 1)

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
            next_seq_idx = lax.select(is_last_bq, next_nonempty_seq(seq_idx + 1), seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx, *, num_bkv):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, next_nonempty_seq(seq_idx + 1), seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)

            next_bq_start_bkv_idx = bq_start_bkv_idx(bq_idx + 1)
            next_bkv_idx = lax.select(is_last_bkv, next_bq_start_bkv_idx, next_bkv_idx)
            next_bkv_idx = lax.select(is_last_bq, next_seq_start_bkv_idx, next_bkv_idx)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        def compute_with_bq(bq_idx, _):
            l_ref[...] = jnp.full_like(l_ref, 0.0)
            m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
            acc_ref[...] = jnp.full_like(acc_ref, 0.0)

            processed_q_len = kv_q_gap + bq_idx * actual_bq_sz
            start_bkv_idx = bq_start_bkv_idx(bq_idx)
            effective_kv_len = jnp.minimum(kv_len, processed_q_len + actual_bq_sz)
            end_bkv_idx = cdiv(effective_kv_len, bkv_sz)

            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx)

            @pl.when(next_seq_idx < end_seq_idx)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            def compute_with_bkv(bkv_idx, _):
                assert bkv_sz % kv_packing == 0
                processed_kv_len = bkv_idx * bkv_sz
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

                offset, update_sz = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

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
                            b_rel = load_brel(bq_sem_idx, kv_head_idx) if add_rel_bias else None
                            b_sink = load_bsink(bq_sem_idx, kv_head_idx) if bsink_x2_ref is not None else None
                            bk, bv = bkv_lst[i]
                            flash_attention(
                                bq,
                                bk,
                                bv,
                                b_rel,
                                b_sink,
                                processed_q_len=processed_q_len,
                                processed_kv_len=processed_kv_len,
                                bkv_idx=bkv_idx,
                                start_bkv_idx=start_bkv_idx,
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
            out = lax.div(acc, l) if q_dtype == jnp.float32 else (acc * pl.reciprocal(l, approx=True)).astype(q_dtype)

            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
            wait_send_bo(bo_sem_idx)

            bo_x2_ref.at[bo_sem_idx].bitcast(jnp.int32).reshape(
                actual_num_kv_heads,
                bq_sz * num_q_heads_per_kv_head_per_packing,
                head_dim,
            )[...] = pltpu.bitcast(out, jnp.int32)

            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

        lax.fori_loop(0, num_bq, compute_with_bq, None, unroll=False)

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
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

    has_rel = rel_states is not None and rel_proj is not None
    if has_rel:
        rel_extent = int(rel_proj.shape[1])
        rel_packed = _pack_q_like(rel_states, actual_num_kv_heads, queries.dtype)
        rel_proj_chunks = _pack_rel_proj(rel_proj, queries.dtype)
        d_rel_pad128 = int(rel_packed.shape[-1])
        n_rel_chunks = int(rel_proj_chunks.shape[0])
    else:
        rel_extent = 0
        rel_packed = None
        rel_proj_chunks = None
        d_rel_pad128 = 0
        n_rel_chunks = 0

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
    token_sink_packed = (
        _pack_token_sinks(token_sinks_th, actual_num_kv_heads, num_q_heads_per_kv_head)
        if token_sinks_th is not None
        else None
    )

    page_size = int(kv_cache.shape[1])
    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs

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

    def get_case_block_sizes(case: RpaCase) -> tuple[int, int]:
        bkv_p = base_bkv_p if num_kv_pages_per_block is None else num_kv_pages_per_block
        if case == RpaCase.DECODE:
            bq_sz = 1
            if num_kv_pages_per_block is None or (num_queries_per_block is not None and num_queries_per_block > 1):
                target_tokens = _DEFAULT_REL_DECODE_BKV_TARGET if has_rel else 4096
                decode_target = min(pages_per_seq, max(1, target_tokens // page_size))
                bkv_p = max(bkv_p, decode_target)
        elif num_queries_per_block is not None:
            bq_sz = num_queries_per_block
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
            vmem_limit_bytes=vmem_limit_bytes,
            d_rel_pad128=d_rel_pad128,
            n_rel_chunks=n_rel_chunks,
            has_rel=has_rel,
            has_token_sink=token_sink_packed is not None,
        )

    scalar_prefetches = (
        kv_lens,
        block_tables,
        query_start_loc,
        distribution,
        jnp.zeros((3,), jnp.int32),
        jnp.full((4,), -1, jnp.int32),
        jnp.full((6,), -1, jnp.int32),
    )

    def run_case(
        cur_q: jax.Array,
        cur_kv_cache: jax.Array,
        *,
        static_q_len: int | None,
        case: RpaCase,
    ) -> tuple[jax.Array, jax.Array]:
        bkv_p, bq_sz = get_case_block_sizes(case)
        bkv_sz = bkv_p * page_size
        assert bkv_sz > 0

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # 7: q -> out 0
            pl.BlockSpec(memory_space=pltpu.HBM),  # 8: kv
            pl.BlockSpec(memory_space=pltpu.HBM),  # 9: kv_cache -> out 1
            None if rel_packed is None else pl.BlockSpec(memory_space=pltpu.HBM),
            None if rel_proj_chunks is None else pl.BlockSpec(memory_space=pltpu.VMEM),
            None if static_sink_packed is None else pl.BlockSpec(memory_space=pltpu.VMEM),
            None if token_sink_packed is None else pl.BlockSpec(memory_space=pltpu.HBM),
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
        l_scratch = pltpu.VMEM((actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128), jnp.float32)
        m_scratch = l_scratch
        acc_scratch = pltpu.VMEM((actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim), jnp.float32)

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
            scratch_shapes.append(pltpu.VMEM((2, actual_num_kv_heads, bq_sz, *rel_packed.shape[2:]), rel_packed.dtype))
        if token_sink_packed is not None:
            scratch_shapes.append(
                pltpu.VMEM((2, actual_num_kv_heads, bq_sz, num_q_heads_per_kv_head, 1, 128), jnp.float32)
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
                    vmem_limit_bytes=vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
                out_shape=[
                    jax.ShapeDtypeStruct(shape=cur_q.shape, dtype=cur_q.dtype),
                    jax.ShapeDtypeStruct(shape=cur_kv_cache.shape, dtype=cur_kv_cache.dtype),
                ],
                input_output_aliases={7: 0, 9: 1},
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

    output, updated_kv_cache = run_case(q_packed, kv_cache, static_q_len=1, case=RpaCase.DECODE)
    output, updated_kv_cache = run_case(output, updated_kv_cache, static_q_len=chunk_prefill_size, case=RpaCase.PREFILL)
    output, updated_kv_cache = run_case(output, updated_kv_cache, static_q_len=None, case=RpaCase.MIXED)

    return (
        prepare_outputs(output, actual_num_q_heads_per_kv_head, actual_head_dim),
        updated_kv_cache,
    )
