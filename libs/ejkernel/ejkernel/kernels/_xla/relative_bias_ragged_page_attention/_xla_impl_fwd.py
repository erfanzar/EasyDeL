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

"""XLA reference kernel for Ragged Paged Attention with Relative Bias and Per-Token Sinks.

Implements continuous-batching paged attention over standard 5-D packed
``RaggedPagesCacheView`` pages with fused KV cache write, optional low-rank
bounded backward relative position bias (``rel_states @ rel_proj`` gathered at
``0 <= q_pos - k_pos < rel_extent``), and optional per-token or static
``softmax_aux`` attention sinks.

Designed as both the mandatory ``Platform.XLA / Backend.ANY`` cross-platform
fallback and the numerical gold reference for the TPU Pallas kernel.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ejkernel.callib import ejit

from ..ragged_page_attention_v3._xla_impl_fwd import (
    DEFAULT_MASK_VALUE,
    align_to,
    get_dtype_packing,
    kv_pair_in_head_dim,
    merge_kv,
)


def _expand_head_axis(arr: jax.Array, head_axis: int, num_q_heads: int, num_kv_heads: int) -> jax.Array:
    """Expand a head dimension of size 1, ``num_kv_heads``, or ``num_q_heads`` to ``num_q_heads``."""
    h = int(arr.shape[head_axis])
    if h == num_q_heads:
        return arr
    if h == 1:
        target_shape = list(arr.shape)
        target_shape[head_axis] = num_q_heads
        return jnp.broadcast_to(arr, tuple(target_shape))
    if h == num_kv_heads and num_q_heads % num_kv_heads == 0:
        return jnp.repeat(arr, num_q_heads // num_kv_heads, axis=head_axis)
    raise ValueError(
        f"softmax_aux head dimension must be 1, num_kv_heads ({num_kv_heads}), "
        f"or num_q_heads ({num_q_heads}); got shape {arr.shape} (axis {head_axis})."
    )


def normalize_paged_sinks(
    softmax_aux: jax.Array | None,
    total_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Normalize optional ``softmax_aux`` into static per-head or per-token fp32 sinks.

    Supported layouts:
        - ``None`` -> ``(None, None)``.
        - 1-D ``[Hq]`` / ``[Hkv]`` / ``[S]`` -> static per-head sinks ``[Hq]`` fp32.
        - 2-D ``[T, Hq|Hkv|1]`` (when ``shape[0] == total_tokens`` and
          ``shape[1] in (Hq, Hkv, 1)``) -> per-token sinks ``[T, Hq]`` fp32.
        - 2-D ``[Hq|Hkv|1, S]`` (otherwise) -> reduced via ``logsumexp(-1)`` to
          static per-head sinks ``[Hq]`` fp32.
        - 3-D ``[T, Hq|Hkv|1, S]`` -> reduced via ``logsumexp(-1)`` to per-token
          sinks ``[T, Hq]`` fp32.

    Args:
        softmax_aux: Optional attention sink logits tensor.
        total_tokens: Packed token count ``T`` of ``queries``.
        num_q_heads: Number of query heads ``Hq``.
        num_kv_heads: Number of key/value heads ``Hkv``.

    Returns:
        Tuple ``(static_sinks_h, token_sinks_th)`` where at most one entry is
        non-``None``:
            - ``static_sinks_h``: ``float32[Hq]`` or ``None``.
            - ``token_sinks_th``: ``float32[T, Hq]`` or ``None``.
    """
    if softmax_aux is None:
        return None, None
    aux = jnp.asarray(softmax_aux, dtype=jnp.float32)

    if aux.ndim == 1:
        if aux.shape[0] == num_q_heads:
            return aux, None
        if aux.shape[0] == num_kv_heads and num_q_heads % num_kv_heads == 0:
            return jnp.repeat(aux, num_q_heads // num_kv_heads, axis=0), None
        reduced = jax.scipy.special.logsumexp(aux, axis=0)
        return jnp.broadcast_to(reduced, (num_q_heads,)), None

    if aux.ndim == 2:
        if aux.shape[0] == total_tokens and aux.shape[1] in (num_q_heads, num_kv_heads, 1):
            return None, _expand_head_axis(aux, head_axis=1, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads)
        if aux.shape[0] in (num_q_heads, num_kv_heads, 1):
            reduced = jax.scipy.special.logsumexp(aux, axis=-1)
            return _expand_head_axis(reduced, head_axis=0, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads), None
        raise ValueError(
            f"2-D softmax_aux must have per-token shape ({total_tokens}, {num_q_heads}|{num_kv_heads}|1) "
            f"or static multi-sink shape ({num_q_heads}|{num_kv_heads}|1, S); got {softmax_aux.shape}."
        )

    if aux.ndim == 3:
        if aux.shape[0] != total_tokens or aux.shape[1] not in (num_q_heads, num_kv_heads, 1):
            raise ValueError(
                f"3-D softmax_aux must have shape ({total_tokens}, {num_q_heads}|{num_kv_heads}|1, S); "
                f"got {softmax_aux.shape}."
            )
        reduced = jax.scipy.special.logsumexp(aux, axis=-1)
        return None, _expand_head_axis(reduced, head_axis=1, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads)

    raise ValueError(f"softmax_aux must be 1-D, 2-D, or 3-D; got shape {softmax_aux.shape}.")


def validate_relative_bias_inputs(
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
    *,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
) -> None:
    """Validate static shapes, dtypes, and scalar hyperparameters."""
    if not (queries.ndim == keys.ndim == values.ndim == 3):
        raise ValueError(f"Expected 3-D Q/K/V tensors; got {queries.shape=}, {keys.shape=}, {values.shape=}.")
    if keys.shape != values.shape:
        raise ValueError(f"Expected keys.shape == values.shape; got {keys.shape=} vs {values.shape=}.")
    if not (queries.shape[0] == keys.shape[0] == values.shape[0]):
        raise ValueError(
            f"Expected matching token count across Q/K/V; got {queries.shape[0]=}, {keys.shape[0]=}, {values.shape[0]=}."
        )
    if not (queries.shape[2] == keys.shape[2] == values.shape[2]):
        raise ValueError(
            f"Expected matching head_dim across Q/K/V; got {queries.shape[2]=}, {keys.shape[2]=}, {values.shape[2]=}."
        )

    actual_num_q_heads = int(queries.shape[1])
    actual_num_kv_heads = int(keys.shape[1])
    actual_head_dim = int(queries.shape[2])
    if actual_num_q_heads % actual_num_kv_heads != 0:
        raise ValueError(
            f"Expected num_q_heads ({actual_num_q_heads}) divisible by num_kv_heads ({actual_num_kv_heads})."
        )

    if kv_cache.ndim != 5:
        raise ValueError(f"Expected 5-D kv_cache; got shape {kv_cache.shape}.")
    _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim_padded = kv_cache.shape
    if kv_packing != get_dtype_packing(kv_cache.dtype):
        raise ValueError(f"{kv_packing=} does not match kv_cache.dtype={kv_cache.dtype}.")
    if not (kv_cache.dtype == keys.dtype == values.dtype):
        raise ValueError(
            f"Expected matching dtypes for kv_cache ({kv_cache.dtype}), keys ({keys.dtype}), values ({values.dtype})."
        )

    if kv_pair_in_head_dim(actual_head_dim):
        expected_head_dim = actual_head_dim * 2
        expected_packed_heads = align_to(actual_num_kv_heads, kv_packing)
    else:
        expected_head_dim = align_to(actual_head_dim, 128)
        expected_packed_heads = align_to(actual_num_kv_heads * 2, kv_packing)
    if head_dim_padded != expected_head_dim:
        raise ValueError(f"Expected kv_cache head_dim_padded={expected_head_dim}, got {head_dim_padded}.")
    if num_kv_heads_x2_per_kv_packing * kv_packing != expected_packed_heads:
        raise ValueError(
            f"Invalid kv_cache head packing {num_kv_heads_x2_per_kv_packing}*{kv_packing} "
            f"(expected {expected_packed_heads}) for num_kv_heads={actual_num_kv_heads}."
        )
    if page_size % kv_packing != 0:
        raise ValueError(f"page_size ({page_size}) must be divisible by kv_packing ({kv_packing}).")

    if not (jnp.int32 == kv_lens.dtype == block_tables.dtype == query_start_loc.dtype == distribution.dtype):
        raise ValueError(
            f"Expected int32 metadata; got {kv_lens.dtype=}, {block_tables.dtype=}, "
            f"{query_start_loc.dtype=}, {distribution.dtype=}."
        )
    if not (kv_lens.ndim == block_tables.ndim == query_start_loc.ndim == 1):
        raise ValueError(
            f"Expected 1-D metadata; got {kv_lens.shape=}, {block_tables.shape=}, {query_start_loc.shape=}."
        )
    max_num_seqs = int(kv_lens.shape[0])
    if int(block_tables.shape[0]) % max_num_seqs != 0:
        raise ValueError(
            f"Expected block_tables.shape[0] ({block_tables.shape[0]}) divisible by max_num_seqs ({max_num_seqs})."
        )
    if query_start_loc.shape != (max_num_seqs + 1,):
        raise ValueError(f"Expected query_start_loc.shape == ({max_num_seqs + 1},), got {query_start_loc.shape}.")
    if distribution.shape != (3,):
        raise ValueError(f"Expected distribution.shape == (3,), got {distribution.shape}.")

    if (rel_states is None) != (rel_proj is None):
        raise ValueError("rel_states and rel_proj must either both be provided or both be None.")
    if rel_states is not None and rel_proj is not None:
        if rel_states.ndim != 3:
            raise ValueError(f"Expected 3-D rel_states [total_tokens, num_q_heads, d_rel]; got {rel_states.shape}.")
        if rel_states.shape[:2] != queries.shape[:2]:
            raise ValueError(
                f"Expected rel_states.shape[:2] == queries.shape[:2] ({queries.shape[:2]}); got {rel_states.shape[:2]}."
            )
        if rel_proj.ndim != 2:
            raise ValueError(f"Expected 2-D rel_proj [d_rel, rel_extent]; got {rel_proj.shape}.")
        if rel_proj.shape[0] != rel_states.shape[2]:
            raise ValueError(
                f"Expected rel_proj.shape[0] ({rel_proj.shape[0]}) == rel_states.shape[2] ({rel_states.shape[2]})."
            )
        if int(rel_proj.shape[1]) <= 0:
            raise ValueError(f"Expected positive rel_extent; got {rel_proj.shape[1]}.")

    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive; got {sliding_window}.")
    if logits_soft_cap is not None and logits_soft_cap == 0.0:
        raise ValueError("logits_soft_cap must not be 0.0.")
    if chunk_prefill_size is not None and chunk_prefill_size <= 0:
        raise ValueError(f"chunk_prefill_size must be positive; got {chunk_prefill_size}.")
    if num_kv_pages_per_block is not None and num_kv_pages_per_block <= 0:
        raise ValueError(f"num_kv_pages_per_block must be positive; got {num_kv_pages_per_block}.")
    if num_queries_per_block is not None and num_queries_per_block <= 0:
        raise ValueError(f"num_queries_per_block must be positive; got {num_queries_per_block}.")
    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"vmem_limit_bytes must be positive; got {vmem_limit_bytes}.")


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
def relative_bias_ragged_page_attention_xla(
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
    """Blocked online-softmax XLA reference for ragged paged attention with relative bias & sinks."""
    del chunk_prefill_size, vmem_limit_bytes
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
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
    )

    total_q, actual_num_q_heads, actual_head_dim = queries.shape
    actual_num_kv_heads = int(keys.shape[1])
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    num_pages, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim_padded = kv_cache.shape
    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing

    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(block_tables.shape[0]) // max_num_seqs
    block_tables_2d = block_tables.reshape(max_num_seqs, pages_per_seq)

    static_sinks_h, token_sinks_th = normalize_paged_sinks(softmax_aux, total_q, actual_num_q_heads, actual_num_kv_heads)

    kvblocks = min(num_kv_pages_per_block or 8, max(1, pages_per_seq))
    qblocks = min(num_queries_per_block or 16, max(1, total_q))
    kv_tokens_per_block = kvblocks * page_size
    padded_total_q = total_q + qblocks - 1

    merged_kv = merge_kv(keys, values)

    q_grouped = queries.reshape(total_q, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim)
    if qblocks > 1:
        q_grouped = jnp.concatenate(
            [
                q_grouped,
                jnp.zeros(
                    (qblocks - 1, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim),
                    dtype=q_grouped.dtype,
                ),
            ],
            axis=0,
        )

    use_rel = rel_states is not None and rel_proj is not None
    if use_rel:
        d_rel = int(rel_states.shape[2])
        rel_extent = int(rel_proj.shape[1])
        rel_states_grouped = rel_states.reshape(total_q, actual_num_kv_heads, actual_num_q_heads_per_kv_head, d_rel)
        if qblocks > 1:
            rel_states_grouped = jnp.concatenate(
                [
                    rel_states_grouped,
                    jnp.zeros(
                        (qblocks - 1, actual_num_kv_heads, actual_num_q_heads_per_kv_head, d_rel),
                        dtype=rel_states_grouped.dtype,
                    ),
                ],
                axis=0,
            )
        rel_proj_cast = rel_proj.astype(rel_states_grouped.dtype)
    else:
        d_rel = 0
        rel_extent = 0
        rel_states_grouped = None
        rel_proj_cast = None

    static_sinks_grouped = (
        static_sinks_h.reshape(actual_num_kv_heads, actual_num_q_heads_per_kv_head)
        if static_sinks_h is not None
        else None
    )
    if token_sinks_th is not None:
        token_sinks_grouped = token_sinks_th.reshape(total_q, actual_num_kv_heads, actual_num_q_heads_per_kv_head)
        if qblocks > 1:
            token_sinks_grouped = jnp.concatenate(
                [
                    token_sinks_grouped,
                    jnp.zeros(
                        (qblocks - 1, actual_num_kv_heads, actual_num_q_heads_per_kv_head),
                        dtype=jnp.float32,
                    ),
                ],
                axis=0,
            )
    else:
        token_sinks_grouped = None

    o_grouped = jnp.zeros(
        (padded_total_q, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim),
        dtype=queries.dtype,
    )
    matmul_precision = lax.Precision.HIGHEST if queries.dtype == jnp.float32 else None
    arange_q = jnp.arange(qblocks, dtype=jnp.int32)
    arange_kv = jnp.arange(kv_tokens_per_block, dtype=jnp.int32)
    arange_page = jnp.arange(page_size, dtype=jnp.int32)

    def _seq_body(seq_idx, carry):
        o_acc, kv_cache_acc = carry
        q_start = query_start_loc[seq_idx]
        q_end = query_start_loc[seq_idx + 1]
        q_len = q_end - q_start
        kv_len = kv_lens[seq_idx]
        write_start = kv_len - q_len

        page_indices = block_tables_2d[seq_idx]
        page_indices_padded = (
            jnp.concatenate([page_indices, jnp.zeros((kvblocks - 1,), dtype=jnp.int32)], axis=0)
            if kvblocks > 1
            else page_indices
        )

        # Phase 1: Update ONLY pages overlapping [write_start, kv_len).
        # Evicted sliding-window prefix pages (NULL_PAGE=0) and unallocated trailing
        # slots are never touched, avoiding duplicate-index scatter hazards.
        start_write_page = jnp.where(q_len > 0, write_start // jnp.int32(page_size), jnp.int32(0))
        end_write_page = jnp.where(q_len > 0, (kv_len + jnp.int32(page_size) - 1) // jnp.int32(page_size), jnp.int32(0))

        def _update_page(p_idx, cache_inner):
            phys_page = jnp.clip(page_indices[p_idx], 0, num_pages - 1)
            tok_pos = p_idx * jnp.int32(page_size) + arange_page
            in_write = (tok_pos >= write_start) & (tok_pos < kv_len)
            src_idx = jnp.clip(q_start + (tok_pos - write_start), 0, max(total_q - 1, 0))
            new_slice = merged_kv[src_idx]
            old_slice = cache_inner[phys_page]
            updated = jnp.where(in_write[:, None, None, None], new_slice, old_slice)
            return cache_inner.at[phys_page].set(updated)

        kv_cache_acc = lax.fori_loop(start_write_page, end_write_page, _update_page, kv_cache_acc)

        # Phase 2: Blocked online-softmax attention over [kv_block_start, num_kv_blocks).
        num_q_blocks = (q_len + jnp.int32(qblocks) - 1) // jnp.int32(qblocks)
        num_kv_blocks = (kv_len + jnp.int32(kv_tokens_per_block) - 1) // jnp.int32(kv_tokens_per_block)

        def _process_query_block(qb, o_inner):
            q_off = qb * jnp.int32(qblocks)
            q_global_start = q_start + q_off
            q_block = lax.dynamic_slice(
                q_grouped,
                (q_global_start, 0, 0, 0),
                (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim),
            )
            if q_scale is not None:
                q_block = q_block / q_scale
                if jnp.issubdtype(kv_cache_acc.dtype, jnp.floating):
                    finfo = jnp.finfo(kv_cache_acc.dtype)
                    q_block = jnp.clip(q_block, finfo.min, finfo.max)
                q_block = q_block.astype(kv_cache_acc.dtype)

            if use_rel:
                rel_s_blk = lax.dynamic_slice(
                    rel_states_grouped,
                    (q_global_start, 0, 0, 0),
                    (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head, d_rel),
                )
                rel_logits_blk = jnp.einsum(
                    "bihd,dr->bihr",
                    rel_s_blk,
                    rel_proj_cast,
                    preferred_element_type=jnp.float32,
                    precision=matmul_precision,
                )
            else:
                rel_logits_blk = None

            q_tok = q_off + arange_q
            q_valid = q_tok < q_len
            q_pos = write_start + q_tok

            kv_lo = jnp.int32(0)
            kv_block_start = jnp.int32(0)
            if sliding_window is not None:
                kv_lo = jnp.maximum(write_start + q_off - jnp.int32(sliding_window) + 1, 0)
                kv_block_start = kv_lo // jnp.int32(kv_tokens_per_block)

            init_acc = jnp.zeros(
                (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim),
                dtype=jnp.float32,
            )
            if token_sinks_grouped is not None:
                init_m = lax.dynamic_slice(
                    token_sinks_grouped,
                    (q_global_start, 0, 0),
                    (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head),
                )
                init_l = jnp.ones_like(init_m)
            elif static_sinks_grouped is not None:
                init_m = jnp.broadcast_to(
                    static_sinks_grouped[None, :, :],
                    (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head),
                )
                init_l = jnp.ones_like(init_m)
            else:
                init_m = jnp.full(
                    (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head),
                    -jnp.inf,
                    dtype=jnp.float32,
                )
                init_l = jnp.zeros_like(init_m)

            def _process_kv_block(kb, state):
                acc, l, m = state
                page_map_start = kb * jnp.int32(kvblocks)
                blk_page_ids = lax.dynamic_slice(page_indices_padded, (page_map_start,), (kvblocks,))
                safe_page_ids = jnp.clip(blk_page_ids, 0, num_pages - 1)
                kv_page_block = kv_cache_acc[safe_page_ids]
                kv_tok = kv_page_block.reshape(kv_tokens_per_block, num_kv_heads_x2, head_dim_padded)

                if kv_pair_in_head_dim(actual_head_dim):
                    kv_tok = kv_tok[:, :actual_num_kv_heads, :]
                    k_block = kv_tok[:, :, :actual_head_dim]
                    v_block = kv_tok[:, :, actual_head_dim : actual_head_dim * 2]
                else:
                    kv_tok = kv_tok[:, : actual_num_kv_heads * 2, :]
                    kv_tok = kv_tok.reshape(kv_tokens_per_block, actual_num_kv_heads, 2, head_dim_padded)
                    k_block = kv_tok[:, :, 0, :actual_head_dim]
                    v_block = kv_tok[:, :, 1, :actual_head_dim]

                kv_pos = kb * jnp.int32(kv_tokens_per_block) + arange_kv
                kv_valid = kv_pos < kv_len
                if sliding_window is not None:
                    kv_valid = jnp.logical_and(kv_valid, kv_pos >= kv_lo)
                k_block = jnp.where(kv_valid[:, None, None], k_block, 0.0)
                v_block = jnp.where(kv_valid[:, None, None], v_block, 0.0)

                logits = jnp.einsum(
                    "bihd,kid->bihk",
                    q_block,
                    k_block,
                    preferred_element_type=jnp.float32,
                    precision=matmul_precision,
                )
                logits = logits * softmax_scale
                if k_scale is not None:
                    logits = logits * k_scale
                if q_scale is not None:
                    logits = logits * q_scale

                dist = q_pos[:, None] - kv_pos[None, :]
                if rel_logits_blk is not None:
                    in_range = (dist >= 0) & (dist < rel_extent)
                    gather_idx = jnp.broadcast_to(
                        jnp.clip(dist, 0, rel_extent - 1)[:, None, None, :],
                        (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head, kv_tokens_per_block),
                    )
                    rel_bias = jnp.take_along_axis(rel_logits_blk, gather_idx, axis=-1)
                    logits = logits + jnp.where(in_range[:, None, None, :], rel_bias, 0.0)

                if logits_soft_cap is not None:
                    logits = logits_soft_cap * jnp.tanh(logits / logits_soft_cap)

                mask = jnp.logical_or(kv_pos[None, :] > q_pos[:, None], jnp.logical_not(kv_valid[None, :]))
                if sliding_window is not None:
                    mask = jnp.logical_or(mask, dist >= jnp.int32(sliding_window))
                mask = jnp.logical_or(mask, jnp.logical_not(q_valid)[:, None])
                mask = mask[:, None, None, :]

                logits = jnp.where(mask, mask_value, logits)

                cur_max = jnp.max(logits, axis=-1)
                new_m = jnp.maximum(m, cur_max)
                shift_m = jnp.where(new_m == -jnp.inf, 0.0, new_m)
                exp_logits = jnp.exp(logits - shift_m[..., None])
                exp_logits = jnp.where(mask, 0.0, exp_logits)
                rescale = jnp.exp(m - shift_m)
                l = rescale * l + jnp.sum(exp_logits, axis=-1)
                acc = rescale[..., None] * acc + jnp.einsum(
                    "bihk,kid->bihd",
                    exp_logits,
                    v_block,
                    preferred_element_type=jnp.float32,
                    precision=matmul_precision,
                )
                return acc, l, new_m

            acc, l, _m = lax.fori_loop(kv_block_start, num_kv_blocks, _process_kv_block, (init_acc, init_l, init_m))
            l = jnp.maximum(l, 1e-6)
            out_block = (acc / l[..., None]).astype(queries.dtype)
            if v_scale is not None:
                out_block = out_block * v_scale

            existing = lax.dynamic_slice(
                o_inner,
                (q_global_start, 0, 0, 0),
                (qblocks, actual_num_kv_heads, actual_num_q_heads_per_kv_head, actual_head_dim),
            )
            out_block = jnp.where(q_valid[:, None, None, None], out_block, existing)
            return lax.dynamic_update_slice(o_inner, out_block, (q_global_start, 0, 0, 0))

        o_acc = lax.fori_loop(0, num_q_blocks, _process_query_block, o_acc)
        return o_acc, kv_cache_acc

    num_seqs = distribution[2]
    o_grouped, kv_cache = lax.fori_loop(0, num_seqs, _seq_body, (o_grouped, kv_cache))
    out = o_grouped.reshape(padded_total_q, actual_num_q_heads, actual_head_dim)[:total_q]
    return out, kv_cache
