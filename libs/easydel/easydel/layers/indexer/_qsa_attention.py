# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Shared QSA (Qwen Sparse Attention) selection, paged KV write, and gather attention helpers.

Provides model-agnostic sparse-attention routines consumed by both ``qwen4_exp``
and ``qwen4_moe``:

- :func:`qsa_prepare_cached_attention`: Pre-QKV selection routing across paged
  QSA, cached single-token decode, stateless block-sparse, and dense-bias modes.
- :func:`qsa_paged_indexer_select`, :func:`qsa_indexer_select`,
  :func:`qsa_indexer_select_block_sparse`, :func:`qsa_indexer_bias`: Indexer
  state updates and selection helpers.
- :func:`qsa_indexer_distillation_loss`: Auxiliary KL distillation over complete
  candidate blocks.
- :func:`qsa_write_v3_paged_kv`: Paged v3 KV cache writer prior to gathered attention.
- :func:`qsa_gather_attention_constraints`, :func:`qsa_paged_gather_attention`,
  :func:`qsa_decode_gather_attention`: Bounded-window sparse gather attention
  without materializing ``O(L^2)`` attention tables.
"""

from __future__ import annotations

import typing as tp

import jax
from eformer.jaximus import ImplicitArray
from ejkernel.types import MaskInfo
from jax import numpy as jnp
from jaxtyping import Array
from spectrax import common_types

from ._block_topk import BlockTopKIndexer, BlockTopKLazyScores, BlockTopKSelection, apply_partial_rope
from ._distill import indexer_distillation_loss
from ._paged_block_topk import paged_block_topk
from ._primitives import ste_score_proxy

if tp.TYPE_CHECKING:
    from easydel.caching import OperationsMetadata, RaggedPagesMetadata
    from easydel.caching.qsa import PagedQSACacheView

__all__ = (
    "QSASelectionState",
    "qsa_decode_gather_attention",
    "qsa_gather_attention_constraints",
    "qsa_indexer_bias",
    "qsa_indexer_distillation_loss",
    "qsa_indexer_select",
    "qsa_indexer_select_block_sparse",
    "qsa_paged_gather_attention",
    "qsa_paged_indexer_select",
    "qsa_prepare_cached_attention",
    "qsa_write_v3_paged_kv",
)


class QSASelectionState(tp.NamedTuple):
    """Selection outputs produced prior to QKV projection in QSA attention.

    Attributes:
        selected: Dense-cache selected token indices ``[B, 1, W]`` on pure decode,
            else ``None``.
        paged_selected: Paged-cache selected logical token indices ``[1, T, W]``,
            else ``None``.
        block_selection: Compact :class:`BlockTopKSelection` on the stateless
            block-sparse path, else ``None``.
        indexer_bias: Additive selection bias ``[B, H, Q, K]`` on the dense
            fallback path, else ``None``.
        score_proxy: Lazy or 4-D score proxy for optional indexer distillation loss.
        cache_view: Updated cache view (or ``None`` on stateless paths).
        indexer_aux_active: Whether auxiliary indexer distillation loss is active.
    """

    selected: Array | None
    paged_selected: Array | None
    block_selection: BlockTopKSelection | None
    indexer_bias: Array | None
    score_proxy: Array | BlockTopKLazyScores | None
    cache_view: tp.Any
    indexer_aux_active: bool


def _is_paged_qsa_view(cache_view: tp.Any) -> bool:
    """Return ``True`` when ``cache_view`` is a paged QSA cache view."""
    if cache_view is None:
        return False
    from easydel.caching import RaggedPagesCacheView
    from easydel.caching.qsa import PagedQSACacheView

    return isinstance(cache_view, PagedQSACacheView) or (
        isinstance(cache_view, RaggedPagesCacheView) and getattr(cache_view, "indexer_key_pages", None) is not None
    )


def _compute_rotary_cos_sin(
    rotary: tp.Any,
    rows: Array,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[Array, Array]:
    """Compute full-width ``(cos, sin)`` from either mRoPE or plain RoPE."""
    if hasattr(rotary, "mrope_section"):
        return rotary.compute_cos_sin(rows, dtype=dtype)
    pos_2d = rows[0] if rows.ndim == 3 else rows
    cos_half, sin_half = rotary.compute_cos_sin(pos_2d)
    cos_full = jnp.concatenate([cos_half, cos_half], axis=-1).astype(dtype)
    sin_full = jnp.concatenate([sin_half, sin_half], axis=-1).astype(dtype)
    return cos_full, sin_full


def qsa_paged_indexer_select(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    position_ids: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> tuple[Array, PagedQSACacheView]:
    """Update physical-page QSA history and select logical token offsets.

    Args:
        indexer: :class:`BlockTopKIndexer` module owning projections and selection params.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Packed input hidden states ``[1, total_tokens, hidden_dim]``.
        position_ids: Token position IDs ``[1, total_tokens]`` or ``[3, 1, total_tokens]``.
        cache_view: Paged QSA cache view holding key, position, and block sidecar pages.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).

    Returns:
        Tuple ``(selected, updated_cache_view)`` where ``selected`` has shape
        ``[1, total_tokens, budget + ratio - 1]``.

    Raises:
        ValueError: If ``page_size`` is not divisible by ``indexer.compress_ratio``.
    """
    from easydel.caching.qsa import paged_qsa_token_map

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    ratio = indexer.compress_ratio
    page_size = int(meta.page_size)
    if page_size % ratio:
        raise ValueError("Paged QSA requires page_size divisible by indexer_compress_ratio")
    total = hidden_states.shape[1]
    num_pages = cache_view.indexer_key_pages.shape[0]
    req, logical, physical, offset, valid = paged_qsa_token_map(meta, total, num_pages)
    q, raw_k = indexer.project(hidden_states)
    raw_k = raw_k.reshape(total, -1)
    rows = position_ids
    if rows.ndim == 2:
        rows = jnp.broadcast_to(rows[None], (3, *rows.shape))
    rows = rows.transpose(1, 2, 0).reshape(total, 3)

    key_pages = jnp.pad(cache_view.indexer_key_pages, ((0, 1), (0, 0), (0, 0)))
    pos_pages = jnp.pad(cache_view.mrope_position_pages, ((0, 1), (0, 0), (0, 0)))
    key_pages = key_pages.at[physical, offset].set(
        jnp.where(valid[:, None], raw_k.astype(key_pages.dtype), 0), mode="drop"
    )
    pos_pages = pos_pages.at[physical, offset].set(jnp.where(valid[:, None], rows.astype(jnp.int32), 0), mode="drop")
    blocks_per_page = page_size // ratio
    group_offset = (offset // ratio) * ratio
    member_offsets = group_offset[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None]
    member_keys = key_pages[physical[:, None], member_offsets]
    pooled = jnp.mean(member_keys.astype(jnp.float32), axis=1).astype(raw_k.dtype)
    pooled = indexer.k_layernorm(pooled)
    block_rows = pos_pages[physical, group_offset]
    block_cos, block_sin = _compute_rotary_cos_sin(rotary, block_rows.T[:, None, :], dtype=jnp.float32)
    pooled_rope = apply_partial_rope(pooled[:, None, :], block_cos, block_sin)[:, 0]

    block_pages = jnp.pad(cache_view.indexer_block_pages, ((0, 1), (0, 0), (0, 0)))
    complete = valid & ((logical + 1) % ratio == 0)
    block_in_page = group_offset // ratio
    block_dst = jnp.where(complete, physical * blocks_per_page + block_in_page, num_pages * blocks_per_page)
    flat_block_pages = block_pages.reshape((num_pages + 1) * blocks_per_page, -1)
    flat_block_pages = flat_block_pages.at[block_dst].set(
        jnp.where(complete[:, None], pooled_rope.astype(block_pages.dtype), 0), mode="drop"
    )
    block_pages = flat_block_pages.reshape(num_pages + 1, blocks_per_page, -1)[:-1]
    key_pages = key_pages[:-1]
    pos_pages = pos_pages[:-1]
    cache_view = cache_view.replace(
        indexer_key_pages=key_pages,
        mrope_position_pages=pos_pages,
        indexer_block_pages=block_pages,
    )

    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
    q_cos, q_sin = _compute_rotary_cos_sin(rotary, rows.transpose(1, 0)[:, :, None], dtype=jnp.float32)
    q_flat = apply_partial_rope(q.reshape(total, indexer.index_n_heads, -1), q_cos, q_sin)

    def _select_all(_):
        return indexer.select_prefix(logical).indices

    def _rank_blocks(_):
        block_ids = paged_block_topk(
            q_flat,
            block_pages,
            tables,
            req,
            jnp.maximum(logical + 1, 0) // ratio,
            indexer.block_topk,
            precision=indexer.precision,
            kernel_mesh=None,
        )
        expanded = indexer.expand_selection(
            block_ids[:, None],
            block_ids[:, None] >= 0,
            jnp.zeros((1,), jnp.int32),
            logical[:, None],
            valid[:, None],
        )
        return expanded[:, 0]

    selected = jax.lax.cond(
        jnp.all((logical + 1 <= indexer.token_budget) | ~valid),
        _select_all,
        _rank_blocks,
        operand=None,
    )
    return selected[None], cache_view


def qsa_indexer_select(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    cache_view: tp.Any | None,
) -> tuple[Array | None, Array | None, Array | None, tp.Any]:
    """Update QSA indexer state and select visible token indices or boolean mask.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.
        cache_view: Optional :class:`QSACacheView` carrying raw indexer history.

    Returns:
        Tuple ``(selected, mask_sel, score_proxy, cache_view)`` where ``selected``
        holds selected token indices ``[B, Q, budget + ratio - 1]`` on the cached
        path and ``mask_sel`` is a boolean mask ``[B, 1, Q, S]`` on the state-free
        path; exactly one of them is ``None``.
    """
    from easydel.layers.linear_attention import dynamic_update_rows

    batch, seq_len = hidden_states.shape[:2]
    # ``dynamic_init`` represents ordinary padding masks with derived segment IDs
    # *and* a materialized attention mask. Only a caller-built segment-only
    # MaskInfo denotes packed documents; forwarding derived padding segments
    # would incorrectly route normal training into packed-QSA paths.
    explicit_packed_segments = (
        mask_info is not None
        and not getattr(mask_info, "padding_only", False)
        and getattr(mask_info, "_q_segment_ids", None) is not None
    )
    rows_current = position_ids
    if rows_current.ndim == 2:
        rows_current = jnp.broadcast_to(rows_current[None], (3, *rows_current.shape))

    has_state = cache_view is not None and getattr(cache_view, "indexer_key", None) is not None
    if has_state:
        key_buffer = cache_view.indexer_key
        rows_buffer = cache_view.mrope_positions
        visible_buffer = cache_view.indexer_visible
        write_at = cache_view.indexes.astype(jnp.int32)
    else:
        key_buffer = None
        rows_buffer = None
        visible_buffer = None
        write_at = jnp.zeros((batch,), jnp.int32)

    visible_current = None
    if mask_info is not None:
        try:
            q_segment_ids, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            q_segment_ids = None
        if q_segment_ids is not None and q_segment_ids.ndim == 3:
            q_segment_ids = q_segment_ids[:, 0, :]
        if q_segment_ids is not None and q_segment_ids.ndim == 2:
            visible_current = q_segment_ids[:, -seq_len:] >= 0
    if visible_current is None:
        visible_current = jnp.ones((batch, seq_len), jnp.bool_)

    # mRoPE tables over the full position history. The buffer is
    # batch-major [B, 3, S]; the runtime rows are [3, B, T].
    if rows_buffer is not None:
        rows_buffer = dynamic_update_rows(
            rows_buffer,
            rows_current.transpose(1, 0, 2).astype(rows_buffer.dtype),
            write_at,
            axis=1,
        )
        full_rows = rows_buffer.transpose(1, 0, 2)
    else:
        full_rows = rows_current
    cos_q, sin_q = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)

    if visible_buffer is not None:
        visible_buffer = dynamic_update_rows(visible_buffer, visible_current.astype(jnp.bool_), write_at)
        visible = visible_buffer
    else:
        visible = visible_current

    q_indices = write_at[:, None] + jnp.arange(seq_len, dtype=jnp.int32)[None, :]

    if key_buffer is not None:
        q, raw_k_new = indexer.project(hidden_states)
        key_buffer = dynamic_update_rows(key_buffer, raw_k_new.astype(key_buffer.dtype), write_at)
        if seq_len == 1 and cache_view.indexer_block_keys is not None:
            ratio = indexer.compress_ratio
            first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
            first_visible = jnp.where(visible.any(axis=1), first_visible, 0)
            b_open = jnp.maximum(write_at - first_visible, 0) // ratio
            open_start = first_visible + b_open * ratio
            open_rows = jnp.take_along_axis(rows_buffer, open_start[:, None, None], axis=2)
            open_cos, open_sin = _compute_rotary_cos_sin(rotary, open_rows.transpose(1, 0, 2), dtype=jnp.float32)
            selected, block_keys, blocks_complete = indexer.select_step(
                q,
                q_cos=cos_q,
                q_sin=sin_q,
                key_buffer=key_buffer,
                block_keys=cache_view.indexer_block_keys,
                blocks_complete=cache_view.indexer_blocks_complete,
                visible=visible,
                open_cos=open_cos,
                open_sin=open_sin,
                write_at=write_at,
            )
            cache_view = cache_view.replace(
                indexer_key=key_buffer,
                indexer_visible=visible_buffer,
                mrope_positions=rows_buffer,
                indexer_block_keys=block_keys,
                indexer_blocks_complete=blocks_complete,
            )
            return selected, None, None, cache_view
        cos_full, sin_full = _compute_rotary_cos_sin(rotary, full_rows, dtype=jnp.float32)
        selected, seed_keys, seed_complete = indexer.select(
            q,
            key_buffer,
            q_cos=cos_q,
            q_sin=sin_q,
            k_cos=cos_full,
            k_sin=sin_full,
            visible=visible,
            q_indices=q_indices,
            return_blocks=True,
        )
        cache_view = cache_view.replace(
            indexer_key=key_buffer,
            indexer_visible=visible_buffer,
            mrope_positions=rows_buffer,
            indexer_block_keys=seed_keys.astype(cache_view.indexer_block_keys.dtype),
            indexer_blocks_complete=seed_complete,
        )
        return selected, None, None, cache_view

    cos_full, sin_full = _compute_rotary_cos_sin(rotary, full_rows, dtype=jnp.float32)
    q_segment_ids = getattr(mask_info, "_q_segment_ids", None) if explicit_packed_segments else None
    kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None) if explicit_packed_segments else None
    if q_segment_ids is not None and q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    if kv_segment_ids is not None and kv_segment_ids.ndim == 3:
        kv_segment_ids = kv_segment_ids[:, 0, :]
    mask_sel, _, score_proxy = indexer(
        hidden_states,
        q_cos=cos_q,
        q_sin=sin_q,
        k_cos=cos_full,
        k_sin=sin_full,
        cached_raw_k=None,
        visible=visible,
        q_indices=q_indices,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        return_score_proxy=True,
    )
    return None, mask_sel, score_proxy, cache_view


def qsa_indexer_select_block_sparse(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
) -> BlockTopKSelection:
    """Select compact top-k blocks, STE scores, and tails without ``[B, H, Q, K]`` buffers.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.

    Returns:
        :class:`BlockTopKSelection` consumed by :func:`block_sparse_attention`.
    """
    batch, seq_len = hidden_states.shape[:2]
    explicit_packed_segments = (
        mask_info is not None
        and not getattr(mask_info, "padding_only", False)
        and getattr(mask_info, "_q_segment_ids", None) is not None
    )
    rows_current = position_ids
    if rows_current.ndim == 2:
        rows_current = jnp.broadcast_to(rows_current[None], (3, *rows_current.shape))

    visible = None
    if mask_info is not None:
        try:
            q_seg_vis, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            q_seg_vis = None
        if q_seg_vis is not None and q_seg_vis.ndim == 3:
            q_seg_vis = q_seg_vis[:, 0, :]
        if q_seg_vis is not None and q_seg_vis.ndim == 2:
            visible = q_seg_vis[:, -seq_len:] >= 0
    if visible is None:
        visible = jnp.ones((batch, seq_len), jnp.bool_)

    cos_full, sin_full = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)
    q_indices = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch, seq_len))
    q_segment_ids = getattr(mask_info, "_q_segment_ids", None) if explicit_packed_segments else None
    kv_segment_ids = getattr(mask_info, "_kv_segment_ids", None) if explicit_packed_segments else None
    if q_segment_ids is not None and q_segment_ids.ndim == 3:
        q_segment_ids = q_segment_ids[:, 0, :]
    if kv_segment_ids is not None and kv_segment_ids.ndim == 3:
        kv_segment_ids = kv_segment_ids[:, 0, :]
    return indexer.select_block_sparse(
        hidden_states,
        q_cos=cos_full,
        q_sin=sin_full,
        k_cos=cos_full,
        k_sin=sin_full,
        cached_raw_k=None,
        visible=visible,
        q_indices=q_indices,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
    )


def qsa_indexer_bias(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    num_heads: int,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    cache_view: tp.Any | None,
) -> tuple[Array | None, Array | None, tp.Any]:
    """Compute the additive QSA selection bias ``[B, num_heads, Q, K]``.

    Dense fallback path used when ``output_attentions=True``, a dense KV cache
    prefill, or a custom 4-D mask is supplied.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        num_heads: Query head count to broadcast the bias over.
        hidden_states: Input hidden states ``[B, Q, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, Q]`` or ``[3, B, Q]``.
        cache_view: Optional :class:`QSACacheView`.

    Returns:
        Tuple ``(bias, score_proxy, cache_view)``.
    """
    batch = hidden_states.shape[0]
    selected, mask_sel, score_proxy, cache_view = qsa_indexer_select(
        indexer, rotary, hidden_states, mask_info, position_ids, cache_view
    )
    if mask_sel is None:
        mask_sel = indexer.build_mask(selected, cache_view.indexer_key.shape[1])

    # Broadcast to the full head count: the attention kernel's jaxtyping binds
    # num_heads from the bias, and a singleton head axis would clash with
    # returned per-head attention weights.
    bias = jnp.where(mask_sel, 0.0, -jnp.inf).astype(jnp.float32)
    if score_proxy is not None:
        # Zero in the primal, identity in the tangent: preserve exact hard QSA
        # attention while allowing LM gradients into indexer scores.
        bias = bias + ste_score_proxy(score_proxy, mask_sel)
    bias = jnp.broadcast_to(bias, (batch, num_heads, *bias.shape[-2:]))
    return bias, score_proxy, cache_view


def qsa_indexer_distillation_loss(
    indexer: BlockTopKIndexer,
    query_states: Array,
    key_states: Array,
    score_proxy: Array | BlockTopKLazyScores,
    mask_info: MaskInfo | None,
    *,
    softmax_scale: float,
    sinks: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Array:
    """Distil attention mass over the QSA indexer's complete candidate blocks.

    Accepts either a lazy :class:`BlockTopKLazyScores` (zero ``[B, Q, K]`` and
    zero ``[B, Q, max_blocks]`` materialization, supporting both unsegmented
    padding and packed documents) or a legacy 4-D token-expanded ``score_proxy``.

    Args:
        indexer: :class:`BlockTopKIndexer` module.
        query_states: Post-RoPE queries ``[B, Q, H, D]``.
        key_states: Post-RoPE keys ``[B, Q, H_kv, D]``.
        score_proxy: Lazy or dense score proxy emitted by selection.
        mask_info: Optional attention mask/segment metadata.
        softmax_scale: Attention score scale (typically ``head_dim**-0.5``).
        sinks: Optional attention sink logits.
        precision: Matrix multiplication precision hint.

    Returns:
        Scalar unscaled distillation loss.
    """
    batch, seq = query_states.shape[:2]
    ratio = indexer.compress_ratio
    segments = None
    if mask_info is not None:
        try:
            segments, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            pass
    if segments is not None and segments.ndim == 3:
        segments = segments[:, 0, :]
    q_positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))

    if isinstance(score_proxy, BlockTopKLazyScores):
        num_blocks = score_proxy.start_pos.shape[1]
        block_tok_offsets = (
            score_proxy.start_pos[:, :, None] + jnp.arange(ratio, dtype=jnp.int32)[None, None, :]
        ).reshape(batch, num_blocks * ratio)
        safe_offsets = jnp.clip(block_tok_offsets, 0, seq - 1)
        entry_valid = jnp.repeat(score_proxy.complete, ratio, axis=1) & (block_tok_offsets < seq)
        if segments is not None:
            entry_segments = jnp.take_along_axis(segments, safe_offsets, axis=1)
            entry_valid = entry_valid & (entry_segments >= 0)
        else:
            entry_segments = None
        keys = jnp.take_along_axis(key_states, safe_offsets[:, :, None, None], axis=1).transpose(0, 2, 1, 3)
        keys = jnp.repeat(keys, query_states.shape[2] // key_states.shape[2], axis=1)
        return indexer_distillation_loss(
            query_states.transpose(0, 2, 1, 3),
            keys,
            score_proxy,
            scaling=softmax_scale,
            sinks=sinks,
            precision=precision,
            entry_group=ratio,
            entry_valid=entry_valid,
            q_positions=q_positions,
            entry_positions=block_tok_offsets,
            q_segment_ids=segments,
            entry_segment_ids=entry_segments,
        )

    num_blocks = (seq + ratio - 1) // ratio
    visible = jnp.ones((batch, seq), jnp.bool_) if segments is None else segments >= 0
    first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
    offsets = first_visible[:, None] + jnp.arange(seq, dtype=jnp.int32)[None, :]
    safe_offsets = jnp.minimum(offsets, seq - 1)
    entry_valid = (offsets < seq) & jnp.take_along_axis(visible, safe_offsets, axis=1)
    counts = jnp.pad(entry_valid, ((0, 0), (0, num_blocks * ratio - seq))).reshape(batch, num_blocks, ratio)
    complete = jnp.sum(counts, axis=-1) == ratio
    block_start = first_visible[:, None] + jnp.arange(num_blocks, dtype=jnp.int32)[None, :] * ratio
    block_scores = jnp.take_along_axis(score_proxy[:, 0], jnp.minimum(block_start, seq - 1)[:, None, :], axis=2)
    reachable = complete[:, None, :] & (block_start[:, None, :] + ratio - 1 <= q_positions[..., None])
    block_scores = jnp.where(reachable & visible[..., None], block_scores, -jnp.inf)
    keys = jnp.take_along_axis(key_states, safe_offsets[:, :, None, None], axis=1).transpose(0, 2, 1, 3)
    keys = jnp.repeat(keys, query_states.shape[2] // key_states.shape[2], axis=1)
    entry_segments = None if segments is None else jnp.take_along_axis(segments, safe_offsets, axis=1)
    return indexer_distillation_loss(
        query_states.transpose(0, 2, 1, 3),
        keys,
        block_scores,
        scaling=softmax_scale,
        sinks=sinks,
        precision=precision,
        entry_group=ratio,
        entry_valid=entry_valid,
        q_positions=q_positions,
        entry_positions=offsets,
        q_segment_ids=segments,
        entry_segment_ids=entry_segments,
    )


def qsa_write_v3_paged_kv(
    key_states: Array,
    value_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> PagedQSACacheView:
    """Write current KV tokens into ragged-page v3 storage before gathered attention.

    Args:
        key_states: Current post-RoPE keys ``[B, T, H_kv, D]``.
        value_states: Current values ``[B, T, H_kv, D]``.
        cache_view: Paged QSA cache view whose ``kv_pages`` buffer is updated.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).

    Returns:
        Updated :class:`PagedQSACacheView` (unchanged for non-v3 metadata).

    Raises:
        NotImplementedError: If ``cache_view.kv_pages`` is an :class:`ImplicitArray`.
        ValueError: If storage KV-head or head-dim widths cannot accommodate the input.
    """
    from easydel.caching.qsa import paged_qsa_token_map
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    if meta.version != "v3":
        return cache_view
    if isinstance(cache_view.kv_pages, ImplicitArray):
        raise NotImplementedError(
            "Paged-QSA v3 cannot update an implicit quantized KV cache "
            "without preserving its scales; use a concrete narrow dtype or v2"
        )
    total = key_states.shape[0] * key_states.shape[1]
    _, _, physical, offset, valid = paged_qsa_token_map(meta, total, cache_view.indexer_key_pages.shape[0])
    key_pages = cache_view.key_pages
    value_pages = cache_view.value_pages
    drop_page = key_pages.shape[0]
    target_page = jnp.where(valid, physical, drop_page)
    key_flat = key_states.reshape(total, key_states.shape[2], key_states.shape[3])
    value_flat = value_states.reshape(total, value_states.shape[2], value_states.shape[3])
    if key_flat.shape[1] != key_pages.shape[2]:
        if key_pages.shape[2] % key_flat.shape[1] != 0:
            raise ValueError("v3 cache KV-head width must be a multiple of the logical width")
        repeats = key_pages.shape[2] // key_flat.shape[1]
        key_flat = jnp.repeat(key_flat, repeats, axis=1)
        value_flat = jnp.repeat(value_flat, repeats, axis=1)
    # v3 rounds narrow logical head dimensions up to its storage tile.
    # Keep the padded lanes zero and strip them again when gathering.
    if key_flat.shape[-1] > key_pages.shape[-1] or value_flat.shape[-1] > value_pages.shape[-1]:
        raise ValueError("v3 cache head dimension is smaller than the projected KV width")
    key_flat = jnp.pad(key_flat, ((0, 0), (0, 0), (0, key_pages.shape[-1] - key_flat.shape[-1])))
    value_flat = jnp.pad(value_flat, ((0, 0), (0, 0), (0, value_pages.shape[-1] - value_flat.shape[-1])))
    key_pages = key_pages.at[target_page, offset].set(key_flat.astype(key_pages.dtype), mode="drop")
    value_pages = value_pages.at[target_page, offset].set(value_flat.astype(value_pages.dtype), mode="drop")
    if kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1)):
        combined = jnp.concatenate((key_pages, value_pages), axis=-1)
    else:
        combined = jnp.stack((key_pages, value_pages), axis=3)
    return cache_view.replace(kv_pages=combined.reshape(cache_view.kv_pages.shape))


def qsa_gather_attention_constraints(
    selected: Array,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata | None = None,
) -> tuple[Array, Array | None]:
    """Gather request mask and additive-bias constraints in selected-KV coordinates.

    Segment-only masks are gathered without materializing a full Q-by-K mask.
    Explicit pairwise/per-head masks and additive biases retain their head
    dimension. Negative/out-of-range selected slots remain invalid.

    Args:
        selected: Selected logical token indices ``[B, Q, W]``, ``-1``-padded.
        mask_info: Optional effective post-concatenation mask/segment metadata.
        bias: Optional additive attention bias ``[B, H_or_1, Q, K]``.
        cache_metadata: Optional ragged-page metadata for packed-coordinate mapping.

    Returns:
        Tuple ``(valid_mask, gathered_bias)`` where ``valid_mask`` has shape
        ``[B, H_or_1, Q, W]`` and ``gathered_bias`` is ``None`` or float32
        ``[B, H_or_1, Q, W]``.
    """
    batch, queries, width = selected.shape
    valid = (selected >= 0)[:, None]
    rows = jnp.arange(batch)[:, None, None, None]
    query_rows = jnp.arange(queries)[None, None, :, None]

    packed_columns = None
    meta = None
    request_rows = None
    if cache_metadata is not None:
        from easydel.layers.compressed_window import packed_row_of_token

        meta = getattr(cache_metadata, "ragged", None) or cache_metadata
        starts = meta.query_start_loc
        request_rows = packed_row_of_token(starts, jnp.arange(queries, dtype=jnp.int32))
        old_lengths = meta.context_lens[: starts.shape[0] - 1] - (starts[1:] - starts[:-1])
        packed_columns = selected + (starts[request_rows] - old_lengths[request_rows])[None, :, None]

    def columns(length: int) -> tuple[Array, Array]:
        # Paged masks over scheduled tokens use packed coordinates; full-context
        # masks use each request's logical KV coordinates.
        if packed_columns is not None and meta is not None and request_rows is not None and length == queries:
            return packed_columns, packed_columns < meta.query_start_loc[request_rows][None, :, None]
        return selected, jnp.zeros_like(selected, dtype=jnp.bool_)

    def gather(table: Array, history_value: tp.Any) -> tuple[Array, Array, Array]:
        indices, history = columns(table.shape[-1])
        heads = jnp.arange(table.shape[1])[None, :, None, None]
        gathered = table[
            jnp.minimum(rows, table.shape[0] - 1),
            heads,
            jnp.minimum(query_rows, table.shape[2] - 1),
            jnp.clip(indices[:, None], 0, table.shape[3] - 1),
        ]
        return jnp.where(history[:, None], history_value, gathered), indices, history

    if mask_info is not None:
        mask = getattr(mask_info, "_attention_mask", None)
        if mask is not None:
            gathered, indices, history = gather(mask, True)
            valid = valid & (history | (indices < mask.shape[-1]))[:, None] & gathered.astype(jnp.bool_)
        q_segments = getattr(mask_info, "_q_segment_ids", None)
        kv_segments = getattr(mask_info, "_kv_segment_ids", None)
        if q_segments is not None and kv_segments is not None:
            indices, history = columns(kv_segments.shape[-1])
            kv = jnp.take_along_axis(kv_segments[:, None, :], jnp.clip(indices, 0, kv_segments.shape[-1] - 1), axis=-1)
            q = q_segments[:, :queries, None]
            within = history | ((indices >= 0) & (indices < kv_segments.shape[-1]))
            valid = valid & (within & (q >= 0) & (history | (q == kv)))[:, None]
    gathered_bias = None if bias is None else gather(bias, 0.0)[0].astype(jnp.float32)
    if gathered_bias is not None:
        # Bias-only callers can exclude entire rows. Such a row must yield zero
        # rather than a uniform average over forbidden values.
        valid = valid & jnp.isfinite(gathered_bias)
    return jnp.broadcast_to(valid, (batch, valid.shape[1], queries, width)), gathered_bias


def qsa_paged_gather_attention(
    query_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    selected: Array,
    *,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Array:
    """Gather QSA-selected paged KV entries and attend in bounded query chunks.

    Args:
        query_states: Packed post-RoPE queries ``[1, total_tokens, H, D]``.
        cache_view: Paged QSA cache view containing updated ``kv_pages``.
        cache_metadata: Runtime ragged-page metadata (or :class:`OperationsMetadata` wrapper).
        selected: Selected logical token indices ``[1, total_tokens, W]``.
        head_dim: Per-head width (defaults to ``query_states.shape[-1]``).
        num_heads: Total query head count (defaults to ``query_states.shape[2]``).
        softmax_scale: Attention scale factor (defaults to ``head_dim**-0.5``).
        mask_info: Optional effective attention mask/segment constraints.
        bias: Optional additive attention bias.
        precision: Matrix multiplication precision hint.
        chunk_size: Maximum queries attended per loop chunk. Defaults to ``64``.

    Returns:
        Attention outputs of shape ``[1, total_tokens, H, D]``.
    """
    from easydel.caching.qsa import paged_qsa_token_map
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    total = query_states.shape[1]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    if total == 0:
        return jnp.zeros((1, 0, resolved_num_heads, resolved_head_dim), dtype=cache_view.flattened_kv_pages().dtype)

    req, _, _, _, current_valid = paged_qsa_token_map(meta, total, cache_view.indexer_key_pages.shape[0])
    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
    sel = selected[0]
    width = sel.shape[1]
    # Gather interleaved K/V once, then split the selected tensor. Two
    # independent gathers of even/odd cache views cost ~25% more on TPU.
    kv_pages = tp.cast(Array, cache_view.flattened_kv_pages())
    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    kv_heads = kv_pages.shape[2] if pair_in_head_dim else kv_pages.shape[2] // 2
    groups = resolved_num_heads // kv_heads
    keep, selected_bias = qsa_gather_attention_constraints(selected, mask_info, bias, cache_metadata)
    # Retain a singleton mask head until inside each chunk. Broadcasting across
    # all query heads here would create an unnecessary H*Q*W table.
    keep = keep[0].transpose(1, 0, 2)
    if selected_bias is None:
        selected_bias = jnp.zeros((total, 1, width), jnp.float32)
    else:
        selected_bias = selected_bias[0].transpose(1, 0, 2)
    chunk = min(int(chunk_size), total)
    padded = ((total + chunk - 1) // chunk) * chunk
    q = query_states[0].reshape(total, kv_heads, groups, resolved_head_dim)
    q = jnp.pad(q, ((0, padded - total), (0, 0), (0, 0), (0, 0)))
    req = jnp.pad(req, (0, padded - total))
    current_valid = jnp.pad(current_valid, (0, padded - total), constant_values=False)
    sel = jnp.pad(sel, ((0, padded - total), (0, 0)), constant_values=-1)
    output = jnp.zeros((padded, kv_heads, groups, resolved_head_dim), dtype=kv_pages.dtype)
    keep = jnp.pad(keep, ((0, padded - total), (0, 0), (0, 0)), constant_values=False)
    selected_bias = jnp.pad(selected_bias, ((0, padded - total), (0, 0), (0, 0)))

    def _attend_chunk(index: Array, output_buf: Array) -> Array:
        start = index * chunk
        q_chunk = jax.lax.dynamic_slice(q, (start, 0, 0, 0), (chunk, kv_heads, groups, resolved_head_dim))
        req_chunk = jax.lax.dynamic_slice(req, (start,), (chunk,))
        valid_current = jax.lax.dynamic_slice(current_valid, (start,), (chunk,))
        sel_chunk = jax.lax.dynamic_slice(sel, (start, 0), (chunk, width))
        valid = (sel_chunk >= 0) & valid_current[:, None]
        safe = jnp.maximum(sel_chunk, 0)
        logical_page = safe // int(meta.page_size)
        page_offset = safe % int(meta.page_size)
        physical = tables[req_chunk[:, None], jnp.clip(logical_page, 0, tables.shape[1] - 1)]
        physical = jnp.clip(physical, 0, kv_pages.shape[0] - 1)
        kv_sel = kv_pages[physical, page_offset]
        if pair_in_head_dim:
            stored_key_width = cache_view.key_pages.shape[-1]
            key_sel = kv_sel[..., :resolved_head_dim]
            value_sel = kv_sel[..., stored_key_width : stored_key_width + resolved_head_dim]
        else:
            key_sel = kv_sel[:, :, 0::2, :resolved_head_dim]
            value_sel = kv_sel[:, :, 1::2, :resolved_head_dim]
        scores = jnp.einsum(
            "thgd,twhd->thgw",
            q_chunk.astype(jnp.float32),
            key_sel.astype(jnp.float32),
            precision=precision,
        )
        scores = scores * scale
        chunk_keep = jax.lax.dynamic_slice(keep, (start, 0, 0), (chunk, keep.shape[1], width))
        chunk_keep = jnp.broadcast_to(chunk_keep, (chunk, resolved_num_heads, width))
        chunk_keep = chunk_keep.reshape(chunk, kv_heads, groups, width) & valid[:, None, None, :]
        chunk_bias = jax.lax.dynamic_slice(selected_bias, (start, 0, 0), (chunk, selected_bias.shape[1], width))
        chunk_bias = jnp.broadcast_to(chunk_bias, (chunk, resolved_num_heads, width)).reshape(scores.shape)
        scores = jnp.where(chunk_keep, scores + chunk_bias, -1e30)
        probs = jnp.where(chunk_keep, jax.nn.softmax(scores, axis=-1), 0.0)
        out = jnp.einsum("thgw,twhd->thgd", probs.astype(value_sel.dtype), value_sel, precision=precision)
        return jax.lax.dynamic_update_slice(output_buf, out, (start, 0, 0, 0))

    output = jax.lax.fori_loop(0, padded // chunk, _attend_chunk, output)
    return output[:total].reshape(1, total, -1, resolved_head_dim)


def qsa_decode_gather_attention(
    query_states: Array,
    key_states: Array,
    value_states: Array,
    selected: Array,
    *,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Array:
    """Attend only the QSA-selected tokens for a single-token decode step.

    Gathering the bounded ``token_budget + tail`` positions avoids scanning the
    entire dense KV cache or materializing a ``[B, H, 1, S]`` float32 bias.

    Args:
        query_states: Post-RoPE queries ``[B, 1, H, D]``.
        key_states: Full dense key buffer (post-concat) ``[B, S, H_kv, D]``.
        value_states: Full dense value buffer (post-concat) ``[B, S, H_kv, D]``.
        selected: Selected token indices ``[B, 1, W]``, ``-1``-padded.
        head_dim: Per-head width (defaults to ``query_states.shape[-1]``).
        num_heads: Total query head count (defaults to ``query_states.shape[2]``).
        softmax_scale: Attention scale factor (defaults to ``head_dim**-0.5``).
        mask_info: Optional effective post-concatenation mask/segment constraints.
        bias: Optional effective additive bias gathered with selected KV rows.
        precision: Matrix multiplication precision hint.

    Returns:
        Attention output ``[B, 1, H, D]``.
    """
    batch = query_states.shape[0]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)

    sel = selected[:, 0, :]  # [B, W] — decode carries one query per row
    valid = sel >= 0
    safe = jnp.where(valid, sel, 0)
    rows = jnp.arange(batch, dtype=jnp.int32)[:, None]
    key_sel = key_states[rows, safe]  # [B, W, H_kv, D]
    value_sel = value_states[rows, safe]

    kv_heads = key_sel.shape[2]
    groups = resolved_num_heads // kv_heads
    q = query_states[:, 0].reshape(batch, kv_heads, groups, resolved_head_dim)
    scores = jnp.einsum(
        "bhgd,bwhd->bhgw",
        q.astype(jnp.float32),
        key_sel.astype(jnp.float32),
        precision=precision,
    )
    scores = scores * scale
    keep, selected_bias = qsa_gather_attention_constraints(selected, mask_info, bias)
    keep = jnp.broadcast_to(keep, (batch, resolved_num_heads, 1, sel.shape[-1]))
    keep = keep.reshape(batch, kv_heads, groups, sel.shape[-1])
    keep = keep & (sel < key_states.shape[1])[:, None, None]
    if selected_bias is not None:
        selected_bias = jnp.broadcast_to(selected_bias, (batch, resolved_num_heads, 1, sel.shape[-1]))
        scores = scores + selected_bias.reshape(scores.shape)
    scores = jnp.where(keep, scores, -1e30)
    probs = jnp.where(keep, jax.nn.softmax(scores, axis=-1), 0.0)
    out = jnp.einsum("bhgw,bwhd->bhgd", probs.astype(value_sel.dtype), value_sel, precision=precision)
    return out.reshape(batch, 1, -1, resolved_head_dim)


def qsa_prepare_cached_attention(
    indexer: BlockTopKIndexer | None,
    rotary: tp.Any,
    num_heads: int,
    hidden_states: Array,
    mask_info: MaskInfo | None,
    position_ids: Array,
    *,
    mode: tp.Any = None,
    cache_view: tp.Any | None = None,
    cache_metadata: tp.Any | None = None,
    output_attentions: bool = False,
    softmax_aux: Array | None = None,
    sliding_window: int | None = None,
    dropout_prob: float = 0.0,
    indexer_aux_loss_coef: float = 0.0,
) -> QSASelectionState:
    """Route pre-QKV QSA selection across paged, cached-decode, block-sparse, and bias paths.

    Args:
        indexer: :class:`BlockTopKIndexer` module, or ``None`` when QSA is disabled.
        rotary: Rotary embedding helper exposing ``compute_cos_sin(rows, dtype=...)``.
        num_heads: Query head count for the attention layer.
        hidden_states: Layer input hidden states ``[B, T, hidden_dim]``.
        mask_info: Optional attention mask/segment metadata.
        position_ids: Token position IDs ``[B, T]`` or ``[3, B, T]``.
        mode: Runtime execution mode (``MODE_TRAIN``, ``MODE_PREFILL``, ``MODE_DECODE``).
        cache_view: Optional KV/QSA cache view (dense or paged).
        cache_metadata: Optional runtime cache metadata.
        output_attentions: Whether attention weights were requested.
        softmax_aux: Optional attention sink logits.
        sliding_window: Optional sliding-window size.
        dropout_prob: Attention dropout probability.
        indexer_aux_loss_coef: Non-negative indexer distillation loss weight.

    Returns:
        :class:`QSASelectionState` bundling selection artifacts and the updated cache view.

    Raises:
        ValueError: If training with a cache is requested while ``indexer`` is enabled,
            or if paged QSA is invoked without ``cache_metadata``.
        NotImplementedError: If ``output_attentions=True`` is requested with paged QSA.
    """
    sequence_length = hidden_states.shape[1]
    if mode == common_types.MODE_TRAIN and cache_view is not None and indexer is not None:
        raise ValueError(
            "QSA training with a cache is unsupported because hard cached selection "
            "does not carry the indexer score-gradient surrogate; use stateless training"
        )
    is_paged_qsa = _is_paged_qsa_view(cache_view)
    if output_attentions and is_paged_qsa:
        raise NotImplementedError("output_attentions=True is not supported by paged QSA; use a dense cache/backend")

    if indexer is None:
        return QSASelectionState(
            selected=None,
            paged_selected=None,
            block_selection=None,
            indexer_bias=None,
            score_proxy=None,
            cache_view=cache_view,
            indexer_aux_active=False,
        )

    indexer_aux_active = cache_view is None and cache_metadata is None and float(indexer_aux_loss_coef) > 0.0
    has_custom_4d_mask = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is not None
        and not getattr(mask_info, "padding_only", False)
    )
    use_block_sparse_path = (
        cache_view is None
        and not output_attentions
        and softmax_aux is None
        and sliding_window is None
        and not has_custom_4d_mask
        and float(dropout_prob) == 0.0
    )

    selected = None
    paged_selected = None
    block_selection = None
    indexer_bias = None
    score_proxy = None

    if is_paged_qsa:
        if cache_metadata is None:
            raise ValueError("Paged QSA requires RaggedPagesMetadata")
        paged_selected, cache_view = qsa_paged_indexer_select(
            indexer, rotary, hidden_states, position_ids, cache_view, cache_metadata
        )
    elif (
        sequence_length == 1
        and cache_view is not None
        and getattr(cache_view, "indexer_key", None) is not None
        and getattr(cache_view, "indexer_block_keys", None) is not None
        and not output_attentions
    ):
        # Pure decode step: select indices only; the gathered path attends them
        # directly without materializing a full-width bias.
        selected, _, _, cache_view = qsa_indexer_select(
            indexer, rotary, hidden_states, mask_info, position_ids, cache_view
        )
    elif use_block_sparse_path:
        indexer_inputs = jax.lax.stop_gradient(hidden_states) if indexer_aux_active else hidden_states
        block_selection = qsa_indexer_select_block_sparse(indexer, rotary, indexer_inputs, mask_info, position_ids)
        score_proxy = block_selection.lazy_scores
    else:
        indexer_inputs = jax.lax.stop_gradient(hidden_states) if indexer_aux_active else hidden_states
        indexer_bias, score_proxy, cache_view = qsa_indexer_bias(
            indexer, rotary, num_heads, indexer_inputs, mask_info, position_ids, cache_view
        )

    return QSASelectionState(
        selected=selected,
        paged_selected=paged_selected,
        block_selection=block_selection,
        indexer_bias=indexer_bias,
        score_proxy=score_proxy,
        cache_view=cache_view,
        indexer_aux_active=indexer_aux_active,
    )
