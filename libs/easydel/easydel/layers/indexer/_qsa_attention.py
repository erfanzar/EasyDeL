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

"""Shared QSA (Qwen Sparse Attention) selection, paged KV write, and gather attention helpers."""

from __future__ import annotations

import inspect
import math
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
from ._primitives import chunk_bounds, default_positions, pad_axis, slice_dim, ste_score_proxy

if tp.TYPE_CHECKING:
    from easydel.caching import OperationsMetadata, RaggedPagesMetadata
    from easydel.caching.qsa import PagedQSACacheView

__all__ = (
    "QSAPagedContext",
    "QSASelectionState",
    "qsa_decode_gather_attention",
    "qsa_gather_attention_constraints",
    "qsa_indexer_bias",
    "qsa_indexer_distillation_loss",
    "qsa_indexer_select",
    "qsa_indexer_select_block_sparse",
    "qsa_paged_block_gather_attention",
    "qsa_paged_gather_attention",
    "qsa_paged_indexer_select",
    "qsa_paged_indexer_update",
    "qsa_paged_v3_attention",
    "qsa_prepare_cached_attention",
    "qsa_write_v3_paged_kv",
)


class QSAPagedContext(tp.NamedTuple):
    """Deferred paged-QSA selection state allowing under-budget steps to run dense paged attention."""

    all_within_budget: Array
    q: Array
    rows: Array
    tables: Array
    req: Array
    logical: Array
    valid: Array


class QSASelectionState(tp.NamedTuple):
    """Selection outputs produced prior to QKV projection in QSA attention."""

    selected: Array | None
    paged_selected: Array | None
    block_selection: BlockTopKSelection | None
    indexer_bias: Array | None
    score_proxy: Array | BlockTopKLazyScores | None
    cache_view: tp.Any
    indexer_aux_active: bool
    paged_context: QSAPagedContext | None = None


def _constrain_like(arr: Array, template: Array) -> Array:
    """Keep an updated cache buffer on its allocation ``NamedSharding`` so XLA donates it in place."""
    sharding = getattr(template, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding) and not sharding.mesh.empty:
        try:
            return jax.lax.with_sharding_constraint(arr, sharding)
        except Exception:
            return arr
    return arr


def _qsa_indexer_kernel_mesh(indexer: tp.Any, block_pages: Array) -> jax.sharding.Mesh | None:
    """Return a stage ``jax.sharding.Mesh`` for Pallas ``paged_pool_topk`` when ``block_pages`` is replicated on it."""
    mesh_source = getattr(indexer, "mesh_source", None)
    raw_mesh = None if mesh_source is None else getattr(mesh_source, "mesh", mesh_source)
    if raw_mesh is None:
        return None
    from easydel.infra.sharding import resolve_stage_mesh

    stage_mesh = resolve_stage_mesh(raw_mesh, arr=block_pages) or raw_mesh
    jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
    if not isinstance(jax_mesh, jax.sharding.Mesh) or jax_mesh.size <= 1:
        return None
    sharding = getattr(block_pages, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        for axis in sharding.spec:
            if axis is None:
                continue
            for name in axis if isinstance(axis, tuple) else (axis,):
                if name in jax_mesh.shape and int(jax_mesh.shape[name]) > 1:
                    return None
    return jax_mesh


def _has_custom_paged_constraints(mask_info: MaskInfo | None, bias: Array | None = None) -> bool:
    """Return ``True`` when explicit masks, segments, or additive biases disallow the dense v3 fast path."""
    if bias is not None:
        return True
    if mask_info is None:
        return False
    if getattr(mask_info, "_attention_mask", None) is not None and not getattr(mask_info, "padding_only", False):
        return True
    return (
        getattr(mask_info, "_q_segment_ids", None) is not None
        and getattr(mask_info, "_kv_segment_ids", None) is not None
    )


def _is_paged_qsa_view(cache_view: tp.Any) -> bool:
    """Return ``True`` when ``cache_view`` is a paged QSA cache view."""
    if cache_view is None:
        return False
    from easydel.caching import RaggedPagesCacheView
    from easydel.caching.qsa import PagedQSACacheView

    return isinstance(cache_view, PagedQSACacheView) or (
        isinstance(cache_view, RaggedPagesCacheView) and getattr(cache_view, "indexer_key_pages", None) is not None
    )


def _compute_rotary_cos_sin(rotary: tp.Any, rows: Array, *, dtype: jnp.dtype = jnp.float32) -> tuple[Array, Array]:
    """Compute full-width ``(cos, sin)`` from either mRoPE or plain RoPE."""
    if hasattr(rotary, "mrope_section") or "dtype" in inspect.signature(rotary.compute_cos_sin).parameters:
        return rotary.compute_cos_sin(rows, dtype=dtype)
    cos_half, sin_half = rotary.compute_cos_sin(rows[0] if rows.ndim == 3 else rows)
    return (
        jnp.concatenate([cos_half, cos_half], axis=-1).astype(dtype),
        jnp.concatenate([sin_half, sin_half], axis=-1).astype(dtype),
    )


def _squeeze_seg(seg: Array | None) -> Array | None:
    return seg[:, 0, :] if seg is not None and seg.ndim == 3 else seg


def _qsa_prepare_inputs(
    mask_info: MaskInfo | None, position_ids: Array, batch: int, seq_len: int
) -> tuple[Array, Array, Array | None, Array | None]:
    """Resolve 3-row mRoPE positions, current visibility, and explicit packed segment IDs."""
    rows = jnp.broadcast_to(position_ids[None], (3, *position_ids.shape)) if position_ids.ndim == 2 else position_ids
    visible = None
    if mask_info is not None:
        try:
            q_seg_vis, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            q_seg_vis = None
        q_seg_vis = _squeeze_seg(q_seg_vis)
        if q_seg_vis is not None and q_seg_vis.ndim == 2:
            visible = q_seg_vis[:, -seq_len:] >= 0
    if visible is None:
        visible = jnp.ones((batch, seq_len), jnp.bool_)
    explicit_packed = (
        mask_info is not None
        and not getattr(mask_info, "padding_only", False)
        and getattr(mask_info, "_q_segment_ids", None) is not None
    )
    q_seg = _squeeze_seg(getattr(mask_info, "_q_segment_ids", None)) if explicit_packed else None
    kv_seg = _squeeze_seg(getattr(mask_info, "_kv_segment_ids", None)) if explicit_packed else None
    return rows, visible, q_seg, kv_seg


def _qsa_rank_paged_blocks(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    q: Array,
    rows: Array,
    block_pages: Array,
    tables: Array,
    req: Array,
    logical: Array,
    total: int,
    kernel_mesh: jax.sharding.Mesh | None,
) -> Array:
    """Apply query mRoPE and run ``paged_block_topk`` over completed QSA block pages."""
    q_cos, q_sin = _compute_rotary_cos_sin(rotary, rows.transpose(1, 0)[:, :, None], dtype=jnp.float32)
    q_flat = apply_partial_rope(q.reshape(total, indexer.index_n_heads, -1), q_cos, q_sin)
    return paged_block_topk(
        q_flat,
        block_pages,
        tables,
        req,
        jnp.maximum(logical + 1, 0) // indexer.compress_ratio,
        indexer.block_topk,
        precision=indexer.precision,
        kernel_mesh=kernel_mesh,
    )


def qsa_paged_indexer_update(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    position_ids: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> tuple[QSAPagedContext, PagedQSACacheView]:
    """Update physical-page QSA indexer sidecars in place and return deferred selection context."""
    from easydel.caching.qsa import paged_qsa_token_map

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    ratio, page_size = indexer.compress_ratio, int(meta.page_size)
    if page_size % ratio:
        raise ValueError("Paged QSA requires page_size divisible by indexer_compress_ratio")
    total = hidden_states.shape[1]
    key_pages, pos_pages, block_pages = (
        cache_view.indexer_key_pages,
        cache_view.mrope_position_pages,
        cache_view.indexer_block_pages,
    )
    num_pages = key_pages.shape[0]
    req, logical, physical, offset, valid = paged_qsa_token_map(meta, total, num_pages)
    q, raw_k = indexer.project(hidden_states)
    raw_k = raw_k.reshape(total, -1)
    rows = jnp.broadcast_to(position_ids[None], (3, *position_ids.shape)) if position_ids.ndim == 2 else position_ids
    rows = rows.transpose(1, 2, 0).reshape(total, 3)

    target_physical = jnp.where(valid, physical, num_pages)
    safe_physical = jnp.where(valid, physical, 0)
    key_pages = _constrain_like(
        key_pages.at[target_physical, offset].set(raw_k.astype(key_pages.dtype), mode="drop"), key_pages
    )
    pos_pages = _constrain_like(
        pos_pages.at[target_physical, offset].set(rows.astype(jnp.int32), mode="drop"), pos_pages
    )

    group_offset = (offset // ratio) * ratio
    member_keys = key_pages[safe_physical[:, None], group_offset[:, None] + jnp.arange(ratio, dtype=jnp.int32)[None]]
    pooled = indexer.k_layernorm(jnp.mean(member_keys.astype(jnp.float32), axis=1).astype(raw_k.dtype))
    block_cos, block_sin = _compute_rotary_cos_sin(
        rotary, pos_pages[safe_physical, group_offset].T[:, :, None], dtype=jnp.float32
    )
    pooled_rope = apply_partial_rope(pooled[:, None, :], block_cos, block_sin)[:, 0]

    block_page = jnp.where(valid & ((logical + 1) % ratio == 0), physical, num_pages)
    block_pages = _constrain_like(
        block_pages.at[block_page, group_offset // ratio].set(pooled_rope.astype(block_pages.dtype), mode="drop"),
        block_pages,
    )
    cache_view = cache_view.replace(
        indexer_key_pages=key_pages, mrope_position_pages=pos_pages, indexer_block_pages=block_pages
    )
    tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
    ctx = QSAPagedContext(
        all_within_budget=jnp.all((logical + 1 <= indexer.token_budget) | ~valid),
        q=q,
        rows=rows,
        tables=tables,
        req=req,
        logical=logical,
        valid=valid,
    )
    return ctx, cache_view


def qsa_paged_indexer_select(
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    hidden_states: Array,
    position_ids: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> tuple[Array, PagedQSACacheView]:
    """Update physical-page QSA history and select logical token offsets."""
    ctx, cache_view = qsa_paged_indexer_update(indexer, rotary, hidden_states, position_ids, cache_view, cache_metadata)
    total = hidden_states.shape[1]
    block_pages = cache_view.indexer_block_pages
    kernel_mesh = _qsa_indexer_kernel_mesh(indexer, block_pages)

    def _rank_blocks(_):
        block_ids = _qsa_rank_paged_blocks(
            indexer, rotary, ctx.q, ctx.rows, block_pages, ctx.tables, ctx.req, ctx.logical, total, kernel_mesh
        )
        return indexer.expand_selection(
            block_ids[:, None],
            block_ids[:, None] >= 0,
            jnp.zeros((1,), jnp.int32),
            ctx.logical[:, None],
            ctx.valid[:, None],
        )[:, 0]

    selected = jax.lax.cond(
        ctx.all_within_budget, lambda _: indexer.select_prefix(ctx.logical).indices, _rank_blocks, operand=None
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
    """Update QSA indexer state and select visible token indices or boolean mask."""
    from easydel.layers.linear_attention import dynamic_update_rows

    batch, seq_len = hidden_states.shape[:2]
    rows_current, visible_current, q_segment_ids, kv_segment_ids = _qsa_prepare_inputs(
        mask_info, position_ids, batch, seq_len
    )
    has_state = cache_view is not None and getattr(cache_view, "indexer_key", None) is not None
    write_at = cache_view.indexes.astype(jnp.int32) if has_state else jnp.zeros((batch,), jnp.int32)
    cos_q, sin_q = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)
    q_indices = write_at[:, None] + jnp.arange(seq_len, dtype=jnp.int32)[None, :]

    if has_state:
        rows_buffer = dynamic_update_rows(
            cache_view.mrope_positions,
            rows_current.transpose(1, 0, 2).astype(cache_view.mrope_positions.dtype),
            write_at,
            axis=1,
        )
        visible_buffer = dynamic_update_rows(cache_view.indexer_visible, visible_current.astype(jnp.bool_), write_at)
        q, raw_k_new = indexer.project(hidden_states)
        key_buffer = dynamic_update_rows(
            cache_view.indexer_key, raw_k_new.astype(cache_view.indexer_key.dtype), write_at
        )
        if seq_len == 1 and cache_view.indexer_block_keys is not None:
            ratio = indexer.compress_ratio
            first_visible = jnp.where(
                visible_buffer.any(axis=1), jnp.argmax(visible_buffer.astype(jnp.int32), axis=1), 0
            )
            open_start = first_visible + (jnp.maximum(write_at - first_visible, 0) // ratio) * ratio
            open_rows = jnp.take_along_axis(rows_buffer, open_start[:, None, None], axis=2)
            open_cos, open_sin = _compute_rotary_cos_sin(rotary, open_rows.transpose(1, 0, 2), dtype=jnp.float32)
            selected, block_keys, blocks_complete = indexer.select_step(
                q,
                q_cos=cos_q,
                q_sin=sin_q,
                key_buffer=key_buffer,
                block_keys=cache_view.indexer_block_keys,
                blocks_complete=cache_view.indexer_blocks_complete,
                visible=visible_buffer,
                open_cos=open_cos,
                open_sin=open_sin,
                write_at=write_at,
            )
        else:
            cos_full, sin_full = _compute_rotary_cos_sin(rotary, rows_buffer.transpose(1, 0, 2), dtype=jnp.float32)
            selected, block_keys, blocks_complete = indexer.select(
                q,
                key_buffer,
                q_cos=cos_q,
                q_sin=sin_q,
                k_cos=cos_full,
                k_sin=sin_full,
                visible=visible_buffer,
                q_indices=q_indices,
                return_blocks=True,
            )
            block_keys = block_keys.astype(cache_view.indexer_block_keys.dtype)
        cache_view = cache_view.replace(
            indexer_key=key_buffer,
            indexer_visible=visible_buffer,
            mrope_positions=rows_buffer,
            indexer_block_keys=block_keys,
            indexer_blocks_complete=blocks_complete,
        )
        return selected, None, None, cache_view

    mask_sel, _, score_proxy = indexer(
        hidden_states,
        q_cos=cos_q,
        q_sin=sin_q,
        k_cos=cos_q,
        k_sin=sin_q,
        cached_raw_k=None,
        visible=visible_current,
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
    """Select compact top-k blocks, STE scores, and tails without ``[B, H, Q, K]`` buffers."""
    batch, seq_len = hidden_states.shape[:2]
    rows_current, visible, q_segment_ids, kv_segment_ids = _qsa_prepare_inputs(mask_info, position_ids, batch, seq_len)
    cos_full, sin_full = _compute_rotary_cos_sin(rotary, rows_current, dtype=jnp.float32)
    q_indices = default_positions(batch, seq_len)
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
    """Compute the additive QSA selection bias ``[B, num_heads, Q, K]``."""
    batch = hidden_states.shape[0]
    selected, mask_sel, score_proxy, cache_view = qsa_indexer_select(
        indexer, rotary, hidden_states, mask_info, position_ids, cache_view
    )
    if mask_sel is None:
        mask_sel = indexer.build_mask(selected, cache_view.indexer_key.shape[1])
    bias = jnp.where(mask_sel, 0.0, -jnp.inf).astype(jnp.float32)
    if score_proxy is not None:
        bias = bias + ste_score_proxy(score_proxy, mask_sel)
    return jnp.broadcast_to(bias, (batch, num_heads, *bias.shape[-2:])), score_proxy, cache_view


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
    """Distil attention mass over the QSA indexer's complete candidate blocks."""
    batch, seq = query_states.shape[:2]
    ratio = indexer.compress_ratio
    segments = None
    if mask_info is not None:
        try:
            segments, _ = mask_info.get_or_compute_segment_ids()
        except ValueError:
            pass
    segments = _squeeze_seg(segments)
    q_positions = default_positions(batch, seq)

    if isinstance(score_proxy, BlockTopKLazyScores):
        num_blocks = score_proxy.start_pos.shape[1]
        entry_positions = (
            score_proxy.start_pos[:, :, None] + jnp.arange(ratio, dtype=jnp.int32)[None, None, :]
        ).reshape(batch, num_blocks * ratio)
        safe_offsets = jnp.clip(entry_positions, 0, seq - 1)
        entry_valid = jnp.repeat(score_proxy.complete, ratio, axis=1) & (entry_positions < seq)
        entry_segments = None if segments is None else jnp.take_along_axis(segments, safe_offsets, axis=1)
        if entry_segments is not None:
            entry_valid = entry_valid & (entry_segments >= 0)
        score_obj: Array | BlockTopKLazyScores = score_proxy
    else:
        num_blocks = (seq + ratio - 1) // ratio
        visible = jnp.ones((batch, seq), jnp.bool_) if segments is None else segments >= 0
        first_visible = jnp.argmax(visible.astype(jnp.int32), axis=1)
        entry_positions = first_visible[:, None] + jnp.arange(seq, dtype=jnp.int32)[None, :]
        safe_offsets = jnp.minimum(entry_positions, seq - 1)
        entry_valid = (entry_positions < seq) & jnp.take_along_axis(visible, safe_offsets, axis=1)
        complete = (
            jnp.sum(pad_axis(entry_valid, num_blocks * ratio - seq, axis=1).reshape(batch, num_blocks, ratio), axis=-1)
            == ratio
        )
        block_start = first_visible[:, None] + jnp.arange(num_blocks, dtype=jnp.int32)[None, :] * ratio
        block_scores = jnp.take_along_axis(score_proxy[:, 0], jnp.minimum(block_start, seq - 1)[:, None, :], axis=2)
        reachable = complete[:, None, :] & (block_start[:, None, :] + ratio - 1 <= q_positions[..., None])
        score_obj = jnp.where(reachable & visible[..., None], block_scores, -jnp.inf)
        entry_segments = None if segments is None else jnp.take_along_axis(segments, safe_offsets, axis=1)

    keys = jnp.take_along_axis(key_states, safe_offsets[:, :, None, None], axis=1).transpose(0, 2, 1, 3)
    keys = jnp.repeat(keys, query_states.shape[2] // key_states.shape[2], axis=1)
    return indexer_distillation_loss(
        query_states.transpose(0, 2, 1, 3),
        keys,
        score_obj,
        scaling=softmax_scale,
        sinks=sinks,
        precision=precision,
        entry_group=ratio,
        entry_valid=entry_valid,
        q_positions=q_positions,
        entry_positions=entry_positions,
        q_segment_ids=segments,
        entry_segment_ids=entry_segments,
    )


def _pad_last_dim(x: Array, target: int) -> Array:
    if x.shape[-1] > target:
        raise ValueError("v3 cache head dimension is smaller than the projected KV width")
    return pad_axis(x, target - x.shape[-1], axis=-1)


def qsa_write_v3_paged_kv(
    key_states: Array,
    value_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
) -> PagedQSACacheView:
    """Write current KV tokens into ragged-page v3 storage in place before gathered attention."""
    from easydel.caching.qsa import paged_qsa_token_map
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    if meta.version != "v3":
        return cache_view
    kv_pages = cache_view.kv_pages
    if isinstance(kv_pages, ImplicitArray):
        raise NotImplementedError(
            "Paged-QSA v3 cannot update an implicit quantized KV cache "
            "without preserving its scales; use a concrete narrow dtype or v2"
        )
    total, num_pages = key_states.shape[0] * key_states.shape[1], kv_pages.shape[0]
    _, _, physical, offset, valid = paged_qsa_token_map(meta, total, cache_view.indexer_key_pages.shape[0])
    target_page = jnp.where(valid, physical, num_pages)
    key_flat = key_states.reshape(total, key_states.shape[2], key_states.shape[3])
    value_flat = value_states.reshape(total, value_states.shape[2], value_states.shape[3])

    trailing_shape = kv_pages.shape[2:]
    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    flat_head_slots = math.prod(trailing_shape[:-1])
    stored_kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2

    if key_flat.shape[1] != stored_kv_heads:
        if stored_kv_heads % key_flat.shape[1] != 0:
            raise ValueError("v3 cache KV-head width must be a multiple of the logical width")
        repeats = stored_kv_heads // key_flat.shape[1]
        key_flat, value_flat = jnp.repeat(key_flat, repeats, axis=1), jnp.repeat(value_flat, repeats, axis=1)

    if pair_in_head_dim:
        key_flat = _pad_last_dim(key_flat, int(cache_view.metadata.k_headdim))
        value_flat = _pad_last_dim(value_flat, int(cache_view.metadata.v_headdim))
        kv_packed = _pad_last_dim(jnp.concatenate((key_flat, value_flat), axis=-1), trailing_shape[-1]).reshape(
            (total, *trailing_shape)
        )
    else:
        key_flat = _pad_last_dim(key_flat, trailing_shape[-1])
        value_flat = _pad_last_dim(value_flat, trailing_shape[-1])
        kv_packed = jnp.stack((key_flat, value_flat), axis=2).reshape((total, *trailing_shape))

    kv_pages = _constrain_like(
        kv_pages.at[target_page, offset].set(kv_packed.astype(kv_pages.dtype), mode="drop"), kv_pages
    )
    return cache_view.replace(kv_pages=kv_pages)


def qsa_gather_attention_constraints(
    selected: Array,
    mask_info: MaskInfo | None = None,
    bias: Array | None = None,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata | None = None,
) -> tuple[Array, Array | None]:
    """Gather request mask and additive-bias constraints in selected-KV coordinates."""
    batch, queries, width = selected.shape
    valid = (selected >= 0)[:, None]
    rows = jnp.arange(batch)[:, None, None, None]
    query_rows = jnp.arange(queries)[None, None, :, None]

    packed_columns, meta, request_rows = None, None, None
    if cache_metadata is not None:
        from easydel.layers.compressed_window import packed_row_of_token

        meta = getattr(cache_metadata, "ragged", None) or cache_metadata
        starts = meta.query_start_loc
        request_rows = packed_row_of_token(starts, jnp.arange(queries, dtype=jnp.int32))
        old_lengths = meta.context_lens[: starts.shape[0] - 1] - (starts[1:] - starts[:-1])
        packed_columns = selected + (starts[request_rows] - old_lengths[request_rows])[None, :, None]

    def columns(length: int) -> tuple[Array, Array]:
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
        valid = valid & jnp.isfinite(gathered_bias)
    return jnp.broadcast_to(valid, (batch, valid.shape[1], queries, width)), gathered_bias


def _resolve_raw_kv_pages(cache_view: tp.Any) -> Array:
    """Return concrete KV page storage from ``kv_pages`` (zero-copy) or ``flattened_kv_pages()``."""
    raw_kv_pages = getattr(cache_view, "kv_pages", None)
    if raw_kv_pages is None:
        raw_kv_pages = cache_view.flattened_kv_pages()
    return tp.cast(Array, raw_kv_pages.materialize() if isinstance(raw_kv_pages, ImplicitArray) else raw_kv_pages)


def _extract_kv_from_gathered_pages(
    kv_sel: Array,
    *,
    cache_view: PagedQSACacheView,
    pair_in_head_dim: bool,
    resolved_head_dim: int,
    kv_heads: int,
) -> tuple[Array, Array]:
    """Split a gathered ``kv_pages`` slice into ``(key_sel, value_sel)`` of shape ``(..., kv_heads, head_dim)``."""
    lead_shape = kv_sel.shape[:2]
    if pair_in_head_dim:
        stored_key_width = int(cache_view.metadata.k_headdim)
        kv_flat = kv_sel.reshape((*lead_shape, kv_heads, kv_sel.shape[-1]))
        return kv_flat[..., :resolved_head_dim], kv_flat[..., stored_key_width : stored_key_width + resolved_head_dim]
    if kv_sel.ndim == 5 and kv_sel.shape[3] == 2:
        return kv_sel[:, :, :, 0, :resolved_head_dim], kv_sel[:, :, :, 1, :resolved_head_dim]
    kv_flat = kv_sel.reshape((*lead_shape, kv_heads * 2, kv_sel.shape[-1]))
    return kv_flat[:, :, 0::2, :resolved_head_dim], kv_flat[:, :, 1::2, :resolved_head_dim]


def _qsa_attend_gathered(
    q: Array,
    key_sel: Array,
    value_sel: Array,
    keep_mask: Array,
    scale: float,
    *,
    bias: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    cast_qk_to_f32: bool = False,
    out_dtype: jnp.dtype | None = None,
) -> Array:
    """Attend grouped queries ``[N, H_kv, G, D]`` over gathered KV ``[N, W, H_kv, D]``."""
    if cast_qk_to_f32:
        scores = jnp.einsum("nhgd,nwhd->nhgw", q.astype(jnp.float32), key_sel.astype(jnp.float32), precision=precision)
    else:
        scores = jnp.einsum(
            "nhgd,nwhd->nhgw",
            q.astype(key_sel.dtype),
            key_sel,
            precision=precision,
            preferred_element_type=jnp.float32,
        )
    scores = scores * scale
    if bias is not None:
        scores = scores + bias
    scores = jnp.where(keep_mask, scores, -1e30)
    probs = jnp.where(keep_mask, jax.nn.softmax(scores, axis=-1), 0.0)
    einsum_kwargs = {} if cast_qk_to_f32 else {"preferred_element_type": jnp.float32}
    out = jnp.einsum("nhgw,nwhd->nhgd", probs.astype(value_sel.dtype), value_sel, precision=precision, **einsum_kwargs)
    return out if out_dtype is None else out.astype(out_dtype)


def _resolve_paged_geometry(
    query_states: Array,
    cache_view: PagedQSACacheView,
    head_dim: int | None,
    num_heads: int | None,
    softmax_scale: float | None,
) -> tuple[Array, int, int, float, bool, int, int]:
    from easydel.caching.ragged_page.cache import kv_pair_shares_head_dim_axis

    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)
    kv_pages = _resolve_raw_kv_pages(cache_view)
    pair_in_head_dim = kv_pair_shares_head_dim_axis(getattr(getattr(cache_view, "metadata", None), "k_headdim", -1))
    flat_head_slots = math.prod(kv_pages.shape[2:-1])
    kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2
    return (
        kv_pages,
        resolved_head_dim,
        resolved_num_heads,
        scale,
        pair_in_head_dim,
        kv_heads,
        resolved_num_heads // kv_heads,
    )


def _qsa_paged_gather_common(
    query_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    *,
    head_dim: int | None,
    num_heads: int | None,
    softmax_scale: float | None,
    precision: jax.lax.PrecisionLike,
    chunk_size: int,
    prepare_fn: tp.Callable[[tp.Any, Array, int, int, int, int, int], tuple[Array, Array, tp.Callable]],
) -> Array:
    """Shared paged gather-attend driver for token-gathered and block-gathered QSA attention."""
    meta = getattr(cache_metadata, "ragged", None) or cache_metadata
    total = query_states.shape[1]
    kv_pages, r_hd, r_nh, scale, pair_in_hd, kv_heads, groups = _resolve_paged_geometry(
        query_states, cache_view, head_dim, num_heads, softmax_scale
    )
    if total == 0:
        return jnp.zeros((1, 0, r_nh, r_hd), dtype=kv_pages.dtype)

    chunk, pad, num_chunks = chunk_bounds(total, chunk_size)
    padded = total + pad
    q = pad_axis(query_states[0].reshape(total, kv_heads, groups, r_hd), pad, axis=0)
    req_raw, valid_raw, gather_chunk = prepare_fn(meta, kv_pages, total, pad, chunk, kv_heads, groups)
    req = pad_axis(req_raw, pad, axis=0)
    valid = pad_axis(valid_raw, pad, axis=0, constant_values=False)
    output = jnp.zeros((padded, kv_heads, groups, r_hd), dtype=kv_pages.dtype)

    def _compute_chunk(start: Array, output_buf: Array) -> Array:
        q_chunk = slice_dim(q, start, chunk, axis=0)
        req_chunk = slice_dim(req, start, chunk, axis=0)
        valid_chunk = slice_dim(valid, start, chunk, axis=0)
        kv_sel, chunk_keep, chunk_bias = gather_chunk(start, req_chunk, valid_chunk)
        key_sel, value_sel = _extract_kv_from_gathered_pages(
            kv_sel, cache_view=cache_view, pair_in_head_dim=pair_in_hd, resolved_head_dim=r_hd, kv_heads=kv_heads
        )
        out = _qsa_attend_gathered(
            q_chunk,
            key_sel,
            value_sel,
            chunk_keep,
            scale,
            bias=chunk_bias,
            precision=precision,
            out_dtype=output_buf.dtype,
        )
        return jax.lax.dynamic_update_slice(output_buf, out, (start, 0, 0, 0))

    def _attend_chunk(index: Array, output_buf: Array) -> Array:
        start = index * chunk
        valid_chunk = slice_dim(valid, start, chunk, axis=0)
        return jax.lax.cond(jnp.any(valid_chunk), lambda buf: _compute_chunk(start, buf), lambda buf: buf, output_buf)

    output = (
        _attend_chunk(jnp.int32(0), output)
        if num_chunks == 1
        else jax.lax.fori_loop(0, num_chunks, _attend_chunk, output)
    )
    return output[:total].reshape(1, total, -1, r_hd)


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
    """Gather QSA-selected paged KV entries and attend in bounded query chunks."""
    from easydel.caching.qsa import paged_qsa_token_map

    def _prepare(meta, kv_pages, total, pad, chunk, kv_heads, groups):
        req, _, _, _, current_valid = paged_qsa_token_map(meta, total, cache_view.indexer_key_pages.shape[0])
        tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
        sel = pad_axis(selected[0], pad, axis=0, constant_values=-1)
        width, resolved_num_heads, page_size = int(sel.shape[1]), kv_heads * groups, int(meta.page_size)
        keep_raw, bias_raw = qsa_gather_attention_constraints(selected, mask_info, bias, cache_metadata)
        keep = pad_axis(keep_raw[0].transpose(1, 0, 2), pad, axis=0, constant_values=False)
        sel_bias = pad_axis(None if bias_raw is None else bias_raw[0].transpose(1, 0, 2), pad, axis=0)

        def _gather(start: Array, req_chunk: Array, valid_chunk: Array):
            sel_chunk = slice_dim(sel, start, chunk, axis=0)
            safe = jnp.maximum(sel_chunk, 0)
            physical = jnp.clip(
                tables[req_chunk[:, None], jnp.clip(safe // page_size, 0, tables.shape[1] - 1)], 0, kv_pages.shape[0] - 1
            )
            chunk_keep = (
                jnp.broadcast_to(slice_dim(keep, start, chunk, axis=0), (chunk, resolved_num_heads, width)).reshape(
                    chunk, kv_heads, groups, width
                )
                & ((sel_chunk >= 0) & valid_chunk[:, None])[:, None, None, :]
            )
            chunk_bias = (
                None
                if sel_bias is None
                else jnp.broadcast_to(
                    slice_dim(sel_bias, start, chunk, axis=0), (chunk, resolved_num_heads, width)
                ).reshape(chunk, kv_heads, groups, width)
            )
            return kv_pages[physical, safe % page_size], chunk_keep, chunk_bias

        return req, current_valid, _gather

    return _qsa_paged_gather_common(
        query_states,
        cache_view,
        cache_metadata,
        head_dim=head_dim,
        num_heads=num_heads,
        softmax_scale=softmax_scale,
        precision=precision,
        chunk_size=chunk_size,
        prepare_fn=_prepare,
    )


def qsa_paged_block_gather_attention(
    query_states: Array,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    block_ids: Array,
    *,
    req: Array,
    logical: Array,
    valid: Array,
    compress_ratio: int,
    head_dim: int | None = None,
    num_heads: int | None = None,
    softmax_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Array:
    """Gather QSA-selected contiguous KV blocks directly from paged storage and attend."""
    ratio = int(compress_ratio)

    def _prepare(meta, kv_pages, _total, pad, chunk, _kv_heads, _groups):
        blocks_per_page, num_pages = int(meta.page_size) // ratio, kv_pages.shape[0]
        tables = meta.pages_tables.reshape(meta.query_start_loc.shape[0] - 1, -1)
        kv_blocks = kv_pages.reshape((num_pages, blocks_per_page, ratio, *kv_pages.shape[2:]))
        tail_len = (logical + 1) % ratio
        tail_block = jnp.where(valid & (tail_len != 0), (logical + 1) // ratio, -1)
        all_blocks = pad_axis(jnp.concatenate([block_ids, tail_block[:, None]], axis=1), pad, axis=0, constant_values=-1)
        tail_len_p = pad_axis(tail_len, pad, axis=0)
        k_blocks, width = int(block_ids.shape[1]), int(all_blocks.shape[1]) * ratio
        intra_offsets = jnp.arange(ratio, dtype=jnp.int32)[None, :]

        def _gather(start: Array, req_chunk: Array, valid_chunk: Array):
            blk_chunk = slice_dim(all_blocks, start, chunk, axis=0)
            tail_chunk = slice_dim(tail_len_p, start, chunk, axis=0)
            safe_blk = jnp.maximum(blk_chunk, 0)
            physical = jnp.clip(
                tables[req_chunk[:, None], jnp.clip(safe_blk // blocks_per_page, 0, tables.shape[1] - 1)],
                0,
                num_pages - 1,
            )
            kv_sel = kv_blocks[physical, safe_blk % blocks_per_page].reshape((chunk, width, *kv_pages.shape[2:]))
            complete_tok = jnp.broadcast_to(
                ((blk_chunk[:, :k_blocks] >= 0) & valid_chunk[:, None])[:, :, None], (chunk, k_blocks, ratio)
            )
            tail_tok = (blk_chunk[:, k_blocks:] >= 0) & valid_chunk[:, None] & (intra_offsets < tail_chunk[:, None])
            tok_valid = jnp.concatenate([complete_tok.reshape(chunk, k_blocks * ratio), tail_tok], axis=1)
            return kv_sel, tok_valid[:, None, None, :], None

        return req, valid, _gather

    return _qsa_paged_gather_common(
        query_states,
        cache_view,
        cache_metadata,
        head_dim=head_dim,
        num_heads=num_heads,
        softmax_scale=softmax_scale,
        precision=precision,
        chunk_size=chunk_size,
        prepare_fn=_prepare,
    )


def qsa_paged_v3_attention(
    *,
    indexer: BlockTopKIndexer,
    rotary: tp.Any,
    attention_performer: tp.Any,
    query_states: Array,
    key_states: Array,
    value_states: Array,
    mode: tp.Any,
    cache_view: PagedQSACacheView,
    cache_metadata: RaggedPagesMetadata | OperationsMetadata,
    paged_context: QSAPagedContext,
    head_dim: int,
    num_heads: int,
    softmax_scale: float | None = None,
    mask_info: MaskInfo | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    softmax_aux: Array | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> tuple[Array, PagedQSACacheView]:
    """Run v3 paged QSA attention with a dense ``ragged_page_attention_v3`` fast path under budget."""
    out_dtype = query_states.dtype
    total = query_states.shape[1]
    kernel_mesh = _qsa_indexer_kernel_mesh(indexer, cache_view.indexer_block_pages)

    def _dense_rpa_branch(operand):
        q_b, k_b, v_b, kv_pages_b, *_ = operand
        attentions = attention_performer.forward(
            query_states=q_b,
            key_states=k_b,
            value_states=v_b,
            mode=mode,
            bias=None,
            cache_metadata=cache_metadata,
            cache_view=cache_view.replace(kv_pages=kv_pages_b),
            init_bias=None,
            mask_info=mask_info,
            causal=causal,
            sliding_window=sliding_window,
            softmax_aux=softmax_aux,
            precision=precision,
        )
        updated_kv = kv_pages_b if attentions.cache_view is None else attentions.cache_view.kv_pages
        return attentions.attention_outputs.astype(out_dtype), updated_kv

    def _sparse_qsa_branch(operand):
        q_b, k_b, v_b, kv_pages_b, block_pages_b, q_idx_b, rows_b, tables_b, req_b, logical_b, valid_b = operand
        block_ids = _qsa_rank_paged_blocks(
            indexer, rotary, q_idx_b, rows_b, block_pages_b, tables_b, req_b, logical_b, total, kernel_mesh
        )
        branch_view = qsa_write_v3_paged_kv(k_b, v_b, cache_view.replace(kv_pages=kv_pages_b), cache_metadata)
        attn_out = qsa_paged_block_gather_attention(
            q_b,
            branch_view,
            cache_metadata,
            block_ids,
            req=req_b,
            logical=logical_b,
            valid=valid_b,
            compress_ratio=indexer.compress_ratio,
            head_dim=head_dim,
            num_heads=num_heads,
            softmax_scale=softmax_scale,
            precision=precision,
            chunk_size=chunk_size,
        )
        return attn_out.astype(out_dtype), branch_view.kv_pages

    operand = (
        query_states,
        key_states,
        value_states,
        cache_view.kv_pages,
        cache_view.indexer_block_pages,
        paged_context.q,
        paged_context.rows,
        paged_context.tables,
        paged_context.req,
        paged_context.logical,
        paged_context.valid,
    )
    attn_output, updated_kv_pages = jax.lax.cond(
        paged_context.all_within_budget, _dense_rpa_branch, _sparse_qsa_branch, operand
    )
    return attn_output, cache_view.replace(kv_pages=updated_kv_pages)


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
    """Attend only the QSA-selected tokens for a single-token decode step."""
    batch = query_states.shape[0]
    resolved_head_dim = int(query_states.shape[-1] if head_dim is None else head_dim)
    resolved_num_heads = int(query_states.shape[2] if num_heads is None else num_heads)
    scale = resolved_head_dim**-0.5 if softmax_scale is None else float(softmax_scale)

    sel = selected[:, 0, :]
    safe = jnp.where(sel >= 0, sel, 0)
    rows = jnp.arange(batch, dtype=jnp.int32)[:, None]
    key_sel, value_sel = key_states[rows, safe], value_states[rows, safe]
    kv_heads = key_sel.shape[2]
    groups = resolved_num_heads // kv_heads
    q = query_states[:, 0].reshape(batch, kv_heads, groups, resolved_head_dim)

    keep, selected_bias = qsa_gather_attention_constraints(selected, mask_info, bias)
    keep = (
        jnp.broadcast_to(keep, (batch, resolved_num_heads, 1, sel.shape[-1])).reshape(
            batch, kv_heads, groups, sel.shape[-1]
        )
        & (sel < key_states.shape[1])[:, None, None]
    )
    if selected_bias is not None:
        selected_bias = jnp.broadcast_to(selected_bias, (batch, resolved_num_heads, 1, sel.shape[-1])).reshape(
            batch, kv_heads, groups, sel.shape[-1]
        )
    out = _qsa_attend_gathered(
        q, key_sel, value_sel, keep, scale, bias=selected_bias, precision=precision, cast_qk_to_f32=True
    )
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
    causal: bool = True,
) -> QSASelectionState:
    """Route pre-QKV QSA selection across paged, cached-decode, block-sparse, and bias paths."""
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
        return QSASelectionState(None, None, None, None, None, cache_view, False)

    indexer_aux_active = cache_view is None and cache_metadata is None and float(indexer_aux_loss_coef) > 0.0
    has_custom_4d_mask = (
        mask_info is not None
        and getattr(mask_info, "_attention_mask", None) is not None
        and not getattr(mask_info, "padding_only", False)
    )
    use_block_sparse = (
        cache_view is None
        and not output_attentions
        and softmax_aux is None
        and sliding_window is None
        and not has_custom_4d_mask
        and float(dropout_prob) == 0.0
    )

    selected = paged_selected = paged_context = block_selection = indexer_bias = score_proxy = None
    if is_paged_qsa:
        if cache_metadata is None:
            raise ValueError("Paged QSA requires RaggedPagesMetadata")
        meta = getattr(cache_metadata, "ragged", None) or cache_metadata
        use_deferred_v3 = (
            getattr(meta, "version", None) == "v3"
            and getattr(meta, "request_distribution", None) is not None
            and softmax_aux is None
            and sliding_window is None
            and causal
            and not _has_custom_paged_constraints(mask_info)
            and not isinstance(getattr(cache_view, "kv_pages", None), ImplicitArray)
        )
        if use_deferred_v3:
            paged_context, cache_view = qsa_paged_indexer_update(
                indexer, rotary, hidden_states, position_ids, cache_view, cache_metadata
            )
        else:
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
        selected, _, _, cache_view = qsa_indexer_select(
            indexer, rotary, hidden_states, mask_info, position_ids, cache_view
        )
    elif use_block_sparse:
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
        paged_context=paged_context,
    )
