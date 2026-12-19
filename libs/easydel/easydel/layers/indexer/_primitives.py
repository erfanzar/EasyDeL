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

"""Shared selection primitives and pure array helpers for sparse-attention indexers.

Everything here is jit-safe, fixed-shape, and free of ``easydel.operations`` top-level imports.
"""

from __future__ import annotations

import math
import typing as tp

import jax
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

__all__ = (
    "CompactLayout",
    "SegmentPoolLayout",
    "compact_valid_layout",
    "indices_to_bool_mask",
    "is_vacuous_selection",
    "mask_to_indices",
    "permute_tokens",
    "resolve_cache_starts",
    "segment_pool_layout",
    "segment_pool_max_documents",
    "ste_score_proxy",
    "topk_select",
    "topk_selection_mask",
    "visible_causal_mask",
)


def pad_axis(arr: Array | None, pad: int, axis: int = 1, constant_values: tp.Any = 0) -> Array | None:
    """Pad ``arr`` at the tail of ``axis`` by ``pad`` when ``arr is not None`` and ``pad > 0``."""
    if arr is None or pad <= 0:
        return arr
    axis = axis if axis >= 0 else arr.ndim + axis
    widths = [(0, pad if i == axis else 0) for i in range(arr.ndim)]
    return jnp.pad(arr, widths, constant_values=constant_values)


def slice_dim(arr: Array | None, start: Array, size: int, axis: int = 1) -> Array | None:
    """``jax.lax.dynamic_slice_in_dim`` when ``arr is not None``, else ``None``."""
    return None if arr is None else jax.lax.dynamic_slice_in_dim(arr, start, size, axis=axis)


def default_positions(batch: int, length: int, offset: int = 0) -> Array:
    """Broadcast ``offset + arange(length)`` to ``[batch, length]`` as ``int32``."""
    return jnp.broadcast_to((offset + jnp.arange(length, dtype=jnp.int32))[None, :], (batch, length))


def resolve_auxiliary_cache_visibility(
    cache_view: tp.Any,
    index_mask: tp.Any,
    mask_info: tp.Any,
    cache_metadata: tp.Any,
    causal: bool,
) -> tuple[Array | None, Array, Array | None, Array, Array]:
    """Resolve ``(pairwise_mask, q_valid, key_valid, segment_ids, key_segment_ids)`` for auxiliary cache views."""
    segment_ids, key_segment_ids = index_mask.get_or_compute_segment_ids()
    if mask_needs_pairwise(index_mask, mask_info, causal):
        pairwise_mask = index_mask._attention_mask.astype(jnp.bool_)
        q_valid = jnp.any(pairwise_mask, axis=(1, 3))
        key_valid = jnp.any(pairwise_mask[:, 0], axis=-2)
        return pairwise_mask, q_valid, key_valid, segment_ids, key_segment_ids
    q_valid, key_valid = segment_ids >= 0, key_segment_ids >= 0
    starts = resolve_cache_starts(cache_view, cache_metadata)
    if starts is not None:
        if index_mask.q_positions is not None:
            q_valid = q_valid & (index_mask.q_positions >= starts[:, None])
        if index_mask.kv_positions is not None:
            key_valid = key_valid & (index_mask.kv_positions >= starts[:, None])
    return None, q_valid, key_valid, segment_ids, key_segment_ids


def extract_ragged_page_args(
    hidden_states: Array, q_resid: Array | None, cache_metadata: tp.Any
) -> tuple[Array, Array | None, Array, Array, Array, Array]:
    """Flatten ``[B, S, D]`` inputs and cast ragged-page cache metadata arrays to ``int32``."""
    from easydel.operations.kernels.multi_latent_ragged_page_attention import _resolve_distribution

    tokens = hidden_states.shape[0] * hidden_states.shape[1]
    return (
        hidden_states.reshape(tokens, hidden_states.shape[-1]),
        None if q_resid is None else q_resid.reshape(tokens, q_resid.shape[-1]),
        jnp.asarray(cache_metadata.pages_tables, jnp.int32),
        jnp.asarray(cache_metadata.context_lens, jnp.int32),
        jnp.asarray(cache_metadata.query_start_loc, jnp.int32),
        _resolve_distribution(cache_metadata)[..., 2],
    )


def chunk_bounds(length: int, chunk_size: int) -> tuple[int, int, int]:
    """Return ``(chunk, pad, num_chunks)`` tiling ``length`` with ``chunk_size``."""
    chunk = min(max(1, int(chunk_size)), length)
    pad = (-length) % chunk
    return chunk, pad, (length + pad) // chunk


def run_chunk_scan(num_chunks: int, chunk_fn: tp.Callable[[Array], tp.Any]) -> tp.Any:
    """Invoke ``chunk_fn`` directly for 1 chunk, or scan over ``arange(num_chunks)``."""
    if num_chunks == 1:
        return chunk_fn(jnp.int32(0)), False
    _, out = jax.lax.scan(lambda _, idx: (None, chunk_fn(idx)), None, jnp.arange(num_chunks, dtype=jnp.int32))
    return out, True


def mask_needs_pairwise(mask: tp.Any, mask_info: tp.Any, causal: bool) -> bool:
    """Return ``True`` when ``mask`` carries explicit non-padding pairwise constraints."""
    if getattr(mask, "_attention_mask", None) is None:
        return False
    incoming_custom = getattr(mask_info, "_attention_mask", None) is not None and not getattr(
        mask_info, "padding_only", False
    )
    return bool(
        not causal
        or getattr(mask, "sliding_window_baked_in", False)
        or getattr(mask, "chunked_mask_baked_in", False)
        or getattr(mask, "token_type_ids_baked_in", False)
        or incoming_custom
    )


def score_head_dots(
    query: Array,
    keys: Array,
    *,
    weights: Array | None = None,
    scale: float = 1.0,
    activation: str = "relu",
    scale_after_relu: bool = False,
    weight_einsum: bool = False,
    precision: tp.Any = None,
) -> Array:
    """Compute head-reduced ``[B, S, T]`` fp32 scores from ``q [B, S, H, D]`` and ``k [B, T, D]``."""
    dots = jnp.einsum("bshd,btd->bsht", query.astype(jnp.float32), keys.astype(jnp.float32), precision=precision)
    if scale_after_relu:
        if activation == "relu":
            dots = jax.nn.relu(dots)
        if scale != 1.0:
            dots = dots * scale
    else:
        if scale != 1.0:
            dots = dots * scale
        if activation == "relu":
            dots = jax.nn.relu(dots)
    if weights is None:
        return jnp.sum(dots, axis=2)
    if weight_einsum:
        return jnp.einsum("bsht,bsh->bst", dots, weights, precision=precision)
    return jnp.sum(dots * weights[..., None], axis=2)


def gated_pool_summary(
    keys: Array,
    gates: Array,
    ape: Array,
    valid: Array | None = None,
    *,
    axis: int = 2,
    key_dtype: tp.Any = None,
) -> Array:
    """Compute softmax-gated learned pool summaries over ``axis``."""
    logits = gates.astype(jnp.float32) + ape
    if valid is not None:
        logits = jnp.where(valid[..., None], logits, -1e30)
    probs = jnp.nan_to_num(jax.nn.softmax(logits, axis=axis), nan=0.0)
    out = jnp.sum(probs * keys.astype(jnp.float32), axis=axis)
    return out.astype(keys.dtype if key_dtype is None else key_dtype)


def pad_selection_width(selected: Array, width: int) -> Array:
    """Truncate or right-pad the last axis of ``selected`` to ``width`` with ``-1``."""
    cur = selected.shape[-1]
    if cur > width:
        return selected[..., :width].astype(jnp.int32)
    if cur < width:
        widths = [(0, 0)] * (selected.ndim - 1) + [(0, width - cur)]
        selected = jnp.pad(selected, widths, constant_values=-1)
    return selected.astype(jnp.int32)


def compute_tail_indices(q_idx: Array, seg_start: Array, q_live: Array, ratio: int) -> tuple[Array, Array]:
    """Return ``(tail_indices [..., max(ratio - 1, 0)], tail_start [...])`` for incomplete trailing blocks."""
    rel_q = q_idx - seg_start
    n_complete = jnp.where(q_live, (rel_q + 1) // ratio, 0)
    tail_start = seg_start + n_complete * ratio
    tail = tail_start[..., None] + jnp.arange(max(ratio - 1, 0), dtype=jnp.int32)
    tail_valid = (tail <= q_idx[..., None]) & q_live[..., None]
    return jnp.where(tail_valid, tail, -1), tail_start


def resolve_cache_starts(cache_view: tp.Any, cache_metadata: tp.Any) -> Array | None:
    """Resolve effective cache ``starts`` from metadata or view without materializing masks."""
    meta = getattr(cache_metadata, "transformer", None) if cache_metadata is not None else None
    if meta is None:
        meta = cache_metadata
    starts = getattr(meta, "starts", None) if meta is not None else None
    if starts is None:
        starts = getattr(cache_view, "starts", None)
    return None if starts is None else jnp.asarray(starts, dtype=jnp.int32)


def visible_causal_mask(
    q_length: int,
    kv_length: int,
    key_valid: Bool[Array, "batch kv"] | None = None,
) -> Bool[Array, "batch q kv"]:
    """Combine causal visibility with optional key validity."""
    kv_positions = jnp.arange(kv_length)
    q_positions = kv_length - q_length + jnp.arange(q_length)
    causal = kv_positions[None, None, :] <= q_positions[None, :, None]
    if key_valid is None:
        return jnp.broadcast_to(causal, (1, q_length, kv_length))
    return causal & key_valid[:, None, :]


def topk_select(
    scores: Float[Array, "batch q n"],
    k: int,
    invalid_value: float | None = None,
    valid: Bool[Array, "batch q n"] | None = None,
) -> Int[Array, "batch q k"]:
    """Top-k over the last axis with ``-1`` padding for invalid picks."""
    k = min(k, scores.shape[-1])
    _, idx = jax.lax.top_k(scores, k)
    if valid is not None:
        idx = jnp.where(jnp.take_along_axis(valid.astype(jnp.bool_), idx, axis=-1), idx, -1)
    elif invalid_value is not None:
        idx = jnp.where(jnp.take_along_axis(scores, idx, axis=-1) > invalid_value, idx, -1)
    return idx.astype("i4")


def topk_selection_mask(
    scores: Float[Array, "... n"],
    values: Float[Array, "... k"],
    indices: Int[Array, "... k"],
) -> Bool[Array, "... n"]:
    """Convert a ``lax.top_k`` selection to a boolean mask without scatter."""
    from easydel.operations.kernels._mask_info import topk_selection_mask as selection_mask

    return selection_mask(scores=scores, values=values, indices=indices)


def mask_to_indices(mask: Bool[Array, "... n"], k: int) -> Int[Array, "... k"]:
    """Compact a boolean selection into ``-1``-padded indices in ascending order without a sort."""
    if k < 0:
        raise ValueError("Selection width must be non-negative.")
    shape, width = mask.shape[:-1], mask.shape[-1]
    rows = math.prod(shape)
    flat = mask.reshape(rows, width).astype(jnp.bool_)
    slot = jnp.where(flat, jnp.cumsum(flat, axis=-1, dtype=jnp.int32) - 1, k)
    index = jnp.broadcast_to(jnp.arange(width, dtype=jnp.int32), flat.shape)
    out = jnp.full((rows, k), -1, dtype=jnp.int32)
    out = out.at[jnp.arange(rows)[:, None], slot].set(index, mode="drop")
    return out.reshape(*shape, k)


def indices_to_bool_mask(
    topk_indices: Int[Array, "batch q k"],
    kv_length: int,
    *,
    clip_upper: bool = True,
) -> Bool[Array, "batch q kv"]:
    """Expand ``-1``-padded selected indices into a dense boolean mask via one scatter."""
    if clip_upper:
        safe = jnp.where(topk_indices >= 0, jnp.clip(topk_indices, 0, kv_length - 1), kv_length)
    else:
        safe = jnp.where((topk_indices >= 0) & (topk_indices < kv_length), topk_indices, kv_length)
    shape = topk_indices.shape[:-1]
    rows = math.prod(shape)
    flat = safe.reshape(rows, topk_indices.shape[-1])
    mask = jnp.zeros((rows, kv_length + 1), dtype=jnp.bool_)
    mask = mask.at[jnp.arange(rows)[:, None], flat].set(True)
    return mask[:, :kv_length].reshape(*shape, kv_length)


def ste_score_proxy(
    score_proxy: Float[Array, "..."],
    selected: Bool[Array, "..."] | Int[Array, "..."],
) -> Float[Array, "..."]:
    """Straight-through score surrogate: zero in the primal, identity in the tangent on selected entries."""
    gate = score_proxy - jax.lax.stop_gradient(score_proxy)
    return jnp.where(selected, gate, 0.0)


def is_vacuous_selection(index_topk: int, n_slots: int) -> bool:
    """Return ``True`` when ``index_topk >= n_slots`` so no candidate can be excluded."""
    return index_topk >= n_slots


class CompactLayout(tp.NamedTuple):
    """Valid-first token order of every row (see :func:`compact_valid_layout`)."""

    order: Array
    inverse: Array
    rank: Array
    identity: Array

    def gather(self, x: Array) -> Array:
        """``x[b, order[b, j]]`` along axis 1, skipped via ``lax.cond`` when ``identity``."""
        return jax.lax.cond(
            self.identity,
            lambda rows: rows,
            lambda rows: permute_tokens(rows, self.order, self.inverse),
            x,
        )


def compact_valid_layout(valid: Bool[Array, "batch seq"]) -> CompactLayout:
    """Build valid-first token permutation, inverse, and compact ranks for each row."""
    seq_len = valid.shape[1]
    is_valid = valid.astype(jnp.int32)
    is_pad = 1 - is_valid
    valid_through = jnp.cumsum(is_valid, axis=1)
    pad_through = jnp.cumsum(is_pad, axis=1)
    before_valid = valid_through - is_valid
    before_pad = pad_through - is_pad
    num_valid = valid_through[:, -1:]
    inverse = jnp.where(is_valid > 0, before_valid, num_valid + before_pad).astype(jnp.int32)
    slots = jnp.arange(seq_len, dtype=jnp.int32)
    identity = jnp.all(inverse == slots[None, :])

    def search(counts):
        valid_counts, pad_counts, n_valid = counts
        first_valid = jax.vmap(lambda c: jnp.searchsorted(c, slots, side="right", method="scan"))(valid_counts)
        first_pad = jax.vmap(lambda c, n: jnp.searchsorted(c, slots - n, side="right", method="scan"))(
            pad_counts, n_valid[:, 0]
        )
        order = jnp.where(slots[None, :] < n_valid, first_valid, first_pad)
        return jnp.clip(order, 0, seq_len - 1).astype(jnp.int32)

    order = jax.lax.cond(
        identity,
        lambda counts: jnp.broadcast_to(slots[None, :], counts[0].shape),
        search,
        (valid_through, pad_through, num_valid),
    )
    rank = jnp.where(is_valid > 0, before_valid, -1).astype(jnp.int32)
    return CompactLayout(order=order, inverse=inverse, rank=rank, identity=identity)


def segment_pool_max_documents(seq_len: int) -> int:
    """Documents per row a :func:`segment_pool_layout` key grid holds: one per 128 tokens, at least 64."""
    return max(int(seq_len) // 128, 64)


@jax.custom_vjp
def _segment_pool_gather(order: Array, rank: Array, x: Array) -> Array:
    """Gather ``x[b, order[b, g]]`` with an exact gather-by-``rank`` reverse-mode VJP."""
    out = jax.vmap(lambda row, i: jnp.take(row, i, axis=0))(x, jnp.maximum(order, 0))
    filled = (order >= 0).reshape(order.shape + (1,) * (x.ndim - 2))
    return jnp.where(filled, out, jnp.zeros((), out.dtype))


def _segment_pool_gather_fwd(order: Array, rank: Array, x: Array):
    return _segment_pool_gather(order, rank, x), (order.shape, rank)


def _segment_pool_gather_bwd(residuals, dy: Array):
    order_shape, rank = residuals
    dx = jax.vmap(lambda drow, i: jnp.take(drow, i, axis=0))(dy, jnp.maximum(rank, 0))
    valid_r = (rank >= 0).reshape(rank.shape + (1,) * (dy.ndim - 2))
    dx = jnp.where(valid_r, dx, jnp.zeros((), dx.dtype))
    return (jnp.zeros(order_shape, dtype=jax.dtypes.float0), jnp.zeros(rank.shape, dtype=jax.dtypes.float0), dx)


_segment_pool_gather.defvjp(_segment_pool_gather_fwd, _segment_pool_gather_bwd)


class SegmentPoolLayout(tp.NamedTuple):
    """Packed documents on a pool-aligned key grid (see :func:`segment_pool_layout`)."""

    order: Array
    rank: Array
    key_segments: Array
    query_segments: Array
    overflow: Array

    def gather(self, x: Array) -> Array:
        """``x[b, order[b, g]]`` along axis 1, zeros in empty slots."""
        return _segment_pool_gather(self.order, self.rank, x)


def segment_pool_layout(
    segment_ids: Int[Array, "batch seq"],
    kpool: int,
    max_documents: int | None = None,
) -> SegmentPoolLayout:
    """Lay packed documents out on a key grid where every document starts on a pool boundary."""
    segment_ids = jnp.asarray(segment_ids, jnp.int32)
    batch, seq = segment_ids.shape
    kpool = int(kpool)
    if max_documents is None:
        max_documents = segment_pool_max_documents(seq)
    grid = -(-(seq + (kpool - 1) * max(int(max_documents) - 1, 0)) // kpool) * kpool
    valid = segment_ids >= 0
    base = compact_valid_layout(valid)
    cseg = jnp.take_along_axis(segment_ids, base.order, axis=1)
    slots = jnp.arange(seq, dtype=jnp.int32)[None, :]
    cvalid = slots < jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32)
    edge = jnp.full((batch, 1), -2, jnp.int32)
    prev = jnp.concatenate([edge, cseg[:, :-1]], axis=1)
    nxt = jnp.concatenate([cseg[:, 1:], edge], axis=1)
    nxt_valid = jnp.concatenate([cvalid[:, 1:], jnp.zeros((batch, 1), jnp.bool_)], axis=1)
    start = cvalid & (cseg != prev)
    end = cvalid & (~nxt_valid | (nxt != cseg))
    doc_start = jax.lax.cummax(jnp.where(start, slots, 0), axis=1)
    pad = jnp.where(end, (-(slots - doc_start + 1)) % kpool, 0).astype(jnp.int32)
    gpos = slots + jnp.cumsum(pad, axis=1, dtype=jnp.int32) - pad
    fits = cvalid & (gpos < grid)
    target = jnp.where(fits, gpos, grid)
    scatter = jax.vmap(lambda t, v: jnp.full((grid,), -1, jnp.int32).at[t].set(v, mode="drop"))
    order = scatter(target, base.order)
    key_segments = scatter(target, cseg)
    rank = jnp.where(valid, jnp.take_along_axis(jnp.where(fits, gpos, -1), base.inverse, axis=1), -1).astype(jnp.int32)
    query_segments = jnp.where(rank >= 0, segment_ids, -1)
    overflow = jnp.sum(cvalid & ~fits, axis=1, dtype=jnp.int32)
    return SegmentPoolLayout(
        order=order, rank=rank, key_segments=key_segments, query_segments=query_segments, overflow=overflow
    )


def permute_tokens(x: Array, order: Int[Array, "batch seq"], inverse: Int[Array, "batch seq"]) -> Array:
    """``out[b, j] = x[b, order[b, j]]`` along axis 1 with gather-only reverse-mode AD."""

    def take(rows: Array, index: Array) -> Array:
        return jnp.take_along_axis(rows, index.reshape(index.shape + (1,) * (rows.ndim - 2)), axis=1)

    return jax.lax.custom_linear_solve(
        lambda permuted: take(permuted, inverse),
        x,
        solve=lambda _, rows: take(rows, order),
        transpose_solve=lambda _, rows: take(rows, inverse),
    )
