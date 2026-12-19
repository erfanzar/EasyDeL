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

"""The unified dynamic sparse-attention indexer module."""

from __future__ import annotations

import typing as tp
from functools import partial

import jax
import spectrax as spx
from ejkernel.modules import pack_pool_bits  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float
from spectrax.common_types import Replicated

from easydel.infra.sequence_packing import document_segment_ids, pairwise_attention_mask_from_mask_info
from easydel.infra.sharding import sharding_for_layout
from easydel.layers.linears import ColumnParallelLinear

from ._config import IndexerConfig, IndexerKind
from ._distill import indexer_distillation_loss
from ._paged import paged_pool_select
from ._primitives import (
    CompactLayout,
    SegmentPoolLayout,
    chunk_bounds,
    compact_valid_layout,
    default_positions,
    extract_ragged_page_args,
    gated_pool_summary,
    indices_to_bool_mask,
    pad_axis,
    pad_selection_width,
    resolve_auxiliary_cache_visibility,
    resolve_cache_starts,
    score_head_dots,
    slice_dim,
    visible_causal_mask,
)
from ._rope import apply_indexer_rope, truncate_cos_sin
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec, top_k_indices
from ._shared_key import fused_head_scores

if tp.TYPE_CHECKING:
    from ejkernel.types import MaskInfo

__all__ = ("IndexerLayerNorm", "IndexerOutput", "SparseIndexer")
_resolve_cache_starts = resolve_cache_starts


def _binary_search_1d_tails(
    compact_indices: Array,
    compact_kpos: Array,
    compact_seg: Array | None,
    q_positions: Array,
    q_valid: Array,
    q_segment_ids: Array | None,
    kpool: int,
) -> Array:
    """Compute trailing incomplete-pool token indices in ``O(B * Q * log K)`` without ``[B, Q, K]``."""
    batch, kv_len = compact_indices.shape
    q_len = q_positions.shape[1]
    max_tail = kpool - 1
    if max_tail <= 0:
        return jnp.zeros((batch, q_len, 0), dtype=jnp.int32)
    if kv_len == 0:
        return jnp.full((batch, q_len, max_tail), -1, dtype=jnp.int32)

    in_compact = compact_indices >= 0
    b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
    steps = kv_len.bit_length()
    has_seg = compact_seg is not None and q_segment_ids is not None

    def _bsearch(pred: tp.Callable[[Array, Array], Array]) -> Array:
        lo = jnp.zeros((batch, q_len), dtype=jnp.int32)
        hi = jnp.full((batch, q_len), kv_len, dtype=jnp.int32)
        for _ in range(steps):
            mid = (lo + hi) >> 1
            safe_mid = jnp.minimum(mid, kv_len - 1)
            cond = (mid < kv_len) & in_compact[b_idx, safe_mid] & pred(mid, safe_mid)
            lo = jnp.where(cond, mid + 1, lo)
            hi = jnp.where(cond, hi, mid)
        return lo

    def _le_pred(_mid: Array, safe_mid: Array) -> Array:
        m_pos = compact_kpos[b_idx, safe_mid]
        if not has_seg:
            return m_pos <= q_positions
        m_seg = compact_seg[b_idx, safe_mid]
        return (m_seg < q_segment_ids) | ((m_seg == q_segment_ids) & (m_pos <= q_positions))

    right = _bsearch(_le_pred)
    if has_seg:
        left = _bsearch(lambda _mid, safe_mid: compact_seg[b_idx, safe_mid] < q_segment_ids)
        q_ok = q_valid & (q_positions >= 0) & (q_segment_ids >= 0)
    else:
        left = jnp.zeros((batch, q_len), dtype=jnp.int32)
        q_ok = q_valid & (q_positions >= 0)

    visible_count = jnp.where(q_ok, jnp.maximum(right - left, 0), 0)
    tail_count = visible_count % kpool
    tail_start = right - tail_count
    offsets = jnp.arange(max_tail, dtype=jnp.int32)[None, None, :]
    tail_ranks = tail_start[..., None] + offsets
    gathered = compact_indices[b_idx[..., None], jnp.clip(tail_ranks, 0, kv_len - 1)]
    tail_valid = (
        q_ok[..., None] & (offsets < tail_count[..., None]) & (tail_ranks >= left[..., None]) & (tail_ranks < kv_len)
    )
    return jnp.where(tail_valid, gathered, -1).astype(jnp.int32)


class _PoolLazyScores(tp.NamedTuple):
    """Lazy Q-tiled pool scores satisfying :class:`LazyIndexerScores`."""

    query: Array
    head_weights: Array | None
    pool_keys: Array
    pool_valid: Array
    pool_end: Array
    pool_seg: Array
    q_positions: Array
    query_segment_ids: Array
    softmax_scale: float
    n_heads: int
    precision: tp.Any = None

    def pad_rows(self, pad: int) -> _PoolLazyScores:
        if pad <= 0:
            return self
        return self._replace(
            query=pad_axis(self.query, pad, axis=1),
            head_weights=pad_axis(self.head_weights, pad, axis=1),
            q_positions=pad_axis(self.q_positions.astype(jnp.int32), pad, axis=1, constant_values=-1),
            query_segment_ids=pad_axis(self.query_segment_ids.astype(jnp.int32), pad, axis=1, constant_values=-1),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        q_slice = slice_dim(self.query, start, size)
        w_slice = slice_dim(self.head_weights, start, size)
        scores = score_head_dots(
            q_slice,
            self.pool_keys,
            weights=None if w_slice is None else w_slice * (self.n_heads**-0.5),
            scale=self.softmax_scale,
            activation="relu",
            weight_einsum=True,
            precision=self.precision,
        )
        q_pos, q_seg = slice_dim(self.q_positions, start, size), slice_dim(self.query_segment_ids, start, size)
        reachable = (
            self.pool_valid[:, None, :]
            & (self.pool_end[:, None, :] <= q_pos[:, :, None])
            & (self.pool_seg[:, None, :] == q_seg[:, :, None])
            & (q_seg[:, :, None] >= 0)
        )
        return jnp.where(reachable, scores, -jnp.inf)


class IndexerLayerNorm(spx.Module):
    """Standard LayerNorm with HF-compatible ``weight``/``bias`` parameters."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        self.hidden_size = hidden_size
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        replicated_sharding = sharding_for_layout(Replicated)
        self.weight = spx.Parameter(jnp.ones((hidden_size,), dtype=param_dtype), sharding=replicated_sharding)
        self.bias = spx.Parameter(jnp.zeros((hidden_size,), dtype=param_dtype), sharding=replicated_sharding)

    def forward(self, hidden_states: Float[Array, "... hidden_size"]) -> Float[Array, "... hidden_size"]:
        """Apply LayerNorm in fp32 and return in the input dtype."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(jnp.float32)
        mean = jnp.mean(hidden_states, axis=-1, keepdims=True)
        variance = jnp.mean((hidden_states - mean) ** 2, axis=-1, keepdims=True)
        normed = (hidden_states - mean) * jax.lax.rsqrt(variance + self.eps)
        out = normed * self.weight.value.astype(jnp.float32) + self.bias.value.astype(jnp.float32)
        return out.astype(input_dtype)

    __call__ = forward


class IndexerOutput(tp.NamedTuple):
    """Everything an indexer can hand back to its attention layer."""

    topk_indices: Array
    packed_state: Array | None = None
    score_proxy: Array | None = None
    topk_mask: Array | None = None

    @property
    def selection(self) -> IndexerSelection:
        """Common attention-consumer view, without changing the cache tuple."""
        return IndexerSelection(self.topk_indices, self.score_proxy, self.topk_mask)


def _causal_1d_visibility(
    q_pos: Array,
    k_pos: Array,
    q_valid: Array,
    k_valid: Array,
    q_seg: Array | None = None,
    k_seg: Array | None = None,
) -> Array:
    """Build ``[B, Q, K]`` causal/valid/segment visibility from 1-D metadata."""
    vis = (
        (k_pos[:, None, :] <= q_pos[:, :, None])
        & (k_pos[:, None, :] >= 0)
        & (q_pos[:, :, None] >= 0)
        & q_valid[..., None]
        & k_valid[:, None, :]
    )
    if q_seg is not None and k_seg is not None:
        vis = vis & (q_seg[:, :, None] == k_seg[:, None, :])
    return vis


class SparseIndexer(BaseIndexer):
    """GLM-style token and learned-pool indexer strategies."""

    def __init__(
        self,
        config: IndexerConfig,
        layer_idx: int = 0,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.softmax_scale = self.head_dim**-0.5
        self._packed_dim = (
            self.head_dim
            if config.packed_state == "keys"
            else (2 * self.head_dim + 1 if config.packed_state == "key_gate_valid" else 0)
        )

        column_linear = partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.wq_b = column_linear(config.q_input_dim, self.n_heads * self.head_dim)
        self.wk = column_linear(config.hidden_size, self.head_dim)
        self.k_norm = IndexerLayerNorm(
            self.head_dim, eps=config.norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        if config.head_reduction == "weighted":
            self.weights_proj = column_linear(config.hidden_size, self.n_heads)

        if config.kind == IndexerKind.POOL:
            from easydel.infra.utils import ArrayParam

            self.index_kpool = config.kpool_size
            self.index_kpool_always_select_tail = config.select_tail
            self.index_kpool_compress_ape = ArrayParam.bound(
                shape=(config.kpool_size, self.head_dim), dtype=param_dtype, init_method="zeros", key=rngs.param
            )
            self.index_kpool_compress_gate = ArrayParam.bound(
                shape=(self.head_dim, config.hidden_size), dtype=param_dtype, init_method="ones", key=rngs.param
            )

    @property
    def selection_spec(self) -> SelectionSpec:
        """Static ranked/output units; learned pools expand to token offsets."""
        return SelectionSpec("block" if self.config.kind == IndexerKind.POOL else "token", "token")

    @property
    def packed_state_dim(self) -> int:
        """Width of the per-token packed state (0 when stateless)."""
        return self._packed_dim

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Float[Array, "batch seq q_input_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq"] | None = None,
        cached_packed: Float[Array, "batch cached_seq packed"] | None = None,
        position_ids: Array | None = None,
        frequencies: Float[Array, "batch seq 2 rotary"] | None = None,
        pairwise_mask: Array | None = None,
        prev_topk_indices: Array | None = None,
        *,
        cache_positions: Array | None = None,
        key_valid_mask: Array | None = None,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        ordered_1d: bool = False,
        compute_mask: bool = True,
    ) -> IndexerOutput:
        """Score candidates and return the top-k selection."""
        if prev_topk_indices is not None:
            return IndexerOutput(topk_indices=prev_topk_indices, packed_state=None, score_proxy=None)

        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)

        if cache_positions is not None:
            if cached_packed is None or self.config.packed_state == "none":
                raise ValueError("cache_positions requires preallocated cached_packed storage.")
            if cache_positions.shape != (batch_size, seq_len):
                raise ValueError("cache_positions must have shape [batch, seq].")
            if self.config.packed_state == "keys" and key_valid_mask is None:
                raise ValueError("Indexed keys-only storage requires a full key_valid_mask.")

        query, key, gate_scores = self._project(hidden_states, q_resid, frequencies, position_ids)
        packed_state = self._pack_state(key, gate_scores, attention_mask, cached_packed, cache_positions)
        if key_segment_ids is None and segment_ids is not None and cached_packed is None:
            key_segment_ids = segment_ids
        if query_positions is None:
            query_positions = cache_positions
        return self.select_from_state(
            hidden_states,
            query,
            packed_state,
            attention_mask=attention_mask,
            pairwise_mask=pairwise_mask,
            key_states=key,
            key_valid_mask=key_valid_mask,
            query_positions=query_positions,
            key_positions=key_positions,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=ordered_1d,
            compute_mask=compute_mask,
        )

    def project_state(
        self,
        hidden_states: Array,
        q_resid: Array | None = None,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        frequencies: Array | None = None,
    ) -> tuple[Array, Array]:
        """Project current queries and packed features for an external cache update."""
        if self.config.packed_state == "none":
            raise ValueError("project_state requires a stateful packed layout.")
        if attention_mask is None:
            attention_mask = jnp.ones(hidden_states.shape[:2], dtype=jnp.bool_)
        query, key, gates = self._project(hidden_states, q_resid, frequencies, position_ids)
        return query, self._pack_state(key, gates, attention_mask, None)

    def select_from_state(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array | None,
        *,
        attention_mask: Array | None = None,
        pairwise_mask: Array | None = None,
        key_states: Array | None = None,
        key_valid_mask: Array | None = None,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        ordered_1d: bool = False,
        compute_mask: bool = True,
    ) -> IndexerOutput:
        """Rank an externally aligned indexer state without updating it again."""
        batch_size, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
        key = key_states
        if packed_state is None and key is None:
            raise ValueError("select_from_state requires packed_state or stateless key_states.")
        kv_len = key.shape[1] if packed_state is None else packed_state.shape[1]
        if key_valid_mask is not None:
            if key_valid_mask.shape != (batch_size, kv_len):
                raise ValueError("key_valid_mask must cover the full post-update indexer storage.")
            key_valid_mask = key_valid_mask.astype(jnp.bool_)
            if self.config.packed_state == "key_gate_valid":
                packed_state = packed_state.at[..., -1].set(key_valid_mask.astype(packed_state.dtype))
        if (segment_ids is None) != (key_segment_ids is None):
            raise ValueError("Segmented indexing requires both segment_ids and full key_segment_ids.")
        if segment_ids is not None:
            if segment_ids.shape != (batch_size, seq_len) or key_segment_ids.shape != (batch_size, kv_len):
                raise ValueError("Segment identities must match current queries and full post-update storage.")
            attention_mask = attention_mask & (segment_ids >= 0)

        has_explicit_1d = any(v is not None for v in (key_valid_mask, query_positions, key_positions, segment_ids))
        use_default_positions = query_positions is None and key_positions is None
        eff_q_pos, eff_k_pos, eff_k_valid = query_positions, key_positions, key_valid_mask
        if self.config.kind == IndexerKind.POOL or has_explicit_1d:
            eff_q_pos = (
                default_positions(batch_size, seq_len, kv_len - seq_len)
                if eff_q_pos is None
                else jnp.asarray(eff_q_pos, dtype=jnp.int32)
            )
            eff_k_pos = (
                default_positions(batch_size, kv_len) if eff_k_pos is None else jnp.asarray(eff_k_pos, dtype=jnp.int32)
            )
            if eff_k_valid is None:
                eff_k_valid = (
                    packed_state[..., -1] >= 0.5
                    if self.config.packed_state == "key_gate_valid"
                    else (attention_mask if kv_len == seq_len else jnp.ones((batch_size, kv_len), dtype=jnp.bool_))
                )

        def _build_dense_visibility() -> Array:
            return _causal_1d_visibility(eff_q_pos, eff_k_pos, attention_mask, eff_k_valid, segment_ids, key_segment_ids)

        topk_mask = None
        if self.config.kind == IndexerKind.POOL:
            if pairwise_mask is not None:
                mask = pairwise_mask[:, 0] if pairwise_mask.ndim == 4 else pairwise_mask
                if mask.dtype != jnp.bool_:
                    mask = jnp.isfinite(mask) & (mask > jnp.finfo(mask.dtype).min)
                topk_indices, topk_mask = self._select_pool(
                    hidden_states, query, packed_state, attention_mask, _build_dense_visibility() & mask, key_segment_ids
                )
            else:
                topk_indices, topk_mask = self._select_pool_1d(
                    hidden_states,
                    query,
                    packed_state,
                    attention_mask,
                    query_positions=eff_q_pos,
                    key_positions=eff_k_pos,
                    key_valid_mask=eff_k_valid,
                    segment_ids=segment_ids,
                    key_segment_ids=key_segment_ids,
                    positions_are_default=use_default_positions,
                    ordered_1d=ordered_1d,
                    compute_mask=compute_mask,
                    build_dense_visibility=_build_dense_visibility,
                )
            score_proxy = None
        else:
            if has_explicit_1d and pairwise_mask is not None:
                visibility = _build_dense_visibility()
                mask = pairwise_mask[:, 0] if pairwise_mask.ndim == 4 else pairwise_mask
                pairwise_mask = mask & visibility if mask.dtype == jnp.bool_ else jnp.where(visibility, mask, -jnp.inf)
            use_1d = has_explicit_1d and pairwise_mask is None
            topk_indices, score_proxy = self._select_token(
                hidden_states,
                query,
                key,
                packed_state,
                attention_mask,
                pairwise_mask,
                query_positions=eff_q_pos if use_1d else None,
                key_positions=eff_k_pos if use_1d else None,
                key_valid_mask=eff_k_valid if use_1d else None,
                segment_ids=segment_ids if use_1d else None,
                key_segment_ids=key_segment_ids if use_1d else None,
            )

        if self.config.stop_gradient:
            topk_indices = jax.lax.stop_gradient(topk_indices)
            score_proxy = None
        topk_indices = checkpoint_name(topk_indices, "indexer_topk")
        if topk_mask is not None:
            topk_mask = checkpoint_name(topk_mask, "indexer_topk")
        return IndexerOutput(
            topk_indices=topk_indices, packed_state=packed_state, score_proxy=score_proxy, topk_mask=topk_mask
        )

    @property
    def selection_chunk_size(self) -> int:
        """Tokens per selected id of :meth:`select_with_pages`: the pool size for ``pool``, else 1."""
        return self.config.kpool_size if self.config.kind == IndexerKind.POOL else 1

    @property
    def supports_pool_training(self) -> bool:
        """Whether :meth:`select_pools_chunked` (the ``dsa_pool_training`` selection) is available."""
        return self.config.kind == IndexerKind.POOL and self.config.packed_state == "key_gate_valid"

    def select_uncached(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
        mask_info: MaskInfo,
    ) -> IndexerSelection:
        """Selection for a call without a cache: the keys are the current tokens."""
        q_len = hidden_states.shape[1]
        pairwise = pairwise_attention_mask_from_mask_info(mask_info, q_len, q_len)
        segment_ids, key_segment_ids = document_segment_ids(mask_info, pairwise)
        return self(
            hidden_states,
            q_resid=q_resid,
            attention_mask=mask_info.q_attention_mask[:, :q_len].astype(jnp.bool_),
            position_ids=position_ids,
            frequencies=frequencies,
            pairwise_mask=pairwise,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=pairwise is None,
            compute_mask=False,
        ).selection

    def select_with_cache(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        mask_info: MaskInfo,
        cache_metadata: tp.Any,
        *,
        causal: bool,
        mode: tp.Any,
        runtime_sharding_resolver: tp.Any,
    ) -> tuple[IndexerSelection, tp.Any]:
        """Selection over a transformer cache, storing this step's packed state in its auxiliary channel."""

        def update(states, view):
            return view.update_auxiliary(
                states,
                mask_info,
                cache_metadata,
                causal=causal,
                mode=mode,
                runtime_sharding_resolver=runtime_sharding_resolver,
            )

        bsz, q_len, _ = hidden_states.shape
        _, current_mask, _ = update(jnp.zeros((bsz, q_len, self.packed_state_dim), jnp.float32), cache_view)
        _, q_mask, _, _, _ = resolve_auxiliary_cache_visibility(
            cache_view, current_mask, mask_info, cache_metadata, causal
        )
        query, packed = self.project_state(
            hidden_states, q_resid=q_resid, attention_mask=q_mask, position_ids=position_ids, frequencies=frequencies
        )
        packed_states, index_mask, cache_view = update(packed, cache_view)
        pairwise_mask, _, key_valid_mask, segment_ids, key_segment_ids = resolve_auxiliary_cache_visibility(
            cache_view, index_mask, mask_info, cache_metadata, causal
        )
        output = self.select_from_state(
            hidden_states,
            query,
            packed_states,
            attention_mask=q_mask,
            pairwise_mask=pairwise_mask,
            key_valid_mask=None if pairwise_mask is not None else key_valid_mask,
            query_positions=index_mask.q_positions,
            key_positions=index_mask.kv_positions,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
            ordered_1d=pairwise_mask is None,
            compute_mask=False,
        )
        return output.selection, cache_view

    def select_with_pages(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        cache_metadata: tp.Any,
    ) -> tuple[Array, tp.Any]:
        """Pool selection over an MLA ragged-pages cache with indexer pages (:func:`~._paged.paged_pool_select`)."""
        del frequencies
        if self.config.rope_style != "none":
            raise ValueError("Paged pool selection supports indexers with rope_style='none' only.")
        h_flat, q_flat, tables, lens, qsl, nseq = extract_ragged_page_args(hidden_states, q_resid, cache_metadata)
        selected, token_pages, pool_pages = paged_pool_select(
            self,
            h_flat,
            q_flat,
            cache_view.indexer_token_pages,
            cache_view.indexer_pool_pages,
            tables,
            lens,
            qsl,
            nseq,
            constrain_rows=cache_view.constrain_indexer_rows,
            constrain_pages=cache_view.constrain_indexer_pages,
            kernel_mesh=cache_view.indexer_kernel_mesh(),
            dp_sharding=cache_view.indexer_dp_sharding(),
            constrain_heads=getattr(cache_view, "constrain_indexer_heads", None),
        )
        return selected, cache_view.replace(indexer_token_pages=token_pages, indexer_pool_pages=pool_pages)

    def distillation_loss(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        attention_query: Array,
        attention_key: Array,
        visibility: Array | None,
        query_segment_ids: Array,
        key_segment_ids: Array,
        *,
        scaling: float,
        sinks: Array | None = None,
        position_ids: Array | None = None,
        frequencies: Array | None = None,
        q_positions: Array | None = None,
        key_positions: Array | None = None,
    ) -> Array:
        """Indexer warm-up loss: dense attention mass distilled onto the scored, complete pools."""
        if self.config.kind != IndexerKind.POOL:
            raise ValueError("SparseIndexer.distillation_loss supports the pool strategy only.")
        hidden_states, attention_query, attention_key = jax.lax.stop_gradient(
            (hidden_states, attention_query, attention_key)
        )
        q_resid = None if q_resid is None else jax.lax.stop_gradient(q_resid)
        kpool = self.config.kpool_size
        batch, seq_len = hidden_states.shape[:2]

        valid = key_segment_ids >= 0 if visibility is None else jnp.any(visibility, axis=1)
        query, packed = self.project_state(
            hidden_states, q_resid=q_resid, attention_mask=valid, position_ids=position_ids, frequencies=frequencies
        )
        eff_q_pos = (
            default_positions(batch, seq_len) if q_positions is None else jnp.asarray(q_positions, dtype=jnp.int32)
        )
        eff_k_pos = (
            default_positions(batch, packed.shape[1])
            if key_positions is None
            else jnp.asarray(key_positions, dtype=jnp.int32)
        )

        if visibility is None:
            pool_keys, members, pool_valid = self._pooled_states(packed, key_segment_ids)
            safe_members = jnp.maximum(members, 0)
            pool_end = jnp.max(jnp.take_along_axis(eff_k_pos[:, None, :], safe_members, axis=2), axis=-1)
            pool_seg = jnp.take_along_axis(key_segment_ids, safe_members[..., -1], axis=1)
            head_weights = (
                None if self.config.head_reduction == "uniform" else self.weights_proj(hidden_states).astype(jnp.float32)
            )
            lazy_scores = _PoolLazyScores(
                query=query.astype(jnp.float32),
                head_weights=head_weights,
                pool_keys=pool_keys.astype(jnp.float32),
                pool_valid=pool_valid,
                pool_end=pool_end,
                pool_seg=pool_seg,
                q_positions=eff_q_pos,
                query_segment_ids=query_segment_ids,
                softmax_scale=self.softmax_scale,
                n_heads=self.n_heads,
                precision=self.precision,
            )
            indices = safe_members.reshape(batch, -1)
            entries = jnp.take_along_axis(attention_key, indices[..., None, None], axis=1).transpose(0, 2, 1, 3)
            return indexer_distillation_loss(
                attention_query.transpose(0, 2, 1, 3),
                entries,
                lazy_scores,
                scaling=scaling,
                sinks=sinks,
                entry_group=kpool,
                entry_valid=jnp.repeat(pool_valid, kpool, axis=-1),
                q_positions=eff_q_pos,
                entry_positions=jnp.repeat(pool_end, kpool, axis=-1),
                q_segment_ids=query_segment_ids,
                entry_segment_ids=jnp.repeat(pool_seg, kpool, axis=-1),
                precision=self.precision,
            )

        def query_loss(inputs):
            hidden, projected, target_query, visible, q_pos, q_seg = inputs
            local = packed.at[..., -1].set(visible.astype(packed.dtype))
            pool_keys, members, pool_valid = self._pooled_states(local, key_segment_ids)
            scores = score_head_dots(
                projected[:, None],
                pool_keys,
                weights=self._scaled_head_weights(hidden[:, None]),
                scale=self.softmax_scale,
                activation="relu",
                weight_einsum=True,
                precision=self.precision,
            )
            scores = jnp.where(pool_valid[:, None], scores, -jnp.inf)
            indices = jnp.maximum(members.reshape(members.shape[0], -1), 0)
            entries = jnp.take_along_axis(attention_key, indices[..., None, None], axis=1).transpose(0, 2, 1, 3)
            loss = indexer_distillation_loss(
                target_query[:, :, None, :],
                entries,
                scores,
                scaling=scaling,
                sinks=sinks,
                entry_group=kpool,
                entry_valid=jnp.repeat(pool_valid, kpool, axis=-1),
                q_positions=q_pos[:, None],
                entry_positions=jnp.take_along_axis(eff_k_pos, indices, axis=1),
                q_segment_ids=q_seg[:, None],
                entry_segment_ids=jnp.take_along_axis(key_segment_ids, indices, axis=1),
                precision=self.precision,
                block_q=1,
            )
            count = jnp.sum(jnp.any(pool_valid, axis=-1), dtype=jnp.float32)
            return loss * count, count

        sums, counts = jax.lax.map(
            query_loss,
            tuple(
                jnp.swapaxes(x, 0, 1)
                for x in (hidden_states, query, attention_query, visibility, eff_q_pos, query_segment_ids)
            ),
        )
        return jnp.sum(sums) / jnp.maximum(jnp.sum(counts), 1.0)

    def _project(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Array | None,
        frequencies: Array | None,
        position_ids: Array | None,
    ) -> tuple[Array, Array, Array | None]:
        """Project hidden states / residual into indexer queries, keys, and optional gate scores."""
        batch_size, seq_len, _ = hidden_states.shape
        if self.config.query_source == "q_lora":
            if q_resid is None:
                raise ValueError("IndexerConfig.query_source='q_lora' requires q_resid.")
            q_input = q_resid
        else:
            q_input = hidden_states

        query = self.wq_b(q_input).reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        key = self.k_norm(self.wk(hidden_states))

        if self.config.rope_style != "none" and frequencies is not None:
            freqs = frequencies[position_ids] if position_ids is not None else frequencies
            cos, sin = jnp.split(freqs.astype(jnp.float32), 2, axis=-1)
            style = self.config.rope_style
            if style == "interleaved":
                requested_width = self.head_dim if self.config.rope_dim is None else self.config.rope_dim
                trunc_width = min(requested_width, self.head_dim, 2 * cos.shape[-1]) // 2
            else:
                trunc_width = self.config.rope_dim
            cos_t, sin_t = truncate_cos_sin(cos, sin, trunc_width)
            query = apply_indexer_rope(query, cos_t[:, :, None, :], sin_t[:, :, None, :], style=style)
            key = apply_indexer_rope(key, cos_t, sin_t, style=style)

        gate_scores = None
        if self.config.packed_state == "key_gate_valid":
            gate_scores = jnp.einsum(
                "bsh,gh->bsg",
                hidden_states.astype(jnp.float32),
                self.index_kpool_compress_gate.value.astype(jnp.float32),
                precision=self.precision,
            )
        return query, key, gate_scores

    def _pack_state(
        self,
        key: Float[Array, "batch seq head_dim"],
        gate_scores: Array | None,
        attention_mask: Bool[Array, "batch seq"],
        cached_packed: Array | None,
        cache_positions: Array | None = None,
    ) -> Array | None:
        """Append current state or update explicitly indexed fixed-capacity rows."""
        if self.config.packed_state == "none":
            return None
        current = (
            key
            if self.config.packed_state == "keys"
            else jnp.concatenate(
                [key, gate_scores.astype(key.dtype), attention_mask.astype(key.dtype)[..., None]], axis=-1
            )
        )
        if cache_positions is not None:
            capacity = cached_packed.shape[1]
            slots = jnp.where(
                attention_mask & (cache_positions >= 0) & (cache_positions < capacity), cache_positions, capacity
            )
            return jax.vmap(lambda old, pos, new: old.at[pos].set(new, mode="drop"))(
                cached_packed, slots, current.astype(cached_packed.dtype)
            )
        return jnp.concatenate([cached_packed, current], axis=1) if cached_packed is not None else current

    def _scaled_head_weights(
        self,
        hidden_states: Float[Array, "batch seq hidden"] | None,
        head_weights: Float[Array, "batch seq heads"] | None = None,
    ) -> Float[Array, "batch seq heads"] | None:
        if self.config.head_reduction == "uniform":
            return None
        raw = self.weights_proj(hidden_states).astype(jnp.float32) if head_weights is None else head_weights
        return raw * (self.n_heads**-0.5)

    def _uses_fused_scoring(self, query: Array) -> bool:
        """Whether this call scores through the ``indexer_scores`` operation (opt-in, multi-query calls only)."""
        return self.config.scoring_kernel == "pallas" and query.shape[1] > 1

    def _score_candidates(
        self,
        query: Float[Array, "batch seq heads head_dim"],
        keys: Float[Array, "batch n head_dim"],
        hidden_states: Float[Array, "batch seq hidden"] | None = None,
        *,
        mesh_source: object | None = None,
        head_weights: Float[Array, "batch seq heads"] | None = None,
    ) -> Float[Array, "batch seq n"]:
        """Score ``query`` against ``keys`` via fused Pallas scoring or dense head-reduced dot products."""
        weights = self._scaled_head_weights(hidden_states, head_weights)
        if self._uses_fused_scoring(query):
            fused_w = (
                jnp.full(query.shape[:3], self.softmax_scale, jnp.float32)
                if weights is None
                else weights * self.softmax_scale
            )
            return fused_head_scores(
                query,
                keys,
                fused_w,
                precision=self.precision,
                mesh_source=self.mesh_source if mesh_source is None else mesh_source,
            )
        return score_head_dots(
            query,
            keys,
            weights=weights,
            scale=self.softmax_scale,
            activation=self.config.score_activation,
            weight_einsum=True,
            precision=self.precision,
        )

    def _rank_and_expand_pools(
        self,
        index_scores: Array,
        valid_candidates: Array,
        pool_indices: Array,
    ) -> tuple[IndexerSelection, Array]:
        """Top-k eligible pools and expand selected pool IDs back to physical token indices."""
        batch_size, seq_len, num_pools = index_scores.shape
        kpool = self.config.kpool_size
        index_scores = jnp.where(valid_candidates, index_scores, jnp.finfo(jnp.float32).min)
        select_k = min(self.index_topk // kpool, num_pools)
        selection = self.select_candidates(index_scores, select_k, valid_candidates, self.mesh_source)
        selected = selection.indices
        expanded_pools = jnp.broadcast_to(pool_indices[:, None], (batch_size, seq_len, num_pools, kpool))
        selected_pool_indices = jnp.take_along_axis(expanded_pools, jnp.maximum(selected, 0)[..., None], axis=2)
        selected_valid_flat = jnp.broadcast_to(
            (selected >= 0)[..., None], (batch_size, seq_len, select_k, kpool)
        ).reshape(batch_size, seq_len, select_k * kpool)
        topk_indices = jnp.where(selected_valid_flat, selected_pool_indices.reshape(batch_size, seq_len, -1), -1)
        return selection, topk_indices

    def _select_token(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        key: Float[Array, "batch seq head_dim"],
        packed_state: Array | None,
        attention_mask: Bool[Array, "batch seq"],
        pairwise_mask: Array | None,
        *,
        query_positions: Array | None = None,
        key_positions: Array | None = None,
        key_valid_mask: Array | None = None,
        segment_ids: Array | None = None,
        key_segment_ids: Array | None = None,
        q_chunk_size: int = 64,
    ) -> tuple[Array, Array | None]:
        """Score every key token and keep the top ``index_topk``."""
        keys_f32 = packed_state if packed_state is not None else key
        if keys_f32.shape[-1] != self.head_dim:
            keys_f32 = keys_f32[..., : self.head_dim]
        keys_f32 = keys_f32.astype(jnp.float32)
        batch_size, seq_len = query.shape[:2]
        select_k = min(self.index_topk, keys_f32.shape[1])
        has_1d = query_positions is not None and key_positions is not None and key_valid_mask is not None
        min_score = jnp.finfo(jnp.float32).min

        if pairwise_mask is None and self.config.stop_gradient and seq_len > q_chunk_size:
            head_weights = (
                self.weights_proj(hidden_states).astype(jnp.float32) if self.config.head_reduction != "uniform" else None
            )
            bq, q_pad, num_chunks = chunk_bounds(seq_len, q_chunk_size)
            q_pad_arr = pad_axis(query, q_pad, axis=1)
            hw_pad = pad_axis(head_weights, q_pad, axis=1)
            attn_pad = pad_axis(attention_mask, q_pad, axis=1, constant_values=False)
            qpos_pad = pad_axis(query_positions, q_pad, axis=1, constant_values=-1) if has_1d else None
            qseg_pad = pad_axis(segment_ids, q_pad, axis=1, constant_values=-1)

            def _chunk_step(_, idx: Array):
                start = idx * bq
                tile_scores = self._score_candidates(
                    slice_dim(q_pad_arr, start, bq), keys_f32, head_weights=slice_dim(hw_pad, start, bq)
                )
                if has_1d:
                    vis = _causal_1d_visibility(
                        slice_dim(qpos_pad, start, bq),
                        key_positions,
                        slice_dim(attn_pad, start, bq),
                        key_valid_mask,
                        slice_dim(qseg_pad, start, bq),
                        key_segment_ids,
                    )
                    picked = self.select_candidates(
                        jnp.where(vis, tile_scores, min_score), select_k, vis, self.mesh_source
                    ).indices
                else:
                    picked = top_k_indices(tile_scores, select_k, self.mesh_source).astype("i4")
                return None, picked

            _, picked_chunks = jax.lax.scan(_chunk_step, None, jnp.arange(num_chunks, dtype=jnp.int32))
            topk_indices = jnp.transpose(picked_chunks, (1, 0, 2, 3)).reshape(batch_size, seq_len + q_pad, select_k)
            return topk_indices[:, :seq_len, :], None

        index_scores = self._score_candidates(query, keys_f32, hidden_states)
        valid_candidates = None
        if pairwise_mask is not None:
            mask = pairwise_mask[:, 0] if pairwise_mask.ndim == 4 else pairwise_mask
            if mask.shape[-1] != index_scores.shape[-1]:
                mask = mask[..., : index_scores.shape[-1]]
            if mask.dtype == jnp.bool_:
                valid_candidates = jnp.broadcast_to(mask, index_scores.shape)
                index_scores = jnp.where(mask, index_scores, min_score)
            else:
                index_scores = index_scores + mask.astype(jnp.float32)
                valid_candidates = jnp.isfinite(index_scores) & (mask > jnp.finfo(mask.dtype).min)
        elif has_1d:
            valid_candidates = _causal_1d_visibility(
                query_positions, key_positions, attention_mask, key_valid_mask, segment_ids, key_segment_ids
            )
            index_scores = jnp.where(valid_candidates, index_scores, min_score)

        if valid_candidates is None:
            topk_indices = top_k_indices(index_scores, select_k, self.mesh_source).astype("i4")
        else:
            topk_indices = self.select_candidates(index_scores, select_k, valid_candidates, self.mesh_source).indices
        return topk_indices, index_scores

    def _select_pool_1d(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array,
        attention_mask: Array,
        *,
        query_positions: Array,
        key_positions: Array,
        key_valid_mask: Array,
        segment_ids: Array | None,
        key_segment_ids: Array | None,
        positions_are_default: bool,
        ordered_1d: bool,
        compute_mask: bool,
        build_dense_visibility: tp.Callable[[], Array],
    ) -> tuple[Array, Array | None]:
        """Select pooled blocks from 1-D causal/segment metadata without ``[B, Q, K]`` visibility."""
        kv_len = packed_state.shape[1]
        valid_keys = (packed_state[..., -1] >= 0.5) & key_valid_mask
        if key_segment_ids is not None:
            valid_keys = valid_keys & (key_segment_ids >= 0)

        compact_indices = self._compact_valid_indices(valid_keys)
        in_compact = compact_indices >= 0
        safe_compact = jnp.clip(compact_indices, 0, max(kv_len - 1, 0))
        compact_kpos = jnp.take_along_axis(key_positions, safe_compact, axis=1) if kv_len > 0 else key_positions
        compact_seg = (
            (jnp.take_along_axis(key_segment_ids, safe_compact, axis=1) if kv_len > 0 else key_segment_ids)
            if key_segment_ids is not None
            else None
        )

        def _run_1d(_):
            return self._select_storage_pools_1d(
                hidden_states,
                query,
                packed_state,
                attention_mask,
                valid_keys=valid_keys,
                query_positions=query_positions,
                key_positions=key_positions,
                compact_indices=compact_indices,
                compact_kpos=compact_kpos,
                compact_seg=compact_seg,
                segment_ids=segment_ids,
                key_segment_ids=key_segment_ids,
                compute_mask=compute_mask,
            )

        if ordered_1d or (positions_are_default and key_segment_ids is None):
            return _run_1d(None)

        kpos_nonneg = jnp.all((~in_compact) | (compact_kpos >= 0))
        if kv_len <= 1:
            is_ordered = kpos_nonneg
        elif compact_seg is None:
            is_ordered = kpos_nonneg & jnp.all((~in_compact[:, 1:]) | (compact_kpos[:, 1:] >= compact_kpos[:, :-1]))
        else:
            pair_ok = (
                (~in_compact[:, 1:])
                | (compact_seg[:, 1:] > compact_seg[:, :-1])
                | ((compact_seg[:, 1:] == compact_seg[:, :-1]) & (compact_kpos[:, 1:] >= compact_kpos[:, :-1]))
            )
            is_ordered = kpos_nonneg & jnp.all(pair_ok)

        def _fallback(_):
            indices, mask = self._select_pool(
                hidden_states, query, packed_state, attention_mask, build_dense_visibility(), key_segment_ids
            )
            return indices, (mask if compute_mask else None)

        return jax.lax.cond(is_ordered, _run_1d, _fallback, operand=None)

    def _select_storage_pools_1d(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        packed_state: Array,
        attention_mask: Bool[Array, "batch seq"],
        *,
        valid_keys: Bool[Array, "batch kv"],
        query_positions: Array,
        key_positions: Array,
        compact_indices: Array,
        compact_kpos: Array,
        compact_seg: Array | None,
        segment_ids: Array | None,
        key_segment_ids: Array | None,
        compute_mask: bool = True,
    ) -> tuple[Array, Array | None]:
        """Pool scoring, top-k, and tail expansion driven purely by 1-D metadata."""
        kv_len = packed_state.shape[1]
        kpool = self.config.kpool_size
        masked_state = packed_state.at[..., -1].set(jnp.where(valid_keys, packed_state[..., -1], 0.0))
        pool_keys, pool_indices, pool_valid = self._pooled_states(masked_state, key_segment_ids)
        index_scores = self._score_candidates(query, pool_keys.astype(jnp.float32), hidden_states)

        safe_members = jnp.clip(pool_indices, 0, max(kv_len - 1, 0))
        member_kpos = jnp.take_along_axis(key_positions[:, None, :], safe_members, axis=2)
        pool_visible = (
            (jnp.max(member_kpos, axis=-1)[:, None, :] <= query_positions[:, :, None])
            & (jnp.min(member_kpos, axis=-1)[:, None, :] >= 0)
            & (query_positions[:, :, None] >= 0)
            & attention_mask[:, :, None]
        )
        if segment_ids is not None and key_segment_ids is not None:
            pool_seg = jnp.take_along_axis(key_segment_ids, safe_members[..., -1], axis=1)
            pool_visible = (
                pool_visible & (pool_seg[:, None, :] == segment_ids[:, :, None]) & (segment_ids[:, :, None] >= 0)
            )
        _, topk_indices = self._rank_and_expand_pools(index_scores, pool_visible & pool_valid[:, None, :], pool_indices)

        output_width = self.index_topk
        if self.config.select_tail:
            tail_indices = _binary_search_1d_tails(
                compact_indices, compact_kpos, compact_seg, query_positions, attention_mask, segment_ids, kpool
            )
            topk_indices = jnp.concatenate([topk_indices, tail_indices], axis=-1)
            output_width += kpool - 1

        topk_indices = jnp.where(attention_mask[..., None], pad_selection_width(topk_indices, output_width), -1).astype(
            "i4"
        )
        topk_mask = (indices_to_bool_mask(topk_indices, kv_len) & attention_mask[..., None]) if compute_mask else None
        return topk_indices, topk_mask

    def _select_pool(
        self,
        hidden_states: Array,
        query: Array,
        packed_state: Array,
        attention_mask: Array,
        visibility: Array | None = None,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array]:
        """Group visible keys consistently for both ranked pools and their tail."""
        valid_keys = packed_state[..., -1] >= 0.5
        visible = (
            visible_causal_mask(query.shape[1], packed_state.shape[1], valid_keys)
            if visibility is None
            else visibility & valid_keys[:, None, :]
        )
        positions = jnp.arange(packed_state.shape[1])
        last_visible = jnp.max(jnp.where(visible, positions, -1), axis=-1)
        prefix = valid_keys[:, None, :] & (positions <= last_visible[..., None])
        if key_segment_ids is not None:
            last_segment = jnp.take_along_axis(key_segment_ids, jnp.maximum(last_visible, 0), axis=1)
            prefix = prefix & (key_segment_ids[:, None, :] == last_segment[..., None])

        def shared_pools(_):
            return self._select_storage_pools(
                hidden_states, query, packed_state, attention_mask, visible, key_segment_ids
            )

        def query_local_pools(_):
            def select_one(inputs):
                hidden, projected, current_valid, current_visible = inputs
                local_state = packed_state.at[..., -1].set(current_visible.astype(packed_state.dtype))
                indices, mask = self._select_storage_pools(
                    hidden[:, None],
                    projected[:, None],
                    local_state,
                    current_valid[:, None],
                    key_segment_ids=key_segment_ids,
                )
                return indices[:, 0], mask[:, 0]

            indices, mask = jax.lax.map(
                select_one, tuple(jnp.swapaxes(x, 0, 1) for x in (hidden_states, query, attention_mask, visible))
            )
            return jnp.swapaxes(indices, 0, 1), jnp.swapaxes(mask, 0, 1)

        return jax.lax.cond(jnp.all(prefix == visible), shared_pools, query_local_pools, operand=None)

    def _select_storage_pools(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        query: Float[Array, "batch seq heads head_dim"],
        packed_state: Array,
        attention_mask: Bool[Array, "batch seq"],
        visibility: Array | None = None,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array | None]:
        """Score pool summaries, top-k pools, and expand back to token indices."""
        batch_size, seq_len, _ = hidden_states.shape
        kv_len = packed_state.shape[1]
        kpool = self.config.kpool_size
        valid_keys = packed_state[..., -1] >= 0.5
        visible_tokens = (
            visible_causal_mask(seq_len, kv_len, valid_keys)
            if visibility is None
            else visibility & valid_keys[:, None, :]
        )

        pool_keys, pool_indices, pool_valid = self._pooled_states(packed_state, key_segment_ids)
        num_pools = pool_keys.shape[1]
        index_scores = self._score_candidates(query, pool_keys.astype(jnp.float32), hidden_states)

        pool_end = jnp.clip(pool_indices[..., -1], 0, kv_len - 1)
        pool_end_q = jnp.broadcast_to(pool_end[:, None, :], (batch_size, seq_len, num_pools))
        pool_visible = jnp.take_along_axis(visible_tokens, pool_end_q.astype("i4"), axis=2)
        if visibility is not None:
            for member in range(kpool - 1):
                member_q = jnp.broadcast_to(
                    jnp.maximum(pool_indices[..., member], 0)[:, None, :], (batch_size, seq_len, num_pools)
                )
                pool_visible = pool_visible & jnp.take_along_axis(visible_tokens, member_q, axis=2)
        selection, topk_indices = self._rank_and_expand_pools(
            index_scores, pool_visible & pool_valid[:, None, :], pool_indices
        )

        if key_segment_ids is not None:
            topk_mask = indices_to_bool_mask(topk_indices, kv_len)
        else:
            pool_mask = selection.mask if selection.mask is not None else jnp.zeros(index_scores.shape, dtype=jnp.bool_)
            token_pool = jnp.broadcast_to(
                (jnp.maximum(jnp.cumsum(valid_keys, axis=-1) - 1, 0) // kpool)[:, None, :], (batch_size, seq_len, kv_len)
            )
            topk_mask = jnp.take_along_axis(pool_mask, token_pool.astype("i4"), axis=-1) & valid_keys[:, None, :]

        output_width = self.index_topk
        if self.config.select_tail:
            topk_indices = self._append_visible_tail(topk_indices, visible_tokens, valid_keys)
            topk_mask = topk_mask | self._visible_tail_mask(visible_tokens, valid_keys)
            output_width += kpool - 1

        topk_indices = jnp.where(attention_mask[..., None], pad_selection_width(topk_indices, output_width), -1).astype(
            "i4"
        )
        return topk_indices, topk_mask & attention_mask[..., None]

    def select_pools_chunked(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_resid: Array | None = None,
        attention_mask: Bool[Array, "batch seq"] | None = None,
        *,
        query_chunk_size: int = 2048,
        packed: bool = False,
        as_indices: bool = False,
        row_split: object | None = None,
        layout: CompactLayout | None = None,
        segment_layout: SegmentPoolLayout | None = None,
    ) -> tuple[Array, Array | None]:
        """Training-time pool selection without any ``[seq, seq]`` or ``[seq, heads, pools]`` tensor."""
        if self.config.kind != IndexerKind.POOL or self.config.packed_state != "key_gate_valid":
            raise ValueError("select_pools_chunked requires the pool strategy with key_gate_valid packing.")
        if packed and as_indices:
            raise ValueError("select_pools_chunked: `packed` and `as_indices` are mutually exclusive.")
        if segment_layout is not None and layout is not None:
            raise ValueError("select_pools_chunked: pass `layout` or `segment_layout`, not both.")
        if segment_layout is not None and packed:
            raise ValueError("select_pools_chunked: `segment_layout` selections are ids or masks, not packed words.")

        batch_size, seq_len, _ = hidden_states.shape
        kpool = self.config.kpool_size
        if segment_layout is None and layout is None and attention_mask is not None:
            layout = compact_valid_layout(attention_mask.astype(jnp.bool_))
        query, key, gate_scores = self._project(hidden_states, q_resid, None, None)
        if self.config.stop_gradient:
            query, key, gate_scores, hidden_states = jax.lax.stop_gradient((query, key, gate_scores, hidden_states))
        gates = gate_scores.astype(key.dtype).astype(jnp.float32)

        key_len, query_docs = seq_len, None
        if segment_layout is not None:
            key, gates = segment_layout.gather(key), segment_layout.gather(gates)
            positions = segment_layout.rank
            valid, key_valid = positions >= 0, segment_layout.order >= 0
            key_len, query_docs = int(segment_layout.order.shape[1]), segment_layout.query_segments
        elif layout is None:
            positions = default_positions(batch_size, seq_len)
            valid = key_valid = jnp.ones((batch_size, seq_len), dtype=jnp.bool_)
        else:
            key, gates = layout.gather(key), layout.gather(gates)
            positions = layout.rank
            valid = positions >= 0
            key_valid = jnp.arange(seq_len, dtype=jnp.int32)[None, :] < jnp.sum(
                valid, axis=1, keepdims=True, dtype=jnp.int32
            )

        num_pools = -(-key_len // kpool)
        pad = num_pools * kpool - key_len
        pool_docs = (
            pad_axis(segment_layout.key_segments, pad, axis=1, constant_values=-1).reshape(batch_size, num_pools, kpool)[
                ..., 0
            ]
            if segment_layout is not None
            else None
        )
        grouped_keys = pad_axis(key, pad, axis=1).reshape(batch_size, num_pools, kpool, -1)
        grouped_gates = pad_axis(gates, pad, axis=1).reshape(batch_size, num_pools, kpool, -1)
        grouped_valid = pad_axis(key_valid, pad, axis=1).reshape(batch_size, num_pools, kpool)
        ape = self.index_kpool_compress_ape.value.astype(jnp.float32)
        pool_keys_f32 = gated_pool_summary(
            grouped_keys, grouped_gates, ape[None, None], grouped_valid, axis=2, key_dtype=key.dtype
        ).astype(jnp.float32)
        pool_valid = jnp.all(grouped_valid, axis=-1)
        pool_end = jnp.arange(num_pools, dtype=jnp.int32) * kpool + (kpool - 1)
        select_k = min(self.index_topk // kpool, num_pools)

        row_source = self.mesh_source if row_split is None else row_split
        chunk, qpad, num_chunks = chunk_bounds(seq_len, query_chunk_size)
        use_precomputed_weights = self.config.head_reduction != "uniform"
        head_weights = self.weights_proj(hidden_states).astype(jnp.float32) if use_precomputed_weights else None
        if head_weights is not None and self.config.stop_gradient:
            head_weights = jax.lax.stop_gradient(head_weights)

        def to_chunks(x: Array) -> Array:
            x = pad_axis(x, qpad, axis=1)
            return jnp.moveaxis(x.reshape(batch_size, num_chunks, chunk, *x.shape[2:]), 1, 0)

        def select_chunk(inputs):
            q_chunk, w_chunk, v_chunk, p_chunk, d_chunk = inputs
            scores = self._score_candidates(
                q_chunk,
                pool_keys_f32,
                mesh_source=row_source,
                head_weights=w_chunk if use_precomputed_weights else None,
            )
            candidates = (pool_end[None, None, :] <= p_chunk[:, :, None]) & pool_valid[:, None, :] & v_chunk[:, :, None]
            if pool_docs is not None:
                candidates = candidates & (pool_docs[:, None, :] == d_chunk[:, :, None])
            scores = jnp.where(candidates, scores, jnp.finfo(jnp.float32).min)
            selection = self.select_candidates(scores, select_k, candidates, row_source)
            if as_indices:
                return selection.indices.astype(jnp.int32)
            mask = (
                selection.mask if selection.mask is not None else jnp.zeros(scores.shape, dtype=jnp.bool_)
            ) & candidates
            return pack_pool_bits(mask) if packed else mask

        docs = positions if query_docs is None else query_docs
        w_input = to_chunks(head_weights) if head_weights is not None else to_chunks(valid)
        masks = jax.lax.map(
            select_chunk, (to_chunks(query), w_input, to_chunks(valid), to_chunks(positions), to_chunks(docs))
        )
        pool_mask = jnp.moveaxis(masks, 0, 1).reshape(batch_size, num_chunks * chunk, masks.shape[-1])[:, :seq_len]

        tails = None
        if self.config.select_tail and kpool > 1:
            visible_count = jnp.where(valid, positions + 1, 0)
            tail_count = visible_count % kpool
            tail_start = visible_count - tail_count
            offsets = jnp.arange(kpool - 1, dtype=jnp.int32)
            tails = jnp.where(offsets < tail_count[..., None], tail_start[..., None] + offsets, -1).astype(jnp.int32)
        return checkpoint_name(jax.lax.stop_gradient(pool_mask), "indexer_pool_ids"), tails

    @staticmethod
    def _compact_valid_indices(key_valid: Bool[Array, "batch kv"]) -> Array:
        """Map valid-token ranks to original cache indices, padded with ``-1``."""
        kv_length = key_valid.shape[-1]
        return jax.vmap(lambda row: jnp.nonzero(row, size=kv_length, fill_value=-1)[0])(key_valid)

    def _pooled_states(
        self,
        packed_state: Array,
        key_segment_ids: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """Build compressed k-pool candidates from the packed state."""
        keys, gate_scores, valid_flags = jnp.split(packed_state, [self.head_dim, 2 * self.head_dim], axis=-1)
        valid_keys = valid_flags[..., 0] >= 0.5
        batch_size, kv_len = valid_keys.shape
        kpool = self.config.kpool_size
        num_pools = (kv_len + kpool - 1) // kpool

        if key_segment_ids is None:
            compact_indices = pad_axis(
                self._compact_valid_indices(valid_keys), num_pools * kpool - kv_len, axis=1, constant_values=-1
            )
            pool_indices = compact_indices.reshape(batch_size, num_pools, kpool)
        else:
            valid_keys = valid_keys & (key_segment_ids >= 0)
            compact_indices = self._compact_valid_indices(valid_keys)
            compact_segments = jnp.take_along_axis(key_segment_ids, jnp.maximum(compact_indices, 0), axis=1)
            ranks = jnp.broadcast_to(jnp.arange(kv_len), valid_keys.shape)
            boundary = jnp.concatenate(
                [jnp.ones((batch_size, 1), dtype=jnp.bool_), compact_segments[:, 1:] != compact_segments[:, :-1]],
                axis=1,
            )
            local_rank = ranks - jax.lax.associative_scan(jnp.maximum, jnp.where(boundary, ranks, 0), axis=1)
            complete_end = ((local_rank + 1) % kpool == 0) & (compact_indices >= 0)
            ends = jax.vmap(lambda row: jnp.nonzero(row, size=num_pools, fill_value=-1)[0])(complete_end)
            member_ranks = ends[..., None] - kpool + 1 + jnp.arange(kpool)
            pool_indices = jnp.take_along_axis(
                compact_indices[:, None, :], jnp.clip(member_ranks, 0, kv_len - 1), axis=2
            )
            pool_indices = jnp.where(ends[..., None] >= 0, pool_indices, -1)

        safe_indices = jnp.clip(pool_indices, 0, kv_len - 1)

        def take(x: Array, idx: Array) -> Array:
            flat = x.reshape(x.shape[0], x.shape[1], -1)
            gathered = jnp.take_along_axis(flat, idx.reshape(x.shape[0], -1)[..., None].astype("i4"), axis=1)
            return gathered.reshape((x.shape[0], *idx.shape[1:], x.shape[2]))

        grouped_keys = take(keys, safe_indices)
        grouped_gates = take(gate_scores.astype(jnp.float32), safe_indices)
        grouped_valid = take(valid_keys[..., None].astype("i4"), safe_indices)[..., 0].astype(bool) & (pool_indices >= 0)
        pool_valid = jnp.all(grouped_valid, axis=-1)
        pool_indices = jnp.where(grouped_valid, pool_indices, -1)
        ape = self.index_kpool_compress_ape.value.astype(jnp.float32)
        pool_keys = gated_pool_summary(
            grouped_keys, grouped_gates, ape[None, None], grouped_valid, axis=2, key_dtype=keys.dtype
        )
        return pool_keys, pool_indices, pool_valid

    def _append_visible_tail(
        self,
        topk_indices: Array,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> Array:
        """Append the current incomplete pool as raw token indices."""
        max_tail_width = self.config.kpool_size - 1
        if max_tail_width == 0:
            return topk_indices
        tail_mask = self._visible_tail_mask(token_visible, key_valid)
        tail_indices = jax.vmap(jax.vmap(lambda row: jnp.nonzero(row, size=max_tail_width, fill_value=-1)[0]))(tail_mask)
        return jnp.concatenate([topk_indices, tail_indices], axis=-1)

    def _visible_tail_range(
        self,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> tuple[Array, Array]:
        """Compact rank start and length of each query's incomplete tail pool."""
        visible_count = jnp.sum(token_visible & key_valid[:, None, :], axis=-1)
        tail_count = visible_count % self.config.kpool_size
        return visible_count - tail_count, tail_count

    def _visible_tail_mask(
        self,
        token_visible: Bool[Array, "batch q kv"],
        key_valid: Bool[Array, "batch kv"],
    ) -> Bool[Array, "batch q kv"]:
        """Dense form of :meth:`_append_visible_tail`'s appended indices."""
        if self.config.kpool_size == 1:
            return jnp.zeros_like(token_visible, dtype=jnp.bool_)
        tail_start, tail_count = self._visible_tail_range(token_visible, key_valid)
        rank = jnp.cumsum(token_visible & key_valid[:, None, :], axis=-1) - 1
        start = tail_start[..., None]
        return (rank >= start) & (rank < start + tail_count[..., None]) & token_visible.astype(jnp.bool_)
