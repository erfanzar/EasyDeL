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

"""Operation-backed weighted token indexer with explicit key-cache ownership."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass
from functools import partial

import jax
import spectrax as spx
from jax import numpy as jnp

from easydel.infra.sequence_packing import pairwise_attention_mask_from_mask_info
from easydel.layers.linears import ColumnParallelLinear

from ._distill import indexer_distillation_loss
from ._paged import paged_token_select
from ._primitives import (
    default_positions,
    extract_ragged_page_args,
    pad_axis,
    resolve_auxiliary_cache_visibility,
    resolve_cache_starts,
    score_head_dots,
    slice_dim,
)
from ._rope import apply_half_freq_rope
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec

_resolve_cache_starts = resolve_cache_starts

if tp.TYPE_CHECKING:
    from ejkernel.types import MaskInfo
    from jaxtyping import Array

    from easydel.operations.kernels.glm_moe_dsa_indexer import GlmMoeDsaIndexerOutput


@dataclass(frozen=True)
class TokenIndexerConfig:
    """Dimensions and RoPE policy for weighted per-token operation dispatch."""

    hidden_size: int
    q_input_dim: int
    num_heads: int
    head_dim: int
    topk: int
    rope_dim: int
    rope_interleave: bool = False
    initializer_range: float = 0.02


class _TokenLazyScores(tp.NamedTuple):
    """Lazy Q-tiled token indexer scores satisfying :class:`LazyIndexerScores`."""

    query: Array
    key: Array
    weights: Array
    q_positions: Array
    key_positions: Array
    query_segment_ids: Array
    key_segment_ids: Array
    visibility: Array | None
    softmax_scale: float
    precision: tp.Any = None

    def pad_rows(self, pad: int) -> _TokenLazyScores:
        if pad <= 0:
            return self
        return self._replace(
            query=pad_axis(self.query, pad),
            weights=pad_axis(self.weights, pad),
            q_positions=pad_axis(self.q_positions.astype(jnp.int32), pad, constant_values=-1),
            query_segment_ids=pad_axis(self.query_segment_ids.astype(jnp.int32), pad, constant_values=-1),
            visibility=pad_axis(self.visibility, pad, constant_values=False),
        )

    def score_rows(self, start: Array, size: int) -> Array:
        scores = score_head_dots(
            slice_dim(self.query, start, size),
            self.key,
            weights=slice_dim(self.weights, start, size),
            scale=self.softmax_scale,
            weight_einsum=True,
            precision=self.precision,
        )
        if self.visibility is not None:
            vis = slice_dim(self.visibility, start, size)
        else:
            q_pos, q_seg = slice_dim(self.q_positions, start, size), slice_dim(self.query_segment_ids, start, size)
            vis = (
                (self.key_positions[:, None, :] <= q_pos[:, :, None])
                & (q_seg[:, :, None] == self.key_segment_ids[:, None, :])
                & (q_seg[:, :, None] >= 0)
                & (self.key_segment_ids[:, None, :] >= 0)
            )
        return jnp.where(vis, scores, -jnp.inf)


class TokenIndexer(BaseIndexer):
    """Weighted token scores dispatched through the GLM DSA operation."""

    selection_spec = SelectionSpec(candidate_unit="token", output_unit="token")
    selection_chunk_size: tp.ClassVar[int] = 1
    supports_pool_training: tp.ClassVar[bool] = False

    def __init__(
        self,
        config: TokenIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        base_config,
        norm_factory: tp.Callable[[], spx.Module],
    ):
        from easydel.operations import resolve_operation

        self.indexer_config = config
        self.dtype, self.param_dtype, self.precision = dtype, param_dtype, precision
        self.index_n_heads, self.index_head_dim, self.index_topk = config.num_heads, config.head_dim, config.topk
        self.softmax_scale = self.index_head_dim**-0.5
        self.indexer_rope_interleave = config.rope_interleave
        linear = partial(
            ColumnParallelLinear,
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )
        self.wq_b = linear(config.q_input_dim, config.num_heads * config.head_dim)
        self.wk = linear(config.hidden_size, config.head_dim)
        self.k_norm = norm_factory()
        self.kernels_proj = linear(config.hidden_size, config.num_heads)
        self.indexer_op = resolve_operation(
            "glm_moe_dsa_indexer", base_config, runtime_dtype=dtype, runtime_softmax_dtype=jnp.float32
        )

    @property
    def reform_param(self):
        """Map the HF head-weight projection to the historical ``kernels_proj`` runtime name."""
        return {
            "weights_proj.weight$": {
                "splits": [{"name": "kernels_proj.weight", "spliter": lambda x: x.swapaxes(-1, -2)}],
                "inverse_spliter": lambda x: x.swapaxes(-1, -2),
            },
        }

    @staticmethod
    def selection_from_output(output: GlmMoeDsaIndexerOutput) -> IndexerSelection:
        """Convert legacy operation output into an :class:`IndexerSelection` with masked fillers set to ``-1``."""
        indices, mask = output.topk_indices, output.topk_mask
        if mask is not None:
            valid = (indices >= 0) & (indices < mask.shape[-1])
            live = jnp.take_along_axis(mask, jnp.clip(indices, 0, mask.shape[-1] - 1), axis=-1)
            indices = jnp.where(valid & live, indices, -1)
        return IndexerSelection(indices, mask=mask)

    def forward(
        self,
        hidden_states,
        q_resid,
        position_ids,
        frequencies=None,
        attention_mask=None,
        cached_keys=None,
        use_cache=False,
        *,
        cache_positions=None,
        key_valid_mask=None,
        query_positions=None,
        key_positions=None,
        segment_ids=None,
        key_segment_ids=None,
        reset_cache=None,
    ) -> GlmMoeDsaIndexerOutput:
        """Project inputs and dispatch weighted per-token top-k selection to ``glm_moe_dsa_indexer``."""
        q_input = q_resid if q_resid is not None else hidden_states
        query_states = self.wq_b(q_input).reshape(
            hidden_states.shape[0], hidden_states.shape[1], self.index_n_heads, self.index_head_dim
        )
        key_states = self.k_norm(self.wk(hidden_states))
        head_weights = self.kernels_proj(hidden_states).astype(jnp.float32) * (self.index_n_heads**-0.5)
        indexed_metadata = {
            k: v
            for k, v in {
                "cache_positions": cache_positions,
                "key_valid_mask": key_valid_mask,
                "query_positions": query_positions,
                "key_positions": key_positions,
                "segment_ids": segment_ids,
                "key_segment_ids": key_segment_ids,
            }.items()
            if v is not None
        }
        if reset_cache is None:
            reset_cache = cache_positions is None and hidden_states.shape[1] > 1
        return self.indexer_op(
            query_states=query_states,
            key_states=key_states,
            head_weights=head_weights,
            position_ids=position_ids,
            qk_rope_head_dim=self.indexer_config.rope_dim,
            index_topk=self.index_topk,
            softmax_scale=self.softmax_scale,
            frequencies=frequencies,
            attention_mask=attention_mask,
            cached_keys=cached_keys,
            use_cache=use_cache,
            reset_cache=reset_cache,
            indexer_rope_interleave=self.indexer_rope_interleave,
            precision=self.precision,
            **indexed_metadata,
        )

    def select_uncached(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array,
        frequencies: Array | None,
        mask_info: MaskInfo,
    ) -> IndexerSelection:
        """Selection for an uncached self-attention step."""
        q_len = hidden_states.shape[1]
        output = self(
            hidden_states=hidden_states,
            q_resid=q_resid,
            position_ids=position_ids,
            frequencies=frequencies,
            attention_mask=pairwise_attention_mask_from_mask_info(mask_info, q_len, q_len),
        )
        return self.selection_from_output(output)

    def select_with_cache(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array,
        frequencies: Array | None,
        cache_view: tp.Any,
        mask_info: MaskInfo,
        cache_metadata: tp.Any,
        *,
        causal: bool,
        mode: tp.Any,
        runtime_sharding_resolver: tp.Any,
    ) -> tuple[IndexerSelection, tp.Any]:
        """Selection over a transformer cache whose auxiliary channel stores rotated indexer keys."""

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
        aligned_keys, index_mask, _ = update(jnp.zeros((bsz, q_len, self.index_head_dim), jnp.float32), cache_view)
        pairwise_4d, q_valid, key_valid, segment_ids, key_segment_ids = resolve_auxiliary_cache_visibility(
            cache_view, index_mask, mask_info, cache_metadata, causal
        )
        pairwise_mask = None if pairwise_4d is None else pairwise_4d[:, 0]
        slots = jnp.where(q_valid, index_mask.q_positions - index_mask.kv_positions[:, :1], -1)
        output = self(
            hidden_states=hidden_states,
            q_resid=q_resid,
            position_ids=position_ids,
            frequencies=frequencies,
            attention_mask=pairwise_mask,
            cached_keys=aligned_keys,
            use_cache=True,
            cache_positions=slots,
            key_valid_mask=key_valid,
            query_positions=index_mask.q_positions,
            key_positions=index_mask.kv_positions,
            segment_ids=segment_ids,
            key_segment_ids=key_segment_ids,
        )
        current_keys = jnp.take_along_axis(output.cached_keys, jnp.maximum(slots, 0)[..., None], axis=1)
        _, _, cache_view = update(current_keys, cache_view)
        return self.selection_from_output(output), cache_view

    def select_with_pages(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        frequencies: Array | None,
        cache_view: tp.Any,
        cache_metadata: tp.Any,
    ) -> tuple[Array, tp.Any]:
        """Token selection over an MLA ragged-pages cache with indexer pages."""
        h_flat, q_flat, tables, lens, qsl, nseq = extract_ragged_page_args(hidden_states, q_resid, cache_metadata)
        selected, token_pages = paged_token_select(
            self,
            h_flat,
            q_flat,
            frequencies,
            cache_view.indexer_token_pages,
            tables,
            lens,
            qsl,
            nseq,
            constrain_rows=cache_view.constrain_indexer_rows,
            constrain_pages=cache_view.constrain_indexer_pages,
            dp_sharding=cache_view.indexer_dp_sharding(),
        )
        return selected, cache_view.replace(indexer_token_pages=token_pages)

    def _prepare_distillation_inputs(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
    ) -> tuple[Array, Array, Array]:
        hidden_states = jax.lax.stop_gradient(hidden_states)
        q_input = hidden_states if q_resid is None else jax.lax.stop_gradient(q_resid)
        query = self.wq_b(q_input).reshape(*hidden_states.shape[:2], self.index_n_heads, self.index_head_dim)
        key = self.k_norm(self.wk(hidden_states))
        weights = self.kernels_proj(hidden_states).astype(jnp.float32) * (self.index_n_heads**-0.5)
        query, key = query.astype(jnp.float32), key.astype(jnp.float32)
        if frequencies is not None:
            query, key = apply_half_freq_rope(
                query,
                key,
                frequencies,
                position_ids,
                rope_dim=self.indexer_config.rope_dim,
                interleave=self.indexer_rope_interleave,
            )
        return query, key, weights

    def distillation_scores(
        self,
        hidden_states: Array,
        q_resid: Array | None,
        position_ids: Array | None,
        frequencies: Array | None,
        visible: Array,
    ) -> Array:
        """Differentiable pre-top-k fp32 scores, with unreachable tokens at ``-inf``."""
        query, key, weights = self._prepare_distillation_inputs(hidden_states, q_resid, position_ids, frequencies)
        scores = score_head_dots(
            query, key, weights=weights, scale=self.softmax_scale, weight_einsum=True, precision=self.precision
        )
        return jnp.where(visible, scores, -jnp.inf)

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
        """Indexer warm-up loss: dense attention distilled lazily onto per-tile scores."""
        batch, seq = hidden_states.shape[:2]
        eff_q_pos = default_positions(batch, seq) if q_positions is None else jnp.asarray(q_positions, dtype=jnp.int32)
        eff_k_pos = eff_q_pos if key_positions is None else jnp.asarray(key_positions, dtype=jnp.int32)
        query, key, weights = self._prepare_distillation_inputs(hidden_states, q_resid, position_ids, frequencies)
        lazy_scores = _TokenLazyScores(
            query=query,
            key=key,
            weights=weights,
            q_positions=eff_q_pos,
            key_positions=eff_k_pos,
            query_segment_ids=query_segment_ids,
            key_segment_ids=key_segment_ids,
            visibility=visibility,
            softmax_scale=self.softmax_scale,
            precision=self.precision,
        )
        entry_valid = (key_segment_ids >= 0) if visibility is None else jnp.any(visibility, axis=-2)
        return indexer_distillation_loss(
            attention_query.transpose(0, 2, 1, 3),
            attention_key.transpose(0, 2, 1, 3),
            lazy_scores,
            scaling=scaling,
            sinks=sinks,
            precision=self.precision,
            entry_valid=entry_valid,
            q_positions=eff_q_pos,
            entry_positions=eff_k_pos,
            q_segment_ids=query_segment_ids,
            entry_segment_ids=key_segment_ids,
        )
