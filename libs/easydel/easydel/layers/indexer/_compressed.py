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

"""Compressed-entry indexer projections, scoring, selection and cache orchestration."""

from __future__ import annotations

import functools
import typing as tp
from dataclasses import dataclass

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int

from easydel.layers.compressed_window import (
    advance_compressor_stream,
    compress_windows,
    entry_visibility,
    trace_compressor_stream,
)
from easydel.layers.linears import ColumnParallelLinear
from easydel.layers.norms import RMSNorm

from ._paged import slot_entry_topk
from ._primitives import score_head_dots, topk_selection_mask
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec, top_k_values_indices
from ._shared_key import check_scoring_kernel, fused_head_scores


@dataclass(frozen=True)
class CompressedIndexerConfig:
    """Scalar projection and selection settings for :class:`CompressedIndexer`."""

    hidden_size: int
    q_lora_rank: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    compress_rate: int
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    scoring_kernel: str = "xla"

    def __post_init__(self):
        check_scoring_kernel(self.scoring_kernel)


class CompressedIndexerAdapter(tp.Protocol):
    """Parameter-free compression, rotary, and cache policy supplied by the owning architecture."""

    def finalize_entries(self, owner: CompressedIndexer, pooled: Array, entry: Array) -> Array: ...
    def rotate_queries(self, q: Array, position_ids: Array, dtype: jnp.dtype) -> Array: ...
    def entry_visibility(self, positions: Array, cache_position: Array, capacity: int, rate: int) -> Array: ...
    def selection_is_vacuous(self, budget: int, capacity: int) -> bool: ...


class CompressedIndexerScorer(spx.Module):
    """Lightning-indexer scoring head: ``sum_h w_{t,h} * relu(q_{t,h} . K^IComp_s)``."""

    def __init__(
        self,
        config: CompressedIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.softmax_scale = config.index_head_dim**-0.5
        self.weights_scaling = config.index_n_heads**-0.5
        self.precision = precision
        self.scoring_kernel = config.scoring_kernel
        self.weights_proj = ColumnParallelLinear(
            config.hidden_size,
            config.index_n_heads,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )

    def forward(self, q: Array, compressed_kv: Array, hidden_states: Array, mesh_source: object | None = None) -> Array:
        """Score queries ``[B, S, H, D]`` against compressed keys ``[B, T, D]`` (fp32)."""
        raw_w = self.weights_proj(hidden_states).astype(jnp.float32) * self.weights_scaling
        if self.scoring_kernel == "pallas" and q.shape[1] > 1:
            return fused_head_scores(
                q, compressed_kv, raw_w * self.softmax_scale, precision=self.precision, mesh_source=mesh_source
            )
        return score_head_dots(
            q,
            compressed_kv,
            weights=raw_w,
            scale=self.softmax_scale,
            scale_after_relu=True,
            precision=self.precision,
        )


class CompressedIndexer(BaseIndexer):
    """Lightning Indexer: picks the top-``index_topk`` compressed entries per query."""

    selection_spec = SelectionSpec("compressed_entry", "compressed_entry")

    def __init__(
        self,
        config: CompressedIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        compressor_adapter: CompressedIndexerAdapter,
    ):
        from easydel.infra.utils import ArrayParam

        self.compressor_adapter = compressor_adapter
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.compress_rate = config.compress_rate
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        linear_kwargs = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.kv_proj = ColumnParallelLinear(config.hidden_size, 2 * self.head_dim, **linear_kwargs)
        self.gate_proj = ColumnParallelLinear(config.hidden_size, 2 * self.head_dim, **linear_kwargs)
        self.position_bias = ArrayParam.bound(
            shape=(self.compress_rate, 2 * self.head_dim), dtype=param_dtype, init_method="zeros", key=rngs.param
        )
        self.kv_norm = RMSNorm(
            dim=self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.q_b_proj = ColumnParallelLinear(config.q_lora_rank, self.num_heads * self.head_dim, **linear_kwargs)
        self.scorer = CompressedIndexerScorer(
            config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        return_scores: bool = False,
        return_selection: bool = False,
    ) -> Array | tuple[Array, Array] | IndexerSelection | None:
        """Compute per-query top-k compressed-entry indices (or selection/scores)."""
        n_windows = hidden_states.shape[1] // self.compress_rate
        if n_windows == 0:
            return None
        usable = n_windows * self.compress_rate
        compressed, _, _ = self._compress_windows(
            self.kv_proj(hidden_states)[:, :usable], self.gate_proj(hidden_states)[:, :usable]
        )
        index_scores = self._score_queries(hidden_states, q_residual, position_ids, compressed)
        selection = self._select_causal(index_scores, position_ids, n_windows)
        indices = checkpoint_name(selection.indices, "indexer_topk")
        if return_selection:
            mask = None if selection.mask is None else checkpoint_name(selection.mask, "indexer_topk")
            return IndexerSelection(indices, index_scores, mask)
        return (indices, index_scores) if return_scores else indices

    def _compress_windows(self, kv: Array, gate: Array) -> tuple[Array, Array, Array]:
        out = compress_windows(
            kv, gate, self.compress_rate, position_bias=self.position_bias.value, series_dim=self.head_dim
        )
        batch, groups = out.pooled.shape[:2]
        entry = jnp.broadcast_to(jnp.arange(groups, dtype=jnp.int32)[None], (batch, groups))
        return self.compressor_adapter.finalize_entries(self, out.pooled, entry), out.overlap_kv, out.overlap_gate

    def _score_queries(self, hidden_states: Array, q_residual: Array, position_ids: Array, compressed: Array) -> Array:
        batch, seq_len, _ = hidden_states.shape
        q = self.q_b_proj(q_residual).reshape(batch, seq_len, self.num_heads, self.head_dim)
        q = self.compressor_adapter.rotate_queries(q, position_ids, hidden_states.dtype)
        return self.scorer(q, compressed, hidden_states, mesh_source=self.mesh_source)

    def _select_causal(self, index_scores: Array, position_ids: Array, compressed_len: int) -> IndexerSelection:
        valid = entry_visibility(position_ids, compressed_len, self.compress_rate)
        return self.select_candidates(index_scores, self.index_topk, valid, self.mesh_source)

    def _select_causal_top_k(self, index_scores: Array, position_ids: Array, compressed_len: int) -> Array:
        return self._select_causal(index_scores, position_ids, compressed_len).indices

    @staticmethod
    def select_candidates(
        scores: Array, k: int, valid: Array | None = None, mesh_source: object | None = None
    ) -> IndexerSelection:
        """Rank compressed entries, retaining the full score domain for training."""
        if k < 0:
            raise ValueError("Selection budget must be non-negative.")
        valid = jnp.ones_like(scores, dtype=jnp.bool_) if valid is None else jnp.broadcast_to(valid, scores.shape)
        masked = jnp.where(valid, scores, -jnp.inf)
        values, indices = top_k_values_indices(masked, min(k, scores.shape[-1]), mesh_source)
        picked = jnp.take_along_axis(valid, indices, axis=-1)
        mask = topk_selection_mask(masked, values, indices) & valid if indices.shape[-1] > 0 else None
        return IndexerSelection(jnp.where(picked, indices, -1), scores, mask)

    def _advance_stream(
        self,
        hidden_states: Array,
        cache_view: tp.Any,
        *,
        trace_positions: Array,
        trace_valid: Array | None,
        advance_kwargs: dict[str, tp.Any],
    ) -> tuple[Array, tp.Any]:
        """Project kv/gate, trace, and advance the indexer compressor stream in ``cache_view``."""
        kv = self.kv_proj(hidden_states)
        gate = self.gate_proj(hidden_states)
        cache_view = trace_compressor_stream(
            cache_view,
            "indexer",
            kv=kv,
            gate=gate,
            positions=trace_positions,
            valid=trace_valid,
            rate=self.compress_rate,
            head_dim=self.head_dim,
            position_bias=self.position_bias.value,
        )
        entries, buffer_kv, buffer_gate, overlap_kv, overlap_gate = advance_compressor_stream(
            kv=kv,
            gate=gate,
            buffer_kv=cache_view.indexer_buffer_kv,
            buffer_gate=cache_view.indexer_buffer_gate,
            entries=cache_view.indexer_entries,
            position_bias=self.position_bias.value,
            rate=self.compress_rate,
            overlap_kv=cache_view.indexer_overlap_kv,
            overlap_gate=cache_view.indexer_overlap_gate,
            finalize=functools.partial(self.compressor_adapter.finalize_entries, self),
            **advance_kwargs,
        )
        cache_view = cache_view.replace(
            indexer_buffer_kv=buffer_kv,
            indexer_buffer_gate=buffer_gate,
            indexer_entries=entries,
            indexer_overlap_kv=overlap_kv,
            indexer_overlap_gate=overlap_gate,
        )
        return entries, cache_view

    def cached_extend(
        self,
        hidden_states: Float[Array, "batch block hidden"],
        q_residual: Float[Array, "batch block q_lora"],
        positions: Int[Array, "batch block"],
        valid: Array,
        cache_view: tp.Any,
        kernel_mesh: object | None = None,
    ) -> tuple[Array | None, tp.Any]:
        """Block form of the cached decode step (batched packed prefill)."""
        n_slots = cache_view.num_entry_slots
        if n_slots == 0 or self.compressor_adapter.selection_is_vacuous(self.index_topk, n_slots):
            return None, cache_view
        batch, block, _ = hidden_states.shape
        entries, cache_view = self._advance_stream(
            hidden_states,
            cache_view,
            trace_positions=positions,
            trace_valid=valid,
            advance_kwargs={"positions": positions, "valid": valid},
        )
        q = self.q_b_proj(q_residual).reshape(batch, block, self.num_heads, self.head_dim)
        q = self.compressor_adapter.rotate_queries(q, positions, hidden_states.dtype)
        weights = self.scorer.weights_proj(hidden_states).astype(jnp.float32) * self.scorer.weights_scaling
        reach = jnp.where(valid, (positions.astype(jnp.int32) + 1) // self.compress_rate, 0)
        top_k = slot_entry_topk(
            jax.lax.stop_gradient(q.astype(jnp.float32)),
            jax.lax.stop_gradient(weights),
            entries,
            reach,
            self.index_topk,
            sm_scale=float(self.scorer.softmax_scale),
            relu=True,
            precision=self.precision,
            kernel_mesh=kernel_mesh,
        )
        return top_k, cache_view

    def cached_forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        cache_view: tp.Any,
        valid: Array | None = None,
    ) -> tuple[Array | None, tp.Any]:
        """Run the indexer with cache state (prefill or decode)."""
        if hidden_states.shape[1] > 1:
            return self._cached_prefill(hidden_states, q_residual, position_ids, cache_view)
        return self._cached_decode(hidden_states, q_residual, position_ids, cache_view, valid=valid)

    def _cached_prefill(
        self, hidden_states: Array, q_residual: Array, position_ids: Array, cache_view: tp.Any
    ) -> tuple[Array | None, tp.Any]:
        seq_len = hidden_states.shape[1]
        n_windows = min(seq_len // self.compress_rate, cache_view.num_entry_slots)
        usable = n_windows * self.compress_rate
        kv, gate = self.kv_proj(hidden_states), self.gate_proj(hidden_states)
        top_k_indices = None
        if n_windows > 0:
            compressed, ca_kv, ca_gate = self._compress_windows(kv[:, :usable], gate[:, :usable])
            cache_view = cache_view.replace(
                indexer_entries=cache_view.indexer_entries.at[:, :n_windows].set(
                    compressed.astype(cache_view.indexer_entries.dtype)
                ),
                indexer_overlap_kv=ca_kv.astype(cache_view.indexer_overlap_kv.dtype),
                indexer_overlap_gate=ca_gate.astype(jnp.float32),
            )
            top_k_indices = self._select_causal_top_k(
                self._score_queries(hidden_states, q_residual, position_ids, compressed), position_ids, n_windows
            )
        remainder = seq_len - usable
        if remainder > 0:
            cache_view = cache_view.replace(
                indexer_buffer_kv=cache_view.indexer_buffer_kv.at[:, :remainder].set(
                    kv[:, usable:].astype(cache_view.indexer_buffer_kv.dtype)
                ),
                indexer_buffer_gate=cache_view.indexer_buffer_gate.at[:, :remainder].set(
                    gate[:, usable:].astype(cache_view.indexer_buffer_gate.dtype)
                ),
            )
        return top_k_indices, cache_view

    def _cached_decode(
        self,
        hidden_states: Array,
        q_residual: Array,
        position_ids: Array,
        cache_view: tp.Any,
        valid: Array | None = None,
    ) -> tuple[Array | None, tp.Any]:
        rate = self.compress_rate
        n_slots = cache_view.num_entry_slots
        if n_slots == 0:
            return None, cache_view
        if self.compressor_adapter.selection_is_vacuous(self.index_topk, n_slots):
            visible = self.compressor_adapter.entry_visibility(position_ids, cache_view.cache_position, n_slots, rate)
            entry_ids = jnp.broadcast_to(jnp.arange(n_slots, dtype=jnp.int32), visible.shape)
            return jnp.where(visible, entry_ids, -1), cache_view
        entries, cache_view = self._advance_stream(
            hidden_states,
            cache_view,
            trace_positions=cache_view.cache_position[:, None],
            trace_valid=None if valid is None else valid[:, None],
            advance_kwargs={"position": cache_view.cache_position, "valid": valid},
        )
        visible = self.compressor_adapter.entry_visibility(position_ids, cache_view.cache_position, n_slots, rate)
        top_k = min(self.index_topk, n_slots)
        live = jnp.max((cache_view.cache_position.astype(jnp.int32) + 1) // rate)
        top_k_indices = jax.lax.cond(
            live <= top_k,
            lambda _: jnp.where(
                visible[..., :top_k],
                jnp.broadcast_to(jnp.arange(top_k, dtype=jnp.int32), (*visible.shape[:-1], top_k)),
                -1,
            ),
            lambda _: (
                self.select_candidates(
                    self._score_queries(hidden_states, q_residual, position_ids, entries),
                    top_k,
                    visible,
                    self.mesh_source,
                ).indices
            ),
            operand=None,
        )
        return top_k_indices, cache_view
