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

"""DeepSeek-V4.1 text and vision-language model (``model_type="deepseek_v41"``).

Extends DeepSeek-V4 with shared per-ratio compressed-window KV sources, shared-key candidate-block
indexers, delayed-``pre`` hyper-connections, gated engram n-gram layers, CED prefill tail skip/compaction,
and vision-language ViT + aligner support with image-token router bias ``gate.bias_vl``.
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.sharding import PartitionSpec as Ps
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching.compressed_window import (
    SharedCompressedWindowCache,
    SharedCompressedWindowCacheConfig,
    SharedCompressedWindowCacheView,
    slot_partition_axes,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput, VLMCausalLMOutput
from easydel.infra.utils import ArrayParam, auto_remat
from easydel.layers import Embed, RMSNorm
from easydel.layers.attention import CompressedWindowAttention
from easydel.layers.compressed_window import (
    DECODE_ATTEND_PLATFORM,
    TRAIN_ATTEND_PLATFORM,
    GatedPoolCompressor,
    GatedPoolCompressorConfig,
    PackedSlotMeta,
    block_sink_attention,
    block_token_bias,
    build_packed_slot_meta,
    gather_selected_entries,
    grid_to_tokens,
    occupied_columns,
    packed_block_size,
    packed_row_of_token,
    raise_if_runtime_true,
    reject_packed_or_padded_batch,
    ring_prefill_write,
    ring_slot_positions,
    ring_visibility_bias,
    run_column_blocks,
    tokens_to_grid,
    window_token_bias,
)
from easydel.layers.engram import ENGRAM_TABLE_KEY_RE, EngramModelMixin, GatedEngram
from easydel.layers.indexer import (
    SharedKeyIndexer,
    SharedKeyIndexerConfig,
    indexer_distillation_loss,
    resolve_index_scoring_kernel,
    select_candidate_blocks,
    selection_bias,
)
from easydel.layers.residual import (
    HyperStreamSharding,
    ManifoldHyperConnection,
    ManifoldHyperConnectionConfig,
    manifold_collapse,
    manifold_residual_write,
)
from easydel.layers.rotary import apply_rope_interleaved_partial, labeled_rope_cos_sin
from easydel.modules._base import BaseCausalLMModule, BaseVisionLanguageModule
from easydel.modules.deepseek_v4.modeling_deepseek_v4 import (
    DEEPSEEK_V4_KEY_RULES,
    DEEPSEEK_V4_LEAF_ALIASES,
    DeepseekV4SparseMoeBlock,
    mtp_stage_block_rule,
)
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map

from .deepseek_v41_configuration import DeepseekV41Config
from .modeling_deepseek_v41_vision import (
    TOKEN_TYPE_IMAGE,
    TOKEN_TYPE_IMAGE_END,
    TOKEN_TYPE_IMAGE_NEW_LINE,
    TOKEN_TYPE_IMAGE_START,
    DeepseekV41Aligner,
    DeepseekV41VisionModel,
)

# Attend platforms (shared defaults in ``easydel.layers.compressed_window``); module globals so tests can pin a backend.
_DECODE_KERNEL_PLATFORM = DECODE_ATTEND_PLATFORM
_TRAIN_KERNEL_ENABLED = True
_TRAIN_KERNEL_PLATFORM = TRAIN_ATTEND_PLATFORM

_SharedState = dict[str, Array | None]
_SHARED_KEYS = ("compress_kv", "index_k", "topk", "candidates", "indexer_aux")


def _ced_decoder_tail(config: DeepseekV41Config) -> tuple[int, int] | None:
    """Return ``(first_tail_layer, reach)`` of the window-only decoder tail, or ``None`` when absent."""
    num_layers = int(config.num_hidden_layers)
    sources = [int(s) for s in config.kv_source_layer_ids if int(s) < num_layers]
    start = max(sources) + 1 if sources else 0
    if start >= num_layers or any(config.owns_index_keys(i) for i in range(start, num_layers)):
        return None
    window = int(config.sliding_window)
    return start, window + (num_layers - start - 1) * (window - 1)


_CED_COMPACT_DIVISOR = 8


class _CedCompactPlan(tp.NamedTuple):
    """Packed sub-stream of a step's live tokens for CED decoder-tail compaction."""

    token_index: Array
    meta: PackedSlotMeta
    col_offset: Array


def _ced_compact_plan(
    live: Bool[Array, " tokens"],
    query_start_loc: Array,
    num_seqs: Array,
    recurrent_state_indices: Array | None,
    position_ids: Array,
    num_slots: int,
    length: int,
) -> _CedCompactPlan:
    """Compact a packed step to its live tokens, preserving per-request contiguity and order."""
    total = live.shape[0]
    qsl = query_start_loc.astype(jnp.int32).reshape(-1)
    num_rows = qsl.shape[0] - 1
    row_of_token = packed_row_of_token(qsl, jnp.arange(total, dtype=jnp.int32))
    live_per_row = jax.ops.segment_sum(live.astype(jnp.int32), row_of_token, num_segments=num_rows)
    new_qsl = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(live_per_row).astype(jnp.int32)])
    index = jnp.flatnonzero(live, size=length, fill_value=total).astype(jnp.int32)
    positions = jnp.take(position_ids.astype(jnp.int32).reshape(-1), index, mode="clip")[None]
    meta = build_packed_slot_meta(
        query_start_loc=new_qsl,
        num_seqs=num_seqs,
        recurrent_state_indices=recurrent_state_indices,
        position_ids=positions,
        num_slots=num_slots,
    )
    slots_by_row = (
        jnp.arange(num_rows, dtype=jnp.int32)
        if recurrent_state_indices is None
        else recurrent_state_indices.astype(jnp.int32).reshape(-1)[:num_rows]
    )
    live_rows = jnp.clip(num_seqs.reshape(-1)[0].astype(jnp.int32), 0, num_rows)
    target = jnp.where(jnp.arange(num_rows, dtype=jnp.int32) < live_rows, slots_by_row, num_slots)
    dead_prefix = (qsl[1:] - qsl[:-1]) - live_per_row
    col_offset = jnp.zeros((num_slots,), jnp.int32).at[target].set(dead_prefix, mode="drop")
    return _CedCompactPlan(index, meta, col_offset)


def _ced_shift_grid(grid: Array, col_offset: Array) -> Array:
    """Shift a per-column ``[num_slots, width, ...]`` grid left by ``col_offset[slot]`` (edge-clipped)."""
    width = grid.shape[1]
    cols = jnp.clip(jnp.arange(width, dtype=jnp.int32)[None, :] + col_offset[:, None], 0, width - 1)
    return jax.vmap(lambda g, c: jnp.take(g, c, axis=0))(grid, cols)


class DeepseekV41Compressor(GatedPoolCompressor):
    """V4.1 binding of :class:`~easydel.layers.compressed_window.GatedPoolCompressor`."""

    def __init__(
        self,
        config: DeepseekV41Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            GatedPoolCompressorConfig(
                hidden_size=config.hidden_size,
                head_dim=config.head_dim,
                ratio=config.layer_compress_ratio(layer_idx),
                rms_norm_eps=config.rms_norm_eps,
                initializer_range=config.initializer_range,
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class DeepseekV41Indexer(SharedKeyIndexer):
    """Chooses up to ``index_topk`` compressed entries per query using shared-key scoring."""

    def __init__(
        self,
        config: DeepseekV41Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            SharedKeyIndexerConfig(
                hidden_size=config.hidden_size,
                q_lora_rank=config.q_lora_rank,
                index_n_heads=config.index_n_heads,
                index_head_dim=config.index_head_dim,
                index_topk=config.index_topk,
                ratio=config.layer_compress_ratio(layer_idx),
                key_input_dim=config.head_dim,
                owns_keys=config.owns_index_keys(layer_idx),
                is_candidate_source=layer_idx == config.candidate_source_layer_id,
                uses_candidates=config.uses_candidates(layer_idx),
                candidate_topk_blocks=config.candidate_topk_blocks,
                candidate_block_size=config.candidate_block_size,
                rms_norm_eps=config.rms_norm_eps,
                initializer_range=config.initializer_range,
                scoring_kernel=resolve_index_scoring_kernel(config.index_scoring_kernel),
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.config = config
        self.mesh_source = config

    def index_keys(self, latent: Array, cos: Array, sin: Array) -> Array:
        """Index keys ``[B, T, index_head_dim]`` from the KV source's pre-RoPE latent."""
        return self.keys_from_latent(
            latent, lambda keys: apply_rope_interleaved_partial(keys[:, None], cos, sin, unsqueeze_dim=1)[:, 0]
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        index_k: Array | None,
        cos: Array,
        sin: Array,
        candidates: Array | None,
        positions: Int[Array, "batch seq"],
        return_scores: bool = False,
        slot_axes: tp.Sequence[str] = (),
    ) -> tuple[Array, Array | None] | tuple[Array, Array | None, Array]:
        """Return ``(topk [B, S, k], candidate_blocks_or_None[, scores])``."""
        return super().forward(
            hidden_states,
            q_residual,
            index_k,
            lambda q: apply_rope_interleaved_partial(q, cos, sin, unsqueeze_dim=2),
            candidates,
            positions,
            return_scores=return_scores,
            kernel_mesh=getattr(self.config, "mesh", None),
            slot_axes=slot_axes,
        )


class DeepseekV41Attention(CompressedWindowAttention):
    """Shared-KV MQA with sinks over a sliding window plus indexer-selected compressed entries."""

    def __init__(
        self,
        config: DeepseekV41Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            rope_label=config.rope_label(layer_idx),
        )
        self.ratio = config.layer_compress_ratio(layer_idx)
        layer_kwargs = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.compressor = (
            DeepseekV41Compressor(config, layer_idx, **layer_kwargs) if config.is_kv_source(layer_idx) else None
        )
        self.indexer = (
            DeepseekV41Indexer(config, layer_idx, **layer_kwargs) if config.is_index_source(layer_idx) else None
        )

    def _attend(self, q: Array, kv: Array, token_valid: Array, entry_topk: Array | None) -> Array:
        """Full-sequence attention over ``[own token KVs | compressed entries]``."""
        if _TRAIN_KERNEL_ENABLED:
            return self.fused_full_attend(
                q,
                kv,
                jnp.zeros((q.shape[0], q.shape[2], 0), jnp.float32),
                platform=_TRAIN_KERNEL_PLATFORM,
                token_valid=token_valid,
                entry_topk=entry_topk,
            )
        batch, _, seq, _ = q.shape
        num_entries = kv.shape[1] - seq
        token_bias = window_token_bias(token_valid, self.sliding_window)
        entry_bias = (
            jnp.zeros((batch, 1, seq, num_entries), jnp.float32)
            if entry_topk is None
            else selection_bias(entry_topk, num_entries)
        )
        return self.sink_attend(q, kv, jnp.concatenate([token_bias, entry_bias], axis=-1))

    def _write_window_prefill(self, view: SharedCompressedWindowCacheView, kv: Array) -> SharedCompressedWindowCacheView:
        return view.replace(window_kv=ring_prefill_write(view.window_kv, kv, self.sliding_window))

    def _write_source_prefill(
        self,
        view: SharedCompressedWindowCacheView,
        hidden_states: Array,
        compress_kv: Array | None,
        index_k: Array | None,
    ) -> SharedCompressedWindowCacheView:
        seq, ratio = hidden_states.shape[1], self.ratio
        groups = seq // ratio
        updates: dict[str, Array] = {}
        if compress_kv is not None:
            updates["compressed_kv"] = self._slot(
                view.compressed_kv.at[:, :groups].set(self._slot(compress_kv.astype(view.compressed_kv.dtype), view)),
                view,
            )
            if index_k is not None and view.index_k is not None:
                updates["index_k"] = self._slot(
                    view.index_k.at[:, :groups].set(self._slot(index_k.astype(view.index_k.dtype), view)), view
                )
        remainder = seq - groups * ratio
        if ratio > 1 and remainder:
            kv_tail, score_tail = self.compressor.project(hidden_states[:, groups * ratio :])
            updates["compressor_kv_state"] = view.compressor_kv_state.at[:, :remainder].set(kv_tail)
            updates["compressor_score_state"] = view.compressor_score_state.at[:, :remainder].set(score_tail)
        return view.replace(**updates)

    def _scatter_compressed(
        self,
        view: SharedCompressedWindowCacheView,
        latent: Array,
        closed: Array,
        entry: Array,
        rows: Array,
        dtype: jnp.dtype,
        *,
        single_token: bool,
    ) -> SharedCompressedWindowCacheView:
        """RoPE emitted latents and scatter them into ``compressed_kv`` and optional ``index_k``."""
        group_pos = (entry * self.ratio)[:, None] if single_token else (entry * self.ratio)
        cos_g, sin_g = labeled_rope_cos_sin(self.config, "compress", group_pos, dtype)
        target = jnp.where(closed, entry, view.compressed_kv.shape[1])
        rotated = apply_rope_interleaved_partial(latent[:, None], cos_g, sin_g, unsqueeze_dim=1)[:, 0]
        compressed = rotated[:, 0] if single_token else rotated
        updates = {
            "compressed_kv": self._slot(
                view.compressed_kv.at[rows, target].set(
                    self._slot(compressed.astype(view.compressed_kv.dtype), view), mode="drop"
                ),
                view,
            )
        }
        if view.index_k is not None:
            keys_raw = self.indexer.index_keys(latent, cos_g, sin_g)
            keys = self._slot((keys_raw[:, 0] if single_token else keys_raw).astype(view.index_k.dtype), view)
            updates["index_k"] = self._slot(view.index_k.at[rows, target].set(keys, mode="drop"), view)
        return view.replace(**updates)

    def _compress_step(
        self,
        hidden_states: Array,
        view: SharedCompressedWindowCacheView,
        position: Array,
        live: Array | None = None,
    ) -> SharedCompressedWindowCacheView:
        batch, ratio = hidden_states.shape[0], self.ratio
        live = jnp.ones((batch,), dtype=bool) if live is None else live
        projections = self.compressor.project(hidden_states) if ratio > 1 else None
        latent, kv_state, score_state, closed, entry = self.compressor.decode_step(
            hidden_states, view.compressor_kv_state, view.compressor_score_state, position, projections=projections
        )
        closed = closed & live
        if ratio > 1:
            keep = live[:, None, None]
            view = view.replace(
                compressor_kv_state=self._replicate(jnp.where(keep, kv_state, view.compressor_kv_state)),
                compressor_score_state=self._replicate(jnp.where(keep, score_state, view.compressor_score_state)),
            )
            view = self._write_trace(view, projections, position[:, None], live[:, None])
        return self._scatter_compressed(
            view, latent, closed, entry, jnp.arange(batch), hidden_states.dtype, single_token=True
        )

    def _write_trace(
        self,
        view: SharedCompressedWindowCacheView,
        projections: tuple[Array, Array],
        positions: Array,
        valid: Array,
    ) -> SharedCompressedWindowCacheView:
        if view.compressor_trace_kv is None:
            return view
        kv_t, score_t = projections
        trace_len = view.compressor_trace_kv.shape[1]
        rows = jnp.arange(positions.shape[0])[:, None]
        slot = jnp.where(valid, positions.astype(jnp.int32) % trace_len, trace_len)
        return view.replace(
            compressor_trace_kv=self._replicate(
                view.compressor_trace_kv.at[rows, slot].set(kv_t.astype(jnp.float32), mode="drop")
            ),
            compressor_trace_score=self._replicate(
                view.compressor_trace_score.at[rows, slot].set(score_t.astype(jnp.float32), mode="drop")
            ),
        )

    def _replicate(self, x: Array | None) -> Array | None:
        return None if x is None else spx.with_sharding_constraint(x, Ps(), mesh=getattr(self.config, "mesh", None))

    def _slot(self, x: Array | None, view: SharedCompressedWindowCacheView | None) -> Array | None:
        if x is None:
            return None
        meta = getattr(view, "metadata", None)
        spec = meta.slot_spec(x.ndim) if meta is not None else Ps()
        return spx.with_sharding_constraint(x, spec, mesh=getattr(self.config, "mesh", None))

    @staticmethod
    def _slot_axes(view: SharedCompressedWindowCacheView | None) -> tuple[str, ...]:
        meta = getattr(view, "metadata", None)
        return tuple(getattr(meta, "slot_axes", ()) or ())

    def _indexer_aux_active(self, cache_view: SharedCompressedWindowCacheView | None) -> bool:
        return (
            self.indexer is not None
            and cache_view is None
            and self.ratio > 0
            and float(self.config.indexer_aux_loss_coef) > 0.0
        )

    def _full(
        self,
        hidden_states: Array,
        q: Array,
        kv: Array,
        q_residual: Array,
        cos: Array,
        sin: Array,
        position_ids: Array,
        token_valid: Array,
        shared: _SharedState,
        cache_view: SharedCompressedWindowCacheView | None,
    ) -> tuple[Array, _SharedState, SharedCompressedWindowCacheView | None]:
        seq = hidden_states.shape[1]
        aux_active = self._indexer_aux_active(cache_view)
        if cache_view is not None:
            cache_view = self._write_window_prefill(cache_view, kv)
        entry_topk = None
        if self.ratio > 0:
            shared = dict(shared)
            if self.compressor is not None:
                latent = self.compressor(hidden_states)
                compress_kv = index_k = None
                if latent is not None:
                    groups = latent.shape[1]
                    group_positions = position_ids[:, : groups * self.ratio : self.ratio]
                    cos_g, sin_g = labeled_rope_cos_sin(self.config, "compress", group_positions, hidden_states.dtype)
                    if self.indexer is not None and self.indexer.owns_keys:
                        key_latent = jax.lax.stop_gradient(latent) if aux_active else latent
                        index_k = self.indexer.index_keys(key_latent, cos_g, sin_g)
                    compress_kv = apply_rope_interleaved_partial(latent[:, None], cos_g, sin_g, unsqueeze_dim=1)[:, 0]
                shared["compress_kv"] = compress_kv
                shared["index_k"] = index_k
                if cache_view is not None:
                    cache_view = self._write_source_prefill(cache_view, hidden_states, compress_kv, index_k)
            index_scores = None
            if self.indexer is not None:
                if aux_active:
                    topk, published, index_scores = self.indexer(
                        jax.lax.stop_gradient(hidden_states),
                        jax.lax.stop_gradient(q_residual),
                        shared["index_k"],
                        cos,
                        sin,
                        shared["candidates"],
                        position_ids,
                        return_scores=True,
                    )
                else:
                    topk, published = self.indexer(
                        hidden_states, q_residual, shared["index_k"], cos, sin, shared["candidates"], position_ids
                    )
                shared["topk"] = topk
                if published is not None:
                    shared["candidates"] = published
            compress_kv = shared["compress_kv"]
            if compress_kv is not None and compress_kv.shape[1] > 0:
                if index_scores is not None:
                    aux = indexer_distillation_loss(
                        q,
                        compress_kv,
                        index_scores,
                        scaling=self.scaling,
                        window_kv=kv,
                        sinks=self.sinks.value,
                        token_valid=token_valid,
                        window=self.sliding_window,
                        precision=self.precision,
                    )
                    previous = shared.get("indexer_aux")
                    shared["indexer_aux"] = aux if previous is None else previous + aux
                kv = jnp.concatenate([kv, compress_kv.astype(kv.dtype)], axis=1)
                entry_topk = shared["topk"]
        attn_output = self._attend(q, kv, token_valid, entry_topk)
        if cache_view is not None:
            cache_view = cache_view.replace(cache_position=cache_view.cache_position + seq)
        return attn_output, shared, cache_view

    def _decode(
        self,
        hidden_states: Array,
        q: Array,
        kv: Array,
        q_residual: Array,
        cos: Array,
        sin: Array,
        position_ids: Array,
        shared: _SharedState,
        view: SharedCompressedWindowCacheView,
        valid: Array | None = None,
    ) -> tuple[Array, _SharedState, SharedCompressedWindowCacheView]:
        old_position = view.cache_position
        position = position_ids[:, 0].astype(jnp.int32)
        live = jnp.ones(position.shape, dtype=bool) if valid is None else valid.astype(bool)
        window = self.sliding_window
        rows = jnp.arange(position.shape[0])
        slot = jnp.where(live, position % window, window)
        ring = view.window_kv.at[rows, slot].set(kv[:, 0].astype(view.window_kv.dtype), mode="drop")
        view = view.replace(window_kv=ring)
        keys = ring.astype(kv.dtype)
        bias = ring_visibility_bias(ring_slot_positions(position, window))
        if self.ratio > 0:
            shared = dict(shared)
            if self.compressor is not None:
                view = self._compress_step(hidden_states, view, position, live)
                shared["compress_kv"], shared["index_k"] = view.compressed_kv, view.index_k
            if self.indexer is not None:
                topk, published = self.indexer(
                    hidden_states,
                    q_residual,
                    shared["index_k"],
                    cos,
                    sin,
                    shared["candidates"],
                    position_ids,
                    slot_axes=self._slot_axes(view),
                )
                shared["topk"] = topk
                if published is not None:
                    shared["candidates"] = published
            entries, topk = shared["compress_kv"], shared["topk"][:, 0]
            if entries is not None and topk.shape[-1] > 0:
                gathered, gathered_bias = gather_selected_entries(entries, topk)
                keys = jnp.concatenate([keys, gathered.astype(kv.dtype)], axis=1)
                bias = jnp.concatenate([bias, gathered_bias], axis=-1)
        attn_output = self.fused_decode_attend(q, keys, bias[:, None, :], platform=_DECODE_KERNEL_PLATFORM)
        return attn_output, shared, view.replace(cache_position=jnp.where(live, position + 1, old_position))

    def _extend_compress(
        self,
        hidden_states: Array,
        view: SharedCompressedWindowCacheView,
        positions: Array,
        valid: Array,
    ) -> SharedCompressedWindowCacheView:
        slots, ratio = positions.shape[0], self.ratio
        projections = self.compressor.project(hidden_states) if ratio > 1 else None
        latent, kv_state, score_state, closed, entry = self.compressor.extend_step(
            hidden_states,
            view.compressor_kv_state,
            view.compressor_score_state,
            positions,
            valid,
            projections=projections,
        )
        if ratio > 1:
            view = view.replace(
                compressor_kv_state=self._replicate(kv_state), compressor_score_state=self._replicate(score_state)
            )
            view = self._write_trace(view, projections, positions, valid)
        return self._scatter_compressed(
            view, latent, closed, entry, jnp.arange(slots)[:, None], hidden_states.dtype, single_token=False
        )

    def _extend(
        self,
        hidden_states: Array,
        q: Array,
        kv: Array,
        q_residual: Array,
        cos: Array,
        sin: Array,
        positions: Array,
        valid: Array,
        shared: _SharedState,
        view: SharedCompressedWindowCacheView,
    ) -> tuple[Array, _SharedState, SharedCompressedWindowCacheView]:
        slots, block = positions.shape
        window = self.sliding_window
        rows = jnp.arange(slots)[:, None]
        positions = positions.astype(jnp.int32)
        n_valid = jnp.sum(valid, axis=1).astype(jnp.int32)
        ring = view.window_kv
        token_bias = block_token_bias(positions, valid, window)
        token_keys = jnp.concatenate([ring.astype(kv.dtype), kv], axis=1)
        write_slot = jnp.where(valid, positions % window, window)
        view = view.replace(window_kv=ring.at[rows, write_slot].set(kv.astype(ring.dtype), mode="drop"))

        gathered = gathered_bias = None
        if self.ratio > 0:
            shared = dict(shared)
            if self.compressor is not None:
                view = self._extend_compress(hidden_states, view, positions, valid)
                shared["compress_kv"], shared["index_k"] = view.compressed_kv, view.index_k
            if self.indexer is not None:
                topk, published = self.indexer(
                    hidden_states,
                    q_residual,
                    shared["index_k"],
                    cos,
                    sin,
                    shared["candidates"],
                    positions,
                    slot_axes=self._slot_axes(view),
                )
                shared["topk"] = topk
                if published is not None:
                    shared["candidates"] = published
            entries, topk = shared["compress_kv"], shared["topk"]
            k = topk.shape[-1]
            if entries is not None and k > 0:
                flat, flat_bias = gather_selected_entries(entries, topk.reshape(slots, block * k))
                gathered = flat.reshape(slots, block, k, -1).astype(kv.dtype)
                gathered_bias = flat_bias.reshape(slots, block, k)

        out = block_sink_attention(
            q,
            token_keys,
            token_bias,
            self.sinks.value,
            scaling=self.scaling,
            gathered=gathered,
            gathered_bias=gathered_bias,
            precision=self.precision,
        )
        new_position = jnp.where(n_valid > 0, positions[:, 0] + n_valid, view.cache_position)
        return out, shared, view.replace(cache_position=new_position)

    def _packed(
        self,
        hidden_states: Array,
        q: Array,
        kv: Array,
        q_residual: Array,
        cos: Array,
        sin: Array,
        shared: _SharedState,
        view: SharedCompressedWindowCacheView,
        meta: PackedSlotMeta,
    ) -> tuple[Array, _SharedState, SharedCompressedWindowCacheView]:
        """Serve a packed multi-request stream against per-slot state via block/column scan."""
        total, num_slots = hidden_states.shape[1], view.cache_position.shape[0]
        view = view.reset_rows(meta.valid_grid[:, 0] & (meta.positions_grid[:, 0] == 0), stream_state_only=True)
        slot_tok, col_tok = meta.slot_of_token, meta.col_of_token
        shared_in = shared

        def _grid(view: SharedCompressedWindowCacheView, block: int):
            width = -(-total // block) * block

            def to_grid(values: Array) -> Array:
                return tokens_to_grid(values, slot_tok, col_tok, num_slots, width)

            def pad_cols(grid: Array) -> Array:
                return grid if width == total else jnp.pad(grid, ((0, 0), (0, width - total)))

            hidden_grid, qres_grid = to_grid(hidden_states[0]), to_grid(q_residual[0])
            q_grid, kv_grid = to_grid(q[0].transpose(1, 0, 2)), to_grid(kv[0])
            cos_grid, sin_grid = to_grid(cos[0]), to_grid(sin[0])
            pos_grid, valid_grid = pad_cols(meta.positions_grid), pad_cols(meta.valid_grid)

            shared = dict(shared_in)
            if self.ratio > 0 and self.compressor is not None:
                shared["compress_kv"], shared["index_k"] = view.compressed_kv, view.index_k
            index_k = shared.get("index_k")
            entries = 0 if index_k is None else index_k.shape[1]
            has_indexer = self.ratio > 0 and self.indexer is not None
            publishes = has_indexer and self.indexer.is_candidate_source
            k = min(self.indexer.index_topk, entries) if has_indexer else 0
            topk_grid = jnp.full((num_slots, width, k), -1, dtype=jnp.int32)
            cand_grid = jnp.full(
                (num_slots, width, self.indexer.candidate_width(entries) if publishes else 0), -1, dtype=jnp.int32
            )
            num_used = occupied_columns(valid_grid)
            acc = jnp.zeros((width, num_slots, self.num_heads, self.head_dim), dtype=view.window_kv.dtype)

            def _slice_shared(slicer):
                step_shared = dict(shared)
                if self.ratio > 0:
                    if self.indexer is None:
                        step_shared["topk"] = slicer(shared["topk"])
                    elif self.indexer.uses_candidates:
                        step_shared["candidates"] = slicer(shared["candidates"])
                return step_shared

            def _record_indexer(tgrid, cgrid, out_shared, start):
                if has_indexer:
                    tgrid = jax.lax.dynamic_update_slice_in_dim(tgrid, out_shared["topk"], start, axis=1)
                    if publishes:
                        cgrid = jax.lax.dynamic_update_slice_in_dim(cgrid, out_shared["candidates"], start, axis=1)
                return tgrid, cgrid

            def block_step(start: Array, carry):
                v, acc, tgrid, cgrid = carry

                def cols(grid: Array) -> Array:
                    return jax.lax.dynamic_slice_in_dim(grid, start, block, axis=1)

                attn, out_shared, v = self._extend(
                    cols(hidden_grid),
                    cols(q_grid).transpose(0, 2, 1, 3),
                    cols(kv_grid),
                    cols(qres_grid),
                    cols(cos_grid),
                    cols(sin_grid),
                    cols(pos_grid),
                    cols(valid_grid),
                    _slice_shared(cols),
                    v,
                )
                acc = jax.lax.dynamic_update_slice_in_dim(
                    acc, attn.transpose(2, 0, 1, 3).astype(acc.dtype), start, axis=0
                )
                tgrid, cgrid = _record_indexer(tgrid, cgrid, out_shared, start)
                return v, acc, tgrid, cgrid

            def column_step(col: Array, carry):
                v, acc, tgrid, cgrid = carry

                def col1(grid: Array) -> Array:
                    return jax.lax.dynamic_slice_in_dim(grid, col, 1, axis=1)

                q_col = jax.lax.dynamic_index_in_dim(q_grid, col, axis=1, keepdims=False)[:, :, None, :]
                attn, out_shared, v = self._decode(
                    col1(hidden_grid),
                    q_col,
                    col1(kv_grid),
                    col1(qres_grid),
                    col1(cos_grid),
                    col1(sin_grid),
                    col1(pos_grid),
                    _slice_shared(col1),
                    v,
                    valid=jax.lax.dynamic_index_in_dim(valid_grid, col, axis=1, keepdims=False),
                )
                acc = jax.lax.dynamic_update_index_in_dim(acc, attn[:, :, 0, :].astype(acc.dtype), col, axis=0)
                tgrid, cgrid = _record_indexer(tgrid, cgrid, out_shared, col)
                return v, acc, tgrid, cgrid

            view, acc, topk_grid, cand_grid = run_column_blocks(
                block_step if block > 1 else column_step,
                (view, acc, topk_grid, cand_grid),
                num_used=num_used,
                block=block,
            )
            if self.ratio > 0:
                if self.compressor is not None:
                    shared["compress_kv"], shared["index_k"] = view.compressed_kv, view.index_k
                if has_indexer:
                    shared["topk"] = topk_grid
                    if publishes:
                        shared["candidates"] = cand_grid
            attn = grid_to_tokens(acc, slot_tok, col_tok, num_slots)[None]
            return attn.transpose(0, 2, 1, 3), shared, view

        block = packed_block_size(total, num_slots, self.sliding_window, cap_by_slot_share=True)
        if block == 1 and 1 < total <= self.sliding_window:
            return jax.lax.cond(
                occupied_columns(meta.valid_grid) <= 1, lambda v: _grid(v, 1), lambda v: _grid(v, total), view
            )
        return _grid(view, block)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        position_embeddings: dict[str, tuple[Array, Array]],
        position_ids: Int[Array, "batch seq"],
        token_valid: Bool[Array, "batch seq"] | None,
        shared: _SharedState,
        cache_view: SharedCompressedWindowCacheView | None = None,
        packed_meta: PackedSlotMeta | None = None,
    ) -> tuple[Array, _SharedState, SharedCompressedWindowCacheView | None]:
        """Run V4.1 attention and return ``(output, shared, cache_view)``."""
        _, seq, _ = hidden_states.shape
        cos, sin = position_embeddings[self.rope_label]
        q_residual, q = self.project_query(hidden_states, cos, sin)
        kv = self.project_kv(hidden_states, cos, sin, layout=self._replicate if cache_view is not None else None)

        if cache_view is not None and packed_meta is not None:
            attn_output, shared, cache_view = self._packed(
                hidden_states, q, kv, q_residual, cos, sin, shared, cache_view, packed_meta
            )
        elif cache_view is not None and seq == 1:
            attn_output, shared, cache_view = self._decode(
                hidden_states, q, kv, q_residual, cos, sin, position_ids, shared, cache_view
            )
        else:
            attn_output, shared, cache_view = self._full(
                hidden_states, q, kv, q_residual, cos, sin, position_ids, token_valid, shared, cache_view
            )
        if cache_view is not None:
            cache_view = cache_view.constrain_layout(getattr(self.config, "mesh", None))
        return self.project_output(attn_output.transpose(0, 2, 1, 3), cos, sin), shared, cache_view


class DeepseekV41SparseMoeBlock(DeepseekV4SparseMoeBlock):
    """DeepSeek-V4 learned top-k MoE block plus optional V4.1 image-token router bias ``gate.bias_vl``."""

    def __init__(
        self,
        config: DeepseekV41Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        image_router_bias: bool = False,
    ):
        super().__init__(config, layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.has_image_router_bias = bool(image_router_bias)
        if image_router_bias:
            self.gate.bias_vl = ArrayParam.bound(
                shape=(config.n_routed_experts,),
                dtype=jnp.float32,
                init_method="zeros",
                key=rngs.param,
                axis_names=(None,),
            )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        input_ids: Int[Array, "batch seq"] | None = None,
        image_mask: Bool[Array, "batch seq"] | None = None,
        *,
        post_write_gate: Float[Array, "batch seq hc"] | None = None,
    ) -> tuple[Array, Array]:
        """Route tokens through experts (selecting with ``bias_vl`` on image tokens when present)."""
        if image_mask is None:
            return super().forward(hidden_states, input_ids, post_write_gate=post_write_gate)
        if not self.has_image_router_bias:
            raise ValueError("image_mask requires a block built with image_router_bias=True (vision enabled).")
        num_experts = self.config.n_routed_experts
        correction_bias = self.gate.e_score_correction_bias.value.astype(jnp.float32)
        image_bias = self.gate.bias_vl.value.astype(jnp.float32)
        flag = image_mask.reshape(-1)

        def _image_gate(flat_hidden: Array) -> Array:
            scores = self.gate(flat_hidden)
            return jnp.concatenate([scores, flag[:, None].astype(scores.dtype)], axis=-1)

        def _select_with_image_bias(augmented: Array, pre_bias_logits: Array | None, k: int) -> tuple[Array, Array]:
            bias = jnp.where(augmented[:, num_experts:] > 0.5, image_bias[None, :], correction_bias[None, :])
            return self._select_hook(bias)(augmented[:, :num_experts], pre_bias_logits, k)

        return self._run_moe(
            hidden_states,
            gate_layer=_image_gate,
            select_hook=_select_with_image_bias,
            post_write_gate=post_write_gate,
            drop_extra_router_cols=True,
        )


class DeepseekV41DecoderLayer(spx.Module):
    """One V4.1 block: optional engram, attention, and MoE between delayed-``pre`` hyper-connections."""

    def __init__(
        self,
        config: DeepseekV41Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        image_router_bias: bool = False,
    ):
        self.precision = precision
        layer_kwargs = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        norm_kwargs = dict(
            dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        hc_cfg = ManifoldHyperConnectionConfig.from_model_config(config)
        self.self_attn = DeepseekV41Attention(config, layer_idx, **layer_kwargs)
        self.mlp = DeepseekV41SparseMoeBlock(config, layer_idx, image_router_bias=image_router_bias, **layer_kwargs)
        self.input_layernorm = RMSNorm(**norm_kwargs)
        self.post_attention_layernorm = RMSNorm(**norm_kwargs)
        self.attn_hc = ManifoldHyperConnection(hc_cfg, **layer_kwargs, mesh_source=config)
        self.ffn_hc = ManifoldHyperConnection(hc_cfg, **layer_kwargs, mesh_source=config)
        self.engram = (
            GatedEngram.from_config(config, layer_idx, **layer_kwargs) if layer_idx in config.engram_layer_ids else None
        )

    def forward(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        pre_mix: Float[Array, "batch seq hc"],
        position_embeddings: dict[str, tuple[Array, Array]],
        position_ids: Int[Array, "batch seq"],
        token_valid: Bool[Array, "batch seq"] | None,
        shared: _SharedState,
        engram_hash_ids: Array | None = None,
        output_router_logits: bool = False,
        engram_rows: Array | None = None,
        engram_scales: Array | None = None,
        cache_view: SharedCompressedWindowCacheView | None = None,
        packed_meta: PackedSlotMeta | None = None,
        image_mask: Bool[Array, "batch seq"] | None = None,
        capture_main_hidden: bool = False,
    ) -> tuple[Array, Array, _SharedState, Array | None, SharedCompressedWindowCacheView | None, Array | None]:
        """Run one V4.1 decoder block and return ``(streams, ffn_pre, shared, router, cache_view, main_hidden)``."""
        if self.engram is not None:
            idx = self.engram.layer_hash_index
            gathered = None if engram_rows is None else (engram_rows[:, :, idx], engram_scales[:, :, idx])
            hidden_streams = self.engram(
                hidden_streams,
                None if engram_hash_ids is None else engram_hash_ids[:, :, idx],
                None if image_mask is None else ~image_mask,
                gathered=gathered,
            )

        main_hidden = hidden_streams.mean(axis=2) if capture_main_hidden else None

        attn_pre, attn_post, attn_comb = self.attn_hc.coefficients(hidden_streams)
        attn_output, shared, cache_view = self.self_attn(
            self.input_layernorm(manifold_collapse(pre_mix, hidden_streams)),
            position_embeddings,
            position_ids,
            token_valid,
            shared,
            cache_view=cache_view,
            packed_meta=packed_meta,
        )
        hidden_streams = manifold_residual_write(
            hidden_streams, attn_output, attn_post, attn_comb, precision=self.precision
        )

        ffn_pre, ffn_post, ffn_comb = self.ffn_hc.coefficients(hidden_streams)
        mlp_input = self.post_attention_layernorm(manifold_collapse(attn_pre, hidden_streams))
        post_write_gate = self.ffn_hc.fused_post_write_gate(hidden_streams, ffn_post, ffn_comb)
        mlp_output, router_logits = (
            self.mlp(mlp_input, post_write_gate=post_write_gate)
            if image_mask is None
            else self.mlp(mlp_input, image_mask=image_mask, post_write_gate=post_write_gate)
        )
        hidden_streams = manifold_residual_write(
            hidden_streams, mlp_output, ffn_post, ffn_comb, precision=self.precision
        )
        return hidden_streams, ffn_pre, shared, router_logits if output_router_logits else None, cache_view, main_hidden


@auto_pytree
class DeepseekV41ModelOutput(MoeModelOutput):
    """:class:`MoeModelOutput` plus DSpark ``main_hidden``."""

    main_hidden: Array | None = None


@auto_pytree
class DeepseekV41CausalLMOutput(MoeCausalLMOutput):
    """:class:`MoeCausalLMOutput` plus ``main_hidden``."""

    main_hidden: Array | None = None


@auto_pytree
class DeepseekV41VLMOutput(VLMCausalLMOutput):
    """:class:`VLMCausalLMOutput` plus ``main_hidden``."""

    main_hidden: Array | None = None


@register_module(TaskType.BASE_MODULE, config=DeepseekV41Config, model_type="deepseek_v41")
class DeepseekV41Model(EngramModelMixin, EasyDeLBaseModule):
    """DeepSeek-V4.1 decoder backbone (stateless forward, cached prefill/decode, eSurge packed serving)."""

    esurge_cache_family: tp.ClassVar[str] = "compressed_window"
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: DeepseekV41Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        image_router_bias: bool = False,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if float(config.gate_temp) != 1.0:
            raise NotImplementedError("DeepSeek-V4.1 router gate_temp != 1.0 is not supported by the shared V4 router.")
        num_layers = config.num_hidden_layers
        with self.assign_layer_stage(0, total_layers=num_layers):
            self.embed_tokens = Embed(
                config.vocab_size, config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        remat_layer_block = auto_remat(
            DeepseekV41DecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for layer_idx in range(num_layers):
            with self.assign_layer_stage(layer_idx, total_layers=num_layers):
                self.layers.append(
                    remat_layer_block(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                        image_router_bias=image_router_bias,
                    )
                )
        with self.assign_layer_stage(max(0, num_layers - 1), total_layers=num_layers):
            self.norm = RMSNorm(
                dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: tp.Any = None,
        cache_metadata: tp.Any = None,
        engram_hash_ids: Int[Array, "batch seq_len n_engram cols"] | None = None,
        image_mask: Bool[Array, "batch seq_len"] | None = None,
        output_dspark_hidden: bool = False,
        engram_rows: Array | None = None,
        engram_scales: Array | None = None,
        tokens_to_end: Int[Array, "batch seq_len"] | None = None,
    ) -> DeepseekV41ModelOutput:
        """Forward over the V4.1 stack (stateless, cached prefill/decode, or packed eSurge serving)."""
        del mode, output_attentions
        config = self.config
        cached = past_key_values is not None
        views: list[SharedCompressedWindowCacheView] | None = None
        if cached:
            if not isinstance(past_key_values, SharedCompressedWindowCache):
                raise TypeError(
                    "DeepSeek-V4.1 requires a SharedCompressedWindowCache (build one via init_cache); got "
                    f"{type(past_key_values).__name__}."
                )
            views = list(past_key_values.views)
            if len(views) != len(self.layers) or any(view is None for view in views):
                raise ValueError("SharedCompressedWindowCache must hold one initialized view per decoder layer.")
        output_router_logits = config.output_router_logits if output_router_logits is None else output_router_logits
        output_hidden_states = config.output_hidden_states if output_hidden_states is None else output_hidden_states
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
        if (engram_rows is None) != (engram_scales is None):
            raise ValueError("engram_rows and engram_scales must be given together.")
        if config.engram_layer_ids and engram_hash_ids is None and engram_rows is None:
            raise ValueError(
                "DeepSeek-V4.1 engram layers need host-computed `engram_hash_ids` "
                "(see easydel.layers.engram.EngramHasher)."
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids.astype("i4"))
        batch, seq, _ = inputs_embeds.shape

        token_valid = packed_meta = None
        packed_qsl = getattr(cache_metadata, "query_start_loc", None)
        packed_num_seqs = getattr(cache_metadata, "num_seqs", None)
        if cached and batch == 1 and packed_qsl is not None and packed_num_seqs is not None:
            if position_ids is None:
                raise ValueError("Packed eSurge serving requires explicit position_ids for the token stream.")
            packed_meta = build_packed_slot_meta(
                query_start_loc=packed_qsl,
                num_seqs=packed_num_seqs,
                recurrent_state_indices=getattr(cache_metadata, "recurrent_state_indices", None),
                position_ids=position_ids,
                num_slots=int(views[0].cache_position.shape[0]),
            )
        elif cached and seq == 1:
            if position_ids is None:
                position_ids = views[0].cache_position.astype(jnp.int32)[:, None]
        else:
            if seq > 1:
                reject_packed_or_padded_batch(mask_info, attention_mask, family="DeepSeek-V4.1")
            if cached:
                raise_if_runtime_true(
                    jnp.any(views[0].cache_position != 0),
                    "DeepSeek-V4.1 cached multi-token prefill requires an empty cache; decode one token at a time.",
                )
                if position_ids is None:
                    if mask_info is not None:
                        q_positions = getattr(mask_info, "q_positions", None)
                        if q_positions is not None:
                            position_ids = q_positions.astype(jnp.int32)
                        elif mask_info.q_position_ids is not None:
                            position_ids = mask_info.q_position_ids.astype(jnp.int32)
                    if position_ids is None:
                        position_ids = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))
            else:
                mask_info = MaskInfo.dynamic_init(
                    mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
                )
                if position_ids is None:
                    position_ids = mask_info.q_position_ids
            token_valid = (
                attention_mask.astype(bool) if attention_mask is not None else jnp.ones((batch, seq), dtype=bool)
            )

        position_embeddings = {
            label: labeled_rope_cos_sin(config, label, position_ids, inputs_embeds.dtype)
            for label in ("main", "compress")
        }
        hidden_streams = apply_logical_sharding(
            jnp.broadcast_to(inputs_embeds[:, :, None, :], (batch, seq, config.hc_mult, config.hidden_size)).astype(
                inputs_embeds.dtype
            ),
            dynamic_axes=HyperStreamSharding,
            partition_manager=config.runtime_sharding_resolver,
        )
        pre_mix = jnp.zeros((batch, seq, config.hc_mult), dtype=jnp.float32).at[..., 0].set(1.0)
        shared: _SharedState = dict.fromkeys(_SHARED_KEYS)
        dspark_targets = frozenset(config.dspark_target_layer_ids) if output_dspark_hidden else frozenset()
        if output_dspark_hidden and not dspark_targets:
            raise ValueError("output_dspark_hidden requires a non-empty `dspark_target_layer_ids`.")

        base_inputs = dict(
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            engram_hash_ids=engram_hash_ids,
            engram_rows=engram_rows,
            engram_scales=engram_scales,
            packed_meta=packed_meta,
            image_mask=image_mask,
        )

        def _call_layer(block, idx, streams, pre, state, cache_view, capture, inputs=None):
            with self._layer_stage_context(idx, layers=self.layers):
                return block(
                    hidden_streams=streams,
                    pre_mix=pre,
                    token_valid=token_valid,
                    shared=state,
                    output_router_logits=output_router_logits,
                    cache_view=cache_view,
                    capture_main_hidden=capture,
                    **(base_inputs if inputs is None else inputs),
                )

        ced_start = ced_branch = compact_plan = None
        num_slots = int(packed_meta.valid_grid.shape[0]) if packed_meta is not None else 0
        if (
            packed_meta is not None
            and tokens_to_end is not None
            and bool(getattr(config, "ced_prefill_skip", False))
            and not output_hidden_states
            and not output_router_logits
            and self._pipeline_stage_count() <= 1
            and seq > num_slots
        ):
            tail = _ced_decoder_tail(config)
            if tail is not None:
                ced_start, reach = tail
                live = (jnp.asarray(tokens_to_end).reshape(-1) < reach) & (packed_meta.slot_of_token < num_slots)
                n_live = jnp.sum(live.astype(jnp.int32))
                compact_len = max(seq // _CED_COMPACT_DIVISOR, num_slots)
                if compact_len < seq:
                    compact_plan = _ced_compact_plan(
                        live,
                        packed_qsl,
                        packed_num_seqs,
                        getattr(cache_metadata, "recurrent_state_indices", None),
                        position_ids,
                        num_slots,
                        compact_len,
                    )
                    ced_branch = jnp.where(n_live == 0, 0, jnp.where(n_live <= compact_len, 1, 2))
                else:
                    ced_branch = jnp.where(n_live == 0, 0, 1)
                ced_branch = ced_branch.astype(jnp.int32)
        tail_targets = tuple(i for i in sorted(dspark_targets) if ced_start is not None and i >= ced_start)

        def _run_tail(streams, pre, tail_views, state, inputs=None):
            tail_views = list(tail_views)
            caps = ()
            for offset, layer_idx in enumerate(range(ced_start, len(self.layers))):
                capture = layer_idx in dspark_targets
                streams, pre, state, _router, tail_views[offset], main = _call_layer(
                    self.layers[layer_idx], layer_idx, streams, pre, state, tail_views[offset], capture, inputs
                )
                if capture:
                    caps += (main,)
            return streams, pre, tuple(tail_views), caps

        def _advance_tail_positions(tail_views):
            valid = packed_meta.valid_grid
            end = jnp.max(jnp.where(valid, packed_meta.positions_grid + 1, 0), axis=1)
            any_valid = jnp.any(valid, axis=1)
            mesh = getattr(config, "mesh", None)
            return tuple(
                view.replace(
                    cache_position=jnp.where(any_valid, end, view.cache_position).astype(view.cache_position.dtype)
                ).constrain_layout(mesh)
                for view in tail_views
            )

        def _skip_tail(streams, pre, tail_views, state):
            del state
            return (
                streams,
                pre,
                _advance_tail_positions(tail_views),
                tuple(jnp.zeros_like(streams[:, :, 0]) for _ in tail_targets),
            )

        def _compact_tail(streams, pre, tail_views, state):
            plan = compact_plan

            def take(x):
                return None if x is None else jnp.take(x, plan.token_index, axis=1, mode="clip")

            inputs = dict(
                position_embeddings={k: (take(c), take(s)) for k, (c, s) in position_embeddings.items()},
                position_ids=take(position_ids),
                engram_hash_ids=take(engram_hash_ids),
                engram_rows=take(engram_rows),
                engram_scales=take(engram_scales),
                packed_meta=plan.meta,
                image_mask=take(image_mask),
            )
            c_state = dict(state)
            for key in ("topk", "candidates"):
                if c_state.get(key) is not None:
                    c_state[key] = _ced_shift_grid(c_state[key], plan.col_offset)
            c_streams = apply_logical_sharding(
                take(streams), dynamic_axes=HyperStreamSharding, partition_manager=config.runtime_sharding_resolver
            )
            c_streams, c_pre, tail_views, c_caps = _run_tail(c_streams, take(pre), tail_views, c_state, inputs)
            idx = plan.token_index
            streams = apply_logical_sharding(
                streams.at[:, idx].set(c_streams.astype(streams.dtype), mode="drop"),
                dynamic_axes=HyperStreamSharding,
                partition_manager=config.runtime_sharding_resolver,
            )
            pre = pre.at[:, idx].set(c_pre.astype(pre.dtype), mode="drop")
            caps = tuple(
                jnp.zeros_like(streams[:, :, 0]).at[:, idx].set(c.astype(streams.dtype), mode="drop") for c in c_caps
            )
            return streams, pre, _advance_tail_positions(tail_views), caps

        def _full_tail(streams, pre, tail_views, state):
            return _run_tail(streams, pre, tail_views, state)

        def _layer_loop(block, carry):
            streams, pre, state, all_hidden, all_router, captures, idx = carry
            if ced_start is not None and idx >= ced_start:
                if idx == ced_start:
                    branches = (
                        (_skip_tail, _full_tail) if compact_plan is None else (_skip_tail, _compact_tail, _full_tail)
                    )
                    streams, pre, tail_views, tail_caps = jax.lax.switch(
                        ced_branch, branches, streams, pre, tuple(views[ced_start:]), state
                    )
                    views[ced_start:] = list(tail_views)
                    if captures is not None:
                        captures += tail_caps
                return streams, pre, state, all_hidden, all_router, captures, idx + 1
            if output_hidden_states:
                all_hidden += (streams,)
            capture = idx in dspark_targets
            streams, pre, state, router, cache_view, main = _call_layer(
                block, idx, streams, pre, state, views[idx] if cached else None, capture
            )
            if cached:
                views[idx] = cache_view
            streams = self._mark_layer_stage_boundary(streams, idx, layers=self.layers)
            if output_router_logits:
                all_router += (router,)
            if capture:
                captures += (main,)
            return streams, pre, state, all_hidden, all_router, captures, idx + 1

        hidden_streams, pre_mix, final_shared, all_hidden, all_router, captures, _ = self.layers.scan(
            _layer_loop,
            (
                hidden_streams,
                pre_mix,
                shared,
                () if output_hidden_states else None,
                () if output_router_logits else None,
                () if output_dspark_hidden else None,
                0,
            ),
            trace=True,
            **self._layer_scan_kwargs("text"),
        )
        return DeepseekV41ModelOutput(
            last_hidden_state=self.norm(manifold_collapse(pre_mix, hidden_streams)),
            hidden_states=all_hidden,
            attentions=None,
            router_logits=all_router,
            past_key_values=SharedCompressedWindowCache(views=views) if cached else None,
            main_hidden=jnp.concatenate(captures, axis=-1) if output_dspark_hidden else None,
            indexer_aux_loss=final_shared.get("indexer_aux"),
        )

    def create_cache_config(
        self, batch_size: int, max_length: int, spec_trace_len: int = 0
    ) -> SharedCompressedWindowCacheConfig:
        """Build the shared compressed-window cache layout for this model's layer ownership schedule."""
        config = self.config
        num_layers = config.num_hidden_layers
        return SharedCompressedWindowCacheConfig.create(
            num_hidden_layers=num_layers,
            partition_axis=config.partition_axis,
            batch_size=batch_size,
            max_length=max_length,
            sliding_window=config.sliding_window,
            head_dim=config.head_dim,
            index_head_dim=config.index_head_dim,
            compress_ratios=config.compress_ratios[:num_layers],
            kv_source_layer_ids=config.kv_source_layer_ids,
            index_key_layer_ids=[i for i in range(num_layers) if config.owns_index_keys(i)],
            slot_axes=slot_partition_axes(getattr(config, "mesh", None), batch_size),
            spec_trace_len=spec_trace_len,
        )

    def init_operations_cache(
        self, batch_size: int, max_length: int, starts=None, dtype: jnp.dtype | None = None, **kwargs
    ) -> SharedCompressedWindowCache:
        """Allocate the shared compressed-window decode cache."""
        spec_trace_len = int(kwargs.pop("spec_trace_len", 0) or 0)
        del starts, kwargs
        return SharedCompressedWindowCache.init_cache(
            config=self.create_cache_config(batch_size=batch_size, max_length=max_length, spec_trace_len=spec_trace_len),
            dtype=dtype if dtype is not None else self.dtype,
            mesh=getattr(self.config, "mesh", None),
        )

    def init_cache(
        self, batch_size: int, max_length: int, starts=None, shardings=None, pad_token_id=None
    ) -> SharedCompressedWindowCache:
        """Allocate the shared compressed-window decode cache."""
        del shardings, pad_token_id
        return self.init_operations_cache(batch_size=batch_size, max_length=max_length, starts=starts)

    def get_decoder(self):
        return self

    def get_lm_head(self):
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        return self.embed_tokens


# ---------------------------------------------------------------- checkpoint keys

DEEPSEEK_V41_KEY_RULES = KeyRuleSet(
    [
        Map(r"(?:mtp|model\.mtp|vision|aligner)\..*|image_start|image_end|image_newline", None),
        Map(r".*\.ffn\.gate\.bias_vl", None),
        Map(ENGRAM_TABLE_KEY_RE.pattern, None),
        Map(
            r"layers\.(?P<i>\d+)\.attn\.indexer\.(?P<leaf>[A-Za-z0-9_]+)\.(?P<suffix>weight|scale)",
            "model.layers.{i}.self_attn.indexer.{leaf}.{suffix}",
            rename={"leaf": DEEPSEEK_V4_LEAF_ALIASES},
        ),
    ],
    otherwise=DEEPSEEK_V4_KEY_RULES,
    name="deepseek_v41",
)

DEEPSEEK_V41_VL_KEY_RULES = KeyRuleSet(
    [
        Map(r"(?:model\.)?mtp\..*", None),
        Map(r"(?:vision|aligner)\..*|image_start|image_end|image_newline", "model.{0}"),
        Map(r"layers\.(?P<i>\d+)\.ffn\.gate\.bias_vl", "model.layers.{i}.mlp.gate.bias_vl"),
    ],
    otherwise=DEEPSEEK_V41_KEY_RULES,
    name="deepseek_v41_vl",
)

DEEPSEEK_V41_MTP_KEY_RULES = KeyRuleSet(
    [
        Map(r"stages\..*", KEEP),
        Map(r"mtp\.\d+\.(?:ffn\.gate\.bias_vl|(?:embed|head)\..*)", None),
        Map(
            r"mtp\.(?P<s>\d+)\.(?P<r>main_proj\.(?:weight|scale)|main_norm\.weight|norm\.weight"
            r"|markov_head\.(?:embed|head)\.weight|confidence_head\.proj\.weight)",
            "stages.{s}.{r}",
        ),
        mtp_stage_block_rule(DEEPSEEK_V4_KEY_RULES),
    ],
    name="deepseek_v41_mtp",
)


class _DeepseekV41CacheDelegateMixin:
    """Shared eSurge cache delegation and CED side-input hook for V4.1 task heads."""

    esurge_cache_family: tp.ClassVar[str] = "compressed_window"
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    @property
    def esurge_requires_tokens_to_end(self) -> bool:
        """Request the ``tokens_to_end`` side input that drives the CED prefill skip."""
        return bool(getattr(self.config, "ced_prefill_skip", False))

    def init_operations_cache(
        self, batch_size: int, max_length: int, starts=None, dtype: jnp.dtype | None = None, **kwargs
    ) -> SharedCompressedWindowCache:
        return self.model.init_operations_cache(
            batch_size=batch_size, max_length=max_length, starts=starts, dtype=dtype, **kwargs
        )

    def init_cache(
        self, batch_size: int, max_length: int, starts=None, shardings=None, pad_token_id=None
    ) -> SharedCompressedWindowCache:
        return self.model.init_cache(
            batch_size=batch_size, max_length=max_length, starts=starts, shardings=shardings, pad_token_id=pad_token_id
        )


@register_module(TaskType.CAUSAL_LM, config=DeepseekV41Config, model_type="deepseek_v41")
class DeepseekV41ForCausalLM(  # type: ignore
    _DeepseekV41CacheDelegateMixin, EngramModelMixin, BaseCausalLMModule[DeepseekV41Model, DeepseekV41Config]
):
    """DeepSeek-V4.1 with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "deepseek_v41"
    _config_class = DeepseekV41Config
    checkpoint_key_rules: tp.ClassVar[KeyRuleSet] = DEEPSEEK_V41_KEY_RULES

    def __init__(
        self,
        config: DeepseekV41Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=DeepseekV41Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=None,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: tp.Any = None,
        cache_metadata: tp.Any = None,
        apply_lm_head: bool = True,
        engram_hash_ids: Int[Array, "batch seq_len n_engram cols"] | None = None,
        output_dspark_hidden: bool = False,
        engram_rows: Array | None = None,
        engram_scales: Array | None = None,
        tokens_to_end: Int[Array, "batch seq_len"] | None = None,
    ) -> DeepseekV41CausalLMOutput:
        """Forward producing vocabulary logits, optional DSpark main hidden states, and indexer aux loss."""
        if output_router_logits is None:
            output_router_logits = getattr(self.config, "output_router_logits", False)
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            engram_hash_ids=engram_hash_ids,
            output_dspark_hidden=output_dspark_hidden,
            engram_rows=engram_rows,
            engram_scales=engram_scales,
            tokens_to_end=tokens_to_end,
        )
        logits = (
            self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
        )
        return DeepseekV41CausalLMOutput(
            aux_loss=self.compute_aux_loss(outputs),
            logits=logits,
            hidden_states=outputs.hidden_states,
            last_hidden_state=outputs.last_hidden_state,
            attentions=None,
            router_logits=outputs.router_logits,
            past_key_values=outputs.past_key_values,
            main_hidden=outputs.main_hidden,
            indexer_aux_loss=outputs.indexer_aux_loss,
        )


def _prepare_patches(pixel_values: Array, image_grid: tuple[int, int] | None) -> tuple[Array, tuple[int, int]]:
    """Normalize image patches to ``[N, P, D]`` and resolve the static patch grid."""
    if pixel_values.ndim in (4, 6):
        grid = (int(pixel_values.shape[1]), int(pixel_values.shape[2]))
        if image_grid is not None and (int(image_grid[0]), int(image_grid[1])) != grid:
            raise ValueError(f"image_grid {tuple(image_grid)} disagrees with pixel_values grid {grid}.")
        return pixel_values.reshape(pixel_values.shape[0], grid[0] * grid[1], -1), grid
    if pixel_values.ndim in (3, 5):
        if image_grid is None:
            raise ValueError("flat pixel_values [N, P, ...] need a static `image_grid=(n_vit_h, n_vit_w)`.")
        grid = (int(image_grid[0]), int(image_grid[1]))
        if pixel_values.shape[1] != grid[0] * grid[1]:
            raise ValueError(f"{pixel_values.shape[1]} patches do not fill the {grid[0]}x{grid[1]} grid.")
        return pixel_values.reshape(pixel_values.shape[0], grid[0] * grid[1], -1), grid
    raise ValueError(f"unsupported pixel_values rank {pixel_values.ndim}; expected 3, 4, 5 or 6.")


@register_module(TaskType.VISION_LM, config=DeepseekV41Config, model_type="deepseek_v41")
class DeepseekV41VLModel(DeepseekV41Model):
    """DeepSeek-V4.1 backbone with vision tower, aligner, learned image delimiters, and ``gate.bias_vl``."""

    def __init__(
        self,
        config: DeepseekV41Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        if not config.vision_enabled:
            raise ValueError("DeepseekV41VLModel needs `vision_config` with num_hidden_layers > 0.")
        super().__init__(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, image_router_bias=True
        )
        self.vision = DeepseekV41VisionModel(
            config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.aligner = DeepseekV41Aligner(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        for name in ("image_start", "image_end", "image_newline"):
            setattr(
                self,
                name,
                ArrayParam.bound(
                    shape=(config.hidden_size,),
                    dtype=param_dtype,
                    init_method="normal",
                    init_kwargs={"stddev": config.initializer_range},
                    key=rngs.param,
                    axis_names=(None,),
                ),
            )

    def get_image_features(self, pixel_values: Array, image_grid: tuple[int, int] | None = None) -> Array:
        """Encode images to LLM-width aligner rows ``[N, n_llm_h * n_llm_w, hidden_size]``."""
        patches, grid = _prepare_patches(pixel_values, image_grid)
        return self.aligner(self.vision(patches, grid), grid)

    def merge_image_embeddings(self, embeds: Array, token_types: Array, features: Array) -> Array:
        """Overwrite image-span positions of ``embeds`` with aligner rows and learned delimiters."""
        dtype = embeds.dtype
        rows = features.reshape(-1, features.shape[-1]).astype(dtype)
        is_image = token_types == TOKEN_TYPE_IMAGE
        if not isinstance(token_types, jax.core.Tracer):
            slots = int(jnp.sum(is_image))
            if slots != rows.shape[0]:
                raise ValueError(f"token_types hold {slots} IMAGE slots but the images provide {rows.shape[0]} rows.")
        flat = is_image.reshape(-1)
        gather = jnp.clip(jnp.cumsum(flat) - 1, 0, rows.shape[0] - 1)
        merged = jnp.where(flat[:, None], rows[gather], embeds.reshape(-1, embeds.shape[-1])).reshape(embeds.shape)
        for token_type, name in (
            (TOKEN_TYPE_IMAGE_START, "image_start"),
            (TOKEN_TYPE_IMAGE_END, "image_end"),
            (TOKEN_TYPE_IMAGE_NEW_LINE, "image_newline"),
        ):
            merged = jnp.where((token_types == token_type)[..., None], getattr(self, name).value.astype(dtype), merged)
        return merged

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: tp.Any = None,
        cache_metadata: tp.Any = None,
        engram_hash_ids: Int[Array, "batch seq_len n_engram cols"] | None = None,
        image_mask: Bool[Array, "batch seq_len"] | None = None,
        token_types: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid: tuple[int, int] | None = None,
        output_dspark_hidden: bool = False,
        engram_rows: Array | None = None,
        engram_scales: Array | None = None,
        tokens_to_end: Int[Array, "batch seq_len"] | None = None,
    ) -> DeepseekV41ModelOutput:
        """Forward with optional images (stateless, cached prefill, or decode with ``token_types=None``)."""
        if token_types is not None:
            token_types = jnp.asarray(token_types)
            if image_mask is None:
                image_mask = token_types >= 0
        if pixel_values is not None:
            if token_types is None:
                raise ValueError("pixel_values need `token_types` to locate the image spans.")
            if (input_ids is None) == (inputs_embeds is None):
                raise ValueError("Specify exactly one of input_ids and inputs_embeds.")
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids.astype("i4"))
            inputs_embeds = self.merge_image_embeddings(
                inputs_embeds, token_types, self.get_image_features(pixel_values, image_grid)
            )
            input_ids = None
        return super().forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            engram_hash_ids=engram_hash_ids,
            image_mask=image_mask,
            output_dspark_hidden=output_dspark_hidden,
            engram_rows=engram_rows,
            engram_scales=engram_scales,
            tokens_to_end=tokens_to_end,
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=DeepseekV41Config, model_type="deepseek_v41")
class DeepseekV41ForConditionalGeneration(  # type: ignore
    _DeepseekV41CacheDelegateMixin, EngramModelMixin, BaseVisionLanguageModule[DeepseekV41VLModel, DeepseekV41Config]
):
    """DeepSeek-V4.1 vision-language model (image + text to text)."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "deepseek_v41"
    _config_class = DeepseekV41Config
    _auto_register = False
    checkpoint_key_rules: tp.ClassVar[KeyRuleSet] = DEEPSEEK_V41_VL_KEY_RULES
    _vision_tower_name = "vision"
    _projector_name = "aligner"
    loss_type = "ForCausalLM"
    esurge_requires_token_types: tp.ClassVar[bool] = True

    def esurge_image_expander_builder(self):
        """Return the scheduler-side image placeholder expander."""
        from .processing_deepseek_v41 import DeepseekV41ImageExpander

        return DeepseekV41ImageExpander(self.config)

    def esurge_compute_prefill_embeddings(self, prompt_token_ids, features, encoder_cache_provider=None):
        """Merge prompt token embeddings with image rows from an optional encoder cache provider."""
        from .processing_deepseek_v41 import compute_prefill_embeddings

        return compute_prefill_embeddings(
            self, prompt_token_ids, features, encoder_cache_provider=encoder_cache_provider
        )

    def __init__(
        self,
        config: DeepseekV41Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=DeepseekV41VLModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=config.image_token_id,
            tie_word_embeddings=False,
            lm_head_bias=False,
        )

    def get_language_model(self):
        return self.base_model

    def get_image_features(self, pixel_values: Array, image_grid: tuple[int, int] | None = None, **kwargs) -> Array:
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: tp.Any = None,
        cache_metadata: tp.Any = None,
        apply_lm_head: bool = True,
        engram_hash_ids: Int[Array, "batch seq_len n_engram cols"] | None = None,
        token_types: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid: tuple[int, int] | None = None,
        output_dspark_hidden: bool = False,
        engram_rows: Array | None = None,
        engram_scales: Array | None = None,
        tokens_to_end: Int[Array, "batch seq_len"] | None = None,
        **kwargs,
    ) -> DeepseekV41VLMOutput:
        """Forward producing vocabulary logits, optional DSpark main hidden states, and indexer aux loss."""
        del kwargs
        if output_router_logits is None:
            output_router_logits = getattr(self.config, "output_router_logits", False)
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            engram_hash_ids=engram_hash_ids,
            token_types=token_types,
            pixel_values=pixel_values,
            image_grid=image_grid,
            output_dspark_hidden=output_dspark_hidden,
            engram_rows=engram_rows,
            engram_scales=engram_scales,
            tokens_to_end=tokens_to_end,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return DeepseekV41VLMOutput(
            logits=self.compute_lm_logits(hidden_states) if apply_lm_head else None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=None,
            router_logits=outputs.router_logits,
            aux_loss=self.compute_aux_loss(outputs),
            main_hidden=outputs.main_hidden,
            indexer_aux_loss=outputs.indexer_aux_loss,
        )


__all__ = [
    "DeepseekV41Attention",
    "DeepseekV41CausalLMOutput",
    "DeepseekV41Compressor",
    "DeepseekV41DecoderLayer",
    "DeepseekV41ForCausalLM",
    "DeepseekV41ForConditionalGeneration",
    "DeepseekV41Indexer",
    "DeepseekV41Model",
    "DeepseekV41ModelOutput",
    "DeepseekV41SparseMoeBlock",
    "DeepseekV41VLMOutput",
    "DeepseekV41VLModel",
    "select_candidate_blocks",
]
