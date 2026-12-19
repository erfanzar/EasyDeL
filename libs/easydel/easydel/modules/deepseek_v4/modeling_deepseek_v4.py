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

"""SpectraX implementation of DeepSeek-V4 (stateless, cached, and eSurge packed forward).

Combines manifold-constrained hyper-connections (mHC), shared-KV MQA attention with per-head
learnable sinks and interleaved partial RoPE, CSA/HCA compressed-window attention with Lightning
Indexer, and clamped-SwiGLU MoE with learned or hash (``tid2eid``) routing.

Note:
    The fused compressed-window decode kernel stays on ``"xla"`` by default (end-to-end faster on
    TPU under multi-device GSPMD than shard-mapped Mosaic across mixed CSA/HCA layers).
"""

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import CompressedWindowCache, CompressedWindowCacheConfig, CompressedWindowCacheView
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sharding import inference_mode_forces_decode
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    TopKRouter,
    clamped_swiglu,
    dense_gate_up_layout,
    gated_mlp_forward,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import CompressedWindowAttention
from easydel.layers.compressed_window import (
    DECODE_ATTEND_PLATFORM,
    MASK_MIN,
    TRAIN_ATTEND_PLATFORM,
    PackedSlotMeta,
    advance_compressor_stream,
    block_sink_attention,
    block_token_bias,
    build_packed_slot_meta,
    compress_windows,
    entry_visibility,
    gather_selected_entries,
    grid_to_tokens,
    occupied_columns,
    packed_block_size,
    raise_if_runtime_true,
    reject_packed_or_padded_batch,
    run_column_blocks,
    tokens_to_grid,
    trace_compressor_stream,
    window_token_bias,
)
from easydel.layers.indexer import (
    CompressedIndexer,
    CompressedIndexerConfig,
    indexer_distillation_loss,
    is_vacuous_selection,
    resolve_index_scoring_kernel,
    selection_bias,
)
from easydel.layers.moe import make_group_topk_select_hook, normalize_topk_weights
from easydel.layers.residual import (
    HyperStreamSharding,
    ManifoldHyperConnection,
    ManifoldHyperConnectionConfig,
    ManifoldHyperHead,
    manifold_residual_write,
)
from easydel.layers.rotary import apply_rope_interleaved_partial, labeled_rope_cos_sin
from easydel.modules._base import BaseCausalLMModule
from easydel.operations import resolve_operation
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Nested, Rewrite

from .deepseek_v4_configuration import DeepseekV4Config

# Attend platforms (shared defaults in ``easydel.layers.compressed_window``); module globals so tests can pin a backend.
_DECODE_KERNEL_PLATFORM = DECODE_ATTEND_PLATFORM
_TRAIN_KERNEL_ENABLED = True
_TRAIN_KERNEL_PLATFORM = TRAIN_ATTEND_PLATFORM


def _pure_window_segments(q_segment_ids: Array, n_windows: int, rate: int, *, two_series: bool = False) -> Array:
    """Return segment ID per compressed window, or ``-1`` if the window straddles documents or padding."""
    batch = q_segment_ids.shape[0]
    win_segs = q_segment_ids[:, : n_windows * rate].reshape(batch, n_windows, rate)
    first = win_segs[:, :, 0]
    pure = jnp.all(win_segs == win_segs[:, :, :1], axis=-1) & (first >= 0)
    seg = jnp.where(pure, first, -1).astype(jnp.int32)
    if two_series and n_windows > 1:
        prev_same = jnp.concatenate([jnp.ones((batch, 1), dtype=jnp.bool_), seg[:, 1:] == seg[:, :-1]], axis=1)
        seg = jnp.where(prev_same, seg, -1).astype(jnp.int32)
    return seg


def _entry_vis_with_segments(
    position_ids: Array,
    n_entries: int,
    rate: int,
    q_segment_ids: Array | None = None,
    *,
    two_series: bool = False,
) -> Array:
    """Boolean causal (+ optional segment) visibility ``[B, S, n_entries]`` over compressed entries."""
    if q_segment_ids is None:
        return entry_visibility(position_ids, n_entries, rate)
    phys_pos = jnp.broadcast_to(jnp.arange(q_segment_ids.shape[1], dtype=jnp.int32)[None, :], q_segment_ids.shape)
    entry_seg = _pure_window_segments(q_segment_ids, n_entries, rate, two_series=two_series)
    return (
        entry_visibility(phys_pos, n_entries, rate)
        & (entry_seg[:, None, :] == q_segment_ids[:, :, None])
        & (entry_seg[:, None, :] >= 0)
    )


def _entry_causal_bias(position_ids: Array, n_entries: int, rate: int, q_segment_ids: Array | None = None) -> Array:
    """Additive fp32 causal (+ optional segment) bias ``[B, 1, S, n_entries]`` over compressed entries."""
    visible = _entry_vis_with_segments(position_ids, n_entries, rate, q_segment_ids=q_segment_ids)
    return jnp.where(visible, 0.0, MASK_MIN)[:, None].astype(jnp.float32)


def _window_token_bias_with_segments(token_valid: Array, window: int, q_segment_ids: Array | None = None) -> Array:
    """Dense sliding-window causal + validity (+ optional segment) bias ``[B, 1, S, S]`` for fallback paths."""
    bias = window_token_bias(token_valid, window)
    if q_segment_ids is not None:
        same_seg = (q_segment_ids[:, None, :, None] == q_segment_ids[:, None, None, :]) & (
            q_segment_ids[:, None, None, :] >= 0
        )
        bias = jnp.where(same_seg, bias, MASK_MIN).astype(jnp.float32)
    return bias


def _decode_entry_visibility(position_ids: Array, cache_position: Array, n_entries: int, rate: int) -> Array:
    """Causal and emitted-entry visibility ``[B, 1, n_entries]`` of padded entry slots during a decode step."""
    return entry_visibility(position_ids, n_entries, rate, emitted_position=cache_position)


def _entry_finalizer(config: DeepseekV4Config, kv_norm: RMSNorm, rate: int):
    """Return ``finalize(pooled [B, G, D], entry [B, G]) -> [B, G, D]`` applying norm + compress RoPE."""

    def finalize(pooled: Array, entry: Array) -> Array:
        compressed = kv_norm(pooled)
        cos, sin = labeled_rope_cos_sin(config, "compress", (entry * rate).astype(jnp.int32), compressed.dtype)
        return apply_rope_interleaved_partial(compressed[:, None], cos, sin, unsqueeze_dim=1)[:, 0]

    return finalize


def _compress_prefill(
    config: DeepseekV4Config,
    kv_norm: RMSNorm,
    position_bias: Array,
    kv: Array,
    gate: Array,
    rate: int,
    series_dim: int | None = None,
) -> tuple[Array, Array | None, Array | None]:
    """Compress complete prefill windows into post-RoPE entries and optional two-series overlap state."""
    out = compress_windows(kv, gate, rate, position_bias=position_bias, series_dim=series_dim)
    batch, groups = out.pooled.shape[:2]
    entry = jnp.broadcast_to(jnp.arange(groups, dtype=jnp.int32)[None], (batch, groups))
    return _entry_finalizer(config, kv_norm, rate)(out.pooled, entry), out.overlap_kv, out.overlap_gate


class DeepseekV4HyperConnection(ManifoldHyperConnection):
    """V4 settings adapter for shared manifold-constrained hyper-connections."""

    def __init__(self, config, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, precision=None, *, rngs):
        super().__init__(
            ManifoldHyperConnectionConfig.from_model_config(config),
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            mesh_source=config,
        )
        self.config = config


class DeepseekV4HyperHead(ManifoldHyperHead):
    """V4 settings adapter for the shared learned residual-stream head."""

    def __init__(self, config, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, precision=None, *, rngs):
        super().__init__(
            ManifoldHyperConnectionConfig.from_model_config(config), dtype, param_dtype, precision, rngs=rngs
        )
        self.config = config


class _DeepseekV4CompressorBase(spx.Module):
    """Shared projection, norm, remainder-buffer, and stream-advance scaffolding for HCA and CSA compressors."""

    _compress_key: tp.ClassVar[str]
    _two_series: tp.ClassVar[bool] = False

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.compress_rate = config.compress_rates[self._compress_key]
        self.head_dim = config.head_dim
        proj_dim = (2 if self._two_series else 1) * self.head_dim
        linear_kwargs = dict(
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.kv_proj = ColumnParallelLinear(config.hidden_size, proj_dim, **linear_kwargs)
        self.gate_proj = ColumnParallelLinear(config.hidden_size, proj_dim, **linear_kwargs)
        self.position_bias = ArrayParam.bound(
            shape=(self.compress_rate, proj_dim), dtype=param_dtype, init_method="zeros", key=rngs.param
        )
        self.kv_norm = RMSNorm(
            dim=self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _write_prefill_remainder(
        self, cache_view: CompressedWindowCacheView, kv: Array, gate: Array, usable: int
    ) -> CompressedWindowCacheView:
        remainder = kv.shape[1] - usable
        if remainder <= 0:
            return cache_view
        return cache_view.replace(
            compressor_buffer_kv=cache_view.compressor_buffer_kv.at[:, :remainder].set(
                kv[:, usable:].astype(cache_view.compressor_buffer_kv.dtype)
            ),
            compressor_buffer_gate=cache_view.compressor_buffer_gate.at[:, :remainder].set(
                gate[:, usable:].astype(cache_view.compressor_buffer_gate.dtype)
            ),
        )

    def _advance_stream(
        self,
        kv: Array,
        gate: Array,
        cache_view: CompressedWindowCacheView,
        *,
        position: Array | None = None,
        positions: Array | None = None,
        valid: Array | None = None,
    ) -> tuple[Array, CompressedWindowCacheView]:
        rate = self.compress_rate
        trace_pos = cache_view.cache_position[:, None] if positions is None else positions
        trace_valid = (None if valid is None else valid[:, None]) if positions is None else valid
        trace_kwargs: dict[str, tp.Any] = dict(
            kv=kv, gate=gate, positions=trace_pos, valid=trace_valid, rate=rate, head_dim=self.head_dim
        )
        adv_kwargs: dict[str, tp.Any] = dict(
            kv=kv,
            gate=gate,
            buffer_kv=cache_view.compressor_buffer_kv,
            buffer_gate=cache_view.compressor_buffer_gate,
            entries=cache_view.compressor_entries,
            position_bias=self.position_bias.value,
            rate=rate,
            valid=valid,
            finalize=_entry_finalizer(self.config, self.kv_norm, rate),
        )
        if positions is None:
            adv_kwargs["position"] = position
        else:
            adv_kwargs["positions"] = positions
        if self._two_series:
            trace_kwargs["position_bias"] = self.position_bias.value
            adv_kwargs["overlap_kv"] = cache_view.compressor_overlap_kv
            adv_kwargs["overlap_gate"] = cache_view.compressor_overlap_gate
        cache_view = trace_compressor_stream(cache_view, "compressor", **trace_kwargs)
        entries, buffer_kv, buffer_gate, overlap_kv, overlap_gate = advance_compressor_stream(**adv_kwargs)
        updates: dict[str, tp.Any] = dict(
            compressor_buffer_kv=buffer_kv, compressor_buffer_gate=buffer_gate, compressor_entries=entries
        )
        if self._two_series:
            updates["compressor_overlap_kv"] = overlap_kv
            updates["compressor_overlap_gate"] = overlap_gate
        return entries, cache_view.replace(**updates)


class DeepseekV4HCACompressor(_DeepseekV4CompressorBase):
    """Heavily Compressed Attention compressor (single-series softmax-gated pooling)."""

    _compress_key = "heavily_compressed_attention"
    _two_series = False

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        q_segment_ids: Int[Array, "batch seq"] | None = None,
    ) -> tuple[Array | None, Array | None]:
        """Produce compressed KV entries and per-query additive block bias."""
        del q_residual
        rate = self.compress_rate
        n_windows = hidden_states.shape[1] // rate
        if n_windows == 0:
            return None, None
        usable = n_windows * rate
        compressed = self._compress_windows(
            self.kv_proj(hidden_states)[:, :usable], self.gate_proj(hidden_states)[:, :usable]
        )
        return compressed, _entry_causal_bias(position_ids, n_windows, rate, q_segment_ids=q_segment_ids)

    def _compress_windows(self, kv: Array, gate: Array) -> Array:
        """Post-RoPE entries ``[B, n_windows, head_dim]`` of complete windows of raw projections."""
        return _compress_prefill(self.config, self.kv_norm, self.position_bias.value, kv, gate, self.compress_rate)[0]

    def cached_forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        cache_view: CompressedWindowCacheView,
        valid: Array | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
        return_topk: bool = False,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        """Run the HCA compressor with cache state (prefill or decode)."""
        del q_residual, return_topk
        kv, gate = self.kv_proj(hidden_states), self.gate_proj(hidden_states)
        if hidden_states.shape[1] > 1:
            return self._cached_prefill(kv, gate, position_ids, cache_view, q_segment_ids=q_segment_ids)
        return self._cached_decode(kv, gate, position_ids, cache_view, valid=valid)

    def _cached_prefill(
        self,
        kv: Array,
        gate: Array,
        position_ids: Array,
        cache_view: CompressedWindowCacheView,
        q_segment_ids: Array | None = None,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        rate = self.compress_rate
        n_windows = min(kv.shape[1] // rate, cache_view.num_entry_slots)
        usable = n_windows * rate
        compressed = block_bias = None
        if n_windows > 0:
            compressed = self._compress_windows(kv[:, :usable], gate[:, :usable])
            block_bias = _entry_causal_bias(position_ids, n_windows, rate, q_segment_ids=q_segment_ids)
            cache_view = cache_view.replace(
                compressor_entries=cache_view.compressor_entries.at[:, :n_windows].set(
                    compressed.astype(cache_view.compressor_entries.dtype)
                ),
            )
        return compressed, block_bias, self._write_prefill_remainder(cache_view, kv, gate, usable)

    def _cached_decode(
        self,
        kv: Array,
        gate: Array,
        position_ids: Array,
        cache_view: CompressedWindowCacheView,
        valid: Array | None = None,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        n_slots = cache_view.num_entry_slots
        if n_slots == 0:
            return None, None, cache_view
        entries, cache_view = self._advance_stream(kv, gate, cache_view, position=cache_view.cache_position, valid=valid)
        visible = _decode_entry_visibility(position_ids, cache_view.cache_position, n_slots, self.compress_rate)
        return entries, jnp.where(visible, 0.0, MASK_MIN)[:, None, :, :].astype(jnp.float32), cache_view

    def cached_extend(
        self,
        hidden_states: Array,
        q_residual: Array,
        positions: Array,
        valid: Array,
        cache_view: CompressedWindowCacheView,
    ) -> tuple[None, CompressedWindowCacheView]:
        """Advance the HCA stream by a block of tokens per row (batched packed prefill)."""
        del q_residual
        if cache_view.num_entry_slots == 0:
            return None, cache_view
        _, cache_view = self._advance_stream(
            self.kv_proj(hidden_states), self.gate_proj(hidden_states), cache_view, positions=positions, valid=valid
        )
        return None, cache_view


class _DeepseekV4IndexerAdapter:
    """Ca/Cb compression and cached stream policy for the shared indexer."""

    def __init__(self, config: DeepseekV4Config):
        self.config = config

    def finalize_entries(self, owner: CompressedIndexer, pooled: Array, entry: Array) -> Array:
        """Weighted RMSNorm then compress-RoPE at each entry's first token (``entry * rate``)."""
        return _entry_finalizer(self.config, owner.kv_norm, owner.compress_rate)(pooled, entry)

    def rotate_queries(self, q: Array, position_ids: Array, dtype: jnp.dtype) -> Array:
        """Apply V4's partial interleaved compression RoPE to index queries."""
        cos, sin = labeled_rope_cos_sin(self.config, "compress", position_ids, dtype)
        return apply_rope_interleaved_partial(q.transpose(0, 2, 1, 3), cos, sin, unsqueeze_dim=1).transpose(0, 2, 1, 3)

    @staticmethod
    def entry_visibility(position_ids, cache_position, n_slots, rate):
        """Use emitted-entry counts as well as the query's causal boundary."""
        return _decode_entry_visibility(position_ids, cache_position, n_slots, rate)

    @staticmethod
    def selection_is_vacuous(index_topk, n_slots):
        """Retain the model's serving fast-path policy."""
        return is_vacuous_selection(index_topk, n_slots)


def _compressed_indexer_config(config: DeepseekV4Config) -> CompressedIndexerConfig:
    """Map model settings without introducing a nested parameter namespace."""
    return CompressedIndexerConfig(
        hidden_size=config.hidden_size,
        q_lora_rank=config.q_lora_rank,
        index_n_heads=config.index_n_heads,
        index_head_dim=config.index_head_dim,
        index_topk=config.index_topk,
        compress_rate=config.compress_rates["compressed_sparse_attention"],
        rms_norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        scoring_kernel=resolve_index_scoring_kernel(config.index_scoring_kernel),
    )


class DeepseekV4Indexer(CompressedIndexer):
    """V4's native Ca/Cb cache adapter over shared compressed-entry selection."""

    def __init__(self, config, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, precision=None, *, rngs):
        super().__init__(
            _compressed_indexer_config(config),
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            compressor_adapter=_DeepseekV4IndexerAdapter(config),
        )
        # Row-parallel TPU top-k resolves its layout from the model mesh.
        self.mesh_source = config
        self.config = config


class DeepseekV4CSACompressor(_DeepseekV4CompressorBase):
    """Compressed Sparse Attention compressor (two-series Ca/Cb pooling + :class:`DeepseekV4Indexer`)."""

    _compress_key = "compressed_sparse_attention"
    _two_series = True

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.indexer = DeepseekV4Indexer(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        return_scores: bool = False,
        return_topk: bool = False,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
    ) -> tuple[Array | None, Array | None] | tuple[Array | None, Array | None, Array | None]:
        """Produce compressed KV entries and either top-k indices or additive block bias."""
        rate = self.compress_rate
        n_windows = hidden_states.shape[1] // rate
        if n_windows == 0:
            return (None, None, None) if (return_scores or return_topk) else (None, None)
        usable = n_windows * rate
        compressed, _, _ = self._compress_windows(
            self.kv_proj(hidden_states)[:, :usable], self.gate_proj(hidden_states)[:, :usable]
        )

        def _entry_vis() -> Array:
            return _entry_vis_with_segments(position_ids, n_windows, rate, q_segment_ids=q_segment_ids, two_series=True)

        def _segment_topk(raw_scores: Array, vis: Array) -> Array:
            top_vals, top_idx = jax.lax.top_k(
                jnp.where(vis, raw_scores, -jnp.inf), min(self.indexer.index_topk, n_windows)
            )
            return jnp.where(top_vals > -jnp.inf, top_idx, -1).astype(jnp.int32)

        if return_scores:
            indices, scores = self.indexer(
                jax.lax.stop_gradient(hidden_states),
                jax.lax.stop_gradient(q_residual),
                position_ids,
                return_scores=True,
            )
            vis = _entry_vis()
            if q_segment_ids is not None:
                indices = _segment_topk(scores, vis)
            scores = jnp.where(vis, scores, -jnp.inf)
            return (
                (compressed, indices, scores)
                if return_topk
                else (compressed, selection_bias(indices, n_windows), scores)
            )

        if return_topk:
            indices, scores = self.indexer(hidden_states, q_residual, position_ids, return_scores=True)
            if q_segment_ids is not None:
                indices = _segment_topk(scores, _entry_vis())
            valid_pick = indices >= 0
            selected_scores = jnp.where(
                valid_pick, jnp.take_along_axis(scores, jnp.where(valid_pick, indices, 0), axis=-1), 0.0
            )
            return compressed, indices, selected_scores

        if q_segment_ids is not None:
            indices, scores = self.indexer(hidden_states, q_residual, position_ids, return_scores=True)
            indices = _segment_topk(scores, _entry_vis())
            return compressed, selection_bias(indices, n_windows, score_proxy=scores)

        selection = self.indexer(hidden_states, q_residual, position_ids, return_selection=True)
        return compressed, selection_bias(
            selection.indices, n_windows, score_proxy=selection.score_proxy, mask=selection.mask
        )

    def _compress_windows(self, kv: Array, gate: Array) -> tuple[Array, Array, Array]:
        """Two-series post-RoPE entries plus the last window's Ca kv / biased fp32 Ca gate."""
        return _compress_prefill(
            self.config, self.kv_norm, self.position_bias.value, kv, gate, self.compress_rate, self.head_dim
        )

    def cached_forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        q_residual: Float[Array, "batch seq q_lora"],
        position_ids: Int[Array, "batch seq"],
        cache_view: CompressedWindowCacheView,
        valid: Array | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
        return_topk: bool = False,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        """Run the CSA compressor + indexer with cache state (prefill or decode)."""
        if hidden_states.shape[1] > 1:
            return self._cached_prefill(
                hidden_states, q_residual, position_ids, cache_view, q_segment_ids=q_segment_ids, return_topk=return_topk
            )
        return self._cached_decode(hidden_states, q_residual, position_ids, cache_view, valid=valid)

    def _cached_prefill(
        self,
        hidden_states: Array,
        q_residual: Array,
        position_ids: Array,
        cache_view: CompressedWindowCacheView,
        q_segment_ids: Array | None = None,
        return_topk: bool = False,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        rate = self.compress_rate
        n_windows = min(hidden_states.shape[1] // rate, cache_view.num_entry_slots)
        usable = n_windows * rate
        kv, gate = self.kv_proj(hidden_states), self.gate_proj(hidden_states)
        compressed = None
        if n_windows > 0:
            compressed, ca_kv, ca_gate = self._compress_windows(kv[:, :usable], gate[:, :usable])
            cache_view = cache_view.replace(
                compressor_entries=cache_view.compressor_entries.at[:, :n_windows].set(
                    compressed.astype(cache_view.compressor_entries.dtype)
                ),
                compressor_overlap_kv=ca_kv.astype(cache_view.compressor_overlap_kv.dtype),
                compressor_overlap_gate=ca_gate.astype(jnp.float32),
            )
        cache_view = self._write_prefill_remainder(cache_view, kv, gate, usable)
        top_k_indices, cache_view = self.indexer.cached_forward(hidden_states, q_residual, position_ids, cache_view)
        if q_segment_ids is not None and n_windows > 0 and top_k_indices is not None:
            entry_seg = _pure_window_segments(q_segment_ids, n_windows, rate, two_series=True)
            valid_pick = top_k_indices >= 0
            safe_idx = jnp.where(valid_pick, jnp.clip(top_k_indices, 0, n_windows - 1), 0)
            picked_seg = jnp.take_along_axis(entry_seg[:, None, :], safe_idx, axis=-1)
            same_seg = valid_pick & (picked_seg == q_segment_ids[:, :, None]) & (picked_seg >= 0)
            top_k_indices = jnp.where(same_seg, top_k_indices, -1).astype(jnp.int32)
        if return_topk:
            return compressed, (top_k_indices if n_windows > 0 else None), cache_view
        return compressed, (selection_bias(top_k_indices, n_windows) if n_windows > 0 else None), cache_view

    def _cached_decode(
        self,
        hidden_states: Array,
        q_residual: Array,
        position_ids: Array,
        cache_view: CompressedWindowCacheView,
        valid: Array | None = None,
    ) -> tuple[Array | None, Array | None, CompressedWindowCacheView]:
        rate = self.compress_rate
        n_slots = cache_view.num_entry_slots
        if n_slots == 0:
            return None, None, cache_view
        entries, cache_view = self._advance_stream(
            self.kv_proj(hidden_states),
            self.gate_proj(hidden_states),
            cache_view,
            position=cache_view.cache_position,
            valid=valid,
        )
        top_k_indices, cache_view = self.indexer.cached_forward(
            hidden_states, q_residual, position_ids, cache_view, valid=valid
        )
        picks = top_k_indices[:, 0]  # [B, K]
        k_sel = picks.shape[-1]

        def _by_gather(_):
            picked = picks >= 0
            g = jnp.take_along_axis(entries, jnp.where(picked, picks, 0)[:, :, None], axis=1)
            return g, jnp.where(picked, 0.0, MASK_MIN)[:, None, None, :].astype(jnp.float32)

        def _by_prefix(_):
            # When live <= k_sel, all live entries are selected; reading the contiguous prefix avoids scattered gather.
            vis = _decode_entry_visibility(position_ids, cache_view.cache_position, n_slots, rate)
            return entries[:, :k_sel], jnp.where(vis[:, :, :k_sel], 0.0, MASK_MIN)[:, None, :, :].astype(jnp.float32)

        live = jnp.max((cache_view.cache_position.astype(jnp.int32) + 1) // rate)
        gathered, sel_bias = jax.lax.cond(live <= k_sel, _by_prefix, _by_gather, operand=None)
        return gathered, sel_bias, cache_view

    def cached_extend(
        self,
        hidden_states: Array,
        q_residual: Array,
        positions: Array,
        valid: Array,
        cache_view: CompressedWindowCacheView,
    ) -> tuple[Array | None, CompressedWindowCacheView]:
        """Advance the CSA compressor and indexer streams by a block of tokens per row."""
        if cache_view.num_entry_slots == 0:
            return None, cache_view
        _, cache_view = self._advance_stream(
            self.kv_proj(hidden_states), self.gate_proj(hidden_states), cache_view, positions=positions, valid=valid
        )
        return self.indexer.cached_extend(
            hidden_states, q_residual, positions, valid, cache_view, kernel_mesh=getattr(self.config, "mesh", None)
        )


_COMPRESSOR_CLASSES: dict[str, type | None] = {
    "sliding_attention": None,
    "compressed_sparse_attention": DeepseekV4CSACompressor,
    "heavily_compressed_attention": DeepseekV4HCACompressor,
}


class DeepseekV4Attention(CompressedWindowAttention):
    """DeepSeek-V4 shared-KV MQA attention with sinks, inverse RoPE, and compressed KV."""

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        layer_type = config.layer_types[layer_idx]
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            rope_label="main" if layer_type == "sliding_attention" else "compress",
            q_head_norm_eps=config.rms_norm_eps,
        )
        self.layer_type = layer_type
        compressor_class = _COMPRESSOR_CLASSES[layer_type]
        self.compressor = (
            None
            if compressor_class is None
            else compressor_class(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        )

    def _indexer_aux_active(self, cache_view: CompressedWindowCacheView | None) -> bool:
        """CSA warm-up applies only to stateless calls with a positive coefficient."""
        return (
            self.layer_type == "compressed_sparse_attention"
            and cache_view is None
            and self.config.indexer_aux_loss_coef > 0.0
        )

    def _decode_attend(
        self,
        q: Array,
        kv: Array,
        hidden_states: Array,
        q_residual: Array,
        position_ids: Array,
        cache_view: CompressedWindowCacheView,
        valid: Array | None = None,
    ) -> tuple[Array, CompressedWindowCacheView]:
        """Single-token cached decode over the fixed-shape sliding-window ring and compressed entries."""
        batch = q.shape[0]
        window = self.sliding_window
        stream_position = cache_view.cache_position.astype(jnp.int32)
        rows = jnp.arange(batch)
        write_slot = jnp.mod(stream_position, window)
        write_kv = kv[:, 0].astype(cache_view.window_kv.dtype)
        if valid is not None:
            write_kv = jnp.where(valid[:, None], write_kv, cache_view.window_kv[rows, write_slot])
        ring = cache_view.window_kv.at[rows, write_slot].set(write_kv)
        slots = jnp.arange(window, dtype=jnp.int32)
        slot_positions = stream_position[:, None] - jnp.mod(stream_position[:, None] - slots[None, :], window)
        attn_bias = jnp.where(slot_positions >= 0, 0.0, MASK_MIN).astype(jnp.float32)[:, None, None, :]
        kv_axis = ring
        if self.compressor is not None:
            compressed_kv, block_bias, cache_view = self.compressor.cached_forward(
                hidden_states, q_residual, position_ids, cache_view, valid=valid
            )
            if compressed_kv is not None:
                kv_axis = jnp.concatenate([ring, compressed_kv.astype(ring.dtype)], axis=1)
                attn_bias = jnp.concatenate([attn_bias, block_bias], axis=-1)
        advance = 1 if valid is None else valid.astype(jnp.int32)
        cache_view = cache_view.replace(window_kv=ring, cache_position=stream_position + advance)
        return self.fused_decode_attend(q, kv_axis, attn_bias[:, 0], platform=_DECODE_KERNEL_PLATFORM), cache_view

    def _extend_attend(
        self,
        q: Array,
        kv: Array,
        hidden_states: Array,
        q_residual: Array,
        positions: Array,
        valid: Array,
        cache_view: CompressedWindowCacheView,
    ) -> tuple[Array, CompressedWindowCacheView]:
        """Advance every row by a block of up to ``sliding_window`` tokens in one pass (batched packed prefill)."""
        slots, block = positions.shape
        window = self.sliding_window
        positions = positions.astype(jnp.int32)
        n_valid = jnp.sum(valid, axis=1).astype(jnp.int32)
        rows = jnp.arange(slots)[:, None]
        ring = cache_view.window_kv
        token_bias = block_token_bias(positions, valid, window)
        token_keys = jnp.concatenate([ring.astype(kv.dtype), kv], axis=1)
        write_slot = jnp.where(valid, positions % window, window)
        ring = ring.at[rows, write_slot].set(kv.astype(ring.dtype), mode="drop")
        gathered = gathered_bias = None
        if self.compressor is not None:
            top_k, cache_view = self.compressor.cached_extend(hidden_states, q_residual, positions, valid, cache_view)
            entries = cache_view.compressor_entries
            if entries is not None and top_k is None:
                reach = (positions + 1) // self.compressor.compress_rate
                visible = jnp.arange(entries.shape[1], dtype=jnp.int32)[None, None, :] < reach[..., None]
                token_keys = jnp.concatenate([token_keys, entries.astype(kv.dtype)], axis=1)
                token_bias = jnp.concatenate(
                    [token_bias, jnp.where(visible, 0.0, MASK_MIN).astype(jnp.float32)], axis=-1
                )
            elif entries is not None and top_k.shape[-1] > 0:
                k = top_k.shape[-1]
                flat, flat_bias = gather_selected_entries(entries, top_k.reshape(slots, block * k))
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
            precision=jax.lax.Precision.HIGHEST,
        )
        new_position = jnp.where(n_valid > 0, positions[:, 0] + n_valid, cache_view.cache_position)
        return out, cache_view.replace(window_kv=ring, cache_position=new_position)

    def _packed_forward(
        self,
        hidden_states: Float[Array, "one tokens hidden"],
        position_embeddings: dict[str, tuple[Array, Array]],
        position_ids: Int[Array, "one tokens"],
        cache_view: CompressedWindowCacheView,
        packed_meta: "PackedSlotMeta",
    ) -> tuple[Array, CompressedWindowCacheView]:
        """Serve a packed multi-request token stream against per-slot cache state."""
        del position_ids
        _, total_tokens, _ = hidden_states.shape
        num_slots = cache_view.cache_position.shape[0]
        cos, sin = position_embeddings[self.rope_label]

        restart = packed_meta.valid_grid[:, 0] & (packed_meta.positions_grid[:, 0] == 0)
        cache_view = cache_view.reset_rows(restart)

        q_residual, q = self.project_query(hidden_states, cos, sin)
        kv = self.project_kv(hidden_states, cos, sin)

        slot_tok, col_tok = packed_meta.slot_of_token, packed_meta.col_of_token
        safe_slot = jnp.minimum(slot_tok, num_slots - 1)

        def _decode_fast(cache_view):
            def _to_slots(values: Array) -> Array:
                return (
                    jnp.zeros((num_slots, *values.shape[1:]), dtype=values.dtype).at[slot_tok].set(values, mode="drop")
                )

            attn_col, cache_view = self._decode_attend(
                q=_to_slots(q[0].transpose(1, 0, 2))[:, :, None, :],
                kv=_to_slots(kv[0])[:, None, :],
                hidden_states=_to_slots(hidden_states[0])[:, None, :],
                q_residual=_to_slots(q_residual[0])[:, None, :],
                position_ids=packed_meta.positions_grid[:, :1],
                cache_view=cache_view,
                valid=packed_meta.valid_grid[:, 0],
            )
            return self.project_output(attn_col[:, :, 0, :][safe_slot][None, ...], cos, sin), cache_view

        def _grid_path(cache_view, block: int):
            width = -(-total_tokens // block) * block

            def _to_grid(values: Array) -> Array:
                return tokens_to_grid(values, slot_tok, col_tok, num_slots, width)

            def _pad_cols(grid: Array) -> Array:
                return grid if width == total_tokens else jnp.pad(grid, ((0, 0), (0, width - total_tokens)))

            hidden_grid = _to_grid(hidden_states[0])
            qres_grid = _to_grid(q_residual[0])
            q_grid = _to_grid(q[0].transpose(1, 0, 2))
            kv_grid = _to_grid(kv[0])
            pos_grid = _pad_cols(packed_meta.positions_grid)
            valid_grid = _pad_cols(packed_meta.valid_grid)
            num_used = occupied_columns(valid_grid)
            attn_columns = jnp.zeros((width, num_slots, self.num_heads, self.head_dim), dtype=cache_view.window_kv.dtype)

            def _block_step(start: Array, carry):
                view, acc = carry

                def cols(g: Array) -> Array:
                    return jax.lax.dynamic_slice_in_dim(g, start, block, axis=1)

                attn, view = self._extend_attend(
                    q=cols(q_grid).transpose(0, 2, 1, 3),
                    kv=cols(kv_grid),
                    hidden_states=cols(hidden_grid),
                    q_residual=cols(qres_grid),
                    positions=cols(pos_grid),
                    valid=cols(valid_grid),
                    cache_view=view,
                )
                acc = jax.lax.dynamic_update_slice_in_dim(
                    acc, attn.transpose(2, 0, 1, 3).astype(acc.dtype), start, axis=0
                )
                return view, acc

            def _column_step(col: Array, carry):
                view, acc = carry

                def idx(g: Array) -> Array:
                    return jax.lax.dynamic_index_in_dim(g, col, axis=1, keepdims=False)

                attn_col, view = self._decode_attend(
                    q=idx(q_grid)[:, :, None, :],
                    kv=idx(kv_grid)[:, None, :],
                    hidden_states=idx(hidden_grid)[:, None, :],
                    q_residual=idx(qres_grid)[:, None, :],
                    position_ids=idx(pos_grid)[:, None],
                    cache_view=view,
                    valid=idx(valid_grid),
                )
                acc = jax.lax.dynamic_update_index_in_dim(acc, attn_col[:, :, 0, :].astype(acc.dtype), col, axis=0)
                return view, acc

            cache_view, attn_columns = run_column_blocks(
                _block_step if block > 1 else _column_step, (cache_view, attn_columns), num_used=num_used, block=block
            )
            return self.project_output(
                grid_to_tokens(attn_columns, slot_tok, col_tok, num_slots)[None, ...], cos, sin
            ), cache_view

        def _general(cache_view):
            wide = packed_block_size(total_tokens, num_slots, self.sliding_window)
            narrow = packed_block_size(total_tokens, num_slots, self.sliding_window, cap_by_slot_share=True)
            if narrow >= wide:
                return _grid_path(cache_view, wide)
            return jax.lax.cond(
                occupied_columns(packed_meta.valid_grid) <= narrow,
                lambda c: _grid_path(c, narrow),
                lambda c: _grid_path(c, wide),
                cache_view,
            )

        if not inference_mode_forces_decode():
            return _general(cache_view)
        return jax.lax.cond(occupied_columns(packed_meta.valid_grid) <= 1, _decode_fast, _general, cache_view)

    def _attend(
        self,
        q: Array,
        kv: Array,
        *,
        token_valid: Array,
        token_bias: Array | None = None,
        block_bias: Array | None = None,
        entry_topk: Array | None = None,
        selected_scores: Array | None = None,
        q_segment_ids: Array | None = None,
    ) -> Array:
        """Full-sequence attention over ``[own token KVs | compressed entries]``."""
        batch, _, seq_len, _ = q.shape
        num_entries = kv.shape[1] - seq_len
        if _TRAIN_KERNEL_ENABLED and token_bias is None:
            if q_segment_ids is not None:
                packed_op = resolve_operation(
                    "packed_compressed_window_attention",
                    self.config,
                    runtime_dtype=self.dtype,
                    runtime_softmax_dtype=jnp.float32,
                )
                return packed_op(
                    q,
                    kv,
                    self.sinks.value,
                    token_valid,
                    q_segment_ids=q_segment_ids,
                    entry_topk=entry_topk,
                    entry_bias=block_bias,
                    selected_scores=selected_scores,
                    softmax_scale=self.scaling,
                    window=self.sliding_window,
                    precision=self.precision,
                )
            if entry_topk is not None:
                empty_bias = jnp.zeros((batch, seq_len, 0), jnp.float32)
                if selected_scores is None:
                    return self.fused_full_attend(
                        q,
                        kv,
                        empty_bias,
                        platform=_TRAIN_KERNEL_PLATFORM,
                        token_valid=token_valid,
                        entry_topk=entry_topk,
                    )
                return self.attn_op(
                    q,
                    kv,
                    empty_bias,
                    self.sinks.value.astype(jnp.float32),
                    softmax_scale=self.scaling,
                    window=self.sliding_window,
                    token_kv_len=seq_len,
                    platform=_TRAIN_KERNEL_PLATFORM,
                    token_valid=token_valid,
                    entry_topk=entry_topk,
                    selected_scores=selected_scores,
                    precision=self.precision,
                ).attention_outputs
            entry_bias = (
                block_bias[:, 0] if block_bias is not None else jnp.zeros((batch, seq_len, num_entries), jnp.float32)
            )
            return self.fused_full_attend(q, kv, entry_bias, platform=_TRAIN_KERNEL_PLATFORM, token_valid=token_valid)

        tok_bias = (
            token_bias
            if token_bias is not None
            else _window_token_bias_with_segments(token_valid, self.sliding_window, q_segment_ids=q_segment_ids)
        )
        if num_entries > 0:
            if block_bias is not None:
                ent_bias = block_bias
            elif entry_topk is not None:
                ent_bias = selection_bias(entry_topk, num_entries)
            else:
                ent_bias = jnp.zeros((batch, 1, seq_len, num_entries), jnp.float32)
            attn_bias = jnp.concatenate([tok_bias, ent_bias], axis=-1)
        else:
            attn_bias = tok_bias
        if _TRAIN_KERNEL_ENABLED:
            return self.fused_full_attend(q, kv, attn_bias[:, 0], platform=_TRAIN_KERNEL_PLATFORM)
        return self.sink_attend(q, kv, attn_bias)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        position_embeddings: dict[str, tuple[Array, Array]],
        position_ids: Int[Array, "batch seq"],
        token_bias: Float[Array, "batch 1 seq seq"] | None = None,
        cache_view: CompressedWindowCacheView | None = None,
        packed_meta: "PackedSlotMeta | None" = None,
        return_indexer_aux_loss: bool = False,
        token_valid: Bool[Array, "batch seq"] | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
    ) -> tuple[Array, CompressedWindowCacheView | None] | tuple[Array, CompressedWindowCacheView | None, Array | None]:
        """Run V4 attention (stateless, cached prefill, decode, or packed)."""
        if cache_view is not None and packed_meta is not None:
            output, cache_view = self._packed_forward(
                hidden_states, position_embeddings, position_ids, cache_view, packed_meta
            )
            return (output, cache_view, None) if return_indexer_aux_loss else (output, cache_view)

        indexer_aux_loss = None
        batch, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings[self.rope_label]
        q_residual, q = self.project_query(hidden_states, cos, sin)
        kv = self.project_kv(hidden_states, cos, sin)

        if cache_view is None or seq_len > 1:
            if cache_view is not None:
                window = self.sliding_window
                ring = cache_view.window_kv
                if seq_len >= window:
                    slot_idx = jnp.arange(seq_len - window, seq_len) % window
                    ring = ring.at[:, slot_idx].set(kv[:, seq_len - window :].astype(ring.dtype))
                else:
                    ring = ring.at[:, :seq_len].set(kv.astype(ring.dtype))
                cache_view = cache_view.replace(window_kv=ring, cache_position=cache_view.cache_position + seq_len)
            if q_segment_ids is not None and q_segment_ids.ndim == 3:
                q_segment_ids = q_segment_ids[:, 0, :]
            if token_valid is None:
                if token_bias is not None:
                    resolved_token_valid = jnp.diagonal(token_bias[:, 0], axis1=-2, axis2=-1) == 0
                elif q_segment_ids is not None:
                    resolved_token_valid = q_segment_ids >= 0
                else:
                    resolved_token_valid = jnp.ones((batch, seq_len), dtype=bool)
            else:
                resolved_token_valid = token_valid.astype(bool)
            if q_segment_ids is not None:
                resolved_token_valid = resolved_token_valid & (q_segment_ids >= 0)

            use_topk_path = _TRAIN_KERNEL_ENABLED and token_bias is None
            block_bias = entry_topk = selected_scores = None
            if self.compressor is not None:
                is_csa = isinstance(self.compressor, DeepseekV4CSACompressor)
                index_scores = None
                if self._indexer_aux_active(cache_view):
                    if use_topk_path:
                        compressed_kv, entry_topk, index_scores = self.compressor(
                            hidden_states,
                            q_residual,
                            position_ids,
                            return_scores=True,
                            return_topk=True,
                            q_segment_ids=q_segment_ids,
                        )
                    else:
                        compressed_kv, block_bias, index_scores = self.compressor(
                            hidden_states, q_residual, position_ids, return_scores=True, q_segment_ids=q_segment_ids
                        )
                elif cache_view is None:
                    if is_csa and use_topk_path:
                        compressed_kv, entry_topk, selected_scores = self.compressor(
                            hidden_states, q_residual, position_ids, return_topk=True, q_segment_ids=q_segment_ids
                        )
                    else:
                        compressed_kv, block_bias = self.compressor(
                            hidden_states, q_residual, position_ids, q_segment_ids=q_segment_ids
                        )
                elif is_csa and use_topk_path:
                    compressed_kv, entry_topk, cache_view = self.compressor.cached_forward(
                        hidden_states,
                        q_residual,
                        position_ids,
                        cache_view,
                        q_segment_ids=q_segment_ids,
                        return_topk=True,
                    )
                else:
                    compressed_kv, block_bias, cache_view = self.compressor.cached_forward(
                        hidden_states, q_residual, position_ids, cache_view, q_segment_ids=q_segment_ids
                    )
                if index_scores is not None and compressed_kv is not None:
                    entry_seg = (
                        _pure_window_segments(
                            q_segment_ids, compressed_kv.shape[1], self.compressor.compress_rate, two_series=is_csa
                        )
                        if q_segment_ids is not None
                        else None
                    )
                    indexer_aux_loss = indexer_distillation_loss(
                        q,
                        compressed_kv,
                        index_scores,
                        scaling=self.scaling,
                        window_kv=kv,
                        sinks=self.sinks.value,
                        token_valid=resolved_token_valid,
                        window=self.sliding_window,
                        precision=self.precision,
                        q_segment_ids=q_segment_ids,
                        entry_segment_ids=entry_seg,
                    )
                if compressed_kv is not None:
                    kv = jnp.concatenate([kv, compressed_kv.astype(kv.dtype)], axis=1)
            attn_output = self._attend(
                q,
                kv,
                token_valid=resolved_token_valid,
                token_bias=token_bias,
                block_bias=block_bias,
                entry_topk=entry_topk,
                selected_scores=selected_scores,
                q_segment_ids=q_segment_ids,
            )
        else:
            attn_output, cache_view = self._decode_attend(
                q=q,
                kv=kv,
                hidden_states=hidden_states,
                q_residual=q_residual,
                position_ids=position_ids,
                cache_view=cache_view,
            )

        output = self.project_output(attn_output.transpose(0, 2, 1, 3), cos, sin)
        return (output, cache_view, indexer_aux_loss) if return_indexer_aux_loss else (output, cache_view)


class DeepseekV4MLP(spx.Module):
    """Clamped SwiGLU MLP used as the DeepSeek-V4 shared expert."""

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.limit = config.swiglu_limit
        if str(config.hidden_act).lower() in ("silu", "swish"):
            self.fused_act_name = "clamped_swiglu"
            self.fused_act_params = (float(config.swiglu_limit),)
        linear_kwargs = dict(
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=config.mlp_bias,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.gate_up_proj = ColumnParallelLinear(
            self.hidden_size,
            (self.intermediate_size, self.intermediate_size),
            layout=dense_gate_up_layout(self.intermediate_size),
            **linear_kwargs,
        )
        self.down_proj = RowParallelLinear(self.intermediate_size, self.hidden_size, **linear_kwargs)
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Checkpoint reform rules fusing HF ``gate_proj``/``up_proj`` into ``gate_up_proj``."""
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def forward(self, hidden_states: Float[Array, "batch seq hidden"]) -> Float[Array, "batch seq hidden"]:
        """Apply the clamped SwiGLU shared-expert MLP."""
        if getattr(self, "fused_act_name", None) is not None:
            return gated_mlp_forward(self, hidden_states)
        gate_up = checkpoint_name(self.gate_up_proj(hidden_states), "mlp_gate_up")
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        return checkpoint_name(
            self.down_proj(clamped_swiglu(gate, up, limit=self.limit, act_fn=self.act_fn)), "mlp_down"
        )


class DeepseekV4Experts(spx.Module):
    """Stacked routed experts with clamped SwiGLU activation and HF 3-D tensor reform rules."""

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.num_experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.limit = config.swiglu_limit
        moe_kwargs = dict(
            rngs=rngs,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.gate_proj = ColumnParallelMoELinear(
            num_experts=self.num_experts, in_features=self.hidden_size, out_features=self.intermediate_size, **moe_kwargs
        )
        self.up_proj = ColumnParallelMoELinear(
            num_experts=self.num_experts, in_features=self.hidden_size, out_features=self.intermediate_size, **moe_kwargs
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=self.num_experts, in_features=self.intermediate_size, out_features=self.hidden_size, **moe_kwargs
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Split rules for the HF fused/stacked expert tensors."""
        intermediate_size = self.intermediate_size
        return {
            "gate_up_proj$": {
                "splits": [
                    {"name": "gate_proj.weight", "spliter": lambda x: x[:, :intermediate_size, :].permute(0, 2, 1)},
                    {"name": "up_proj.weight", "spliter": lambda x: x[:, intermediate_size:, :].permute(0, 2, 1)},
                ],
                "inverse_spliter": lambda torch, gate, up: torch.cat(
                    (gate.permute(0, 2, 1), up.permute(0, 2, 1)), dim=1
                ),
            },
            "down_proj$": {
                "splits": [{"name": "down_proj.weight", "spliter": lambda x: x.permute(0, 2, 1)}],
                "inverse_spliter": lambda x: x.permute(0, 2, 1),
            },
        }

    def forward(self, hidden_states: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply the clamped SwiGLU expert FFN over expert-grouped tokens."""
        gate = self.gate_proj(hidden_states, group_sizes, sorted_experts)
        up = self.up_proj(hidden_states, group_sizes, sorted_experts)
        return self.down_proj(
            clamped_swiglu(gate, up, limit=self.limit, act_fn=self.act_fn), group_sizes, sorted_experts
        )


class DeepseekV4TopKRouter(TopKRouter):
    """Learned V4 router: ``sqrtsoftplus``/``softmax``/``sigmoid`` scores + optional ``e_score_correction_bias``."""

    uses_score_correction: tp.ClassVar[bool] = True

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.hidden_dim = config.hidden_size
        self.scoring_func = config.scoring_func
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=self.uses_score_correction,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )

    def _score(self, logits: Array) -> Array:
        """Apply the configured scoring activation (fp32)."""
        if self.scoring_func == "sqrtsoftplus":
            return jnp.sqrt(jax.nn.softplus(logits))
        if self.scoring_func == "softmax":
            return jax.nn.softmax(logits, axis=-1)
        if self.scoring_func == "sigmoid":
            return jax.nn.sigmoid(logits)
        raise NotImplementedError(f"Unsupported DeepSeek-V4 scoring_func: {self.scoring_func!r}")

    def forward(self, hidden_states: Array) -> Array:
        """Compute per-expert raw routing scores ``[tokens, n_routed_experts]`` (fp32)."""
        return self._score(super().forward(hidden_states))


class DeepseekV4HashRouter(DeepseekV4TopKRouter):
    """Hash router for ``mlp_layer_types == "hash_moe"`` layers using frozen fp32 ``tid2eid[input_ids]``."""

    uses_score_correction: tp.ClassVar[bool] = False

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.tid2eid = ArrayParam.bound(
            shape=(config.vocab_size, self.top_k), dtype=jnp.float32, init_method="zeros", key=rngs.param
        )

    @property
    def reform_param(self):
        """Load routing IDs in their declared fp32 storage, not the model dtype."""
        return {
            "tid2eid$": {
                "splits": [{"name": "tid2eid", "spliter": lambda tensor: tensor.float()}],
                "inverse_spliter": lambda tensor: tensor,
                "preserve_dtype": True,
            }
        }


class DeepseekV4SparseMoeBlock(BaseMoeModule):
    """DeepSeek-V4 MoE block: learned or hash-routed clamped-SwiGLU experts + shared expert."""

    def __init__(
        self,
        config: DeepseekV4Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.is_hash = config.mlp_layer_types[layer_idx] == "hash_moe"
        self.routed_scaling_factor = config.routed_scaling_factor
        # Keep identity refine hook so moe_call defaults do not undo routed_scaling_factor.
        self.moe_hooks = self.moe_hooks.replace(refine_weights_hook=lambda weights: weights)
        common = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        router_class = DeepseekV4HashRouter if self.is_hash else DeepseekV4TopKRouter
        self.gate = router_class(config, **common)
        self.experts = DeepseekV4Experts(config, **common)
        self.shared_experts = DeepseekV4MLP(config, **common)

    def _select_hook(
        self, e_score_correction_bias: Array
    ) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
        """Learned-layer routing via :func:`make_group_topk_select_hook`."""
        return make_group_topk_select_hook(
            n_routed_experts=self.config.n_routed_experts,
            score_fn="none",
            e_score_correction_bias=e_score_correction_bias,
            n_group=1,
            norm_topk_prob=self.config.norm_topk_prob,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def _run_moe(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        *,
        gate_layer: tp.Callable[[Array], Array],
        select_hook: tp.Callable[[Array, Array | None, int], tuple[Array, Array]],
        post_write_gate: Float[Array, "batch seq hc"] | None = None,
        drop_extra_router_cols: bool = False,
    ) -> tuple[Array, Array]:
        """Run clamped-SwiGLU MoE dispatch shared by V4 learned/hash and V4.1 image-bias routing."""
        hooks = self.moe_hooks.replace(normalize_gate_logits=lambda logits: logits, select_hook=select_hook)
        limit = self.config.swiglu_limit
        out, router_scores = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=gate_layer,
            expert_layer=self.experts,
            wi_kernel=self.experts.gate_proj.kernel_view(),
            wu_kernel=self.experts.up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            ffn_activation=lambda gate, up: clamped_swiglu(gate, up, limit=limit, act_fn=self.experts.act_fn),
            hooks=hooks,
            layer_idx=self.layer_idx,
            shared_expert=self.shared_experts,
            post_write_gate=post_write_gate,
        )
        if drop_extra_router_cols:
            router_scores = router_scores[:, : self.config.n_routed_experts]
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_scores, "moe_router_logits")

    def forward(
        self,
        hidden_states: Float[Array, "batch seq hidden"],
        input_ids: Int[Array, "batch seq"] | None = None,
        *,
        post_write_gate: Float[Array, "batch seq hc"] | None = None,
    ) -> tuple[Array, Array]:
        """Route tokens through experts and add the shared expert."""
        num_experts = self.config.n_routed_experts
        gate_layer = self.gate
        if self.is_hash:
            if input_ids is None:
                raise ValueError(
                    "DeepSeek-V4 hash-MoE layers route via tid2eid[input_ids]; "
                    "`input_ids` must be provided (inputs_embeds-only forward is unsupported on hash layers)."
                )
            hash_indices = jnp.take(self.gate.tid2eid.value, input_ids.reshape(-1).astype(jnp.int32), axis=0)

            def _hash_gate(flat_hidden: Array) -> Array:
                scores = self.gate(flat_hidden)
                return jnp.concatenate([scores, hash_indices.astype(scores.dtype)], axis=-1)

            gate_layer = _hash_gate
            norm_topk_prob = self.config.norm_topk_prob

            def _select_hash(augmented_scores: Array, pre_bias_logits: Array | None, k: int) -> tuple[Array, Array]:
                del pre_bias_logits, k
                scores = augmented_scores[:, :num_experts].astype(jnp.float32)
                indices = augmented_scores[:, num_experts:].astype(jnp.int32)
                weights = jnp.take_along_axis(scores, indices, axis=-1)
                if norm_topk_prob:
                    weights = normalize_topk_weights(weights)
                return weights * self.routed_scaling_factor, indices

            select_hook = _select_hash
        else:
            select_hook = self._select_hook(self.gate.e_score_correction_bias.value)

        return self._run_moe(
            hidden_states,
            gate_layer=gate_layer,
            select_hook=select_hook,
            post_write_gate=post_write_gate,
            drop_extra_router_cols=self.is_hash,
        )


@auto_pytree
class _DeepseekV4DecoderLayerOutput(DecoderLayerOutput):
    """Layer output carrying an unscaled CSA indexer warm-up loss."""

    indexer_aux_loss: Array | None = None


class DeepseekV4DecoderLayer(spx.Module):
    """DeepSeek-V4 decoder block with manifold-constrained hyper-connection residual streams."""

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.attention_type = config.layer_types[layer_idx]
        common = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        norm_kwargs = dict(
            dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.self_attn = DeepseekV4Attention(config, layer_idx=layer_idx, **common)
        self.mlp = DeepseekV4SparseMoeBlock(config, layer_idx, **common)
        self.input_layernorm = RMSNorm(**norm_kwargs)
        self.post_attention_layernorm = RMSNorm(**norm_kwargs)
        self.attn_hc = DeepseekV4HyperConnection(config, **common)
        self.ffn_hc = DeepseekV4HyperConnection(config, **common)

    def forward(
        self,
        hidden_streams: Float[Array, "batch seq hc hidden"],
        position_embeddings: dict[str, tuple[Array, Array]],
        position_ids: Int[Array, "batch seq"],
        token_bias: Float[Array, "batch 1 seq seq"] | None = None,
        input_ids: Int[Array, "batch seq"] | None = None,
        output_router_logits: bool = False,
        cache_view: CompressedWindowCacheView | None = None,
        packed_meta: PackedSlotMeta | None = None,
        token_valid: Bool[Array, "batch seq"] | None = None,
        q_segment_ids: Int[Array, "batch seq"] | None = None,
    ) -> DecoderLayerOutput:
        """Run one V4 decoder block over the residual streams."""
        post, comb, collapsed = self.attn_hc(hidden_streams)
        aux_active = self.self_attn._indexer_aux_active(cache_view)
        attn_result = self.self_attn(
            self.input_layernorm(collapsed),
            position_embeddings,
            position_ids,
            token_bias,
            cache_view=cache_view,
            packed_meta=packed_meta,
            return_indexer_aux_loss=aux_active,
            token_valid=token_valid,
            q_segment_ids=q_segment_ids,
        )
        if aux_active:
            attn_output, cache_view, indexer_aux_loss = attn_result
        else:
            attn_output, cache_view = attn_result
            indexer_aux_loss = None
        hidden_streams = manifold_residual_write(hidden_streams, attn_output, post, comb, precision=self.precision)

        post, comb, collapsed = self.ffn_hc(hidden_streams)
        mlp_output, router_logits = self.mlp(
            self.post_attention_layernorm(collapsed),
            input_ids=input_ids,
            post_write_gate=self.ffn_hc.fused_post_write_gate(hidden_streams, post, comb),
        )
        hidden_streams = manifold_residual_write(hidden_streams, mlp_output, post, comb, precision=self.precision)

        return _DeepseekV4DecoderLayerOutput(
            hidden_states=hidden_streams,
            attention_weight=None,
            cache_view=cache_view,
            router_logits=router_logits if output_router_logits else None,
            indexer_aux_loss=indexer_aux_loss,
        )


def _reject_nonempty_cached_prefill(past_key_values) -> None:
    """Reject multi-token continuation that would overwrite compressor state."""
    raise_if_runtime_true(
        jnp.any(past_key_values[0].cache_position != 0),
        "DeepSeek-V4 cached multi-token prefill requires an empty cache; "
        "use one-token decode or reset the cache before prefill.",
    )


@auto_pytree
class DeepseekV4ModelOutput(MoeModelOutput):
    """:class:`MoeModelOutput` plus DSpark ``main_hidden`` (when ``output_dspark_hidden=True``)."""

    main_hidden: Array | None = None


@auto_pytree
class DeepseekV4CausalLMOutput(MoeCausalLMOutput):
    """:class:`MoeCausalLMOutput` plus ``main_hidden`` (see :class:`DeepseekV4ModelOutput`)."""

    main_hidden: Array | None = None


@register_module(TaskType.BASE_MODULE, config=DeepseekV4Config, model_type="deepseek_v4")
class DeepseekV4Model(EasyDeLBaseModule):
    """The base DeepSeek-V4 decoder backbone (stateless, cached prefill/decode, and eSurge packed serving)."""

    esurge_cache_family: tp.ClassVar[str] = "compressed_window"
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        num_layers = config.num_hidden_layers
        with self.assign_layer_stage(0, total_layers=num_layers):
            self.embed_tokens = Embed(
                config.vocab_size, config.hidden_size, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        remat_layer_block = auto_remat(
            DeepseekV4DecoderLayer,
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
                    )
                )
        with self.assign_layer_stage(max(0, num_layers - 1), total_layers=num_layers):
            self.hc_head = DeepseekV4HyperHead(
                config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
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
        output_dspark_hidden: bool = False,
    ) -> MoeModelOutput:
        """Forward pass through the V4 decoder stack (stateless, cached, or packed)."""
        del mode, output_attentions
        cached = past_key_values is not None
        if cached:
            if not isinstance(past_key_values, CompressedWindowCache):
                raise TypeError(
                    "DeepSeek-V4 requires a CompressedWindowCache; got "
                    f"{type(past_key_values).__name__}. Build one via init_cache/init_operations_cache."
                )
            if len(past_key_values) != len(self.layers):
                raise ValueError(f"Cache has {len(past_key_values)} views for {len(self.layers)} layers.")
            if any(view is None for view in past_key_values.views):
                raise ValueError(
                    "CompressedWindowCache views are uninitialized; build the cache via "
                    "init_cache/init_operations_cache (init_empty placeholders cannot be decoded into)."
                )
        output_router_logits = self.config.output_router_logits if output_router_logits is None else output_router_logits
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        all_hidden_states = () if output_hidden_states else None
        all_router_logits = () if output_router_logits else None
        dspark_targets: frozenset[int] = frozenset()
        if output_dspark_hidden:
            dspark_targets = frozenset(int(i) for i in (getattr(self.config, "dspark_target_layer_ids", None) or ()))
            if not dspark_targets or max(dspark_targets) >= len(self.layers) or min(dspark_targets) < 0:
                raise ValueError(
                    "output_dspark_hidden requires `dspark_target_layer_ids` inside "
                    f"[0, {len(self.layers)}); got {sorted(dspark_targets)}."
                )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids.astype("i4"))
        batch, sequence_length, _ = inputs_embeds.shape

        packed_qsl = getattr(cache_metadata, "query_start_loc", None)
        packed_num_seqs = getattr(cache_metadata, "num_seqs", None)
        is_packed = cached and batch == 1 and packed_qsl is not None and packed_num_seqs is not None
        is_decode = cached and sequence_length == 1 and not is_packed
        if not is_packed and sequence_length > 1:
            reject_packed_or_padded_batch(mask_info, attention_mask, family="DeepSeek-V4")
            if not cached and packed_qsl is not None and packed_num_seqs is not None and batch == 1:
                raise ValueError(
                    "DeepSeek-V4 stateless packed-document calls are not supported: pass a cache or an "
                    "unpacked batch (CSA/HCA compression follows physical offsets)."
                )

        packed_meta = token_valid = q_segment_ids = None
        if is_packed:
            if position_ids is None:
                raise ValueError("Packed eSurge serving requires explicit position_ids for the token stream.")
            packed_meta = build_packed_slot_meta(
                query_start_loc=packed_qsl,
                num_seqs=packed_num_seqs,
                recurrent_state_indices=getattr(cache_metadata, "recurrent_state_indices", None),
                position_ids=position_ids,
                num_slots=int(past_key_values[0].cache_position.shape[0]),
            )
        elif is_decode:
            if position_ids is None:
                position_ids = past_key_values[0].cache_position.astype(jnp.int32)[:, None]
        else:
            raw_q_seg = None
            if cached:
                _reject_nonempty_cached_prefill(past_key_values)
                if position_ids is None:
                    if attention_mask is not None:
                        am = attention_mask.astype(bool)
                        position_ids = jnp.where(am, am.astype(jnp.int32).cumsum(axis=-1) - 1, 0)
                    elif mask_info is not None and getattr(mask_info, "q_position_ids", None) is not None:
                        position_ids = mask_info.q_position_ids
                    else:
                        position_ids = jnp.broadcast_to(
                            jnp.arange(sequence_length, dtype=jnp.int32)[None, :], (batch, sequence_length)
                        )
            else:
                mask_info = MaskInfo.dynamic_init(
                    mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
                )
                if position_ids is None:
                    position_ids = mask_info.q_position_ids
                raw_q_seg = getattr(mask_info, "_q_segment_ids", None)
                if raw_q_seg is not None and raw_q_seg.ndim == 3:
                    raw_q_seg = raw_q_seg[:, 0, :]
                q_segment_ids = (
                    raw_q_seg if (raw_q_seg is not None and not getattr(mask_info, "padding_only", False)) else None
                )
            if attention_mask is not None:
                token_valid = attention_mask.astype(bool)
            elif raw_q_seg is not None:
                token_valid = raw_q_seg >= 0
            else:
                token_valid = jnp.ones((batch, sequence_length), dtype=bool)
            if raw_q_seg is not None:
                token_valid = token_valid & (raw_q_seg >= 0)

        position_embeddings = {
            label: labeled_rope_cos_sin(self.config, label, position_ids, inputs_embeds.dtype)
            for label in ("main", "compress")
        }
        hidden_streams = apply_logical_sharding(
            jnp.broadcast_to(
                inputs_embeds[:, :, None, :],
                (batch, sequence_length, self.config.hc_mult, self.config.hidden_size),
            ).astype(inputs_embeds.dtype),
            dynamic_axes=HyperStreamSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        def _layer_loop(block, carry):
            hidden_streams, all_hidden_states, all_router_logits, captures, indexer_aux_loss, idx = carry
            if output_hidden_states:
                all_hidden_states += (hidden_streams,)
            cache_view = self._layer_cache_view_at(None, idx, enabled=cached, cache=past_key_values)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = block(
                    hidden_streams=hidden_streams,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    token_bias=None,
                    input_ids=input_ids,
                    output_router_logits=output_router_logits,
                    cache_view=cache_view,
                    packed_meta=packed_meta,
                    token_valid=token_valid,
                    q_segment_ids=q_segment_ids,
                )
            self._layer_cache_view_update(None, idx, layer_outputs.cache_view, enabled=cached, cache=past_key_values)
            hidden_streams = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
            if output_router_logits:
                all_router_logits += (layer_outputs.router_logits,)
            if idx in dspark_targets:
                captures += (hidden_streams.mean(axis=2),)
            layer_aux = layer_outputs.indexer_aux_loss
            if layer_aux is not None:
                indexer_aux_loss = layer_aux if indexer_aux_loss is None else indexer_aux_loss + layer_aux
            return hidden_streams, all_hidden_states, all_router_logits, captures, indexer_aux_loss, idx + 1

        hidden_streams, all_hidden_states, all_router_logits, captures, indexer_aux_loss, _ = self.layers.scan(
            _layer_loop,
            (hidden_streams, all_hidden_states, all_router_logits, () if output_dspark_hidden else None, None, 0),
            trace=True,
            **self._layer_scan_kwargs("text"),
        )
        hidden_states = self.norm(self.hc_head(hidden_streams))
        out_kwargs = dict(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=None,
            router_logits=all_router_logits,
            past_key_values=past_key_values if cached else None,
            indexer_aux_loss=indexer_aux_loss,
        )
        if output_dspark_hidden:
            return DeepseekV4ModelOutput(**out_kwargs, main_hidden=jnp.concatenate(captures, axis=-1))
        return MoeModelOutput(**out_kwargs)

    def create_compressed_window_cache_config(
        self, batch_size: int, max_length: int, spec_trace_len: int = 0
    ) -> CompressedWindowCacheConfig:
        """Build the cache configuration for this model's layer schedule."""
        config = self.config
        return CompressedWindowCacheConfig.create(
            num_hidden_layers=config.num_hidden_layers,
            partition_axis=config.partition_axis,
            batch_size=batch_size,
            max_length=max_length,
            sliding_window=config.sliding_window,
            head_dim=config.head_dim,
            index_head_dim=config.index_head_dim,
            csa_rate=config.compress_rates["compressed_sparse_attention"],
            hca_rate=config.compress_rates["heavily_compressed_attention"],
            layer_types=tuple(config.layer_types),
            spec_trace_len=spec_trace_len,
        )

    def init_operations_cache(
        self, batch_size: int, max_length: int, starts=None, dtype: jnp.dtype | None = None, **kwargs
    ) -> CompressedWindowCache:
        """Allocate the compressed sliding-window decode cache."""
        spec_trace_len = int(kwargs.pop("spec_trace_len", 0) or 0)
        del starts, kwargs
        return CompressedWindowCache.init_cache(
            config=self.create_compressed_window_cache_config(
                batch_size=batch_size, max_length=max_length, spec_trace_len=spec_trace_len
            ),
            dtype=dtype if dtype is not None else self.dtype,
        )

    def init_cache(
        self, batch_size: int, max_length: int, starts=None, shardings=None, pad_token_id=None
    ) -> CompressedWindowCache:
        """Allocate the compressed sliding-window decode cache."""
        del shardings, pad_token_id
        return self.init_operations_cache(batch_size=batch_size, max_length=max_length, starts=starts)

    def get_encoder(self):
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        return self

    def get_lm_head(self):
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        return self.embed_tokens


# ---------------------------------------------------------------- checkpoint keys

DEEPSEEK_V4_LEAF_ALIASES: dict[str, str] = {
    "wq_a": "q_a_proj",
    "wq_b": "q_b_proj",
    "wkv": "kv_proj",
    "wo_a": "o_a_proj",
    "wo_b": "o_b_proj",
    "q_norm": "q_a_norm",
    "wgate": "gate_proj",
    "norm": "kv_norm",
    "ape": "position_bias",
    "bias": "e_score_correction_bias",
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
}
_V4_ROOT_ALIASES = {
    "embed.weight": "model.embed_tokens.weight",
    "head.weight": "lm_head.weight",
    "norm.weight": "model.norm.weight",
    "hc_head_base": "model.hc_head.hc_base",
    "hc_head_fn": "model.hc_head.hc_fn",
    "hc_head_scale": "model.hc_head.hc_scale",
}
_V4_HC_ALIASES = {
    f"hc_{site}_{leaf}": f"{site}_hc.{leaf}" for site in ("attn", "ffn") for leaf in ("base", "fn", "scale")
}

DEEPSEEK_V4_KEY_RULES = KeyRuleSet(
    [
        Map(r"(?:model\.)?mtp\..*", None),
        Map(r"(?:model|lm_head)\..*", KEEP),
        Map(
            r"(?P<root>embed\.weight|head\.weight|norm\.weight|hc_head_(?:base|fn|scale))",
            "{root}",
            rename={"root": _V4_ROOT_ALIASES},
        ),
        Map(r"(?!layers\.\d+\.).*", None),
        Map(
            r"layers\.(?P<i>\d+)\.(?P<hc>hc_(?:attn|ffn)_(?:base|fn|scale))",
            "model.layers.{i}.{hc}",
            rename={"hc": _V4_HC_ALIASES},
        ),
        Map(r"layers\.(?P<i>\d+)\.attn\.attn_sink", "model.layers.{i}.self_attn.sinks"),
        Rewrite(r"^(?P<p>layers\.\d+\.)attn\.indexer\.compressor\.", "{p}self_attn.compressor.indexer."),
        Rewrite(
            r"^(?P<p>layers\.\d+\.)attn\.indexer\.weights_proj", "{p}self_attn.compressor.indexer.scorer.weights_proj"
        ),
        Rewrite(r"^(?P<p>layers\.\d+\.)attn\.indexer\.", "{p}self_attn.compressor.indexer."),
        Rewrite(r"\.attn\.", ".self_attn."),
        Rewrite(r"\.ffn\.", ".mlp."),
        Rewrite(r"\.attn_norm\.", ".input_layernorm."),
        Rewrite(r"\.ffn_norm\.", ".post_attention_layernorm."),
        Map(
            r"layers\.(?P<i>\d+)\.(?P<path>(?:.*\.)?)(?P<leaf>[^.]*)\.(?P<suffix>weight|scale)",
            "model.layers.{i}.{path}{leaf}.{suffix}",
            rename={"leaf": DEEPSEEK_V4_LEAF_ALIASES},
        ),
        Map(
            r"layers\.(?P<i>\d+)\.(?P<path>(?:.*\.)?)(?P<leaf>[^.]*)",
            "model.layers.{i}.{path}{leaf}",
            rename={"leaf": DEEPSEEK_V4_LEAF_ALIASES},
        ),
    ],
    name="deepseek_v4",
)


def mtp_stage_block_rule(block_rules: KeyRuleSet) -> Nested:
    """``mtp.N.<block key>`` -> ``stages.N.<name>``: a DSpark stage block reuses the backbone's ``layers.N`` rules."""
    return Nested(
        r"mtp\.(?P<s>\d+)\.(?P<r>.+)",
        block_rules,
        inner_key="layers.{s}.{r}",
        inner_result=r"model\.layers\.{s}\.(?P<tail>.*)",
        target="stages.{s}.{tail}",
    )


DEEPSEEK_V4_MTP_KEY_RULES = KeyRuleSet(
    [
        Map(r"stages\..*", KEEP),
        Map(r"mtp\.\d+\.(?:embed|head)\..*", None),
        Map(
            r"mtp\.(?P<s>\d+)\.(?P<r>main_proj\.(?:weight|scale)|main_norm\.weight|norm\.weight"
            r"|markov_head\.markov_w[12]\.weight|confidence_head\.proj\.weight)",
            "stages.{s}.{r}",
        ),
        Map(
            r"mtp\.(?P<s>\d+)\.(?P<hc>hc_head_(?:fn|base|scale))",
            "stages.{s}.{hc}",
            rename={"hc": {f"hc_head_{leaf}": f"hc_head.hc_{leaf}" for leaf in ("fn", "base", "scale")}},
        ),
        mtp_stage_block_rule(DEEPSEEK_V4_KEY_RULES),
    ],
    name="deepseek_v4_mtp",
)


@register_module(TaskType.CAUSAL_LM, config=DeepseekV4Config, model_type="deepseek_v4")
class DeepseekV4ForCausalLM(BaseCausalLMModule[DeepseekV4Model, DeepseekV4Config]):  # type: ignore
    """DeepSeek-V4 with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "deepseek_v4"
    _config_class = DeepseekV4Config
    esurge_cache_family: tp.ClassVar[str] = "compressed_window"
    checkpoint_key_rules: tp.ClassVar[KeyRuleSet] = DEEPSEEK_V4_KEY_RULES
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: DeepseekV4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=DeepseekV4Model,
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
        output_dspark_hidden: bool = False,
    ) -> MoeCausalLMOutput:
        """Forward pass producing vocabulary logits and optional DSpark main hidden states."""
        if output_dspark_hidden:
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
                output_dspark_hidden=True,
            )
            logits = (
                self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
            )
            return DeepseekV4CausalLMOutput(
                aux_loss=self.compute_aux_loss(outputs, attention_mask=attention_mask),
                indexer_aux_loss=outputs.indexer_aux_loss,
                logits=logits,
                hidden_states=outputs.hidden_states,
                last_hidden_state=outputs.last_hidden_state,
                attentions=None,
                router_logits=outputs.router_logits,
                past_key_values=outputs.past_key_values,
                main_hidden=outputs.main_hidden,
            )
        return self.forward_moe(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            aux_loss_fn=None,
        )

    def init_operations_cache(
        self, batch_size: int, max_length: int, starts=None, dtype: jnp.dtype | None = None, **kwargs
    ) -> CompressedWindowCache:
        """Allocate the compressed sliding-window decode cache (delegates to the base model)."""
        return self.model.init_operations_cache(
            batch_size=batch_size, max_length=max_length, starts=starts, dtype=dtype, **kwargs
        )

    def init_cache(
        self, batch_size: int, max_length: int, starts=None, shardings=None, pad_token_id=None
    ) -> CompressedWindowCache:
        """Allocate the compressed sliding-window decode cache (delegates to the base model)."""
        return self.model.init_cache(
            batch_size=batch_size, max_length=max_length, starts=starts, shardings=shardings, pad_token_id=pad_token_id
        )


__all__ = [
    "DeepseekV4Attention",
    "DeepseekV4CausalLMOutput",
    "DeepseekV4DecoderLayer",
    "DeepseekV4ForCausalLM",
    "DeepseekV4Model",
    "DeepseekV4ModelOutput",
    "DeepseekV4SparseMoeBlock",
]
