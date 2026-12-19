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

"""Muse-Glimmer multimodal model (packed windowed ViT + gated-attention decoder)."""

import typing as tp
from functools import cached_property

import jax
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    DecoderLayerOutput,
    ModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import ColumnParallelLinear, Embed, RMSNorm, RowParallelLinear
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.attention._unified import (
    cu_seqlens_to_segment_ids,
    resolve_dense_encoder_attn_mechanism,
    run_dense_encoder_attention,
)
from easydel.layers.layouts import FusedColumnLayout, FusedSegment
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import LayerNorm, lowfloats, rms_norm
from easydel.layers.rotary import (
    AxialVisionRotaryEmbedding,
    apply_rope_split_half,
    vision_grid_pos_embed_interpolation_indices_and_weights,
    vision_grid_position_ids,
)
from easydel.modules._base import (
    BaseDecoderModel,
    BaseVisionLanguageModule,
    apply_logit_softcapping,
    resolve_final_logit_softcapping,
)

from .muse_glimmer_configuration import MuseGlimmerConfig, MuseGlimmerTextConfig, MuseGlimmerVisionConfig


@auto_pytree
class MuseGlimmerModelOutputWithPast(ModelOutput):
    """Output of :class:`MuseGlimmerModel` carrying optional merged vision features."""

    last_hidden_state: Array = None
    past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None
    image_hidden_states: Array | None = None


class MuseGlimmerCenteredRMSNorm(RMSNorm):
    """Zero-centered ``(1 + w)`` RMSNorm computed in fp32."""

    kernel_init = staticmethod(jax.nn.initializers.zeros)

    def __init__(self, dim: int, epsilon: float = 1e-6, param_dtype: jnp.dtype = jnp.float32) -> None:
        super().__init__(dim, eps=epsilon, dtype=param_dtype, param_dtype=param_dtype, scale_offset=1.0, fp32_scale=True)


def get_vision_cu_seqlens(grid_thw: np.ndarray) -> np.ndarray:
    """Cumulative per-frame patch counts for a packed vision batch."""
    per_frame = np.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return np.concatenate([[0], np.cumsum(per_frame)]).astype(np.int32)


def get_vision_position_ids(grid_thw: np.ndarray, spatial_merge_size: int) -> np.ndarray:
    """Per-patch ``(height, width)`` indices in spatial-merge-block order."""
    return vision_grid_position_ids(grid_thw, spatial_merge_size).astype(np.int32)


def get_vision_window_index(
    grid_thw: np.ndarray,
    spatial_merge_size: int,
    window_size: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Window-attention permutation and its cumulative window boundaries."""
    window_index: list[np.ndarray] = []
    cu_window_seqlens: list[int] = [0]
    offset = 0
    merger_window = window_size // spatial_merge_size // patch_size
    merge_unit = spatial_merge_size**2

    for grid_t, grid_h, grid_w in grid_thw.tolist():
        grid_t, grid_h, grid_w = int(grid_t), int(grid_h), int(grid_w)
        llm_h, llm_w = grid_h // spatial_merge_size, grid_w // spatial_merge_size
        index = np.arange(grid_t * llm_h * llm_w).reshape(grid_t, llm_h, llm_w)
        pad_h = merger_window - llm_h % merger_window
        pad_w = merger_window - llm_w % merger_window
        num_wh, num_ww = (llm_h + pad_h) // merger_window, (llm_w + pad_w) // merger_window
        padded = np.pad(index, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=-100)
        padded = padded.reshape(grid_t, num_wh, merger_window, num_ww, merger_window)
        padded = padded.transpose(0, 1, 3, 2, 4).reshape(grid_t, num_wh * num_ww, merger_window, merger_window)
        seqlens = (padded != -100).sum(axis=(2, 3)).reshape(-1)
        flat = padded.reshape(-1)
        window_index.append(flat[flat != -100] + offset)
        cu_window_seqlens.extend((np.cumsum(seqlens) * merge_unit + cu_window_seqlens[-1]).tolist())
        offset += grid_t * llm_h * llm_w

    merged = np.concatenate(window_index, axis=0).astype(np.int32)
    cumulative = np.asarray(cu_window_seqlens, dtype=np.int32)
    keep = np.concatenate([[True], cumulative[1:] != cumulative[:-1]])
    return merged, cumulative[keep]


def get_vision_interpolation_indices_and_weights(
    grid_thw: np.ndarray,
    num_grid_per_side: int,
    spatial_merge_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather bilinear interpolation indices and weights for the learned position grid."""
    indices, weights = vision_grid_pos_embed_interpolation_indices_and_weights(
        grid_thw, num_grid_per_side, spatial_merge_size=spatial_merge_size, align_corners=False, padding_mode="zeros"
    )
    return indices.astype(np.int32), weights.astype(np.float32)


def get_vision_pixel_shuffle_index(grid_thw: np.ndarray, merge_size: int) -> np.ndarray:
    """Permutation grouping each ``merge_size**2`` spatial block contiguously."""
    indices = []
    offset = 0
    for frames, height, width in grid_thw.tolist():
        frames, height, width = int(frames), int(height), int(width)
        permutation = (
            np.arange(height * width)
            .reshape(height // merge_size, merge_size, width // merge_size, merge_size)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        )
        if frames > 1:
            permutation = (permutation[None, :] + (np.arange(frames) * height * width).reshape(frames, 1)).reshape(-1)
        indices.append(permutation + offset)
        offset += frames * height * width
    return np.concatenate(indices, axis=0).astype(np.int32)


def _muse_glimmer_attention_layout(*, q_size: int, gate_size: int, kv_size: int) -> FusedColumnLayout:
    return FusedColumnLayout(
        segments=(
            FusedSegment("q", q_size, "q_proj"),
            FusedSegment("gate", gate_size, "gate_proj"),
            FusedSegment("k", kv_size, "k_proj"),
            FusedSegment("v", kv_size, "v_proj"),
        ),
        log_label="Muse-Glimmer gated-attention Q/gate/K/V groups",
    )


class MuseGlimmerTextMLP(GatedMLP):
    """SwiGLU feed-forward network for a Muse-Glimmer decoder layer."""

    def __init__(
        self,
        config: MuseGlimmerTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        self.layer_idx = layer_idx
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            hidden_act=config.hidden_activation,
        )


class MuseGlimmerTextAttention(UnifiedAttention):
    """Gated causal attention with scale-less QK-norm and per-layer RoPE/NoPE."""

    def __init__(
        self,
        config: MuseGlimmerTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        self.is_sliding = config.layer_types is not None and config.layer_types[layer_idx] == "sliding_attention"
        self.layer_rope_theta = float(config.layer_rope_theta[layer_idx])
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=False,
        )
        self.layer_idx = layer_idx
        self.qk_scale_factor = float(config.qk_scale_factor)
        self.qk_norm_eps = float(config.rms_norm_eps)

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        q_out = self.num_heads * self.head_dim
        kv_out = self.num_key_value_heads * self.head_dim
        layout = _muse_glimmer_attention_layout(q_size=q_out, gate_size=q_out, kv_size=kv_out)
        return ColumnParallelLinear(
            config.hidden_size,
            layout.out_features,
            rngs=rngs,
            use_bias=getattr(config, "attention_bias", False),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
            layout=layout,
        )

    def _create_rotary(self, config: MuseGlimmerTextConfig, dtype: jnp.dtype):
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=self.layer_rope_theta or config.rope_theta,
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        query_states = rms_norm(query_states, eps=self.qk_norm_eps, upcast=True) * self.qk_scale_factor
        key_states = rms_norm(key_states, eps=self.qk_norm_eps, upcast=True)
        return query_states, key_states, value_states

    def forward_standard(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple | None]:
        """Run gated causal attention with fused ``[Q | gate | K | V]`` projection."""
        del alibi
        batch_size, sequence_length = hidden_states.shape[:2]
        qkv = checkpoint_name(self.query_key_value_projection(hidden_states), "attn_qkv")
        query_states, gate, key_states, value_states = self.query_key_value_projection.split(qkv, config=self.config)

        head_shape = (batch_size, sequence_length, -1, self.head_dim)
        query_states = query_states.reshape(head_shape)
        gate = gate.reshape(head_shape)
        key_states = key_states.reshape(head_shape)
        value_states = value_states.reshape(head_shape)

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)
        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        attn_output, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_output = apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        if attn_output.dtype in lowfloats or gate.dtype in lowfloats:
            attn_output = (attn_output.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(
                attn_output.dtype
            )
        else:
            attn_output = attn_output * jax.nn.sigmoid(gate)

        attn_output = self.shard_attention_prod(self._merge_heads(attn_output), pre_projection=True)
        attn_output = self.shard_attention_prod(checkpoint_name(self.output_projection(attn_output), "attn_output"))

        layer_out = AttentionLayerOutput(
            attention_output=attn_output, attention_weight=attn_weights_out, cache_view=cache_view
        )
        return (layer_out, captured_kv) if return_shared_kv else layer_out


class MuseGlimmerTextDecoderLayer(spx.Module):
    """Decoder layer with zero-centered sandwich norms around gated attention and SwiGLU FFN."""

    def __init__(
        self,
        config: MuseGlimmerTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx

        common = dict(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )
        self.self_attn = MuseGlimmerTextAttention(**common)
        self.is_full_attention = not self.self_attn.is_sliding
        self.mlp = MuseGlimmerTextMLP(**common)
        self.input_layernorm = MuseGlimmerCenteredRMSNorm(
            config.hidden_size, epsilon=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.post_attention_layernorm = MuseGlimmerCenteredRMSNorm(
            config.hidden_size, epsilon=config.post_norm_eps, param_dtype=param_dtype
        )
        self.pre_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(
            config.hidden_size, epsilon=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.post_feedforward_layernorm = MuseGlimmerCenteredRMSNorm(
            config.hidden_size, epsilon=config.post_norm_eps, param_dtype=param_dtype
        )

    def forward(
        self,
        hidden_states: Array,
        mask_info: MaskInfo,
        position_ids: Array,
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Array | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run one decoder layer with sandwich norms."""
        residual = hidden_states
        attn_res = self.self_attn(
            self.input_layernorm(hidden_states),
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        hidden_states = checkpoint_name(
            residual + self.post_attention_layernorm(attn_outputs.attention_output), "residual"
        )

        residual = hidden_states
        ffn_in = self.pre_feedforward_layernorm(hidden_states)
        ffn_out = (
            blockwise_ffn(self.mlp, ffn_in, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(ffn_in)
        )
        hidden_states = apply_logical_sharding(
            checkpoint_name(residual + self.post_feedforward_layernorm(ffn_out), "residual"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        decoder_out = DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=MuseGlimmerTextConfig, model_type="muse_glimmer_text")
class MuseGlimmerTextModel(BaseDecoderModel):
    """Muse-Glimmer language-model trunk with per-layer RoPE/NoPE tables."""

    _layer_class = MuseGlimmerTextDecoderLayer

    @cached_property
    def frequencies(self):
        """Precomputed RoPE table for the global ``rope_theta``."""
        return self.config.get_basic_frequencies(
            head_size=self.config.head_dim, rotary_dim=self.config.head_dim, base=self.config.rope_theta
        )

    @cached_property
    def rope_frequency_bank(self) -> tuple[Array, Array]:
        """Stacked per-layer RoPE tables plus layer-index selector (0 -> identity NoPE)."""
        head_dim = self.config.head_dim
        distinct: list[float] = []
        selector: list[int] = []
        for theta in self.config.layer_rope_theta:
            key = float(theta) if theta else 0.0
            if key not in distinct:
                distinct.append(key)
            selector.append(distinct.index(key))

        reference = jnp.asarray(getattr(self.frequencies, "value", self.frequencies))
        tables = []
        for theta in distinct:
            if theta == 0.0:
                half = reference.shape[-1] // 2
                tables.append(
                    jnp.concatenate(
                        [
                            jnp.ones((reference.shape[0], half), dtype=reference.dtype),
                            jnp.zeros((reference.shape[0], reference.shape[-1] - half), dtype=reference.dtype),
                        ],
                        axis=-1,
                    )
                )
            elif theta == float(self.config.rope_theta):
                tables.append(reference)
            else:
                table = self.config.get_basic_frequencies(head_size=head_dim, rotary_dim=head_dim, base=theta)
                tables.append(jnp.asarray(getattr(table, "value", table)))
        return jnp.stack(tables), jnp.asarray(selector, dtype=jnp.int32)

    def embed_input_ids(self, input_ids: Int[Array, "batch seq_len"]) -> Array:
        """Look up token embeddings and apply scale-less RMSNorm."""
        embeddings = self.embed_tokens(input_ids.astype("i4"))
        return checkpoint_name(rms_norm(embeddings, eps=self.config.rms_norm_eps, upcast=True), "embeddings")

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        trace: bool = False,
    ) -> BaseModelOutput:
        """Forward pass through the Muse-Glimmer text decoder stack."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)

        sequence_length = inputs_embeds.shape[1]
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError(
                "Maximum Position Embedding Reached! "
                f"(Expected <= {self.config.max_position_embeddings} got {sequence_length})"
            )

        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(self.config.num_cache_layers)

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        trace_layers = self._layer_scan_trace(
            trace,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or self.config.is_looped,
        )
        cache_views = views if trace_layers else None
        frequency_tables, frequency_selector = self.rope_frequency_bank

        if self.config.is_looped:
            uniform_frequencies = frequency_tables.shape[0] == 1

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                layer_freqs = (
                    frequency_tables[0] if uniform_frequencies else frequency_tables[frequency_selector[block.layer_idx]]
                )
                return block(
                    hidden_states=h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    frequencies=layer_freqs,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )

            hidden_states, all_hidden_states, all_attentions, _ = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not trace and not needs_trace_cache and uniform_frequencies,
                scan_scope="text",
                output_hidden_states=bool(output_hidden_states),
                output_attentions=bool(output_attentions),
            )
        else:

            def _run_layer(block, carry):
                hs, cv, ah, aa, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = block(
                        hidden_states=hs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        frequencies=frequency_tables[frequency_selector[idx]],
                    )
                hs = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                cv = self._layer_cache_view_update(
                    cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                )
                if output_attentions:
                    aa = (*aa, layer_outputs.attention_weight)
                return hs, cv, ah, aa, idx + 1

            hidden_states, _, all_hidden_states, all_attentions, _ = self.layers.scan(
                _run_layer,
                (hidden_states, cache_views, all_hidden_states, all_attentions, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = checkpoint_name(self.norm(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
        )


class MuseGlimmerVisionMLP(spx.Module):
    """Two-layer feed-forward block of a vision encoder layer."""

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        init = jax.nn.initializers.normal(config.initializer_range)
        common = dict(
            use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, kernel_init=init, rngs=rngs
        )
        self.fc1 = ColumnParallelLinear(config.hidden_size, config.intermediate_size, **common)
        self.fc2 = RowParallelLinear(config.intermediate_size, config.hidden_size, **common)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: Array) -> Array:
        return self.fc2(self.act(self.fc1(hidden_states)))


class MuseGlimmerVisionAttention(UnifiedAttention):
    """Bidirectional attention over packed vision patches."""

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.layer_idx = layer_idx
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=False,
            use_gqa=False,
        )

    def define_network(self, config, dtype, param_dtype, precision, rngs) -> None:
        layout = FusedColumnLayout(
            segments=(
                FusedSegment("q", self.hidden_size, "q_proj"),
                FusedSegment("k", self.hidden_size, "k_proj"),
                FusedSegment("v", self.hidden_size, "v_proj"),
            ),
            log_label="Muse-Glimmer vision Q/K/V groups",
        )
        init = jax.nn.initializers.normal(config.initializer_range)
        self.qkv_proj = ColumnParallelLinear(
            self.hidden_size,
            layout.out_features,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=init,
            rngs=rngs,
            layout=layout,
        )
        self.qkv_proj.build_reform_param("qkv_proj", config=config, include_bias=True)
        self.proj = RowParallelLinear(
            self.hidden_size,
            self.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=init,
            rngs=rngs,
        )
        self.rotary = None
        self.attention_performer = self._create_attention_performer(config, rngs)

    @property
    def reform_param(self):
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config, include_bias=True)

    def _create_attention_performer(self, config, rngs: spx.Rngs) -> FlexibleAttentionModule:
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    def forward(  # type: ignore[override]
        self,
        hidden_states: Array,
        attention_bias: Array | None,
        position_embeddings: tuple[Array, Array],
        *,
        mask_info: MaskInfo | None = None,
    ) -> Array:
        """Run bidirectional attention over packed vision patches."""
        seq_length = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        query_states, key_states, value_states = self.qkv_proj.split(qkv, config=self.config)

        head_shape = (1, seq_length, self.num_heads, self.head_dim)
        cos, sin = position_embeddings
        query_states = apply_rope_split_half(query_states.reshape(head_shape), cos, sin)
        key_states = apply_rope_split_half(key_states.reshape(head_shape), cos, sin)
        value_states = value_states.reshape(head_shape)

        bias = (
            None
            if mask_info is not None or attention_bias is None
            else jnp.broadcast_to(attention_bias, (1, self.num_heads, seq_length, seq_length))
        )
        attn_output = run_dense_encoder_attention(
            self.attention_performer,
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            bias=bias,
            causal=False,
            precision=self.precision,
        ).attention_outputs

        attn_output = self.shard_attention_prod(attn_output.reshape(seq_length, -1), pre_projection=True)
        return self.shard_attention_prod(checkpoint_name(self.proj(attn_output), "vision_attn_output"))


class MuseGlimmerVisionEncoderLayer(spx.Module):
    """Pre-norm vision encoder block."""

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.layer_idx = layer_idx
        self.norm1 = LayerNorm(config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.norm2 = LayerNorm(config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.attn = MuseGlimmerVisionAttention(layer_idx=layer_idx, **common)
        self.mlp = MuseGlimmerVisionMLP(**common)

    def forward(
        self,
        hidden_states: Array,
        attention_bias: Array | None,
        position_embeddings: tuple[Array, Array],
        *,
        mask_info: MaskInfo | None = None,
    ) -> Array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            attention_bias=attention_bias,
            position_embeddings=position_embeddings,
            mask_info=mask_info,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MuseGlimmerVisionPatchEmbedder(spx.Module):
    """Linear patch embedding plus bilinearly resampled learned position grid."""

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.num_grid_per_side = config.pos_emb_height
        patch_features = config.patch_temporal * config.in_channels * config.patch_size**2
        init = jax.nn.initializers.normal(config.initializer_range)
        self.patch_embedding = ColumnParallelLinear(
            patch_features,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=init,
            rngs=rngs,
        )
        self.position_embedding_table = Embed(
            num_embeddings=config.pos_emb_height * config.pos_emb_width,
            features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            embedding_init=init,
            rngs=rngs,
        )

    def forward(self, pixel_values: Array, grid_thw: np.ndarray) -> Array:
        embeddings = self.patch_embedding(pixel_values.astype(self.dtype))
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=self.num_grid_per_side, spatial_merge_size=1
        )
        taps = self.position_embedding_table(jnp.asarray(interp_indices))
        pos_embeds = jnp.sum(taps * jnp.asarray(interp_weights)[:, :, None], axis=1)
        return embeddings + pos_embeds.astype(embeddings.dtype)


@register_module(TaskType.BASE_VISION, config=MuseGlimmerVisionConfig, model_type="muse_glimmer_vision")
class MuseGlimmerVisionModel(EasyDeLBaseModule):
    """Packed windowed ViT tower for Muse-Glimmer."""

    config_class = MuseGlimmerVisionConfig

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(**common)
        ln_kwargs = dict(epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.ln_pre = LayerNorm(config.hidden_size, **ln_kwargs)
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(MuseGlimmerVisionEncoderLayer(layer_idx=layer_idx, **common))
        self.ln_post = LayerNorm(config.hidden_size, **ln_kwargs)
        self.spatial_merge_size = 1
        self.patch_size = config.patch_size
        self.window_size = config.window_size
        self.merge_size = config.merge_size

    def rotary_tables(self, position_ids: np.ndarray) -> tuple[Array, Array]:
        """Build interleaved 2-D rotary tables for packed patches."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        rope = AxialVisionRotaryEmbedding(
            dim=head_dim,
            num_axes=2,
            theta=self.config.rope_theta,
            axis_freq_layout="shared",
            interleave_axes=False,
            dtype=self.dtype,
        )
        angles = rope.angles_from_positions(jnp.asarray(position_ids, dtype=jnp.int32), double=True)
        return jnp.cos(angles).astype(self.dtype), jnp.sin(angles).astype(self.dtype)

    def pixel_shuffle(self, hidden_states: Array, grid_thw: np.ndarray) -> Array:
        """Fold ``merge_size x merge_size`` spatial blocks into the channel axis."""
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        hidden_states = hidden_states[jnp.asarray(get_vision_pixel_shuffle_index(grid_thw, factor))]
        return jnp.transpose(hidden_states.reshape(-1, factor * factor, dim), (0, 2, 1)).reshape(
            -1, dim * factor * factor
        )

    def forward(self, pixel_values: Array, grid_thw: Array | np.ndarray) -> Array:
        """Encode packed image/video patches into merged vision tokens."""
        grid = np.asarray(jax.device_get(grid_thw), dtype=np.int64).reshape(-1, 3)
        cu_seqlens = get_vision_cu_seqlens(grid)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid, spatial_merge_size=self.spatial_merge_size, window_size=self.window_size, patch_size=self.patch_size
        )

        hidden_states = self.ln_pre(self.patch_embedder(pixel_values, grid))[jnp.asarray(window_index)]
        position_ids = get_vision_position_ids(grid, spatial_merge_size=self.spatial_merge_size)[:, ::-1] + 1
        position_embeddings = self.rotary_tables(position_ids[window_index])

        seq_length = hidden_states.shape[0]
        segment_ids_stack = jnp.stack(
            [cu_seqlens_to_segment_ids(cu_seqlens, seq_length), cu_seqlens_to_segment_ids(cu_window_seqlens, seq_length)]
        )
        bias_selector = jnp.asarray(
            [0 if lt == "full_attention" else 1 for lt in self.config.layer_types], dtype=jnp.int32
        )

        def _layer_loop(block, carry):
            hidden, layer_num = carry
            layer_mask_info = MaskInfo.from_segments(q_segment_ids=segment_ids_stack[bias_selector[layer_num]])
            with self._layer_stage_context(layer_num, layers=self.layers):
                hidden = block(
                    hidden, attention_bias=None, position_embeddings=position_embeddings, mask_info=layer_mask_info
                )
            return self._mark_layer_stage_boundary(hidden, layer_num, layers=self.layers), layer_num + 1

        hidden_states, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        hidden_states = self.ln_post(hidden_states[jnp.asarray(np.argsort(window_index))])
        return self.pixel_shuffle(hidden_states, grid)

    def get_encoder(self):
        return self

    def get_decoder(self):
        raise NotImplementedError("Vision model does not have a decoder.")

    def get_lm_head(self):
        raise NotImplementedError("Vision model does not have a language model head.")

    def get_embedding(self):
        return self.patch_embedder


class MuseGlimmerVisionAdapter(spx.Module):
    """Two-layer bias-free adapter between the vision tower and the projection."""

    def __init__(
        self,
        config: MuseGlimmerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        common = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.fc1 = ColumnParallelLinear(config.out_hidden_size, config.projector_hidden_size, **common)
        self.fc2 = RowParallelLinear(config.projector_hidden_size, config.projector_hidden_size, **common)
        self.act = ACT2FN[config.projector_hidden_act]

    def forward(self, hidden_states: Array) -> Array:
        return self.act(self.fc2(self.act(self.fc1(hidden_states))))


@register_module(TaskType.BASE_MODULE, config=MuseGlimmerConfig, model_type="muse_glimmer")
@register_module(TaskType.VISION_LM, config=MuseGlimmerConfig, model_type="muse_glimmer")
class MuseGlimmerModel(EasyDeLBaseModule):
    """Muse-Glimmer multimodal trunk: vision tower + adapter/projection + language model."""

    def __init__(
        self,
        config: MuseGlimmerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        common = dict(dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.vision_tower = MuseGlimmerVisionModel(config.vision_config, **common)
        self.language_model = MuseGlimmerTextModel(config.text_config, **common)
        self.vision_adapter = MuseGlimmerVisionAdapter(config, **common)
        self.vision_projection = ColumnParallelLinear(
            config.projector_hidden_size, config.text_config.hidden_size, use_bias=False, **common
        )

    def get_input_embeddings(self):
        return self.language_model.get_embedding()

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | np.ndarray) -> Array:
        """Encode packed image patches into normalized text-space embeddings."""
        features = self.vision_projection(
            self.vision_adapter(self.vision_tower(pixel_values=pixel_values, grid_thw=image_grid_thw))
        )
        return rms_norm(features, eps=self.config.text_config.rms_norm_eps, upcast=True)

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw: Array | np.ndarray) -> Array:
        """Encode packed video patches into normalized text-space embeddings."""
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        video_features: Array | None = None,
        **kwargs,
    ) -> Array:
        """Embed tokens and splice vision features into placeholder positions."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        image_token_id, video_token_id = self.config.image_token_id, self.config.video_token_id
        multimodal_mask = (input_ids == image_token_id) | (input_ids == video_token_id)
        inputs_embeds = self.language_model.embed_input_ids(jnp.where(multimodal_mask, 0, input_ids))
        for features, token_id in ((image_features, image_token_id), (video_features, video_token_id)):
            if features is not None:
                inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=features.reshape(-1, features.shape[-1]).astype(inputs_embeds.dtype),
                    placeholder_token_id=token_id,
                )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | None = None,
        pixel_values_videos: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> MuseGlimmerModelOutputWithPast:
        """Run the Muse-Glimmer multimodal trunk."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if (pixel_values is not None or pixel_values_videos is not None) and input_ids is None:
            raise ValueError("`input_ids` must be provided when pixel inputs are not None.")

        image_features = self.get_image_features(pixel_values, image_grid_thw) if pixel_values is not None else None
        video_features = (
            self.get_video_features(pixel_values_videos, video_grid_thw) if pixel_values_videos is not None else None
        )
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids, image_features=image_features, video_features=video_features
            )

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **lm_kwargs,
        )
        return MuseGlimmerModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if image_features is not None else video_features,
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        return self.language_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        **kwargs,
    ):
        del kwargs
        return self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        return self.language_model.update_inputs_for_generation(model_outputs, model_kwargs)

    def get_encoder(self):
        return self.vision_tower

    def get_decoder(self):
        return self.language_model

    def get_lm_head(self):
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self):
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=MuseGlimmerConfig, model_type="muse_glimmer")
class MuseGlimmerForConditionalGeneration(BaseVisionLanguageModule[MuseGlimmerModel, MuseGlimmerConfig]):  # type: ignore
    """Muse-Glimmer multimodal model with scaled, soft-capped LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "muse_glimmer"
    _config_class = MuseGlimmerConfig
    _auto_register = False
    _supports_video = True
    supports_flat_patch_inputs: tp.ClassVar[bool] = True
    _uses_mrope = False

    _vision_tower_name = "vision_tower"
    _projector_name = "vision_adapter"
    _language_model_name = "language_model"
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: MuseGlimmerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__(
            config=config,
            base_model_class=MuseGlimmerModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=config.image_token_id,
            video_token_index=config.video_token_id,
            spatial_merge_size=config.vision_config.merge_size,
            temporal_patch_size=config.vision_config.patch_temporal,
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            lm_head_bias=False,
        )

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | None = None, **kwargs) -> Array:
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw)

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw: Array | None = None, **kwargs) -> Array:
        del kwargs
        return self.base_model.get_video_features(pixel_values_videos, video_grid_thw)

    def compute_embedding(self, input_ids, *args, **kwargs):
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def _softcap(self, logits: Array) -> Array:
        text_config = self.config.get_text_config()
        logits = logits * jnp.asarray(text_config.output_multiplier, dtype=logits.dtype)
        return apply_logit_softcapping(logits, resolve_final_logit_softcapping(text_config))

    def get_lm_logit_postprocess(self) -> tp.Callable[[Array], Array] | None:
        """Return base clipping -> ``output_multiplier`` scaling -> tanh soft-capping."""
        text_config = self.config.get_text_config()
        output_multiplier = text_config.output_multiplier
        softcap = resolve_final_logit_softcapping(text_config)
        clip_fn = self.get_base_lm_logit_postprocess()
        if output_multiplier == 1.0 and softcap is None:
            return clip_fn

        def postprocess(logits: Array) -> Array:
            if clip_fn is not None:
                logits = clip_fn(logits)
            logits = logits * jnp.asarray(output_multiplier, dtype=logits.dtype)
            return apply_logit_softcapping(logits, softcap)

        return postprocess

    def compute_lm_logits(self, hidden_states: Array) -> Array:
        return self._softcap(super().compute_lm_logits(hidden_states))

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | None = None,
        pixel_values_videos: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Run the multimodal model and optional LM head."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs = self.base_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            **lm_kwargs,
        )
        hidden_states = apply_logical_sharding(
            outputs.last_hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return VLMCausalLMOutput(
            logits=self.compute_lm_logits(hidden_states) if apply_lm_head else None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        return self.base_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def get_vision_tower(self) -> spx.Module:
        return self.base_model.vision_tower

    def get_projector(self) -> spx.Module:
        return self.base_model.vision_adapter

    def get_language_model(self) -> spx.Module:
        return self.base_model.language_model


__all__: tp.Sequence[str] = (
    "MuseGlimmerForConditionalGeneration",
    "MuseGlimmerModel",
    "MuseGlimmerTextModel",
    "MuseGlimmerVisionModel",
)
