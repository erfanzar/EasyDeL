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

"""Qwen3OmniMoe multimodal MoE model (audio, vision, text, talker, and Code2Wav)."""

import typing

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule, EasyDeLLayerStackMixin
from easydel.infra.factory import TaskType, register_module
from easydel.infra.mixins.looping import LoopTransformerMixin
from easydel.infra.modeling_outputs import (
    BaseModelOutput,
    DecoderLayerOutput,
    EmbeddingInfo,
    ModelOutput,
    MoeCausalLMOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ACT2FN, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    Embed,
    GatedMoEExperts,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    ParallelLinear,
    RMSNorm,
    RowParallelLinear,
    dense_qkv_layout,
)
from easydel.layers.attention import FlexibleAttentionModule, block_diagonal_bias
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.attention._unified import resolve_dense_encoder_attn_mechanism, run_dense_encoder_attention
from easydel.layers.embeddings import create_sinusoidal_positions as create_sinusoidal_positions
from easydel.layers.mlp import GatedMLP, UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import apply_rope_split_half, compute_basic_inv_frequencies, cos_sin_from_inv_frequencies
from easydel.modules._base import BaseConditionalGenerationModule, BaseVisionLanguageModule
from easydel.modules._base.decoder_model import BaseDecoderModel
from easydel.modules._base.vision_module import (
    BaseDeepStackDecoderModel,
    BaseQwen3VisionTransformer,
    PackedVisionAttention,
    PackedVisionBlock,
    QKNormCausalAttention,
    VisionPatchMerger,
)

from .qwen3_omni_moe_configuration import (
    Qwen3OmniMoeAudioConfig,
    Qwen3OmniMoeAudioEncoderConfig,
    Qwen3OmniMoeCode2WavConfig,
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeTalkerCodePredictorConfig,
    Qwen3OmniMoeTalkerConfig,
    Qwen3OmniMoeTalkerTextConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeThinkerConfig,
    Qwen3OmniMoeVisionConfig,
    Qwen3OmniMoeVisionEncoderConfig,
)
from .rope_utils import build_omni_rope_positions, build_omni_rope_positions_traced


@auto_pytree
class Qwen3OmniMoeCausalLMOutputWithPast(ModelOutput):
    """Multimodal causal-LM outputs with optional audio, vision, and router features."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None
    audio_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None
    router_logits: tuple[Array] | None = None


class Qwen3OmniMoeAudioMLP(UngatedMLP):
    """Two-layer audio feed-forward network, also shared by audio encoder layers."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _use_bias = True
    _hidden_size_attr = "d_model"
    _intermediate_size_attr = "encoder_ffn_dim"
    _hidden_act_attr = "activation_function"
    _act_attr_name = "act"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)

    def __init__(
        self,
        config: Qwen3OmniMoeAudioConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the audio feed-forward projections."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.lecun_normal(),
        )


class Qwen3OmniMoeAudioAttention(spx.Module):
    """Bidirectional multi-head self-attention for the Qwen3OmniMoe audio encoder."""

    def __init__(
        self,
        config: Qwen3OmniMoeAudioConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize audio encoder Q/K/V/O projections and dense attention performer."""
        self.config = config
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.d_model // self.num_heads

        proj_kw = dict(use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.q_proj = ColumnParallelLinear(self.d_model, self.d_model, **proj_kw)
        self.k_proj = ColumnParallelLinear(self.d_model, self.d_model, **proj_kw)
        self.v_proj = ColumnParallelLinear(self.d_model, self.d_model, **proj_kw)
        self.out_proj = RowParallelLinear(self.d_model, self.d_model, **proj_kw)
        self.attention = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    def forward(self, hidden_states: Array, attention_mask: Array | MaskInfo | None = None) -> Array:
        """Apply bidirectional self-attention to audio features."""
        batch_size, seq_len, _ = hidden_states.shape
        pm = self.config.runtime_sharding_resolver
        q = apply_logical_sharding(
            self.q_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=pm,
        )
        k = apply_logical_sharding(
            self.k_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=pm,
        )
        v = apply_logical_sharding(
            self.v_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=pm,
        )

        if attention_mask is None:
            mask_info = None
        elif isinstance(attention_mask, MaskInfo):
            mask_info = attention_mask
        elif attention_mask.ndim == 2:
            seg_ids = jnp.where(jnp.asarray(attention_mask, dtype=jnp.bool_), jnp.int32(0), jnp.int32(-1))
            mask_info = MaskInfo.from_segments(q_segment_ids=seg_ids)
        else:
            mask_info = MaskInfo.from_attention_mask(attention_mask)

        attn_output = run_dense_encoder_attention(
            self.attention, query_states=q, key_states=k, value_states=v, mask_info=mask_info, causal=False
        ).attention_outputs
        attn_output = apply_logical_sharding(
            attn_output.reshape(batch_size, seq_len, -1),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        attn_output = apply_logical_sharding(
            self.out_proj(attn_output),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        return typing.cast(Array, attn_output)


class Qwen3OmniMoeAudioEncoderLayer(Qwen3OmniMoeAudioMLP):
    """Pre-norm audio transformer layer with ``fc1``/``fc2`` directly on the layer."""

    def __init__(
        self,
        config: Qwen3OmniMoeAudioConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize attention, layer norms, and direct FFN projections."""
        self.self_attn = Qwen3OmniMoeAudioAttention(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.self_attn_layer_norm = LayerNorm(
            config.d_model, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        super().__init__(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.final_layer_norm = LayerNorm(config.d_model, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(self, hidden_states: Array, attention_mask: Array | None = None) -> Array:
        """Apply pre-norm audio self-attention and FFN residuals."""
        hidden_states = hidden_states + self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask)
        hidden_states = hidden_states + super().forward(self.final_layer_norm(hidden_states))
        return hidden_states


class Qwen3OmniMoeAudioEncoder(EasyDeLBaseModule):
    """Mel-spectrogram audio encoder with 3x stride-2 Conv2d front-end and transformer stack."""

    def __init__(
        self,
        config: Qwen3OmniMoeAudioConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize conv front-end, transformer stack, and output projections."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.config = config
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer
        self.conv_chunksize = config.conv_chunksize
        self.max_source_positions = config.max_source_positions
        self.d_model = config.d_model

        conv_kw = dict(kernel_size=3, stride=2, padding=((1, 1), (1, 1)), dtype=dtype, rngs=rngs, precision=precision)
        self.conv2d1 = nn.Conv2d(in_channels=1, out_channels=config.downsample_hidden_size, **conv_kw)
        self.conv2d2 = nn.Conv2d(
            in_channels=config.downsample_hidden_size, out_channels=config.downsample_hidden_size, **conv_kw
        )
        self.conv2d3 = nn.Conv2d(
            in_channels=config.downsample_hidden_size, out_channels=config.downsample_hidden_size, **conv_kw
        )

        mel_after_conv = (((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        with self.assign_layer_stage(0, total_layers=config.encoder_layers):
            self.conv_out = ColumnParallelLinear(
                config.downsample_hidden_size * mel_after_conv,
                config.d_model,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

        self.layers = nn.ModuleList([])
        for i in range(config.encoder_layers):
            with self.assign_layer_stage(i, total_layers=config.encoder_layers):
                self.layers.append(
                    Qwen3OmniMoeAudioEncoderLayer(
                        config=config, layer_idx=i, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
                    )
                )

        with self.assign_layer_stage(config.encoder_layers - 1, total_layers=config.encoder_layers):
            self.ln_post = LayerNorm(config.d_model, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
            self.proj1 = ColumnParallelLinear(
                config.d_model,
                config.d_model,
                use_bias=True,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
            self.proj2 = RowParallelLinear(
                config.d_model,
                config.output_dim,
                use_bias=True,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        self.act = ACT2FN[config.activation_function]

    def forward(
        self,
        input_features: Float[Array, "batch mel_bins time"],
        feature_lens: Int[Array, "batch"] | None = None,
        attention_mask: Bool[Array, "batch time"] | None = None,
    ) -> BaseModelOutput:
        """Encode mel-spectrogram features into windowed audio representations."""
        batch_size, mel_bins, time = input_features.shape
        chunk_size = 2 * self.n_window
        if chunk_size <= 0 or self.conv_chunksize <= 0 or self.n_window_infer < chunk_size:
            raise ValueError("Audio windows and conv_chunksize must be positive; n_window_infer must cover a chunk.")
        if feature_lens is None:
            feature_lens = (
                jnp.sum(attention_mask, axis=-1, dtype=jnp.int32)
                if attention_mask is not None
                else jnp.full((batch_size,), time, dtype=jnp.int32)
            )
        feature_lens = jnp.clip(jnp.asarray(feature_lens, dtype=jnp.int32), 0, time)
        valid_frames = jnp.arange(time)[None, :] < feature_lens[:, None]
        if attention_mask is not None:
            valid_frames = valid_frames & attention_mask.astype(jnp.bool_)
        input_features = jnp.where(valid_frames[:, None, :], input_features, 0)

        num_chunks = (time + chunk_size - 1) // chunk_size
        conv_chunk_size = min(time, chunk_size)
        padded = jnp.pad(input_features, ((0, 0), (0, 0), (0, num_chunks * conv_chunk_size - time)))
        chunks = (
            padded.reshape(batch_size, mel_bins, num_chunks, conv_chunk_size)
            .transpose(0, 2, 3, 1)
            .reshape(batch_size * num_chunks, conv_chunk_size, mel_bins, 1)
        )
        conv_extent = jnp.minimum(jnp.max(feature_lens), conv_chunk_size)
        conv_outputs = []
        for start in range(0, chunks.shape[0], self.conv_chunksize):
            chunk = chunks[start : start + self.conv_chunksize].astype(self.dtype)
            extent = conv_extent
            for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
                chunk = jax.nn.gelu(conv(chunk), approximate=False)
                extent = (extent + 1) // 2
                inside_extent = jnp.arange(chunk.shape[1]) < extent
                chunk = jnp.where(inside_extent[None, :, None, None], chunk, 0)
            conv_outputs.append(chunk)
        hidden_states = jnp.concatenate(conv_outputs, axis=0)
        b, t, f, c = hidden_states.shape
        hidden_states = self.conv_out(hidden_states.transpose(0, 1, 3, 2).reshape(b, t, c * f))
        pos_emb = create_sinusoidal_positions(t, self.d_model).astype(hidden_states.dtype)
        hidden_states = (hidden_states + pos_emb[None, :, :]).reshape(batch_size, num_chunks * t, self.d_model)

        chunk_lengths = jnp.clip(feature_lens[:, None] - jnp.arange(num_chunks)[None, :] * chunk_size, 0, chunk_size)
        encoded_lengths = (chunk_lengths + 7) // 8
        valid_tokens = (jnp.arange(t)[None, None, :] < encoded_lengths[..., None]).reshape(batch_size, -1)
        window_size = t * (self.n_window_infer // chunk_size)
        window_ids = jnp.arange(num_chunks * t) // window_size
        attention_mask = (window_ids[:, None] == window_ids[None, :])[None, None, :, :] & valid_tokens[:, None, None, :]

        def _layer_loop(layer, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.layers):
                hs = layer(hs, attention_mask)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.layers), idx + 1

        hidden_states, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("audio"),
        )
        hidden_states = self.proj2(self.act(self.proj1(self.ln_post(hidden_states))))
        return BaseModelOutput(last_hidden_state=jnp.where(valid_tokens[..., None], hidden_states, 0))

    def get_encoder(self):
        """Return the audio encoder itself."""
        return self

    def get_decoder(self):
        """Raise NotImplementedError — audio encoder has no decoder."""
        raise NotImplementedError("Audio encoder does not have a decoder.")

    def get_lm_head(self):
        """Raise NotImplementedError — audio encoder has no LM head."""
        raise NotImplementedError("Audio encoder does not have a language model head.")

    def get_embedding(self):
        """Return the front-end mel-spectrogram convolution."""
        return self.conv2d1


def _encode_audio_for_merging(audio_tower, input_features, feature_lens=None, feature_attention_mask=None):
    """Encode audio and compact valid tokens before text-placeholder merging."""
    if feature_lens is None:
        feature_lens = (
            jnp.sum(feature_attention_mask, axis=-1, dtype=jnp.int32)
            if feature_attention_mask is not None
            else jnp.full((input_features.shape[0],), input_features.shape[-1], dtype=jnp.int32)
        )
    features = audio_tower(
        input_features, feature_lens=feature_lens, attention_mask=feature_attention_mask
    ).last_hidden_state
    chunk_size = 2 * audio_tower.n_window
    lengths = jnp.clip(jnp.asarray(feature_lens), 0, input_features.shape[-1])
    output_lengths = (lengths // chunk_size) * ((chunk_size + 7) // 8) + (lengths % chunk_size + 7) // 8
    valid = jnp.arange(features.shape[1])[None, :] < output_lengths[:, None]
    flat_features = features.reshape(-1, features.shape[-1])
    indices = jnp.nonzero(valid.reshape(-1), size=flat_features.shape[0], fill_value=0)[0]
    return flat_features[indices], jnp.sum(output_lengths, dtype=jnp.int32)


def create_attention_mask(cu_seqlens: Array, seq_length: int, dtype: jnp.dtype) -> Array:
    """Build a block-diagonal additive attention mask from a ``cu_seqlens`` vector."""
    return block_diagonal_bias(jnp.asarray(cu_seqlens, dtype=jnp.int32), seq_length, dtype)


class Qwen3OmniMoeVisionPatchMerger(VisionPatchMerger):
    """Spatial patch merger for Qwen3OmniMoe vision encoder (``ln_q``, ``mlp_linear_1/2``)."""

    _norm_attr = "ln_q"
    _fc1_attr = "mlp_linear_1"
    _fc2_attr = "mlp_linear_2"


class Qwen3OmniMoeVisionMLP(UngatedMLP):
    """Two-layer vision feed-forward network (``linear_fc1`` / ``linear_fc2``)."""

    _up_proj_name = "linear_fc1"
    _down_proj_name = "linear_fc2"
    _use_bias = True
    _act_attr_name = "act"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)

    def __init__(
        self,
        config: Qwen3OmniMoeVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize vision encoder MLP."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.lecun_normal(),
        )


class Qwen3OmniMoeVisionAttention(PackedVisionAttention):
    """Packed 2D-RoPE self-attention for Qwen3OmniMoe vision encoder."""

    _attention_attr = "attention"


class Qwen3OmniMoeVisionBlock(PackedVisionBlock):
    """Pre-norm vision transformer block for Qwen3OmniMoe."""

    _attn_class = Qwen3OmniMoeVisionAttention
    _mlp_class = Qwen3OmniMoeVisionMLP


class Qwen3OmniMoeVisionEncoder(BaseQwen3VisionTransformer):
    """Vision encoder for Qwen3OmniMoe with DeepStack patch mergers (``merger_list``)."""

    config_class = Qwen3OmniMoeVisionConfig
    _block_class = Qwen3OmniMoeVisionBlock
    _merger_class = Qwen3OmniMoeVisionPatchMerger
    _deepstack_merger_list_attr = "merger_list"
    _cast_pos_embed_to_hidden_dtype = True


class Qwen3OmniMoeTextMLP(GatedMLP):
    """Dense SwiGLU MLP for non-MoE layers in Qwen3OmniMoe decoders."""

    def __init__(
        self,
        config: Qwen3OmniMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        intermediate_size: int | None = None,
        kernel_init=None,
    ):
        """Initialize gated MLP with optional shared-expert width and initializer overrides."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=intermediate_size,
            kernel_init=kernel_init,
        )


class Qwen3OmniMoeMLPStack(GatedMoEExperts):
    """Stacked MoE SwiGLU expert MLP module using ParallelMoELinear layers."""

    def __init__(
        self,
        config: Qwen3OmniMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize stacked expert MLP weights."""
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class Qwen3OmniMoeTextSparseBlock(BaseMoeModule):
    """Sparse MoE block for the Qwen3OmniMoe Thinker text decoder."""

    def __init__(
        self,
        config: Qwen3OmniMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize top-k router gate and stacked expert bank."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K if config.norm_topk_prob else MoeRoutingStrategy.TOP_K_NDIV,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.config = config
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.experts = Qwen3OmniMoeMLPStack(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Route tokens through experts and return ``(output, router_logits)``."""
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Qwen3OmniMoeTextAttention(QKNormCausalAttention):
    """Causal self-attention with Q/K normalization, max-window sliding, and fractional video mRoPE."""

    _sliding_window_mode = "none"

    def __init__(
        self,
        config: Qwen3OmniMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Thinker text attention with layer-index sliding window."""
        sliding_window = (
            config.sliding_window
            if config.use_sliding_window and config.sliding_window is not None and layer_idx >= config.max_window_layers
            else None
        )
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.sliding_window = sliding_window

    def _apply_rotary(self, query_states, key_states, position_ids, frequencies=None):
        """Keep fractional video timestamps on the direct mRoPE frequency path."""
        if jnp.issubdtype(position_ids.dtype, jnp.floating):
            frequencies = None
        return super()._apply_rotary(query_states, key_states, position_ids, frequencies)


class Qwen3OmniMoeTextDecoderLayer(TransformerDecoderLayer):
    """Single MoE-or-dense decoder layer for the Qwen3OmniMoe Thinker text model."""

    _attn_class = Qwen3OmniMoeTextAttention
    _apply_output_sharding = False
    _checkpoint_layer_output = True

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        self.is_moe = (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        mlp_cls = Qwen3OmniMoeTextSparseBlock if self.is_moe else Qwen3OmniMoeTextMLP
        return mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return bool(self.config.use_scan_mlp and not self.is_moe)

    def _filter_router_logits_by_flag(self) -> bool:
        return True


class Qwen3OmniMoeTalkerResizeMLP(spx.Module):
    """Two-layer MLP projecting Thinker hidden states into Talker hidden dimension."""

    def __init__(
        self,
        config: Qwen3OmniMoeTalkerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Thinker-to-Talker resize projection."""
        self.config = config
        text_config = config.text_config
        proj_kw = dict(use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.linear_fc1 = ColumnParallelLinear(config.thinker_hidden_size, text_config.intermediate_size, **proj_kw)
        self.linear_fc2 = ColumnParallelLinear(text_config.intermediate_size, text_config.hidden_size, **proj_kw)
        self.act_fn = ACT2FN[text_config.hidden_act]

    def forward(self, hidden_states: Array) -> Array:
        """Project Thinker hidden states to Talker hidden dimension."""
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_states)))


class Qwen3OmniMoeTalkerTextMLP(Qwen3OmniMoeTextMLP):
    """Dense SwiGLU MLP for the Talker text model and its shared expert."""

    def __init__(
        self,
        config: Qwen3OmniMoeTalkerTextConfig,
        intermediate_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Talker text MLP with optional intermediate size override."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=intermediate_size,
        )


class Qwen3OmniMoeTalkerMLPStack(Qwen3OmniMoeMLPStack):
    """Talker experts sharing the Thinker expert implementation and checkpoint layout."""


class Qwen3OmniMoeTalkerTextSparseMoeBlock(BaseMoeModule):
    """Sparse MoE block with a sigmoid-gated shared expert for Talker."""

    def __init__(
        self,
        config: Qwen3OmniMoeTalkerTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Talker MoE router, routed experts, shared expert, and shared gate."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K if config.norm_topk_prob else MoeRoutingStrategy.TOP_K_NDIV,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.config = config
        init = jax.nn.initializers.normal(config.initializer_range)
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=init,
        )
        self.experts = Qwen3OmniMoeTalkerMLPStack(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.shared_expert = Qwen3OmniMoeTalkerTextMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.shared_expert_gate = ColumnParallelLinear(
            config.hidden_size,
            1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=init,
        )

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Route tokens through routed experts plus the gated shared expert."""
        output, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            shared_expert=self.gated_shared_expert_call(self.shared_expert, self.shared_expert_gate),
        )
        return checkpoint_name(output, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Qwen3OmniMoeTalkerTextAttention(QKNormCausalAttention):
    """Causal self-attention with Q/K norm and sliding window for Talker text model."""

    _sliding_window_mode = "config"


class Qwen3OmniMoeTalkerTextDecoderLayer(TransformerDecoderLayer):
    """Decoder layer for Talker text model with shared-expert MoE."""

    _attn_class = Qwen3OmniMoeTalkerTextAttention
    _apply_output_sharding = False
    _checkpoint_layer_output = True

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        self.is_moe = (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        mlp_cls = Qwen3OmniMoeTalkerTextSparseMoeBlock if self.is_moe else Qwen3OmniMoeTalkerTextMLP
        return mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return bool(self.config.use_scan_mlp and not self.is_moe)

    def _filter_router_logits_by_flag(self) -> bool:
        return True


class Qwen3OmniMoeTalkerCodePredictorMLP(Qwen3OmniMoeTextMLP):
    """Code-predictor SwiGLU block sharing the text MLP implementation and checkpoint layout."""


class Qwen3OmniMoeTalkerCodePredictorAttention(QKNormCausalAttention):
    """Causal self-attention with Q/K norm and sliding window for Talker code predictor."""

    _sliding_window_mode = "config"


class Qwen3OmniMoeTalkerCodePredictorDecoderLayer(TransformerDecoderLayer):
    """Dense pre-norm decoder layer for the Talker code-predictor stack."""

    _attn_class = Qwen3OmniMoeTalkerCodePredictorAttention
    _mlp_class = Qwen3OmniMoeTalkerCodePredictorMLP
    _apply_output_sharding = False
    _checkpoint_layer_output = True


class Qwen3OmniMoeTalkerCodePredictorModel(BaseDecoderModel):
    """Talker code-predictor transformer backbone for acoustic residual quantizer tokens."""

    _layer_class = Qwen3OmniMoeTalkerCodePredictorDecoderLayer
    _embed_attr = "codec_embedding"
    _apply_input_sharding = False
    _checkpoint_model_output = False
    _validate_sequence_length = False

    def _build_embedding(self, config, dtype, param_dtype, rngs):
        return nn.ModuleList(
            [
                Embed(
                    config.vocab_size,
                    config.hidden_size,
                    embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(config.num_code_groups - 1)
            ]
        )

    def forward(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> BaseModelOutput:
        """Forward pass through the code predictor transformer."""
        return typing.cast(
            BaseModelOutput,
            self._run_decoder(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                mask_info=mask_info,
                position_ids=position_ids,
                mode=mode,
                past_key_values=past_key_values,
                cache_metadata=cache_metadata,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            ),
        )

    def get_lm_head(self):
        """Raise NotImplementedError — per-group heads live on the conditional generation wrapper."""
        raise NotImplementedError("Use Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration for LM head.")

    def get_embedding(self):
        """Return the first codec quantizer's embedding table, or ``None`` if empty."""
        return self.codec_embedding[0] if self.codec_embedding else None


class Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration(
    BaseConditionalGenerationModule[Qwen3OmniMoeTalkerCodePredictorModel, Qwen3OmniMoeTalkerCodePredictorConfig]  # type: ignore
):
    """Talker code-predictor wrapper attaching ``num_code_groups - 1`` per-quantizer LM heads."""

    def __init__(
        self,
        config: Qwen3OmniMoeTalkerCodePredictorConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize code-predictor backbone and per-quantizer LM heads."""
        super().__init__(
            config=config,
            base_model_class=Qwen3OmniMoeTalkerCodePredictorModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            create_lm_head=False,
            lm_head_name="lm_head",
        )
        self.lm_head = nn.ModuleList(
            [
                ColumnParallelLinear(
                    config.hidden_size,
                    config.vocab_size,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                    kernel_init=jax.nn.initializers.normal(config.initializer_range),
                )
                for _ in range(config.num_code_groups - 1)
            ]
        )

    def forward(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> MoeCausalLMOutput:
        """Run the code predictor and stack per-group logits ``[batch, seq_len, num_groups, vocab]``."""
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        logits = jnp.stack([head(outputs.last_hidden_state) for head in self.lm_head], axis=2)
        return MoeCausalLMOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=outputs.last_hidden_state,
        )

    def get_encoder(self):
        """Raise NotImplementedError — decoder-only model."""
        raise NotImplementedError("This is a decoder-only model.")

    def get_decoder(self):
        """Return the wrapped code-predictor decoder."""
        return self.model.get_decoder()

    def get_lm_head(self):
        """Return the per-quantizer LM head list."""
        return self.lm_head

    def get_embedding(self):
        """Return the canonical codec embedding from the wrapped model."""
        return self.model.get_embedding()


class Qwen3OmniMoeTalkerModel(BaseDecoderModel):
    """Talker decoder backbone consuming codec token embeddings through shared-expert MoE layers."""

    _layer_class = Qwen3OmniMoeTalkerTextDecoderLayer
    _embed_attr = "codec_embedding"
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _validate_sequence_length = False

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
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        output_router_logits: bool = False,
    ) -> VLMCausalLMOutput:
        """Embed codec tokens (if needed) and run the Talker MoE decoder stack."""
        out = self._run_decoder(
            input_ids=None if inputs_embeds is not None else input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        return VLMCausalLMOutput(
            last_hidden_state=out.last_hidden_state,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            past_key_values=out.past_key_values,
            router_logits=getattr(out, "router_logits", None),
        )


class Qwen3OmniMoeTalkerForConditionalGeneration(
    BaseConditionalGenerationModule[Qwen3OmniMoeTalkerModel, Qwen3OmniMoeTalkerConfig]  # type: ignore
):
    """Full Talker generator combining Talker text model, code predictor, and codec head."""

    def __init__(
        self,
        config: Qwen3OmniMoeTalkerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Talker backbone, code predictor, resize projections, and codec head."""
        talker_model = Qwen3OmniMoeTalkerModel(
            config=config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=talker_model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            create_lm_head=False,
            lm_head_name="codec_head",
        )
        self.code_predictor = Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration(
            config=config.code_predictor_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.text_projection = Qwen3OmniMoeTalkerResizeMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.hidden_projection = Qwen3OmniMoeTalkerResizeMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.codec_head = ColumnParallelLinear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        thinker_hidden_states: Float[Array, "batch seq_len thinker_hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        output_router_logits: bool = False,
        apply_codec_head: bool = True,
        thinker_inputs_embeds: Float[Array, "batch seq_len thinker_hidden_dim"] | None = None,
        thinker_multimodal_mask: Bool[Array, "batch seq_len"] | None = None,
    ) -> MoeCausalLMOutput:
        """Project Thinker states (if supplied), run Talker backbone, and optionally apply ``codec_head``."""
        if inputs_embeds is None:
            if thinker_hidden_states is not None:
                inputs_embeds = self.hidden_projection(thinker_hidden_states)
            if thinker_inputs_embeds is not None:
                text_embeds = self.text_projection(thinker_inputs_embeds)
                if inputs_embeds is not None:
                    if thinker_multimodal_mask is None:
                        raise ValueError("thinker_multimodal_mask is required when both Thinker inputs are supplied.")
                    inputs_embeds = jnp.where(thinker_multimodal_mask[..., None], inputs_embeds, text_embeds)
                else:
                    inputs_embeds = text_embeds

        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        logits = self.codec_head(outputs.last_hidden_state) if apply_codec_head else None
        return MoeCausalLMOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=outputs.last_hidden_state,
            router_logits=outputs.router_logits,
        )

    def get_encoder(self):
        """Raise NotImplementedError — decoder-only model."""
        raise NotImplementedError("This is a decoder-only model.")

    def get_decoder(self):
        """Return the wrapped Talker text decoder."""
        return self.model.get_decoder()

    def get_lm_head(self):
        """Return the first-group acoustic codec head."""
        return self.codec_head

    def get_embedding(self):
        """Return the codec token embedding from the wrapped Talker."""
        return self.model.get_embedding()


class Qwen3OmniMoeCode2WavLayerScale(spx.Module):
    """Learnable per-channel LayerScale factor applied to Code2Wav residual branches."""

    def __init__(
        self,
        dim: int,
        init_value: float = 1e-4,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize learnable per-channel scale vector."""
        self.weight = spx.Parameter(jnp.full((dim,), init_value, dtype=param_dtype))
        self.dtype = dtype

    def forward(self, x: Array) -> Array:
        """Scale ``x`` element-wise by ``self.weight``."""
        return x * self.weight.value.astype(self.dtype)


class Qwen3OmniMoeCode2WavMLP(Qwen3OmniMoeTextMLP):
    """SwiGLU feed-forward block for Code2Wav (retaining default ``lecun_normal`` init)."""

    def __init__(
        self,
        config: Qwen3OmniMoeCode2WavConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Code2Wav SwiGLU MLP."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.lecun_normal(),
        )


def _code2wav_position_embeddings(config, hidden_states, position_ids=None):
    """Build full-width split-half RoPE tables for the Code2Wav sequence."""
    if position_ids is None:
        position_ids = jnp.broadcast_to(jnp.arange(hidden_states.shape[1]), hidden_states.shape[:2])
    inv_freq = compute_basic_inv_frequencies(config.rope_theta, config.head_dim)
    cos, sin = cos_sin_from_inv_frequencies(inv_freq, position_ids, jnp.float32)
    return jnp.concatenate((cos, cos), axis=-1), jnp.concatenate((sin, sin), axis=-1)


class Qwen3OmniMoeCode2WavAttention(spx.Module):
    """Causal sliding-window self-attention for the Code2Wav pre-transformer."""

    def __init__(
        self,
        config: Qwen3OmniMoeCode2WavConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize fused QKV/O projections and sliding-window attention."""
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.sliding_window = config.sliding_window

        qkv_layout = dense_qkv_layout(
            config.num_attention_heads * config.head_dim, config.num_key_value_heads * config.head_dim
        )
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layout=qkv_layout,
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.attention = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Expose HF split-QKV checkpoint conversion on the projection owner."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    def forward(
        self,
        hidden_states: Array,
        attention_mask: Array | MaskInfo | None = None,
        position_ids: Array | None = None,
        position_embeddings: tuple[Array, Array] | None = None,
    ) -> Array:
        """Apply sliding-window causal attention with split-half RoPE."""
        batch_size, seq_len, _ = hidden_states.shape
        pm = self.config.runtime_sharding_resolver
        q, k, v = self.qkv_proj.split(self.qkv_proj(hidden_states), config=self.config)
        q = apply_logical_sharding(
            q.reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=pm,
        )
        k = apply_logical_sharding(
            k.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=pm,
        )
        v = apply_logical_sharding(
            v.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim),
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=pm,
        )

        cos, sin = (
            _code2wav_position_embeddings(self.config, hidden_states, position_ids)
            if position_embeddings is None
            else position_embeddings
        )
        q = apply_rope_split_half(q, cos, sin)
        k = apply_rope_split_half(k, cos, sin)

        if attention_mask is None:
            mask_info = None
        elif isinstance(attention_mask, MaskInfo):
            mask_info = attention_mask
        elif attention_mask.ndim == 2:
            mask_2d = jnp.asarray(attention_mask, dtype=jnp.bool_)
            mask_info = MaskInfo.from_segments(
                q_segment_ids=jnp.zeros((batch_size, seq_len), dtype=jnp.int32),
                kv_segment_ids=jnp.where(mask_2d, jnp.int32(0), jnp.int32(-1)),
            )
        else:
            mask_info = MaskInfo.from_attention_mask(attention_mask)

        attn_output = run_dense_encoder_attention(
            self.attention,
            query_states=q,
            key_states=k,
            value_states=v,
            mask_info=mask_info,
            causal=True,
            sliding_window=self.sliding_window,
        ).attention_outputs
        attn_output = apply_logical_sharding(
            attn_output.reshape(batch_size, seq_len, -1),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=pm,
        )
        return typing.cast(
            Array,
            apply_logical_sharding(
                self.o_proj(attn_output), dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
            ),
        )


class Qwen3OmniMoeCode2WavTransformerLayer(spx.Module):
    """Pre-norm Code2Wav transformer block with LayerScale on both residual branches."""

    def __init__(
        self,
        config: Qwen3OmniMoeCode2WavConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize norms, sliding-window attention, MLP, and LayerScale weights."""
        self.config = config
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.self_attn = Qwen3OmniMoeCode2WavAttention(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.self_attn_layer_scale = Qwen3OmniMoeCode2WavLayerScale(
            config.hidden_size,
            init_value=config.layer_scale_initial_scale,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.mlp = Qwen3OmniMoeCode2WavMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.mlp_layer_scale = Qwen3OmniMoeCode2WavLayerScale(
            config.hidden_size,
            init_value=config.layer_scale_initial_scale,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Array,
        attention_mask: Array | None = None,
        position_ids: Array | None = None,
        position_embeddings: tuple[Array, Array] | None = None,
    ) -> Array:
        """Apply LayerScale-weighted pre-norm attention and MLP residuals."""
        attn_out = self.self_attn(self.input_layernorm(hidden_states), attention_mask, position_ids, position_embeddings)
        hidden_states = hidden_states + self.self_attn_layer_scale(attn_out)
        mlp_in = self.post_attention_layernorm(hidden_states)
        mlp_out = (
            blockwise_ffn(self.mlp, mlp_in, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(mlp_in)
        )
        return hidden_states + self.mlp_layer_scale(mlp_out)


class Qwen3OmniMoeCode2WavTransformerModel(EasyDeLLayerStackMixin, spx.Module):
    """Stacked Code2Wav pre-transformer trunk with final RMSNorm."""

    def __init__(
        self,
        config: Qwen3OmniMoeCode2WavConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Code2Wav layers and final RMSNorm."""
        self.config = config
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    Qwen3OmniMoeCode2WavTransformerLayer(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        with self.assign_layer_stage(max(0, config.num_hidden_layers - 1), total_layers=config.num_hidden_layers):
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )

    def forward(
        self, inputs_embeds: Array, attention_mask: Array | None = None, position_ids: Array | None = None
    ) -> BaseModelOutput:
        """Scan through Code2Wav transformer layers and apply final norm."""
        position_embeddings = _code2wav_position_embeddings(self.config, inputs_embeds, position_ids)

        def _layer_loop(layer, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.layers):
                hs = layer(hs, attention_mask, position_ids, position_embeddings)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.layers), idx + 1

        hidden_states, _ = self.layers.scan(
            _layer_loop,
            (inputs_embeds, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("text"),
        )
        return BaseModelOutput(last_hidden_state=self.norm(hidden_states))


class Qwen3OmniMoeCode2Wav(EasyDeLBaseModule):
    """Code2Wav vocoder pre-transformer converting multi-quantizer codec tokens into audio features."""

    def __init__(
        self,
        config: Qwen3OmniMoeCode2WavConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize shared offset codec embedding and pre-transformer."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.code_embedding = Embed(
            config.codebook_size * config.num_quantizers,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.code_offset = jnp.arange(config.num_quantizers).reshape(1, -1, 1) * config.codebook_size
        self.pre_transformer = Qwen3OmniMoeCode2WavTransformerModel(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        codec_tokens: Int[Array, "batch num_quantizers seq_len"],
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ) -> BaseModelOutput:
        """Embed offset codec tokens, average over quantizers, and run ``pre_transformer``."""
        hidden_states = self.code_embedding((codec_tokens + self.code_offset).astype("i4")).mean(axis=1)
        return typing.cast(BaseModelOutput, self.pre_transformer(hidden_states, attention_mask))

    def get_encoder(self):
        """Raise NotImplementedError — decoder-only vocoder."""
        raise NotImplementedError("Code2Wav is a decoder-only model.")

    def get_decoder(self):
        """Return ``self``."""
        return self

    def get_lm_head(self):
        """Raise NotImplementedError — Code2Wav uses upsampling, not an LM head."""
        raise NotImplementedError("Code2Wav uses upsampling blocks, not an LM head.")

    def get_embedding(self):
        """Return the shared codec embedding table."""
        return self.code_embedding


merge_multimodal_embeddings = BaseVisionLanguageModule.merge_multimodal_embeddings


def _visual_deepstack_embeddings(
    visual: Qwen3OmniMoeVisionEncoder,
    input_ids: Array,
    pixel_values: Array | None,
    image_grid_thw: Array | None,
    image_max_grid_size: int | None,
    pixel_values_videos: Array | None,
    video_grid_thw: Array | None,
    video_max_grid_size: int | None,
    image_token_id: int,
    video_token_id: int,
    image_embeds: Array | None = None,
    video_embeds: Array | None = None,
    image_deepstack: list[Array] | None = None,
    video_deepstack: list[Array] | None = None,
) -> tuple[Array | None, Array | None, Array | None, list[Array] | None]:
    """Collect raw/cached visual features and align every intermediate DeepStack residual."""
    image_mask = input_ids == image_token_id if image_embeds is not None else None
    video_mask = input_ids == video_token_id if video_embeds is not None else None
    if pixel_values is not None:
        if image_grid_thw is None:
            raise ValueError("`image_grid_thw` must be provided when `pixel_values` is not None.")
        if image_max_grid_size is None:
            image_max_grid_size = int(jnp.max(image_grid_thw[:, 1:]).item())
        image_embeds, image_deepstack = visual(pixel_values, image_grid_thw, image_max_grid_size)
        image_mask = input_ids == image_token_id
    if pixel_values_videos is not None:
        if video_grid_thw is None:
            raise ValueError("`video_grid_thw` must be provided when `pixel_values_videos` is not None.")
        if video_max_grid_size is None:
            video_max_grid_size = int(jnp.max(video_grid_thw[:, 1:]).item())
        video_embeds, video_deepstack = visual(pixel_values_videos, video_grid_thw, video_max_grid_size)
        video_mask = input_ids == video_token_id

    image_deepstack = [] if image_deepstack is None else image_deepstack
    video_deepstack = [] if video_deepstack is None else video_deepstack
    for features, residuals in ((image_embeds, image_deepstack), (video_embeds, video_deepstack)):
        if residuals and (features is None or any(layer.shape != features.shape for layer in residuals)):
            raise ValueError("Cached DeepStack residuals require matching visual embedding shapes.")
    if image_mask is not None and video_mask is not None:
        visual_mask = image_mask | video_mask
        num_visual = image_embeds.shape[0] + video_embeds.shape[0]
        visual_indices = jnp.nonzero(visual_mask.reshape(-1), size=num_visual, fill_value=0)[0]
        image_slots = image_mask.reshape(-1)[visual_indices]
        video_slots = video_mask.reshape(-1)[visual_indices]
        deepstack = []
        for image_layer, video_layer in zip(image_deepstack, video_deepstack, strict=True):
            image_idx = jnp.where(image_slots, jnp.cumsum(image_slots) - 1, 0)
            video_idx = jnp.where(video_slots, jnp.cumsum(video_slots) - 1, 0)
            merged = jnp.where(image_slots[:, None], image_layer[image_idx], 0)
            deepstack.append(jnp.where(video_slots[:, None], video_layer[video_idx], merged))
        return image_embeds, video_embeds, visual_mask, deepstack
    if image_mask is not None:
        return image_embeds, None, image_mask, image_deepstack
    if video_mask is not None:
        return None, video_embeds, video_mask, video_deepstack
    return None, None, None, None


def _inject_visual_deepstack(hidden_states: Array, visual_mask: Array, visual_embeds: Array) -> Array:
    """Add compact or token-aligned serving residuals at visual positions."""
    flattened = hidden_states.reshape(-1, hidden_states.shape[-1])
    mask = visual_mask.reshape(-1)
    residuals = visual_embeds.reshape(-1, visual_embeds.shape[-1])
    if residuals.shape[0] == flattened.shape[0]:
        aligned = residuals
    else:
        aligned = residuals[jnp.where(mask, jnp.cumsum(mask) - 1, 0)]
    return jnp.where(mask[:, None], flattened + aligned.astype(flattened.dtype), flattened).reshape(hidden_states.shape)


def _merge_omni_embeddings(
    *,
    text_embed_fn,
    audio_tower,
    visual,
    hidden_size: int,
    audio_token_id: int,
    image_token_id: int,
    video_token_id: int,
    input_ids,
    inputs_embeds=None,
    input_features=None,
    feature_lens=None,
    feature_attention_mask=None,
    audio_embeds=None,
    pixel_values=None,
    image_grid_thw=None,
    image_max_grid_size=None,
    image_embeds=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    video_max_grid_size=None,
    video_embeds=None,
) -> Array:
    """Compute text embeddings and scatter audio, image, and video embeddings into placeholders."""
    if inputs_embeds is None:
        inputs_embeds = checkpoint_name(text_embed_fn(input_ids), "embeddings")
    if input_ids is None and any(
        x is not None
        for x in (input_features, audio_embeds, pixel_values, image_embeds, pixel_values_videos, video_embeds)
    ):
        raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")

    audio_valid_length = None
    if audio_embeds is None and input_features is not None:
        audio_embeds, audio_valid_length = _encode_audio_for_merging(
            audio_tower, input_features, feature_lens, feature_attention_mask
        )
    if audio_embeds is not None:
        if audio_embeds.ndim == 3:
            audio_embeds = audio_embeds.reshape(-1, hidden_size)
        inputs_embeds = merge_multimodal_embeddings(
            input_ids,
            inputs_embeds,
            audio_embeds.astype(inputs_embeds.dtype),
            audio_token_id,
            multimodal_embeddings_valid_length=audio_valid_length,
        )

    for raw_pixels, grid_thw, max_grid, embeds, token_id, grid_name in (
        (pixel_values, image_grid_thw, image_max_grid_size, image_embeds, image_token_id, "image_grid_thw"),
        (pixel_values_videos, video_grid_thw, video_max_grid_size, video_embeds, video_token_id, "video_grid_thw"),
    ):
        if embeds is None and raw_pixels is not None:
            if grid_thw is None:
                raise ValueError(f"`{grid_name}` must be provided when pixel values are not None.")
            if max_grid is None:
                max_grid = int(jnp.max(grid_thw[:, 1:]).item())
            embeds, _ = visual(raw_pixels, grid_thw, max_grid)
        if embeds is not None:
            if embeds.ndim > 2:
                embeds = embeds.reshape(-1, embeds.shape[-1])
            inputs_embeds = merge_multimodal_embeddings(
                input_ids, inputs_embeds, embeds.astype(inputs_embeds.dtype), token_id
            )
    return inputs_embeds  # pyright: ignore[reportReturnType]


class Qwen3OmniMoeThinkerTextModel(BaseDeepStackDecoderModel):
    """Text MoE decoder backbone for Qwen3OmniMoe Thinker with DeepStack injection."""

    _layer_class = Qwen3OmniMoeTextDecoderLayer
    _output_router_logits_supported = True
    _broadcast_3d_position_ids = False
    _use_qk_rope_head_dim = False
    _apply_input_sharding = False
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _validate_sequence_length = False

    def _deepstack_process(self, hidden_states: Array, visual_pos_masks: Array, visual_embeds: Array) -> Array:
        return _inject_visual_deepstack(hidden_states, visual_pos_masks, visual_embeds)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        visual_pos_masks: Array | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
    ) -> VLMCausalLMOutput:
        """Run the Thinker MoE text decoder with optional DeepStack visual injection."""
        if deepstack_visual_embeds is not None and visual_pos_masks is None:
            raise ValueError("`visual_pos_masks` must be provided when `deepstack_visual_embeds` is not None.")
        out = self._run_deepstack_decoder(
            input_ids=None if inputs_embeds is not None else input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        return VLMCausalLMOutput(
            last_hidden_state=out.last_hidden_state,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            router_logits=getattr(out, "router_logits", None),
            past_key_values=out.past_key_values,
        )

    def get_input_embeddings(self):
        """Return the text token embedding table."""
        return self.embed_tokens

    def set_input_embeddings(self, value):
        """Replace the text token embedding table."""
        self.embed_tokens = value


class _TextConfigLoopProxy:
    """Bind :class:`LoopTransformerMixin` helpers to ``owner.config.text_config`` without mutating ``owner``."""

    def __init__(self, owner: "Qwen3OmniMoeModel"):
        self._owner = owner
        self.config = owner.config.text_config

    def __getattr__(self, name: str):
        return getattr(self._owner, name)


@register_module(TaskType.BASE_MODULE, config=Qwen3OmniMoeThinkerConfig, model_type="qwen3_omni_moe")
class Qwen3OmniMoeModel(EasyDeLBaseModule):
    """Backward-compatible base Qwen3OmniMoe Thinker combining audio, vision, and text decoder."""

    def __init__(
        self,
        config: Qwen3OmniMoeThinkerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize audio encoder, vision encoder, text embeddings, layers, and final norm."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.audio = Qwen3OmniMoeAudioEncoder(
            config=config.audio_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.visual = Qwen3OmniMoeVisionEncoder(
            config=config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        text_config = config.text_config
        with self.assign_layer_stage(0, total_layers=text_config.num_hidden_layers):
            self.embed_tokens = Embed(
                text_config.vocab_size,
                text_config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=text_config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        remat_layer_block = auto_remat(
            Qwen3OmniMoeTextDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for layer_idx in range(text_config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=text_config.num_hidden_layers):
                self.layers.append(
                    remat_layer_block(
                        config=text_config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        loop_proxy = _TextConfigLoopProxy(self)
        LoopTransformerMixin._init_loop_modules(loop_proxy, rngs=rngs)
        self.loop_gates = loop_proxy.loop_gates
        self.loop_iter_embeddings = loop_proxy.loop_iter_embeddings
        with self.assign_layer_stage(
            max(0, text_config.num_hidden_layers - 1), total_layers=text_config.num_hidden_layers
        ):
            self.norm = RMSNorm(
                text_config.hidden_size, eps=text_config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        input_features: Float[Array, "batch mel_bins time"] | None = None,
        feature_lens: Int[Array, "batch"] | None = None,
        feature_attention_mask: Bool[Array, "batch time"] | None = None,
        audio_embeds: Array | None = None,
        pixel_values: Float[Array, "num_patches channels h w"] | None = None,
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        image_max_grid_size: int | None = None,
        image_embeds: Array | None = None,
        pixel_values_videos: Float[Array, "num_patches channels h w"] | None = None,
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        video_max_grid_size: int | None = None,
        video_embeds: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute embeddings by merging text, audio, image, and video inputs."""
        del kwargs
        return _merge_omni_embeddings(
            text_embed_fn=super().compute_embedding,
            audio_tower=self.audio,
            visual=self.visual,
            hidden_size=self.config.text_config.hidden_size,
            audio_token_id=self.config.audio_token_id,
            image_token_id=self.config.image_token_id,
            video_token_id=self.config.video_token_id,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            input_features=input_features,
            feature_lens=feature_lens,
            feature_attention_mask=feature_attention_mask,
            audio_embeds=audio_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_max_grid_size=image_max_grid_size,
            image_embeds=image_embeds,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            video_max_grid_size=video_max_grid_size,
            video_embeds=video_embeds,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        input_features: Float[Array, "batch mel_bins time"] | None = None,
        pixel_values: Float[Array, "num_patches channels h w"] | None = None,
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        image_max_grid_size: int | None = None,
        pixel_values_videos: Float[Array, "num_patches channels h w"] | None = None,
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        video_max_grid_size: int | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        feature_lens: Int[Array, "batch"] | None = None,
        feature_attention_mask: Bool[Array, "batch time"] | None = None,
    ) -> VLMCausalLMOutput:
        """Fuse multimodal embeddings and run the MoE decoder stack."""
        text_config = self.config.text_config
        output_router_logits = (
            output_router_logits if output_router_logits is not None else text_config.output_router_logits
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else text_config.output_hidden_states
        )
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must provide either `input_ids` or `inputs_embeds`.")
        if input_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")
        image_embeds, video_embeds, visual_pos_masks, deepstack_visual_embeds = _visual_deepstack_embeddings(
            self.visual,
            input_ids,
            pixel_values,
            image_grid_thw,
            image_max_grid_size,
            pixel_values_videos,
            video_grid_thw,
            video_max_grid_size,
            self.config.image_token_id,
            self.config.video_token_id,
        )
        if inputs_embeds is None or any(x is not None for x in (input_features, pixel_values, pixel_values_videos)):
            if input_ids is None:
                raise ValueError("`input_ids` must be provided to compute or merge multimodal embeddings.")
            inputs_embeds = self.compute_embedding(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                input_features=input_features,
                feature_lens=feature_lens,
                feature_attention_mask=feature_attention_mask,
                image_embeds=image_embeds,
                video_embeds=video_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                image_max_grid_size=image_max_grid_size,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                video_max_grid_size=video_max_grid_size,
            )

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if inputs_embeds.shape[1] == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(text_config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=text_config.runtime_sharding_resolver,
        )
        all_router_logits = () if output_router_logits else None
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        views = past_key_values.views if past_key_values is not None else None
        needs_trace_cache = mode == common_types.MODE_DECODE or (views is not None and any(v is not None for v in views))
        has_deepstack = bool(deepstack_visual_embeds)
        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or bool(output_router_logits) or has_deepstack or text_config.is_looped,
        )
        cache_views = views if trace_layers else None
        frequencies = self.frequencies

        if text_config.is_looped:
            applied_deepstack: set[int] = set()

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                layer_res = block(
                    hidden_states=h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    output_router_logits=output_router_logits,
                    frequencies=frequencies,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                )
                if has_deepstack:
                    phys_idx = block.layer_idx
                    if phys_idx < len(deepstack_visual_embeds) and phys_idx not in applied_deepstack:
                        applied_deepstack.add(phys_idx)
                        layer_out, captured_kv = layer_res if return_shared_kv else (layer_res, None)
                        layer_out = DecoderLayerOutput(
                            hidden_states=_inject_visual_deepstack(
                                layer_out.hidden_states, visual_pos_masks, deepstack_visual_embeds[phys_idx]
                            ),
                            attention_weight=layer_out.attention_weight,
                            router_logits=layer_out.router_logits,
                            cache_view=layer_out.cache_view,
                        )
                        return (layer_out, captured_kv) if return_shared_kv else layer_out
                return layer_res

            hidden_states, all_hidden_states, all_attentions, all_router_logits = (
                LoopTransformerMixin._run_looped_layers(
                    _TextConfigLoopProxy(self),
                    layers=self.layers,
                    hidden_states=hidden_states,
                    step_fn=_loop_step,
                    mask_info=mask_info,
                    cache_views=cache_views,
                    past_key_values=past_key_values,
                    trace_layers=trace_layers,
                    can_scan=not needs_trace_cache and not has_deepstack,
                    scan_scope="text",
                    output_hidden_states=bool(output_hidden_states),
                    output_attentions=bool(output_attentions),
                    output_router_logits=bool(output_router_logits),
                )
            )
        else:

            def _layer_loop(block, carry):
                hs, cv, h_all, a_all, r_all, idx = carry
                if output_hidden_states:
                    h_all += (hs,)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_outputs = block(
                        hidden_states=hs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                        cache_metadata=cache_metadata,
                        output_attentions=output_attentions,
                        output_router_logits=output_router_logits,
                        frequencies=frequencies,
                    )
                hs = layer_outputs.hidden_states
                if deepstack_visual_embeds and idx < len(deepstack_visual_embeds):
                    hs = _inject_visual_deepstack(hs, visual_pos_masks, deepstack_visual_embeds[idx])
                hs = self._mark_layer_stage_boundary(hs, idx, layers=self.layers)
                if output_attentions:
                    a_all += (layer_outputs.attention_weight,)
                cv = self._layer_cache_view_update(
                    cv, idx, layer_outputs.cache_view, enabled=trace_layers, cache=past_key_values
                )
                if output_router_logits and layer_outputs.router_logits is not None:
                    r_all += (layer_outputs.router_logits,)
                return hs, cv, h_all, a_all, r_all, idx + 1

            hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, cache_views, all_hidden_states, all_attentions, all_router_logits, 0),
                trace=trace_layers,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = checkpoint_name(self.norm(hidden_states), "model_output")
        return VLMCausalLMOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
        )

    def get_encoder(self):
        """Raise NotImplementedError — decoder-only model."""
        raise NotImplementedError("This is a decoder-only model.")

    def get_decoder(self):
        """Return ``self``."""
        return self

    def get_lm_head(self):
        """Raise NotImplementedError — base model has no LM head."""
        raise NotImplementedError("Base model does not have a language model head.")

    def get_embedding(self):
        """Return the text token embedding table."""
        return self.embed_tokens


@register_module(TaskType.ANY_TO_ANY, config=Qwen3OmniMoeThinkerConfig, model_type="qwen3_omni_moe_thinker")
class Qwen3OmniMoeThinkerForConditionalGeneration(
    BaseVisionLanguageModule[Qwen3OmniMoeThinkerTextModel, Qwen3OmniMoeThinkerConfig]  # type: ignore
):
    """Qwen3OmniMoe Thinker combining ``audio_tower``, ``visual``, MoE text ``model``, and ``lm_head``."""

    _task_type = TaskType.ANY_TO_ANY
    _model_type = "qwen3_omni_moe_thinker"
    _config_class = Qwen3OmniMoeThinkerConfig
    _auto_register = False
    _supports_video = True
    _uses_mrope = True
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Qwen3OmniMoeThinkerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Thinker text model, audio tower, vision tower, and LM head."""
        text_model = Qwen3OmniMoeThinkerTextModel(
            config=config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=text_model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=config.image_token_id,
            video_token_index=config.video_token_id,
            spatial_merge_size=getattr(config.vision_config, "spatial_merge_size", 2),
            create_lm_head=False,
        )
        self.audio_tower = Qwen3OmniMoeAudioEncoder(
            config=config.audio_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.visual = Qwen3OmniMoeVisionEncoder(
            config=config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        text_config = config.text_config
        self.vocab_size = text_config.vocab_size
        self.lm_head = ParallelLinear(
            text_config.hidden_size,
            text_config.vocab_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.image_token_id = config.image_token_id
        self.video_token_id = config.video_token_id
        self.audio_token_id = config.audio_token_id

    @property
    def audio(self):
        """HuggingFace-compatible alias for ``audio_tower``."""
        return self.audio_tower

    def get_rope_index(
        self,
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        use_audio_in_video=False,
        audio_seqlens=None,
        second_per_grids=None,
    ):
        """Build Omni 3D mRoPE positions (concrete host path or traced scan path)."""
        traced = any(
            isinstance(value, jax.core.Tracer)
            for value in jax.tree.leaves((input_ids, image_grid_thw, video_grid_thw, attention_mask, second_per_grids))
        )
        build_positions = build_omni_rope_positions_traced if traced else build_omni_rope_positions
        positions, deltas = build_positions(
            self.config,
            input_ids,
            image_grid_thw,
            video_grid_thw,
            attention_mask,
            use_audio_in_video,
            audio_seqlens,
            second_per_grids,
        )
        return jnp.asarray(positions), jnp.asarray(deltas)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length,
        pad_token_id,
        starts=None,
        pixel_values=None,
        attention_mask=None,
        **kwargs,
    ):
        """Prepare the text cache and Omni's multimodal positional metadata."""
        model_inputs = self.base_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs.update({key: value for key, value in kwargs.items() if value is not None})
        model_inputs["pixel_values"] = pixel_values
        if kwargs.get("position_ids") is None:
            audio_seqlens = kwargs.get("audio_seqlens", kwargs.get("feature_lens"))
            if audio_seqlens is None and kwargs.get("feature_attention_mask") is not None:
                audio_seqlens = jnp.sum(kwargs["feature_attention_mask"], axis=-1)
            model_inputs["position_ids"], model_inputs["rope_deltas"] = self.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=kwargs.get("image_grid_thw"),
                video_grid_thw=kwargs.get("video_grid_thw"),
                attention_mask=attention_mask,
                use_audio_in_video=kwargs.get("use_audio_in_video", False),
                audio_seqlens=audio_seqlens,
                second_per_grids=kwargs.get("second_per_grids"),
            )
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Drop already-encoded audio along with vision tensors after prefill."""
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        for name in ("input_features", "feature_lens", "feature_attention_mask", "audio_seqlens", "second_per_grids"):
            model_kwargs.pop(name, None)
        return model_kwargs

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        input_features: Float[Array, "batch mel_bins time"] | None = None,
        feature_lens: Int[Array, "batch"] | None = None,
        feature_attention_mask: Bool[Array, "batch time"] | None = None,
        audio_embeds: Array | None = None,
        pixel_values: Float[Array, "num_patches channels h w"] | None = None,
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        image_max_grid_size: int | None = None,
        image_embeds: Array | None = None,
        pixel_values_videos: Float[Array, "num_patches channels h w"] | None = None,
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        video_max_grid_size: int | None = None,
        video_embeds: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute embeddings by merging text, audio, image, and video inputs."""
        del kwargs
        return _merge_omni_embeddings(
            text_embed_fn=self.model.compute_embedding,
            audio_tower=self.audio_tower,
            visual=self.visual,
            hidden_size=self.config.text_config.hidden_size,
            audio_token_id=self.audio_token_id,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            input_features=input_features,
            feature_lens=feature_lens,
            feature_attention_mask=feature_attention_mask,
            audio_embeds=audio_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_max_grid_size=image_max_grid_size,
            image_embeds=image_embeds,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            video_max_grid_size=video_max_grid_size,
            video_embeds=video_embeds,
        )

    def compute_embedding_with_info(
        self,
        input_ids,
        *,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        image_max_grid_size=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        video_max_grid_size=None,
        image_embeds=None,
        video_embeds=None,
        deepstack_image_embeds=None,
        deepstack_video_embeds=None,
        attention_mask=None,
        position_ids=None,
        rope_deltas=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        use_audio_in_video=False,
        audio_seqlens=None,
        second_per_grids=None,
        **kwargs,
    ):
        """Return merged embeddings plus mRoPE positions and DeepStack residuals for replay."""
        if input_ids is None and any(
            value is not None for value in (pixel_values, pixel_values_videos, image_embeds, video_embeds)
        ):
            raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")
        images, videos, raw_mask, raw_deepstack = _visual_deepstack_embeddings(
            self.visual,
            input_ids,
            pixel_values,
            image_grid_thw,
            image_max_grid_size,
            pixel_values_videos,
            video_grid_thw,
            video_max_grid_size,
            self.config.image_token_id,
            self.config.video_token_id,
            image_embeds=image_embeds,
            video_embeds=video_embeds,
            image_deepstack=deepstack_image_embeds,
            video_deepstack=deepstack_video_embeds,
        )
        if images is not None:
            kwargs["image_embeds"] = images
        if videos is not None:
            kwargs["video_embeds"] = videos
        embeddings = self.compute_embedding(input_ids, inputs_embeds=inputs_embeds, **kwargs)
        if raw_mask is not None:
            visual_pos_masks, deepstack_visual_embeds = raw_mask, raw_deepstack
        if position_ids is None and input_ids is not None:
            audio_seqlens = kwargs.get("feature_lens") if audio_seqlens is None else audio_seqlens
            if audio_seqlens is None and kwargs.get("feature_attention_mask") is not None:
                audio_seqlens = jnp.sum(kwargs["feature_attention_mask"], axis=-1)
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask,
                use_audio_in_video,
                audio_seqlens,
                second_per_grids,
            )
        if raw_mask is not None and raw_deepstack:
            compact_index = jnp.cumsum(raw_mask.reshape(-1)) - 1
            if images is not None:
                slots = jnp.nonzero((input_ids == self.image_token_id).reshape(-1), size=images.shape[0])[0]
                deepstack_image_embeds = [layer[compact_index[slots]] for layer in raw_deepstack]
            if videos is not None:
                slots = jnp.nonzero((input_ids == self.video_token_id).reshape(-1), size=videos.shape[0])[0]
                deepstack_video_embeds = [layer[compact_index[slots]] for layer in raw_deepstack]
        return embeddings, EmbeddingInfo(
            position_ids=position_ids,
            rope_deltas=rope_deltas,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            deepstack_image_embeds=deepstack_image_embeds,
            deepstack_video_embeds=deepstack_video_embeds,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        input_features: Float[Array, "batch mel_bins time"] | None = None,
        pixel_values: Float[Array, "num_patches channels h w"] | None = None,
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        image_max_grid_size: int | None = None,
        pixel_values_videos: Float[Array, "num_patches channels h w"] | None = None,
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        video_max_grid_size: int | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        feature_lens: Int[Array, "batch"] | None = None,
        feature_attention_mask: Bool[Array, "batch time"] | None = None,
        visual_pos_masks: Array | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        rope_deltas: Array | None = None,
        use_audio_in_video: bool = False,
        audio_seqlens: Array | None = None,
        second_per_grids: Array | None = None,
    ) -> MoeCausalLMOutput:
        """Fuse audio/vision/text embeddings, run the MoE decoder, and optionally apply ``lm_head``."""
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must provide either `input_ids` or `inputs_embeds`.")
        if input_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("`input_ids` must be provided to merge multimodal embeddings.")
        if inputs_embeds is None or any(x is not None for x in (input_features, pixel_values, pixel_values_videos)):
            if input_ids is None:
                raise ValueError("`input_ids` must be provided to compute or merge multimodal embeddings.")
            if pixel_values is None and pixel_values_videos is None and input_features is None:
                inputs_embeds = self.compute_embedding(input_ids, inputs_embeds=inputs_embeds)
            else:
                inputs_embeds, info = self.compute_embedding_with_info(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    input_features=input_features,
                    feature_lens=feature_lens,
                    feature_attention_mask=feature_attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    image_max_grid_size=image_max_grid_size,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    video_max_grid_size=video_max_grid_size,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    rope_deltas=rope_deltas,
                    visual_pos_masks=visual_pos_masks,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    use_audio_in_video=use_audio_in_video,
                    audio_seqlens=audio_seqlens,
                    second_per_grids=second_per_grids,
                )
                position_ids, rope_deltas = info.position_ids, info.rope_deltas
                visual_pos_masks, deepstack_visual_embeds = info.visual_pos_masks, info.deepstack_visual_embeds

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
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        logits = (
            self.compute_lm_logits(self.prepare_lm_head_inputs(outputs.last_hidden_state)) if apply_lm_head else None
        )
        return MoeCausalLMOutput(
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            past_key_values=outputs.past_key_values,
            last_hidden_state=outputs.last_hidden_state,
            router_logits=outputs.router_logits,
        )

    def get_encoder(self):
        """Return the vision encoder."""
        return self.visual

    def get_decoder(self):
        """Return the text decoder backbone."""
        return self.model

    def get_embedding(self):
        """Return the text token embedding table."""
        return self.model.embed_tokens

    def get_input_embeddings(self):
        """Return the text token embedding table."""
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        """Replace the text token embedding table."""
        self.model.embed_tokens = value

    def get_lm_head(self):
        """Return the text LM head."""
        return self.lm_head

    def get_vision_tower(self) -> spx.Module:
        """Return the vision encoder tower."""
        return self.visual

    def get_language_model(self) -> spx.Module:
        """Return the text decoder backbone."""
        return self.model

    def get_image_features(
        self,
        pixel_values: Float[Array, "num_patches channels height width"],
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        return_deepstack: bool = False,
        **kwargs,
    ) -> Float[Array, "num_patches hidden"] | tuple[tuple[Array, ...], list[Array]]:
        """Extract image features (and optional DeepStack residuals) from ``visual``."""
        max_grid_size = kwargs.get("image_max_grid_size")
        if max_grid_size is None:
            max_grid_size = int(jnp.max(image_grid_thw[:, 1:]).item())
        merged, deepstack = self.visual(pixel_values, image_grid_thw, max_grid_size)
        return ((merged,), deepstack) if return_deepstack else merged

    def get_video_features(
        self,
        pixel_values_videos: Float[Array, "num_patches channels height width"],
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        return_deepstack: bool = False,
        **kwargs,
    ) -> Float[Array, "num_patches hidden"] | tuple[tuple[Array, ...], list[Array]]:
        """Extract video features (and optional DeepStack residuals) from ``visual``."""
        max_grid_size = kwargs.get("video_max_grid_size")
        if max_grid_size is None:
            max_grid_size = int(jnp.max(video_grid_thw[:, 1:]).item())
        merged, deepstack = self.visual(pixel_values_videos, video_grid_thw, max_grid_size)
        return ((merged,), deepstack) if return_deepstack else merged

    def get_audio_features(
        self, input_features: Float[Array, "batch mel_bins time"], **kwargs
    ) -> Float[Array, "batch seq hidden"]:
        """Extract audio features from ``audio_tower``."""
        return self.audio_tower(input_features, **kwargs).last_hidden_state


@register_module(TaskType.ANY_TO_ANY, config=Qwen3OmniMoeConfig, model_type="qwen3_omni_moe")
class Qwen3OmniMoeForConditionalGeneration(
    BaseConditionalGenerationModule[Qwen3OmniMoeThinkerForConditionalGeneration, Qwen3OmniMoeConfig]  # type: ignore
):
    """Top-level Qwen3OmniMoe model combining Thinker, optional Talker, and optional Code2Wav."""

    _task_type = TaskType.ANY_TO_ANY
    _model_type = "qwen3_omni_moe"
    _config_class = Qwen3OmniMoeConfig
    _auto_register = False
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: Qwen3OmniMoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Thinker and (when ``enable_audio_output``) Talker + Code2Wav."""
        thinker = Qwen3OmniMoeThinkerForConditionalGeneration(
            config=config.thinker_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=thinker,
            base_model_name="thinker",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            create_lm_head=False,
        )
        self.has_talker = config.enable_audio_output
        if self.has_talker:
            self.talker = Qwen3OmniMoeTalkerForConditionalGeneration(
                config=config.talker_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            self.code2wav = Qwen3OmniMoeCode2Wav(
                config=config.code2wav_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )

    @property
    def visual(self):
        """Forward to the Thinker's vision encoder."""
        return self.thinker.visual

    @property
    def audio(self):
        """Forward to the Thinker's audio encoder."""
        return self.thinker.audio

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate embedding computation to ``thinker``."""
        return self.thinker.compute_embedding(input_ids, *args, **kwargs)

    def compute_embedding_with_info(self, input_ids, *args, **kwargs):
        """Delegate embedding + position/DeepStack metadata computation to ``thinker``."""
        return self.thinker.compute_embedding_with_info(input_ids, *args, **kwargs)

    def get_rope_index(self, *args, **kwargs):
        """Delegate Omni prompt positional indexing to ``thinker``."""
        return self.thinker.get_rope_index(*args, **kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        """Delegate generation input preparation to ``thinker``."""
        return self.thinker.prepare_inputs_for_generation(*args, **kwargs)

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Delegate generation continuation updates to ``thinker``."""
        return self.thinker.update_inputs_for_generation(model_outputs, model_kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        input_features: Float[Array, "batch mel_bins time"] | None = None,
        pixel_values: Float[Array, "num_patches channels h w"] | None = None,
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        pixel_values_videos: Float[Array, "num_patches channels h w"] | None = None,
        video_grid_thw: Int[Array, "num_videos 3"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        feature_lens: Int[Array, "batch"] | None = None,
        feature_attention_mask: Bool[Array, "batch time"] | None = None,
        visual_pos_masks: Array | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        rope_deltas: Array | None = None,
        use_audio_in_video: bool = False,
        audio_seqlens: Array | None = None,
        second_per_grids: Array | None = None,
    ) -> MoeCausalLMOutput:
        """Delegate multimodal causal-LM forward pass to ``thinker``."""
        return self.thinker(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            input_features=input_features,
            feature_lens=feature_lens,
            feature_attention_mask=feature_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            apply_lm_head=apply_lm_head,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            rope_deltas=rope_deltas,
            use_audio_in_video=use_audio_in_video,
            audio_seqlens=audio_seqlens,
            second_per_grids=second_per_grids,
        )

    def get_encoder(self):
        """Raise NotImplementedError — decoder-only wrapper."""
        raise NotImplementedError("This is a decoder-only model.")

    def get_decoder(self):
        """Return the Thinker's text decoder."""
        return self.thinker.get_decoder()

    def get_embedding(self):
        """Return the Thinker's text token embedding."""
        return self.thinker.get_embedding()

    def get_image_features(
        self,
        pixel_values: Float[Array, "num_patches channels height width"],
        image_grid_thw: Int[Array, "num_images 3"] | None = None,
        return_deepstack: bool = False,
        **kwargs,
    ) -> Float[Array, "num_patches hidden"] | tuple[tuple[Array, ...], list[Array]]:
        """Extract image features via the Thinker's vision encoder."""
        return self.thinker.get_image_features(
            pixel_values=pixel_values, image_grid_thw=image_grid_thw, return_deepstack=return_deepstack, **kwargs
        )

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, return_deepstack=False, **kwargs):
        """Extract video features via the Thinker's vision encoder."""
        return self.thinker.get_video_features(
            pixel_values_videos, video_grid_thw, return_deepstack=return_deepstack, **kwargs
        )


Qwen3OmniMoeThinkerModel = Qwen3OmniMoeModel


__all__ = [
    "Qwen3OmniMoeAudioConfig",
    "Qwen3OmniMoeAudioEncoder",
    "Qwen3OmniMoeAudioEncoderConfig",
    "Qwen3OmniMoeCode2Wav",
    "Qwen3OmniMoeCode2WavAttention",
    "Qwen3OmniMoeCode2WavConfig",
    "Qwen3OmniMoeCode2WavLayerScale",
    "Qwen3OmniMoeCode2WavMLP",
    "Qwen3OmniMoeCode2WavTransformerLayer",
    "Qwen3OmniMoeConfig",
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeMLPStack",
    "Qwen3OmniMoeModel",
    "Qwen3OmniMoeTalkerCodePredictorAttention",
    "Qwen3OmniMoeTalkerCodePredictorConfig",
    "Qwen3OmniMoeTalkerCodePredictorDecoderLayer",
    "Qwen3OmniMoeTalkerCodePredictorForConditionalGeneration",
    "Qwen3OmniMoeTalkerCodePredictorMLP",
    "Qwen3OmniMoeTalkerCodePredictorModel",
    "Qwen3OmniMoeTalkerConfig",
    "Qwen3OmniMoeTalkerForConditionalGeneration",
    "Qwen3OmniMoeTalkerMLPStack",
    "Qwen3OmniMoeTalkerModel",
    "Qwen3OmniMoeTalkerTextAttention",
    "Qwen3OmniMoeTalkerTextConfig",
    "Qwen3OmniMoeTalkerTextDecoderLayer",
    "Qwen3OmniMoeTalkerTextMLP",
    "Qwen3OmniMoeTalkerTextSparseMoeBlock",
    "Qwen3OmniMoeTextAttention",
    "Qwen3OmniMoeTextConfig",
    "Qwen3OmniMoeTextDecoderLayer",
    "Qwen3OmniMoeTextMLP",
    "Qwen3OmniMoeTextSparseBlock",
    "Qwen3OmniMoeThinkerConfig",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Qwen3OmniMoeThinkerModel",
    "Qwen3OmniMoeVisionConfig",
    "Qwen3OmniMoeVisionEncoder",
    "Qwen3OmniMoeVisionEncoderConfig",
]
