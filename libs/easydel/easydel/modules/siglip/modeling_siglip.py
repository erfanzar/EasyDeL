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
"""SigLIP vision-language model implementation for EasyDeL."""

import typing as tp
from copy import copy

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.base_module import EasyDeLBaseModule, EasyDeLLayerStackMixin
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutputWithPooling, ImageClassifierOutput, ModelOutput
from easydel.infra.utils import ArrayParam
from easydel.layers import ColumnParallelLinear, Embed, RowParallelLinear
from easydel.layers.attention import FlexibleAttentionModule
from easydel.layers.attention._unified import resolve_dense_encoder_attn_mechanism, run_dense_encoder_attention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseImageClassificationModule, torch_bicubic_resize
from easydel.modules._base.vision_module import BaseViTEncoder, ViTAttention, ViTEncoderLayer

from .configuration_siglip import SiglipConfig, SiglipTextConfig, SiglipVisionConfig


@auto_pytree
class SiglipVisionModelOutput(ModelOutput):
    """Output bundle returned by :class:`SiglipVisionModel` when ``return_embeds=True``."""

    image_embeds: Array | None = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class SiglipTextModelOutput(ModelOutput):
    """Output bundle returned by :class:`SiglipTextModel` when ``return_embeds=True``."""

    text_embeds: Array | None = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class SiglipImageClassifierOutput(ImageClassifierOutput):
    """Image-classification output including logits and optional supervised loss."""

    logits: Array | None = None
    loss: Array | None = None


@auto_pytree
class SiglipOutput(ModelOutput):
    """Output bundle for the dual-tower contrastive SigLIP model."""

    loss: Array | None = None
    logits_per_image: Array = None
    logits_per_text: Array = None
    text_embeds: Array = None
    image_embeds: Array = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple[tp.Any]:
        """Convert output to a tuple, recursively converting sub-model outputs."""
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


class SiglipVisionEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Patch + learned position embeddings for SigLIP vision encoders (no CLS token)."""

    def __init__(
        self,
        config: SiglipVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP vision patch convolution and position embeddings."""
        self.config = config
        self.dtype = dtype
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.position_embedding = Embed(
                self.num_positions, self.embed_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="VALID",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def interpolate(self, embeddings: Array, height: int, width: int):
        """Bicubic-interpolate position embeddings for variable image resolutions."""
        num_patches = embeddings.shape[1]
        num_positions = self.position_embedding.weight.shape[0]
        if num_patches == num_positions and height == width:
            return self.position_embedding(jnp.arange(self.num_positions, dtype="i4").reshape(1, -1))
        patch_pos_embed = jnp.asarray(self.position_embedding.weight.value)
        dim = embeddings.shape[-1]
        sqrt_num_positions = int(num_positions**0.5)
        patch_pos_embed = jnp.reshape(patch_pos_embed, (sqrt_num_positions, sqrt_num_positions, dim))
        patch_pos_embed = torch_bicubic_resize(patch_pos_embed, height // self.patch_size, width // self.patch_size)
        return jnp.reshape(patch_pos_embed, (1, -1, dim))

    def forward(self, pixel_values: Array, interpolate_pos_encoding=False):
        """Extract patch embeddings from NCHW pixel values and add position encodings."""
        _, _, height, width = pixel_values.shape
        pixel_values = pixel_values.transpose(0, 2, 3, 1).astype(self.dtype)
        patch_embeds = spx.functional.conv(
            pixel_values,
            self.patch_embedding.weight.value.astype(self.dtype),
            self.patch_embedding.bias.value.astype(self.dtype),
            stride=self.patch_embedding.stride,
            padding=self.patch_embedding.padding,
            precision=self.patch_embedding.precision,
        ).transpose(0, 3, 1, 2)
        embeddings = jnp.transpose(jnp.reshape(patch_embeds, (*patch_embeds.shape[:2], -1)), (0, 2, 1))
        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate(embeddings, height, width).astype(self.dtype)
        else:
            embeddings = embeddings + self.position_embedding(jnp.arange(self.num_positions, dtype="i4").reshape(1, -1))
        return checkpoint_name(embeddings, "embeddings")


class SiglipTextEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Token + learned position embeddings for SigLIP text encoders."""

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP text token and position embeddings."""
        self.config = config
        embed_dim = config.hidden_size
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.token_embedding = Embed(
                config.vocab_size,
                embed_dim,
                embedding_init=jax.nn.initializers.normal(),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.position_embedding = Embed(
                config.max_position_embeddings,
                embed_dim,
                embedding_init=jax.nn.initializers.normal(),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
    ) -> Array:
        """Combine token embeddings with learned position embeddings."""
        seq_length = input_ids.shape[-1] if input_ids is not None else inputs_embeds.shape[-2]
        max_position_embedding = self.position_embedding.weight.shape[0]
        if seq_length > max_position_embedding:
            raise ValueError(
                f"Sequence length must be less than max_position_embeddings (got `sequence length`: "
                f"{seq_length} and max_position_embeddings: {max_position_embedding}"
            )
        if position_ids is None:
            position_ids = jnp.arange(seq_length, dtype="i4").reshape(1, -1)
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        return checkpoint_name(inputs_embeds + self.position_embedding(position_ids), "embeddings")


class SiglipAttention(ViTAttention):
    """Bidirectional multi-head self-attention shared by SigLIP text and vision encoders."""

    _pass_precision = True


class SiglipMLP(UngatedMLP):
    """Two-layer feed-forward block for SigLIP encoder layers."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _up_proj_class = ColumnParallelLinear
    _down_proj_class = ColumnParallelLinear
    _use_bias = True
    _act_attr_name = "activation_fn"
    _checkpoint_names = ("mlp_up", None, "mlp_down", "mlp_output")

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )


class SiglipEncoderLayer(ViTEncoderLayer):
    """Pre-norm SigLIP encoder block."""

    _attn_class = SiglipAttention
    _mlp_class = SiglipMLP


class SiglipEncoder(BaseViTEncoder):
    """Scan-friendly stack of :class:`SiglipEncoderLayer` blocks."""

    _layer_class = SiglipEncoderLayer


class SiglipTextTransformer(EasyDeLBaseModule):
    """Text transformer encoder for SigLIP with final-token linear projection."""

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP text transformer."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        embed_dim = config.hidden_size
        self.embeddings = SiglipTextEmbeddings(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.encoder = SiglipEncoder(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.final_layer_norm = LayerNorm(
            embed_dim, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.head = ColumnParallelLinear(
            embed_dim, config.projection_size, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
    ):
        """Encode text tokens and project the final token representation."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        input_ids = input_ids.reshape(-1, input_ids.shape[-1])
        hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            mask_info=mask_info,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        last_hidden_state = checkpoint_name(self.final_layer_norm(encoder_outputs.last_hidden_state), "model_output")
        pooled_output = checkpoint_name(self.head(last_hidden_state[:, -1, :]), "text_projection_output")
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return ``self`` as the encoder module."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a projection head."""
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """Return the text embedding module."""
        return self.embeddings


@register_module(TaskType.BASE_MODULE, config=SiglipTextConfig, model_type="siglip_text_model")
class SiglipTextModel(EasyDeLBaseModule):
    """Registered SigLIP text model wrapping :class:`SiglipTextTransformer`."""

    # transformers >= 5.13 flattened ``text_model`` out of standalone HF classes.
    _hf_flattened_wrapper = "text_model"

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP text model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.text_model = SiglipTextTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_embeds: bool = False,
    ) -> tuple | BaseModelOutputWithPooling | SiglipTextModelOutput:
        """Encode text tokens; optionally wrap pooled output as ``SiglipTextModelOutput``."""
        if input_ids is None:
            raise ValueError("`input_ids` must be provided.")
        mask_info = MaskInfo.dynamic_init(mask_info=mask_info, input_ids=input_ids, attention_mask=attention_mask)
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        outputs = self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        if return_embeds:
            return SiglipTextModelOutput(
                text_embeds=outputs.pooler_output,
                last_hidden_state=outputs.last_hidden_state,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        return outputs

    def get_encoder(self):
        """Return the wrapped text transformer."""
        return self.text_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a projection head."""
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """Return the text embedding module."""
        return self.text_model.embeddings


class SiglipVisionTransformer(EasyDeLBaseModule):
    """Vision transformer encoder for SigLIP with optional attention pooling head."""

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP vision transformer."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        embed_dim = config.hidden_size
        self.embeddings = SiglipVisionEmbeddings(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.encoder = SiglipEncoder(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.post_layernorm = LayerNorm(
            embed_dim, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.use_head = True if not hasattr(config, "vision_use_head") else config.vision_use_head
        if self.use_head:
            self.head = SiglipMultiheadAttentionPoolingHead(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )

    def forward(
        self,
        pixel_values,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool | None = False,
    ) -> tuple | BaseModelOutputWithPooling:
        """Encode NCHW images into patch hidden states and optional attention-pooled output."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        last_hidden_state = checkpoint_name(self.post_layernorm(encoder_outputs.last_hidden_state), "model_output")
        pooler_output = self.head(last_hidden_state) if self.use_head else None
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return ``self`` as the encoder module."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.embeddings


class MultiheadAttention(spx.Module):
    """Bidirectional multi-head cross-attention used by :class:`SiglipMultiheadAttentionPoolingHead`."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        bias=True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        partition_manager=None,
        *,
        rngs: spx.Rngs,
        softmax_dtype: jnp.dtype = jnp.float32,
        config: EasyDeLBaseConfig | None = None,
    ):
        """Initialize multi-head pooling attention with fused ``in_proj_weight``/``in_proj_bias``."""
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError(
                f"embed_dim and num_heads must be greater than 0,"
                f" got embed_dim={embed_dim} and num_heads={num_heads} instead"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.partition_manager = partition_manager
        self.dtype = dtype
        self.precision = precision
        self.softmax_dtype = jnp.promote_types(jnp.float32, softmax_dtype)
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        if config is None:
            base_config = EasyDeLBaseConfig(attn_dtype=dtype, attn_softmax_dtype=self.softmax_dtype)
        else:
            base_config = copy(config)
            base_config.attn_dtype = dtype
            base_config.attn_softmax_dtype = self.softmax_dtype
        self.attention_performer = FlexibleAttentionModule(
            base_config=base_config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            rngs=rngs,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(base_config),
            requires_cache=False,
        )
        # Stored transposed relative to torch's (3 * embed_dim, embed_dim) in_proj_weight.
        self.in_proj_weight = ArrayParam.bound(
            shape=(embed_dim, embed_dim * 3), dtype=param_dtype, init_method="xavier_uniform", key=rngs.param
        )
        self.in_proj_bias = ArrayParam.bound(
            shape=(3 * embed_dim,), dtype=param_dtype, init_method="zeros", key=rngs.param
        )
        self.out_proj = RowParallelLinear(
            embed_dim, embed_dim, use_bias=bias, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(self, query: Array, key: Array, value: Array):
        """Apply bidirectional multi-head attention between ``query`` and ``(key, value)``."""
        qbs, qss, qds = query.shape
        b, s, _d = value.shape
        qb, kb, vb = jnp.split(self.in_proj_bias, 3, -1)
        qw, kw, vw = jnp.split(self.in_proj_weight, 3, -1)

        def project(inputs, weight, bias):
            return jnp.matmul(
                inputs.astype(self.dtype), weight.astype(self.dtype), precision=self.precision
            ) + bias.astype(self.dtype)

        qout = project(query, qw, qb).reshape(qbs, qss, self.num_heads, self.head_dim)
        kout = project(key, kw, kb).reshape(b, s, self.num_heads, self.head_dim)
        vout = project(value, vw, vb).reshape(b, s, self.num_heads, self.head_dim)
        mask_info = MaskInfo.from_segments(
            q_segment_ids=jnp.zeros((qbs, qss), dtype=jnp.int32),
            kv_segment_ids=jnp.zeros((b, s), dtype=jnp.int32),
        )
        attn = run_dense_encoder_attention(
            self.attention_performer,
            query_states=qout,
            key_states=kout,
            value_states=vout,
            mask_info=mask_info,
            causal=False,
            precision=self.precision,
            compute_dtype=self.dtype,
        ).attention_outputs
        attn_output = checkpoint_name(self.out_proj(attn.reshape(qbs, qss, qds)), "attn_output")
        return apply_logical_sharding(
            attn_output, dynamic_axes=common_types.HiddenStateSharding, partition_manager=self.partition_manager
        )


class SiglipMultiheadAttentionPoolingHead(spx.Module):
    """Learned probe attention pooling head followed by LayerNorm + MLP residual."""

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP attention pooling head."""
        self.config = config
        self.probe = ArrayParam.bound(
            shape=(1, 1, config.hidden_size), dtype=param_dtype, init_method="normal", key=rngs.param
        )
        self.attention = MultiheadAttention(
            config.hidden_size,
            config.num_attention_heads,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
            softmax_dtype=getattr(config, "attn_softmax_dtype", jnp.float32),
            config=config,
        )
        self.layernorm = LayerNorm(
            config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.mlp = SiglipMLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(self, hidden_state):
        """Pool patch representations into a single vector per image."""
        probe = self.probe.value.repeat(hidden_state.shape[0], 0)
        hidden_state = apply_logical_sharding(
            self.attention(probe, hidden_state, hidden_state),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        hidden_state = checkpoint_name(hidden_state + self.mlp(self.layernorm(hidden_state)), "residual")
        hidden_state = apply_logical_sharding(
            hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_state[:, 0]


@register_module(TaskType.BASE_VISION, config=SiglipVisionConfig, model_type="siglip_vision_model")
class SiglipVisionModel(EasyDeLBaseModule):
    """Registered SigLIP vision model wrapping :class:`SiglipVisionTransformer`."""

    # transformers >= 5.13 flattened ``vision_model`` out of standalone HF classes.
    _hf_flattened_wrapper = "vision_model"

    def __init__(
        self,
        config: SiglipVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP vision model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.vision_model = SiglipVisionTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        pixel_values,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
        return_embeds: bool = False,
    ) -> tuple | BaseModelOutputWithPooling | SiglipVisionModelOutput:
        """Encode images; optionally return L2-normalized ``image_embeds``."""
        outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        if return_embeds:
            image_embeds = outputs.pooler_output
            if image_embeds is not None:
                norm = jnp.linalg.norm(image_embeds.astype(jnp.float32), axis=-1, keepdims=True)
                image_embeds = (image_embeds / jnp.maximum(norm, jnp.finfo(jnp.float32).tiny)).astype(image_embeds.dtype)
            return SiglipVisionModelOutput(
                image_embeds=image_embeds,
                last_hidden_state=outputs.last_hidden_state,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
        return outputs

    def get_encoder(self):
        """Return the wrapped vision transformer."""
        return self.vision_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.vision_model.embeddings


@register_module(TaskType.BASE_MODULE, config=SiglipConfig, model_type="siglip")
class SiglipModel(EasyDeLBaseModule):
    """Joint dual-encoder SigLIP model with sigmoid contrastive loss."""

    def __init__(
        self,
        config: SiglipConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP dual-encoder model."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if not isinstance(config.get_text_config(), SiglipTextConfig):
            raise TypeError(
                "config.get_text_config() is expected to be of type SiglipTextConfig but is of type"
                f" {type(config.get_text_config())}."
            )
        if not isinstance(config.vision_config, SiglipVisionConfig):
            raise TypeError(
                "config.vision_config is expected to be of type SiglipVisionConfig but is of type"
                f" {type(config.vision_config)}."
            )
        text_model = SiglipTextModel(
            config.get_text_config(), dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        vision_model = SiglipVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.text_model = text_model.text_model
        self.vision_model = vision_model.vision_model
        self.logit_scale = ArrayParam.bound(shape=(1,), dtype=param_dtype, init_method="normal", key=rngs.param)
        self.logit_bias = ArrayParam.bound(shape=(1,), dtype=param_dtype, init_method="normal", key=rngs.param)

    def get_text_features(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> Array:
        """Extract pooled text features."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if mask_info is None and attention_mask is not None:
            mask_info = MaskInfo.from_attention_mask(attention_mask)
        return self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )[1]

    def get_image_features(
        self,
        pixel_values: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> Array:
        """Extract pooled image features."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )[1]

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        return_loss: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> tuple | SiglipOutput:
        """Encode image/text pairs and compute sigmoid contrastive similarity logits."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        if mask_info is None and attention_mask is not None:
            mask_info = MaskInfo.from_attention_mask(attention_mask)
        text_outputs = self.text_model(
            input_ids=input_ids,
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        image_embeds = vision_outputs[1]
        text_embeds = text_outputs[1]
        image_embeds = image_embeds / jnp.linalg.norm(image_embeds, ord=2, axis=-1, keepdims=True)
        text_embeds = text_embeds / jnp.linalg.norm(text_embeds, ord=2, axis=-1, keepdims=True)

        logits_per_text = jnp.matmul(text_embeds, image_embeds.T) * jnp.exp(self.logit_scale) + self.logit_bias
        loss = None
        if return_loss:
            m1_diag1 = -jnp.ones_like(logits_per_text) + 2 * jnp.eye(logits_per_text.shape[0])
            loss = (-jnp.sum(jax.nn.log_sigmoid(m1_diag1 * logits_per_text), axis=-1)).mean()
        return SiglipOutput(
            loss=loss,
            logits_per_image=logits_per_text.T,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )

    def get_encoder(self):
        """Return the vision encoder tower."""
        return self.vision_model

    def get_decoder(self):
        """Return the text encoder tower."""
        return self.text_model

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since SigLIP has projection heads only."""
        raise NotImplementedError("This model does not have a language model head.")

    def get_embedding(self):
        """Return the text model embedding layer."""
        return self.text_model.embeddings


@register_module(TaskType.IMAGE_CLASSIFICATION, config=SiglipConfig, model_type="siglip")
class SiglipForImageClassification(BaseImageClassificationModule[SiglipVisionModel, SiglipConfig]):  # type: ignore
    """SigLIP vision model with mean-pooled patch features and a linear classifier head."""

    def __init__(
        self,
        config: SiglipConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP for supervised image classification."""
        vision_model = SiglipVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=vision_model,
            base_model_name="vision_model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy="mean",
            classifier_bias=True,
        )
        self.num_labels = config.num_labels

    def forward(
        self,
        pixel_values: Array | None = None,
        labels: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> tuple | ImageClassifierOutput:
        """Encode images, mean-pool patch representations, classify, and optionally compute loss."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs = self.vision_model(
            pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        logits = jnp.mean(outputs[0], axis=1)
        if self.classifier is not None:
            logits = self.classifier(logits)

        loss = None
        if labels is not None:
            if self.classifier is None:
                raise ValueError("Supervised classification requires config.num_labels > 0.")
            problem_type = getattr(self.config, "problem_type", None)
            if problem_type is None:
                if self.num_labels == 1:
                    problem_type = "regression"
                elif jnp.issubdtype(labels.dtype, jnp.integer):
                    problem_type = "single_label_classification"
                else:
                    problem_type = "multi_label_classification"
            scores = logits.astype(jnp.float32)
            if problem_type == "regression":
                loss = jnp.mean(jnp.square(scores - labels.astype(jnp.float32).reshape(scores.shape)))
            elif problem_type == "single_label_classification":
                targets = labels.astype(jnp.int32).reshape(-1, 1)
                loss = -jnp.take_along_axis(jax.nn.log_softmax(scores, axis=-1), targets, axis=-1).mean()
            elif problem_type == "multi_label_classification":
                loss = jnp.mean(jax.nn.softplus(scores) - scores * labels.astype(jnp.float32))
            else:
                raise ValueError(f"Unsupported problem_type: {problem_type!r}")

        return SiglipImageClassifierOutput(
            logits=logits,
            loss=loss,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """Return the vision encoder backbone."""
        return self.vision_model

    def get_decoder(self):
        """Raise ``NotImplementedError`` since this is an encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since this model has a classification head."""
        raise NotImplementedError("This model has an image classification head, not a language model head.")

    def get_embedding(self):
        """Return the vision patch embedding module."""
        return self.base_model.get_embedding()

    def get_task_head(self):
        """Return the image classification head."""
        return self.classifier
