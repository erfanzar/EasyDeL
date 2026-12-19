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

"""InternVL vision-language model implementation (InternViT + pixel-shuffle MLP + auto LM)."""

import typing as tp
from functools import partial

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
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutputWithPooling,
    ModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ArrayParam
from easydel.layers import ColumnParallelLinear, dense_qkv_layout
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.attention._unified import resolve_dense_encoder_attn_mechanism, run_dense_encoder_attention
from easydel.layers.mlp import UngatedMLP
from easydel.layers.norms import LayerNorm, RMSNorm
from easydel.modules._base import pixel_unshuffle_grid, torch_bicubic_resize
from easydel.modules._base._vlm_features import VisionEncoderFeature
from easydel.modules._base.vision_module import (
    BaseCompositeVLMModel,
    BaseViTEncoder,
    BaseVLMForConditionalGeneration,
    TwoLayerProjector,
    run_vlm_forward,
)

from .internvl_configuration import InternVLConfig, InternVLVisionConfig


@auto_pytree
class InternVLCausalLMOutputWithPast(ModelOutput):
    """Output of the InternVL base model for autoregressive runs."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


class InternVLVisionPatchEmbeddings(spx.Module):
    """Strided Conv2d patch embedder for InternViT."""

    def __init__(
        self,
        config: InternVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the InternViT patch convolution."""
        self.config = config
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.patch_shape = (config.image_size[0] // config.patch_size[0], config.image_size[1] // config.patch_size[1])
        self.num_patches = self.patch_shape[0] * self.patch_shape[1]
        self.projection = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=tuple(config.patch_size),
            stride=tuple(config.patch_size),
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )

    def forward(self, pixel_values: Float[Array, "batch height width channels"]) -> Array:
        """Embed NHWC pixels into ``(batch, num_patches, hidden_size)`` tokens."""
        embeddings = self.projection(pixel_values)
        b, h, w, c = embeddings.shape
        return jnp.reshape(embeddings, (b, h * w, c))


class InternVLVisionEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """CLS token + patch + bicubic-interpolated absolute position embeddings for InternViT."""

    def __init__(
        self,
        config: InternVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize CLS token, optional mask token, patch conv, and position table."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.cls_token = ArrayParam.bound(
            shape=(1, 1, config.hidden_size), dtype=param_dtype, init_method="zeros", key=rngs.parameters
        )
        self.mask_token = (
            ArrayParam.bound(
                shape=(1, 1, config.hidden_size), dtype=param_dtype, init_method="zeros", key=rngs.parameters
            )
            if config.use_mask_token
            else None
        )
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.patch_embeddings = InternVLVisionPatchEmbeddings(
                config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        self.patch_size = config.patch_size
        self.image_size = config.image_size
        self.position_embeddings = (
            ArrayParam.bound(
                shape=(1, self.patch_embeddings.num_patches + 1, config.hidden_size),
                dtype=param_dtype,
                init_method="zeros",
                key=rngs.parameters,
            )
            if config.use_absolute_position_embeddings
            else None
        )

    def interpolate_pos_encoding(self, embeddings: Array, height: int, width: int) -> Array:
        """Bicubic-interpolate trained position encodings when input grid differs from training."""
        pos = self.position_embeddings.value
        num_patches = embeddings.shape[1] - 1
        num_positions = pos.shape[1] - 1
        if num_patches == num_positions and height == width:
            return pos
        dim = embeddings.shape[-1]
        side = int(num_positions**0.5)
        patch_pos = pos[:, 1:].reshape(1, side, side, dim)
        patch_pos = torch_bicubic_resize(
            patch_pos[0].astype(jnp.float32), height // self.patch_size[0], width // self.patch_size[1]
        )
        return jnp.concatenate([pos[:, :1], patch_pos.astype(pos.dtype).reshape(1, -1, dim)], axis=1)

    def forward(
        self,
        pixel_values: Float[Array, "batch height width channels"],
        bool_masked_pos: Bool[Array, "batch num_patches"] | None = None,
    ) -> Array:
        """Embed pixels, prepend CLS, and add absolute position encodings."""
        batch_size, height, width, _ = pixel_values.shape
        embeddings = self.patch_embeddings(pixel_values)
        if bool_masked_pos is not None and self.mask_token is not None:
            w = bool_masked_pos[..., None].astype(embeddings.dtype)
            embeddings = (
                embeddings * (1 - w)
                + jnp.broadcast_to(self.mask_token.value.astype(embeddings.dtype), embeddings.shape) * w
            )
        cls_tokens = jnp.broadcast_to(
            self.cls_token.value.astype(embeddings.dtype), (batch_size, 1, embeddings.shape[-1])
        )
        embeddings = jnp.concatenate([cls_tokens, embeddings], axis=1)
        if self.position_embeddings is not None:
            embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width).astype(embeddings.dtype)
        return checkpoint_name(embeddings, name="embeddings")


class InternVLVisionAttention(AttentionModule):
    """Bidirectional MHA with fused ``qkv_proj``, optional full-width QK RMSNorm, and ``projection_layer``."""

    def __init__(
        self,
        config: InternVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize fused QKV, output projection, optional Q/K RMSNorms, and dense attention."""
        super().__init__(config=config)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
            )
        linear_class = partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        qkv_layout = dense_qkv_layout(self.embed_dim, self.embed_dim)
        self.qkv_proj = linear_class(
            self.embed_dim, qkv_layout.segment_sizes, layout=qkv_layout, use_bias=config.attention_bias
        )
        self.projection_layer = linear_class(self.embed_dim, self.embed_dim, use_bias=True)
        if config.use_qk_norm:
            self.q_norm = RMSNorm(self.embed_dim, eps=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
            self.k_norm = RMSNorm(self.embed_dim, eps=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        else:
            self.q_norm = self.k_norm = None
        self.causal = False
        self.attention_performer = FlexibleAttentionModule(
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            rngs=rngs,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Checkpoint reform rules mapping HF split q/k/v onto fused ``qkv_proj``."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    def _split_heads(self, hidden_states: Array) -> Array:
        return hidden_states.reshape((*hidden_states.shape[:2], self.num_heads, self.head_dim))

    def _merge_heads(self, hidden_states: Array) -> Array:
        return hidden_states.reshape((*hidden_states.shape[:2], self.embed_dim))

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ):
        """Apply non-causal multi-head self-attention with optional pre-head-split QK RMSNorm."""
        query, key, value = self.qkv_proj.split(
            checkpoint_name(self.qkv_proj(hidden_states), name="attn_qkv"), config=self.config
        )
        if self.q_norm is not None:
            query = self.q_norm(query)
        if self.k_norm is not None:
            key = self.k_norm(key)
        attentions = run_dense_encoder_attention(
            self.attention_performer,
            query_states=self._split_heads(query),
            key_states=self._split_heads(key),
            value_states=self._split_heads(value),
            mask_info=mask_info,
            causal=self.causal,
            output_attentions=output_attentions,
        )
        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))
        attn_output = self.shard_attention_prod(checkpoint_name(self.projection_layer(attn_output), name="attn_output"))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
        )


class InternVLVisionMLP(UngatedMLP):
    """Two-layer feed-forward block for InternViT (``fc1`` / ``fc2``)."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _up_proj_class = ColumnParallelLinear
    _down_proj_class = ColumnParallelLinear
    _use_bias = True
    _act_attr_name = "activation_fn"
    _checkpoint_names = ("mlp_up", None, "mlp_down", "mlp_output")


class InternVLVisionLayer(spx.Module):
    """Pre-norm InternViT encoder block with learnable per-channel LayerScale (``lambda_1`` / ``lambda_2``)."""

    def __init__(
        self,
        config: InternVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize attention, MLP, norms, and ``lambda_1``/``lambda_2`` layer-scale parameters."""
        self.config = config
        self.attention = InternVLVisionAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.mlp = InternVLVisionMLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        norm_fn = self._norm_class(config)
        self.layernorm_before = norm_fn(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.layernorm_after = norm_fn(config, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        ls_kw = dict(
            shape=(config.hidden_size,),
            dtype=param_dtype,
            init_method="constant",
            init_kwargs={"value": config.layer_scale_init_value},
            key=rngs.parameters,
        )
        self.lambda_1 = ArrayParam.bound(**ls_kw)
        self.lambda_2 = ArrayParam.bound(**ls_kw)

    @staticmethod
    def _norm_class(config: InternVLVisionConfig):
        if config.norm_type == "rms_norm":
            return lambda cfg, *, dtype, param_dtype, rngs: RMSNorm(
                cfg.hidden_size, eps=cfg.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        return lambda cfg, *, dtype, param_dtype, rngs: LayerNorm(
            cfg.hidden_size, epsilon=cfg.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ):
        """Apply LayerScale-weighted pre-norm attention and MLP residuals."""
        attn_outputs = self.attention(
            hidden_states=self.layernorm_before(hidden_states),
            mask_info=mask_info,
            output_attentions=output_attentions,
        )
        hidden_states = checkpoint_name(
            hidden_states + attn_outputs.attention_output * self.lambda_1.value.astype(hidden_states.dtype),
            name="residual",
        )
        mlp_out = self.mlp(self.layernorm_after(hidden_states)) * self.lambda_2.value.astype(hidden_states.dtype)
        return checkpoint_name(mlp_out + hidden_states, name="layer_output"), attn_outputs.attention_weight


class InternVLVisionEncoder(BaseViTEncoder):
    """Stack of :class:`InternVLVisionLayer` blocks stored under ``layer`` for HF parity."""

    _layer_class = InternVLVisionLayer
    _layers_attr = "layer"
    _scan_scope = "vision"


@register_module(TaskType.BASE_VISION, config=InternVLVisionConfig, model_type="internvl_vision")
@register_module(TaskType.BASE_MODULE, config=InternVLVisionConfig, model_type="internvl_vision")
class InternVLVisionModel(EasyDeLBaseModule):
    """Standalone InternViT vision tower."""

    def __init__(
        self,
        config: InternVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize embeddings, encoder stack, and optional final LayerNorm."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = InternVLVisionEmbeddings(
            config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.encoder = InternVLVisionEncoder(
            config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.layernorm = (
            None
            if config.use_mean_pooling
            else LayerNorm(
                config.hidden_size, epsilon=config.layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
        )

    def forward(
        self,
        pixel_values: Array,
        bool_masked_pos: Bool[Array, "batch num_patches"] | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Encode NCHW pixels through InternViT embeddings, encoder, and optional final norm."""
        if pixel_values is not None and pixel_values.ndim == 4:
            pixel_values = jnp.transpose(pixel_values, (0, 2, 3, 1))
        encoder_outputs = self.encoder(
            inputs_embeds=self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos),
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        seq_out = encoder_outputs.last_hidden_state
        if self.layernorm is not None:
            seq_out = self.layernorm(seq_out)
        return BaseModelOutputWithPooling(
            last_hidden_state=checkpoint_name(seq_out, name="model_output"),
            pooler_output=None,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """Return the ViT encoder stack."""
        return self.encoder

    def get_decoder(self):
        """Raise NotImplementedError — encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise NotImplementedError — vision model has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the vision embeddings module."""
        return self.embeddings


class InternVLMultiModalProjector(TwoLayerProjector):
    """LayerNorm + two-layer MLP projecting pixel-shuffled InternViT features into LM space."""

    def __init__(
        self,
        config: InternVLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize input LayerNorm and two-layer MLP."""
        self.config = config
        num_feature_layers = len(config.vision_feature_layer) if isinstance(config.vision_feature_layer, list) else 1
        input_dim = config.vision_config.hidden_size * num_feature_layers * int(1 / config.downsample_ratio) ** 2
        text_hidden = config.get_text_config().hidden_size
        self.layer_norm = LayerNorm(input_dim, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        super().__init__(
            input_dim,
            text_hidden,
            text_hidden,
            use_bias=True,
            act_fn=config.projector_hidden_act,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, image_features: jax.Array) -> jax.Array:
        """Normalize and project pixel-shuffled vision features."""
        return super().forward(self.layer_norm(image_features))


@register_module(TaskType.BASE_VISION, config=InternVLConfig, model_type="internvl")
class InternVLModel(BaseCompositeVLMModel):
    """InternVL composite trunk: InternViT + pixel shuffle + projector + language model."""

    _projector_class = InternVLMultiModalProjector
    _output_class = InternVLCausalLMOutputWithPast
    _drop_gen_keys = ("pixel_values",)

    @staticmethod
    def pixel_shuffle(vision_features: Array, scale_factor: float = 0.5) -> Array:
        """Pixel-shuffle downsampling on ``(batch, width, height, channels)`` vision grids."""
        _, width, height, _ = vision_features.shape
        if (height * scale_factor) % 1 != 0 or (width * scale_factor) % 1 != 0:
            raise ValueError("Height and width must be divisible by scale_factor for proper downsampling.")
        return pixel_unshuffle_grid(vision_features, int(width * scale_factor), int(height * scale_factor))

    def get_image_features(self, pixel_values: Array) -> Array:
        """Extract InternViT features, apply pixel shuffle, and project to LM space."""
        layer = self.vision_feature_layer
        vision_outputs = self.vision_tower(pixel_values, output_hidden_states=layer != -1)
        vision_features = (
            vision_outputs.last_hidden_state
            if layer == -1
            else VisionEncoderFeature(
                vision_feature_layer=layer, vision_feature_select_strategy="full"
            ).extract_features(vision_outputs.hidden_states)
        )
        cls_features, vision_features = vision_features[:, :1, :], vision_features[:, 1:, :]
        num_tokens = vision_features.shape[1]
        feature_size = int(num_tokens**0.5)
        if feature_size * feature_size != num_tokens:
            raise ValueError(f"InternVL expects a square patch grid after CLS, got {num_tokens} patch tokens.")
        batch_size, _, channels = vision_features.shape
        vision_features = self.pixel_shuffle(
            vision_features.reshape(batch_size, feature_size, feature_size, channels),
            scale_factor=self.config.downsample_ratio,
        ).reshape(batch_size, -1, channels * int(1 / self.config.downsample_ratio) ** 2)
        if self.vision_feature_select_strategy == "full":
            merge_slots = int(1 / self.config.downsample_ratio) ** 2
            vision_features = jnp.concatenate((jnp.tile(cls_features, (1, 1, merge_slots)), vision_features), axis=1)
        return tp.cast(Array, self.multi_modal_projector(vision_features))

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute text embeddings and merge pixel-shuffled image features."""
        return super().compute_embedding(input_ids, image_features=image_features, pixel_values=pixel_values, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ):
        """Encode optional pixels, merge into text embeddings, and run ``language_model``."""
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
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


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=InternVLConfig, model_type="internvl")
class InternVLForConditionalGeneration(BaseVLMForConditionalGeneration[InternVLModel, InternVLConfig]):  # type: ignore
    """InternVL model for image-conditioned text generation."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "internvl"
    _config_class = InternVLConfig
    _base_model_class = InternVLModel
    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``base_model``."""
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Run InternVL multimodal forward pass and optionally compute LM logits."""
        return run_vlm_forward(
            self,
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
            pixel_values=pixel_values,
            extra_base_kwargs=lm_kwargs or None,
            output_class=VLMCausalLMOutput,
            validate_input_ids_or_embeds=True,
            sharding_fn=apply_logical_sharding,
        )
