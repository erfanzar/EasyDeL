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

"""SigLIP vision-language model implementation for EasyDeL.

This module implements Google Research's SigLIP, a CLIP-style
contrastive vision-language model that uses a per-image-text-pair
sigmoid loss instead of CLIP's softmax-over-negatives. Both encoders
are standard transformers; the vision tower converts images into patch
tokens (with learned absolute position embeddings) while the text tower
uses learned token + position embeddings.

Components:
- :class:`SiglipTextModel` and :class:`SiglipVisionModel` for the two
  encoder towers.
- :class:`SiglipModel` glues them together and exposes the joint
  ``logit_scale`` / ``logit_bias`` parameters used by the contrastive
  loss.
- :class:`SiglipForImageClassification` reuses the vision tower for
  image classification tasks.
"""

import typing as tp
from copy import copy
from functools import partial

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
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    BaseModelOutput,
    BaseModelOutputWithPooling,
    EncoderLayerOutput,
    ImageClassifierOutput,
    ModelOutput,
)
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    RowParallelLinear,
    dense_qkv_layout,
)
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.attention._unified import resolve_dense_encoder_attn_mechanism, run_dense_encoder_attention
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseImageClassificationModule, torch_bicubic_resize

from .configuration_siglip import SiglipConfig, SiglipTextConfig, SiglipVisionConfig


@auto_pytree
class SiglipVisionModelOutput(ModelOutput):
    """Output bundle returned by :class:`SiglipVisionModel`.

    Attributes:
        image_embeds: Pooled image-level embedding of shape
            ``(batch, projection_dim)``. Already L2-normalised when the
            model is instantiated for contrastive use; ``None`` when the
            vision projection layer is disabled.
        last_hidden_state: Final-layer per-patch hidden states of shape
            ``(batch, num_patches + 1, hidden_size)`` (the leading slot
            is the optional CLS / pooled patch).
        hidden_states: Per-layer hidden states (length
            ``num_hidden_layers + 1``) when ``output_hidden_states`` is
            requested.
        attentions: Per-layer attention weights when
            ``output_attentions`` is requested.
    """

    image_embeds: Array | None = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class SiglipTextModelOutput(ModelOutput):
    """Output bundle returned by :class:`SiglipTextModel`.

    Attributes:
        text_embeds: Pooled text embedding of shape
            ``(batch, projection_dim)`` produced by the text projection
            head; ``None`` when projection is disabled.
        last_hidden_state: Final-layer per-token hidden states of shape
            ``(batch, seq_len, hidden_size)``.
        hidden_states: Per-layer hidden states (length
            ``num_hidden_layers + 1``) when ``output_hidden_states`` is
            requested.
        attentions: Per-layer attention weights when
            ``output_attentions`` is requested.
    """

    text_embeds: Array | None = None
    last_hidden_state: Array = None
    hidden_states: tuple[Array, ...] | None = None
    attentions: tuple[Array, ...] | None = None


@auto_pytree
class SiglipImageClassifierOutput(ImageClassifierOutput):
    """Image-classification output including logits and optional supervised loss.

    Attributes:
        logits: Per-image classification or regression scores.
        loss: Scalar supervised loss when labels are provided.
    """

    logits: Array | None = None
    loss: Array | None = None


@auto_pytree
class SiglipOutput(ModelOutput):
    """Output bundle for the dual-tower contrastive SigLIP model.

    Holds the per-pair logits (image→text and text→image), the
    individual normalised embeddings used to derive them, and the raw
    per-tower outputs in case downstream code needs hidden states or
    attention weights.

    Attributes:
        loss: Sigmoid contrastive loss when supervision is provided;
            ``None`` for inference-only forward passes.
        logits_per_image: Image→text similarity matrix of shape
            ``(batch, batch)``; entry ``[i, j]`` scores image ``i``
            against text ``j``.
        logits_per_text: Transposed companion of ``logits_per_image``
            ``(batch, batch)`` for the text→image direction.
        text_embeds: L2-normalised text embeddings of shape
            ``(batch, projection_dim)``.
        image_embeds: L2-normalised image embeddings of shape
            ``(batch, projection_dim)``.
        text_model_output: Raw output of the text tower (including
            hidden states / attentions when requested).
        vision_model_output: Raw output of the vision tower (same).
    """

    loss: Array | None = None
    logits_per_image: Array = None
    logits_per_text: Array = None
    text_embeds: Array = None
    image_embeds: Array = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple[tp.Any]:
        """Convert output to a tuple, recursively converting sub-model outputs.

        Returns:
            tuple: All output fields as a tuple, with text_model_output and
                vision_model_output recursively converted to tuples.
        """
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


class SiglipVisionEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Vision embeddings module for SigLIP models.

    Converts image pixel values into patch embeddings with position encodings
    for vision transformer processing. Unlike CLIP, SigLIP does not use a class token.
    """

    def __init__(
        self,
        config: SiglipVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP vision embeddings.

        Args:
            config (SiglipVisionConfig): Vision model configuration with embedding parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.position_embedding = Embed(
                self.num_positions,
                self.embed_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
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
        """Interpolate position embeddings for different image sizes.

        Args:
            embeddings: Patch embeddings of shape (batch_size, num_patches, embed_dim).
            height: Original image height in pixels.
            width: Original image width in pixels.

        Returns:
            Interpolated position embeddings matching the number of patches.
        """
        num_patches = embeddings.shape[1]
        num_positions = self.position_embedding.weight.shape[0]
        if num_patches == num_positions and height == width:
            return self.position_embedding(
                jnp.arange(
                    self.num_positions,
                    dtype="i4",
                ).reshape(1, -1)
            )
        patch_pos_embed = jnp.asarray(self.position_embedding.weight.value)

        dim = embeddings.shape[-1]
        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = int(num_positions**0.5)

        patch_pos_embed = jnp.reshape(patch_pos_embed, (sqrt_num_positions, sqrt_num_positions, dim))
        # HF: F.interpolate(mode="bicubic", align_corners=False) — torch's cubic
        # kernel (A=-0.75, no antialias), not jax.image.resize's.
        patch_pos_embed = torch_bicubic_resize(patch_pos_embed, new_height, new_width)

        return jnp.reshape(patch_pos_embed, (1, -1, dim))

    def forward(self, pixel_values: Array, interpolate_pos_encoding=False):
        """Create vision embeddings from pixel values.

        Args:
            pixel_values: Input pixel values of shape (batch_size, channels, height, width).
            interpolate_pos_encoding: Whether to interpolate position embeddings for
                different image resolutions. Defaults to False.

        Returns:
            Patch embeddings with position encodings of shape
            (batch_size, num_patches, hidden_size).
        """
        _, _, height, width = pixel_values.shape
        pixel_values = pixel_values.transpose(0, 2, 3, 1).astype(self.dtype)
        # Conv2d stores parameters in param_dtype; cast temporary operands only,
        # preserving checkpoint leaves while keeping activation computation in dtype.
        patch_embeds = spx.functional.conv(
            pixel_values,
            self.patch_embedding.weight.value.astype(self.dtype),
            self.patch_embedding.bias.value.astype(self.dtype),
            stride=self.patch_embedding.stride,
            padding=self.patch_embedding.padding,
            precision=self.patch_embedding.precision,
        ).transpose(0, 3, 1, 2)

        embeddings = jnp.reshape(patch_embeds, (*patch_embeds.shape[:2], -1))
        embeddings = jnp.transpose(embeddings, (0, 2, 1))
        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate(embeddings, height, width).astype(self.dtype)
        else:
            embeddings = embeddings + self.position_embedding(jnp.arange(self.num_positions, dtype="i4").reshape(1, -1))
        return checkpoint_name(embeddings, "embeddings")


class SiglipTextEmbeddings(EasyDeLLayerStackMixin, spx.Module):
    """Text embeddings module for SigLIP models.

    Combines token embeddings and position embeddings for text
    transformer processing in the SigLIP architecture.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP text embeddings.

        Args:
            config (SiglipTextConfig): Text model configuration with embedding parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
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
        """Create text embeddings from token IDs.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            position_ids: Position indices of shape (batch_size, sequence_length).
                Auto-generated if not provided.
            inputs_embeds: Pre-computed token embeddings. If provided, input_ids is ignored.

        Returns:
            Combined token and position embeddings of shape
            (batch_size, sequence_length, hidden_size).

        Raises:
            ValueError: If sequence length exceeds max_position_embeddings.
        """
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

        position_embeddings = self.position_embedding(position_ids)
        embeddings = inputs_embeds + position_embeddings

        return checkpoint_name(embeddings, "embeddings")


class SiglipAttention(AttentionModule):
    """Multi-head attention module for SigLIP models.

    Implements bidirectional self-attention for both text and vision
    encoders in the SigLIP architecture.
    """

    def __init__(
        self,
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP attention layer.

        Args:
            config: Model configuration with attention parameters (hidden_size,
                num_attention_heads, attention_dropout).
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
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
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`:"
                f" {self.num_heads})."
            )

        self.dropout = config.attention_dropout
        linear_class = partial(
            ColumnParallelLinear,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )
        qkv_layout = dense_qkv_layout(self.embed_dim, self.embed_dim)
        self.qkv_proj = linear_class(self.embed_dim, qkv_layout.segment_sizes, layout=qkv_layout)
        self.out_proj = linear_class(self.embed_dim, self.embed_dim)

        self.causal = False
        self.attention_performer = FlexibleAttentionModule(
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            rngs=rngs,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,  # Vision/text encoder doesn't need KV cache
        )

    @property
    def reform_param(self):
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ):
        """Apply multi-head self-attention.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_dim).
            mask_info: Attention mask information for masking padded positions.
            output_attentions: Whether to return attention weights. Defaults to False.

        Returns:
            AttentionLayerOutput containing attention output and optional attention weights.
        """
        qkv = checkpoint_name(self.qkv_proj(hidden_states), "attn_qkv")
        query, key, value = self.qkv_proj.split(qkv, config=self.config)

        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        attentions = run_dense_encoder_attention(
            self.attention_performer,
            query_states=query,
            key_states=key,
            value_states=value,
            mask_info=mask_info,
            causal=self.causal,
            output_attentions=output_attentions,
            precision=self.precision,
        )

        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))
        attn_output = checkpoint_name(self.out_proj(attn_output), "attn_output")
        attn_output = self.shard_attention_prod(attn_output)

        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
        )


class SiglipMLP(spx.Module):
    """Multi-Layer Perceptron module for SigLIP models.

    Implements the feedforward network with configurable activation function
    for both text and vision encoders in the SigLIP architecture.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP MLP block.

        Args:
            config (SiglipTextConfig): Model configuration with MLP parameters
                (hidden_size, intermediate_size, hidden_act).
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.activation_fn = ACT2FN[config.hidden_act]
        linear_class = partial(
            ColumnParallelLinear,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(0.01),
        )
        self.fc1 = linear_class(config.hidden_size, config.intermediate_size)
        self.fc2 = linear_class(config.intermediate_size, config.hidden_size)

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply feedforward transformation.

        Args:
            hidden_states: Input tensor of shape (batch, seq_len, hidden_dim).

        Returns:
            Transformed hidden states of shape (batch, seq_len, hidden_dim).
        """
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        hidden_states = checkpoint_name(self.fc1(hidden_states), "mlp_up")
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = checkpoint_name(self.fc2(hidden_states), "mlp_down")
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(hidden_states, "mlp_output")


class SiglipEncoderLayer(spx.Module):
    """Single encoder layer for SigLIP models.

    Combines multi-head self-attention and feedforward networks with
    layer normalization and residual connections using pre-norm architecture.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP encoder layer.

        Args:
            config (SiglipTextConfig): Model configuration with layer parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.self_attn = SiglipAttention(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.layer_norm1 = LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp = SiglipMLP(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.layer_norm2 = LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
    ):
        """Forward pass through the encoder layer.

        Applies pre-normalization architecture: x + attn(norm(x)) followed by x + mlp(norm(x)).

        Args:
            hidden_states: Input tensor of shape (batch_size, sequence_length, hidden_dim).
            mask_info: Attention mask information for masking positions.
            output_attentions: Whether to return attention weights. Defaults to False.

        Returns:
            EncoderLayerOutput containing hidden states and optional attention weights.
        """
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        attn_outputs = self.self_attn(
            hidden_states=hidden_states,
            mask_info=mask_info,
            output_attentions=output_attentions,
        )
        hidden_states = attn_outputs.attention_output
        hidden_states = checkpoint_name(residual + hidden_states, "residual")

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        if self.config.use_scan_mlp:
            hidden_states = blockwise_ffn(
                self.mlp,
                hidden_states,
                self.config.scan_mlp_chunk_size,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = checkpoint_name(residual + hidden_states, "residual")
        hidden_states = checkpoint_name(hidden_states, "layer_output")

        return EncoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
        )


class SiglipEncoder(EasyDeLLayerStackMixin, spx.Module):
    """Transformer encoder for SigLIP models.

    Stacks multiple SiglipEncoderLayer instances to form the complete
    encoder for either text or vision processing.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP encoder.

        Args:
            config (SiglipTextConfig): Model configuration with encoder parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        remat_layer_block = auto_remat(
            SiglipEncoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for _ in range(config.num_hidden_layers):
            with self.assign_layer_stage(_, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_layer_block(
                        config=config,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

    def forward(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ):
        """Forward pass through all encoder layers.

        Args:
            inputs_embeds: Input embeddings of shape (batch_size, sequence_length, hidden_dim).
            mask_info: Attention mask information. Defaults to None.
            output_attentions: Whether to return attention weights from all layers.
                Defaults to False.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to False.

        Returns:
            BaseModelOutput containing last hidden state, optional all hidden states,
            and optional attention weights.
        """
        hidden_states = inputs_embeds
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None

        def _layer_loop(layer, carry):
            """Apply a single transformer layer inside the layer-stack scan.

            Body of ``self.layers.scan``; runs ``layer`` on the current
            hidden states, optionally accumulates per-layer hidden states
            / attention weights, and returns the updated carry tuple.
            """
            hidden_states, all_hidden_states, all_attentions, idx = carry
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    output_attentions=output_attentions,
                )
            hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)

            if output_attentions:
                all_attentions += (layer_outputs.attention_weight,)

            return hidden_states, all_hidden_states, all_attentions, idx + 1

        hidden_states, all_hidden_states, all_attentions, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, all_hidden_states, all_attentions, 0),
            trace=output_hidden_states
            or output_attentions
            or not self.config.scan_layers
            or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs(),
        )
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


class SiglipTextTransformer(EasyDeLBaseModule):
    """Text transformer encoder for SigLIP models.

    Processes text tokens through embeddings, multiple encoder layers,
    and final layer normalization with a projection head to produce
    text representations for contrastive learning.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP text transformer.

        Args:
            config (SiglipTextConfig): Text model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        embed_dim = config.hidden_size
        self.embeddings = SiglipTextEmbeddings(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.encoder = SiglipEncoder(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.final_layer_norm = LayerNorm(
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.head = ColumnParallelLinear(
            embed_dim,
            config.projection_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        output_attentions: bool | None = False,
        output_hidden_states: bool | None = False,
    ):
        """Forward pass through the text transformer.

        Processes text tokens through embeddings, encoder layers, and produces
        pooled output from the last token position with a projection head.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            mask_info: Attention mask information for masking padded tokens.
            position_ids: Position indices of shape (batch_size, sequence_length).
            output_attentions: Whether to return attention weights. Defaults to False.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to False.

        Returns:
            BaseModelOutputWithPooling containing last hidden state, pooled output,
            optional hidden states, and optional attention weights.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        input_shape = input_ids.shape
        input_ids = input_ids.reshape(-1, input_shape[-1])
        hidden_states = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
        )

        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            mask_info=mask_info,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = checkpoint_name(self.final_layer_norm(last_hidden_state), "model_output")
        pooled_output = last_hidden_state[:, -1, :]
        pooled_output = checkpoint_name(self.head(pooled_output), "text_projection_output")

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        """
        return self

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        This is an encoder-only model.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This model has a projection head, not a language model head.
        """
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.embeddings


@register_module(TaskType.BASE_MODULE, config=SiglipTextConfig, model_type="siglip_text_model")
class SiglipTextModel(EasyDeLBaseModule):
    """SigLIP text model outputting raw hidden states.

    A bare transformer encoder for text that produces embeddings without
    any task-specific head, suitable for use in contrastive learning.
    """

    # transformers >= 5.13 flattened ``text_model`` out of the standalone HF
    # class (see transformers' checkpoint-conversion mapping for
    # ``SiglipTextModel``); EasyDeL keeps the wrapper, so conversion re-inserts
    # this prefix into new-layout state-dict keys.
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
        """Initialize SigLIP text model.

        Args:
            config (SiglipTextConfig): Text model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.text_model = SiglipTextTransformer(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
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
        """Forward pass through the SigLIP text model.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            attention_mask: Boolean mask of shape (batch_size, sequence_length) indicating
                which tokens to attend to. Auto-generated if not provided.
            mask_info: Pre-computed attention mask information. Overrides attention_mask if provided.
            position_ids: Position indices of shape (batch_size, sequence_length).
                Auto-generated if not provided.
            output_attentions: Whether to return attention weights. Defaults to config value.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config value.
            return_embeds: Return a ``SiglipTextModelOutput`` with the projected
                ``text_embeds`` field instead of the default pooling output.

        Returns:
            BaseModelOutputWithPooling containing last hidden state, pooled output,
            optional hidden states, and optional attention weights. When
            ``return_embeds=True``, returns ``SiglipTextModelOutput`` instead.

        Raises:
            ValueError: If input_ids is not provided.
        """
        if input_ids is None:
            raise ValueError("`input_ids` must be provided.")

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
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
        """
        Returns the encoder part of the model's graph definition.
        """
        return self.text_model

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        This is an encoder-only model.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This model has a projection head, not a language model head.
        """
        raise NotImplementedError("This model has a projection head, not a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.text_model.embeddings


class SiglipVisionTransformer(EasyDeLBaseModule):
    """Vision transformer encoder for SigLIP models.

    Processes images through patch embeddings, multiple encoder layers with
    bidirectional attention, and layer normalization with an optional
    multi-head attention pooling head to produce vision representations.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP vision transformer.

        Args:
            config (SiglipVisionConfig): Vision model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.encoder = SiglipEncoder(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.post_layernorm = LayerNorm(
            embed_dim,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.use_head = True if not hasattr(config, "vision_use_head") else config.vision_use_head
        if self.use_head:
            self.head = SiglipMultiheadAttentionPoolingHead(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

    def forward(
        self,
        pixel_values,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool | None = False,
    ) -> tuple | BaseModelOutputWithPooling:
        """Forward pass through the vision transformer.

        Processes images through patch embeddings, encoder layers, post-layer norm,
        and produces pooled output using multi-head attention pooling.

        Args:
            pixel_values: Input pixel values of shape (batch_size, channels, height, width).
            output_attentions: Whether to return attention weights. Defaults to config value.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config value.
            interpolate_pos_encoding: Whether to interpolate position embeddings for
                different image resolutions. Defaults to False.

        Returns:
            BaseModelOutputWithPooling containing last hidden state, pooled output
            from attention pooling, optional hidden states, and optional attention weights.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        hidden_states = self.embeddings(
            pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = checkpoint_name(self.post_layernorm(last_hidden_state), "model_output")
        pooler_output = self.head(last_hidden_state) if self.use_head else None

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        """
        return self

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        This is an encoder-only model.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This vision model does not have a language model head.
        """
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.embeddings


class MultiheadAttention(spx.Module):
    """Multi-head attention module for SigLIP vision pooling.

    Implements standard multi-head attention without causal masking,
    used by the attention pooling head for aggregating patch representations.
    """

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
        """Initialize multi-head attention module.

        Args:
            embed_dim: Embedding dimension for the attention layer.
            num_heads: Number of attention heads.
            bias: Whether to include bias in projection layers. Defaults to True.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
            softmax_dtype: Attention score/softmax accumulation dtype, promoted
                to at least float32. Defaults to float32.
            config: Optional parent config supplying mesh, sharding, and
                ``attn_mechanism`` metadata for :class:`FlexibleAttentionModule`.

        Raises:
            ValueError: If embed_dim or num_heads is non-positive.
            AssertionError: If embed_dim is not divisible by num_heads.
        """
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

        # Stored transposed relative to torch's ``(3 * embed_dim, embed_dim)``
        # ``in_proj_weight``: the generic HF converter transposes every 2-D
        # ``*weight`` leaf, and ``forward`` computes ``x @ w`` per q/k/v slice.
        self.in_proj_weight = ArrayParam.bound(
            shape=(embed_dim, embed_dim * 3),
            dtype=param_dtype,
            init_method="xavier_uniform",
            key=rngs.param,
        )
        self.in_proj_bias = ArrayParam.bound(
            shape=(3 * embed_dim,),
            dtype=param_dtype,
            init_method="zeros",
            key=rngs.param,
        )
        self.out_proj = RowParallelLinear(
            embed_dim,
            embed_dim,
            use_bias=bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        query: Array,
        key: Array,
        value: Array,
    ):
        """Apply multi-head attention.

        Args:
            query: Query tensor of shape (batch_size, query_len, embed_dim).
            key: Key tensor of shape (batch_size, key_len, embed_dim).
            value: Value tensor of shape (batch_size, key_len, embed_dim).

        Returns:
            Attention output of shape (batch_size, query_len, embed_dim).
        """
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
        attentions = run_dense_encoder_attention(
            self.attention_performer,
            query_states=qout,
            key_states=kout,
            value_states=vout,
            mask_info=mask_info,
            causal=False,
            precision=self.precision,
            compute_dtype=self.dtype,
        )
        attn = attentions.attention_outputs

        attn_output = checkpoint_name(self.out_proj(attn.reshape(qbs, qss, qds)), "attn_output")
        attn_output = apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.partition_manager,
        )
        return attn_output


class SiglipMultiheadAttentionPoolingHead(spx.Module):
    """Multi-head attention pooling head for SigLIP vision model.

    Uses a learned probe token to attend over all patch representations,
    producing a single pooled representation followed by MLP refinement.
    This is SigLIP's approach to aggregating patch-level features into
    image-level representations.
    """

    def __init__(
        self,
        config: SiglipTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize attention pooling head.

        Args:
            config (SiglipVisionConfig): Vision model configuration with pooling parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.probe = ArrayParam.bound(
            shape=(1, 1, config.hidden_size),
            dtype=param_dtype,
            init_method="normal",
            key=rngs.param,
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
            config.hidden_size,
            epsilon=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.mlp = SiglipMLP(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, hidden_state):
        """Apply attention pooling over patch representations.

        Args:
            hidden_state: Patch representations of shape (batch_size, num_patches, hidden_size).

        Returns:
            Pooled representation of shape (batch_size, hidden_size).
        """
        batch_size = hidden_state.shape[0]
        probe = self.probe.value.repeat(batch_size, 0)
        hidden_state = self.attention(probe, hidden_state, hidden_state)
        hidden_state = apply_logical_sharding(
            hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        residual = hidden_state
        hidden_state = self.layernorm(hidden_state)
        hidden_state = checkpoint_name(residual + self.mlp(hidden_state), "residual")
        hidden_state = apply_logical_sharding(
            hidden_state,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return hidden_state[:, 0]


@register_module(TaskType.BASE_VISION, config=SiglipVisionConfig, model_type="siglip_vision_model")
class SiglipVisionModel(EasyDeLBaseModule):
    """SigLIP vision model outputting raw hidden states.

    A bare vision transformer that processes images and produces embeddings
    without any task-specific head, suitable for use in contrastive learning.
    """

    # transformers >= 5.13 flattened ``vision_model`` out of the standalone HF
    # class (see transformers' checkpoint-conversion mapping for
    # ``SiglipVisionModel``); EasyDeL keeps the wrapper, so conversion
    # re-inserts this prefix into new-layout state-dict keys.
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
        """Initialize SigLIP vision model.

        Args:
            config (SiglipVisionConfig): Vision model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.vision_model = SiglipVisionTransformer(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        pixel_values,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
        return_embeds: bool = False,
    ) -> tuple | BaseModelOutputWithPooling | SiglipVisionModelOutput:
        """Forward pass through the SigLIP vision model.

        Args:
            pixel_values: Input pixel values of shape (batch_size, channels, height, width).
            output_attentions: Whether to return attention weights. Defaults to config value.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config value.
            interpolate_pos_encoding: Whether to interpolate position embeddings for
                different image resolutions. Defaults to False.
            return_embeds: Return a ``SiglipVisionModelOutput`` with normalized
                contrastive ``image_embeds`` instead of the default pooling output.

        Returns:
            BaseModelOutputWithPooling containing last hidden state, pooled output,
            optional hidden states, and optional attention weights. When
            ``return_embeds=True``, returns ``SiglipVisionModelOutput`` instead.
        """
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
        """
        Returns the encoder part of the model's graph definition.
        """
        return self.vision_model

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        This is an encoder-only model.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This vision model does not have a language model head.
        """
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.vision_model.embeddings


@register_module(TaskType.BASE_MODULE, config=SiglipConfig, model_type="siglip")
class SiglipModel(EasyDeLBaseModule):
    """Sigmoid Language-Image Pre-training (SigLIP) model.

    Combines text and vision encoders with sigmoid loss for contrastive
    learning. Unlike CLIP, SigLIP uses a sigmoid loss function instead
    of softmax, enabling more efficient batch-level contrastive learning.
    """

    def __init__(
        self,
        config: SiglipConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP model.

        Args:
            config (SiglipConfig): Combined text and vision configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.

        Raises:
            TypeError: If config.get_text_config() is not SiglipTextConfig or
                config.vision_config is not SiglipVisionConfig.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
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

        text_config = config.get_text_config()
        vision_config = config.vision_config

        text_model = SiglipTextModel(
            text_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        vision_model = SiglipVisionModel(
            vision_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.text_model = text_model.text_model
        self.vision_model = vision_model.vision_model

        self.logit_scale = ArrayParam.bound(
            shape=(1,),
            dtype=param_dtype,
            init_method="normal",
            key=rngs.param,
        )
        self.logit_bias = ArrayParam.bound(
            shape=(1,),
            dtype=param_dtype,
            init_method="normal",
            key=rngs.param,
        )

    def get_text_features(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> Array:
        """Extract text features from input tokens.

        Processes text through the text encoder and returns the pooled output
        from the projection head.

        Args:
            input_ids: Input token IDs of shape (batch_size, sequence_length).
            attention_mask: Boolean mask indicating tokens to attend to.
            mask_info: Pre-computed mask information.
            position_ids: Position indices for tokens.
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return hidden states from all layers.

        Returns:
            Pooled text features of shape (batch_size, projection_size).
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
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

        pooled_output = text_outputs[1]

        return pooled_output

    def get_image_features(
        self,
        pixel_values: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> Array:
        """Extract image features from pixel values.

        Processes images through the vision encoder and returns the pooled output
        from the attention pooling head.

        Args:
            pixel_values: Input pixel values of shape (batch_size, channels, height, width).
            output_attentions: Whether to return attention weights.
            output_hidden_states: Whether to return hidden states from all layers.
            interpolate_pos_encoding: Whether to interpolate position embeddings.

        Returns:
            Pooled image features of shape (batch_size, hidden_size).
        """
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

        pooled_output = vision_outputs[1]

        return pooled_output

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
        """Performs forward pass through SigLIP's dual-encoder architecture.

        Processes images through the vision transformer and text through the text transformer,
        normalizes both embeddings, and computes sigmoid-based contrastive similarity logits
        between all image-text pairs in the batch.

        Args:
            input_ids: Text token IDs of shape (batch_size, sequence_length). Tokenized text
                inputs for the text encoder.
            pixel_values: Image pixel values of shape (batch_size, channels, height, width).
                Preprocessed images for the vision encoder.
            attention_mask: Boolean mask of shape (batch_size, sequence_length) for text,
                indicating which tokens to attend to.
            mask_info: Pre-computed mask information for text. If provided, overrides
                `attention_mask`.
            position_ids: Explicit position indices of shape (batch_size, sequence_length)
                for text. Auto-generated if not provided.
            return_loss: Whether to compute and return the contrastive loss.
            output_attentions: Whether to return attention weights from vision and text encoders.
            output_hidden_states: Whether to return hidden states from all layers of both encoders.
            interpolate_pos_encoding: Whether to interpolate position embeddings for
                different image resolutions.

        Returns:
            SiglipOutput containing:
                - loss: Sigmoid contrastive loss if return_loss is True
                - logits_per_image: Similarity scores of shape (batch, batch)
                - logits_per_text: Similarity scores of shape (batch, batch)
                - text_embeds: L2-normalized text embeddings
                - image_embeds: L2-normalized image embeddings
                - text_model_output: Full output from text encoder
                - vision_model_output: Full output from vision encoder
        """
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

        image_embeds = image_embeds / jnp.linalg.norm(
            image_embeds,
            ord=2,
            axis=-1,
            keepdims=True,
        )
        text_embeds = text_embeds / jnp.linalg.norm(
            text_embeds,
            ord=2,
            axis=-1,
            keepdims=True,
        )

        logits_per_text = jnp.matmul(text_embeds, image_embeds.T)

        logit_scale, logit_bias = (self.logit_scale, self.logit_bias)
        logits_per_text = logits_per_text * jnp.exp(logit_scale) + logit_bias

        logits_per_image = logits_per_text.T

        loss = None
        if return_loss:
            m1_diag1 = -jnp.ones_like(logits_per_text) + 2 * jnp.eye(logits_per_text.shape[0])
            loglik = jax.nn.log_sigmoid(m1_diag1 * logits_per_text)
            nll = -jnp.sum(loglik, axis=-1)
            loss = nll.mean()

        return SiglipOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        The vision tower acts as the encoder in this multi-modal setup.
        """
        return self.vision_model

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        The text model acts as the decoder in this multi-modal setup.
        """
        return self.text_model

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This model does not have a traditional language model head, but a projection head.
        """
        raise NotImplementedError("This model does not have a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the text model.
        """
        return self.text_model.embeddings


@register_module(TaskType.IMAGE_CLASSIFICATION, config=SiglipConfig, model_type="siglip")
class SiglipForImageClassification(BaseImageClassificationModule[SiglipVisionModel, SiglipConfig]):  # type: ignore
    """SigLIP vision model with image classification head.

    Extends the SigLIP vision transformer with a linear classification layer
    on top of the mean-pooled patch embeddings for image classification tasks.
    """

    def __init__(
        self,
        config: SiglipConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize SigLIP for image classification.

        Args:
            config (SiglipConfig): Model configuration with vision_config and num_labels.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        vision_model = SiglipVisionModel(
            config.vision_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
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
        """Forward pass for image classification.

        Args:
            pixel_values: Input pixel values of shape (batch_size, channels, height, width).
            labels: Ground truth labels. Integer class indices use cross-entropy,
                floating-point multi-label targets use binary cross-entropy, and
                ``num_labels == 1`` uses mean squared error. ``config.problem_type``
                can explicitly select the loss.
            output_attentions: Whether to return attention weights. Defaults to config value.
            output_hidden_states: Whether to return hidden states from all layers.
                Defaults to config value.
            interpolate_pos_encoding: Whether to interpolate position embeddings for
                different image resolutions.

        Returns:
            ImageClassifierOutput containing classification logits, optional hidden states,
            and optional attention weights.
        """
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

        sequence_output = outputs[0]

        logits = jnp.mean(sequence_output, axis=1)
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
                targets = labels.astype(jnp.float32).reshape(scores.shape)
                loss = jnp.mean(jnp.square(scores - targets))
            elif problem_type == "single_label_classification":
                targets = labels.astype(jnp.int32).reshape(-1, 1)
                loss = -jnp.take_along_axis(jax.nn.log_softmax(scores, axis=-1), targets, axis=-1).mean()
            elif problem_type == "multi_label_classification":
                targets = labels.astype(jnp.float32)
                loss = jnp.mean(jax.nn.softplus(scores) - scores * targets)
            else:
                raise ValueError(f"Unsupported problem_type: {problem_type!r}")

        return SiglipImageClassifierOutput(
            logits=logits,
            loss=loss,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def get_encoder(self):
        """
        Returns the encoder part of the model's graph definition.
        """
        return self.vision_model

    def get_decoder(self):
        """
        Returns the decoder part of the model's graph definition.
        This is an encoder-only model for classification.
        """
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """
        Returns the language model head of the module.
        This model has an image classification head, not a language model head.
        """
        raise NotImplementedError("This model has an image classification head, not a language model head.")

    def get_embedding(self):
        """
        Returns the embedding layer of the module.
        """
        return self.base_model.get_embedding()

    def get_task_head(self):
        """Return the image-classification head.

        Returns:
            spx.Module: The :attr:`classifier` linear layer that maps
            the pooled image embedding to ``num_labels`` class logits.
            Distinct from ``image_embeds`` produced by the contrastive
            projection: this head is fine-tuned independently for
            classification.
        """
        return self.classifier
