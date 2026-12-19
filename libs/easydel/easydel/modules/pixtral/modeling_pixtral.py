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
"""Pixtral variable-resolution vision encoder with 2-D axial RoPE for EasyDeL."""

import functools

import jax
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types, nn
from spectrax.functional import conv

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import AttentionLayerOutput, BaseModelOutput, DecoderLayerOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers import ColumnParallelLinear, RMSNorm, RowParallelLinear, dense_qkv_layout
from easydel.layers.attention import AttentionModule, FlexibleAttentionModule
from easydel.layers.mlp import GatedMLP
from easydel.layers.rotary import AxialVisionRotaryEmbedding, apply_rope_split_half
from easydel.modules._base.vision_module import BaseViTEncoder

from .pixtral_configuration import PixtralVisionConfig


def position_ids_in_meshgrid(patch_embeds_list, max_width):
    """Compute flattened 1-D grid position indices for a list of 2-D patch feature maps."""
    positions = []
    for patch in patch_embeds_list:
        height, width = patch.shape[-2:]
        mesh = jnp.meshgrid(jnp.arange(height), jnp.arange(width), indexing="ij")
        h_grid, v_grid = jnp.stack(mesh, axis=-1).reshape(-1, 2).T
        positions.append(h_grid * max_width + v_grid)
    return jnp.concatenate(positions)


def generate_block_segment_ids(patch_embeds_list, tensor):
    """Build per-patch image segment IDs for block-diagonal multi-image attention."""
    seq_len = tensor.shape[1]
    block_end_idx = jnp.cumsum(jnp.asarray(patch_embeds_list, dtype=jnp.int32))
    positions = jnp.arange(seq_len, dtype=jnp.int32)
    block_ids = jnp.sum(positions[:, None] >= block_end_idx[None, :], axis=-1).astype(jnp.int32)
    return jnp.broadcast_to(block_ids[None, :], (tensor.shape[0], seq_len))


@auto_pytree
class PixtralVisionModelOutput(BaseModelOutput):
    """Vision features with explicit geometry metadata for fixed-capacity compiled outputs."""

    patch_attention_mask: Array | None = None
    patch_lengths: Array | None = None
    patch_grid_sizes: Array | None = None


def _concrete_image_sizes(image_sizes) -> list[tuple[int, int]] | None:
    """Return host crop sizes, or ``None`` when traced to select runtime masked packing."""
    if image_sizes is None:
        return None
    try:
        sizes = np.asarray(jax.device_get(image_sizes))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return None
    return [(int(h), int(w)) for h, w in sizes.reshape(-1, 2)]


def compute_frequencies(dim: int, max_patches_per_side: int, theta: float = 10000.0):
    """Compute 2-D axial RoPE frequencies of shape ``(max_patches_per_side**2, dim)``."""
    rope = AxialVisionRotaryEmbedding(
        dim=dim,
        num_axes=2,
        theta=theta,
        axis_freq_layout="even_odd",
        interleave_axes=False,
        axis_order=("h", "w"),
    )
    return rope.grid_angles([(max_patches_per_side, max_patches_per_side)], double=True)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=0):
    """Apply split-half rotary position embeddings to Pixtral ``[B, S, H, D]`` Q/K tensors."""
    del position_ids
    if cos.ndim == 2:
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    elif cos.ndim == 3:
        cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    else:
        cos, sin = jnp.expand_dims(cos, axis=unsqueeze_dim), jnp.expand_dims(sin, axis=unsqueeze_dim)
    return (
        apply_rope_split_half(q, cos, sin, unsqueeze_dim=None),
        apply_rope_split_half(k, cos, sin, unsqueeze_dim=None),
    )


class PixtralMLP(GatedMLP):
    """Gated SwiGLU feed-forward block for Pixtral vision layers."""


class PixtralAttention(AttentionModule):
    """Bidirectional multi-head self-attention with 2-D axial RoPE for Pixtral."""

    def __init__(
        self,
        config: PixtralVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize fused-QKV Pixtral vision attention."""
        super().__init__(config=config)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.hidden_size = config.hidden_size
        self.head_dim = self.config.head_dim

        qkv_dim = config.num_attention_heads * self.head_dim
        qkv_layout = dense_qkv_layout(qkv_dim, qkv_dim)
        kernel_init = jax.nn.initializers.normal(config.initializer_range)
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
            layout=qkv_layout,
        )
        self.o_proj = RowParallelLinear(
            qkv_dim,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=kernel_init,
            precision=precision,
            rngs=rngs,
        )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
            requires_cache=False,
        )

    @property
    def reform_param(self):
        """Return HF split/fuse checkpoint rules for fused ``qkv_proj``."""
        return self.qkv_proj.build_reform_param("qkv_proj", config=self.config)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> AttentionLayerOutput:
        """Apply bidirectional multi-head self-attention with 2-D RoPE."""
        batch_size, sequence_length = hidden_states.shape[:2]
        qkv = checkpoint_name(self.qkv_proj(hidden_states), "attn_qkv")
        query_states, key_states, value_states = self.qkv_proj.split(qkv, config=self.config)
        shape = (batch_size, sequence_length, self.config.num_attention_heads, self.head_dim)
        query_states = query_states.reshape(shape)
        key_states = key_states.reshape(shape)
        value_states = value_states.reshape(shape)

        query_states, key_states = apply_rotary_pos_emb(
            q=query_states,
            k=key_states,
            cos=jnp.cos(frequencies),
            sin=jnp.sin(frequencies),
            position_ids=position_ids,
            unsqueeze_dim=0,
        )
        key_states, value_states, mask_info, init_attention_bias, cache_view, _ = self.concatenate(
            query=query_states,
            key=key_states,
            value=value_states,
            mask_info=mask_info,
            cache_view=None,
            cache_metadata=None,
        )
        attentions = self.attention_performer.forward(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mode=common_types.MODE_TRAIN,
            bias=None,
            cache_metadata=None,
            init_bias=init_attention_bias,
            mask_info=mask_info,
            causal=False,
            output_attentions=output_attentions,
            precision=self.precision,
        )
        attn_output = self.shard_attention_prod(self._merge_heads(attentions.attention_outputs))
        attn_output = self.shard_attention_prod(checkpoint_name(self.o_proj(attn_output), "attn_output"))
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attentions.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )


class PixtralBlock(spx.Module):
    """Pre-RMSNorm transformer block for Pixtral vision encoders."""

    def __init__(
        self,
        config: PixtralVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Pixtral vision transformer block."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.attention = PixtralAttention(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.feed_forward = PixtralMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.attention_norm = RMSNorm(dim=config.hidden_size, eps=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.ffn_norm = RMSNorm(dim=config.hidden_size, eps=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> DecoderLayerOutput:
        """Apply pre-RMSNorm attention and SwiGLU FFN with residuals."""
        residual = hidden_states
        attention_output = self.attention(
            self.attention_norm(hidden_states), mask_info, position_ids, output_attentions, frequencies
        )
        hidden_states = checkpoint_name(attention_output.attention_output + residual, "residual")
        ffd_inp = self.ffn_norm(hidden_states)
        ffn_out = (
            blockwise_ffn(self.feed_forward, ffd_inp, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.feed_forward(ffd_inp)
        )
        hidden_states = checkpoint_name(hidden_states + ffn_out, "layer_output")
        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attention_output.attention_weight,
            cache_view=attention_output.cache_view,
        )


class PixtralTransformer(BaseViTEncoder):
    """Scan-friendly Pixtral transformer stack keeping padded rows zeroed between blocks."""

    _layer_class = PixtralBlock
    _scan_scope = "vision"

    def forward(
        self,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"],
        position_embeddings: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
    ) -> BaseModelOutput:
        """Run all Pixtral blocks with 2-D RoPE and masked-padding sanitization."""
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=None, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        query_valid = (mask_info.q_segment_ids >= 0)[..., None]
        hidden_states = jnp.where(query_valid, inputs_embeds, 0)

        def _layer_loop(block, carry):
            hs, ah, aa, idx = carry
            if output_hidden_states:
                ah += (hs,)
            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = block(
                    hidden_states=hs,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    output_attentions=output_attentions,
                    frequencies=position_embeddings,
                )
            hs = jnp.where(query_valid, layer_outputs.hidden_states, 0)
            hs = self._mark_layer_stage_boundary(hs, idx, layers=self.layers)
            if output_attentions:
                aa += (layer_outputs.attention_weight,)
            return hs, ah, aa, idx + 1

        hidden_states, all_hidden_states, all_attentions, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, all_hidden_states, all_attentions, 0),
            trace=output_hidden_states
            or output_attentions
            or not self.config.scan_layers
            or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=None,
        )


class _PixtralPatchConv2d(nn.Conv2d):
    """Convolve in activation dtype while leaving parameter leaves in storage dtype."""

    def forward(self, x: Array, **_: object) -> Array:
        """Cast kernel/bias operands to ``x.dtype`` without mutating parameter leaves."""
        return conv(
            x,
            self.weight.value.astype(x.dtype),
            self.bias.value.astype(x.dtype) if self.use_bias else None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            precision=self.precision,
        )


@register_module(TaskType.BASE_VISION, config=PixtralVisionConfig, model_type="pixtral")
class PixtralVisionModel(EasyDeLBaseModule):
    """Pixtral variable-resolution vision encoder with 2-D axial RoPE."""

    def __init__(
        self,
        config: PixtralVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Pixtral vision encoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.patch_conv = _PixtralPatchConv2d(
            in_channels=config.num_channels,
            out_channels=config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.ln_pre = RMSNorm(config.hidden_size, eps=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.transformer = PixtralTransformer(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    @functools.cached_property
    def frequencies(self) -> Float[Array, "max_patches head_dim"]:
        """Precompute and cache 2-D axial RoPE frequencies for the maximum grid."""
        return compute_frequencies(
            dim=self.config.head_dim,
            theta=self.config.rope_theta,
            max_patches_per_side=self.config.image_size // self.config.patch_size,
        )

    def forward(
        self,
        pixel_values: list[Array],
        output_hidden_states: bool | None = None,
        output_attentions: bool | None = None,
        *args,
        image_sizes: Array | None = None,
        pad_to_max_patches: bool = False,
        **kwargs,
    ) -> PixtralVisionModelOutput:
        """Encode variable-resolution images into packed patch features and geometry metadata."""
        patch_embeds_list = [
            self.patch_conv(jnp.expand_dims(img, 0).astype(self.dtype).transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)
            for img in pixel_values
        ]
        concrete_sizes = _concrete_image_sizes(image_sizes)
        if image_sizes is not None and np.shape(image_sizes) != (len(patch_embeds_list), 2):
            raise ValueError("image_sizes must have shape (num_images, 2)")
        if concrete_sizes is not None:
            for image, (height, width) in zip(pixel_values, concrete_sizes, strict=True):
                if not (0 < height <= image.shape[-2]):
                    raise ValueError("image height must be positive and fit the padded pixel grid")
                if not (0 < width <= image.shape[-1]):
                    raise ValueError("image width must be positive and fit the padded pixel grid")
        if concrete_sizes is not None and not pad_to_max_patches:
            patch_size = self.config.patch_size
            patch_embeds_list = [
                p[..., : size[0] // patch_size, : size[1] // patch_size]
                for p, size in zip(patch_embeds_list, concrete_sizes, strict=True)
            ]
        grid_capacity = jnp.asarray([p.shape[-2:] for p in patch_embeds_list], dtype=jnp.int32)
        runtime_packing = image_sizes is not None and (concrete_sizes is None or pad_to_max_patches)
        patch_grid_sizes = (
            jnp.minimum(
                jnp.maximum(jnp.asarray(image_sizes, dtype=jnp.int32) // self.config.patch_size, 0), grid_capacity
            )
            if runtime_packing
            else grid_capacity
        )
        patch_lengths = jnp.prod(patch_grid_sizes, axis=-1)
        patch_valid = jnp.concatenate(
            [
                (
                    (jnp.arange(p.shape[-2])[:, None] < patch_grid_sizes[index, 0])
                    & (jnp.arange(p.shape[-1])[None, :] < patch_grid_sizes[index, 1])
                ).reshape(-1)
                for index, p in enumerate(patch_embeds_list)
            ]
        )
        patch_embeds = jnp.concatenate(
            [jnp.transpose(jnp.reshape(p, (p.shape[0], p.shape[1], -1)), (0, 2, 1)) for p in patch_embeds_list],
            axis=1,
        )
        position_ids = position_ids_in_meshgrid(
            patch_embeds_list, max_width=self.config.image_size // self.config.patch_size
        )
        segment_ids = generate_block_segment_ids([p.shape[-2] * p.shape[-1] for p in patch_embeds_list], patch_embeds)
        if runtime_packing:
            order = jnp.argsort(~patch_valid, stable=True)
            patch_embeds = patch_embeds[:, order]
            position_ids = position_ids[order]
            segment_ids = segment_ids[:, order]
            patch_valid = patch_valid[order]
        patch_attention_mask = patch_valid[None, :]
        segment_ids = jnp.where(patch_attention_mask, segment_ids, -1)
        patch_embeds = checkpoint_name(
            jnp.where(patch_attention_mask[..., None], self.ln_pre(patch_embeds), 0), "embeddings"
        )
        transformer_output = self.transformer(
            inputs_embeds=patch_embeds,
            mask_info=MaskInfo.from_segments(segment_ids),
            position_embeddings=self.frequencies[position_ids],
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        def mask_features(features):
            return jnp.where(patch_attention_mask[..., None], features, 0)

        return PixtralVisionModelOutput(
            last_hidden_state=checkpoint_name(mask_features(transformer_output.last_hidden_state), "model_output"),
            hidden_states=(
                tuple(mask_features(hidden) for hidden in transformer_output.hidden_states)
                if transformer_output.hidden_states is not None
                else None
            ),
            attentions=(
                tuple(
                    jnp.where(
                        patch_attention_mask[:, None, :, None] & patch_attention_mask[:, None, None, :], weights, 0
                    )
                    for weights in transformer_output.attentions
                )
                if transformer_output.attentions is not None
                else None
            ),
            patch_attention_mask=patch_attention_mask,
            patch_lengths=patch_lengths,
            patch_grid_sizes=patch_grid_sizes,
        )

    def get_encoder(self):
        """Return ``self`` as the vision encoder."""
        return self

    def get_decoder(self):
        """Raise ``NotImplementedError`` since Pixtral has no decoder."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise ``NotImplementedError`` since Pixtral has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the front-end patch convolution layer."""
        return self.patch_conv
