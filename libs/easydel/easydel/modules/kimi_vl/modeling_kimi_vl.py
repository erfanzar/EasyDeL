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
"""EasyDeL implementation of MoonshotAI Kimi-VL (MoonViT + DeepSeek-V3)."""

from __future__ import annotations

import typing
from collections.abc import Callable
from functools import cached_property

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn
from spectrax.functional import conv

from easydel.infra.base_module import EasyDeLLayerStackMixin
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import VLMCausalLMOutput
from easydel.infra.utils import auto_remat
from easydel.layers import ParallelLinear
from easydel.layers.attention import FlexibleAttentionModule
from easydel.layers.attention._unified import (
    cu_seqlens_to_mask_info,
    resolve_dense_encoder_attn_mechanism,
    run_dense_encoder_attention,
)
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import AxialVisionRotaryEmbedding, apply_rope_interleaved
from easydel.modules._base import BaseVisionLanguageModule, torch_bicubic_resize

from ..deepseek_v3.modeling_deepseek import DeepseekV3ForCausalLM
from .kimi_vl_configuration import KimiVLConfig, MoonViTConfig


def _apply_rope(xq: Array, xk: Array, freqs_cis: Array) -> tuple[Array, Array]:
    """Apply interleaved complex 2-D rotary position embeddings in float32."""
    cos = jnp.real(freqs_cis)[..., None, :]
    sin = jnp.imag(freqs_cis)[..., None, :]
    q_out = apply_rope_interleaved(xq.astype(jnp.float32), cos, sin)
    k_out = apply_rope_interleaved(xk.astype(jnp.float32), cos, sin)
    return q_out.astype(xq.dtype), k_out.astype(xk.dtype)


class Learnable2DInterpPosEmb(spx.Module):
    """Learnable 2-D positional embeddings with torch-exact bicubic interpolation."""

    def __init__(
        self,
        height: int,
        width: int,
        dim: int,
        interpolation_mode: jax.image.ResizeMethod = jax.image.ResizeMethod.CUBIC,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize learnable 2-D position embedding grid."""
        self.height = height
        self.width = width
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = spx.Parameter(jax.nn.initializers.normal()(rngs.parameters, (dim, width, height), param_dtype))
        self.dtype = dtype

    def forward(self, x: Array, grid_hws: Array) -> Array:
        """Interpolate and add 2-D position embeddings for each packed image grid."""
        pos_embs = []
        kernel = self.weight.value.astype(jnp.float32).transpose(2, 1, 0)
        for h, w in grid_hws:
            h, w = int(h), int(w)
            grid = kernel if (h, w) == (self.height, self.width) else torch_bicubic_resize(kernel, h, w)
            pos_embs.append(grid.reshape(-1, self.dim))
        return x + jnp.concatenate(pos_embs, axis=0).astype(x.dtype)


class _ComputeDtypeConv2d(nn.Conv2d):
    """Convolve in activation dtype without changing stored parameter leaves."""

    def forward(self, x: Array, **_: object) -> Array:
        """Cast weight/bias operands to ``x.dtype`` before convolution."""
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


class MoonVisionPatchEmbed(spx.Module):
    """Conv2d patch embedding followed by interpolated 2-D position embeddings."""

    def __init__(
        self,
        out_dim: int,
        in_dim: int = 3,
        patch_size: int = 14,
        pos_emb_height: int = 64,
        pos_emb_width: int = 64,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        partition_manager=None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize MoonViT patch embedding layer."""
        self.patch_size = patch_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dtype = dtype
        self.partition_manager = partition_manager
        self.proj = _ComputeDtypeConv2d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding="VALID",
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.pos_emb = Learnable2DInterpPosEmb(
            height=pos_emb_height,
            width=pos_emb_width,
            dim=out_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(self, pixel_values: Array, grid_hws: Array) -> Array:
        """Embed image patches and add interpolated 2-D position embeddings."""
        if pixel_values.ndim == 4:
            pixel_values = jnp.transpose(pixel_values, (0, 2, 3, 1))
        x = self.proj(pixel_values.astype(self.dtype)).reshape(pixel_values.shape[0], -1)
        x = checkpoint_name(self.pos_emb(x, grid_hws), "embeddings")
        x = apply_logical_sharding(
            x, dynamic_axes=common_types.HiddenStateSharding, partition_manager=self.partition_manager
        )
        return typing.cast(Array, x)


class Rope2DPosEmb(spx.Module):
    """Complex 2-D axial rotary position embedding table for MoonViT."""

    def __init__(self, dim: int, max_height: int, max_width: int, theta_base: float = 10000.0):
        """Initialize 2-D rotary position embedding."""
        if dim % 4 != 0:
            raise ValueError("dim must be divisible by 4")
        self.dim = dim
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

    @cached_property
    def freqs_cis(self) -> Array:
        """Precomputed complex frequency table of shape ``(max_height, max_width, dim // 2)``."""
        rope = AxialVisionRotaryEmbedding(
            dim=self.dim,
            num_axes=2,
            theta=self.theta_base,
            axis_freq_layout="shared",
            interleave_axes=True,
            axis_order=("w", "h"),
        )
        return rope.grid_complex([(self.max_height, self.max_width)]).reshape(self.max_height, self.max_width, -1)

    def get_freqs_cis(self, grid_hws: Array) -> Array:
        """Slice and concatenate complex frequencies for each image grid."""
        shapes = [(int(h), int(w)) for h, w in grid_hws]
        if not all(1 <= h <= self.max_height and 1 <= w <= self.max_width for h, w in shapes):
            raise ValueError(f"grid_hws out of range: {shapes} vs {(self.max_height, self.max_width)}")
        return jnp.concatenate([self.freqs_cis[:h, :w].reshape(-1, self.dim // 2) for h, w in shapes], axis=0)


class MLP2(spx.Module):
    """Two-layer feed-forward network (``fc0``, ``fc1``) for MoonViT blocks."""

    def __init__(
        self,
        dims: tuple[int, int, int],
        activation: Callable[[Array], Array],
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize two-layer MoonViT MLP."""
        in_dim, hidden_dim, out_dim = dims
        self.fc0 = ParallelLinear(
            in_dim, hidden_dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.fc1 = ParallelLinear(
            hidden_dim, out_dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.activation = activation

    def forward(self, x: Array) -> Array:
        """Apply ``fc1(activation(fc0(x)))``."""
        hidden_states = self.activation(checkpoint_name(self.fc0(x), "mlp_up"))
        return checkpoint_name(checkpoint_name(self.fc1(hidden_states), "mlp_down"), "mlp_output")


class MoonVitEncoderLayer(spx.Module):
    """Pre-LayerNorm MoonViT encoder block with packed 2-D RoPE attention."""

    def __init__(
        self,
        base_config: MoonViTConfig,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        activation: Callable[[Array], Array],
        attn_bias: bool = True,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MoonViT encoder layer."""
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads
        self.dtype = dtype
        self.norm0 = LayerNorm(hidden_dim, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.norm1 = LayerNorm(hidden_dim, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.mlp = MLP2(
            (hidden_dim, mlp_dim, hidden_dim),
            activation=activation,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.wqkv = ParallelLinear(
            hidden_dim,
            hidden_dim * 3,
            use_bias=attn_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.wo = ParallelLinear(
            hidden_dim,
            hidden_dim,
            use_bias=attn_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.attention_performer = FlexibleAttentionModule(
            rngs=rngs,
            base_config=base_config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(base_config),
            requires_cache=False,
        )

    def _attention(self, x: Array, cu_seqlens: Array, rope_freqs_cis: Array) -> Array:
        """Apply packed block-diagonal multi-head self-attention with 2-D RoPE."""
        seq_length = x.shape[0]
        qkv = checkpoint_name(self.wqkv(x), "attn_qkv").reshape(seq_length, 3, self.num_heads, self.head_dim)
        q, k = _apply_rope(qkv[:, 0], qkv[:, 1], rope_freqs_cis)
        v = qkv[:, 2]
        attn_out = run_dense_encoder_attention(
            self.attention_performer,
            query_states=q[None, :, :, :],
            key_states=k[None, :, :, :],
            value_states=v[None, :, :, :],
            mask_info=cu_seqlens_to_mask_info(cu_seqlens, seq_length),
            causal=False,
        ).attention_outputs
        return checkpoint_name(self.wo(attn_out.squeeze(0).reshape(seq_length, -1)), "attn_output")

    def forward(self, hidden_states: Array, cu_seqlens: Array, rope_freqs_cis: Array) -> Array:
        """Apply pre-norm attention and MLP residuals."""
        hidden_states = checkpoint_name(
            hidden_states + self._attention(self.norm0(hidden_states), cu_seqlens, rope_freqs_cis),
            "residual",
        )
        hidden_states = checkpoint_name(hidden_states + self.mlp(self.norm1(hidden_states)), "residual")
        return checkpoint_name(hidden_states, "layer_output")


class MoonVitEncoder(EasyDeLLayerStackMixin, spx.Module):
    """Packed-sequence MoonViT encoder stack with 2-D RoPE."""

    def __init__(
        self,
        base_config: MoonViTConfig,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        mlp_dim: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MoonViT encoder stack."""
        self.config = base_config
        self.rope_2d = Rope2DPosEmb(hidden_dim // num_heads, 512, 512)

        def activation(x):
            return jax.nn.gelu(x, approximate=True)

        remat_layer_block = auto_remat(
            MoonVitEncoderLayer,
            policy=base_config.gradient_checkpointing,
            save_names=base_config.gradient_checkpointing_targets,
            exclude_names=base_config.gradient_checkpointing_targets,
        )
        self.blocks = nn.ModuleList([])
        for idx in range(num_layers):
            with self.assign_layer_stage(idx, total_layers=num_layers):
                self.blocks.append(
                    remat_layer_block(
                        base_config=base_config,
                        num_heads=num_heads,
                        hidden_dim=hidden_dim,
                        mlp_dim=mlp_dim,
                        activation=activation,
                        attn_bias=True,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self.final_layernorm = LayerNorm(hidden_dim, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(self, hidden_states: Array, grid_hws: Array) -> Array:
        """Encode packed patches across all MoonViT blocks."""
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_hws)
        grid_lens = (grid_hws[:, 0] * grid_hws[:, 1]).astype(jnp.int32)
        cu_seqlens = jnp.cumsum(jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), grid_lens], axis=0), axis=0)

        def _layer_loop(block, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.blocks):
                hs = block(hs, cu_seqlens, rope_freqs_cis)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.blocks), idx + 1

        hidden_states, _ = self.blocks.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        return checkpoint_name(self.final_layernorm(hidden_states), "model_output")


def patch_merger(
    hidden_states: Array,
    grid_hws: Array,
    merge_kernel_size: tuple[int, int],
) -> list[Array]:
    """Group adjacent spatial patches into ``(num_groups, kh * kw, hidden_dim)`` per image."""
    d_model = hidden_states.shape[-1]
    kernel_h, kernel_w = merge_kernel_size
    outputs = []
    pre_sum = 0
    for h, w in grid_hws:
        h, w = int(h), int(w)
        seq = hidden_states[pre_sum : pre_sum + (h * w)]
        new_h, new_w = h // kernel_h, w // kernel_w
        reshaped = jnp.transpose(seq.reshape(new_h, kernel_h, new_w, kernel_w, d_model), (0, 2, 1, 3, 4))
        outputs.append(reshaped.reshape(new_h * new_w, kernel_h * kernel_w, d_model))
        pre_sum += h * w
    return outputs


class MoonVitPretrainedModel(spx.Module):
    """Complete MoonViT vision tower: patch embed -> encoder -> spatial patch merger."""

    def __init__(
        self,
        config: MoonViTConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize MoonViT vision tower."""
        self.merge_kernel_size = tuple(config.merge_kernel_size)
        self.patch_size = config.patch_size
        self.patch_embed = MoonVisionPatchEmbed(
            out_dim=config.hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
        )
        self.encoder = MoonVitEncoder(
            base_config=config,
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            num_heads=config.num_attention_heads,
            mlp_dim=config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, pixel_values: Array, grid_hws: Array) -> list[Array]:
        """Encode packed images and merge spatial patches."""
        hidden_states = self.encoder(self.patch_embed(pixel_values, grid_hws), grid_hws)
        return patch_merger(hidden_states, grid_hws, merge_kernel_size=self.merge_kernel_size)


class KimiVLMultiModalProjector(spx.Module):
    """Pre-norm two-layer GELU projector mapping merged MoonViT patches to DeepSeek-V3 width."""

    def __init__(
        self,
        config: KimiVLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Kimi-VL multimodal projector."""
        merge_kernel = tuple(config.vision_config.merge_kernel_size)
        hidden_size = config.vision_config.hidden_size * merge_kernel[0] * merge_kernel[1]
        self.config = config
        self.hidden_size = hidden_size
        self.pre_norm = LayerNorm(
            config.vision_config.hidden_size, epsilon=1e-5, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.linear_1 = ParallelLinear(
            hidden_size, hidden_size, use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.linear_2 = ParallelLinear(
            hidden_size,
            config.text_config.hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, image_features: list[Array]) -> Array:
        """Normalize, flatten, and project merged vision features."""
        pm = self.config.runtime_sharding_resolver
        hidden_states = self.pre_norm(jnp.concatenate(image_features, axis=0)).reshape(-1, self.hidden_size)
        hidden_states = apply_logical_sharding(
            hidden_states, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        hidden_states = checkpoint_name(self.linear_1(hidden_states), "mlp_up")
        hidden_states = apply_logical_sharding(
            hidden_states, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        hidden_states = checkpoint_name(self.linear_2(jax.nn.gelu(hidden_states, approximate=False)), "mlp_down")
        hidden_states = apply_logical_sharding(
            hidden_states, dynamic_axes=common_types.HiddenStateSharding, partition_manager=pm
        )
        return checkpoint_name(hidden_states, "mlp_output")


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=KimiVLConfig, model_type="kimi_vl")
class KimiVLForConditionalGeneration(BaseVisionLanguageModule[DeepseekV3ForCausalLM, KimiVLConfig]):  # type: ignore
    """Kimi-VL multimodal model pairing MoonViT with a DeepSeek-V3 MoE language model."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "kimi_vl"
    _config_class = KimiVLConfig
    _auto_register = False

    loss_type = "ForCausalLM"
    fp32_param_patterns: typing.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: KimiVLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Kimi-VL conditional generation model."""
        language_model = DeepseekV3ForCausalLM(
            config=config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        super().__init__(
            config=config,
            base_model=language_model,
            base_model_name="language_model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=int(config.media_placeholder_token_id),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            create_lm_head=False,
        )
        self.vision_tower = MoonVitPretrainedModel(
            config=config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.multi_modal_projector = KimiVLMultiModalProjector(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def _merge_with_image_features(self, inputs_embeds: Array, input_ids: Array, image_features: Array) -> Array:
        """Scatter projected image features into placeholder token positions."""
        return checkpoint_name(
            BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_features.reshape(-1, image_features.shape[-1]),
                placeholder_token_id=int(self.config.media_placeholder_token_id),
            ),
            "embeddings",
        )

    def _extract_image_features(self, pixel_values: Array, image_grid_hws: Array) -> Array:
        """Run MoonViT (with optional pipeline stage region) and project to LM width."""
        if self._pipeline_stage_regions_enabled():
            image_features = spx.sxstage_region("kimi_vl_vision")(self.vision_tower)(pixel_values, image_grid_hws)
        else:
            image_features = self.vision_tower(pixel_values, image_grid_hws)
        return typing.cast(Array, self.multi_modal_projector(image_features))

    def get_image_features(
        self,
        pixel_values: Float[Array, "num_patches channels patch_h patch_w"],
        image_grid_hws: Int[Array, "num_images 2"] | None = None,
        **kwargs,
    ) -> Float[Array, "num_patches hidden_dim"]:
        """Extract and project MoonViT image features."""
        del kwargs
        if image_grid_hws is None:
            raise ValueError("`image_grid_hws` must be provided when `pixel_values` is not None.")
        return self._extract_image_features(pixel_values.astype(self.dtype), image_grid_hws)

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Float[Array, "num_patches channels patch_h patch_w"] | None = None,
        image_grid_hws: Int[Array, "num_images 2"] | None = None,
        **kwargs,
    ) -> Array:
        """Embed text tokens and merge projected image features at media placeholders."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        placeholder = int(self.config.media_placeholder_token_id)
        vocab_size = int(getattr(self.config.text_config, "vocab_size", 0) or 0)
        llm_input_ids = (
            jnp.where(input_ids == placeholder, 0, input_ids) if vocab_size and placeholder >= vocab_size else input_ids
        )
        inputs_embeds = super().compute_embedding(llm_input_ids)
        if image_features is None and pixel_values is not None:
            if image_grid_hws is None:
                raise ValueError("`image_grid_hws` must be provided when `pixel_values` is not None.")
            image_features = self._extract_image_features(pixel_values.astype(self.dtype), image_grid_hws)
        if image_features is not None:
            inputs_embeds = self._merge_with_image_features(
                inputs_embeds, input_ids, image_features.astype(inputs_embeds.dtype)
            )
        return checkpoint_name(inputs_embeds, "embeddings")

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: object | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: object | None = None,
        cache_metadata: object | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        pixel_values: Float[Array, "num_patches channels patch_h patch_w"] | None = None,
        image_grid_hws: Int[Array, "num_images 2"] | None = None,
    ) -> VLMCausalLMOutput:
        """Run Kimi-VL multimodal forward pass."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        image_features = None
        if pixel_values is not None:
            if input_ids is None:
                raise ValueError("`input_ids` must be provided when `pixel_values` is not None.")
            if image_grid_hws is None:
                raise ValueError("`image_grid_hws` must be provided when `pixel_values` is not None.")
            image_features = self._extract_image_features(pixel_values.astype(self.dtype), image_grid_hws)
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(input_ids, image_features=image_features)
        image_hidden_states = image_features.astype(inputs_embeds.dtype) if image_features is not None else None
        outputs = self.language_model(
            input_ids=None,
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
        )
        return VLMCausalLMOutput(
            logits=outputs.logits,
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            image_hidden_states=image_hidden_states,
            router_logits=getattr(outputs, "router_logits", None),
            aux_loss=getattr(outputs, "aux_loss", None),
            loss=getattr(outputs, "loss", None),
        )

    def init_cache(self, batch_size, max_length, starts=None, shardings=None, pad_token_id=None):
        """Initialize KV cache via the DeepSeek-V3 language model."""
        return self.language_model.init_cache(batch_size, max_length, starts, shardings, pad_token_id)

    def prepare_inputs_for_generation(
        self,
        input_ids: Array,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Array | None = None,
        image_grid_hws: Array | None = None,
    ):
        """Prepare generation inputs including ``pixel_values`` and ``image_grid_hws``."""
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs["pixel_values"] = pixel_values
        model_inputs["image_grid_hws"] = image_grid_hws
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance generation state and strip one-shot image inputs."""
        model_kwargs = self.language_model.update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("pixel_values", None)
        model_kwargs.pop("image_grid_hws", None)
        return model_kwargs

    def get_encoder(self):
        """Return the MoonViT vision tower."""
        return self.vision_tower

    def get_decoder(self):
        """Return the language model decoder."""
        return self.language_model.get_decoder()

    def get_lm_head(self):
        """Return the language model output head."""
        return self.language_model.get_lm_head()

    def get_embedding(self):
        """Return the language model token embeddings."""
        return self.language_model.get_embedding()

    def get_vision_tower(self) -> spx.Module:
        """Return the MoonViT vision tower."""
        return self.vision_tower

    def get_projector(self) -> spx.Module:
        """Return the multimodal projector."""
        return self.multi_modal_projector

    def get_language_model(self) -> spx.Module:
        """Return the DeepSeek-V3 language model backbone."""
        return self.language_model


__all__ = [
    "KimiVLForConditionalGeneration",
    "KimiVLMultiModalProjector",
    "MoonVitPretrainedModel",
]
