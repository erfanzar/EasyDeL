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

"""Tencent HunYuanVL multimodal model implementation for EasyDeL."""

import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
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
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, EmbeddingInfo, VLMCausalLMOutput
from easydel.infra.sequence_packing import token_attention_mask_from_mask_info
from easydel.infra.utils import ACT2FN, ArrayParam
from easydel.layers import ColumnParallelLinear, Embed, RMSNorm
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.attention._unified import (
    cu_seqlens_to_mask_info,
    resolve_dense_encoder_attn_mechanism,
    run_dense_encoder_attention,
)
from easydel.layers.mlp import GatedMLP, UngatedMLP
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseVisionLanguageModule, torch_bicubic_resize
from easydel.modules._base.decoder_model import BaseDecoderModel
from easydel.modules._base.vision_module import run_vlm_forward

from .hunyuan_vl_configuration import HunYuanVLConfig, HunYuanVLTextConfig, HunYuanVLVisionConfig


def get_rope_index(
    input_ids: np.ndarray,
    image_grid_thw: np.ndarray | None = None,
    attention_mask: np.ndarray | None = None,
    mm_token_type_ids: np.ndarray | None = None,
    spatial_merge_size: int = 2,
    image_token_id: int = -1,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build HunYuanVL 3-axis ``(width, height, image_index)`` multimodal RoPE positions."""
    input_ids = np.asarray(input_ids)
    batch_size, seq_length = input_ids.shape
    position_ids = np.zeros((3, batch_size, seq_length), dtype=np.int32)
    if attention_mask is not None:
        attention_mask = np.asarray(attention_mask)[:, :seq_length]
    if mm_token_type_ids is not None:
        mm_token_type_ids = np.asarray(mm_token_type_ids)

    grids = np.asarray(image_grid_thw).reshape(-1, 3) if image_grid_thw is not None else None
    grid_cursor = image_index = 0
    rope_deltas: list[int] = []

    for batch_idx in range(batch_size):
        valid_mask = (
            attention_mask[batch_idx].astype(bool) if attention_mask is not None else np.ones(seq_length, dtype=bool)
        )
        current_ids = input_ids[batch_idx][valid_mask]
        span_flags = (
            mm_token_type_ids[batch_idx][valid_mask] == 1
            if mm_token_type_ids is not None
            else current_ids == image_token_id
        )
        current_positions = np.tile(np.arange(current_ids.shape[0], dtype=np.int32), (3, 1))

        if grids is not None:
            flags = np.concatenate([[False], span_flags, [False]])
            edges = np.flatnonzero(flags[1:] != flags[:-1])
            for span_start, span_end in zip(edges[0::2], edges[1::2], strict=True):
                if grid_cursor >= grids.shape[0]:
                    raise ValueError("Found more image placeholder spans than entries in `image_grid_thw`.")
                _t, grid_h, grid_w = (int(v) for v in grids[grid_cursor])
                grid_cursor += 1
                llm_grid_h, llm_grid_w = grid_h // spatial_merge_size, grid_w // spatial_merge_size
                height_pos, width_pos = np.meshgrid(
                    np.arange(llm_grid_h, dtype=np.int32), np.arange(llm_grid_w + 1, dtype=np.int32), indexing="ij"
                )
                grid_tokens = llm_grid_h * (llm_grid_w + 1)
                span_length = int(span_end - span_start)
                if span_length == grid_tokens + 2:
                    grid_start = int(span_start) + 1
                elif span_length == grid_tokens:
                    grid_start = int(span_start)
                else:
                    raise ValueError(
                        "Image placeholder span length does not match `image_grid_thw`: "
                        f"span_length={span_length}, expected {grid_tokens} or {grid_tokens + 2}."
                    )
                grid_end = grid_start + grid_tokens
                current_positions[0, grid_start:grid_end] = width_pos.flatten()
                current_positions[1, grid_start:grid_end] = height_pos.flatten()
                current_positions[2, grid_start:grid_end] = image_index
                image_index += 1

        position_ids[:, batch_idx, valid_mask] = current_positions
        rope_deltas.append(int(current_positions.max()) + 1 - int(current_ids.shape[0]))

    if grids is not None and grid_cursor != grids.shape[0]:
        raise ValueError(
            f"Found fewer image placeholder spans than entries in `image_grid_thw`: spans={grid_cursor}, images={grids.shape[0]}."
        )
    return jnp.asarray(position_ids, dtype="i4"), jnp.asarray(rope_deltas, dtype="i4").reshape(-1, 1)


merge_multimodal_embeddings = BaseVisionLanguageModule.merge_multimodal_embeddings


class HunYuanVLVisionEmbeddings(spx.Module):
    """Strided Conv patch embedding plus interpolated learned 2D position grid."""

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize patch conv and learned position embedding table."""
        self.config = config
        self.dtype = dtype
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size
        self.position_edge = config.max_image_size // config.patch_size
        self.num_positions = self.position_edge**2 + 1

        self.patch_embedding = nn.Conv(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=(self.patch_size, self.patch_size),
            stride=(self.patch_size, self.patch_size),
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.position_embedding = Embed(
            num_embeddings=self.num_positions,
            features=self.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            rngs=rngs,
        )

    def interpolate_pos_encoding(self, height: int, width: int) -> Array:
        """Resize the learned position grid to ``(height, width)`` patches."""
        grid = self.position_embedding.weight.value[1:, :].astype(jnp.float32)
        grid = grid.reshape(self.position_edge, self.position_edge, self.embed_dim)
        if self.config.interpolate_mode in ("bicubic", "cubic"):
            resized = torch_bicubic_resize(grid, height, width)
        else:
            resized = jax.image.resize(
                grid, shape=(height, width, self.embed_dim), method=self.config.interpolate_mode, antialias=False
            )
        return resized.reshape(height * width, self.embed_dim)

    def forward(self, pixel_values: Float[Array, "num_patches patch_features"], grid_thw: np.ndarray) -> Array:
        """Embed flat pixel patches and add interpolated positions per image."""
        num_patches = pixel_values.shape[0]
        patches = jnp.transpose(
            pixel_values.reshape(num_patches, self.config.num_channels, self.patch_size, self.patch_size), (0, 2, 3, 1)
        ).astype(self.dtype)
        embeddings = self.patch_embedding(patches).reshape(num_patches, self.embed_dim)

        start = 0
        per_image: list[Array] = []
        for t, h, w in np.asarray(grid_thw).reshape(-1, 3).tolist():
            t, h, w = int(t), int(h), int(w)
            end = start + t * h * w
            pos = jnp.tile(self.interpolate_pos_encoding(h, w).astype(embeddings.dtype), (t, 1))
            per_image.append(embeddings[start:end, :] + pos)
            start = end
        return jnp.concatenate(per_image, axis=0)[None, ...]


class HunYuanVLVisionMLP(UngatedMLP):
    """Two-layer vision feed-forward block (``fc1`` / ``fc2``)."""

    _up_proj_name = "fc1"
    _down_proj_name = "fc2"
    _use_bias = True
    _act_attr_name = "act"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize vision MLP projections."""
        super().__init__(
            config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.lecun_normal(),
        )


class HunYuanVLVisionAttention(UnifiedAttention):
    """Non-causal packed vision self-attention with per-image ``cu_seqlens`` isolation."""

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize non-causal vision attention."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=False,
        )

    def _create_rotary(self, config, dtype):
        return None

    def _create_attention_performer(self, config, rngs: spx.Rngs):
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=0.0,
            attn_mechanism=resolve_dense_encoder_attn_mechanism(config),
            requires_cache=False,
        )

    def forward(self, hidden_states: Float[Array, "one seq_len hidden"], cu_seqlens: Array | np.ndarray) -> Array:
        """Apply segment-wise bidirectional self-attention over vision patches."""
        seq_length = hidden_states.shape[1]
        q, k, v = self._project_qkv(hidden_states)
        attn_output = run_dense_encoder_attention(
            self.attention_performer,
            query_states=q.reshape(1, seq_length, self.num_heads, self.head_dim),
            key_states=k.reshape(1, seq_length, self.num_key_value_heads, self.head_dim),
            value_states=v.reshape(1, seq_length, self.num_key_value_heads, self.head_dim),
            mask_info=cu_seqlens_to_mask_info(cu_seqlens, seq_length),
            causal=False,
            compute_dtype=q.dtype,
            precision=self.precision,
        ).attention_outputs
        return self.output_projection(self.shard_attention_prod(attn_output.reshape(1, seq_length, -1)))


class HunYuanVLVisionBlock(spx.Module):
    """Pre-LayerNorm vision transformer block."""

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize norms, segment-wise attention, and MLP."""
        self.layer_norm1 = LayerNorm(
            config.hidden_size, epsilon=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.self_attn = HunYuanVLVisionAttention(
            config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.layer_norm2 = LayerNorm(
            config.hidden_size, epsilon=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.mlp = HunYuanVLVisionMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(self, hidden_states: Array, cu_seqlens: np.ndarray) -> Array:
        """Apply pre-norm attention and MLP residuals."""
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), cu_seqlens=cu_seqlens)
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class HunYuanVLVisionPatchMerger(spx.Module):
    """Convolutional spatial patch merger emitting per-row newline and image begin/end tokens."""

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        """Initialize conv downsampler, projection MLP, and learned boundary tokens."""
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.before_rms = RMSNorm(
            dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.proj_conv = nn.Conv(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size * 2,
            kernel_size=(config.spatial_merge_size, config.spatial_merge_size),
            stride=(config.spatial_merge_size, config.spatial_merge_size),
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.proj_act = ACT2FN[config.hidden_act]
        self.proj_out = nn.Conv(
            in_channels=config.hidden_size * 2,
            out_channels=config.hidden_size * 4,
            kernel_size=(1, 1),
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
            precision=precision,
        )
        self.mlp = ColumnParallelLinear(
            config.hidden_size * 4,
            config.text_hidden_size,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        std = config.text_hidden_size**-0.5
        self.image_newline = ArrayParam.bound(
            shape=(config.hidden_size * 4,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": std},
            key=rngs.param,
        )
        self.image_begin = ArrayParam.bound(
            shape=(config.text_hidden_size,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": std},
            key=rngs.param,
        )
        self.image_end = ArrayParam.bound(
            shape=(config.text_hidden_size,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": std},
            key=rngs.param,
        )
        self.image_sep = ArrayParam.bound(
            shape=(config.text_hidden_size,),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": std},
            key=rngs.param,
        )
        self.after_rms = RMSNorm(
            dim=config.text_hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(self, hidden_states: Float[Array, "one seq_len hidden"], size: tuple[int, int]) -> Array:
        """Downsample one image's patches, append row newlines, project, and wrap begin/end tokens."""
        height, width = int(size[0]), int(size[1])
        hidden_states = self.before_rms(hidden_states)
        dtype = hidden_states.dtype
        hidden_states = self.proj_out(self.proj_act(self.proj_conv(hidden_states.reshape(1, height, width, -1))))
        merged_h, merged_w, channels = hidden_states.shape[1], hidden_states.shape[2], hidden_states.shape[3]
        newline = jnp.broadcast_to(
            self.image_newline.value.astype(dtype).reshape(1, 1, 1, channels), (1, merged_h, 1, channels)
        )
        hidden_states = self.mlp(
            jnp.concatenate([hidden_states, newline], axis=2).reshape(1, merged_h * (merged_w + 1), channels)
        )
        text_hidden = hidden_states.shape[-1]
        begin = jnp.broadcast_to(self.image_begin.value.astype(dtype).reshape(1, 1, text_hidden), (1, 1, text_hidden))
        end = jnp.broadcast_to(self.image_end.value.astype(dtype).reshape(1, 1, text_hidden), (1, 1, text_hidden))
        return self.after_rms(jnp.concatenate([begin, hidden_states, end], axis=1))


@register_module(TaskType.BASE_VISION, config=HunYuanVLVisionConfig, model_type="hunyuan_vl_vision")
@register_module(TaskType.BASE_VISION, config=HunYuanVLVisionConfig, model_type="hunyuan_vl")
class HunYuanVLVisionModel(EasyDeLBaseModule):
    """HunYuanVL vision tower: patch embeddings, transformer blocks, and convolutional patch merger."""

    config_class = HunYuanVLVisionConfig

    def __init__(
        self,
        config: HunYuanVLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize embeddings, vision layers, and patch merger."""
        assert isinstance(config, HunYuanVLVisionConfig), "HunYuanVLVisionModel requires a HunYuanVLVisionConfig"
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.embeddings = HunYuanVLVisionEmbeddings(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.layers = nn.ModuleList([])
        for idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    HunYuanVLVisionBlock(
                        config=config,
                        layer_idx=idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        self.patch_merger = HunYuanVLVisionPatchMerger(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(self, pixel_values: Float[Array, "num_patches patch_features"], grid_thw) -> Array:
        """Encode images into concatenated merged text-space tokens."""
        grid = np.asarray(grid_thw).reshape(-1, 3)
        hidden_states = self.embeddings(pixel_values, grid)
        lengths = [int(t) * int(h) * int(w) for t, h, w in grid.tolist()]
        cu_seqlens = np.concatenate([[0], np.cumsum(lengths)])

        def _layer_loop(block, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.layers):
                hs = block(hs, cu_seqlens=cu_seqlens)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.layers), idx + 1

        hidden_states, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        merged: list[Array] = []
        start = 0
        for (_t, h, w), length in zip(grid.tolist(), lengths, strict=True):
            merged.append(self.patch_merger(hidden_states[:, start : start + length, :], size=(int(h), int(w))))
            start += length
        return jnp.concatenate(merged, axis=1)

    def get_encoder(self):
        """Return this vision model."""
        return self

    def get_decoder(self):
        """Raise NotImplementedError — encoder-only model."""
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        """Raise NotImplementedError — vision tower has no LM head."""
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        """Return the patch embeddings module."""
        return self.embeddings


class HunYuanVLMLP(GatedMLP):
    """SwiGLU feed-forward block for the HunYuanVL text decoder."""


class HunYuanVLTextAttention(UnifiedAttention):
    """HunYuan dense attention applying mRoPE *before* per-head ``query_layernorm`` / ``key_layernorm``."""

    norms_mapping: ClassVar[dict[str, str]] = {
        "query_normalization": "query_layernorm",
        "key_normalization": "key_layernorm",
        "value_normalization": "v_norm",
        "output_normalization": "o_norm",
    }

    def __init__(
        self,
        config: HunYuanVLTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize causal GQA attention with post-RoPE QK norms."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            use_qk_norm=True,
        )

    def _apply_rotary(self, query_states, key_states, position_ids, frequencies=None):
        """Rotate queries/keys with mRoPE, then apply per-head QK norms."""
        query_states, key_states = super()._apply_rotary(query_states, key_states, position_ids, frequencies)
        return self.query_normalization(query_states), self.key_normalization(key_states)


class HunYuanVLTextDecoderLayer(TransformerDecoderLayer):
    """Pre-norm HunYuanVL text decoder block."""

    _attn_class = HunYuanVLTextAttention
    _mlp_class = HunYuanVLMLP
    _mlp_takes_layer_idx = True
    _checkpoint_layer_output = True


@register_module(TaskType.BASE_MODULE, config=HunYuanVLTextConfig, model_type="hunyuan_vl_text")
class HunYuanVLTextModel(BaseDecoderModel):
    """HunYuanVL language-model decoder trunk with 3-axis mRoPE position broadcasting."""

    config_class = HunYuanVLTextConfig
    _layer_class = HunYuanVLTextDecoderLayer

    def __init__(
        self,
        config: HunYuanVLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Validate ``HunYuanVLTextConfig`` and initialize the decoder stack."""
        assert isinstance(config, HunYuanVLTextConfig), "HunYuanVLTextModel requires a HunYuanVLTextConfig"
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        trace: bool = False,
    ) -> BaseModelOutput:
        """Broadcast 2D/missing positions to 3-axis mRoPE and run the decoder stack."""
        del apply_lm_head
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            pos_2d = mask_info.q_position_ids
            position_ids = jnp.broadcast_to(pos_2d[None, :, :], (3, *pos_2d.shape[:2]))
        elif position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))
        return tp.cast(
            BaseModelOutput,
            self._run_decoder(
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
                trace=trace,
            ),
        )

    def set_embeddings(self, value):
        """Replace the token embedding table."""
        self.embed_tokens = value


@register_module(TaskType.BASE_MODULE, config=HunYuanVLConfig, model_type="hunyuan_vl")
class HunYuanVLModel(EasyDeLBaseModule):
    """Composite HunYuanVL base model (``vision_tower`` + ``language_model``)."""

    config_class = HunYuanVLConfig

    def __init__(
        self,
        config: HunYuanVLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize vision tower and text decoder."""
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.vision_tower = HunYuanVLVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.language_model = HunYuanVLTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def set_embeddings(self, value):
        """Replace the text token embedding table."""
        self.language_model.set_embeddings(value)

    def get_embedding(self):
        """Return the text token embedding table."""
        return self.language_model.get_embedding()

    def get_decoder(self):
        """Return the language-model trunk."""
        return self.language_model

    def get_image_features(self, pixel_values: Array, image_grid_thw=None) -> Array:
        """Encode images through ``vision_tower`` and flatten to ``(total_tokens, text_hidden)``."""
        image_embeds = self.vision_tower(pixel_values.astype(self.vision_tower.dtype), grid_thw=image_grid_thw)
        return image_embeds.reshape(-1, image_embeds.shape[-1])

    def get_rope_index(
        self,
        input_ids: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        attention_mask: Array | None = None,
        mm_token_type_ids: Array | None = None,
    ) -> tuple[Array, Array]:
        """Compute HunYuanVL 3-axis multimodal RoPE indices."""
        if video_grid_thw is not None:
            raise NotImplementedError("HunYuanVL does not support video inputs.")
        return get_rope_index(
            input_ids=np.asarray(input_ids),
            image_grid_thw=np.asarray(image_grid_thw) if image_grid_thw is not None else None,
            attention_mask=np.asarray(attention_mask) if attention_mask is not None else None,
            mm_token_type_ids=np.asarray(mm_token_type_ids) if mm_token_type_ids is not None else None,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
            image_token_id=self.config.image_token_id,
        )

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        pixel_values: Array | None = None,
        image_grid_thw: Array | None = None,
        image_embeds: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute text embeddings and scatter image features into placeholder positions."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        inputs_embeds = super().compute_embedding(input_ids)
        if image_embeds is None and pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
        if image_embeds is not None:
            inputs_embeds = merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=image_embeds.astype(inputs_embeds.dtype),
                placeholder_token_id=self.config.image_token_id,
            )
        return inputs_embeds

    def compute_embedding_with_info(
        self, input_ids: Int[Array, "batch seq_len"], *, attention_mask: Array | None = None, **kwargs
    ) -> tuple[Array, EmbeddingInfo]:
        """Compute multimodal embeddings along with 3-axis mRoPE positions and deltas."""
        inputs_embeds = self.compute_embedding(input_ids, **kwargs)
        has_image = kwargs.get("pixel_values") is not None or kwargs.get("image_embeds") is not None
        position_ids, rope_deltas = self.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=kwargs.get("image_grid_thw") if has_image else None,
            attention_mask=attention_mask,
        )
        return inputs_embeds, EmbeddingInfo(position_ids=position_ids, rope_deltas=rope_deltas)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | None = None,
        mm_token_type_ids: Array | None = None,
        rope_deltas: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseModelOutput:
        """Merge visual features, derive 3-axis mRoPE positions, and run ``language_model``."""
        del rope_deltas, kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw)
        if position_ids is None and input_ids is not None and pixel_values is not None:
            position_ids, _ = self.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
        elif position_ids is not None and position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            mask_info=mask_info,
            mode=mode,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_metadata=cache_metadata,
        )
        return BaseModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=HunYuanVLConfig, model_type="hunyuan_vl")
class HunYuanVLForConditionalGeneration(BaseVisionLanguageModule[HunYuanVLModel, HunYuanVLConfig]):  # type: ignore
    """HunYuanVL image-text-to-text task head with a tied LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "hunyuan_vl"
    _config_class = HunYuanVLConfig
    _auto_register = False
    _supports_video = False
    _uses_mrope = True
    _vision_tower_name = "vision_tower"
    _language_model_name = "language_model"
    loss_type = "ForCausalLM"

    def __init__(
        self,
        config: HunYuanVLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the HunYuanVL task head."""
        super().__init__(
            config=config,
            base_model_class=HunYuanVLModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=-1,
            vision_feature_select_strategy="default",
            image_token_index=config.image_token_id,
            spatial_merge_size=config.vision_config.spatial_merge_size,
            mrope_section=tuple(config.text_config.rope_scaling["mrope_section"]),
            tie_word_embeddings=getattr(config, "tie_word_embeddings", True),
            lm_head_bias=False,
        )
        self.vocab_size = config.text_config.vocab_size

    def get_embedding(self):
        """Return the text token embedding table."""
        return self.base_model.get_embedding()

    def set_embeddings(self, value):
        """Replace the text token embedding table."""
        self.base_model.set_embeddings(value)

    def get_vision_tower(self) -> spx.Module:
        """Return the vision tower."""
        return self.base_model.vision_tower

    def get_language_model(self) -> spx.Module:
        """Return the language-model trunk."""
        return self.base_model.language_model

    def get_image_features(
        self, pixel_values: Float[Array, "num_patches patch_features"], image_grid_thw: tp.Any | None = None, **kwargs
    ) -> Array:
        """Encode images through ``vision_tower``."""
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: tp.Any | None = None,
        mm_token_type_ids: Array | None = None,
        rope_deltas: Array | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run the multimodal forward pass and optionally compute LM logits."""
        del kwargs
        out = run_vlm_forward(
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
            extra_base_kwargs={"image_grid_thw": image_grid_thw, "mm_token_type_ids": mm_token_type_ids},
            output_class=VLMCausalLMOutput,
            apply_logit_cap=False,
            return_image_hidden_states=False,
            include_rope_deltas=False,
            sharding_fn=apply_logical_sharding,
        )
        return VLMCausalLMOutput(
            logits=out.logits,
            past_key_values=out.past_key_values,
            hidden_states=out.hidden_states,
            last_hidden_state=out.last_hidden_state,
            attentions=out.attentions,
            rope_deltas=rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        past_key_values=None,
        attention_mask=None,
        mask_info=None,
        inputs_embeds=None,
        position_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        rope_deltas=None,
        **kwargs,
    ):
        """Prepare KV cache, masks, and 3-axis mRoPE positions for autoregressive generation."""
        del kwargs
        batch_size, seq_length = input_ids.shape
        if past_key_values is None:
            if starts is None:
                starts = self.compute_prefill_length(input_ids, pad_token_id)
            past_key_values = self.init_cache(batch_size, max_length, starts, None, pad_token_id)
        model_inputs = {"inputs_embeds": inputs_embeds} if inputs_embeds is not None else {}
        attn_2d = jnp.ones((batch_size, seq_length), dtype="b1") if attention_mask is None else attention_mask
        extended_attention_mask = jax.lax.dynamic_update_slice(
            jnp.ones((batch_size, max_length), dtype=attn_2d.dtype), attn_2d, (0, 0)
        )
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids if inputs_embeds is None else None,
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
        )
        if position_ids is not None and position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, seq_length))
            if rope_deltas is None:
                rope_deltas = jnp.full((batch_size, 1), jnp.max(position_ids) + 1 - seq_length, dtype=jnp.int32)
        elif position_ids is None:
            if image_grid_thw is not None:
                position_ids, rope_deltas = self.base_model.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    attention_mask=attn_2d,
                    mm_token_type_ids=mm_token_type_ids,
                )
            else:
                attn_mask_int = attn_2d.astype(jnp.int32)
                pos = jnp.where(attn_mask_int == 0, 1, jnp.cumsum(attn_mask_int, axis=-1) - 1)
                position_ids = jnp.broadcast_to(pos[None, :, :], (3, batch_size, seq_length))
                rope_deltas = jnp.full((batch_size, 1), jnp.max(position_ids) + 1 - seq_length, dtype=jnp.int32)
        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "attention_mask": extended_attention_mask,
                "mask_info": mask_info,
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "rope_deltas": rope_deltas,
            }
        )
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance positions/cache and drop prefill-only inputs while keeping ``image_grid_thw``."""
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        if getattr(model_outputs, "rope_deltas", None) is not None:
            model_kwargs["rope_deltas"] = model_outputs.rope_deltas
        if model_kwargs.get("position_ids") is not None:
            pos = model_kwargs["position_ids"]
            model_kwargs["position_ids"] = (pos[:, :, -1:] if pos.ndim == 3 else pos[:, -1:]) + 1
        model_kwargs.pop("pixel_values", None)
        model_kwargs.pop("mm_token_type_ids", None)
        return model_kwargs

    def prepare_inputs_for_call(self, image_grid_thw: tp.Any | None = None, drop_ids: bool = True, **others):
        """Prepare call kwargs with 3-axis mRoPE positions and structured ``mask_info``."""
        mask_info = MaskInfo.dynamic_init(
            mask_info=others.get("mask_info"),
            input_ids=others.get("input_ids"),
            inputs_embeds=others.get("inputs_embeds"),
            attention_mask=others.get("attention_mask"),
        )
        input_ids = others.get("input_ids")
        attention_mask = token_attention_mask_from_mask_info(
            mask_info, input_ids.shape[1] if input_ids is not None else None
        )
        position_ids = others.get("position_ids")
        if position_ids is None and input_ids is not None and image_grid_thw is not None:
            position_ids, _ = self.base_model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=others.get("mm_token_type_ids"),
            )
        elif position_ids is not None and position_ids.ndim == 2:
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))
        elif position_ids is None and input_ids is not None and (attention_mask is None or attention_mask.ndim == 2):
            batch_size, seq_len = input_ids.shape
            if attention_mask is not None and attention_mask.ndim == 2:
                attn_int = attention_mask.astype(jnp.int32)
                pos = jnp.where(attn_int == 0, 1, jnp.cumsum(attn_int, axis=-1) - 1)
                position_ids = jnp.broadcast_to(pos[None, :, :], (3, batch_size, seq_len))
            else:
                position_ids = jnp.broadcast_to(
                    jnp.arange(seq_len, dtype=jnp.int32)[None, None, :], (3, batch_size, seq_len)
                )
        if drop_ids and others.get("inputs_embeds") is not None:
            others.pop("input_ids", None)
        others.update(
            dict(
                image_grid_thw=image_grid_thw,
                position_ids=position_ids,
                attention_mask=attention_mask,
                mask_info=mask_info,
            )
        )
        return self._drop_trainer_only_kwargs(others)

    def get_static_arguments(self):
        """Return static JIT argument names."""
        return ("image_grid_thw",)
