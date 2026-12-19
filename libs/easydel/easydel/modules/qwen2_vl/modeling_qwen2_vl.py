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

"""Qwen2-VL multimodal model implementation for EasyDeL."""

import typing as tp

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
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
from easydel.infra.modeling_outputs import BaseModelOutput, VLMCausalLMOutput
from easydel.infra.sequence_packing import token_attention_mask_from_mask_info
from easydel.infra.utils import ACT2FN
from easydel.layers import ColumnParallelLinear, RowParallelLinear
from easydel.layers.attention import UnifiedAttention, block_diagonal_bias
from easydel.layers.embeddings._vision import VisionPatchEmbed as Qwen2VLPatchEmbed
from easydel.layers.mlp import GatedMLP
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import vision_grid_rotary_embeddings
from easydel.modules._base import BaseVisionLanguageModule, TransformerDecoderLayer
from easydel.modules._base.vision_module import (
    BaseDeepStackDecoderModel,
    BaseVLMForConditionalGeneration,
    PackedVisionAttention,
    compute_mrope_position_ids,
    run_vlm_forward,
)

from .qwen2_vl_configuration import Qwen2VLConfig, Qwen2VLTextConfig, Qwen2VLVisionConfig


def get_rope_index(
    input_ids: np.ndarray,
    image_grid_thw: np.ndarray | None = None,
    video_grid_thw: np.ndarray | None = None,
    attention_mask: np.ndarray | None = None,
    spatial_merge_size: int = 1,
    image_token_id: int = -1,
    video_token_id: int = -1,
    vision_start_token_id: int = -1,
    tokens_per_second: float = 1.0,
    second_per_grid_ts: list[float] | None = None,
    context_len: int = 0,
    seq_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate 3D mRoPE ``(position_ids, mrope_position_deltas)`` for Qwen2-VL."""
    return compute_mrope_position_ids(  # pyright: ignore[reportReturnType]
        input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        spatial_merge_size=spatial_merge_size,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        tokens_per_second=tokens_per_second,
        second_per_grid_ts=second_per_grid_ts,
        context_len=context_len,
        seq_len=seq_len,
        split_video_frames=False,
    )


@auto_pytree
class Qwen2VLCausalLMOutputWithPast(VLMCausalLMOutput):
    """Causal LM output for Qwen2-VL preserving legacy positional constructor."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None

    def __init__(
        self,
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=None,
        attentions=None,
        rope_deltas=None,
        **kwargs,
    ):
        super().__init__(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            rope_deltas=rope_deltas,
            **kwargs,
        )


create_attention_mask = block_diagonal_bias
merge_multimodal_embeddings = BaseVisionLanguageModule.merge_multimodal_embeddings


class _GeluModule(spx.Module):
    """Module wrapper around ``jax.nn.gelu`` for ``ModuleList`` indexing compatibility."""

    def __init__(self, approximate: bool = False):
        super().__init__()
        self.approximate = approximate

    def forward(self, x: Array) -> Array:
        return jax.nn.gelu(x, approximate=self.approximate)


class Qwen2VLPatchMerger(spx.Module):
    """Spatial patch merger downsampling adjacent vision patches into text hidden space."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        spatial_merge_size: int = 2,
        precision: jax.lax.PrecisionLike = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = LayerNorm(context_dim, epsilon=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.mlp = nn.ModuleList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.hidden_size,
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                ),
                _GeluModule(approximate=False),
                RowParallelLinear(
                    self.hidden_size,
                    dim,
                    use_bias=True,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    rngs=rngs,
                ),
            ]
        )

    def forward(self, x: Array) -> Array:
        """Merge and project spatial patch groups."""
        x = self.ln_q(x).reshape(-1, self.hidden_size)
        for mlp in self.mlp:
            x = mlp(x)
        return x


class Qwen2VLVisionMLP(spx.Module):
    """Two-layer feed-forward block for Qwen2-VL vision encoder."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        hidden_act: str,
        precision: jax.lax.PrecisionLike = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            dim, hidden_dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.act = ACT2FN[hidden_act]
        self.fc2 = RowParallelLinear(
            hidden_dim, dim, use_bias=True, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(self, x: Array) -> Array:
        return self.fc2(self.act(self.fc1(x)))


class _Qwen2VLVisionConfigAdapter:
    """Adapt Qwen2-VL vision config field names to the attributes expected by ``UnifiedAttention``."""

    def __init__(self, config, dim: int, num_heads: int):
        self._base_config = config
        self.hidden_size = dim
        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_heads
        self.head_dim = dim // num_heads
        self.attention_bias = True
        for k, v in config.__dict__.items():
            if not hasattr(self, k):
                setattr(self, k, v)
        self.runtime_sharding_resolver = getattr(config, "runtime_sharding_resolver", None)
        self.bits = getattr(config, "bits", None)
        self.easy_method = getattr(config, "easy_method", None)
        self.scan_mlp_chunk_size = getattr(config, "scan_mlp_chunk_size", 1024)

    def __getattr__(self, name: str):
        return getattr(self._base_config, name)


class Qwen2VLVisionAttention(PackedVisionAttention):
    """Packed 2D-RoPE self-attention for Qwen2-VL vision encoder."""

    _checkpoint_proj = False
    _pass_compute_dtype_and_precision = True

    def __init__(
        self,
        config,
        layer_idx: int,
        dim: int,
        num_heads: int = 16,
        precision: jax.lax.PrecisionLike = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=_Qwen2VLVisionConfigAdapter(config, dim, num_heads),
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            dim=dim,
            num_heads=num_heads,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        cu_seqlens: Array,
        position_embeddings: tuple[Array, Array] | None = None,
    ) -> Array:
        """Apply packed vision self-attention with precomputed ``(cos, sin)`` embeddings."""
        return self._run_packed_attention(hidden_states, cu_seqlens, position_embeddings=position_embeddings)


class Qwen2VLVisionBlock(spx.Module):
    """Pre-norm vision transformer block for Qwen2-VL."""

    def __init__(
        self,
        config: Qwen2VLVisionConfig,
        layer_idx: int,
        precision: jax.lax.PrecisionLike = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(config.embed_dim, epsilon=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.norm2 = LayerNorm(config.embed_dim, epsilon=1e-6, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.attn = Qwen2VLVisionAttention(
            config=config,
            layer_idx=layer_idx,
            dim=config.embed_dim,
            num_heads=config.num_heads,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.mlp = Qwen2VLVisionMLP(
            dim=config.embed_dim,
            hidden_dim=int(config.embed_dim * config.mlp_ratio),
            hidden_act=config.hidden_act,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, hidden_states, cu_seqlens, position_embeddings) -> Array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, position_embeddings=position_embeddings
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen2VLMLP(GatedMLP):
    """SwiGLU feed-forward block for Qwen2-VL text decoder."""


class Qwen2VLAttention(UnifiedAttention):
    """Causal self-attention with M-RoPE, sliding window, and bias-free output projection."""

    def __init__(
        self,
        config: Qwen2VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=(config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None),
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        return RowParallelLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )


class Qwen2VLDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer for Qwen2-VL."""

    _attn_class = Qwen2VLAttention
    _mlp_class = Qwen2VLMLP
    _mlp_takes_layer_idx = True


@register_module(TaskType.BASE_VISION, config=Qwen2VLVisionConfig, model_type="qwen2_vl")
class Qwen2VLVisionTransformer(EasyDeLBaseModule):
    """Qwen2-VL vision transformer encoder with 2D RoPE and spatial patch merger."""

    config_class = Qwen2VLVisionConfig

    def __init__(
        self,
        config: Qwen2VLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        assert isinstance(config, Qwen2VLVisionConfig), (
            "Qwen2VLVisionTransformer requires a Qwen2VLVisionConfig instance"
        )
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

        self.patch_embed = Qwen2VLPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
        )
        self.spatial_merge_size = config.spatial_merge_size
        self._head_dim_ro = (config.embed_dim // config.num_heads) // 2

        self.blocks = nn.ModuleList([])
        for idx in range(config.depth):
            with self.assign_layer_stage(idx, total_layers=config.depth):
                self.blocks.append(
                    Qwen2VLVisionBlock(
                        config=config,
                        layer_idx=idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

        self.merger = Qwen2VLPatchMerger(
            dim=config.hidden_size,
            context_dim=config.embed_dim,
            spatial_merge_size=config.spatial_merge_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def get_dtype(self) -> jnp.dtype:
        return self.blocks[0].mlp.fc2.weight.value.dtype

    def rot_pos_emb(self, grid_thw, max_grid_size):
        return vision_grid_rotary_embeddings(grid_thw, int(max_grid_size), self._head_dim_ro, self.spatial_merge_size)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        grid_thw: Array,
        max_grid_size,
    ) -> Array:
        """Encode vision patches with 2D rotary embeddings and spatial patch merging."""
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw, max_grid_size)
        emb = jnp.concatenate([rotary_pos_emb, rotary_pos_emb], axis=-1)
        position_embeddings = (jnp.cos(emb), jnp.sin(emb))

        repeated = jnp.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        cu_seqlens = jnp.pad(jnp.cumsum(repeated, dtype="i4"), (1, 0), constant_values=0)

        def _layer_loop(block, carry):
            hs, idx = carry
            with self._layer_stage_context(idx, layers=self.blocks):
                hs = block(hs, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
            return self._mark_layer_stage_boundary(hs, idx, layers=self.blocks), idx + 1

        hidden_states, _ = self.blocks.scan(
            _layer_loop,
            (hidden_states, 0),
            trace=not self.config.scan_layers or self._pipeline_stage_count() > 1,
            **self._layer_scan_kwargs("vision"),
        )
        return tp.cast(Array, self.merger(hidden_states))

    def get_encoder(self):
        return self

    def get_decoder(self):
        raise NotImplementedError("This is an encoder-only model and does not have a decoder.")

    def get_lm_head(self):
        raise NotImplementedError("This vision model does not have a language model head.")

    def get_embedding(self):
        return self.patch_embed


@register_module(TaskType.BASE_MODULE, config=Qwen2VLTextConfig, model_type="qwen2_vl")
class Qwen2VLTextModel(BaseDeepStackDecoderModel):
    """Qwen2-VL language decoder backbone with 3D mRoPE."""

    _layer_class = Qwen2VLDecoderLayer
    _use_qk_rope_head_dim = False

    def __init__(
        self,
        config: Qwen2VLTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        assert isinstance(config, Qwen2VLTextConfig), "Qwen2VLTextModel requires a Qwen2VLTextConfig instance"
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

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
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        trace: bool = False,
    ) -> BaseModelOutput:
        """Forward pass through the Qwen2-VL text decoder."""
        del apply_lm_head
        return self._run_deepstack_decoder(  # pyright: ignore[reportReturnType]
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
        )


@register_module(TaskType.BASE_MODULE, config=Qwen2VLConfig, model_type="qwen2_vl")
class Qwen2VLModel(EasyDeLBaseModule):
    """Qwen2-VL multimodal trunk combining vision transformer and text decoder."""

    def __init__(
        self,
        config: Qwen2VLConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.visual = Qwen2VLVisionTransformer(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.language_model = Qwen2VLTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def set_embeddings(self, value):
        self.language_model.set_embeddings(value)

    def _encode_visual_splits(self, pixels: Array, grid_thw: Array | None):
        pixels = pixels.astype(self.visual.dtype)
        max_grid_size = int(grid_thw[:, 1:].max()) if grid_thw is not None else 1
        embeds = self.visual(pixels, grid_thw=grid_thw, max_grid_size=max_grid_size)
        if grid_thw is not None:
            split_sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
            embeds = jnp.split(embeds, np.cumsum(split_sizes)[:-1])
        return embeds

    def get_video_features(self, pixel_values_videos: Array, video_grid_thw: Array | None = None):
        """Extract visual features from video pixel values."""
        return self._encode_visual_splits(pixel_values_videos, video_grid_thw)

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | None = None):
        """Extract visual features from image pixel values."""
        return self._encode_visual_splits(pixel_values, image_grid_thw)

    def get_rope_index(
        self,
        input_ids: Array = None,
        image_grid_thw: Array = None,
        video_grid_thw: Array = None,
        attention_mask: Array = None,
    ):
        """Compute 3D M-RoPE position indices and rope deltas."""
        return get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
            image_token_id=self.config.image_token_id,
            video_token_id=self.config.video_token_id,
            vision_start_token_id=self.config.vision_start_token_id,
        )

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        image_embeds: Array | None = None,
        video_embeds: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute fused text and image/video embeddings."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")

        inputs_embeds = super().compute_embedding(input_ids)
        for embeds, pixels, grid, fn, tok_id in (
            (image_embeds, pixel_values, image_grid_thw, self.get_image_features, self.config.image_token_id),
            (video_embeds, pixel_values_videos, video_grid_thw, self.get_video_features, self.config.video_token_id),
        ):
            if embeds is None and pixels is not None:
                embeds = fn(pixels, grid)
                if isinstance(embeds, (list, tuple)):
                    embeds = jnp.concatenate(embeds, axis=0)
            if embeds is not None:
                inputs_embeds = merge_multimodal_embeddings(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=embeds.astype(inputs_embeds.dtype),
                    placeholder_token_id=tok_id,
                )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        image_embeds: Array | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        **kwargs,
    ):
        """Encode multimodal inputs and forward through ``language_model``."""
        del use_cache, rope_deltas, cache_position, kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_embeds=image_embeds,
            )

        if position_ids is None:
            if input_ids is None:
                if any(
                    v is not None
                    for v in (image_grid_thw, video_grid_thw, pixel_values, pixel_values_videos, image_embeds)
                ):
                    raise ValueError("Multimodal inputs_embeds require input_ids or explicit position_ids for mRoPE")
                mask_info = MaskInfo.dynamic_init(
                    mask_info=mask_info, inputs_embeds=inputs_embeds, attention_mask=attention_mask
                )
                position_ids = mask_info.q_position_ids
            else:
                position_ids, _ = self.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw if (pixel_values is not None or image_embeds is not None) else None,
                    video_grid_thw=video_grid_thw if pixel_values_videos is not None else None,
                    attention_mask=attention_mask,
                )
        if position_ids.ndim == 2:
            batch_size, seq_length = position_ids.shape
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, seq_length))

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

    def get_embedding(self):
        return self.language_model.get_embedding()

    def get_decoder(self):
        return self.language_model


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen2VLConfig, model_type="qwen2_vl")
class Qwen2VLForConditionalGeneration(BaseVLMForConditionalGeneration[Qwen2VLModel, Qwen2VLConfig]):  # type: ignore
    """Qwen2-VL conditional generation model with LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen2_vl"
    _config_class = Qwen2VLConfig
    _base_model_class = Qwen2VLModel
    _output_class = Qwen2VLCausalLMOutputWithPast
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_vision_feature_config = False
    _pass_spatial_merge_size = True
    _set_vocab_size = True

    @property
    def visual(self):
        return self.base_model.visual

    def get_embedding(self):
        return self.base_model.get_embedding()

    def set_embeddings(self, value):
        self.base_model.set_embeddings(value)

    def get_video_features(
        self,
        pixel_values_videos: Float[Array, "batch temporal channels height width"],
        video_grid_thw: tuple | None = None,
        **kwargs,
    ) -> Float[Array, "batch num_tokens hidden"]:
        del kwargs
        return tp.cast(Array, self.base_model.get_video_features(pixel_values_videos, video_grid_thw))

    def get_image_features(
        self,
        pixel_values: Float[Array, "batch channels height width"],
        image_grid_thw: tuple | None = None,
        **kwargs,
    ) -> Float[Array, "batch num_patches hidden"]:
        del kwargs
        return tp.cast(Array, self.base_model.get_image_features(pixel_values, image_grid_thw))

    def compute_embedding(self, input_ids, *args, **kwargs):
        return self.base_model.compute_embedding(input_ids, *args, **kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] = None,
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
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Forward pass for Qwen2-VL conditional generation."""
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
            extra_base_kwargs={
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "rope_deltas": rope_deltas,
                "cache_position": cache_position,
                **kwargs,
            },
            output_class=Qwen2VLCausalLMOutputWithPast,
            return_image_hidden_states=False,
            include_rope_deltas=True,
            apply_logit_cap=True,
            sharding_fn=apply_logical_sharding,
        )
        if rope_deltas is not None and out.rope_deltas is None:
            out.rope_deltas = rope_deltas
        return out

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
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        rope_deltas=None,
        **kwargs,
    ):
        """Prepare KV cache, 3D mRoPE positions, and visual inputs for generation."""
        del kwargs
        batch_size, seq_len = input_ids.shape
        if past_key_values is None:
            if starts is None:
                starts = self.compute_prefill_length(input_ids, pad_token_id)
            past_key_values = self.init_cache(batch_size, max_length, starts, None, pad_token_id)

        model_inputs = {"inputs_embeds": inputs_embeds} if inputs_embeds is not None else {}
        attn_2d = jnp.ones((batch_size, seq_len), dtype="b1") if attention_mask is None else attention_mask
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
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, batch_size, seq_len))
            if rope_deltas is None:
                rope_deltas = jnp.full((batch_size, 1), jnp.max(position_ids) + 1 - seq_len, dtype=jnp.int32)
        elif position_ids is None:
            if image_grid_thw is not None or video_grid_thw is not None:
                position_ids, rope_deltas = self.base_model.get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attn_2d,
                )
            else:
                attn_int = attn_2d.astype(jnp.int32)
                pos = jnp.where(attn_int == 0, 1, jnp.cumsum(attn_int, axis=-1) - 1)
                position_ids = jnp.broadcast_to(pos[None, :, :], (3, batch_size, seq_len))
                rope_deltas = jnp.full((batch_size, 1), jnp.max(position_ids) + 1 - seq_len, dtype=jnp.int32)

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "attention_mask": extended_attention_mask,
                "mask_info": mask_info,
                "pixel_values": pixel_values,
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "rope_deltas": rope_deltas,
            }
        )
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        """Advance cache and position IDs, dropping prefill-only visual inputs."""
        model_kwargs["past_key_values"] = model_outputs.past_key_values
        if getattr(model_outputs, "rope_deltas", None) is not None:
            model_kwargs["rope_deltas"] = model_outputs.rope_deltas
        if model_kwargs.get("position_ids") is not None:
            pos = model_kwargs["position_ids"]
            model_kwargs["position_ids"] = pos[:, :, -1:] + 1 if pos.ndim == 3 else pos[:, -1:] + 1
        for k in ("pixel_values", "pixel_values_videos", "token_type_ids"):
            model_kwargs.pop(k, None)
        return model_kwargs

    def prepare_inputs_for_call(
        self,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        drop_ids: bool = True,
        **others,
    ):
        """Prepare call kwargs with M-RoPE position IDs computed from grid shapes."""
        attention_mask = others.get("attention_mask", None)
        mask_info = MaskInfo.dynamic_init(
            mask_info=others.get("mask_info", None),
            input_ids=others.get("input_ids"),
            inputs_embeds=others.get("inputs_embeds"),
            attention_mask=attention_mask,
        )
        input_ids = others.get("input_ids", None)
        target_length = input_ids.shape[1] if input_ids is not None else None
        attention_mask = token_attention_mask_from_mask_info(mask_info, target_length)
        rope_deltas = others.get("rope_deltas", None)
        position_ids = others.get("position_ids", None)

        if position_ids is None and input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            position_ids, rope_deltas = self.base_model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )
        elif position_ids is not None and position_ids.ndim == 2:
            bsz, seqlen = position_ids.shape
            position_ids = jnp.broadcast_to(position_ids[None, :, :], (3, bsz, seqlen))
            if rope_deltas is None:
                rope_deltas = jnp.full((bsz, 1), jnp.max(position_ids) + 1 - seqlen, dtype=jnp.int32)
        elif position_ids is None and input_ids is not None and (attention_mask is None or attention_mask.ndim == 2):
            bsz, seqlen = input_ids.shape
            if attention_mask is not None and attention_mask.ndim == 2:
                attn_int = attention_mask.astype(jnp.int32)
                pos = jnp.where(attn_int == 0, 1, jnp.cumsum(attn_int, axis=-1) - 1)
                position_ids = jnp.broadcast_to(pos[None, :, :], (3, bsz, seqlen))
                if rope_deltas is None:
                    rope_deltas = jnp.full((bsz, 1), jnp.max(position_ids) + 1 - seqlen, dtype=jnp.int32)
            else:
                position_ids = jnp.broadcast_to(jnp.arange(seqlen, dtype=jnp.int32)[None, None, :], (3, bsz, seqlen))
                if rope_deltas is None:
                    rope_deltas = jnp.zeros((bsz, 1), dtype=jnp.int32)

        if drop_ids and others.get("inputs_embeds") is not None:
            others.pop("input_ids", None)
        others.update(
            video_grid_thw=video_grid_thw,
            image_grid_thw=image_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            mask_info=mask_info,
        )
        return self._drop_trainer_only_kwargs(others)

    def get_static_arguments(self):
        return ("image_grid_thw", "video_grid_thw")
