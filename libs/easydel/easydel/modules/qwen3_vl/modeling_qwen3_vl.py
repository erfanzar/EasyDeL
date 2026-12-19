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

"""Qwen3-VL multimodal model implementation for EasyDeL."""

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import BaseModelOutput, ModelOutput, VLMCausalLMOutput
from easydel.layers import VisionPatchEmbed
from easydel.layers.attention import block_diagonal_bias
from easydel.layers.mlp import GatedMLP, UngatedMLP
from easydel.modules._base import BaseVisionLanguageModule, TransformerDecoderLayer
from easydel.modules._base.vision_module import (
    BaseDeepStackDecoderModel,
    BaseQwen3VisionTransformer,
    BaseQwenVLModel,
    BaseVLMForConditionalGeneration,
    LegacyVLMOutputMixin,
    PackedVisionAttention,
    PackedVisionBlock,
    QKNormCausalAttention,
    VisionPatchMerger,
    compute_mrope_position_ids,
    run_vlm_forward,
)

from .qwen3_vl_configuration import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig


@auto_pytree
class Qwen3VLCausalLMOutputWithPast(LegacyVLMOutputMixin, VLMCausalLMOutput):
    """Causal LM output for Qwen3-VL preserving legacy positional constructor and field ordering."""

    _legacy_field_order = (
        "loss",
        "logits",
        "past_key_values",
        "hidden_states",
        "attentions",
        "rope_deltas",
        "image_hidden_states",
    )

    loss: Array | None = None
    logits: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None

    def __init__(
        self,
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=None,
        attentions=None,
        rope_deltas=None,
        image_hidden_states=None,
        **kwargs,
    ):
        """Preserve the original positional API while accepting unified VLM fields."""
        super().__init__(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            rope_deltas=rope_deltas,
            image_hidden_states=image_hidden_states,
            **kwargs,
        )


@auto_pytree
class Qwen3VLModelOutputWithPast(ModelOutput):
    """Base-model output for Qwen3-VL carrying mRoPE ``rope_deltas``."""

    last_hidden_state: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    loop_aux_hidden_states: tuple[Array, ...] | None = None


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
) -> tuple[jax.Array, jax.Array]:
    """Calculate 3D mRoPE ``(position_ids, mrope_position_deltas)`` for Qwen3-VL (per-frame video timestamps)."""
    return compute_mrope_position_ids(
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
        split_video_frames=True,
    )


merge_multimodal_embeddings = BaseVisionLanguageModule.merge_multimodal_embeddings
create_attention_mask = block_diagonal_bias


class Qwen3VLVisionPatchEmbed(VisionPatchEmbed):
    """3D convolution patch embedding for Qwen3-VL vision encoder (``use_bias=True``)."""

    def __init__(
        self,
        config: Qwen3VLVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ) -> None:
        self.config = config
        self.hidden_size = config.hidden_size
        super().__init__(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
            precision=precision,
            dtype=dtype,
            param_dtype=param_dtype,
            partition_manager=config.runtime_sharding_resolver,
            rngs=rngs,
            use_bias=True,
        )


class Qwen3VLVisionPatchMerger(VisionPatchMerger):
    """Spatial patch merger for Qwen3-VL vision encoder."""


class Qwen3VLVisionMLP(UngatedMLP):
    """Two-layer feed-forward network for Qwen3-VL vision blocks."""

    _up_proj_name = "linear_fc1"
    _down_proj_name = "linear_fc2"
    _use_bias = True
    _act_attr_name = "act"
    _apply_logical_sharding_in_forward = False
    _checkpoint_names = (None, None, None, None)


class Qwen3VLVisionAttention(PackedVisionAttention):
    """Packed 2D-RoPE self-attention for Qwen3-VL vision encoder."""

    def forward(
        self,
        hidden_states: Array,
        cu_seqlens: Array,
        rotary_pos_emb: Array = None,
    ) -> Array:
        """Apply packed self-attention with 2D rotary embeddings."""
        return self._run_packed_attention(hidden_states, cu_seqlens, rotary_pos_emb=rotary_pos_emb)


class Qwen3VLVisionBlock(PackedVisionBlock):
    """Pre-norm vision transformer block for Qwen3-VL."""

    _attn_class = Qwen3VLVisionAttention
    _mlp_class = Qwen3VLVisionMLP
    _mlp_takes_layer_idx = True


@register_module(TaskType.BASE_VISION, config=Qwen3VLConfig, model_type="qwen3_vl")
class Qwen3VisionTransformerPretrainedModel(BaseQwen3VisionTransformer):
    """Qwen3-VL vision transformer encoder with DeepStack feature mergers."""

    config_class = Qwen3VLVisionConfig
    _block_class = Qwen3VLVisionBlock
    _merger_class = Qwen3VLVisionPatchMerger
    _patch_embed_class = Qwen3VLVisionPatchEmbed


class Qwen3VLTextMLP(GatedMLP):
    """SwiGLU feed-forward network for Qwen3-VL text decoder."""


class Qwen3VLTextAttention(QKNormCausalAttention):
    """Causal self-attention with per-head Q/K RMSNorm and optional sliding window."""


class Qwen3VLTextDecoderLayer(TransformerDecoderLayer):
    """Pre-norm transformer decoder layer for Qwen3-VL."""

    _attn_class = Qwen3VLTextAttention
    _mlp_class = Qwen3VLTextMLP
    _mlp_takes_layer_idx = True


@register_module(TaskType.BASE_MODULE, config=Qwen3VLTextConfig, model_type="qwen3_vl")
class Qwen3VLTextModel(BaseDeepStackDecoderModel):
    """Qwen3-VL text decoder backbone with 3D mRoPE and DeepStack visual injection."""

    _layer_class = Qwen3VLTextDecoderLayer


@register_module(TaskType.VISION_LM, config=Qwen3VLConfig, model_type="qwen3_vl")
class Qwen3VLModel(BaseQwenVLModel):
    """Qwen3-VL multimodal trunk combining vision encoder and text decoder."""

    _visual_class = Qwen3VisionTransformerPretrainedModel
    _language_model_class = Qwen3VLTextModel
    _output_class = Qwen3VLModelOutputWithPast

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
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        cache_position: Array | None = None,
    ) -> BaseModelOutput:
        """Encode optional image/video inputs, merge visual embeddings, and run ``language_model``."""
        return self._run_qwen_vl_forward(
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
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_max_grid_size=image_max_grid_size,
            video_max_grid_size=video_max_grid_size,
            cache_position=cache_position,
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen3VLConfig, model_type="qwen3_vl")
class Qwen3VLForConditionalGeneration(BaseVLMForConditionalGeneration[Qwen3VLModel, Qwen3VLConfig]):
    """Qwen3-VL conditional generation model with LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen3_vl"
    _config_class = Qwen3VLConfig
    _base_model_class = Qwen3VLModel
    _output_class = Qwen3VLCausalLMOutputWithPast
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
        """Backward-compatible alias for ``self.model.visual``."""
        return self.model.visual

    @property
    def language_model(self):
        """Backward-compatible alias for ``self.model.language_model``."""
        return self.model.language_model

    def get_decoder(self):
        """Return ``self.model.get_decoder()``."""
        return self.model.get_decoder()

    def get_image_features(
        self,
        pixel_values: Array,
        image_grid_thw: Array | None = None,
        image_max_grid_size: int | None = None,
    ) -> tuple[tuple[Array, ...], list[Array]]:
        """Encode images and return per-image embeddings and DeepStack features."""
        return self.model.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)

    def get_video_features(
        self,
        pixel_values_videos: Array,
        video_grid_thw: Array | None = None,
        video_max_grid_size: int | None = None,
    ) -> tuple[tuple[Array, ...], list[Array]]:
        """Encode videos and return per-video embeddings and DeepStack features."""
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def compute_embedding_with_info(
        self, input_ids, *args, deepstack_image_embeds=None, deepstack_video_embeds=None, **kwargs
    ):
        """Prepare embeddings and cached/native DeepStack metadata in one pass."""
        return self.model.compute_embedding_with_info(
            input_ids,
            *args,
            deepstack_image_embeds=deepstack_image_embeds,
            deepstack_video_embeds=deepstack_video_embeds,
            **kwargs,
        )

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``self.model``."""
        return self.model.compute_embedding(input_ids, *args, **kwargs)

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
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        cache_position: Array | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Forward pass for Qwen3-VL conditional generation."""
        del kwargs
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
            extra_base_kwargs={
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "image_max_grid_size": image_max_grid_size,
                "video_max_grid_size": video_max_grid_size,
                "cache_position": cache_position,
            },
            output_class=Qwen3VLCausalLMOutputWithPast,
            return_image_hidden_states=False,
            include_rope_deltas=True,
            apply_logit_cap=True,
            sharding_fn=apply_logical_sharding,
        )
