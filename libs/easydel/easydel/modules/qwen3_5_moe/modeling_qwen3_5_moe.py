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

"""Qwen3.5-MoE text and multimodal model wrappers."""

import jax
import jax.numpy as jnp
import spectrax as spx
from spectrax import common_types

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import MoeCausalLMOutput
from easydel.modules._base import BaseCausalLMModule
from easydel.modules._base.vision_module import BaseVLMForConditionalGeneration
from easydel.modules.qwen3_5.modeling_qwen3_5 import Qwen3_5MTPHead
from easydel.modules.qwen3_5.mtp import Qwen3_5MTPMixin, Qwen3_5VisionMTPMixin
from easydel.modules.qwen3_5.multimodal import qwen3_5_multimodal_forward
from easydel.modules.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM, Qwen3NextModel
from easydel.modules.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeModel,
    Qwen3VLMoeModelOutputWithPast,
    Qwen3VLMoeVisionTransformerPretrainedModel,
)

from .qwen3_5_moe_configuration import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig


def _mtp_mlp_is_moe(text_config) -> bool:
    """Return whether the MTP block FFN should use a sparse MoE block."""
    num_experts = int(getattr(text_config, "num_experts", 0) or 0)
    num_layers = int(getattr(text_config, "num_hidden_layers", 0) or 0)
    if num_experts <= 0 or num_layers <= 0:
        return False
    return bool(text_config.is_moe_layer(num_layers - 1))


@register_module(TaskType.BASE_MODULE, config=Qwen3_5MoeTextConfig, model_type="qwen3_5_moe_text")
class Qwen3_5MoeTextModel(Qwen3NextModel):
    """Qwen3.5-MoE text-only base model."""


@register_module(TaskType.CAUSAL_LM, config=Qwen3_5MoeTextConfig, model_type="qwen3_5_moe")
@register_module(TaskType.CAUSAL_LM, config=Qwen3_5MoeTextConfig, model_type="qwen3_5_moe_text")
class Qwen3_5MoeForCausalLM(Qwen3_5MTPMixin, Qwen3NextForCausalLM):
    """Qwen3.5-MoE text causal LM with optional MTP head."""

    _model_type = "qwen3_5_moe"
    _config_class = Qwen3_5MoeTextConfig

    def __init__(
        self,
        config: Qwen3_5MoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        BaseCausalLMModule.__init__(
            self,
            config=config,
            base_model_class=Qwen3_5MoeTextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )
        self.mtp = (
            Qwen3_5MTPHead(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                use_moe_mlp=_mtp_mlp_is_moe(config),
                rngs=rngs,
            )
            if int(getattr(config, "mtp_num_hidden_layers", 0)) > 0
            else None
        )

    def forward(
        self,
        input_ids: jnp.ndarray | None = None,
        inputs_embeds: jnp.ndarray | None = None,
        attention_mask: jnp.ndarray | None = None,
        mask_info=None,
        position_ids: jnp.ndarray | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode=None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Causal-LM forward with optional MTP auxiliary loss folded into ``aux_loss``."""
        outputs = super().forward(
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
            apply_lm_head=apply_lm_head,
        )
        mtp_mode = mode
        if mtp_mode is None and (past_key_values is not None or cache_metadata is not None):
            seq_len = (
                input_ids.shape[1]
                if input_ids is not None
                else (inputs_embeds.shape[1] if inputs_embeds is not None else None)
            )
            mtp_mode = common_types.MODE_DECODE if seq_len == 1 else common_types.MODE_PREFILL
        return self._maybe_add_mtp_aux_loss(
            outputs,
            input_ids,
            attention_mask,
            mtp_mode,
            mask_info=mask_info,
            position_ids=position_ids,
            apply_lm_head=apply_lm_head,
        )


@register_module(TaskType.BASE_MODULE, config=Qwen3_5MoeConfig, model_type="qwen3_5_moe")
@register_module(TaskType.VISION_LM, config=Qwen3_5MoeConfig, model_type="qwen3_5_moe")
class Qwen3_5MoeModel(Qwen3VLMoeModel):
    """Qwen3.5-MoE multimodal base model pairing Qwen3-VL-MoE vision encoder with :class:`Qwen3_5MoeTextModel`."""

    _visual_class = Qwen3VLMoeVisionTransformerPretrainedModel
    _language_model_class = Qwen3_5MoeTextModel

    def forward(
        self,
        input_ids: jax.Array | None = None,
        inputs_embeds: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        mask_info: object | None = None,
        position_ids: jax.Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        visual_pos_masks: jax.Array | None = None,
        deepstack_visual_embeds: list[jax.Array] | None = None,
        pixel_values: jax.Array | None = None,
        pixel_values_videos: jax.Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        cache_position: jax.Array | None = None,
        rope_deltas: jax.Array | None = None,
        mm_token_type_ids: jax.Array | None = None,
        image_embeds: jax.Array | None = None,
        output_router_logits: bool | None = None,
        **kwargs,
    ) -> Qwen3VLMoeModelOutputWithPast:
        """Forward pass through the Qwen3.5-MoE multimodal trunk."""
        del visual_pos_masks, deepstack_visual_embeds, cache_position, rope_deltas, kwargs
        return qwen3_5_multimodal_forward(
            self,
            output_class=Qwen3VLMoeModelOutputWithPast,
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
            pixel_values=pixel_values,
            image_embeds=image_embeds,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            image_max_grid_size=image_max_grid_size,
            video_max_grid_size=video_max_grid_size,
            mm_token_type_ids=mm_token_type_ids,
            output_router_logits=output_router_logits,
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen3_5MoeConfig, model_type="qwen3_5_moe")
class Qwen3_5MoeForConditionalGeneration(
    Qwen3_5VisionMTPMixin, BaseVLMForConditionalGeneration[Qwen3_5MoeModel, Qwen3_5MoeConfig]
):
    """Qwen3.5-MoE multimodal conditional generation model with optional MTP head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen3_5_moe"
    _config_class = Qwen3_5MoeConfig
    _base_model_class = Qwen3_5MoeModel
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_vision_feature_config = False
    _pass_spatial_merge_size = True
    _pass_router_aux_loss_coef = True
    _set_vocab_size = True

    def __init__(
        self,
        config: Qwen3_5MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.mtp = (
            Qwen3_5MTPHead(
                config=config.text_config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                use_moe_mlp=_mtp_mlp_is_moe(config.text_config),
                rngs=rngs,
            )
            if int(getattr(config.text_config, "mtp_num_hidden_layers", 0)) > 0
            else None
        )

    def forward(self, *args, apply_lm_head: bool = True, **kwargs):
        """Vision-language forward with optional MTP auxiliary loss folded into ``aux_loss``."""
        return self._vision_forward_with_mtp(super().forward, *args, apply_lm_head=apply_lm_head, **kwargs)

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model

    def get_decoder(self):
        return self.model.get_decoder()

    def get_video_features(
        self,
        pixel_values_videos: jax.Array,
        video_grid_thw: jax.Array | None = None,
        video_max_grid_size: int | None = None,
    ) -> tuple[tuple[jax.Array, ...], list[jax.Array]]:
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, video_max_grid_size)

    def get_image_features(
        self,
        pixel_values: jax.Array,
        image_grid_thw: jax.Array | None = None,
        image_max_grid_size: int | None = None,
    ) -> tuple[tuple[jax.Array, ...], list[jax.Array]]:
        return self.model.get_image_features(pixel_values, image_grid_thw, image_max_grid_size)

    def compute_embedding(self, input_ids, *args, **kwargs):
        return self.model.compute_embedding(input_ids, *args, **kwargs)


__all__ = [
    "Qwen3_5MoeConfig",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoeModel",
    "Qwen3_5MoeTextConfig",
    "Qwen3_5MoeTextModel",
]
