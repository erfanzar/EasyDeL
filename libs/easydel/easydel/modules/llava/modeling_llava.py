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

"""LLaVA (Large Language and Vision Assistant) model implementation."""

import jax
import jax.numpy as jnp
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
from easydel.infra.modeling_outputs import ModelOutput, VLMCausalLMOutput
from easydel.modules._base.vision_module import (
    BaseCompositeVLMModel,
    BaseVLMForConditionalGeneration,
    TwoLayerProjector,
    run_vlm_forward,
)

from .llava_configuration import LlavaConfig


@auto_pytree
class LlavaCausalLMOutputWithPast(ModelOutput):
    """Base output class for LLaVA autoregressive runs."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


class LlavaMultiModalProjector(TwoLayerProjector):
    """Two-layer MLP projecting vision encoder patch features into the LM embedding space."""

    def __init__(
        self,
        config: LlavaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the LLaVA two-layer multimodal projector."""
        self.config = config
        num_feature_layers = 1 if isinstance(config.vision_feature_layer, int) else len(config.vision_feature_layer)
        text_hidden = config.get_text_config().hidden_size
        super().__init__(
            config.vision_config.hidden_size * num_feature_layers,
            text_hidden,
            text_hidden,
            use_bias=config.multimodal_projector_bias,
            act_fn=config.projector_hidden_act,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


@register_module(TaskType.BASE_VISION, config=LlavaConfig, model_type="llava")
class LlavaModel(BaseCompositeVLMModel):
    """LLaVA composite trunk: vision tower + multimodal projector + language model."""

    _projector_class = LlavaMultiModalProjector
    _output_class = LlavaCausalLMOutputWithPast

    def get_image_features(self, pixel_values: Array, image_sizes: Array | None = None) -> Array:
        """Extract and project image features from the vision tower."""
        return super().get_image_features(pixel_values, image_sizes=image_sizes)


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=LlavaConfig, model_type="llava")
class LlavaForConditionalGeneration(BaseVLMForConditionalGeneration[LlavaModel, LlavaConfig]):  # type: ignore
    """LLaVA model for image-conditioned text generation."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "llava"
    _config_class = LlavaConfig
    _base_model_class = LlavaModel
    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    def get_image_features(
        self, pixel_values: Float[Array, "batch channels height width"], **kwargs
    ) -> Float[Array, "batch num_patches hidden"]:
        """Extract and project image features from ``pixel_values``."""
        return self.base_model.get_image_features(pixel_values, image_sizes=kwargs.get("image_sizes"))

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
        image_sizes: Array | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Run LLaVA multimodal forward pass and optionally compute LM logits."""
        extra = {"image_sizes": image_sizes, **lm_kwargs}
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
            extra_base_kwargs=extra,
            output_class=VLMCausalLMOutput,
            validate_input_ids_or_embeds=True,
            sharding_fn=apply_logical_sharding,
        )
