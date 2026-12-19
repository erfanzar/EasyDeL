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

"""Spectrax implementation of the Aya Vision multimodal model."""

import typing as tp

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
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
from easydel.infra.utils import ACT2FN
from easydel.layers import RowParallelLinear
from easydel.layers.norms import LayerNorm
from easydel.modules._base import pixel_unshuffle_grid
from easydel.modules._base.vision_module import (
    BaseCompositeVLMModel,
    BaseVLMForConditionalGeneration,
    run_vlm_forward,
)

from .aya_vision_configuration import AyaVisionConfig


@auto_pytree
class AyaVisionCausalLMOutputWithPast(ModelOutput):
    """Base output class for AyaVision autoregressive runs."""

    loss: Array | None = None
    logits: Array = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    last_hidden_state: Array | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


class AyaVisionMultiModalProjector(spx.Module):
    """Pixel-shuffle + LayerNorm + SwiGLU multimodal projector for AyaVision."""

    def __init__(
        self,
        config: AyaVisionConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize pixel-shuffle LayerNorm and gated SiLU projections."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.downsample_factor = config.downsample_factor
        self.alignment_intermediate_size = getattr(
            config, "alignment_intermediate_size", config.get_text_config().hidden_size
        )
        in_dim = config.vision_config.hidden_size * (config.downsample_factor**2)
        self.layernorm = LayerNorm(
            in_dim, epsilon=config.adapter_layer_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.linear_1 = RowParallelLinear(
            in_dim,
            self.alignment_intermediate_size,
            use_bias=True,
            kernel_init=jax.nn.initializers.normal(0.02),
            param_dtype=param_dtype,
            dtype=dtype,
            precision=precision,
            rngs=rngs,
        )
        self.act = ACT2FN["silu"]
        self.linear_2 = RowParallelLinear(
            self.alignment_intermediate_size // 2,
            config.get_text_config().hidden_size,
            use_bias=True,
            kernel_init=jax.nn.initializers.normal(0.02),
            param_dtype=param_dtype,
            dtype=dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, image_features: jax.Array) -> jax.Array:
        """Apply pixel-shuffle downsampling, LayerNorm, and gated projection."""
        image_features = self.layernorm(self.pixel_shuffle(image_features))
        hidden_states = checkpoint_name(self.linear_1(image_features), name="mlp_gate")
        x, gate = jnp.split(hidden_states, 2, axis=-1)
        return checkpoint_name(self.linear_2(self.act(gate) * x), name="mlp_output")

    def pixel_shuffle(self, image_features: jax.Array) -> jax.Array:
        """Downsample a square patch grid into channels by ``self.downsample_factor``."""
        batch_size, seq_length, _ = image_features.shape
        side = int(seq_length**0.5)
        grid = image_features.reshape(batch_size, side, side, -1)
        return pixel_unshuffle_grid(grid, int(side / self.downsample_factor), int(side / self.downsample_factor))


@register_module(TaskType.BASE_VISION, config=AyaVisionConfig, model_type="aya_vision")
class AyaVisionModel(BaseCompositeVLMModel):
    """AyaVision composite trunk: SigLIP vision tower + pixel-shuffle projector + Cohere2 LM."""

    _projector_class = AyaVisionMultiModalProjector
    _output_class = AyaVisionCausalLMOutputWithPast
    _image_token_id_attr = "image_token_index"
    _drop_gen_keys = ("pixel_values",)

    def get_image_features(self, pixel_values: Array) -> Array:
        """Extract and project image features from the vision tower."""
        image_features = self.vision_tower(pixel_values, output_hidden_states=True)
        selected = image_features.hidden_states[self.vision_feature_layer]
        if self.vision_feature_select_strategy == "default":
            selected = selected[:, 1:]
        return tp.cast(Array, self.multi_modal_projector(selected))

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        **kwargs,
    ) -> Array:
        """Compute text embeddings with image features merged at ``image_token_index``."""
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

    def get_decoder(self) -> spx.Module:
        """Return the language model decoder."""
        return self.language_model

    def get_lm_head(self) -> spx.Module:
        """Delegate to the underlying language model's LM head."""
        return self.language_model.get_lm_head()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=AyaVisionConfig, model_type="aya_vision")
class AyaVisionForConditionalGeneration(BaseVLMForConditionalGeneration[AyaVisionModel, AyaVisionConfig]):  # type: ignore
    """AyaVision model for image-conditioned text generation."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "aya_vision"
    _config_class = AyaVisionConfig
    _base_model_class = AyaVisionModel
    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    def compute_embedding(self, input_ids: Int[Array, "batch seq_len"], *args, **kwargs) -> Array:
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
        """Run AyaVision multimodal forward pass and optionally compute LM logits."""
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
