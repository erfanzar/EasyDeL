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

"""PaliGemma vision-language model implementation (SigLIP + linear projector + Gemma)."""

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
from easydel.layers import RowParallelLinear
from easydel.modules._base import BaseVisionLanguageModule, has_concrete_no_tokens
from easydel.modules._base.vision_module import (
    BaseCompositeVLMModel,
    BaseVLMForConditionalGeneration,
    run_vlm_forward,
)

from .paligemma_configuration import PaliGemmaConfig


@auto_pytree
class PaliGemmaModelOutputWithPast(ModelOutput):
    """Base trunk output for PaliGemma."""

    last_hidden_state: Array | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None


class PaliGemmaMultiModalProjector(spx.Module):
    """Single linear layer mapping SigLIP patch features into the Gemma embedding space."""

    def __init__(
        self,
        config: PaliGemmaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the PaliGemma linear projector."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.linear = RowParallelLinear(
            config.vision_config.hidden_size,
            config.vision_config.projection_dim,
            use_bias=True,
            kernel_init=jax.nn.initializers.normal(0.02),
            param_dtype=param_dtype,
            dtype=dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, image_features: jax.Array) -> jax.Array:
        """Project SigLIP features to ``projection_dim``."""
        return checkpoint_name(self.linear(image_features), name="projector_linear")


@register_module(TaskType.BASE_VISION, config=PaliGemmaConfig, model_type="paligemma")
class PaliGemmaModel(BaseCompositeVLMModel):
    """PaliGemma base trunk with 1-indexed positions, prefix bidirectional masking, and Gemma sqrt-scaling parity."""

    _projector_class = PaliGemmaMultiModalProjector
    _output_class = PaliGemmaModelOutputWithPast
    _drop_gen_keys = ("pixel_values", "token_type_ids")

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del dtype, param_dtype, precision, rngs
        self.vocab_size = config.get_text_config().vocab_size

    def get_image_features(self, pixel_values: Array) -> Array:
        """Extract SigLIP ``last_hidden_state`` and project into Gemma hidden space."""
        selected = self.vision_tower(pixel_values).last_hidden_state
        return tp.cast(Array, self.multi_modal_projector(selected))

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        pixel_values: Array | None = None,
        image_features_valid_length: int | Int[Array, ""] | None = None,
        **kwargs,
    ) -> Array:
        """Merge pre-divided image features into text embeddings to preserve HF Gemma scaling parity."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        if image_features_valid_length is not None and (image_features is None or pixel_values is not None):
            raise ValueError(
                "`image_features_valid_length` requires precomputed `image_features` and no `pixel_values`."
            )
        text_config = self.config.get_text_config()
        image_token_id = self.config.image_token_id
        llm_input_ids = (
            jnp.where(input_ids == image_token_id, 0, input_ids)
            if image_token_id >= text_config.vocab_size
            else input_ids
        )
        inputs_embeds = super(BaseCompositeVLMModel, self).compute_embedding(llm_input_ids)
        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values)
        if image_features is not None:
            scaled = image_features / (text_config.hidden_size**0.5)
            inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                multimodal_embeddings=scaled.reshape(-1, scaled.shape[-1]).astype(inputs_embeds.dtype),
                placeholder_token_id=image_token_id,
                multimodal_embeddings_valid_length=image_features_valid_length,
            )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        image_features: Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        *,
        image_features_valid_length: int | Int[Array, ""] | None = None,
        **lm_kwargs,
    ) -> PaliGemmaModelOutputWithPast:
        """Merge visual features, build prefix-LM bidirectional mask + 1-indexed positions, and run Gemma."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if image_features_valid_length is not None:
            if image_features is None or pixel_values is not None:
                raise ValueError(
                    "`image_features_valid_length` requires precomputed `image_features` and no `pixel_values`."
                )
            if input_ids is None:
                raise ValueError("`input_ids` must be provided when `image_features_valid_length` is not None.")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        if pixel_values is not None and input_ids is None:
            raise ValueError("`input_ids` must be provided when `pixel_values` is not None.")
        if image_features is None and pixel_values is not None:
            image_features = self.get_image_features(pixel_values)
        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids, image_features=image_features, image_features_valid_length=image_features_valid_length
            )

        had_mask_info = mask_info is not None
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids + 1

        if token_type_ids is not None and not has_concrete_no_tokens(token_type_ids, (0,)):
            token_type_ids = jnp.asarray(token_type_ids, dtype=jnp.int32)
            visibility = mask_info.get_or_compute_attention_mask(dtype=jnp.bool_)
            if had_mask_info and attention_mask is not None:
                attn_arr = jnp.asarray(attention_mask)
                if attn_arr.ndim == 2:
                    valid_tok = (attn_arr != 0).astype(jnp.bool_)
                    visibility = visibility & (valid_tok[:, None, :, None] & valid_tok[:, None, None, :])
                else:
                    visibility = visibility & MaskInfo.from_attention_mask(attn_arr).get_or_compute_attention_mask(
                        dtype=jnp.bool_
                    )
            q_len, kv_len = visibility.shape[-2], visibility.shape[-1]
            is_prefix_q = token_type_ids == 0
            is_prefix_kv = (
                is_prefix_q
                if kv_len == q_len
                else jnp.pad(is_prefix_q, ((0, 0), (0, max(kv_len - q_len, 0))), constant_values=False)[:, :kv_len]
            )
            causal_2d = jnp.arange(kv_len, dtype=jnp.int32)[None, :] <= jnp.arange(q_len, dtype=jnp.int32)[:, None]
            prefix_2d = is_prefix_q[:, :, None] & is_prefix_kv[:, None, :]
            mask_info = mask_info.replace(
                attention_mask=visibility & (causal_2d[None, None, :, :] | prefix_2d[:, None, :, :]),
                causal_mask_baked_in=True,
                token_type_ids_baked_in=True,
            )
            object.__setattr__(mask_info, "_causal_baked", True)

        outputs = self.language_model(
            mask_info=mask_info,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            **lm_kwargs,
        )
        return self._build_output(outputs, image_features if pixel_values is not None else None)

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
    ):
        """Prepare 1-indexed generation inputs with optional ``pixel_values`` and ``token_type_ids``."""
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        if model_inputs.get("position_ids") is not None:
            model_inputs["position_ids"] = model_inputs["position_ids"] + 1
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids
        return model_inputs


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=PaliGemmaConfig, model_type="paligemma")
class PaliGemmaForConditionalGeneration(BaseVLMForConditionalGeneration[PaliGemmaModel, PaliGemmaConfig]):  # type: ignore
    """PaliGemma conditional-generation model with tied LM head by default."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "paligemma"
    _config_class = PaliGemmaConfig
    _base_model_class = PaliGemmaModel
    _supports_video = False
    _uses_mrope = False
    _vision_tower_name = "vision_tower"
    _projector_name = "multi_modal_projector"
    _language_model_name = "language_model"

    def __init__(
        self,
        config: PaliGemmaConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize PaliGemma with ``tie_word_embeddings=True`` and ``vision_feature_select_strategy='full'`` defaults."""
        BaseVisionLanguageModule.__init__(
            self,
            config=config,
            base_model_class=PaliGemmaModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            vision_feature_layer=getattr(config, "vision_feature_layer", -1),
            vision_feature_select_strategy=getattr(config, "vision_feature_select_strategy", "full"),
            image_token_index=config.image_token_id,
            tie_word_embeddings=getattr(config, "tie_word_embeddings", True),
            lm_head_bias=False,
        )

    def compute_embedding(
        self,
        input_ids,
        *args,
        image_features: Array | None = None,
        image_features_valid_length: int | Int[Array, ""] | None = None,
        **kwargs,
    ):
        """Delegate multimodal embedding computation to ``base_model``."""
        return self.base_model.compute_embedding(
            input_ids,
            *args,
            image_features=image_features,
            image_features_valid_length=image_features_valid_length,
            **kwargs,
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        token_type_ids: Array | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type:ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        *,
        image_features: Array | None = None,
        image_features_valid_length: int | Int[Array, ""] | None = None,
        **lm_kwargs,
    ) -> VLMCausalLMOutput:
        """Run PaliGemma multimodal forward pass and optionally compute LM logits."""
        extra = {
            "token_type_ids": token_type_ids,
            "image_features": image_features,
            "image_features_valid_length": image_features_valid_length,
            **lm_kwargs,
        }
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
            apply_logit_cap=False,
            sharding_fn=apply_logical_sharding,
        )
