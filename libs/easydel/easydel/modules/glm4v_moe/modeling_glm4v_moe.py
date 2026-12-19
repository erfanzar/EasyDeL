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

"""Spectrax implementation of GLM-4V-MoE vision-language model."""

import typing as tp

import jax
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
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
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.loss_utils import auxiliary_load_balancing_loss_func
from easydel.infra.modeling_outputs import ModelOutput, MoeModelOutput, VLMCausalLMOutput
from easydel.infra.utils import blockwise_ffn
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.modules._base.decoder_model import BaseDecoderModel
from easydel.modules._base.vision_module import BaseVLMForConditionalGeneration, run_vlm_forward
from easydel.modules.glm.modeling_glm import GlmAttention
from easydel.modules.glm4_moe.modeling_glm4_moe import Glm4MoeMLP, Glm4MoeMoE
from easydel.modules.glm4v.modeling_glm4v import Glm4vModel, Glm4vVisionModel

from .glm4v_moe_configuration import Glm4vMoeConfig, Glm4vMoeTextConfig, Glm4vMoeVisionConfig


@auto_pytree
class Glm4vMoeModelOutputWithPast(ModelOutput):
    """Base model output for GLM4V-MoE multimodal model."""

    last_hidden_state: Array | None = None
    past_key_values: TransformerCache | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    router_logits: tuple[Array] | None = None
    all_router_losses: tuple[Array] | None = None


class Glm4vMoeTextAttention(GlmAttention):
    """GLM4V-MoE text attention with NeoX-style rotary embeddings and optional QK norm."""

    def __init__(
        self,
        config: Glm4vMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize text attention layer."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            use_qk_norm=getattr(config, "use_qk_norm", False),
        )

    def _create_rotary(self, config: Glm4vMoeTextConfig, dtype: jnp.dtype):
        """Create NeoX-style RoPE over ``head_dim``."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=getattr(config, "rope_theta", 10000.0),
            is_neox_style=True,
        )


class Glm4vMoeTextDecoderLayer(TransformerDecoderLayer):
    """Pre-norm GLM4V-MoE decoder block selecting dense MLP or grouped MoE per ``layer_idx``."""

    _attn_class = Glm4vMoeTextAttention
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        mlp_cls = Glm4MoeMLP if layer_idx < config.first_k_dense_replace else Glm4MoeMoE
        return mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _call_mlp(self, hidden_states: Array) -> tuple[Array, Array | None]:
        if self.config.use_scan_mlp and isinstance(self.mlp, Glm4MoeMLP):
            return blockwise_ffn(lambda _h: self.mlp(_h)[0], hidden_states, self.config.scan_mlp_chunk_size), None
        return self.mlp(hidden_states)


@register_module(TaskType.BASE_VISION, config=Glm4vMoeConfig, model_type="glm4v_moe")
class Glm4vMoeVisionModel(Glm4vVisionModel):
    """Vision transformer encoder for GLM4V-MoE (shared with GLM4V)."""

    config_class = Glm4vMoeVisionConfig


@register_module(TaskType.BASE_MODULE, config=Glm4vMoeTextConfig, model_type="glm4v_moe")
class Glm4vMoeTextModel(BaseDecoderModel):
    """GLM4V-MoE text decoder backbone with hybrid dense/MoE layers and load-balancing losses."""

    config_class = Glm4vMoeTextConfig
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = Glm4vMoeTextDecoderLayer
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False
    _validate_sequence_length = False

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
        output_router_logits: bool | None = None,
    ) -> MoeModelOutput:
        """Run MoE text decoder and compute per-layer auxiliary load-balancing losses when requested."""
        resolved_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else getattr(self.config, "output_router_logits", False)
        )
        router_token_mask = None
        if resolved_router_logits:
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
            mask_info = MaskInfo.dynamic_init(
                mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
            )
            seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
            query_segments = mask_info.q_segment_ids
            if query_segments is not None:
                router_token_mask = query_segments >= 0
                if router_token_mask.ndim == 3:
                    router_token_mask = jnp.any(router_token_mask, axis=1)
                if router_token_mask.shape[-1] != seq_len:
                    views = past_key_values.views if past_key_values is not None else None
                    query_start = getattr(cache_metadata, "indexes", None)
                    if query_start is None and views is not None:
                        query_start = next((v.indexes for v in views if getattr(v, "indexes", None) is not None), None)
                    if query_start is None:
                        query_start = max(0, router_token_mask.shape[-1] - seq_len)
                    query_indices = jnp.asarray(query_start).reshape(-1, 1) + jnp.arange(seq_len)[None, :]
                    router_token_mask = jnp.take_along_axis(
                        router_token_mask, query_indices, axis=-1, mode="fill", fill_value=False
                    )

        out = self._run_decoder(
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
            output_router_logits=resolved_router_logits,
        )
        all_router_logits = getattr(out, "router_logits", None) if resolved_router_logits else None
        all_router_losses = (
            tuple(
                auxiliary_load_balancing_loss_func(
                    gate_logits=(logits,),
                    num_experts=self.config.n_routed_experts,
                    top_k=self.config.num_experts_per_tok,
                    attention_mask=router_token_mask,
                )
                for logits in all_router_logits
            )
            if resolved_router_logits and all_router_logits is not None
            else None
        )
        return MoeModelOutput(
            last_hidden_state=out.last_hidden_state,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            past_key_values=out.past_key_values,
            router_logits=all_router_logits,
            all_router_losses=all_router_losses,
        )


@register_module(TaskType.VISION_LM, config=Glm4vMoeConfig, model_type="glm4v_moe")
class Glm4vMoeModel(Glm4vModel):
    """GLM4V-MoE multimodal backbone combining ``Glm4vMoeVisionModel`` and ``Glm4vMoeTextModel``."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def __init__(
        self,
        config: Glm4vMoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize GLM4V-MoE vision tower and MoE text decoder."""
        EasyDeLBaseModule.__init__(
            self, config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.visual = Glm4vMoeVisionModel(
            config.vision_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.language_model = Glm4vMoeTextModel(
            config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        mask_info: MaskInfo | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        **kwargs,
    ) -> Glm4vMoeModelOutputWithPast:
        """Fuse vision and text inputs and run ``Glm4vMoeTextModel`` with 3D M-RoPE."""
        del cache_position, kwargs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else getattr(self.config, "output_router_logits", False)
        )
        inputs_embeds, position_ids, rope_deltas = self._prepare_glm4v_inputs(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
        )
        text_outputs = self.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        return Glm4vMoeModelOutputWithPast(
            last_hidden_state=text_outputs.last_hidden_state,
            past_key_values=text_outputs.past_key_values,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
            rope_deltas=rope_deltas,
            router_logits=text_outputs.router_logits,
            all_router_losses=text_outputs.all_router_losses,
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Glm4vMoeConfig, model_type="glm4v_moe")
class Glm4vMoeForConditionalGeneration(BaseVLMForConditionalGeneration[Glm4vMoeModel, Glm4vMoeConfig]):  # type: ignore
    """GLM4V-MoE conditional-generation model with MoE auxiliary loss."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "glm4v_moe"
    _config_class = Glm4vMoeConfig
    _base_model_class = Glm4vMoeModel
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_spatial_merge_size = True
    _pass_router_aux_loss_coef = True
    _set_vocab_size = True
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    @property
    def visual(self):
        """Return the vision encoder from the base model."""
        return self.base_model.visual

    @property
    def language_model(self):
        """Return the MoE text decoder from the base model."""
        return self.base_model.language_model

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | None = None, **kwargs):
        """Extract image features using the vision encoder."""
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw)

    def compute_embedding(self, input_ids, *args, **kwargs):
        """Delegate multimodal embedding computation to ``base_model``."""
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
        output_router_logits: bool | None = None,
        pixel_values: Array | None = None,
        pixel_values_videos: Array | None = None,
        image_grid_thw: Array | None = None,
        video_grid_thw: Array | None = None,
        rope_deltas: Array | None = None,
        cache_position: Array | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        """Run multimodal MoE forward pass and compute LM logits + router aux loss."""
        del kwargs
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else getattr(self.config, "output_router_logits", False)
        )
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
                "output_router_logits": output_router_logits,
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "rope_deltas": rope_deltas,
                "cache_position": cache_position,
            },
            output_class=VLMCausalLMOutput,
            return_image_hidden_states=False,
            include_rope_deltas=True,
            include_router_outputs=True,
            sharding_fn=apply_logical_sharding,
        )


__all__ = [
    "Glm4vMoeConfig",
    "Glm4vMoeForConditionalGeneration",
    "Glm4vMoeModel",
    "Glm4vMoeModelOutputWithPast",
    "Glm4vMoeTextConfig",
    "Glm4vMoeTextModel",
    "Glm4vMoeVisionConfig",
    "Glm4vMoeVisionModel",
]
