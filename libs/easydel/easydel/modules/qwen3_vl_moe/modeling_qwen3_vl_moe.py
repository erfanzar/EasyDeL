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

"""Qwen3-VL-MoE multimodal model implementation for EasyDeL."""

import jax
import jax.numpy as jnp
import numpy as np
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
from easydel.infra.modeling_outputs import BaseModelOutput, ModelOutput, MoeCausalLMOutput, VLMCausalLMOutput
from easydel.layers import BaseMoeModule, ColumnParallelLinear, MoeLoadBalancingStrategy, MoeRoutingStrategy
from easydel.layers.moe import GatedMoEExperts, normalize_selected_weights
from easydel.modules._base import TransformerDecoderLayer
from easydel.modules._base.vision_module import (
    BaseDeepStackDecoderModel,
    BaseQwenVLModel,
    BaseVLMForConditionalGeneration,
    LegacyVLMOutputMixin,
    run_vlm_forward,
)
from easydel.modules.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VisionTransformerPretrainedModel,
    Qwen3VLTextAttention,
    Qwen3VLTextMLP,
)
from easydel.modules.qwen3_vl.modeling_qwen3_vl import get_rope_index as qwen3_vl_get_rope_index
from easydel.modules.qwen3_vl.modeling_qwen3_vl import merge_multimodal_embeddings as merge_multimodal_embeddings

from .qwen3_vl_moe_configuration import Qwen3VLMoeConfig, Qwen3VLMoeTextConfig, Qwen3VLMoeVisionConfig


@auto_pytree
class Qwen3VLMoeCausalLMOutputWithPast(LegacyVLMOutputMixin, VLMCausalLMOutput):
    """Causal LM output for Qwen3-VL-MoE preserving legacy positional constructor and field ordering."""

    _legacy_field_order = (
        "loss",
        "logits",
        "past_key_values",
        "hidden_states",
        "attentions",
        "rope_deltas",
        "image_hidden_states",
        "router_logits",
    )

    loss: Array | None = None
    logits: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    image_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None
    router_logits: tuple[Array] | None = None

    def __init__(
        self,
        loss=None,
        logits=None,
        past_key_values=None,
        hidden_states=None,
        attentions=None,
        rope_deltas=None,
        image_hidden_states=None,
        router_logits=None,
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
            router_logits=router_logits,
            **kwargs,
        )


@auto_pytree
class Qwen3VLMoeModelOutputWithPast(ModelOutput):
    """Base-model output for Qwen3-VL-MoE carrying mRoPE deltas and MoE router logits."""

    last_hidden_state: Array = None
    past_key_values: list[Array] | None = None
    hidden_states: tuple[Array] | None = None
    attentions: tuple[Array] | None = None
    rope_deltas: Array | None = None
    router_logits: tuple[Array] | None = None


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
    """Calculate 3D mRoPE ``(position_ids, mrope_position_deltas)`` for Qwen3-VL-MoE."""
    return qwen3_vl_get_rope_index(
        input_ids=input_ids,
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
    )


@register_module(TaskType.BASE_VISION, config=Qwen3VLMoeConfig, model_type="qwen3_vl_moe")
class Qwen3VLMoeVisionTransformerPretrainedModel(Qwen3VisionTransformerPretrainedModel):
    """Qwen3-VL-MoE vision tower (structurally identical to Qwen3-VL)."""

    config_class = Qwen3VLMoeVisionConfig


Qwen3VLMoeTextAttention = Qwen3VLTextAttention


class Qwen3VLMoeTextMLP(Qwen3VLTextMLP):
    """Dense SwiGLU block sharing Qwen3-VL's parameter and checkpoint layout."""


class Qwen3VLMoeMLPStack(GatedMoEExperts):
    """Fused-layout MoE expert MLP stack for Qwen3-VL-MoE."""

    def __init__(
        self,
        config: Qwen3VLMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            fusion_mode="fused",
            rngs=rngs,
        )


class Qwen3VLMoeTextSparseBlock(BaseMoeModule):
    """Sparse Mixture-of-Experts block for Qwen3-VL-MoE text decoder."""

    normalize_selected_weights = staticmethod(normalize_selected_weights)

    def __init__(
        self,
        config: Qwen3VLMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K if config.norm_topk_prob else MoeRoutingStrategy.TOP_K_NDIV,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        if config.norm_topk_prob and self.moe_hooks.refine_weights_hook is None and self.moe_hooks.select_hook is None:
            self.moe_hooks = self.moe_hooks.replace(refine_weights_hook=self.normalize_selected_weights)
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.experts = Qwen3VLMoeMLPStack(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.layer_idx: int | None = None

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Route tokens through top-k experts and return ``(output, router_logits)``."""
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Qwen3VLMoeTextDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer with conditional sparse MoE vs dense SwiGLU MLP."""

    _attn_class = Qwen3VLMoeTextAttention

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        self.is_moe = (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and ((layer_idx + 1) % config.decoder_sparse_step == 0)
        )
        if self.is_moe:
            mlp = Qwen3VLMoeTextSparseBlock(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
            mlp.layer_idx = layer_idx
            return mlp
        return Qwen3VLMoeTextMLP(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, layer_idx=layer_idx
        )

    def _should_scan_mlp(self) -> bool:
        return not self.is_moe and super()._should_scan_mlp()

    def _filter_router_logits_by_flag(self) -> bool:
        return True


@register_module(TaskType.BASE_MODULE, config=Qwen3VLMoeTextConfig, model_type="qwen3_vl_moe")
class Qwen3VLMoeTextModel(BaseDeepStackDecoderModel):
    """Qwen3-VL-MoE text decoder backbone with 3D mRoPE, MoE, and DeepStack injection."""

    _layer_class = Qwen3VLMoeTextDecoderLayer
    _output_router_logits_supported = True

    def __init__(
        self,
        config: Qwen3VLMoeTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        assert isinstance(config, Qwen3VLMoeTextConfig), (
            f"expected config to be of type Qwen3VLMoeTextConfig but got {type(config)}"
        )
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
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        visual_pos_masks: Bool[Array, "batch seq_len"] | None = None,
        deepstack_visual_embeds: list[Array] | None = None,
    ) -> BaseModelOutput:
        """Forward pass through the Qwen3-VL-MoE text decoder."""
        out = self._run_deepstack_decoder(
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
            output_router_logits=output_router_logits,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        return MoeCausalLMOutput(  # pyright: ignore[reportReturnType]
            last_hidden_state=out.last_hidden_state,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            past_key_values=out.past_key_values,
            router_logits=getattr(out, "router_logits", None),
        )


@register_module(TaskType.VISION_LM, config=Qwen3VLMoeConfig, model_type="qwen3_vl_moe")
class Qwen3VLMoeModel(BaseQwenVLModel):
    """Qwen3-VL-MoE multimodal trunk combining vision encoder and MoE text decoder."""

    _visual_class = Qwen3VLMoeVisionTransformerPretrainedModel
    _language_model_class = Qwen3VLMoeTextModel
    _output_class = Qwen3VLMoeModelOutputWithPast
    _supports_router_logits = True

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
        """Encode optional image/video inputs, merge visual embeddings, and run MoE ``language_model``."""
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
            output_router_logits=output_router_logits,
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


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen3VLMoeConfig, model_type="qwen3_vl_moe")
class Qwen3VLMoeForConditionalGeneration(BaseVLMForConditionalGeneration[Qwen3VLMoeModel, Qwen3VLMoeConfig]):
    """Qwen3-VL-MoE conditional generation model with LM head and MoE auxiliary loss."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen3_vl_moe"
    _config_class = Qwen3VLMoeConfig
    _base_model_class = Qwen3VLMoeModel
    _output_class = Qwen3VLMoeCausalLMOutputWithPast
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_vision_feature_config = False
    _pass_spatial_merge_size = True
    _pass_router_aux_loss_coef = True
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
        output_router_logits: bool | None = None,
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
        """Forward pass for Qwen3-VL-MoE conditional generation."""
        del kwargs
        output_router_logits = (
            output_router_logits
            if output_router_logits is not None
            else self.config.get_text_config().output_router_logits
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
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
                "pixel_values_videos": pixel_values_videos,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "image_max_grid_size": image_max_grid_size,
                "video_max_grid_size": video_max_grid_size,
                "cache_position": cache_position,
            },
            output_class=Qwen3VLMoeCausalLMOutputWithPast,
            return_image_hidden_states=False,
            include_rope_deltas=True,
            include_router_outputs=True,
            apply_logit_cap=True,
            sharding_fn=apply_logical_sharding,
        )
