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

"""Qwen3.5 text and multimodal model wrappers."""

import copy
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import MoeCausalLMOutput
from easydel.infra.utils import auto_remat, blockwise_ffn
from easydel.layers import ColumnParallelLinear
from easydel.modules._base import BaseCausalLMModule
from easydel.modules._base.vision_module import BaseVLMForConditionalGeneration
from easydel.modules._drafting import resolve_dense_attn_mechanisms
from easydel.modules.qwen3_next.modeling_qwen3_next import (
    Qwen3NextForCausalLM,
    Qwen3NextFullAttention,
    Qwen3NextMLP,
    Qwen3NextModel,
    Qwen3NextRMSNorm,
    Qwen3NextSparseMoeBlock,
)
from easydel.modules.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VisionTransformerPretrainedModel,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
)

from .mtp import Qwen3_5MTPMixin, Qwen3_5VisionMTPMixin
from .multimodal import qwen3_5_multimodal_forward
from .qwen3_5_configuration import Qwen3_5Config, Qwen3_5TextConfig


@dataclass(frozen=True)
class Qwen3_5MTPOutput:
    """Output of :class:`Qwen3_5MTPHead`."""

    last_hidden_state: Float[Array, "batch seq_len hidden"]
    past_key_values: tuple[TransformerCacheView | RaggedPagesCacheView | None, ...] | None = None


class Qwen3_5MTPLayer(spx.Module):
    """Single Multi-Token Prediction (MTP) transformer block with full attention and dense or MoE FFN."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        use_moe_mlp: bool = False,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.is_moe = use_moe_mlp

        mtp_attn_config = copy.copy(config)
        mtp_attn_config.attn_mechanism, mtp_attn_config.decode_attn_mechanism = resolve_dense_attn_mechanisms(config)
        self.self_attn = Qwen3NextFullAttention(
            config=mtp_attn_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        mlp_cls = Qwen3NextSparseMoeBlock if use_moe_mlp else Qwen3NextMLP
        self.mlp = mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
    ) -> tuple[Float[Array, "batch seq_len hidden"], TransformerCacheView | RaggedPagesCacheView | None]:
        """Run one MTP block returning ``(updated_hidden_states, updated_cache_view)``."""
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states),
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            False,
            frequencies,
        )
        hidden_states = checkpoint_name(hidden_states + attn_out.attention_output, "mtp_attn_residual")
        h = self.post_attention_layernorm(hidden_states)
        if self.is_moe:
            h, _ = self.mlp(h)
        elif self.config.use_scan_mlp:
            h = blockwise_ffn(self.mlp, h, self.config.scan_mlp_chunk_size)
        else:
            h = self.mlp(h)
        return checkpoint_name(hidden_states + h, "mtp_mlp_residual"), attn_out.cache_view


class Qwen3_5MTPHead(spx.Module):
    """DeepSeek-V3-style Multi-Token Prediction (MTP) head for Qwen3.5 / Qwen3.5-MoE."""

    owns_operation_cache = True

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        use_moe_mlp: bool = False,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.use_moe_mlp = use_moe_mlp

        num_mtp_layers = int(getattr(config, "mtp_num_hidden_layers", 0))
        if num_mtp_layers < 1:
            raise ValueError(
                f"Qwen3_5MTPHead requires mtp_num_hidden_layers >= 1, got {num_mtp_layers}. "
                "Set config.mtp_num_hidden_layers > 0 to enable the head."
            )
        self.num_mtp_layers = num_mtp_layers

        self.fc = ColumnParallelLinear(
            2 * config.hidden_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.pre_fc_norm_hidden = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.pre_fc_norm_embedding = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

        remat_layer = auto_remat(
            Qwen3_5MTPLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList(
            [
                remat_layer(
                    config=config,
                    layer_idx=i,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    precision=precision,
                    use_moe_mlp=use_moe_mlp,
                    rngs=rngs,
                )
                for i in range(num_mtp_layers)
            ]
        )
        self.norm = Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def forward(
        self,
        prev_hidden_states: Float[Array, "batch seq_len hidden"],
        next_token_embeds: Float[Array, "batch seq_len hidden"],
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        attention_mask: Float[Array, "batch seq_len"] | None = None,
    ) -> Qwen3_5MTPOutput:
        """Fuse ``[embedding, hidden]``, run MTP blocks, and return :class:`Qwen3_5MTPOutput`."""
        fused = jnp.concatenate(
            [self.pre_fc_norm_embedding(next_token_embeds), self.pre_fc_norm_hidden(prev_hidden_states)], axis=-1
        )
        h = apply_logical_sharding(
            self.fc(fused),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        batch_size, seq_len = h.shape[:2]
        if mask_info is None:
            mask_info = MaskInfo.dynamic_init(
                mask_info=None, input_ids=None, inputs_embeds=h, attention_mask=attention_mask
            )
        if position_ids is None:
            position_ids = (
                mask_info.q_position_ids
                if hasattr(mask_info, "q_position_ids")
                else jnp.arange(seq_len, dtype=jnp.int32)[None, :].repeat(batch_size, axis=0)
            )

        views = past_key_values.views if past_key_values is not None else None
        new_views: list[TransformerCacheView | RaggedPagesCacheView | None] = []
        for i, layer in enumerate(self.layers):
            cv_in = views[i] if views is not None and i < len(views) else None
            h, cv_out = layer(h, mask_info, position_ids, mode, cv_in, cache_metadata, frequencies)
            new_views.append(cv_out)

        return Qwen3_5MTPOutput(
            last_hidden_state=checkpoint_name(self.norm(h), "mtp_output"),
            past_key_values=tuple(new_views) or None,
        )


@register_module(TaskType.BASE_MODULE, config=Qwen3_5TextConfig, model_type="qwen3_5_text")
class Qwen3_5TextModel(Qwen3NextModel):
    """Qwen3.5 text-only base model."""


@register_module(TaskType.CAUSAL_LM, config=Qwen3_5TextConfig, model_type="qwen3_5")
@register_module(TaskType.CAUSAL_LM, config=Qwen3_5TextConfig, model_type="qwen3_5_text")
class Qwen3_5ForCausalLM(Qwen3_5MTPMixin, Qwen3NextForCausalLM):
    """Qwen3.5 text causal LM with optional Multi-Token Prediction (MTP) head."""

    _model_type = "qwen3_5"
    _config_class = Qwen3_5TextConfig

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        BaseCausalLMModule.__init__(
            self,
            config=config,
            base_model_class=Qwen3_5TextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )
        self.mtp = (
            Qwen3_5MTPHead(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
            if int(getattr(config, "mtp_num_hidden_layers", 0)) > 0
            else None
        )

    def _remap_legacy_native_keys(self, state: dict, expected_leaves: dict) -> dict:
        """Remap VLM-nested ``model.language_model.*`` keys onto ``model.*``."""
        for key in list(state):
            if key in expected_leaves or len(key) < 3 or key[1:3] != ("model", "language_model"):
                continue
            target = (key[0], "model", *key[3:])
            if target in expected_leaves and target not in state:
                state[target] = state.pop(key)
        return state

    def _upgrade_legacy_native_state(self, state: dict, expected_leaves: dict) -> dict:
        state = self._remap_legacy_native_keys(state, expected_leaves)
        return super()._upgrade_legacy_native_state(state, expected_leaves)

    def forward(
        self,
        input_ids: jax.Array | None = None,
        inputs_embeds: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        mask_info=None,
        position_ids: jax.Array | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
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


@register_module(TaskType.BASE_MODULE, config=Qwen3_5Config, model_type="qwen3_5")
@register_module(TaskType.VISION_LM, config=Qwen3_5Config, model_type="qwen3_5")
class Qwen3_5Model(Qwen3VLModel):
    """Qwen3.5 multimodal base model pairing Qwen3-VL vision encoder with :class:`Qwen3_5TextModel`."""

    _visual_class = Qwen3VisionTransformerPretrainedModel
    _language_model_class = Qwen3_5TextModel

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
        image_embeds: jax.Array | None = None,
        pixel_values_videos: jax.Array | None = None,
        image_grid_thw: tuple | None = None,
        video_grid_thw: tuple | None = None,
        image_max_grid_size: int | None = None,
        video_max_grid_size: int | None = None,
        cache_position: jax.Array | None = None,
        rope_deltas: jax.Array | None = None,
        mm_token_type_ids: jax.Array | None = None,
        **kwargs,
    ) -> Qwen3VLModelOutputWithPast:
        """Forward pass through the Qwen3.5 multimodal trunk."""
        del visual_pos_masks, deepstack_visual_embeds, cache_position, rope_deltas, kwargs
        return qwen3_5_multimodal_forward(
            self,
            output_class=Qwen3VLModelOutputWithPast,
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
        )


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen3_5Config, model_type="qwen3_5")
class Qwen3_5ForConditionalGeneration(
    Qwen3_5VisionMTPMixin, BaseVLMForConditionalGeneration[Qwen3_5Model, Qwen3_5Config]
):
    """Qwen3.5 multimodal conditional generation model with optional MTP head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen3_5"
    _config_class = Qwen3_5Config
    _base_model_class = Qwen3_5Model
    _supports_video = True
    _uses_mrope = True
    _vision_tower_name = "visual"
    _projector_name = "merger"
    _language_model_name = "language_model"
    _pass_vision_feature_config = False
    _pass_spatial_merge_size = True
    _set_vocab_size = True

    def __init__(
        self,
        config: Qwen3_5Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.mtp = (
            Qwen3_5MTPHead(
                config=config.text_config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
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
    "Qwen3_5Config",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MTPHead",
    "Qwen3_5MTPLayer",
    "Qwen3_5MTPOutput",
    "Qwen3_5Model",
    "Qwen3_5TextConfig",
    "Qwen3_5TextModel",
]
