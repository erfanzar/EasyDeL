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

"""Qwen4-MoE — multimodal hybrid GatedDeltaNet / Qwen Sparse Attention MoE model."""

from __future__ import annotations

import typing as tp
from typing import ClassVar

import jax
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from jax import numpy as jnp

from easydel.infra.factory import TaskType, register_module
from easydel.layers import GatedMoEExperts, RMSNorm, TopKRouter
from easydel.layers.embeddings import PLELayer
from easydel.layers.mlp import GatedMLP
from easydel.modules.qwen3_next.modeling_qwen3_next import Qwen3NextLinearAttention
from easydel.modules.qwen3_vl.modeling_qwen3_vl import Qwen3VisionTransformerPretrainedModel
from easydel.modules.qwen4_exp._shared import (
    _Qwen4AttentionBase,
    _Qwen4AttentionOutput,
    _Qwen4CausalLMOutputWithPast,
    _Qwen4DecoderLayerBase,
    _Qwen4DecoderOutput,
    _Qwen4ForCausalLMBase,
    _Qwen4ForConditionalGenerationBase,
    _Qwen4MTPHeadBase,
    _Qwen4MTPLayerBase,
    _Qwen4MTPOutput,
    _Qwen4MultimodalModelBase,
    _Qwen4OperationsCacheMixin,
    _Qwen4SparseMoeBase,
    _Qwen4TextModelBase,
    _Qwen4TextModelOutputWithPast,
)
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .qwen4_moe_configuration import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig

logger = get_logger(__name__)

QWEN4_MOE_INDEXED_ATTENTION: tp.Final[str] = "indexed_attention"
QWEN4_MOE_FP32_PARAM_PATTERNS: tp.Final[tuple[str, ...]] = ("A_log", "dt_bias")

_DROP_PLE_BUFFERS_RULE = Map(
    r".*\.ple_embedding\.(?:layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$",
    None,
)

QWEN4_MOE_VLM_KEY_RULES = KeyRuleSet([_DROP_PLE_BUFFERS_RULE], otherwise=KEEP, name="qwen4_moe_vlm")
QWEN4_MOE_MODEL_KEY_RULES = KeyRuleSet(
    [_DROP_PLE_BUFFERS_RULE, Map(r"^lm_head\..*", None), Map(r"^mtp\..*", None), Rewrite(r"^model\.", "")],
    otherwise=KEEP,
    name="qwen4_moe_model",
)
QWEN4_MOE_CAUSAL_LM_KEY_RULES = KeyRuleSet(
    [_DROP_PLE_BUFFERS_RULE, Map(r"^model\.visual\..*", None), Rewrite(r"^model\.language_model\.", "model.")],
    otherwise=KEEP,
    name="qwen4_moe_causal_lm",
)
QWEN4_MOE_TEXT_KEY_RULES = KeyRuleSet(
    [
        _DROP_PLE_BUFFERS_RULE,
        Map(r"^model\.visual\..*", None),
        Map(r"^lm_head\..*", None),
        Map(r"^mtp\..*", None),
        Rewrite(r"^(?:model\.language_model|model)\.", ""),
    ],
    otherwise=KEEP,
    name="qwen4_moe_text",
)

_Qwen4MoeOperationsCacheMixin = _Qwen4OperationsCacheMixin


@auto_pytree
class Qwen4MoeAttentionOutput(_Qwen4AttentionOutput):
    """QSA attention output carrying an optional unscaled indexer KL loss."""


@auto_pytree
class Qwen4MoeDecoderOutput(_Qwen4DecoderOutput):
    """Decoder layer output carrying an optional unscaled indexer KL loss."""


@auto_pytree
class Qwen4MoeMTPOutput(_Qwen4MTPOutput):
    """Output of the Qwen4-MoE Multi-Token Prediction (MTP) head."""


@auto_pytree
class Qwen4MoeTextModelOutputWithPast(_Qwen4TextModelOutputWithPast):
    """Text-backbone output carrying both collapsed states and pre-collapse streams."""


@auto_pytree
class Qwen4MoeCausalLMOutputWithPast(_Qwen4CausalLMOutputWithPast):
    """Causal-LM output with MoE router logits, MTP outputs, and mRoPE deltas."""


class Qwen4MoeGatedDeltaNet(Qwen3NextLinearAttention):
    """Qwen4-MoE GatedDeltaNet linear-attention block."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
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
            output_gate_activation=config.resolved_output_gate_type,
            state_dtype=jnp.dtype(config.mamba_ssm_dtype),
        )


class Qwen4MoeAttention(_Qwen4AttentionBase):
    """Qwen4-MoE indexed full-attention block with QSA block-top-k selection."""

    _attention_output_class = Qwen4MoeAttentionOutput
    _warn_label = "Qwen4-MoE block-top-k"
    _use_rope_theta_override = True

    def _create_rotary(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype):
        """Build the partial mRoPE module respecting per-layer ``rope_theta``."""
        return config.get_basic_rope(
            dtype=dtype,
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            base=self._rope_theta,
        )

    def _create_q_norm(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        del dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )

    def _create_k_norm(self, config: Qwen4MoeTextConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs):
        del dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=param_dtype,
            scale_offset=1.0,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )


class Qwen4MoeSparseMoeBlock(_Qwen4SparseMoeBase):
    """Qwen4-MoE sparse Mixture-of-Experts block with gated shared expert."""

    def _build_gate(self, config, dtype, param_dtype, precision, rngs):
        return TopKRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=False,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )

    def _build_experts(self, config, dtype, param_dtype, precision, rngs):
        return GatedMoEExperts(
            config=config,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            fusion_mode="fused",
            rngs=rngs,
        )

    def _build_shared_expert(self, config, dtype, param_dtype, precision, rngs):
        return GatedMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            source_is_fused=False,
            rngs=rngs,
        )


class Qwen4MoeDecoderLayer(_Qwen4DecoderLayerBase):
    """Single Qwen4-MoE decoder block operating on flattened hyper-connection streams."""

    _attn_class = Qwen4MoeAttention
    _linear_attn_class = Qwen4MoeGatedDeltaNet
    _moe_class = Qwen4MoeSparseMoeBlock
    _ple_class = PLELayer
    _output_class = Qwen4MoeDecoderOutput
    _supports_dense_mlp = True


class Qwen4MoeMTPLayer(_Qwen4MTPLayerBase):
    """Single Qwen4-MoE MTP layer (indexed or linear attention + MoE over hyper-connections)."""

    _attn_class = Qwen4MoeAttention
    _linear_attn_class = Qwen4MoeGatedDeltaNet
    _moe_class = Qwen4MoeSparseMoeBlock
    _indexed_attention_name = QWEN4_MOE_INDEXED_ATTENTION


class Qwen4MoeMTPHead(_Qwen4MTPHeadBase):
    """Qwen4-MoE Multi-Token Prediction (MTP) head."""

    _mtp_layer_class = Qwen4MoeMTPLayer
    _output_class = Qwen4MoeMTPOutput
    _indexed_attention_name = QWEN4_MOE_INDEXED_ATTENTION
    _hybrid_mtp_schedule = True


@register_module(TaskType.BASE_MODULE, config=Qwen4MoeTextConfig, model_type="qwen4_moe_text")
class Qwen4MoeTextModel(_Qwen4TextModelBase):
    """Qwen4-MoE text decoder: hybrid GDN/QSA MoE over hyper-connection streams."""

    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_TEXT_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS
    _expected_config_class = Qwen4MoeTextConfig
    _layer_class = Qwen4MoeDecoderLayer
    _output_class = Qwen4MoeTextModelOutputWithPast
    _full_attn_type = QWEN4_MOE_INDEXED_ATTENTION
    _family_name = "Qwen4-MoE"
    _skip_max_pos_on_ragged = True
    _conditional_mrope_rows = True

    def _runtime_frequencies(self):
        """Return precomputed RoPE frequencies only when scaled RoPE needs a table."""
        rope_params = getattr(self.config, "rope_parameters", None) or {}
        rope_type = rope_params.get("rope_type", "default")
        has_mrope = rope_params.get("mrope_section") is not None
        if rope_type in ("default", "mrope") and has_mrope:
            return None
        return self.frequencies

    def _resolve_layer_frequencies(self):
        return self._runtime_frequencies()


@register_module(TaskType.CAUSAL_LM, config=Qwen4MoeTextConfig, model_type="qwen4_moe_text")
@register_module(TaskType.CAUSAL_LM, config=Qwen4MoeTextConfig, model_type="qwen4_moe")
class Qwen4MoeForCausalLM(_Qwen4ForCausalLMBase):
    """Qwen4-MoE text model with LM head and optional MTP head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen4_moe_text"
    _config_class = Qwen4MoeTextConfig
    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_CAUSAL_LM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS
    _text_model_class = Qwen4MoeTextModel
    _mtp_head_class = Qwen4MoeMTPHead
    _output_class = Qwen4MoeCausalLMOutputWithPast
    _composite_config_class = Qwen4MoeConfig
    _mtp_assign_stage = True
    _require_dedicated_embeddings_for_pp = True


class Qwen4MoeVisionModel(Qwen3VisionTransformerPretrainedModel):
    """Qwen4-MoE vision encoder reusing :class:`Qwen3VisionTransformerPretrainedModel`."""

    config_class = Qwen4MoeVisionConfig


@register_module(TaskType.BASE_MODULE, config=Qwen4MoeConfig, model_type="qwen4_moe")
@register_module(TaskType.VISION_LM, config=Qwen4MoeConfig, model_type="qwen4_moe")
class Qwen4MoeModel(_Qwen4MultimodalModelBase):
    """Qwen4-MoE multimodal backbone composing vision encoder and hybrid text decoder."""

    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_MODEL_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS
    _vision_model_class = Qwen4MoeVisionModel
    _text_model_class = Qwen4MoeTextModel
    _family_name = "Qwen4-MoE"


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen4MoeConfig, model_type="qwen4_moe")
class Qwen4MoeForConditionalGeneration(_Qwen4ForConditionalGenerationBase):
    """Qwen4-MoE multimodal conditional-generation model (vision + text + LM head + MTP)."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen4_moe"
    _config_class = Qwen4MoeConfig
    checkpoint_key_rules: ClassVar[KeyRuleSet] = QWEN4_MOE_VLM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = QWEN4_MOE_FP32_PARAM_PATTERNS
    _multimodal_model_class = Qwen4MoeModel
    _mtp_head_class = Qwen4MoeMTPHead
    _causal_lm_class = Qwen4MoeForCausalLM
    _mtp_assign_stage = True
    _require_dedicated_embeddings_for_pp = True
    _forward_mm_token_type_ids = True

    def update_inputs_for_generation(self, model_outputs, model_kwargs: dict) -> dict:
        """Update generation kwargs and drop prompt-only multimodal inputs."""
        model_kwargs = super().update_inputs_for_generation(model_outputs, model_kwargs)
        model_kwargs.pop("mm_token_type_ids", None)
        return model_kwargs


__all__ = (
    "QWEN4_MOE_CAUSAL_LM_KEY_RULES",
    "QWEN4_MOE_FP32_PARAM_PATTERNS",
    "QWEN4_MOE_MODEL_KEY_RULES",
    "QWEN4_MOE_TEXT_KEY_RULES",
    "QWEN4_MOE_VLM_KEY_RULES",
    "Qwen4MoeAttention",
    "Qwen4MoeAttentionOutput",
    "Qwen4MoeCausalLMOutputWithPast",
    "Qwen4MoeConfig",
    "Qwen4MoeDecoderLayer",
    "Qwen4MoeDecoderOutput",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeGatedDeltaNet",
    "Qwen4MoeMTPHead",
    "Qwen4MoeMTPLayer",
    "Qwen4MoeMTPOutput",
    "Qwen4MoeModel",
    "Qwen4MoeSparseMoeBlock",
    "Qwen4MoeTextConfig",
    "Qwen4MoeTextModel",
    "Qwen4MoeTextModelOutputWithPast",
    "Qwen4MoeVisionConfig",
    "Qwen4MoeVisionModel",
)
