# Copyright 2026 The EasyDeL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Qwen4-Exp — hybrid GatedDeltaNet/QSA MoE with hyper-connections and PLE."""

from __future__ import annotations

import typing as tp
from functools import cached_property

import jax
import spectrax as spx
from eformer.loggings import get_logger
from eformer.pytree import auto_pytree
from jax import numpy as jnp

from easydel.caching import TransformerCacheConfig
from easydel.caching.qsa import (
    PagedQSACacheView,
    PLELinearCacheView,
    PLEOperationsLinearView,
    QSACacheView,
    QSAHybridCache,
    paged_qsa_token_map,
)
from easydel.infra.factory import TaskType, register_module
from easydel.layers import (
    FusedExpertLayout,
    GatedMoEExperts,
    RMSNorm,
    moe_down_projection_reform_param,
)
from easydel.layers.embeddings import PLELayer
from easydel.layers.linear_attention import (
    dilated_depthwise_causal_conv,
    dynamic_update_rows,
    packed_depthwise_causal_conv,
)
from easydel.layers.mlp import GatedMLP
from easydel.layers.rotary import compute_basic_frequencies
from easydel.modules.qwen3_next.modeling_qwen3_next import Qwen3NextLinearAttention
from easydel.modules.qwen3_vl.modeling_qwen3_vl import Qwen3VisionTransformerPretrainedModel

from ._shared import _compute_qwen4_mtp_loss as _compute_qwen4_mtp_loss
from ._shared import _is_qwen4_training_call as _is_qwen4_training_call
from ._shared import _packed_mtp_next_ids as _packed_mtp_next_ids
from ._shared import (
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
from ._shared import _resolve_qwen4_mtp_context as _resolve_qwen4_mtp_context
from .qwen4_exp_configuration import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig

logger = get_logger(__name__)

QWEN4_FULL = "qwen_sparse_attention"

_dynamic_update_rows = dynamic_update_rows
_dilated_depthwise_causal_conv = dilated_depthwise_causal_conv
_packed_depthwise_causal_conv = packed_depthwise_causal_conv

Qwen4ExpQSAView = QSACacheView
Qwen4ExpPagedQSAView = PagedQSACacheView
_paged_qsa_token_map = paged_qsa_token_map
Qwen4ExpLinearView = PLELinearCacheView
Qwen4ExpOperationsLinearView = PLEOperationsLinearView
Qwen4ExpCache = QSAHybridCache
Qwen4ExpPLELayer = PLELayer
_Qwen4ExpOperationsCacheMixin = _Qwen4OperationsCacheMixin


class Qwen4ExpRMSNorm(RMSNorm):
    """Qwen4-Exp RMSNorm: zero-centred ``(1 + w)`` scale, fp32 reduction, optional grouping."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.bfloat16,
        group_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            dim,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            group_size=group_size,
            kernel_init=jax.nn.initializers.zeros,
            rngs=rngs,
        )


@auto_pytree
class Qwen4ExpAttentionOutput(_Qwen4AttentionOutput):
    """QSA attention output with an optional unscaled indexer KL."""


@auto_pytree
class Qwen4ExpDecoderOutput(_Qwen4DecoderOutput):
    """Decoder output carrying the main layer's unscaled indexer KL."""


@auto_pytree
class Qwen4ExpMTPOutput(_Qwen4MTPOutput):
    """Output of the Qwen4-Exp MTP head."""


@auto_pytree
class Qwen4ExpTextModelOutputWithPast(_Qwen4TextModelOutputWithPast):
    """Text-model output carrying the pre-collapse hyper-connection streams."""


@auto_pytree
class Qwen4ExpCausalLMOutputWithPast(_Qwen4CausalLMOutputWithPast):
    """Causal-LM output with MoE router logits, MTP logits, and rope deltas."""


class Qwen4ExpGatedDeltaNet(Qwen3NextLinearAttention):
    """Qwen4-Exp GatedDeltaNet: split projections + configurable output-gate activation."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        if not config.linear_attention_separate_proj:
            raise ValueError("Qwen4-Exp requires linear_attention_separate_proj=True.")
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            output_gate_activation=config.output_gate_type or config.hidden_act,
            state_dtype=jnp.dtype(config.mamba_ssm_dtype),
        )


class Qwen4ExpAttention(_Qwen4AttentionBase):
    """Qwen4-Exp sparse full attention: sigmoid-gated attention + QSA indexer."""

    _attention_output_class = Qwen4ExpAttentionOutput
    _warn_label = "Qwen4-Exp block-top-k"
    _use_rope_theta_override = False


class Qwen4ExpMLP(GatedMLP):
    """Dense SwiGLU MLP with separate gate/up/down projections (used for the shared expert)."""

    _fused_gate_up = False

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        intermediate_size: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            intermediate_size=intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            fused_gate_up=False,
            rngs=rngs,
        )


class Qwen4ExpMLPStack(GatedMoEExperts):
    """Fused SwiGLU expert stack (per-expert checkpoint tensors fused at load)."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            rngs=rngs,
        )

    @property
    def reform_param(self):
        """Stacked HF ``experts.down_proj`` -> the 3-D runtime kernel."""
        return {**moe_down_projection_reform_param()}


class Qwen4ExpSparseMoeBlock(_Qwen4SparseMoeBase):
    """Qwen4-Exp MoE: softmax top-k router + fused experts + gated shared expert."""

    _experts_class = Qwen4ExpMLPStack
    _shared_expert_class = Qwen4ExpMLP

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Fuse the release checkpoint's per-expert gate/up into the 3-D kernel."""
        return FusedExpertLayout(
            target_prefix="experts.gate_up_proj",
            source_prefix="experts",
            gate_prefix="gate_proj",
            up_prefix="up_proj",
            per_expert_template="{prefix}.{index}.{name}.weight",
            source_per_expert=self.config.num_experts,
        ).reform_param(config=self.config)


class Qwen4ExpDecoderLayer(_Qwen4DecoderLayerBase):
    """One Qwen4-Exp decoder block over flattened hyper-connection streams."""

    _attn_class = Qwen4ExpAttention
    _linear_attn_class = Qwen4ExpGatedDeltaNet
    _moe_class = Qwen4ExpSparseMoeBlock
    _ple_class = Qwen4ExpPLELayer
    _output_class = Qwen4ExpDecoderOutput
    _supports_dense_mlp = False


class Qwen4ExpMTPLayer(_Qwen4MTPLayerBase):
    """Single MTP block: QSA attention + MoE wrapped in gated residuals."""

    _attn_class = Qwen4ExpAttention
    _linear_attn_class = None
    _moe_class = Qwen4ExpSparseMoeBlock


class Qwen4ExpMTPHead(_Qwen4MTPHeadBase):
    """Qwen4-Exp multi-token-prediction head."""

    _mtp_layer_class = Qwen4ExpMTPLayer
    _output_class = Qwen4ExpMTPOutput
    _hybrid_mtp_schedule = False

    def init_cache(self, batch_size: int, max_length: int) -> Qwen4ExpCache:
        """Allocate an MTP-local all-QSA cache, independent of main layer types."""
        cfg = TransformerCacheConfig.create(
            batch_size=batch_size,
            sequence_length=max_length,
            num_hidden_layers=self.num_mtp_layers,
            num_heads=self.config.num_attention_heads,
            head_dim=self.config.head_dim,
            key_heads=self.config.num_key_value_heads,
            value_heads=self.config.num_key_value_heads,
            key_dim=self.config.head_dim,
            value_dim=self.config.head_dim,
        )
        max_blocks = (
            (max_length + self.config.indexer_compress_ratio - 1) // self.config.indexer_compress_ratio
            if self.config.qsa_enabled
            else 0
        )
        views = [
            Qwen4ExpQSAView.init(
                cfg,
                self.config.indexer_head_dim or 0,
                layer_index=i,
                indexer_max_blocks=max_blocks,
                dtype=self.dtype,
                mesh=self.config.mesh,
                runtime_sharding_resolver=self.config.runtime_sharding_resolver,
            )
            for i in range(self.num_mtp_layers)
        ]
        return Qwen4ExpCache(views=views)


@register_module(TaskType.BASE_MODULE, config=Qwen4ExpTextConfig, model_type="qwen4_exp_text")
class Qwen4ExpTextModel(_Qwen4TextModelBase):
    """Qwen4-Exp text decoder: hybrid GDN/QSA MoE over hyper-connection streams."""

    _expected_config_class = Qwen4ExpTextConfig
    _layer_class = Qwen4ExpDecoderLayer
    _output_class = Qwen4ExpTextModelOutputWithPast
    _full_attn_type = QWEN4_FULL
    _family_name = "Qwen4-Exp"
    _skip_max_pos_on_ragged = False
    _conditional_mrope_rows = False

    @cached_property
    def frequencies(self):
        """Precomputed base RoPE ``[cos | sin]`` cache over the partial rotary width."""
        config = self.config
        max_pos = getattr(config, "granted_freq_max_position_embedding", None) or config.max_position_embeddings
        return compute_basic_frequencies(config.rope_theta, config.rotary_dim, max_pos)


@register_module(TaskType.CAUSAL_LM, config=Qwen4ExpTextConfig, model_type="qwen4_exp_text")
class Qwen4ExpForCausalLM(_Qwen4ForCausalLMBase):
    """Qwen4-Exp text model with LM head and optional MTP head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen4_exp_text"
    _config_class = Qwen4ExpTextConfig
    _text_model_class = Qwen4ExpTextModel
    _mtp_head_class = Qwen4ExpMTPHead
    _output_class = Qwen4ExpCausalLMOutputWithPast


class Qwen4ExpVisionTransformer(Qwen3VisionTransformerPretrainedModel):
    """Qwen4-Exp vision tower reusing :class:`Qwen3VisionTransformerPretrainedModel`."""

    config_class = Qwen4ExpVisionConfig


@register_module(TaskType.BASE_MODULE, config=Qwen4ExpConfig, model_type="qwen4_exp")
@register_module(TaskType.VISION_LM, config=Qwen4ExpConfig, model_type="qwen4_exp")
class Qwen4ExpModel(_Qwen4MultimodalModelBase):
    """Qwen4-Exp multimodal model: vision tower + hybrid text decoder."""

    _vision_model_class = Qwen4ExpVisionTransformer
    _text_model_class = Qwen4ExpTextModel
    _family_name = "Qwen4-Exp"


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Qwen4ExpConfig, model_type="qwen4_exp")
class Qwen4ExpForConditionalGeneration(_Qwen4ForConditionalGenerationBase):
    """Qwen4-Exp for conditional generation (vision + text + LM head + MTP)."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "qwen4_exp"
    _config_class = Qwen4ExpConfig
    _multimodal_model_class = Qwen4ExpModel
    _mtp_head_class = Qwen4ExpMTPHead
    _causal_lm_class = Qwen4ExpForCausalLM


__all__ = [
    "Qwen4ExpAttention",
    "Qwen4ExpCache",
    "Qwen4ExpCausalLMOutputWithPast",
    "Qwen4ExpConfig",
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpGatedDeltaNet",
    "Qwen4ExpLinearView",
    "Qwen4ExpMLP",
    "Qwen4ExpMLPStack",
    "Qwen4ExpMTPHead",
    "Qwen4ExpMTPLayer",
    "Qwen4ExpMTPOutput",
    "Qwen4ExpModel",
    "Qwen4ExpPLELayer",
    "Qwen4ExpQSAView",
    "Qwen4ExpRMSNorm",
    "Qwen4ExpSparseMoeBlock",
    "Qwen4ExpTextConfig",
    "Qwen4ExpTextModel",
    "Qwen4ExpTextModelOutputWithPast",
    "Qwen4ExpVisionConfig",
    "Qwen4ExpVisionTransformer",
]
