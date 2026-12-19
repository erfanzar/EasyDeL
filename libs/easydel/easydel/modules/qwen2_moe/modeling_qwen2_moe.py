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

"""Qwen2-MoE sparse Mixture-of-Experts transformer implementation."""

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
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
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput
from easydel.layers import (
    ColumnParallelLinear,
    MoeLoadBalancingStrategy,
    RowParallelLinear,
    dense_qkv_layout,
)
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .qwen2_moe_configuration import Qwen2MoeConfig


class Qwen2MoeMLPStack(GatedMoEExperts):
    """Stacked SwiGLU MoE expert bank for Qwen2-MoE with fused HF checkpoint layout."""

    def __init__(
        self,
        config: Qwen2MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int | None = None,
    ):
        """Initialize the stacked Qwen2-MoE expert bank."""
        del layer_idx
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            fusion_mode="fused",
            rngs=rngs,
        )


class Qwen2MoeMLP(GatedMLP):
    """Dense SwiGLU MLP used in non-MoE layers and as the Qwen2-MoE shared expert."""

    def __init__(
        self,
        config: Qwen2MoeConfig,
        intermediate_size: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Qwen2-MoE gated MLP."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=intermediate_size,
        )


class Qwen2MoeAttention(UnifiedAttention):
    """GQA causal attention with optional QKV bias and sliding window for Qwen2-MoE."""

    def __init__(
        self,
        config: Qwen2MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Qwen2-MoE attention."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=(
                config.sliding_window
                if config.use_sliding_window
                and config.layer_types is not None
                and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
        )

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        qkv_layout = dense_qkv_layout(
            config.num_attention_heads * self.head_dim,
            config.num_key_value_heads * self.head_dim,
        )
        return ColumnParallelLinear(
            config.hidden_size,
            qkv_layout.segment_sizes,
            rngs=rngs,
            use_bias=config.qkv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=qkv_layout,
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        return RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
        )

    def _create_rotary(self, config: Qwen2MoeConfig, dtype: jnp.dtype):
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        return config.get_basic_rope(head_size=head_dim, rotary_dim=head_dim, base=config.rope_theta, dtype=dtype)

    def _create_attention_performer(self, config: Qwen2MoeConfig, rngs: spx.Rngs):
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
        )


class Qwen2MoeSparseBlock(SharedExpertMoeBlock):
    """Sparse MoE block with routed experts and a sigmoid-gated shared expert."""

    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _routing_strategy_from_norm_topk = True
    _load_balancing_strategy = MoeLoadBalancingStrategy.NONE
    _experts_class = Qwen2MoeMLPStack
    _shared_expert_attr = "shared_expert"
    _shared_expert_class = Qwen2MoeMLP
    _shared_expert_intermediate_size_attr = "shared_expert_intermediate_size"
    _shared_expert_gate_attr = "shared_expert_gate"


class Qwen2MoeDecoderLayer(TransformerDecoderLayer):
    """Pre-norm decoder layer selecting dense MLP or sparse MoE per layer index."""

    _attn_class = Qwen2MoeAttention
    _apply_output_sharding = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        is_moe = (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        if is_moe:
            return Qwen2MoeSparseBlock(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        return Qwen2MoeMLP(
            config=config,
            intermediate_size=config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _should_scan_mlp(self) -> bool:
        return not isinstance(self.mlp, Qwen2MoeSparseBlock) and super()._should_scan_mlp()

    def _filter_router_logits_by_flag(self) -> bool:
        return True


@register_module(TaskType.BASE_MODULE, config=Qwen2MoeConfig, model_type="qwen2_moe")
class Qwen2MoeModel(BaseDecoderModel):
    """Qwen2-MoE transformer decoder backbone."""

    _layer_class = Qwen2MoeDecoderLayer
    _output_router_logits_supported = True

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeModelOutput:
        """Forward pass through the Qwen2-MoE base model."""
        del apply_lm_head
        return self._run_decoder(  # pyright: ignore[reportReturnType]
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
        )


@register_module(TaskType.CAUSAL_LM, config=Qwen2MoeConfig, model_type="qwen2_moe")
class Qwen2MoeForCausalLM(BaseCausalLMModule[Qwen2MoeModel, Qwen2MoeConfig]):  # type: ignore
    """Qwen2-MoE model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen2_moe"
    _config_class = Qwen2MoeConfig
    _base_model_class = Qwen2MoeModel
    _router_aux_loss_coef_attr = "router_aux_loss_coef"

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass through the Qwen2-MoE causal language model."""
        return self.forward_moe(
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
            output_router_logits=output_router_logits,
        )


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Qwen2MoeConfig, model_type="qwen2_moe")
class Qwen2MoeForSequenceClassification(BaseSequenceClassificationModule[Qwen2MoeModel, Qwen2MoeConfig]):  # type: ignore
    """Qwen2-MoE model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "qwen2_moe"
    _config_class = Qwen2MoeConfig
    _base_model_class = Qwen2MoeModel
    _router_aux_loss_coef_attr = "router_aux_loss_coef"
