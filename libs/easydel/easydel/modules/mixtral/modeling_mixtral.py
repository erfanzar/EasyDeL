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

"""Mixtral sparse Mixture-of-Experts transformer implementation."""

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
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
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput, SequenceClassifierOutput
from easydel.infra.utils import ACT2FN
from easydel.layers import (
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RowParallelMoELinear,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import UnifiedAttention
from easydel.layers.layouts import mixtral_moe_reform_param
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .mixtral_configuration import MixtralConfig


class MixtralAttention(UnifiedAttention):
    """Grouped-query causal attention with per-layer sliding window for Mixtral."""

    def __init__(
        self,
        config: MixtralConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Mixtral attention with sliding-window configuration."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None,
        )


class MixtralMoEMlp(spx.Module):
    """Stacked SwiGLU expert bank (``gate_up_proj`` + ``w2``) for Mixtral MoE layers."""

    def __init__(
        self,
        config: MixtralConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the stacked Mixtral expert projections."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        kernel_init = (
            jax.nn.initializers.normal(config.initializer_range)
            if config.initialization_of_moe or not config.moe_checkpoint_loading
            else jax.nn.initializers.zeros
        )
        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=config.hidden_size,
            out_features=2 * config.intermediate_size,
            rngs=rngs,
            kernel_init=kernel_init,
            use_bias=False,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.w2 = RowParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=config.intermediate_size,
            out_features=config.hidden_size,
            rngs=rngs,
            use_bias=False,
            kernel_init=kernel_init,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply SwiGLU expert MLP on expert-sorted token rows."""
        gate_up = checkpoint_name(self.gate_up_proj(x, group_sizes, sorted_experts), "mlp_gate_up")
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        hidden_states = checkpoint_name(self.act_fn(gate) * up, "mlp_up")
        outputs = checkpoint_name(self.w2(hidden_states, group_sizes, sorted_experts), "mlp_down")
        return checkpoint_name(outputs, "mlp_output")


class MixtralSparseMoeBlock(StandardSparseMoeBlock):
    """Top-k softmax-routed sparse MoE block with optional training jitter noise."""

    _num_experts_attr = "num_local_experts"
    _routing_strategy = MoeRoutingStrategy.TOP_K
    _load_balancing_strategy = MoeLoadBalancingStrategy.STANDARD
    _experts_class = MixtralMoEMlp
    _down_proj_attr = "w2"

    def _build_gate(self, config, dtype, param_dtype, precision, rngs):
        kernel_init = (
            jax.nn.initializers.normal(config.initializer_range)
            if config.initialization_of_moe or not config.moe_checkpoint_loading
            else jax.nn.initializers.zeros
        )
        return ColumnParallelLinear(
            config.hidden_size,
            config.num_local_experts,
            use_bias=False,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.jitter_noise = getattr(config, "router_jitter_noise", 0.0) or 0.0
        self.rngs = rngs

    def _prepare_input(self, hidden_states: Array) -> Array:
        if self.training and self.jitter_noise > 0:
            hidden_states = hidden_states * jax.random.uniform(
                self.rngs.param,
                shape=hidden_states.shape,
                minval=1.0 - self.jitter_noise,
                maxval=1.0 + self.jitter_noise,
                dtype=hidden_states.dtype,
            )
        return hidden_states


class MixtralDecoderLayer(TransformerDecoderLayer):
    """Pre-norm Mixtral decoder block with sliding-window attention and sparse MoE."""

    _attn_class = MixtralAttention
    _mlp_class = MixtralSparseMoeBlock
    _mlp_attr = "block_sparse_moe"
    _apply_norm_sharding = True
    _apply_output_sharding = False

    def _should_scan_mlp(self) -> bool:
        return False

    @property
    def reform_param(self):
        """Checkpoint reform rules mapping Mixtral per-expert w1/w3 tensors into fused gate_up_proj."""
        return mixtral_moe_reform_param(config=self.config)


@register_module(TaskType.BASE_MODULE, config=MixtralConfig, model_type="mixtral")
class MixtralModel(BaseDecoderModel):
    """Mixtral sparse MoE transformer decoder backbone."""

    _layer_class = MixtralDecoderLayer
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
        trace: bool = False,
    ) -> MoeModelOutput:
        """Forward pass through the Mixtral base model."""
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
            trace=trace,
        )


@register_module(TaskType.CAUSAL_LM, config=MixtralConfig, model_type="mixtral")
class MixtralForCausalLM(BaseCausalLMModule[MixtralModel, MixtralConfig]):  # type: ignore
    """Mixtral model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mixtral"
    _config_class = MixtralConfig
    _base_model_class = MixtralModel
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
        """Forward pass through the Mixtral causal language model."""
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


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=MixtralConfig, model_type="mixtral")
class MixtralForSequenceClassification(BaseSequenceClassificationModule[MixtralModel, MixtralConfig]):  # type: ignore
    """Mixtral model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "mixtral"
    _config_class = MixtralConfig
    _base_model_class = MixtralModel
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
    ) -> SequenceClassifierOutput:
        """Forward pass through the Mixtral sequence classification model."""
        transformer_outputs = self.base_model(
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
        logits = self.score(transformer_outputs.last_hidden_state)
        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        if self.config.pad_token_id is None and attention_mask is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        pooled_logits = (
            logits[:, -1]
            if input_ids is None and attention_mask is None
            else self.pool_sequence(logits, input_ids=input_ids, attention_mask=attention_mask)
        )
        return SequenceClassifierOutput(
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            aux_loss=self.compute_router_aux_loss(transformer_outputs, attention_mask=attention_mask),
        )
