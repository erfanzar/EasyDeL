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

"""xAI Grok-1 sparse Mixture-of-Experts transformer implementation."""

from functools import cached_property

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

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
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput
from easydel.layers import (
    ColumnParallelMoELinear,
    FusedExpertLayout,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RowParallelMoELinear,
    split_fused_gate_up_projection,
)
from easydel.layers import RMSNorm as Grok1RMSNorm
from easydel.layers.attention import SoftCappedAttentionModule, UnifiedAttention
from easydel.layers.layouts import moe_per_expert_down_reform_param
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .grok_1_configuration import Grok1Config


class Grok1Attention(UnifiedAttention):
    """GQA causal attention with Grok-1 output multiplier and logit soft-capping."""

    _spx_scan_safe_static_fields = frozenset({"layer_idx", "layer_index"})

    def __init__(
        self,
        config: Grok1Config,
        layer_index: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Grok-1 attention."""
        self.rngs = rngs
        self.layer_index = layer_index
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_index,
            attention_type="standard",
            causal=True,
        )
        if self.num_key_value_groups == 1:
            assert self.config.num_attention_heads == self.config.num_key_value_heads
        if not hasattr(self, "resid_dropout"):
            self.resid_dropout = nn.Dropout(rate=config.resid_pdrop, rngs=rngs)

    def _create_attention_performer(self, config: Grok1Config, rngs: spx.Rngs):
        return SoftCappedAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=float(config.attn_output_multiplier),
            dropout_prob=config.attention_dropout,
            logits_soft_cap=float(config.max_attn_value),
        )


class Grok1BLockSparseMLP(spx.Module):
    """Stacked GeLU-gated MoE expert bank for Grok-1."""

    def __init__(
        self,
        config: Grok1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the stacked Grok-1 expert projections."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs

        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.hidden_size,
            out_features=2 * config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.intermediate_size,
            out_features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )

    def forward(self, hidden_states: Array, group_sizes: Array, sorted_experts: Array | None = None) -> Array:
        """Apply GeLU-gated expert FFN on grouped token rows."""
        gate_up = self.gate_up_proj(hidden_states, group_sizes, sorted_experts)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        return self.down_proj(jax.nn.gelu(gate) * up, group_sizes, sorted_experts)


class Grok1SparseMoeBlock(StandardSparseMoeBlock):
    """Top-k sparse MoE block with float32 softmax routing for Grok-1."""

    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _routing_strategy = MoeRoutingStrategy.TOP_K_NDIV
    _load_balancing_strategy = MoeLoadBalancingStrategy.STANDARD
    _gate_kernel_init_from_config = False
    _experts_class = Grok1BLockSparseMLP

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.rngs = rngs
        self.moe_hooks = self.moe_hooks.replace(
            normalize_gate_logits=lambda logits: jax.nn.softmax(logits.astype(jnp.float32), axis=-1),
            select_hook=lambda scores, _pre_bias, k: jax.lax.top_k(scores, k),
        )

    def _get_act_fn(self, experts):
        del experts
        return jax.nn.gelu

    def _prepare_input(self, hidden_states: Array) -> Array:
        return apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )


class Grok1DecoderLayer(TransformerDecoderLayer):
    """Four-norm sandwich decoder block with Grok-1 attention and sparse MoE."""

    _norm_topology = "sandwich_4norm"
    _attn_class = Grok1Attention
    _mlp_class = Grok1SparseMoeBlock
    _attn_attr = "attn"
    _mlp_attr = "moe_block"
    _attn_pre_norm_attr = "pre_attn_norm"
    _attn_post_norm_attr = "post_attn_norm"
    _mlp_pre_norm_attr = "pre_moe_norm"
    _mlp_post_norm_attr = "post_moe_norm"
    _apply_output_sharding = False

    def __init__(
        self,
        config: Grok1Config,
        layer_index: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize a Grok-1 decoder layer."""
        self.layer_index = layer_index
        self.rngs = rngs
        super().__init__(
            config=config,
            layer_idx=layer_index,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _build_attention(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        return Grok1Attention(
            config=config,
            layer_index=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _should_scan_mlp(self) -> bool:
        return False

    def _filter_router_logits_by_flag(self) -> bool:
        return True

    @property
    def reform_param(self):
        """Stack per-expert ``moe_block.experts.<i>.{linear,linear_v,linear_1}.weight`` into fused kernels."""
        num_experts = self.config.num_experts
        return {
            **FusedExpertLayout(
                target_prefix="moe_block.experts.gate_up_proj",
                source_prefix="moe_block.experts",
                gate_prefix="linear",
                up_prefix="linear_v",
                source_per_expert=num_experts,
            ).reform_param(config=self.config),
            **moe_per_expert_down_reform_param(
                num_experts=num_experts,
                target_prefix="moe_block.experts.down_proj",
                source_prefix="moe_block.experts",
                down_prefix="linear_1",
            ),
        }


@register_module(TaskType.BASE_MODULE, config=Grok1Config, model_type="grok-1")
class Grok1Model(BaseDecoderModel):
    """Grok-1 sparse MoE transformer decoder backbone."""

    _layer_class = Grok1DecoderLayer
    _norm_class = Grok1RMSNorm
    _output_router_logits_supported = True
    _supports_hybrid_loop_kv = False
    _validate_sequence_length = False

    def _build_layer(self, layer_block, config, layer_idx, dtype, param_dtype, precision, rngs):
        return layer_block(
            layer_index=layer_idx,
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def _postprocess_embeddings(self, hidden_states, *, input_ids, inputs_embeds_provided, position_ids, mask_info):
        del input_ids, position_ids, mask_info
        return hidden_states if inputs_embeds_provided else hidden_states * self.config.embedding_multiplier_scale

    @cached_property
    def frequencies(self):
        """Compute and cache rotary position embedding frequencies."""
        return self.config.get_basic_frequencies(
            head_size=self.config.hidden_size // self.config.num_attention_heads,
            base=self.config.rope_theta,
        )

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
        """Forward pass through the Grok-1 base model."""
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


@register_module(TaskType.CAUSAL_LM, config=Grok1Config, model_type="grok-1")
class Grok1ForCausalLM(BaseCausalLMModule[Grok1Model, Grok1Config]):  # type: ignore
    """Grok-1 model with a language modeling head and output logit multiplier."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "grok-1"
    _config_class = Grok1Config
    _base_model_class = Grok1Model
    _router_aux_loss_coef_attr = "router_aux_loss_coef"

    def __init__(
        self,
        config: Grok1Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Grok-1 causal language model."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.output_multiplier_scale = self.config.output_multiplier_scale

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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # pyright: ignore[reportInvalidTypeForm]
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass through the Grok-1 causal language model."""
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

    def apply_lm_head(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> Array:
        """Apply language model head scaled by ``output_multiplier_scale``."""
        return super().apply_lm_head(hidden_states) * self.output_multiplier_scale

    def get_lm_logit_postprocess(self):
        """Capture Grok-1 output scaling followed by base clipping for split heads."""
        scale = self.output_multiplier_scale
        clip_fn = self.get_base_lm_logit_postprocess()

        def _postprocess(logits: Array) -> Array:
            logits = logits * scale
            return logits if clip_fn is None else clip_fn(logits)

        return _postprocess

    def make_lm_head_fn(self, vocab_shard_stage: int | None = None):
        """Trace-safe projection with output scaling before base logit clipping."""
        base_fn = EasyDeLBaseModule.make_lm_head_fn(self, vocab_shard_stage=vocab_shard_stage)
        postprocess = self.get_lm_logit_postprocess()
        return lambda hidden_states: postprocess(base_fn(hidden_states))
