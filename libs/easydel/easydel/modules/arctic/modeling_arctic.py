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

"""Snowflake Arctic hybrid dense/sparse Mixture-of-Experts transformer implementation."""

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types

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
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sequence_packing import token_attention_mask_from_mask_info
from easydel.infra.utils import ACT2FN, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    moe_gate_up_fusion_reform_param,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .arctic_configuration import ArcticConfig


class ArcticAttention(UnifiedAttention):
    """Grouped-query causal attention with optional sliding window for Arctic."""

    def __init__(
        self,
        config: ArcticConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Arctic attention."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window,
        )

    def _create_o_proj(self, config, dtype, param_dtype, precision, rngs):
        return RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            rngs=rngs,
            use_bias=getattr(config, "attention_bias", False),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(),
            precision=precision,
        )

    def _create_rotary(self, config: ArcticConfig, dtype: jnp.dtype):
        return config.get_basic_rope(dtype, self.head_dim, self.head_dim, True)

    def _create_attention_performer(self, config: ArcticConfig, rngs: spx.Rngs):
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=self.head_dim**-0.5,
            dropout_prob=config.attention_dropout,
        )


class ArcticMLPMoE(spx.Module):
    """Stacked expert-parallel SwiGLU FFN (``gate_up_proj`` + ``w2``) for Arctic MoE layers."""

    def __init__(
        self,
        config: ArcticConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        is_residual_mlp: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the stacked Arctic MoE expert bank."""
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.is_residual_mlp = is_residual_mlp
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size if not is_residual_mlp else self.hidden_dim

        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=self.hidden_dim,
            out_features=2 * self.ffn_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.w2 = RowParallelMoELinear(
            num_experts=config.num_local_experts,
            in_features=self.ffn_dim,
            out_features=self.hidden_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[self.config.hidden_act]

    @property
    def reform_param(self):
        """Checkpoint fusion rules mapping HF per-expert ``w1``/``w3`` into ``gate_up_proj``."""
        return moe_gate_up_fusion_reform_param(
            config=self.config, target_prefix="gate_up_proj", gate_prefix="w1", up_prefix="w3"
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ):
        """Apply SwiGLU expert FFN on grouped token rows."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        gate_up = self.gate_up_proj(hidden_states, group_sizes, sorted_experts)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        return apply_logical_sharding(
            self.w2(self.act_fn(gate) * up, group_sizes, sorted_experts),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )


class ArcticMLP(GatedMLP):
    """Dense SwiGLU MLP using ``w1``/``w3``/``w2`` naming for Arctic non-MoE and residual paths."""

    _fused_gate_up = False
    _gate_proj_name = "w1"
    _up_proj_name = "w3"
    _down_proj_name = "w2"
    _down_proj_class = ColumnParallelLinear

    def __init__(
        self,
        config: ArcticConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        is_residual_mlp: bool = False,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Arctic dense or parallel-residual MLP."""
        self.is_residual_mlp = is_residual_mlp
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size if not is_residual_mlp else self.hidden_dim
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            hidden_size=self.hidden_dim,
            intermediate_size=self.ffn_dim,
            kernel_init=jax.nn.initializers.normal(),
            use_bias=False,
        )


class ArcticMoeBlock(BaseMoeModule):
    """Conditional sparse MoE (with optional capacity token dropping) or dense MLP block."""

    def __init__(
        self,
        config: ArcticConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ) -> None:
        """Initialize Arctic MoE or dense MLP block according to ``moe_layer_frequency``."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_local_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=getattr(config, "router_aux_loss_coef", None),
            rzl_coef=getattr(config, "router_z_loss_coef", None),
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.rngs = rngs
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.is_moe_layer = (layer_idx + 1) % config.moe_layer_frequency == 0

        if self.is_moe_layer:
            self.gate = ColumnParallelLinear(
                config.hidden_size,
                config.num_local_experts,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                kernel_init=jax.nn.initializers.normal(),
                rngs=rngs,
            )
            self.experts = ArcticMLPMoE(
                config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        else:
            self.mlp = ArcticMLP(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                is_residual_mlp=False,
                rngs=rngs,
            )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        token_validity: Bool[Array, "batch seq_len"] | None = None,
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Route tokens through MoE (with optional capacity dropping) or run dense MLP."""
        if self.is_moe_layer:
            hooks = self._configure_hooks_for_routing_strategy()
            if self.config.moe_token_dropping:
                factor = self.config.moe_train_capacity_factor if self.training else self.config.moe_eval_capacity_factor
                select, refine, normalize = hooks.select_hook, hooks.refine_weights_hook, hooks.normalize_gate_logits

                def normalize_valid_tokens(logits):
                    scores = (
                        jax.nn.softmax(logits.astype(jnp.float32), axis=-1) if normalize is None else normalize(logits)
                    )
                    return jnp.where(token_validity.reshape(-1, 1), scores, 0) if token_validity is not None else scores

                def select_with_capacity(gate_logits, pre_bias_logits, k):
                    valid = jnp.any(gate_logits != 0, axis=-1)
                    safe_logits = jnp.where(valid[:, None], gate_logits, 1.0 / self.num_experts)
                    weights, experts = (
                        jax.lax.top_k(safe_logits, k) if select is None else select(safe_logits, pre_bias_logits, k)
                    )
                    if refine is not None:
                        weights = refine(weights)
                    capacity = jnp.maximum(
                        self.config.moe_min_capacity,
                        jnp.ceil(factor * (jnp.sum(valid) * k) / self.num_experts),
                    )
                    valid_routes = jnp.broadcast_to(valid[:, None], experts.shape).reshape(-1)
                    positions = self._expert_assignment_positions(
                        experts.reshape(-1), self.num_experts, valid_routes=valid_routes
                    )
                    keep = ((positions <= capacity) & valid_routes).reshape(experts.shape)
                    return jnp.where(keep, weights, 0), experts

                hooks = hooks.replace(
                    normalize_gate_logits=normalize_valid_tokens,
                    select_hook=select_with_capacity,
                    refine_weights_hook=None,
                )
            out, router_logits = self.moe_call(
                hidden_state=hidden_states,
                gate_layer=self.gate,
                expert_layer=self.experts,
                gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
                wd_kernel=self.experts.w2.kernel_view(),
                act_fn=self.experts.act_fn,
                hooks=hooks,
            )
            return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")  # pyright: ignore[reportReturnType]
        mlp_output = (
            blockwise_ffn(self.mlp, hidden_states, self.config.scan_mlp_chunk_size)
            if self.config.use_scan_mlp
            else self.mlp(hidden_states)
        )
        return mlp_output, None  # pyright: ignore[reportReturnType]


class ArcticDecoderLayer(TransformerDecoderLayer):
    """Arctic decoder layer supporting sequential and parallel attention/MLP residual modes."""

    _attn_class = ArcticAttention
    _mlp_class = ArcticMoeBlock
    _mlp_attr = "block_sparse_moe"
    _mlp_takes_layer_idx = True

    def _post_init(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        del layer_idx
        self.rngs = rngs
        self.parallel_attn_mlp_res = config.parallel_attn_mlp_res and self.block_sparse_moe.is_moe_layer
        if self.parallel_attn_mlp_res:
            self.residual_layernorm = RMSNorm(
                dim=config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
            self.residual_mlp = ArcticMLP(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                is_residual_mlp=True,
                rngs=rngs,
            )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple | None = None,
        return_shared_kv: bool = False,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple | None]:
        """Run pre-norm attention plus sequential or parallel residual MLP + MoE."""
        residual_input = hidden_states
        attn_in = self._apply_hidden_sharding(self.input_layernorm(hidden_states))
        attn_outputs, captured_kv = self._call_attention(
            attn_in,
            mask_info,
            position_ids,
            mode,
            cache_view,
            cache_metadata,
            output_attentions,
            frequencies,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )
        hidden_states = self._apply_hidden_sharding(
            checkpoint_name(residual_input + attn_outputs.attention_output, "residual")
        )
        residual_attn = hidden_states
        token_validity = token_attention_mask_from_mask_info(mask_info, hidden_states.shape[1])

        if self.parallel_attn_mlp_res:
            res_in = self.residual_layernorm(hidden_states)
            res_mlp_out = (
                blockwise_ffn(self.residual_mlp, res_in, self.config.scan_mlp_chunk_size)
                if self.config.use_scan_mlp
                else self.residual_mlp(res_in)
            )
            residual_residual = checkpoint_name(residual_attn + res_mlp_out, "residual")
            moe_out, router_logits = self.block_sparse_moe(
                self.post_attention_layernorm(residual_input), token_validity=token_validity
            )
            hidden_states = checkpoint_name(residual_residual + moe_out, "residual")
        else:
            moe_out, router_logits = self.block_sparse_moe(
                self.post_attention_layernorm(hidden_states), token_validity=token_validity
            )
            hidden_states = checkpoint_name(residual_attn + moe_out, "residual")

        hidden_states = checkpoint_name(self._apply_hidden_sharding(hidden_states), "layer_output")
        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=ArcticConfig, model_type="arctic")
class ArcticModel(BaseDecoderModel):
    """Snowflake Arctic hybrid dense/sparse MoE transformer decoder backbone."""

    _layer_class = ArcticDecoderLayer
    _output_router_logits_supported = True
    _apply_post_layer_sharding = True
    _validate_sequence_length = False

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
    ) -> MoeModelOutput:
        """Forward pass through the Arctic base model."""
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


@register_module(TaskType.CAUSAL_LM, config=ArcticConfig, model_type="arctic")
class ArcticForCausalLM(BaseCausalLMModule[ArcticModel, ArcticConfig]):  # type: ignore
    """Arctic model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "arctic"
    _config_class = ArcticConfig
    _base_model_class = ArcticModel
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
        """Forward pass through the Arctic causal language model."""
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


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=ArcticConfig, model_type="arctic")
class ArcticForSequenceClassification(BaseSequenceClassificationModule[ArcticModel, ArcticConfig]):  # type: ignore
    """Arctic model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "arctic"
    _config_class = ArcticConfig
    _base_model_class = ArcticModel
    _router_aux_loss_coef_attr = "router_aux_loss_coef"
