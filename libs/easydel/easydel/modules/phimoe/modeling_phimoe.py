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

"""Phi-MoE sparse Mixture-of-Experts transformer implementation."""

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
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.layers import MoeLoadBalancingStrategy, MoeRoutingStrategy
from easydel.layers.attention import UnifiedAttention
from easydel.layers.moe import GatedMoEExperts
from easydel.layers.moe._sparse_block import StandardSparseMoeBlock
from easydel.layers.norms import LayerNorm
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .phimoe_configuration import PhiMoeConfig


class PhiMoEBlockSparseTop2MLP(GatedMoEExperts):
    """Stacked SwiGLU MoE expert bank for Phi-MoE."""

    def __init__(
        self,
        config: PhiMoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Phi-MoE expert MLP stack."""
        super().__init__(
            config=config,
            num_experts=config.num_local_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            fusion_mode="fused",
            rngs=rngs,
        )


class PhiMoEAttention(UnifiedAttention):
    """Phi-MoE GQA causal attention with sliding-window support."""

    def __init__(
        self,
        config: PhiMoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Phi-MoE attention."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window,
        )


class PhiMoeSparseMoeBlock(StandardSparseMoeBlock):
    """SparseMixer top-2 routed MoE block for Phi-MoE."""

    _gate_attr = "router"
    _num_experts_attr = "num_local_experts"
    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _routing_strategy = MoeRoutingStrategy.TOP_K_NDIV
    _load_balancing_strategy = MoeLoadBalancingStrategy.STANDARD
    _gate_kernel_init_from_config = False
    _experts_class = PhiMoEBlockSparseTop2MLP

    def _resolve_top_k(self, config: PhiMoeConfig) -> int:
        # HF ``sparsemixer`` always routes exactly two experts per token.
        del config
        return 2

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.rngs = rngs
        self.router_jitter_noise = config.router_jitter_noise
        self.input_jitter_noise = config.input_jitter_noise

    @property
    def reform_param(self):
        """Transpose the Phi-MoE router weight; stacked expert rules come from ``self.experts``."""
        return {
            "router.weight$": {
                "splits": [{"name": "router.weight", "spliter": lambda x: x.swapaxes(-1, -2)}],
                "inverse_spliter": lambda x: x.swapaxes(-1, -2),
            },
        }

    def forward(self, hidden_states: Array, deterministic: bool | None = None) -> tuple[Array, Array]:
        """Route tokens with SparseMixer (greedy eval or stochastic Heun-gradient training)."""
        if deterministic is None:
            deterministic = not self.training
        if not deterministic and self.input_jitter_noise > 0:
            hidden_states = hidden_states * jax.random.uniform(
                self.rngs.key("router"),
                hidden_states.shape,
                dtype=hidden_states.dtype,
                minval=1.0 - self.input_jitter_noise,
                maxval=1.0 + self.input_jitter_noise,
            )

        routing_keys = None if deterministic else jax.random.split(self.rngs.key("router"), 4)

        def select_hook(scores: Array, _pre_bias: Array | None, k: int) -> tuple[Array, Array]:
            """Select two distinct experts using Phi-MoE's SparseMixer estimator."""
            scores = scores.astype(jnp.promote_types(scores.dtype, jnp.float32))
            masked_scores = scores
            multipliers, selections = [], []
            for slot in range(k):
                max_vals = jnp.max(masked_scores, axis=-1, keepdims=True)
                factor = jnp.maximum(jnp.abs(scores), max_vals)
                threshold_mask = jax.lax.stop_gradient(((max_vals - scores) / factor) > (2 * self.router_jitter_noise))
                masked_gates = jnp.where(threshold_mask, -jnp.inf, masked_scores)
                probs = jax.nn.softmax(masked_gates, axis=-1)
                greedy = jnp.argmax(masked_scores, axis=-1, keepdims=True)
                selected = (
                    greedy if deterministic else jax.random.categorical(routing_keys[2 * slot], masked_gates)[..., None]
                )
                weight = jnp.take_along_axis(probs, selected, axis=-1)
                if not deterministic:
                    heun = jnp.where(
                        (selected == greedy) | (jax.random.uniform(routing_keys[2 * slot + 1], weight.shape) > 0.75),
                        1.0,
                        0.3333,
                    )
                    one_hot = jax.nn.one_hot(selected.squeeze(-1), scores.shape[-1], dtype=scores.dtype)
                    gradient = jax.lax.stop_gradient(weight * (one_hot - probs))
                    surrogate = jnp.sum(scores * gradient, axis=-1, keepdims=True)
                    weight = jax.lax.stop_gradient(weight * heun) + (surrogate - jax.lax.stop_gradient(surrogate))
                multipliers.append(weight)
                selections.append(selected)
                masked_scores = masked_scores.at[jnp.arange(scores.shape[0]), selected.squeeze(-1)].set(-jnp.inf)
            return jnp.concatenate(multipliers, axis=-1), jnp.concatenate(selections, axis=-1).astype(jnp.int32)

        hooks = self.moe_hooks.replace(
            normalize_gate_logits=lambda logits: logits,
            select_hook=select_hook,
            refine_weights_hook=None,
        )
        output, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.router,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            hooks=hooks,
        )
        router_logits = router_logits.reshape(*hidden_states.shape[:2], -1)
        return checkpoint_name(output, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class PhiMoeDecoderLayer(TransformerDecoderLayer):
    """Pre-LayerNorm Phi-MoE decoder block."""

    _attn_class = PhiMoEAttention
    _mlp_class = PhiMoeSparseMoeBlock
    _mlp_takes_layer_idx = True
    _norm_class = LayerNorm
    _apply_norm_sharding = True
    _apply_output_sharding = False

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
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
        """Run pre-LayerNorm attention and mode-aware SparseMixer MoE."""
        residual = hidden_states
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
        hidden_states = checkpoint_name(residual + attn_outputs.attention_output, "residual")

        residual = hidden_states
        mlp_out, router_logits = self.mlp(
            self.post_attention_layernorm(hidden_states),
            deterministic=not self.training or mode != common_types.MODE_TRAIN,
        )
        hidden_states = checkpoint_name(checkpoint_name(residual + mlp_out, "residual"), "layer_output")
        decoder_out = DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


@register_module(TaskType.BASE_MODULE, config=PhiMoeConfig, model_type="phimoe")
class PhiMoeModel(BaseDecoderModel):
    """Phi-MoE sparse MoE transformer decoder backbone."""

    _layer_class = PhiMoeDecoderLayer
    _norm_class = LayerNorm
    _embed_dropout_attr = "embed_dropout"
    _embed_dropout_rate_attr = "embd_pdrop"
    _output_router_logits_supported = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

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
        """Forward pass through the Phi-MoE base model."""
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


@register_module(TaskType.CAUSAL_LM, config=PhiMoeConfig, model_type="phimoe")
class PhiMoeForCausalLM(BaseCausalLMModule[PhiMoeModel, PhiMoeConfig]):
    """Phi-MoE model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "phimoe"
    _config_class = PhiMoeConfig
    _base_model_class = PhiMoeModel
    _lm_head_bias_config_attr = "lm_head_bias"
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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass through the Phi-MoE causal language model."""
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

    def _router_top_k(self) -> int:
        """HF ``sparsemixer`` always routes exactly two experts."""
        return 2
