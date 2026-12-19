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

"""Tencent Hunyuan V3 (HYV3) sparse Mixture-of-Experts transformer implementation."""

import typing as tp
from functools import partial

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
from easydel.infra.utils import ArrayParam
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts, TopKRouter, moe_group_topk_select
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .hy_v3_configuration import HyV3Config


class HyV3MLP(GatedMLP):
    """Dense SwiGLU feed-forward block for HYV3 dense layers and shared experts."""

    _use_bias_attr = "mlp_bias"


class HyV3MLPStack(GatedMoEExperts):
    """Stacked routed-expert SwiGLU MLPs for HYV3 sparse layers."""

    def __init__(
        self,
        config: HyV3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the HYV3 expert MLP stack."""
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )


class HyV3TopKRouter(TopKRouter):
    """fp32 router projection feeding the sigmoid top-k selector in :class:`HyV3MoE`."""

    def __init__(
        self,
        config: HyV3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the HYV3 top-k router projection."""
        super().__init__(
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
        self.config = config


class HyV3MoE(SharedExpertMoeBlock):
    """HYV3 bias-corrected sigmoid MoE block with an always-on shared SwiGLU expert."""

    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _gate_class = HyV3TopKRouter
    _experts_class = HyV3MLPStack
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = HyV3MLP
    _shared_expert_count_attr = "num_shared_experts"
    _identity_normalize_gate_logits = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.router_scaling_factor = config.router_scaling_factor
        self.enable_moe_fp32_combine = config.enable_moe_fp32_combine
        # HF stores the correction bias on the MoE block itself (``mlp.e_score_correction_bias``).
        self.e_score_correction_bias = ArrayParam.bound(
            shape=(config.num_experts,),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.param,
        )
        super()._post_init(config, dtype, param_dtype, precision, rngs)
        self.moe_hooks = self.moe_hooks.replace(
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=config.num_experts,
                score_fn="sigmoid",
                e_score_correction_bias=None,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=config.router_scaling_factor,
                norm_eps=1e-20,
            ),
        )

    def _get_runtime_hooks(self, hidden_states):
        del hidden_states
        return self.moe_hooks.replace(
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=self.config.num_experts,
                score_fn="sigmoid",
                e_score_correction_bias=self.e_score_correction_bias.value,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=self.router_scaling_factor,
                norm_eps=1e-20,
            ),
        )

    def _get_shared_expert_callable(self):
        if self.enable_moe_fp32_combine:
            return lambda x: self.shared_experts(x).astype(jnp.float32)
        return self.shared_experts


class HyV3Attention(UnifiedAttention):
    """Grouped-query causal attention with per-head Q/K RMSNorm for HYV3."""

    def __init__(
        self,
        config: HyV3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize HYV3 attention."""
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=None,
            use_qk_norm=True,
        )
        self.layer_idx = layer_idx

    def _postprocess_qkv(self, query_states, key_states, value_states):
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states


class HyV3DecoderLayer(TransformerDecoderLayer):
    """Pre-norm HYV3 decoder layer selecting dense MLP or sparse MoE per layer."""

    _attn_class = HyV3Attention
    _apply_output_sharding = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        self.is_moe = config.mlp_layer_types[layer_idx] == "sparse"
        cls = HyV3MoE if self.is_moe else HyV3MLP
        return cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return not self.is_moe and super()._should_scan_mlp()

    def _filter_router_logits_by_flag(self) -> bool:
        return True


@register_module(TaskType.BASE_MODULE, config=HyV3Config, model_type="hy_v3")
class HyV3Model(BaseDecoderModel):
    """HYV3 hybrid dense/sparse MoE transformer decoder backbone."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = HyV3DecoderLayer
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
    ) -> MoeModelOutput:
        """Forward pass through the HYV3 base model."""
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


@register_module(TaskType.CAUSAL_LM, config=HyV3Config, model_type="hy_v3")
class HyV3ForCausalLM(BaseCausalLMModule[HyV3Model, HyV3Config]):  # type: ignore
    """HYV3 model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "hy_v3"
    _config_class = HyV3Config
    _base_model_class = HyV3Model
    _router_aux_loss_coef_attr = "router_aux_loss_coef"
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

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
        """Forward pass through the HYV3 causal language model."""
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
