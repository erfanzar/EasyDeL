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

"""Spectrax implementation of DeepSeek-V3 (MLA + sigmoid ``noaux_tc`` MoE)."""

import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float

from easydel.infra.factory import TaskType, register_module
from easydel.layers import gated_mlp_forward, split_fused_gate_up_projection
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts, TopKRouter, make_sigmoid_bias_select_hook
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules.deepseek_v2.modeling_deepseek import (
    _compute_mla_moe_aux_loss,
    _MLAAttentionBase,
    _MLACausalLMBase,
    _MLADecoderModelBase,
)

from .deepseek_configuration import DeepseekV3Config


class DeepseekV3MLP(GatedMLP):
    """SwiGLU feed-forward used by DeepSeek-V3 dense layers and shared experts."""

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Apply SwiGLU feedforward transformation (supports 2D MoE-infer inputs)."""
        if hidden_states.ndim != 3:
            gate_up = checkpoint_name(self.gate_up_proj(hidden_states), "mlp_gate_up")
            gate_raw, up = split_fused_gate_up_projection(gate_up, config=self.config)
            gate = checkpoint_name(self.act_fn(gate_raw), "mlp_gate")
            hidden_states = checkpoint_name(self.down_proj(gate * up), "mlp_down")
            return checkpoint_name(hidden_states, "mlp_output")
        return gated_mlp_forward(self, hidden_states)


class MoEGate(TopKRouter):
    """DeepSeek-V3 router: sigmoid scoring + grouped ``noaux_tc`` top-k selection."""

    def __init__(
        self,
        config: DeepseekV3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=(config.topk_method == "noaux_tc"),
            init_method="kaiming_uniform",
            rngs=rngs,
        )
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size

    def forward(self, hidden_states):
        """Compute fp32 router logits after validating ``scoring_func`` and ``topk_method``."""
        if self.scoring_func != "sigmoid":
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")
        if self.topk_method != "noaux_tc":
            raise NotImplementedError(f"insupportable TopK function for MoE gating: {self.topk_method}")
        return super().forward(hidden_states)


class DeepseekV3MLPMoE(GatedMoEExperts):
    """Expert-parallel SwiGLU FFN used inside DeepSeek-V3 MoE layers."""

    def __init__(
        self,
        config: DeepseekV3Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.n_routed_experts,
            hidden_size=hidden_size or config.hidden_size,
            intermediate_size=intermediate_size or config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            fusion_mode="separate_identity_down",
            apply_logical_sharding_in_forward=True,
            checkpoint_names=("mlp_gate_up", "mlp_gate", "mlp_down", "mlp_output"),
            gate_checkpoint_post_act=True,
            rngs=rngs,
        )


class DeepseekV3MoE(SharedExpertMoeBlock):
    """DeepSeek-V3 MoE layer: ``noaux_tc`` routing + routed experts + shared expert."""

    _num_experts_attr = "n_routed_experts"
    _gate_class = MoEGate
    _experts_class = DeepseekV3MLPMoE
    _experts_intermediate_size_attr = "moe_intermediate_size"
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = DeepseekV3MLP
    _shared_expert_optional = True
    _shared_expert_count_attr = "n_shared_experts"
    _shared_expert_unit_size_attr = "moe_intermediate_size"
    _identity_normalize_gate_logits = True

    def __init__(
        self,
        config: DeepseekV3Config,
        layer_idx: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
        )
        self.experts_per_rank = config.n_routed_experts

    @staticmethod
    def _select_hook(config: DeepseekV3Config, e_score_correction_bias: Array | None) -> functools.partial:
        """DeepSeek-V3 ``noaux_tc`` sigmoid grouped top-k routing hook."""
        return make_sigmoid_bias_select_hook(
            n_routed_experts=config.n_routed_experts,
            e_score_correction_bias=e_score_correction_bias,
            n_group=config.n_group,
            topk_group=config.topk_group,
            group_topk_k=2,
            norm_topk_prob=bool(config.norm_topk_prob) and config.num_experts_per_tok > 1,
            routed_scaling_factor=config.routed_scaling_factor,
        )

    def _get_runtime_hooks(self, hidden_states: Array):
        del hidden_states
        return self.moe_hooks.replace(
            select_hook=self._select_hook(self.config, self.gate.e_score_correction_bias.value)
        )


class DeepseekV3Attention(_MLAAttentionBase):
    """Multi-head Latent Attention (MLA) for DeepSeek-V3."""

    def __init__(
        self,
        config: DeepseekV3Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(config, dtype, param_dtype, precision, rngs=rngs, layer_idx=layer_idx)

    def define_network(
        self,
        config: DeepseekV3Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the MLA projection stack via :meth:`UnifiedAttention._build_mla_projections`."""
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)


class DeepseekV3DecoderLayer(TransformerDecoderLayer):
    """Single DeepSeek-V3 pre-norm decoder layer (MLA + dense MLP or MoE)."""

    _attn_class = DeepseekV3Attention
    _pre_attn_sharding = True
    _post_mlp_sharding = True

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        is_moe = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        if is_moe:
            return DeepseekV3MoE(
                config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        return DeepseekV3MLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return bool(self.config.use_scan_mlp and isinstance(self.mlp, DeepseekV3MLP))


@register_module(TaskType.BASE_MODULE, DeepseekV3Config, model_type="deepseek_v3")
class DeepseekV3Model(_MLADecoderModelBase):
    """DeepSeek-V3 decoder backbone with MLA attention and ``noaux_tc`` MoE layers."""

    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = DeepseekV3DecoderLayer


@register_module(TaskType.CAUSAL_LM, DeepseekV3Config, model_type="deepseek_v3")
class DeepseekV3ForCausalLM(_MLACausalLMBase):
    """DeepSeek-V3 causal language model with optional sequence-level balancing loss."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "deepseek_v3"
    _config_class = DeepseekV3Config
    _base_model_class = DeepseekV3Model
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def _compute_aux_loss(self, outputs, attention_mask):
        """Compute auxiliary load-balancing loss using unbiased sigmoid scores and biased selection."""
        if not outputs.router_logits:
            return None
        num_experts, top_k = self.config.n_routed_experts, self.config.num_experts_per_tok
        moe_layers = [
            self.model.layers[phys_idx].mlp
            for phys_idx, _ in self.config.loop_layer_schedule
            if isinstance(self.model.layers[phys_idx].mlp, DeepseekV3MoE)
        ]
        pairs = []
        for logits, moe in zip(outputs.router_logits, moe_layers, strict=True):
            logits = logits.reshape(-1, num_experts).astype(jnp.float32)
            scores = jax.nn.sigmoid(logits)
            probabilities = scores / jnp.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)
            select = DeepseekV3MoE._select_hook(self.config, moe.gate.e_score_correction_bias.value)
            pairs.append((probabilities, select(logits, None, top_k)[1]))
        return _compute_mla_moe_aux_loss(self.config, outputs, attention_mask, layer_probs_and_selected=pairs)
