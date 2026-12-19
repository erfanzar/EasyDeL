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

"""GLM-4-MoE-Lite (MLA + grouped sparse MoE) implementation."""

from typing import ClassVar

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
from easydel.infra.modeling_outputs import MoeModelOutput
from easydel.layers.attention import FlexibleAttentionModule
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts, TopKRouter
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.layers.rotary import yarn_get_mscale
from easydel.modules._base import BaseCausalLMModule, TransformerDecoderLayer
from easydel.modules.deepseek_v2.modeling_deepseek import (
    _create_expanded_mla_ragged_cache_config,
    _MLAAttentionBase,
    _MLADecoderModelBase,
)

from .glm4_moe_lite_configuration import Glm4MoeLiteConfig


class Glm4MoeLiteMLP(GatedMLP):
    """Dense gated MLP used in dense GLM-4-MoE-Lite layers and as shared experts."""

    def __init__(
        self,
        config: Glm4MoeLiteConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        hidden_size: int | None = None,
        intermediate_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the dense GLM-4-MoE-Lite MLP."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )


class Glm4MoeLiteMLPStack(GatedMoEExperts):
    """Stacked SwiGLU MoE expert bank for GLM-4-MoE-Lite."""

    def __init__(
        self,
        config: Glm4MoeLiteConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the routed-expert MLP stack."""
        super().__init__(
            config=config,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            apply_logical_sharding_in_forward=True,
            checkpoint_names=("mlp_gate_up", None, "mlp_down", None),
            rngs=rngs,
        )


class Glm4MoeLiteTopKRouter(TopKRouter):
    """fp32 router projection with bias-corrected sigmoid top-k selection."""

    def __init__(
        self,
        config: Glm4MoeLiteConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the GLM-4-MoE-Lite top-k router."""
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.config = config
        self.n_routed_experts = config.n_routed_experts


class Glm4MoeLiteMoE(SharedExpertMoeBlock):
    """Grouped sigmoid top-k MoE block with optional shared experts."""

    _num_experts_attr = "n_routed_experts"
    _gate_class = Glm4MoeLiteTopKRouter
    _experts_class = Glm4MoeLiteMLPStack
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = Glm4MoeLiteMLP
    _shared_expert_count_attr = "n_shared_experts"
    _shared_expert_optional = True
    _identity_normalize_gate_logits = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.group_topk_k = min(2, (config.n_routed_experts or 0) // max(config.n_group, 1))
        super()._post_init(config, dtype, param_dtype, precision, rngs)
        if not hasattr(self, "shared_experts"):
            self.shared_experts = None

    def _get_runtime_hooks(self, hidden_states):
        del hidden_states
        return self._make_group_topk_hooks(group_topk_k=self.group_topk_k)


class Glm4MoeLiteAttention(_MLAAttentionBase):
    """Multi-head Latent Attention (MLA) with split-RoPE heads and YaRN mscale."""

    def define_network(
        self,
        config: Glm4MoeLiteConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the MLA projection stack under HF attribute names."""
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)

    def _create_attention_performer(self, config, rngs):
        softmax_scale = self.q_head_dim**-0.5
        rope_scaling = getattr(self.config, "rope_scaling", None)
        if rope_scaling is not None:
            mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = rope_scaling.get("factor", 1.0)
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                softmax_scale = softmax_scale * mscale * mscale
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=softmax_scale,
            dropout_prob=getattr(config, "attention_dropout", 0.0),
        )


class Glm4MoeLiteDecoderLayer(TransformerDecoderLayer):
    """Pre-norm MLA decoder block selecting dense MLP or sparse MoE per ``mlp_layer_types``."""

    _attn_class = Glm4MoeLiteAttention
    _apply_norm_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        is_sparse = (
            config.mlp_layer_types is not None
            and config.mlp_layer_types[layer_idx] == "sparse"
            and config.n_routed_experts is not None
            and config.num_experts_per_tok is not None
        )
        cls = Glm4MoeLiteMoE if is_sparse else Glm4MoeLiteMLP
        return cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return isinstance(self.mlp, Glm4MoeLiteMLP) and super()._should_scan_mlp()


@register_module(TaskType.BASE_MODULE, config=Glm4MoeLiteConfig, model_type="glm4_moe_lite")
class Glm4MoeLiteModel(_MLADecoderModelBase):
    """GLM-4-MoE-Lite MLA + sparse MoE decoder backbone."""

    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = Glm4MoeLiteDecoderLayer
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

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
        """Forward pass through the GLM-4-MoE-Lite backbone."""
        if (
            getattr(self.config, "is_looped", False)
            and getattr(self.config, "loop_kv_cache_mode", "separate") == "hybrid_sliding_window"
        ):
            raise NotImplementedError(
                "Glm4MoeLiteModel (MLA) does not support loop_kv_cache_mode='hybrid_sliding_window'; "
                "use loop_kv_cache_mode='separate'."
            )
        return super().forward(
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


@register_module(TaskType.CAUSAL_LM, config=Glm4MoeLiteConfig, model_type="glm4_moe_lite")
class Glm4MoeLiteForCausalLM(BaseCausalLMModule[Glm4MoeLiteModel, Glm4MoeLiteConfig]):  # type: ignore
    """GLM-4-MoE-Lite model with a causal language modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm4_moe_lite"
    _config_class = Glm4MoeLiteConfig
    _base_model_class = Glm4MoeLiteModel
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)

    def create_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Create MLA or expanded-KV pages, also for config-only callers."""
        text_config = self.config.get_text_config()
        mechanism = getattr(text_config.attn_mechanism, "value", text_config.attn_mechanism)
        kw = dict(
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )
        if mechanism in ("multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"):
            return self._create_mla_ragged_page_cache_config(**kw)
        return Glm4MoeLiteForCausalLM._create_standard_ragged_page_cache_config(self, **kw)

    def _create_standard_ragged_page_cache_config(
        self,
        max_length: int,
        *,
        page_size: int = 128,
        hbm_utilization: float = 0.9,
        dtype: jnp.dtype | None = None,
        num_hidden_layers_override: int | None = None,
        max_cache_tokens: int | None = None,
        reserved_bytes_per_device: int = 0,
    ):
        """Size a non-MLA paged cache for decompressed MLA key/value heads."""
        text_config = self.config.get_text_config()
        total_cache_layers = getattr(text_config, "num_cache_layers", text_config.num_hidden_layers)
        if num_hidden_layers_override is not None:
            num_hidden_layers = num_hidden_layers_override
        elif hasattr(self, "_standard_ragged_layer_indices_for_cache_budget") and hasattr(
            self, "_pp_stage_cache_layer_count"
        ):
            num_hidden_layers = self._pp_stage_cache_layer_count(
                self._standard_ragged_layer_indices_for_cache_budget(), total_layers=total_cache_layers
            )
        else:
            num_hidden_layers = total_cache_layers
        return _create_expanded_mla_ragged_cache_config(
            self,
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            num_hidden_layers=max(1, int(num_hidden_layers)),
            reserved_bytes_per_device=reserved_bytes_per_device,
            mesh=text_config.mesh,
        )


__all__ = ["Glm4MoeLiteForCausalLM", "Glm4MoeLiteModel"]
