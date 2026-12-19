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

"""GLM-4-MoE hybrid dense/sparse Mixture-of-Experts transformer implementation."""

import typing as tp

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
from easydel.infra.utils import blockwise_ffn
from easydel.layers.attention import UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts, TopKRouter, moe_group_topk_select
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import (
    BaseCausalLMModule,
    BaseDecoderModel,
    BaseSequenceClassificationModule,
    TransformerDecoderLayer,
)

from .glm4_moe_configuration import Glm4MoeConfig


class Glm4MoeMLP(GatedMLP):
    """Dense gated MLP used in early GLM-4-MoE layers and as shared experts."""

    def __init__(
        self,
        config: Glm4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        intermediate_size: int | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the GLM-4-MoE gated MLP."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            intermediate_size=config.intermediate_size if intermediate_size is None else intermediate_size,
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jnp.ndarray:
        """Apply gated MLP and return ``(hidden_states, None)`` for MoE interface parity."""
        return super().forward(hidden_states), None  # pyright: ignore[reportReturnType]


class Glm4MoeMLPStack(GatedMoEExperts):
    """Stacked SwiGLU MoE experts for GLM-4-MoE."""

    def __init__(
        self,
        config: Glm4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the GLM-4-MoE expert bank."""
        super().__init__(
            config=config,
            num_experts=config.n_routed_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            checkpoint_names=("moe_gate_up", "moe_gate", "moe_expert_output", None),
            rngs=rngs,
        )


class Glm4MoeTopKRouter(TopKRouter):
    """Two-stage grouped top-k router with bias-corrected sigmoid scoring."""

    def __init__(
        self,
        config: Glm4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the GLM-4-MoE top-k router."""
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
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

    def get_selected_experts(self, scores):
        """Select top-k expert indices from already-activated router scores."""
        _, indices = moe_group_topk_select(
            scores,
            None,
            self.top_k,
            n_routed_experts=self.n_routed_experts,
            score_fn="none",
            e_score_correction_bias=self.e_score_correction_bias.value,
            n_group=self.n_group,
            topk_group=self.topk_group,
            group_topk_k=min(2, self.n_routed_experts // max(self.n_group, 1)),
            group_score="topk_sum",
            norm_topk_prob=self.norm_topk_prob,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return indices


class Glm4MoeMoE(SharedExpertMoeBlock):
    """GLM-4-MoE sparse feedforward block with grouped top-k routing and shared experts."""

    _num_experts_attr = "n_routed_experts"
    _gate_class = Glm4MoeTopKRouter
    _experts_class = Glm4MoeMLPStack
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = Glm4MoeMLP
    _shared_expert_count_attr = "n_shared_experts"
    _identity_normalize_gate_logits = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self.group_topk_k = min(2, config.n_routed_experts // max(config.n_group, 1))
        super()._post_init(config, dtype, param_dtype, precision, rngs)

    def _get_runtime_hooks(self, hidden_states):
        del hidden_states
        return self._make_group_topk_hooks(group_topk_k=self.group_topk_k)


class Glm4MoeAttention(UnifiedAttention):
    """Causal GQA attention with RoPE and optional QK-norm for GLM-4-MoE."""

    def __init__(
        self,
        config: Glm4MoeConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize GLM-4-MoE attention."""
        self.layer_idx = layer_idx
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            use_qk_norm=config.use_qk_norm,
        )


class Glm4MoeDecoderLayer(TransformerDecoderLayer):
    """Hybrid dense/MoE pre-norm decoder layer selected by ``first_k_dense_replace``."""

    _attn_class = Glm4MoeAttention
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        cls = Glm4MoeMLP if layer_idx < config.first_k_dense_replace else Glm4MoeMoE
        return cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _call_mlp(self, hidden_states: Array) -> tuple[Array, Array | None]:
        if self.config.use_scan_mlp and isinstance(self.mlp, Glm4MoeMLP):
            return blockwise_ffn(lambda _h: self.mlp(_h)[0], hidden_states, self.config.scan_mlp_chunk_size), None
        return self.mlp(hidden_states)


@register_module(TaskType.BASE_MODULE, config=Glm4MoeConfig, model_type="glm4_moe")
class Glm4MoeModel(BaseDecoderModel):
    """GLM-4-MoE hybrid dense/sparse transformer decoder backbone."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
    _layer_class = Glm4MoeDecoderLayer
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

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
        """Forward pass through the GLM-4-MoE base model."""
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


@register_module(TaskType.CAUSAL_LM, config=Glm4MoeConfig, model_type="glm4_moe")
class Glm4MoeForCausalLM(BaseCausalLMModule[Glm4MoeModel, Glm4MoeConfig]):  # type: ignore
    """GLM-4-MoE model with a language modeling head for causal language modeling."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "glm4_moe"
    _config_class = Glm4MoeConfig
    _base_model_class = Glm4MoeModel
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Glm4MoeConfig, model_type="glm4_moe")
class Glm4MoeForSequenceClassification(BaseSequenceClassificationModule[Glm4MoeModel, Glm4MoeConfig]):  # type: ignore
    """GLM-4-MoE model with a sequence classification head."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "glm4_moe"
    _config_class = Glm4MoeConfig
    _base_model_class = Glm4MoeModel
    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = ("e_score_correction_bias",)
