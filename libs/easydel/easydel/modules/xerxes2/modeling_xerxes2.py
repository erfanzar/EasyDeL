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

"""Xerxes2 model implementation for EasyDeL."""

import functools
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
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
    TransformerCacheConfig,
    TransformerMetadata,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import MoeCausalLMOutput, MoeModelOutput
from easydel.layers import BaseMoeModule, ColumnParallelLinear, MoeLoadBalancingStrategy, MoeRoutingStrategy
from easydel.layers.attention import FlexibleAttentionModule, UnifiedAttention
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts
from easydel.layers.norms import LayerNorm
from easydel.layers.rotary import yarn_get_mscale
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel, TransformerDecoderLayer

from .xerxes2_configuration import Xerxes2Config as Xerxes2Config

logger = get_logger(__name__)


class Xerxes2Attention(UnifiedAttention):
    """Xerxes2 Multi-head Latent Attention (MLA) with centered LayerNorms and YaRN scaling."""

    projection_mapping: ClassVar[dict[str, str]] = {
        "mla_q_proj": "q_proj",
        "mla_q_a_proj": "q_a_proj",
        "mla_q_a_layernorm": "q_a_layernorm",
        "mla_q_b_proj": "q_b_proj",
        "mla_kv_a_proj_with_mqa": "kv_a_proj_with_mqa",
        "mla_kv_a_layernorm": "kv_a_layernorm",
        "mla_kv_b_proj": "kv_b_proj",
        "output_projection": "o_proj",
    }

    def __init__(
        self,
        config: Xerxes2Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes2 MLA layer."""
        self.config = config
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.vhead_dim
        self.kv_lora_rank = config.kv_lora_dim

        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="mla",
            causal=True,
            use_mla_lora=config.q_lora_dim is not None,
        )
        self.head_dim = self.v_head_dim

    def define_network(
        self,
        config: Xerxes2Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build MLA projections with centered ``LayerNorm`` compression norms."""
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)
        if self.use_mla_lora:
            setattr(
                self,
                self.projection_mapping["mla_q_a_layernorm"],
                LayerNorm(config.q_lora_dim, rngs=rngs, dtype=dtype, param_dtype=param_dtype),
            )
        setattr(
            self,
            self.projection_mapping["mla_kv_a_layernorm"],
            LayerNorm(config.kv_lora_dim, rngs=rngs, dtype=dtype, param_dtype=param_dtype),
        )

    def _create_attention_performer(self, config, rngs):
        """Create attention performer with optional YaRN mscale."""
        softmax_scale = self.q_head_dim**-0.5
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_scaling["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                softmax_scale = softmax_scale * mscale * mscale
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=softmax_scale,
            dropout_prob=0.0,
        )


class Xerxes2MLP(GatedMLP):
    """Dense SwiGLU feed-forward block for non-MoE Xerxes2 layers."""

    def __init__(
        self,
        config: Xerxes2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes2 dense SwiGLU MLP block."""
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            act_fn=jax.nn.silu,
        )


class Xerxes2MoeMLPStack(GatedMoEExperts):
    """Parallel MoE experts stack for Xerxes2."""

    def __init__(
        self,
        config: Xerxes2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes2 MoE expert stack."""
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            fusion_mode="separate",
            checkpoint_names=(None, None, "moe_output", None),
            rngs=rngs,
        )


class Xerxes2MoeSparseBlock(BaseMoeModule):
    """Sparse top-k Mixture-of-Experts block for Xerxes2."""

    def __init__(
        self,
        config: Xerxes2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Xerxes2 Sparse MoE block."""
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K if config.norm_topk_prob else MoeRoutingStrategy.TOP_K_NDIV,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.gate = ColumnParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.experts = Xerxes2MoeMLPStack(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Apply top-k routed sparse MoE."""
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Xerxes2DecoderLayer(TransformerDecoderLayer):
    """Single Xerxes2 4-norm sandwich decoder layer combining MLA with dense MLP or sparse MoE."""

    _norm_topology = "sandwich_4norm"
    _attn_class = Xerxes2Attention
    _attn_pre_norm_attr = "input_layernorm"
    _attn_post_norm_attr = "post_attention_layernorm"
    _mlp_pre_norm_attr = "pre_feedforward_layernorm"
    _mlp_post_norm_attr = "post_feedforward_layernorm"
    _apply_norm_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        """Select sparse MoE or dense MLP per ``decoder_sparse_step`` and ``mlp_only_layers``."""
        self.is_moe = (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        mlp_cls = Xerxes2MoeSparseBlock if self.is_moe else Xerxes2MLP
        return mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        """Use ``blockwise_ffn`` only on dense layers."""
        return bool(self.config.use_scan_mlp and not self.is_moe)

    def _filter_router_logits_by_flag(self) -> bool:
        """Emit ``router_logits`` only when ``output_router_logits=True``."""
        return True


@register_module(TaskType.BASE_MODULE, config=Xerxes2Config, model_type="xerxes2")
class Xerxes2Model(BaseDecoderModel):
    """Xerxes2 MLA + hybrid dense/MoE decoder backbone (registered as ``BASE_MODULE``)."""

    _layer_class = Xerxes2DecoderLayer
    _supports_hybrid_loop_kv = False
    _output_router_logits_supported = True
    _checkpoint_embeddings = False
    _checkpoint_model_output = False

    @functools.cached_property
    def frequencies(self) -> jnp.ndarray:
        """Compute and cache RoPE frequencies for ``qk_rope_head_dim``."""
        return self.config.get_basic_frequencies(self.config.qk_rope_head_dim)  # pyright: ignore[reportReturnType]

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
        trace: bool = False,
    ) -> MoeModelOutput:
        """Forward pass through Xerxes2 returning ``MoeModelOutput``."""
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


@register_module(TaskType.CAUSAL_LM, config=Xerxes2Config, model_type="xerxes2")
class Xerxes2ForCausalLM(BaseCausalLMModule[Xerxes2Model, Xerxes2Config]):  # type: ignore
    """Xerxes2 backbone + MoE causal LM head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "xerxes2"
    _config_class = Xerxes2Config
    _base_model_class = Xerxes2Model
    _router_aux_loss_coef_attr = "router_aux_loss_coef"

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
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass delegating to ``forward_moe`` for auxiliary routing loss."""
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

    def create_transformer_cache_config(self, batch_size: int, max_length: int, **kwargs):
        """Create MLA-shaped ``TransformerCacheConfig``."""
        del kwargs
        return TransformerCacheConfig.create(
            num_hidden_layers=self.config.num_cache_layers,
            batch_size=batch_size,
            sequence_length=max_length,
            num_heads=self.config.num_attention_heads,
            key_dim=self.config.qk_rope_head_dim + self.config.qk_nope_head_dim,
            value_dim=self.config.vhead_dim,
        )
