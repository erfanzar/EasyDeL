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

"""Spectrax implementation of Mistral4 (MLA with Llama-4 temperature + softmax grouped MoE)."""

import functools

import jax
import jax.numpy as jnp
import spectrax as spx
from jaxtyping import Array, Float, Int

from easydel.infra.factory import TaskType, register_module
from easydel.layers.attention import FlexibleAttentionModule
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.moe import GatedMoEExperts, TopKRouter, moe_group_topk_select
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import BaseSequenceClassificationModule
from easydel.modules.deepseek_v2.modeling_deepseek import (
    _create_expanded_mla_ragged_cache_config,
    _MLAAttentionBase,
    _MLACausalLMBase,
    _MLADecoderModelBase,
)
from easydel.modules.deepseek_v3.modeling_deepseek import DeepseekV3MLP

from .mistral4_configuration import Mistral4Config


class Mistral4MLP(DeepseekV3MLP):
    """SwiGLU feed-forward used by Mistral4 dense layers and shared experts."""


class Mistral4TopkRouter(TopKRouter):
    """Mistral4 softmax router emitting raw fp32 logits (no correction bias)."""

    def __init__(
        self,
        config: Mistral4Config,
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
            use_score_correction_bias=False,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.gating_dim = config.hidden_size


class Mistral4MLPMoE(GatedMoEExperts):
    """Expert-parallel SwiGLU FFN used inside Mistral4 MoE layers."""

    def __init__(
        self,
        config: Mistral4Config,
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
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            apply_logical_sharding_in_forward=True,
            checkpoint_names=("mlp_gate_up", "mlp_gate", "mlp_down", "mlp_output"),
            gate_checkpoint_post_act=True,
            rngs=rngs,
        )


class Mistral4MoE(SharedExpertMoeBlock):
    """Mistral4 MoE layer: softmax grouped top-k routing + routed/shared experts."""

    _num_experts_attr = "n_routed_experts"
    _gate_class = Mistral4TopkRouter
    _experts_class = Mistral4MLPMoE
    _experts_intermediate_size_attr = "moe_intermediate_size"
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = Mistral4MLP
    _shared_expert_optional = True
    _shared_expert_count_attr = "n_shared_experts"
    _shared_expert_unit_size_attr = "moe_intermediate_size"

    def __init__(
        self,
        config: Mistral4Config,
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
        self.moe_hooks = self.moe_hooks.replace(
            normalize_gate_logits=lambda x: jax.nn.softmax(x.astype(jnp.float32), axis=-1),
            select_hook=functools.partial(
                moe_group_topk_select,
                n_routed_experts=config.n_routed_experts,
                score_fn="none",
                n_group=config.n_group,
                topk_group=config.topk_group,
                norm_topk_prob=config.norm_topk_prob,
                routed_scaling_factor=config.routed_scaling_factor,
            ),
        )

    def _get_extra_moe_call_kwargs(self, hidden_states: Array) -> dict:
        del hidden_states
        return {"layer_idx": getattr(self, "layer_idx", None) if self.config.moe_debug else None}


class Mistral4Attention(_MLAAttentionBase):
    """Multi-head Latent Attention for Mistral4 with Llama-4 attention temperature."""

    def __init__(
        self,
        config: Mistral4Config,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        rope_params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        beta = rope_params.get("llama_4_scaling_beta") if isinstance(rope_params, dict) else None
        original_max = rope_params.get("original_max_position_embeddings") if isinstance(rope_params, dict) else None
        self.llama_4_scaling_beta = float(beta) if beta is not None else None
        self.llama_4_original_max_position_embeddings = float(original_max) if original_max is not None else None
        super().__init__(config, dtype, param_dtype, precision, rngs=rngs, layer_idx=layer_idx)

    def define_network(
        self,
        config: Mistral4Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the MLA projection stack via :meth:`UnifiedAttention._build_mla_projections`."""
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)

    def _create_attention_performer(self, config, rngs):
        """Create attention performer with plain ``qk_head_dim ** -0.5`` softmax scale."""
        return FlexibleAttentionModule(
            rngs=rngs,
            base_config=config,
            softmax_scale=float(self.q_head_dim**-0.5),
            dropout_prob=getattr(config, "attention_dropout", 0.0),
        )

    def _llama_4_attn_scale(self, position_ids: Array) -> Array | None:
        """Compute Llama-4 position-dependent attention temperature."""
        if self.llama_4_scaling_beta is None or self.llama_4_original_max_position_embeddings is None:
            return None
        positions = position_ids.astype(jnp.float32)
        return 1.0 + self.llama_4_scaling_beta * jnp.log1p(
            jnp.floor(positions / self.llama_4_original_max_position_embeddings)
        )

    def _postprocess_mla_queries(
        self,
        q_nope: Float[Array, "batch heads seq_len nope_dim"],
        q_pe: Float[Array, "batch heads seq_len rope_dim"],
        position_ids: Int[Array, "batch seq_len"],
    ) -> tuple[Array, Array]:
        """Apply Llama-4 temperature scaling to MLA queries."""
        attn_scale = self._llama_4_attn_scale(position_ids)
        if attn_scale is not None:
            scale = attn_scale[:, None, :, None]
            q_nope = (q_nope * scale).astype(q_nope.dtype)
            q_pe = (q_pe * scale).astype(q_pe.dtype)
        return q_nope, q_pe


class Mistral4DecoderLayer(TransformerDecoderLayer):
    """Single Mistral4 pre-norm decoder layer (MLA + dense MLP or MoE)."""

    _attn_class = Mistral4Attention
    _pre_attn_sharding = True
    _post_mlp_sharding = True

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        if config.n_routed_experts is not None and layer_idx >= config.first_k_dense_replace:
            return Mistral4MoE(
                config=config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            )
        return Mistral4MLP(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return bool(self.config.use_scan_mlp and isinstance(self.mlp, Mistral4MLP))


@register_module(TaskType.BASE_MODULE, Mistral4Config, model_type="mistral4")
class Mistral4Model(_MLADecoderModelBase):
    """Mistral4 decoder backbone with MLA attention and softmax-routed MoE layers."""

    _layer_class = Mistral4DecoderLayer


@register_module(TaskType.CAUSAL_LM, Mistral4Config, model_type="mistral4")
class Mistral4ForCausalLM(_MLACausalLMBase):
    """Mistral4 causal language model."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "mistral4"
    _config_class = Mistral4Config
    _base_model_class = Mistral4Model

    def create_transformer_cache_config(self, batch_size: int, max_length: int, **kwargs):
        """Create MLA-compatible transformer cache configuration."""
        del kwargs
        from easydel.caching import TransformerCacheConfig

        config = self.config
        q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        return TransformerCacheConfig.create(
            num_hidden_layers=config.num_cache_layers,
            batch_size=batch_size,
            sequence_length=max_length,
            num_heads=config.num_attention_heads,
            key_heads=config.num_attention_heads,
            value_heads=config.num_attention_heads,
            key_dim=q_head_dim,
            value_dim=config.v_head_dim,
        )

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
        """Create MLA-compatible paged cache configuration."""
        from easydel.caching import MLARaggedPagesCacheConfig

        config = self.config
        text_config = config.get_text_config()
        attn_mechanism = getattr(text_config, "attn_mechanism", None)
        mech_val = getattr(attn_mechanism, "value", attn_mechanism)
        if str(mech_val) in ("multi_latent_ragged_page_attention_v1", "multi_latent_ragged_page_attention_v2"):
            return MLARaggedPagesCacheConfig.create(
                mesh=self.mesh,
                runtime_sharding_resolver=text_config.runtime_sharding_resolver,
                kvdtype=text_config.kvdtype if dtype is None else dtype,
                max_model_length=max_length,
                num_hidden_layers=config.num_cache_layers,
                num_kv_heads=config.num_attention_heads,
                kv_lora_rank=config.kv_lora_rank,
                qk_rope_head_dim=config.qk_rope_head_dim,
                hbm_utilization=hbm_utilization,
                page_size=page_size,
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
        return _create_expanded_mla_ragged_cache_config(
            self,
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )


@register_module(TaskType.SEQUENCE_CLASSIFICATION, config=Mistral4Config, model_type="mistral4")
class Mistral4ForSequenceClassification(BaseSequenceClassificationModule[Mistral4Model, Mistral4Config]):
    """Mistral4 model for sequence classification tasks."""

    _task_type = TaskType.SEQUENCE_CLASSIFICATION
    _model_type = "mistral4"
    _config_class = Mistral4Config

    def __init__(
        self,
        config: Mistral4Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=Mistral4Model,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            pooling_strategy="last",
            score_head_bias=False,
        )
