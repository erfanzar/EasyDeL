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

"""Spectrax implementation of DeepSeek-V2 (Multi-head Latent Attention + DeepSeekMoE)."""

import functools
from typing import ClassVar

import jax
import spectrax as spx
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import common_types, nn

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
from easydel.layers.attention._decoder_base import TransformerDecoderLayer
from easydel.layers.mlp import GatedMLP
from easydel.layers.moe import GatedMoEExperts, make_group_topk_select_hook
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel

from .deepseek_configuration import DeepseekV2Config


class DeepseekV2MLPMoE(GatedMoEExperts):
    """Expert-parallel SwiGLU FFN used inside DeepSeek-V2 MoE layers."""

    def __init__(
        self,
        config: DeepseekV2Config,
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
            checkpoint_names=("mlp_gate_up", None, "mlp_down", None),
            rngs=rngs,
        )


class DeepseekV2MLP(GatedMLP):
    """SwiGLU feed-forward used by DeepSeek-V2 dense layers and shared experts."""

    def __init__(
        self,
        config: DeepseekV2Config,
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
            hidden_size=hidden_size or config.hidden_size,
            intermediate_size=intermediate_size or config.intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(),
            rngs=rngs,
        )


class MoEGate(spx.Module):
    """DeepSeek-V2 router projection: ``hidden -> n_routed_experts`` fp32 logits."""

    def __init__(
        self,
        config: DeepseekV2Config,
        layer_idx: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.rngs = rngs
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = ArrayParam.bound(
            shape=(self.n_routed_experts, self.gating_dim),
            dtype=self.param_dtype,
            init_method="kaiming_uniform",
            key=rngs.parameters,
        )
        self.dp = nn.Dropout(0, rngs=rngs)

    def forward(
        self, hidden_states: Float[Array, "batch seq_len hidden_dim"]
    ) -> Float[Array, "batch seq_len hidden_dim"]:
        """Compute pre-softmax fp32 router logits for input tokens."""
        kernel = self.weight.value.astype(jnp.float32)
        if kernel.shape == (self.n_routed_experts, hidden_states.shape[-1]):
            proj_kernel = kernel.T
        elif kernel.shape == (hidden_states.shape[-1], self.n_routed_experts):
            proj_kernel = kernel
        else:
            raise ValueError(f"Unexpected gate kernel shape {kernel.shape} for hidden size {hidden_states.shape[-1]}.")
        return checkpoint_name(
            jnp.matmul(hidden_states.astype(jnp.float32), proj_kernel, precision=self.precision),
            "moe_router_logits",
        )


class DeepseekV2MoE(SharedExpertMoeBlock):
    """DeepSeek-V2 MoE layer: softmax grouped top-k routed experts + optional shared expert."""

    _num_experts_attr = "n_routed_experts"
    _gate_class = MoEGate
    _experts_class = DeepseekV2MLPMoE
    _experts_intermediate_size_attr = "moe_intermediate_size"
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = DeepseekV2MLP
    _shared_expert_optional = True
    _shared_expert_count_attr = "n_shared_experts"
    _shared_expert_unit_size_attr = "moe_intermediate_size"
    _identity_normalize_gate_logits = True

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        super()._post_init(config, dtype, param_dtype, precision, rngs)
        self.experts_per_rank = config.n_routed_experts
        self.moe_hooks = self.moe_hooks.replace(select_hook=self._select_hook(config))

    @staticmethod
    def _select_hook(config: DeepseekV2Config) -> functools.partial:
        """DeepSeek-V2 softmax (optional group-limited greedy) routing hook."""
        if config.scoring_func != "softmax":
            raise ValueError(f"DeepSeek-V2 routes on softmax scores; got scoring_func={config.scoring_func!r}.")
        if config.topk_method in {"gready", "greedy"}:
            n_group, topk_group = 1, 1
        elif config.topk_method == "group_limited_greedy":
            n_group, topk_group = config.n_group, config.topk_group
        else:
            raise ValueError(f"Unsupported top-k method: {config.topk_method}")
        return make_group_topk_select_hook(
            n_routed_experts=config.n_routed_experts,
            score_fn="softmax",
            n_group=n_group,
            topk_group=topk_group,
            group_score="max",
            norm_topk_prob=bool(config.norm_topk_prob) and config.num_experts_per_tok > 1,
            routed_scaling_factor=config.routed_scaling_factor,
        )


class _MLAAttentionBase(UnifiedAttention):
    """Shared Multi-head Latent Attention (MLA) initialization and projection mapping."""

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
        config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: str | jax.lax.Precision | None = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        self.config = config
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        q_lora_rank = getattr(config, "q_lora_rank", None)
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="mla",
            causal=True,
            use_mla_lora=q_lora_rank is not None and q_lora_rank > 0,
        )
        self.head_dim = self.v_head_dim


class DeepseekV2Attention(_MLAAttentionBase):
    """Multi-head Latent Attention (MLA) for DeepSeek-V2."""

    def define_network(
        self,
        config: DeepseekV2Config,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.Precision,
        rngs: spx.Rngs,
    ):
        """Build the MLA projection stack via :meth:`UnifiedAttention._build_mla_projections`."""
        self._build_mla_projections(config, dtype, param_dtype, precision, rngs)


class DeepseekV2DecoderLayer(TransformerDecoderLayer):
    """Single DeepSeek-V2 pre-norm decoder layer (MLA + dense MLP or MoE)."""

    _attn_class = DeepseekV2Attention
    _pre_attn_sharding = True
    _post_mlp_sharding = True
    _checkpoint_residual = False
    _checkpoint_layer_output = False

    def _build_mlp(self, config, layer_idx, dtype, param_dtype, precision, rngs):
        is_moe = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        mlp_cls = DeepseekV2MoE if is_moe else DeepseekV2MLP
        return mlp_cls(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _should_scan_mlp(self) -> bool:
        return bool(self.config.use_scan_mlp and isinstance(self.mlp, DeepseekV2MLP))


class _MLADecoderModelBase(BaseDecoderModel):
    """Shared MLA decoder trunk providing ``qk_rope_head_dim`` frequencies and MoE forward."""

    _output_router_logits_supported = True
    _supports_hybrid_loop_kv = False

    @functools.cached_property
    def frequencies(self):
        """Compute RoPE frequencies sized to ``qk_rope_head_dim``."""
        return self.config.get_basic_frequencies(
            head_size=self.config.qk_rope_head_dim,
            rotary_dim=self.config.qk_rope_head_dim,
            base=self.config.rope_theta,
        )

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
        """Forward pass through the MLA decoder backbone."""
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


@register_module(TaskType.BASE_MODULE, DeepseekV2Config, model_type="deepseek_v2")
class DeepseekV2Model(_MLADecoderModelBase):
    """DeepSeek-V2 decoder backbone with MLA attention and dense/MoE layers."""

    _layer_class = DeepseekV2DecoderLayer
    _checkpoint_embeddings = False
    _checkpoint_model_output = False


def _compute_mla_moe_aux_loss(config, outputs, attention_mask, *, layer_probs_and_selected):
    """Compute DeepSeek-style sequence/batch auxiliary load-balancing loss across MoE layers."""
    if outputs.router_logits is None or len(outputs.router_logits) == 0:
        return None
    coef = getattr(config, "router_aux_loss_coef", None)
    if coef is None:
        coef = getattr(config, "aux_loss_alpha", None)
    if not coef:
        return None

    num_experts = config.n_routed_experts
    top_k = config.num_experts_per_tok
    batch_size, sequence_length = outputs.last_hidden_state.shape[:2]
    mask = (
        jnp.ones((batch_size, sequence_length), dtype=jnp.float32)
        if attention_mask is None
        else jnp.asarray(attention_mask, dtype=jnp.float32)
    )
    if mask.shape != (batch_size, sequence_length):
        raise ValueError(f"attention_mask must have shape {(batch_size, sequence_length)}, got {mask.shape}.")
    if not config.seq_aux:
        mask = mask.reshape(1, -1)
    token_count = jnp.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
    num_groups, group_tokens = mask.shape

    def _count_experts(sel_group: Array, mask_group: Array) -> Array:
        weights = jnp.broadcast_to(mask_group[:, None], sel_group.shape).reshape(-1)
        return jax.ops.segment_sum(weights, sel_group.reshape(-1), num_segments=num_experts)

    losses = []
    for probabilities, selected in layer_probs_and_selected:
        weighted_counts = jax.vmap(_count_experts)(selected.reshape(num_groups, group_tokens, top_k), mask)
        probabilities = probabilities.reshape(num_groups, group_tokens, num_experts)
        frequency = weighted_counts / (token_count * top_k)
        mean_probability = (probabilities * mask[..., None]).sum(axis=1) / token_count
        losses.append(num_experts * jnp.mean(jnp.sum(frequency * mean_probability, axis=-1)))
    return coef * jnp.mean(jnp.stack(losses))


def _create_expanded_mla_ragged_cache_config(
    owner,
    max_length: int,
    *,
    page_size: int = 128,
    hbm_utilization: float = 0.9,
    dtype: jnp.dtype | None = None,
    max_cache_tokens: int | None = None,
    num_hidden_layers: int | None = None,
    reserved_bytes_per_device: int = 0,
    mesh=None,
):
    """Build a standard paged KV cache sized for decompressed MLA key/value heads."""
    from easydel.caching import RaggedPagesCacheConfig

    text_config = owner.config.get_text_config()
    q_head_dim = text_config.qk_nope_head_dim + text_config.qk_rope_head_dim
    mechanism = getattr(text_config.attn_mechanism, "value", text_config.attn_mechanism)
    if dtype is None:
        dtype = text_config.kvdtype
        if isinstance(dtype, str):
            dtype = getattr(jnp, dtype, jnp.bfloat16)
    return RaggedPagesCacheConfig.create(
        mesh=owner.mesh if mesh is None else mesh,
        runtime_sharding_resolver=text_config.runtime_sharding_resolver,
        kvdtype=dtype,
        max_model_length=max_length,
        num_hidden_layers=owner.config.num_cache_layers if num_hidden_layers is None else num_hidden_layers,
        num_kv_heads=text_config.num_attention_heads,
        kv_head_dim_size=q_head_dim,
        k_headdim=q_head_dim,
        v_headdim=text_config.v_head_dim,
        hbm_utilization=hbm_utilization,
        page_size=page_size,
        max_cache_tokens=max_cache_tokens,
        version="v2" if str(mechanism) == "ragged_page_attention_v2" else "v3",
        reserved_bytes_per_device=reserved_bytes_per_device,
    )


class _MLACausalLMBase(BaseCausalLMModule):
    """Shared MLA CausalLM base with MoE forward and MLA-compatible cache configs."""

    _router_aux_loss_coef_attr = "router_aux_loss_coef"

    def _compute_aux_loss(self, outputs, attention_mask):
        return None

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
        """Forward pass for MLA causal language modeling."""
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
            aux_loss_fn=self._compute_aux_loss,
        )

    def create_transformer_cache_config(self, batch_size: int, max_length: int, **kwargs):
        """Create MLA-compatible transformer cache configuration."""
        del kwargs
        return super().create_transformer_cache_config(batch_size=batch_size, max_length=max_length, pad_token_id=-100)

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
        from easydel.infra.mixins.generation import EasyGenerationMixin

        text_config = self.config.get_text_config()
        mechanism = getattr(text_config.attn_mechanism, "value", text_config.attn_mechanism)
        if mechanism not in (
            "multi_latent_ragged_page_attention_v1",
            "multi_latent_ragged_page_attention_v2",
        ) and not hasattr(self, "_create_standard_ragged_page_cache_config"):
            return _create_expanded_mla_ragged_cache_config(
                self,
                max_length=max_length,
                page_size=page_size,
                hbm_utilization=hbm_utilization,
                dtype=dtype,
                max_cache_tokens=max_cache_tokens,
                reserved_bytes_per_device=reserved_bytes_per_device,
            )
        return EasyGenerationMixin.create_ragged_page_cache_config(
            self,
            max_length=max_length,
            page_size=page_size,
            hbm_utilization=hbm_utilization,
            dtype=dtype,
            max_cache_tokens=max_cache_tokens,
            reserved_bytes_per_device=reserved_bytes_per_device,
        )


@register_module(TaskType.CAUSAL_LM, DeepseekV2Config, model_type="deepseek_v2")
class DeepseekV2ForCausalLM(_MLACausalLMBase):
    """DeepSeek-V2 causal language model with MoE auxiliary load-balancing loss."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "deepseek_v2"
    _config_class = DeepseekV2Config
    _base_model_class = DeepseekV2Model

    def _compute_aux_loss(self, outputs, attention_mask):
        """Compute auxiliary load-balancing loss across DeepSeek-V2 MoE layers."""
        if not outputs.router_logits:
            return None
        num_experts, top_k = self.config.n_routed_experts, self.config.num_experts_per_tok
        select = DeepseekV2MoE._select_hook(self.config)
        pairs = []
        for logits in outputs.router_logits:
            logits = logits.reshape(-1, num_experts).astype(jnp.float32)
            pairs.append((jax.nn.softmax(logits, axis=-1), select(logits, None, top_k)[1]))
        return _compute_mla_moe_aux_loss(self.config, outputs, attention_mask, layer_probs_and_selected=pairs)
