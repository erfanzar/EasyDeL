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

"""Spectrax implementation of Amazon's Ergo sparse Mixture-of-Experts architecture."""

from __future__ import annotations

import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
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
    UnifiedAttentionCacheView,
)
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sharding import sharding_for_layout
from easydel.infra.utils import ArrayParam, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    Embed,
    OrthogonalResidualGate,
    RMSNorm,
    RotaryEmbedding,
    TopKRouter,
    UngatedMLP,
    dense_qkv_layout,
    pretransposed_weight_reform_param,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.moe import UngatedMoEExperts, make_sigmoid_bias_select_hook
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .ergo_configuration import ErgoConfig

_ERGO_LAYER_KEY_RULES: tp.Final[tuple[Rewrite, ...]] = (
    Rewrite(r"\.attention_norm\.", ".input_layernorm."),
    Rewrite(r"\.post_attention_norm\.", ".post_attention_layernorm."),
    Rewrite(r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    Rewrite(r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    Rewrite(r"\.post_attention_residual\.scale$", ".attention_residual_gate.weight"),
    Rewrite(r"\.post_ffn_residual\.scale$", ".feedforward_residual_gate.weight"),
    Rewrite(r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
    Rewrite(r"\.attention\.wo\.", ".self_attn.o_proj."),
    Rewrite(r"\.attention\.q_norm\.", ".self_attn.q_norm."),
    Rewrite(r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    Rewrite(r"\.feed_forward\.up\.", ".mlp.up_proj."),
    Rewrite(r"\.feed_forward\.down\.", ".mlp.down_proj."),
    Rewrite(r"\.feed_forward\.gate_kernel$", ".mlp.gate.linear.gate_kernel"),
    Rewrite(r"\.feed_forward\.router_bias$", ".mlp.gate.e_score_correction_bias"),
    Rewrite(r"\.feed_forward\.up_proj$", ".mlp.experts.up_proj"),
    Rewrite(r"\.feed_forward\.down_proj$", ".mlp.experts.down_proj"),
    Rewrite(r"\.feed_forward\.expert_output_norm\.scale$", ".mlp.experts.post_expert_norm.weight"),
    Rewrite(r"\.feed_forward\.shared_up_proj$", ".mlp.shared_experts.up_proj.shared_up_proj"),
    Rewrite(r"\.feed_forward\.shared_down_proj$", ".mlp.shared_experts.down_proj.shared_down_proj"),
    Rewrite(r"\.feed_forward\.shared_expert_output_norm\.scale$", ".mlp.shared_experts.norm.weight"),
)

ERGO_CAUSAL_LM_KEY_RULES = KeyRuleSet(
    [
        Map(r"^tok_embeddings\.weight$", "model.embed_tokens.weight"),
        Map(r"^norm\.weight$", "model.norm.weight"),
        Map(r"^output\.weight$", "lm_head.weight"),
        Rewrite(r"^layers\.", "model.layers."),
        *_ERGO_LAYER_KEY_RULES,
    ],
    otherwise=KEEP,
    name="ergo_causal_lm",
)

ERGO_BASE_KEY_RULES = KeyRuleSet(
    [
        Map(r"^(?:lm_head|output)\..*", None),
        Map(r"^(?:model\.embed_tokens|tok_embeddings)\.weight$", "embed_tokens.weight"),
        Map(r"^(?:model\.)?norm\.weight$", "norm.weight"),
        Rewrite(r"^model\.", ""),
        *_ERGO_LAYER_KEY_RULES,
    ],
    otherwise=KEEP,
    name="ergo_base",
)

ERGO_FP32_PARAM_PATTERNS: tp.Final[tuple[str, ...]] = (
    "embed_tokens",
    "norm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "attention_residual_gate",
    "feedforward_residual_gate",
    "q_norm",
    "k_norm",
    "mlp.gate.linear.weight",
    "post_expert_norm",
    "e_score_correction_bias",
)


def _fp32_rms_norm(dim: int, eps: float, rngs: spx.Rngs) -> RMSNorm:
    return RMSNorm(
        dim, eps=eps, dtype=jnp.float32, param_dtype=jnp.float32, fp32_scale=True, output_dtype=None, rngs=rngs
    )


def _build_ergo_sliding_rope(config: ErgoConfig, dtype: jnp.dtype) -> RotaryEmbedding:
    """Construct Ergo's on-the-fly interleaved FP32-compute RoPE via ``config.get_basic_rope``."""
    rope_params = (config.rope_parameters or {}).get("sliding_attention") or {
        "rope_type": "default",
        "rope_theta": float(config.rope_theta),
    }
    return config.get_basic_rope(
        dtype=dtype,
        head_size=int(config.head_dim),
        rotary_dim=int(config.head_dim),
        is_neox_style=False,
        base=float(rope_params.get("rope_theta", config.rope_theta)),
        on_the_fly=True,
        compute_dtype=jnp.float32,
        rope_scaling=rope_params,
    )


class ErgoAttention(UnifiedAttention):
    """Hybrid sliding-RoPE / global-NoPE GQA attention with pre-fused QKV and FP32 QK norms."""

    def __init__(
        self,
        config: ErgoConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.is_sliding = config.is_sliding_attention_layer(layer_idx)
        self.qk_scale: float | None = (
            float(config.global_attention_scale) ** 0.5
            if (not self.is_sliding and config.global_attention_scale is not None)
            else None
        )
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=config.sliding_window if self.is_sliding else None,
            use_qk_norm=True,
        )

    def define_network(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        self.qkv_proj = ColumnParallelLinear(
            config.hidden_size,
            (q_size, kv_size, kv_size),
            rngs=rngs,
            use_bias=config.attention_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            layout=dense_qkv_layout(q_size, kv_size, source_is_fused=True, target_prefix="qkv_proj"),
        )
        self.use_tp_interleaved_qkv = True
        self.o_proj = self._create_o_proj(config, dtype, param_dtype, precision, rngs)
        self.rotary = self._create_rotary(config, dtype)
        self.attention_performer = self._create_attention_performer(config, rngs)
        self.q_norm = self._create_q_norm(config, dtype, param_dtype, rngs)
        self.k_norm = self._create_k_norm(config, dtype, param_dtype, rngs)

    def _create_rotary(self, config: ErgoConfig, dtype: jnp.dtype):
        return _build_ergo_sliding_rope(config, dtype) if self.is_sliding else None

    def _create_q_norm(self, config: ErgoConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> RMSNorm:
        del dtype, param_dtype
        return _fp32_rms_norm(self.head_dim, config.rms_norm_eps, rngs)

    def _create_k_norm(self, config: ErgoConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> RMSNorm:
        del dtype, param_dtype
        return _fp32_rms_norm(self.head_dim, config.rms_norm_eps, rngs)

    def _postprocess_qkv(self, query_states, key_states, value_states):
        return self.q_norm(query_states), self.k_norm(key_states), value_states

    def _apply_rotary(self, query_states, key_states, position_ids, frequencies: tp.Any = None):
        if self.rotary is not None:
            query_states, key_states = self.rotary(
                positions=position_ids, query=query_states, key=key_states, frequencies=frequencies
            )
        if self.qk_scale is not None:
            scale = jnp.asarray(self.qk_scale, dtype=query_states.dtype)
            query_states = query_states * scale
            key_states = key_states * scale
        return query_states, key_states


class ErgoMLP(UngatedMLP):
    """Ungated squared-ReLU dense MLP used in Ergo's leading ``num_dense_blocks`` layers."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            intermediate_size=config.first_dense_intermediate_size,
            use_bias=False,
            rngs=rngs,
        )


class ErgoSharedExpert(UngatedMLP):
    """Normalized shared expert evaluated on every token in Ergo MoE layers."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            intermediate_size=config.shared_intermediate_size,
            use_bias=False,
            apply_logical_sharding_in_forward=False,
            checkpoint_names=("shared_mlp_up", "shared_mlp_act", "shared_mlp_down", None),
            rngs=rngs,
        )
        self.norm = _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Transpose pre-transposed Amazon-FMR Hub shared-expert weights on load."""
        return {
            **pretransposed_weight_reform_param(
                target="up_proj.weight", source="up_proj.shared_up_proj", log_label="Ergo Hub shared_up_proj"
            ),
            **pretransposed_weight_reform_param(
                target="down_proj.weight", source="down_proj.shared_down_proj", log_label="Ergo Hub shared_down_proj"
            ),
        }

    def forward(self, hidden_states: Array) -> Array:
        return checkpoint_name(self.norm(super().forward(hidden_states)), "shared_mlp_output")


class ErgoExperts(UngatedMoEExperts):
    """Stacked ungated routed experts with per-expert post-output :class:`ExpertRMSNorm`."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            transpose_reform_weights=False,
            use_post_expert_norm=True,
            apply_post_expert_norm=bool(config.moe_expert_output_rms_norm),
            post_expert_norm_eps=config.rms_norm_eps,
            post_expert_norm_dtype=jnp.float32,
            apply_logical_sharding_in_forward=False,
            checkpoint_names=("mlp_up", "mlp_act", "mlp_down", "mlp_output"),
            rngs=rngs,
        )


class ErgoTopkRouter(spx.Module):
    """Ergo MoE router emitting FP32 router logits plus ``e_score_correction_bias``."""

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        del param_dtype
        self.config = config
        self.dtype = dtype
        self.precision = precision
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(config.moe_routed_scaling_factor)

        self.linear = TopKRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            dtype=dtype,
            param_dtype=jnp.float32,
            precision=precision,
            compute_dtype=jnp.float32,
            input_cast_mode="weight_to_input",
            use_score_correction_bias=False,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.e_score_correction_bias = ArrayParam.bound(
            shape=(config.num_experts,),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.param,
            sharding=sharding_for_layout(common_types.Replicated),
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Transpose pre-transposed Amazon-FMR Hub ``gate_kernel`` on load."""
        return pretransposed_weight_reform_param(
            target="linear.weight", source="linear.gate_kernel", log_label="Ergo Hub gate_kernel"
        )

    def forward(self, hidden_states: Array) -> Float[Array, "tokens num_experts"]:
        return self.linear(hidden_states)


class ErgoMoE(SharedExpertMoeBlock):
    """Sparse Mixture-of-Experts block for Amazon Ergo."""

    _num_experts_attr = "num_experts"
    _experts_class = ErgoExperts
    _gate_class = ErgoTopkRouter
    _gate_up_proj_attr = None
    _wi_proj_attr = "up_proj"
    _down_proj_attr = "down_proj"
    _gated_experts = False
    _identity_normalize_gate_logits = True
    _apply_output_sharding = True
    _pass_layer_idx_to_moe_call = True
    _shared_expert_attr = "shared_experts"
    _shared_expert_class = ErgoSharedExpert

    def __init__(
        self,
        config: ErgoConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            layer_idx=int(layer_idx),
        )

    @staticmethod
    def _select_hook(
        config: ErgoConfig,
        e_score_correction_bias: Array,
        branch_dtype: jnp.dtype,
    ) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
        """Build the Ergo sigmoid top-k selection hook matching HF weight rounding."""
        return make_sigmoid_bias_select_hook(
            n_routed_experts=config.num_experts,
            e_score_correction_bias=e_score_correction_bias,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=config.moe_routed_scaling_factor,
            norm_eps=1e-20,
            round_weights_dtype=branch_dtype,
        )

    def _get_runtime_hooks(self, hidden_states: Array):
        return self.moe_hooks.replace(
            select_hook=self._select_hook(self.config, self.gate.e_score_correction_bias.value, hidden_states.dtype)
        )

    def _get_extra_moe_call_kwargs(self, hidden_states: Array) -> dict[str, tp.Any]:
        del hidden_states
        post_expert_norm_weight = (
            self.experts.post_expert_norm.weight.value if self.config.moe_expert_output_rms_norm else None
        )
        return {
            "wu_kernel": None,
            "post_expert_norm_weight": post_expert_norm_weight,
            "post_expert_norm_eps": self.config.rms_norm_eps,
        }


class ErgoDecoderLayer(spx.Module):
    """Single Ergo decoder layer with FP32 residual stream and dual orthogonal gates."""

    def __init__(
        self,
        config: ErgoConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.is_moe = config.is_moe_layer(self.layer_idx)

        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.self_attn = ErgoAttention(layer_idx=self.layer_idx, **common)
        self.mlp: ErgoMLP | ErgoMoE = ErgoMoE(layer_idx=self.layer_idx, **common) if self.is_moe else ErgoMLP(**common)

        self.input_layernorm = _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)
        self.post_attention_layernorm = _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)
        self.pre_feedforward_layernorm = _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)
        self.post_feedforward_layernorm = _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)
        gate_kwargs = dict(dtype=jnp.float32, param_dtype=jnp.float32, rngs=rngs)
        self.attention_residual_gate = OrthogonalResidualGate(config.hidden_size, **gate_kwargs)
        self.feedforward_residual_gate = OrthogonalResidualGate(config.hidden_size, **gate_kwargs)

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: tuple[Array, Array] | None = None,
    ) -> DecoderLayerOutput:
        """Execute attention + MLP/MoE sub-blocks with FP32 orthogonal residual gating."""
        branch_dtype = self.dtype

        residual = hidden_states
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states).astype(branch_dtype),
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies if self.self_attn.is_sliding else None,
        )
        hidden_states = apply_logical_sharding(
            self.attention_residual_gate(
                self.post_attention_layernorm(attn_out.attention_output.astype(jnp.float32)), residual
            ),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        residual = hidden_states
        ffn_in = self.pre_feedforward_layernorm(hidden_states).astype(branch_dtype)
        router_logits = None
        if self.is_moe:
            ffn_out, moe_router_logits = tp.cast(ErgoMoE, self.mlp)(ffn_in)
            if output_router_logits:
                router_logits = moe_router_logits
        else:
            dense_mlp = tp.cast(ErgoMLP, self.mlp)
            ffn_out = (
                blockwise_ffn(dense_mlp, ffn_in, self.config.scan_mlp_chunk_size)
                if self.config.use_scan_mlp
                else dense_mlp(ffn_in)
            )
        hidden_states = apply_logical_sharding(
            self.feedforward_residual_gate(self.post_feedforward_layernorm(ffn_out.astype(jnp.float32)), residual),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_out.attention_weight if output_attentions else None,
            router_logits=router_logits,
            cache_view=attn_out.cache_view,
        )


@register_module(TaskType.BASE_MODULE, config=ErgoConfig, model_type="ergo")
class ErgoModel(BaseDecoderModel):
    """Amazon Ergo decoder backbone (``TaskType.BASE_MODULE``)."""

    _layer_class = ErgoDecoderLayer
    _init_loop_modules_enabled = False
    _use_frequencies = False
    _output_router_logits_supported = True
    _validate_sequence_length = False

    checkpoint_key_rules: ClassVar[KeyRuleSet] = ERGO_BASE_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ERGO_FP32_PARAM_PATTERNS

    def _build_embedding(self, config, dtype, param_dtype, rngs):
        del dtype, param_dtype
        return Embed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

    def _build_norm(self, config, dtype, param_dtype, rngs):
        del dtype, param_dtype
        return _fp32_rms_norm(config.hidden_size, config.rms_norm_eps, rngs)

    def _post_init(self, config, dtype, param_dtype, precision, rngs) -> None:
        del param_dtype, precision, rngs
        self._has_sliding_layers = any(config.is_sliding_attention_layer(i) for i in range(config.num_hidden_layers))
        self.rotary_emb: RotaryEmbedding | None = (
            _build_ergo_sliding_rope(config, dtype) if self._has_sliding_layers else None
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
        """Forward pass through the Ergo decoder trunk."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")
        seq_len = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
        if mode is None:
            if seq_len == 1 and past_key_values is not None:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(len(self.layers))

        sliding_frequencies = self.rotary_emb.compute_cos_sin(position_ids) if self.rotary_emb is not None else None
        has_heterogeneous_layers = len(set(self.config.layer_types)) > 1 or len(set(self.config.mlp_layer_types)) > 1
        embed_dtype = inputs_embeds.dtype if inputs_embeds is not None else jnp.float32
        residual_dtype_changes = embed_dtype != jnp.float32

        outputs = self._run_decoder(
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
            trace=has_heterogeneous_layers,
            force_trace_layers=residual_dtype_changes,
            extra_layer_kwargs={"frequencies": sliding_frequencies},
        )
        attentions = tuple(a for a in outputs.attentions if a is not None) if outputs.attentions is not None else None
        return MoeModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            hidden_states=outputs.hidden_states,
            attentions=attentions,
            past_key_values=outputs.past_key_values,
            router_logits=outputs.router_logits,
        )


@register_module(TaskType.CAUSAL_LM, config=ErgoConfig, model_type="ergo")
class ErgoForCausalLM(BaseCausalLMModule[ErgoModel, ErgoConfig]):  # type: ignore
    """Amazon Ergo causal language model (``TaskType.CAUSAL_LM``)."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "ergo"
    _config_class = ErgoConfig

    checkpoint_key_rules: ClassVar[KeyRuleSet] = ERGO_CAUSAL_LM_KEY_RULES
    fp32_param_patterns: ClassVar[tuple[str, ...]] = ERGO_FP32_PARAM_PATTERNS

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            base_model_class=ErgoModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=config.tie_word_embeddings,
            lm_head_name="lm_head",
            lm_head_bias=False,
            lm_head_class=ColumnParallelLinear,
            lm_head_kwargs={"output_dtype": jnp.float32, "input_cast_mode": "to_weight"},
            lm_head_kernel_init=jax.nn.initializers.normal(config.initializer_range),
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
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
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
        """Forward pass for causal language modeling with MoE diagnostics."""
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


__all__ = [
    "ERGO_BASE_KEY_RULES",
    "ERGO_CAUSAL_LM_KEY_RULES",
    "ERGO_FP32_PARAM_PATTERNS",
    "ErgoAttention",
    "ErgoDecoderLayer",
    "ErgoExperts",
    "ErgoForCausalLM",
    "ErgoMLP",
    "ErgoMoE",
    "ErgoModel",
    "ErgoSharedExpert",
    "ErgoTopkRouter",
]
