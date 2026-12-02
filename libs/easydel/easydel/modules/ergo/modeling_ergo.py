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

"""Spectrax implementation of Amazon's Ergo sparse Mixture-of-Experts architecture.

Supports Amazon Frontier Model Research's official HuggingFace checkpoints
(``Amazon-FMR/Ergo``, ``Amazon-FMR/Ergo-mxfp8``, ``Amazon-FMR/Ergo-bf16``) as
well as upstream ``transformers`` native ``ErgoModel`` / ``ErgoForCausalLM``
state dicts.

Composed directly from EasyDeL's shared ``easydel.layers`` primitives:

- **RoPE:** Standard :meth:`EasyDeLBaseConfig.get_basic_rope` with
  ``is_neox_style=False``, ``on_the_fly=True``, and ``compute_dtype=jnp.float32``
  on sliding-attention layers (avoiding materializing a 1M-position HBM table);
  global layers are NoPE.
- **Attention:** :class:`ErgoAttention` (:class:`UnifiedAttention` subclass)
  with pre-fused QKV (``source_is_fused=True``), per-head FP32-scaled
  :class:`RMSNorm` (``q_norm``, ``k_norm``), sliding-window interleaved RoPE,
  and optional ``global_attention_scale`` on global NoPE layers.
- **Dense & Shared MLPs:** :class:`ErgoMLP` and :class:`ErgoSharedExpert` using
  :class:`ColumnParallelLinear`, :class:`RowParallelLinear`, and :class:`RMSNorm`.
- **Sparse MoE:** :class:`ErgoTopkRouter` (using :class:`ParallelLinear` with
  ``output_dtype=jnp.float32, input_cast_mode="weight_to_input"``),
  :class:`ErgoExperts` (using :class:`ColumnParallelMoELinear`,
  :class:`RowParallelMoELinear`, and :class:`ExpertRMSNorm`), and
  :class:`ErgoMoE` delegating directly to :meth:`BaseMoeModule.moe_call` with
  ``post_expert_norm_weight`` and ``gated=False``.
- **Decoder & Causal LM:** :class:`ErgoDecoderLayer` using
  :class:`OrthogonalResidualGate` over a float32 residual stream,
  :class:`ErgoModel` (``TaskType.BASE_MODULE``), and :class:`ErgoForCausalLM`
  (``TaskType.CAUSAL_LM``) using :class:`ColumnParallelLinear` with
  ``output_dtype=jnp.float32, input_cast_mode="to_weight"``.
"""

from __future__ import annotations

import functools
import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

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
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import DecoderLayerOutput, MoeCausalLMOutput, MoeModelOutput
from easydel.infra.sharding import sharding_for_layout
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    ExpertRMSNorm,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    OrthogonalResidualGate,
    ParallelLinear,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
    RowParallelMoELinear,
    dense_qkv_layout,
    moe_down_projection_reform_param,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.moe import moe_group_topk_select
from easydel.modules._base import BaseCausalLMModule
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite

from .ergo_configuration import ErgoConfig

# Shared per-layer key rewrites mapping Amazon-FMR Hub safetensors naming
# (``layers.{i}.attention.wqkv.weight``, ``layers.{i}.feed_forward.*``) onto
# canonical transformers / EasyDeL parameter paths. The three Hub tensors that
# are already stored in EasyDeL's ``(in_features, out_features)`` orientation
# (``gate_kernel``, ``shared_up_proj``, ``shared_down_proj``) are routed to
# distinct sentinel suffixes so ``_ErgoHubReformMixin._get_reform_param`` can
# distinguish them unambiguously from PyTorch-oriented ``transformers`` weights
# even when ``shared_intermediate_size == hidden_size`` (e.g. 8192 x 8192).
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

# Exact match to HuggingFace ``ErgoPreTrainedModel._keep_in_fp32_modules_strict``.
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


def _transpose_2d_for_hub(tensor: tp.Any) -> tp.Any:
    """Transpose an ``(in_features, out_features)`` Hub 2D tensor to PyTorch ``(out, in)``."""
    return tensor.transpose(0, 1).contiguous()


def _make_hub_pretransposed_rule(
    *,
    full_target: str,
    full_source: str,
    log_label: str,
) -> dict[str, tp.Any]:
    """Build a bidirectional ``reform_param`` fusion rule for a pre-transposed Hub weight.

    Amazon-FMR Hub checkpoints store ``gate_kernel``, ``shared_up_proj``, and
    ``shared_down_proj`` in EasyDeL's ``(in_features, out_features)`` layout,
    whereas ``transformers`` native ``ErgoForCausalLM`` stores them as PyTorch
    ``nn.Linear`` ``(out_features, in_features)`` weights. Routing the Hub keys
    through this rule transposes them into PyTorch orientation before the
    converter's standard 2D weight transpose runs, while leaving ``transformers``
    native keys untouched on load and preserving canonical PyTorch names on export.

    Args:
        full_target: Fully-qualified canonical parameter key (e.g.
            ``"model.layers.1.mlp.gate.linear.weight"``).
        full_source: Fully-qualified Hub sentinel key produced by
            :data:`ERGO_CAUSAL_LM_KEY_RULES` or :data:`ERGO_BASE_KEY_RULES`.
        log_label: Human-readable label for checkpoint conversion logs.

    Returns:
        Valid ``reform_param`` fusion rule dictionary.
    """

    def _keep_canonical_target(tensor: tp.Any) -> dict[str, tp.Any]:
        return {full_target: tensor}

    return {
        "sources": (full_source,),
        "fuser": _transpose_2d_for_hub,
        "inverse_fuser": _keep_canonical_target,
        "log_label": log_label,
    }


def _build_ergo_sliding_rope(config: ErgoConfig, dtype: jnp.dtype) -> RotaryEmbedding:
    """Construct Ergo's on-the-fly interleaved FP32-compute RoPE via ``config.get_basic_rope``."""
    rope_params = (config.rope_parameters or {}).get("sliding_attention")
    if rope_params is None:
        rope_params = {"rope_type": "default", "rope_theta": float(config.rope_theta)}
    base = float(rope_params.get("rope_theta", config.rope_theta))
    return config.get_basic_rope(
        dtype=dtype,
        head_size=int(config.head_dim),
        rotary_dim=int(config.head_dim),
        is_neox_style=False,
        base=base,
        on_the_fly=True,
        compute_dtype=jnp.float32,
        rope_scaling=rope_params,
    )


class ErgoAttention(UnifiedAttention):
    """Hybrid sliding-RoPE / global-NoPE GQA attention for Amazon Ergo.

    - Stores a single pre-fused ``qkv_proj`` with TP-interleaved
      ``dense_qkv_layout(..., source_is_fused=True)`` so both Amazon-FMR Hub
      (``wqkv.weight``) and ``transformers`` (``qkv_proj.weight``) checkpoints
      load and export cleanly under arbitrary TP sizes.
    - Applies per-head FP32-scaled RMSNorm (``q_norm``, ``k_norm``) after
      splitting Q/K/V and reshaping into heads.
    - Sliding layers apply on-the-fly interleaved RoPE via
      :meth:`EasyDeLBaseConfig.get_basic_rope` and causal sliding-window masking
      (``sliding_window``).
    - Global layers omit RoPE (NoPE) and optionally multiply Q and K by
      ``sqrt(global_attention_scale)`` (rounded to ``query_states.dtype``) before
      KV cache insertion.
    """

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
        """Initialize an Ergo attention layer.

        Args:
            config: Model configuration with attention geometry and schedule.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype (branch dtype).
            param_dtype: Parameter storage dtype for QKV/O projections.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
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
        """Build pre-fused ``qkv_proj``, ``o_proj``, FP32 Q/K norms, and optional RoPE."""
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
            layout=dense_qkv_layout(
                q_size,
                kv_size,
                source_is_fused=True,
                target_prefix="qkv_proj",
            ),
        )
        self.use_tp_interleaved_qkv = True
        self.o_proj = self._create_o_proj(config, dtype, param_dtype, precision, rngs)
        self.rotary = self._create_rotary(config, dtype)
        self.attention_performer = self._create_attention_performer(config, rngs)
        self.q_norm = self._create_q_norm(config, dtype, param_dtype, rngs)
        self.k_norm = self._create_k_norm(config, dtype, param_dtype, rngs)

    def _create_rotary(self, config: ErgoConfig, dtype: jnp.dtype):
        """Return shared on-the-fly interleaved RoPE for sliding layers and ``None`` for NoPE global layers."""
        if not self.is_sliding:
            return None
        return _build_ergo_sliding_rope(config, dtype)

    def _create_q_norm(self, config: ErgoConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> RMSNorm:
        """Build FP32-stored, FP32-scaled per-head query RMSNorm."""
        del dtype, param_dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            fp32_scale=True,
            output_dtype=None,
            rngs=rngs,
        )

    def _create_k_norm(self, config: ErgoConfig, dtype: jnp.dtype, param_dtype: jnp.dtype, rngs: spx.Rngs) -> RMSNorm:
        """Build FP32-stored, FP32-scaled per-head key RMSNorm."""
        del dtype, param_dtype
        return RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            fp32_scale=True,
            output_dtype=None,
            rngs=rngs,
        )

    def _postprocess_qkv(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        value_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Apply per-head Q/K RMSNorm before rotary embeddings and attention."""
        return self.q_norm(query_states), self.k_norm(key_states), value_states

    def _apply_rotary(
        self,
        query_states: Float[Array, "batch_size seq_len num_heads head_dim"],
        key_states: Float[Array, "batch_size seq_len num_kv_heads head_dim"],
        position_ids: Int[Array, "batch_size seq_len"],
        frequencies: tp.Any = None,
    ) -> tuple[
        Float[Array, "batch_size seq_len num_heads head_dim"],
        Float[Array, "batch_size seq_len num_kv_heads head_dim"],
    ]:
        """Apply sliding-layer interleaved RoPE or global-layer ``qk_scale``."""
        if self.rotary is not None:
            query_states, key_states = self.rotary(
                positions=position_ids,
                query=query_states,
                key=key_states,
                frequencies=frequencies,
            )
        if self.qk_scale is not None:
            # Round scale to query dtype before multiplying to match HF reference.
            scale = jnp.asarray(self.qk_scale, dtype=query_states.dtype)
            query_states = query_states * scale
            key_states = key_states * scale
        return query_states, key_states


class ErgoMLP(spx.Module):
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
        """Initialize the leading dense Ergo MLP.

        Args:
            config: Model configuration specifying ``hidden_size`` and
                ``first_dense_intermediate_size``.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.down_proj = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: Array) -> Array:
        """Apply ``down_proj(relu2(up_proj(hidden_states)))``."""
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        up = checkpoint_name(self.up_proj(hidden_states), "mlp_up")
        act = checkpoint_name(self.act_fn(up), "mlp_act")
        down = checkpoint_name(self.down_proj(act), "mlp_down")
        down = apply_logical_sharding(
            down,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(down, "mlp_output")


class ErgoSharedExpert(spx.Module):
    """Shared expert evaluated on every token in Ergo MoE layers.

    Computes ``norm(down_proj(relu2(up_proj(x))))`` where ``norm`` is an
    FP32-stored, FP32-scaled RMSNorm returning in ``x.dtype``.
    """

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the normalized shared expert.

        Args:
            config: Model configuration specifying ``shared_intermediate_size``.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype for ``up_proj`` / ``down_proj``.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            fp32_scale=True,
            output_dtype=None,
            rngs=rngs,
        )

    def forward(self, hidden_states: Array) -> Array:
        """Apply shared expert projection followed by FP32-scaled RMSNorm."""
        up = checkpoint_name(self.up_proj(hidden_states), "shared_mlp_up")
        act = checkpoint_name(self.act_fn(up), "shared_mlp_act")
        down = checkpoint_name(self.down_proj(act), "shared_mlp_down")
        return checkpoint_name(self.norm(down), "shared_mlp_output")


class ErgoExperts(spx.Module):
    """Stacked ungated routed experts with per-expert post-output :class:`ExpertRMSNorm`.

    Both Amazon-FMR Hub checkpoints and upstream ``transformers`` ``ErgoExperts``
    store 3D expert tensors already transposed to ``(num_experts, hidden_size,
    moe_intermediate_size)`` and ``(num_experts, moe_intermediate_size,
    hidden_size)`` (``is_transposed=True``), so ``reform_param`` maps them
    without transposing.
    """

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Ergo stacked routed expert bank.

        Args:
            config: Model configuration with MoE expert dimensions.
            dtype: Activation compute dtype.
            param_dtype: Parameter storage dtype for ``up_proj`` / ``down_proj``.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.up_proj = ColumnParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.hidden_size,
            out_features=config.moe_intermediate_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.num_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.post_expert_norm = ExpertRMSNorm(
            num_experts=config.num_experts,
            dim=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            rngs=rngs,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Map already-transposed 3D HF ``experts.{up_proj,down_proj}`` tensors."""
        return {
            **moe_down_projection_reform_param(
                target_prefix="up_proj",
                source_prefix="up_proj",
                transpose_weight=False,
            ),
            **moe_down_projection_reform_param(
                target_prefix="down_proj",
                source_prefix="down_proj",
                transpose_weight=False,
            ),
        }

    def forward(
        self,
        hidden_states: Array,
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        """Apply ungated per-expert FFN and optional per-expert RMSNorm on grouped tokens."""
        up = checkpoint_name(self.up_proj(hidden_states, group_sizes, sorted_experts), "mlp_up")
        act = checkpoint_name(self.act_fn(up), "mlp_act")
        down = checkpoint_name(self.down_proj(act, group_sizes, sorted_experts), "mlp_down")
        if self.config.moe_expert_output_rms_norm:
            if sorted_experts is None:
                sorted_experts = jnp.repeat(
                    jnp.arange(self.config.num_experts, dtype=jnp.int32),
                    group_sizes,
                    total_repeat_length=down.shape[0],
                )
            down = self.post_expert_norm(down, sorted_experts)
        return checkpoint_name(down, "mlp_output")


class ErgoTopkRouter(spx.Module):
    """Ergo MoE router emitting FP32 router logits plus ``e_score_correction_bias``.

    Uses :class:`ParallelLinear` with ``output_dtype=jnp.float32`` and
    ``input_cast_mode="weight_to_input"`` so the float32 router weight is
    rounded to the branch activation dtype before multiplying with float32
    accumulation, matching HF ``ErgoTopkRouter``.
    """

    def __init__(
        self,
        config: ErgoConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the Ergo MoE router.

        Args:
            config: Model configuration with ``hidden_size`` and ``num_experts``.
            dtype: Activation compute dtype metadata.
            param_dtype: Ignored for router storage (strictly pinned to ``float32``).
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        del param_dtype
        self.config = config
        self.dtype = dtype
        self.precision = precision
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(config.moe_routed_scaling_factor)

        self.linear = ParallelLinear(
            config.hidden_size,
            config.num_experts,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            sharding_layout=common_types.Replicated,
            output_dtype=jnp.float32,
            input_cast_mode="weight_to_input",
            rngs=rngs,
        )
        self.e_score_correction_bias = ArrayParam.bound(
            shape=(config.num_experts,),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )

    def forward(self, hidden_states: Array) -> Float[Array, "tokens num_experts"]:
        """Compute FP32 router logits of shape ``(tokens, num_experts)``."""
        flat = hidden_states.reshape(-1, self.linear.in_features)
        return checkpoint_name(self.linear(flat), "moe_router_logits")


class ErgoMoE(BaseMoeModule):
    """Sparse Mixture-of-Experts block for Amazon Ergo.

    Delegates execution directly to :meth:`BaseMoeModule.moe_call` with:

    1. FP32 router logits via :class:`ErgoTopkRouter`.
    2. Sigmoid top-k selection biased by ``e_score_correction_bias`` with
       unbiased normalized weights scaled by ``moe_routed_scaling_factor`` and
       rounded through the branch dtype (``topk_weights.to(hidden_states.dtype).float()``).
    3. Ungated ``relu2`` routed experts (``gated=False``) with optional
       ``post_expert_norm_weight`` applied before top-k weighted combination.
    4. Normalized ``relu2`` shared expert added to the routed output.
    """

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
        """Initialize an Ergo MoE layer.

        Args:
            config: Model configuration with MoE hyperparameters.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Activation compute dtype (branch dtype).
            param_dtype: Parameter storage dtype for expert projections.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            n_routed_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=getattr(config, "router_aux_loss_coef", None),
            rzl_coef=getattr(config, "router_z_loss_coef", None),
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.experts = ErgoExperts(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.gate = ErgoTopkRouter(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.shared_experts = ErgoSharedExpert(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.moe_hooks = self.moe_hooks.replace(normalize_gate_logits=lambda x: x)

    @staticmethod
    def _select_hook(
        config: ErgoConfig,
        e_score_correction_bias: Array,
        branch_dtype: jnp.dtype,
    ) -> tp.Callable[[Array, Array | None, int], tuple[Array, Array]]:
        """Build the Ergo sigmoid top-k selection hook matching HF weight rounding."""
        base_select = functools.partial(
            moe_group_topk_select,
            n_routed_experts=config.num_experts,
            score_fn="sigmoid",
            e_score_correction_bias=e_score_correction_bias,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=config.moe_routed_scaling_factor,
            norm_eps=1e-20,
        )

        def _select(gate_logits: Array, pre_bias_logits: Array | None, k: int) -> tuple[Array, Array]:
            weights, indices = base_select(gate_logits, pre_bias_logits, k)
            # Match HF ErgoTopkRouter: round combine weights through branch dtype then upcast to fp32.
            return weights.astype(branch_dtype).astype(jnp.float32), indices

        return _select

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Run routed experts (with optional per-expert post-norm) plus shared expert.

        Args:
            hidden_states: Branch-dtype hidden states ``(batch, seq_len, hidden_size)``.

        Returns:
            Tuple ``(output, router_logits)`` where ``output`` has shape
            ``(batch, seq_len, hidden_size)`` and ``router_logits`` has shape
            ``(batch * seq_len, num_experts)`` in ``float32``.
        """
        select_hook = self._select_hook(
            self.config,
            self.gate.e_score_correction_bias.value,
            hidden_states.dtype,
        )
        hooks = self.moe_hooks.replace(select_hook=select_hook)
        post_expert_norm_weight = (
            self.experts.post_expert_norm.weight.value if self.config.moe_expert_output_rms_norm else None
        )
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            wi_kernel=self.experts.up_proj.kernel_view(),
            wu_kernel=None,
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            gated=False,
            hooks=hooks,
            layer_idx=self.layer_idx,
            shared_expert=self.shared_experts,
            post_expert_norm_weight=post_expert_norm_weight,
            post_expert_norm_eps=self.config.rms_norm_eps,
        )
        out = apply_logical_sharding(
            out,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class ErgoDecoderLayer(spx.Module):
    """Single decoder layer for Amazon Ergo with FP32 residual stream and dual orthogonal gates.

    Maintains the residual stream in ``float32`` while casting pre-normalized
    attention and MLP/MoE branch inputs to ``self.dtype`` (branch compute dtype),
    then upcasting branch outputs back to ``float32`` for post-normalization and
    :class:`OrthogonalResidualGate` mixing.
    """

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
        """Initialize an Ergo decoder layer.

        Args:
            config: Model configuration.
            layer_idx: Zero-based layer index in the decoder stack.
            dtype: Branch activation compute dtype.
            param_dtype: Branch projection parameter storage dtype.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        self.config = config
        self.layer_idx = int(layer_idx)
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.is_moe = config.is_moe_layer(self.layer_idx)

        self.self_attn = ErgoAttention(
            config=config,
            layer_idx=self.layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        if self.is_moe:
            self.mlp: ErgoMLP | ErgoMoE = ErgoMoE(
                config=config,
                layer_idx=self.layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        else:
            self.mlp = ErgoMLP(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

        norm_kwargs = dict(
            eps=config.rms_norm_eps,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            fp32_scale=True,
            output_dtype=None,
            rngs=rngs,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, **norm_kwargs)
        self.attention_residual_gate = OrthogonalResidualGate(
            config.hidden_size,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
        self.feedforward_residual_gate = OrthogonalResidualGate(
            config.hidden_size,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            rngs=rngs,
        )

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
        """Execute attention + MLP/MoE sub-blocks with FP32 residual gating.

        Args:
            hidden_states: Residual stream ``(batch, seq_len, hidden_size)`` in ``float32``.
            mask_info: Attention mask and packing container.
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode (train/prefill/decode).
            cache_view: Per-layer KV cache view.
            cache_metadata: Runtime KV cache / eSurge metadata.
            output_attentions: Whether to return attention weights.
            output_router_logits: Whether to return MoE router logits.
            frequencies: Optional precomputed sliding-attention ``(cos, sin)`` tuple.

        Returns:
            :class:`DecoderLayerOutput` carrying float32 ``hidden_states``,
            updated ``cache_view``, and optional ``attention_weight`` / ``router_logits``.
        """
        branch_dtype = self.dtype

        residual = hidden_states
        attn_in = self.input_layernorm(hidden_states).astype(branch_dtype)
        attn_out = self.self_attn(
            attn_in,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            frequencies=frequencies if self.self_attn.is_sliding else None,
        )
        attn_hidden = self.post_attention_layernorm(attn_out.attention_output.astype(jnp.float32))
        hidden_states = self.attention_residual_gate(attn_hidden, residual)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        residual = hidden_states
        ffn_in = self.pre_feedforward_layernorm(hidden_states).astype(branch_dtype)
        router_logits = None
        if self.is_moe:
            moe = tp.cast(ErgoMoE, self.mlp)
            ffn_out, moe_router_logits = moe(ffn_in)
            if output_router_logits:
                router_logits = moe_router_logits
        else:
            dense_mlp = tp.cast(ErgoMLP, self.mlp)
            if self.config.use_scan_mlp:
                ffn_out = blockwise_ffn(dense_mlp, ffn_in, self.config.scan_mlp_chunk_size)
            else:
                ffn_out = dense_mlp(ffn_in)
        ffn_hidden = self.post_feedforward_layernorm(ffn_out.astype(jnp.float32))
        hidden_states = self.feedforward_residual_gate(ffn_hidden, residual)
        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        return DecoderLayerOutput(
            hidden_states=hidden_states,
            attention_weight=attn_out.attention_weight if output_attentions else None,
            router_logits=router_logits,
            cache_view=attn_out.cache_view,
        )


class _ErgoHubReformMixin:
    """Attach Amazon-FMR Hub pre-transposed weight rules on top of submodule ``reform_param``.

    Amazon-FMR Hub checkpoints store ``gate_kernel``, ``shared_up_proj``, and
    ``shared_down_proj`` already transposed to ``(in_features, out_features)``,
    while ``transformers`` native checkpoints store them as ``(out, in)``.
    Because ``shared_intermediate_size == hidden_size`` (8192 x 8192) on the
    released 1.1T model, orientation cannot be inferred from shape alone.
    Attaching fully-qualified ``sources``/``fuser``/``inverse_fuser`` rules here
    allows both Hub and ``transformers`` checkpoints to load unambiguously and
    export back to canonical ``transformers`` names.
    """

    def _get_reform_param(self) -> dict[str, tp.Any]:
        """Collect submodule ``reform_param`` rules plus Ergo Hub transpose rules."""
        from easydel.utils import traversals
        from easydel.utils.parameters_transformation import StateDictConverter

        reform_param = super()._get_reform_param()  # type: ignore[misc]
        for path, _module in traversals.iter_module_search(self, ErgoMoE):
            prefix = ".".join(map(str, path))
            gate_target = f"{prefix}.gate.linear.weight" if prefix else "gate.linear.weight"
            gate_source = f"{prefix}.gate.linear.gate_kernel" if prefix else "gate.linear.gate_kernel"
            reform_param[f"{gate_target}$"] = _make_hub_pretransposed_rule(
                full_target=gate_target,
                full_source=gate_source,
                log_label="Ergo Hub gate_kernel",
            )

            sh_up_target = f"{prefix}.shared_experts.up_proj.weight" if prefix else "shared_experts.up_proj.weight"
            sh_up_source = (
                f"{prefix}.shared_experts.up_proj.shared_up_proj" if prefix else "shared_experts.up_proj.shared_up_proj"
            )
            reform_param[f"{sh_up_target}$"] = _make_hub_pretransposed_rule(
                full_target=sh_up_target,
                full_source=sh_up_source,
                log_label="Ergo Hub shared_up_proj",
            )

            sh_down_target = f"{prefix}.shared_experts.down_proj.weight" if prefix else "shared_experts.down_proj.weight"
            sh_down_source = (
                f"{prefix}.shared_experts.down_proj.shared_down_proj"
                if prefix
                else "shared_experts.down_proj.shared_down_proj"
            )
            reform_param[f"{sh_down_target}$"] = _make_hub_pretransposed_rule(
                full_target=sh_down_target,
                full_source=sh_down_source,
                log_label="Ergo Hub shared_down_proj",
            )

        StateDictConverter.validate_reform_param_schema(reform_param)
        return reform_param


@register_module(TaskType.BASE_MODULE, config=ErgoConfig, model_type="ergo")
class ErgoModel(_ErgoHubReformMixin, EasyDeLBaseModule):
    """Amazon Ergo decoder backbone (registered as ``TaskType.BASE_MODULE``).

    Composes FP32 token embeddings, a hybrid sliding-RoPE / global-NoPE stack of
    :class:`ErgoDecoderLayer` blocks (leading dense MLP + sparse MoE), and a
    final FP32-scaled RMSNorm.
    """

    checkpoint_key_rules: ClassVar[KeyRuleSet] = ERGO_BASE_KEY_RULES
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
        """Initialize the Ergo decoder backbone.

        Args:
            config: Ergo model configuration.
            dtype: Activation compute dtype for attention and FFN branches.
            param_dtype: Parameter storage dtype for non-FP32-pinned branch weights.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                num_embeddings=config.vocab_size,
                features=config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                rngs=rngs,
            )

        remat_layer = auto_remat(
            ErgoDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(
                    remat_layer(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )

        with self.assign_layer_stage(config.num_hidden_layers - 1, total_layers=config.num_hidden_layers):
            self.norm = RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                fp32_scale=True,
                output_dtype=None,
                rngs=rngs,
            )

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
        """Forward pass through the Ergo decoder trunk.

        Args:
            input_ids: Token IDs ``(batch, seq_len)``. Mutually exclusive with
                ``inputs_embeds``.
            inputs_embeds: Pre-computed embeddings ``(batch, seq_len, hidden_size)``.
            attention_mask: Token validity mask ``(batch, seq_len)``.
            mask_info: Pre-built :class:`MaskInfo` (overrides ``attention_mask``).
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode; inferred automatically when ``None``.
            past_key_values: KV cache threaded across decoder layers.
            cache_metadata: Runtime cache or eSurge metadata.
            output_attentions: Whether to return per-layer attention weights.
            output_hidden_states: Whether to return FP32 hidden states before each
                layer and after final ``norm``.
            output_router_logits: Whether to return MoE router logits from sparse layers.

        Returns:
            :class:`MoeModelOutput` with float32 ``last_hidden_state``, optional
            ``hidden_states`` / ``attentions`` / ``router_logits``, and updated
            ``past_key_values``.

        Raises:
            ValueError: If neither or both of ``input_ids`` and ``inputs_embeds`` are given.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )

        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")

        sequence_length = inputs_embeds.shape[1]
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids

        if mode is None:
            if sequence_length == 1 and past_key_values is not None:
                mode = common_types.MODE_DECODE
            elif past_key_values is not None:
                mode = common_types.MODE_PREFILL
            else:
                mode = common_types.MODE_TRAIN

        if past_key_values is None:
            past_key_values = TransformerCache.init_empty(len(self.layers))

        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        sliding_frequencies = self.rotary_emb.compute_cos_sin(position_ids) if self.rotary_emb is not None else None

        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views
        has_heterogeneous_layers = len(set(self.config.layer_types)) > 1 or len(set(self.config.mlp_layer_types)) > 1
        residual_dtype_changes = hidden_states.dtype != jnp.float32

        trace_layers = self._layer_scan_trace(
            has_heterogeneous_layers,
            output_hidden_states=bool(output_hidden_states),
            output_attentions=bool(output_attentions),
            cache_views=views,
            extra=needs_trace_cache or bool(output_router_logits) or residual_dtype_changes,
        )
        cache_views = views if trace_layers else None

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        def _layer_loop(block, carry):
            hidden_states, cv, all_hidden_states, all_attentions, all_router_logits, idx = carry
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            with self._layer_stage_context(idx, layers=self.layers):
                layer_outputs = block(
                    hidden_states=hidden_states,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=self._layer_cache_view_at(cv, idx, enabled=trace_layers, cache=past_key_values),
                    cache_metadata=cache_metadata,
                    output_attentions=bool(output_attentions),
                    output_router_logits=bool(output_router_logits),
                    frequencies=sliding_frequencies,
                )

            hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)

            if output_attentions and layer_outputs.attention_weight is not None:
                all_attentions += (layer_outputs.attention_weight,)

            cv = self._layer_cache_view_update(
                cv,
                idx,
                layer_outputs.cache_view,
                enabled=trace_layers,
                cache=past_key_values,
            )

            if output_router_logits and layer_outputs.router_logits is not None:
                all_router_logits += (layer_outputs.router_logits,)

            return hidden_states, cv, all_hidden_states, all_attentions, all_router_logits, idx + 1

        hidden_states, _, all_hidden_states, all_attentions, all_router_logits, _ = self.layers.scan(
            _layer_loop,
            (hidden_states, cache_views, all_hidden_states, all_attentions, all_router_logits, 0),
            trace=trace_layers,
            **self._layer_scan_kwargs("text"),
        )

        hidden_states = checkpoint_name(self.norm(hidden_states), "model_output")
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
        )

    def get_encoder(self):
        """Raise :class:`NotImplementedError` (Ergo is decoder-only)."""
        raise NotImplementedError("Ergo is a decoder-only model and does not have an encoder.")

    def get_decoder(self):
        """Return the decoder trunk."""
        return self

    def get_lm_head(self):
        """Raise :class:`NotImplementedError` (base backbone has no LM head)."""
        raise NotImplementedError("ErgoModel does not have a language model head.")

    def get_embedding(self):
        """Return the token embedding module."""
        return self.embed_tokens


@register_module(TaskType.CAUSAL_LM, config=ErgoConfig, model_type="ergo")
class ErgoForCausalLM(_ErgoHubReformMixin, BaseCausalLMModule[ErgoModel, ErgoConfig]):  # type: ignore
    """Amazon Ergo causal language model (registered as ``TaskType.CAUSAL_LM``).

    Wraps :class:`ErgoModel` with an unbiased :class:`ColumnParallelLinear` LM
    head configured with ``output_dtype=jnp.float32`` and
    ``input_cast_mode="to_weight"``, and supports both Amazon-FMR Hub checkpoints
    (``tok_embeddings``/``layers.*``/``output``) and upstream ``transformers``
    ``ErgoForCausalLM`` checkpoints via :data:`ERGO_CAUSAL_LM_KEY_RULES` and
    :class:`_ErgoHubReformMixin`.
    """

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
        """Initialize the Ergo causal LM.

        Args:
            config: Ergo model configuration.
            dtype: Activation compute dtype for decoder branches.
            param_dtype: Parameter storage dtype for non-FP32-pinned weights.
            precision: JAX matmul precision hint.
            rngs: Random number generator state.
        """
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
        """Forward pass for causal language modeling with MoE diagnostics.

        Args:
            input_ids: Token IDs ``(batch, seq_len)``.
            inputs_embeds: Pre-computed embeddings ``(batch, seq_len, hidden_size)``.
            attention_mask: Token validity mask ``(batch, seq_len)``.
            mask_info: Pre-built :class:`MaskInfo`.
            position_ids: Token positions ``(batch, seq_len)``.
            mode: EasyDeL runtime mode.
            past_key_values: KV cache.
            cache_metadata: Runtime cache or eSurge metadata.
            apply_lm_head: Whether to project hidden states to float32 vocabulary logits.
            output_attentions: Whether to return per-layer attention weights.
            output_hidden_states: Whether to return per-layer FP32 hidden states.
            output_router_logits: Whether to return per-layer FP32 MoE router logits.

        Returns:
            :class:`MoeCausalLMOutput` with float32 ``logits`` (when ``apply_lm_head``
            is ``True``), hidden states, cache, and optional router diagnostics.
        """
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
