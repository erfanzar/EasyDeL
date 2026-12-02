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

Building blocks:
- :class:`ErgoRotaryEmbedding` — dynamic interleaved (GPT-J) RoPE in float32
  (with float64 angle precision when ``jax_enable_x64`` is active) for sliding
  attention layers, avoiding materializing a 1M-position HBM frequency table.
- :class:`ErgoLinearWithFP32Output` / :class:`ErgoLMHead` — branch-dtype rounded
  linear projections with float32 accumulation for MoE router and vocabulary logits.
- :class:`ErgoAttention` — :class:`UnifiedAttention` subclass with pre-fused
  QKV (``source_is_fused=True``), per-head FP32-scaled Q/K RMSNorm, interleaved
  RoPE on sliding-window layers, and global NoPE attention with optional
  ``global_attention_scale`` on every ``global_attention_every_n_layers``-th layer.
- :class:`ErgoMLP` — ungated two-layer squared-ReLU MLP for dense leading layers.
- :class:`ErgoSharedExpert` — ungated squared-ReLU shared expert followed by an
  FP32-scaled RMSNorm.
- :class:`ErgoExpertNorm` — per-expert FP32 RMSNorm applied to each routed
  expert's output prior to weighted combination.
- :class:`ErgoExperts` — stacked ungated routed expert bank with non-transposing
  3D checkpoint ``reform_param`` rules matching Ergo's ``[E, in, out]`` layout.
- :class:`ErgoTopkRouter` — FP32 router projection with DeepSeek-style
  ``e_score_correction_bias``.
- :class:`ErgoMoE` — :class:`BaseMoeModule` implementing sigmoid top-k routing,
  distributed ``shard_map`` grouped-matmul experts with per-expert
  ``post_expert_norm`` before weighted combination, and the normalized shared expert.
- :class:`ErgoResidualGate` — learned per-channel variance-preserving orthogonal
  residual gate keeping the residual stream in float32.
- :class:`ErgoDecoderLayer` — four-norm, dual-residual-gate transformer decoder
  layer maintaining a float32 residual stream with branch-dtype compute.
- :class:`ErgoModel` — base decoder trunk (``TaskType.BASE_MODULE``).
- :class:`ErgoForCausalLM` — causal LM head (``TaskType.CAUSAL_LM``).
"""

from __future__ import annotations

import functools
import typing as tp
from typing import ClassVar

import jax
import jax.numpy as jnp
import spectrax as spx
from ejkernel.modules import GroupedMatmulConfig, grouped_matmul  # pyright: ignore[reportMissingTypeStubs]
from jax import lax, shard_map
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import AxisType, PartitionSpec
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
from easydel.infra.sharding import (
    TensorLayout,
    moe_fsdp_shard_expert_weights_enabled,
    sharding_for_layout,
)
from easydel.infra.utils import ACT2FN, ArrayParam, auto_remat, blockwise_ffn
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    ParallelLinear,
    RMSNorm,
    RowParallelLinear,
    RowParallelMoELinear,
    dense_qkv_layout,
    moe_down_projection_reform_param,
)
from easydel.layers.attention import MaskInfo, UnifiedAttention
from easydel.layers.moe import moe_group_topk_select
from easydel.layers.moe._communication_utils import (
    local_permute,
    permute,
    replicated_expert_combine,
    replicated_expert_psum_unpermute,
    unpermute,
)
from easydel.layers.rotary._compute_fns import (
    compute_basic_inv_frequencies,
    compute_labeled_inv_frequencies,
    compute_llama3_inv_frequencies,
)
from easydel.modules._base import BaseCausalLMModule
from easydel.utils.checkpoint_keys import KEEP, KeyRuleSet, Map, Rewrite
from easydel.utils.inference_mode import is_inference_mode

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


def _compute_ergo_inv_freq(
    rope_params: dict[str, tp.Any],
    *,
    head_dim: int,
    max_position_embeddings: int,
) -> tuple[tuple[float, ...], float]:
    """Compute host-precision inverse frequencies and attention scaling for Ergo RoPE.

    Args:
        rope_params: Sliding-attention RoPE dictionary with ``rope_theta`` and
            optional ``rope_type`` scaling parameters.
        head_dim: Attention head dimension.
        max_position_embeddings: Configured maximum sequence length.

    Returns:
        Tuple ``(inv_freq_tuple, attention_scaling)`` computed in Python float64
        host precision for default/linear RoPE or via EasyDeL's scaling helpers.
    """
    rope_type = str(rope_params.get("rope_type", rope_params.get("type", "default")) or "default").lower()
    base = float(rope_params.get("rope_theta", ErgoConfig.default_theta))
    if rope_type == "default":
        inv_freq = tuple(base ** (-plane / head_dim) for plane in range(0, head_dim, 2))
        return inv_freq, 1.0
    if rope_type == "linear":
        factor = float(rope_params.get("factor", 1.0))
        inv_freq = tuple((base ** (-plane / head_dim)) / factor for plane in range(0, head_dim, 2))
        return inv_freq, 1.0
    if rope_type == "yarn":
        inv_arr, attn_scale = compute_labeled_inv_frequencies(rope_params, head_dim, max_position_embeddings)
        return tuple(float(v) for v in inv_arr.tolist()), float(attn_scale)
    if rope_type == "llama3":
        inv_arr = compute_llama3_inv_frequencies(
            base=base,
            rotary_dim=head_dim,
            low_freq_factor=float(rope_params.get("low_freq_factor", 1.0)),
            high_freq_factor=float(rope_params.get("high_freq_factor", 4.0)),
            original_max_position_embeddings=int(
                rope_params.get("original_max_position_embeddings", max_position_embeddings)
            ),
            scaling_factor=float(rope_params.get("factor", 8.0)),
        )
        return tuple(float(v) for v in inv_arr.tolist()), 1.0
    inv_arr = compute_basic_inv_frequencies(base, head_dim)
    return tuple(float(v) for v in inv_arr.tolist()), 1.0


def _apply_ergo_interleaved_rope(
    query_states: Float[Array, "batch seq_len num_heads head_dim"],
    key_states: Float[Array, "batch seq_len num_kv_heads head_dim"],
    cos: Float[Array, "batch seq_len half_dim"],
    sin: Float[Array, "batch seq_len half_dim"],
) -> tuple[
    Float[Array, "batch seq_len num_heads head_dim"],
    Float[Array, "batch seq_len num_kv_heads head_dim"],
]:
    """Apply Ergo's GPT-J interleaved RoPE in float32, preserving input dtypes.

    Matches HuggingFace ``modeling_ergo.apply_rotary_pos_emb`` with adjacent
    even/odd channel pairing ``(x_{2k}, x_{2k+1})`` rotated in ``float32`` before
    casting back to ``query_states.dtype`` / ``key_states.dtype``.

    Args:
        query_states: Query tensor ``(batch, seq_len, num_heads, head_dim)``.
        key_states: Key tensor ``(batch, seq_len, num_kv_heads, head_dim)``.
        cos: Half-width cosines ``(batch, seq_len, head_dim // 2)``.
        sin: Half-width sines ``(batch, seq_len, head_dim // 2)``.

    Returns:
        Tuple ``(rotated_query, rotated_key)`` with original shapes and dtypes.
    """
    q_dtype = query_states.dtype
    k_dtype = key_states.dtype
    cos_f32 = cos[:, :, None, :].astype(jnp.float32)
    sin_f32 = sin[:, :, None, :].astype(jnp.float32)

    def _rotate(x: Array) -> Array:
        x_f32 = x.astype(jnp.float32)
        x1 = x_f32[..., ::2]
        x2 = x_f32[..., 1::2]
        o1 = x1 * cos_f32 - x2 * sin_f32
        o2 = x2 * cos_f32 + x1 * sin_f32
        return jnp.stack((o1, o2), axis=-1).reshape(x.shape)

    return _rotate(query_states).astype(q_dtype), _rotate(key_states).astype(k_dtype)


class ErgoRotaryEmbedding(spx.Module):
    """Dynamic interleaved RoPE module for Ergo ``"sliding_attention"`` layers.

    Computes ``(cos, sin)`` on-the-fly from ``position_ids`` and a static
    ``head_dim // 2`` inverse-frequency tuple instead of materializing a
    ``[max_position_embeddings, head_dim]`` cache (which would be 512 MiB+ at
    Ergo's 1M-token context length). Angle multiplication runs in ``float64``
    whenever ``jax_enable_x64`` is enabled and ``float32`` otherwise.
    """

    def __init__(self, config: ErgoConfig):
        """Initialize dynamic Ergo rotary frequencies from ``config``.

        Args:
            config: Ergo configuration carrying ``rope_parameters``, ``head_dim``,
                and ``max_position_embeddings``.
        """
        self.head_dim = int(config.head_dim)
        rope_params = (config.rope_parameters or {}).get("sliding_attention")
        if rope_params is None:
            rope_params = {"rope_type": "default", "rope_theta": float(config.rope_theta)}
        self.inv_freq_values, self.attention_scaling = _compute_ergo_inv_freq(
            rope_params,
            head_dim=self.head_dim,
            max_position_embeddings=int(config.max_position_embeddings),
        )

    def compute_cos_sin(self, position_ids: Int[Array, "... seq_len"]) -> tuple[Array, Array]:
        """Compute half-width float32 ``(cos, sin)`` tables for ``position_ids``.

        Args:
            position_ids: Token positions ``(seq_len,)`` or ``(batch, seq_len)``.

        Returns:
            Tuple ``(cos, sin)`` of float32 arrays with shape
            ``(batch, seq_len, head_dim // 2)``.
        """
        if position_ids.ndim == 1:
            position_ids = position_ids[None, :]
        angle_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        inv_freq = jnp.asarray(self.inv_freq_values, dtype=angle_dtype)
        freqs = position_ids[..., None].astype(angle_dtype) * inv_freq
        cos = (jnp.cos(freqs) * self.attention_scaling).astype(jnp.float32)
        sin = (jnp.sin(freqs) * self.attention_scaling).astype(jnp.float32)
        return cos, sin

    def forward(
        self,
        positions: Int[Array, "... seq_len"],
        query: Float[Array, "batch seq_len num_heads head_dim"],
        key: Float[Array, "batch seq_len num_kv_heads head_dim"],
        frequencies: tuple[Array, Array] | None = None,
    ) -> tuple[
        Float[Array, "batch seq_len num_heads head_dim"],
        Float[Array, "batch seq_len num_kv_heads head_dim"],
    ]:
        """Rotate ``query`` and ``key`` with interleaved RoPE at ``positions``.

        Args:
            positions: Token positions ``(batch, seq_len)`` or ``(seq_len,)``.
            query: Query tensor ``(batch, seq_len, num_heads, head_dim)``.
            key: Key tensor ``(batch, seq_len, num_kv_heads, head_dim)``.
            frequencies: Optional precomputed ``(cos, sin)`` tuple from
                :meth:`compute_cos_sin`.

        Returns:
            Rotated ``(query, key)`` preserving input shapes and dtypes.
        """
        if isinstance(frequencies, tuple) and len(frequencies) == 2:
            cos, sin = frequencies
        else:
            cos, sin = self.compute_cos_sin(positions)
        return _apply_ergo_interleaved_rope(query, key, cos, sin)


class ErgoLinearWithFP32Output(ParallelLinear):
    """Unbiased linear projection rounding operands to branch dtype with float32 output.

    Mirrors HuggingFace ``ErgoLinearWithFP32Output``:

    - When ``cast_input_to_weight_dtype=True`` (used by ``lm_head``), rounds
      float32 hidden states to ``self.weight.dtype`` before multiplying with
      float32 accumulation.
    - When ``cast_input_to_weight_dtype=False`` (used by ``ErgoTopkRouter``),
      rounds the float32 router weight to ``inputs.dtype`` (branch dtype) before
      multiplying with float32 accumulation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        cast_input_to_weight_dtype: bool = False,
        use_bias: bool = False,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        precision: jax.lax.PrecisionLike = None,
        kernel_init: jax.nn.initializers.Initializer = jax.nn.initializers.normal(0.02),
        sharding_layout: TensorLayout | tp.Any | None = None,
        bias_sharding_layout: TensorLayout | tp.Any | None = None,
        rngs: spx.Rngs,
    ):
        """Initialize an FP32-accumulating linear projection.

        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            cast_input_to_weight_dtype: If ``True``, cast inputs to ``weight.dtype``
                before the matmul; otherwise cast weight to ``inputs.dtype``.
            use_bias: Whether to allocate a bias term (``False`` in Ergo).
            dtype: Declared compute dtype metadata.
            param_dtype: Parameter storage dtype.
            precision: JAX matmul precision hint.
            kernel_init: Weight initializer.
            sharding_layout: Optional explicit parameter sharding layout.
            bias_sharding_layout: Optional explicit bias sharding layout.
            rngs: Random number generator state.
        """
        super().__init__(
            in_features,
            out_features,
            use_bias=use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            sharding_layout=sharding_layout,
            bias_sharding_layout=bias_sharding_layout,
            rngs=rngs,
        )
        self.cast_input_to_weight_dtype = bool(cast_input_to_weight_dtype)

    def forward(self, inputs: Array, w: Array | None = None) -> Array:
        """Compute branch-dtype rounded matmul accumulated into ``float32``.

        Args:
            inputs: Input activations ``(..., in_features)``.
            w: Optional weight override (e.g. tied embeddings).

        Returns:
            Float32 output tensor ``(..., out_features)``.
        """
        kernel = self.weight.value if w is None else w
        if kernel is None:
            raise ValueError("ErgoLinearWithFP32Output kernel is missing.")

        x = inputs.astype(kernel.dtype) if self.cast_input_to_weight_dtype else inputs
        k = kernel.astype(x.dtype)

        # On TPU, float32 einsum with precision=None lowers to bf16 MXU passes;
        # promote precision to HIGHEST when operands are already float32 while
        # keeping fast single-pass bf16-multiply / fp32-accumulate for bf16.
        eff_precision = (
            jax.lax.Precision.HIGHEST
            if (jnp.dtype(x.dtype) == jnp.float32 and self.precision is None)
            else self.precision
        )
        quant_rule = spx.quantization.rule_for(self, "dot_general")
        if self.distributed_matmul is not None:
            if quant_rule is not None:
                k = spx.quantization.fake_quant(k, rule=quant_rule, contracting_axes=(0,), is_weight=True)
                x = spx.quantization.fake_quant(x, rule=quant_rule, contracting_axes=(x.ndim - 1,), is_weight=False)
            y = self.distributed_matmul(x, k).astype(jnp.float32)
        elif quant_rule is not None:
            y = spx.quantization.qdot_general(
                x,
                k,
                (((x.ndim - 1,), (0,)), ((), ())),
                rule=quant_rule,
                rhs_is_weight=True,
                preferred_element_type=jnp.float32,
            )
        else:
            y = jnp.einsum(
                "...i,io->...o",
                x,
                k,
                precision=eff_precision,
                preferred_element_type=jnp.float32,
            )

        if self.use_bias and self.bias is not None:
            y = y + self.bias.value.astype(jnp.float32)
        return y.astype(jnp.float32)


class ErgoLMHead(ErgoLinearWithFP32Output, ColumnParallelLinear):
    """Column-parallel LM head for Ergo returning ``float32`` vocabulary logits.

    Inherits vocab-axis TP sharding (``_direction = "column"``) and quantization
    support from :class:`ColumnParallelLinear`, while rounding float32 hidden
    states to ``lm_head.weight.dtype`` and accumulating vocabulary logits in
    ``float32`` via :class:`ErgoLinearWithFP32Output`.
    """

    _direction: tp.Literal["row", "column"] | None = "column"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = False,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        kernel_init: jax.nn.initializers.Initializer = jax.nn.initializers.normal(0.02),
        sharding_layout: TensorLayout | tp.Any | None = None,
        bias_sharding_layout: TensorLayout | tp.Any | None = None,
        rngs: spx.Rngs,
    ):
        """Initialize the column-parallel FP32-output Ergo LM head."""
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            cast_input_to_weight_dtype=True,
            use_bias=use_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=kernel_init,
            sharding_layout=sharding_layout,
            bias_sharding_layout=bias_sharding_layout,
            rngs=rngs,
        )


class ErgoAttention(UnifiedAttention):
    """Hybrid sliding-RoPE / global-NoPE GQA attention for Amazon Ergo.

    - Stores a single pre-fused ``qkv_proj`` with TP-interleaved
      ``dense_qkv_layout(..., source_is_fused=True)`` so both Amazon-FMR Hub
      (``wqkv.weight``) and ``transformers`` (``qkv_proj.weight``) checkpoints
      load and export cleanly under arbitrary TP sizes.
    - Applies per-head FP32-scaled RMSNorm (``q_norm``, ``k_norm``) after
      splitting Q/K/V and reshaping into heads.
    - Sliding layers apply interleaved RoPE via :class:`ErgoRotaryEmbedding` and
      causal sliding-window masking (``sliding_window``).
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
        """Return :class:`ErgoRotaryEmbedding` for sliding layers and ``None`` for NoPE global layers."""
        del dtype
        if not self.is_sliding:
            return None
        return ErgoRotaryEmbedding(config=config)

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


class ErgoExpertNorm(spx.Module):
    """Per-expert FP32 RMSNorm applied to routed expert outputs before weighted sum.

    Stores ``weight`` of shape ``(num_experts, hidden_size)`` in ``float32``,
    partitioned along the expert axis to match :class:`ParallelMoELinear`.
    Declares a non-transposing ``reform_param`` split rule so 2D checkpoint
    import/export preserves ``(num_experts, hidden_size)`` orientation.
    """

    def __init__(
        self,
        config: ErgoConfig,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize the per-expert RMSNorm bank.

        Args:
            config: Model configuration carrying ``num_experts``, ``hidden_size``,
                ``rms_norm_eps``, and expert sharding flags.
            rngs: Random number generator state.
        """
        self.num_experts = int(config.num_experts)
        self.hidden_size = int(config.hidden_size)
        self.eps = float(config.rms_norm_eps)

        if config.use_expert_tensor_mode:
            weight_layout = TensorLayout((common_types.TP, None))
        else:
            expert_entry = (
                (common_types.EP, common_types.FSDP) if moe_fsdp_shard_expert_weights_enabled() else common_types.EP
            )
            weight_layout = TensorLayout((expert_entry, None))

        self.weight = ArrayParam.bound(
            shape=(self.num_experts, self.hidden_size),
            dtype=jnp.float32,
            init_method="ones",
            key=rngs.parameters,
            sharding=sharding_for_layout(weight_layout),
        )

    @property
    def reform_param(self) -> dict[str, dict[str, tp.Any]]:
        """Preserve 2D ``(num_experts, hidden_size)`` layout on HF import/export."""

        def _identity(tensor: tp.Any) -> tp.Any:
            return tensor

        return {
            "weight$": {
                "splits": [{"name": "weight", "spliter": _identity}],
                "inverse_spliter": _identity,
            }
        }

    def forward(self, hidden_states: Array, expert_ids: Array) -> Array:
        """Apply per-expert RMSNorm in float32, returning ``hidden_states.dtype``.

        Args:
            hidden_states: Per-route expert outputs ``(..., hidden_size)``.
            expert_ids: Integer expert IDs matching leading axes of ``hidden_states``.

        Returns:
            Normalized tensor with the same shape and dtype as ``hidden_states``.
        """
        input_dtype = hidden_states.dtype
        hs_f32 = hidden_states.astype(jnp.float32)
        variance = jnp.mean(jnp.square(hs_f32), axis=-1, keepdims=True)
        normed = hs_f32 * lax.rsqrt(variance + self.eps)
        safe_ids = jnp.clip(expert_ids, 0, self.weight.value.shape[0] - 1)
        scale = self.weight.value[safe_ids].astype(jnp.float32)
        return (normed * scale).astype(input_dtype)


class ErgoExperts(spx.Module):
    """Stacked ungated routed experts with per-expert post-output RMSNorm.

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
        self.post_expert_norm = ErgoExpertNorm(config=config, rngs=rngs)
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

    Uses :class:`ErgoLinearWithFP32Output` (``cast_input_to_weight_dtype=False``)
    so the float32 router weight is rounded to the branch activation dtype before
    multiplying with float32 accumulation, matching HF ``ErgoTopkRouter``.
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

        self.linear = ErgoLinearWithFP32Output(
            config.hidden_size,
            config.num_experts,
            cast_input_to_weight_dtype=False,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            sharding_layout=common_types.Replicated,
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

    Executes:
    1. FP32 router logits via :class:`ErgoTopkRouter`.
    2. Sigmoid top-k selection biased by ``e_score_correction_bias`` with unbiased
       normalized weights scaled by ``moe_routed_scaling_factor`` and rounded
       through the branch dtype (``topk_weights.to(hidden_states.dtype).float()``).
    3. Distributed ``shard_map`` grouped-matmul ungated ``relu2`` experts with
       per-expert ``post_expert_norm`` applied BEFORE the float32 weighted sum
       across the ``k`` active routes.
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

    def _routed_forward_with_post_norm(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
    ) -> tuple[Float[Array, "batch seq_len hidden_dim"], Float[Array, "tokens num_experts"]]:
        """Execute distributed grouped-matmul routed experts with per-expert post-output RMSNorm."""
        hidden_states = hidden_states.astype(self.dtype)
        batch_size, _seq_len, _hidden_size = hidden_states.shape

        router_logits = self.gate(hidden_states)

        up_w = self.experts.up_proj.kernel_view()
        down_w = self.experts.down_proj.kernel_view()
        if isinstance(up_w, tuple) or isinstance(down_w, tuple):
            raise NotImplementedError(
                "Quantized tuple expert kernels are not yet supported on ErgoMoE's post_expert_norm path."
            )
        norm_w = self.experts.post_expert_norm.weight.value
        bias = self.gate.e_score_correction_bias.value

        with self._active_auto_expert_mesh(hidden_states):
            expert_mesh = self._build_active_expert_mesh(
                axis_types=(AxisType.Auto, AxisType.Auto, AxisType.Auto),
                arr=hidden_states,
            )
            (
                dp_axis_name,
                _,
                expert_axis_name,
                tensor_axis_name,
                _,
                _,
                _,
                ep_size,
                tp_size,
                _,
            ) = self._get_sharding_status()

            expert_mesh_sizes = dict(expert_mesh.jax_mesh.shape)
            if not self.config.use_expert_tensor_mode:
                expert_axis_name = self._expert_axis_group(expert_mesh)
            if isinstance(expert_axis_name, tuple):
                ep_size = 1
                for axis_name in expert_axis_name:
                    ep_size *= int(expert_mesh_sizes[axis_name])
            else:
                ep_size = int(expert_mesh_sizes.get(expert_axis_name, ep_size))
            tp_size = int(expert_mesh_sizes.get(tensor_axis_name, tp_size))

            batch_axis_names = self._moe_batch_axis_names(expert_mesh, dp_axis_name, ep_carries_batch=False)
            batch_axis_names = self._divisible_batch_axes(batch_axis_names, expert_mesh, int(batch_size))
            batch_axes: str | tuple[str, ...] | None = (
                batch_axis_names if len(batch_axis_names) > 1 else (batch_axis_names[0] if batch_axis_names else None)
            )

            use_ep = ep_size > 1 and (self.n_routed_experts % ep_size == 0)
            use_tp = (
                (not self.config.use_expert_tensor_mode)
                and tp_size > 1
                and (self.config.moe_intermediate_size % tp_size == 0)
            )
            ep_spec = expert_axis_name if use_ep else None
            tp_spec = tensor_axis_name if use_tp else None

            input_ps = PartitionSpec(batch_axes, None, None)
            glps = PartitionSpec(batch_axes, None)
            up_ps = PartitionSpec(ep_spec, None, tp_spec)
            down_ps = PartitionSpec(ep_spec, tp_spec, None)
            norm_ps = PartitionSpec(ep_spec, None)
            bias_ps = PartitionSpec(None)
            out_ps = PartitionSpec(batch_axes, None, None)

            compute_f32 = jnp.dtype(self.dtype) == jnp.float32
            gmm_kws: dict[str, tp.Any] = {
                "preferred_element_type": jnp.float32 if compute_f32 else jnp.dtype(self.dtype),
            }
            if compute_f32:
                gmm_kws["precision"] = jax.lax.Precision.HIGHEST
                gmm_kws["platform"] = "xla"
                gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)
            elif self.config.moe_force_xla_gmm:
                gmm_kws["platform"] = "xla"
                gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)
            else:
                local_intermediate = self.config.moe_intermediate_size // (tp_size if use_tp else 1)
                moe_block_m = int(getattr(self.config, "moe_tiling_size_batch", 1024))
                moe_block_n = int(getattr(self.config, "moe_tiling_size_dim", 1024))
                pallas_ok = (
                    jax.default_backend() == "tpu"
                    and (jnp.dtype(self.dtype) == jnp.bfloat16)
                    and (self.config.hidden_size % 128 == 0)
                    and (local_intermediate % 128 == 0)
                    and (moe_block_m % 8 == 0)
                    and (moe_block_n % 128 == 0)
                )
                if pallas_ok:
                    gmm_kws["platform"] = "pallas"
                else:
                    gmm_kws["platform"] = "xla"
                    gmm_kws["cfg"] = GroupedMatmulConfig(platform="xla", bypass_xla_tiling=True)

            quant_rule = spx.quantization.rule_for(self, "ragged_dot")
            eps = float(self.config.rms_norm_eps)
            num_experts = self.n_routed_experts
            top_k = self.num_experts_per_tok
            routed_scale = float(self.config.moe_routed_scaling_factor)
            act_fn = self.experts.act_fn
            out_dtype = self.dtype

            @functools.partial(
                shard_map,
                mesh=expert_mesh.jax_mesh,
                in_specs=(input_ps, glps, up_ps, down_ps, norm_ps, bias_ps),
                out_specs=out_ps,
                check_vma=False,
            )
            def _shard_fn(
                x: Array,
                logits: Array,
                w_up: Array,
                w_down: Array,
                w_norm: Array,
                e_bias: Array,
            ) -> Array:
                local_bs, local_seq, _ = x.shape
                selected_weights, selected_experts = moe_group_topk_select(
                    logits,
                    None,
                    top_k,
                    n_routed_experts=num_experts,
                    score_fn="sigmoid",
                    e_score_correction_bias=e_bias,
                    n_group=1,
                    topk_group=1,
                    norm_topk_prob=True,
                    routed_scaling_factor=routed_scale,
                    norm_eps=1e-20,
                )
                selected_weights = selected_weights.astype(x.dtype).astype(jnp.float32)

                sorted_inputs, sort_order, weights_out, group_sizes, sorted_experts = permute(
                    inputs=x,
                    gate_logits=logits,
                    preselected_routing=(selected_weights, selected_experts),
                    use_custom_sort_vjp=True,
                    num_experts_per_tok=top_k,
                    num_experts=num_experts,
                    dtype=out_dtype,
                    layer_idx=self.layer_idx,
                )

                shard_group_sizes = None
                if use_ep:
                    local_expert_size = num_experts // ep_size
                    expert_shard_id = jax.lax.axis_index(expert_axis_name)
                    shard_group_sizes = jnp.sum(group_sizes.reshape(-1, local_expert_size), axis=1)
                    sorted_inputs, _, local_group_sizes, local_sorted_experts = local_permute(
                        sorted_inputs,
                        group_sizes[None, :],
                        local_expert_size,
                        shard_index=expert_shard_id,
                        is_offset=True,
                        global_sorted_experts=sorted_experts,
                        use_custom_sort_vjp=True,
                    )
                else:
                    local_group_sizes = group_sizes
                    local_sorted_experts = sorted_experts

                keep = jnp.arange(sorted_inputs.shape[0], dtype=jnp.int32) < jnp.sum(local_group_sizes)
                sorted_inputs = jnp.where(keep[:, None], sorted_inputs, jnp.zeros_like(sorted_inputs))

                if quant_rule is not None:
                    w_up_q = spx.quantization.fake_quant(w_up, rule=quant_rule, contracting_axes=(1,), is_weight=True)
                    x_q = spx.quantization.fake_quant(
                        sorted_inputs, rule=quant_rule, contracting_axes=(1,), is_weight=False
                    )
                    up = grouped_matmul(x_q, w_up_q, local_group_sizes, **gmm_kws)
                else:
                    up = grouped_matmul(sorted_inputs, w_up, local_group_sizes, **gmm_kws)
                # Zero tail rows before nonlinearities so uninitialized Pallas GMM tails
                # (which can contain NaN/Inf) cannot produce 0 * NaN gradients in reverse AD.
                up = jnp.where(keep[:, None], up, jnp.zeros_like(up))
                up = checkpoint_name(up, "mlp_up")
                act = jnp.where(keep[:, None], act_fn(up), jnp.zeros_like(up))
                act = checkpoint_name(act, "mlp_act")

                if quant_rule is not None:
                    w_down_q = spx.quantization.fake_quant(
                        w_down, rule=quant_rule, contracting_axes=(1,), is_weight=True
                    )
                    act_q = spx.quantization.fake_quant(
                        act,
                        rule=quant_rule,
                        contracting_axes=(1,),
                        is_weight=False,
                        calibration_axis_name=tensor_axis_name if use_tp else None,
                    )
                    down = grouped_matmul(act_q, w_down_q, local_group_sizes, **gmm_kws)
                else:
                    down = grouped_matmul(act, w_down, local_group_sizes, **gmm_kws)
                down = checkpoint_name(down, "mlp_down")

                # Per-expert RMSNorm requires the full hidden vector before normalization.
                if use_tp:
                    down = jax.lax.psum(down, tensor_axis_name)

                # Mask tail rows before RMSNorm so uninitialized GMM tails cannot poison
                # d_down or d_w_norm[w_norm.shape[0] - 1] via clamped safe_ids.
                down = jnp.where(keep[:, None], down, jnp.zeros_like(down))
                down_f32 = down.astype(jnp.float32)
                variance = jnp.mean(jnp.square(down_f32), axis=-1, keepdims=True)
                normed = down_f32 * lax.rsqrt(variance + eps)
                safe_ids = jnp.clip(local_sorted_experts, 0, w_norm.shape[0] - 1)
                down = (normed * w_norm[safe_ids].astype(jnp.float32)).astype(down.dtype)
                down = jnp.where(keep[:, None], down, jnp.zeros_like(down))

                if use_ep:
                    if is_inference_mode():
                        return replicated_expert_psum_unpermute(
                            down,
                            shard_group_sizes,
                            sort_order,
                            weights_out,
                            axis_name=expert_axis_name,
                            batch_size=local_bs,
                            sequence_length=local_seq,
                            num_experts_per_tok=top_k,
                            dtype=out_dtype,
                        )
                    down = replicated_expert_combine(
                        down,
                        shard_group_sizes,
                        axis_name=expert_axis_name,
                        output_rows=local_bs * local_seq * top_k,
                    )

                return unpermute(
                    down,
                    sort_order,
                    weights_out,
                    batch_size=local_bs,
                    sequence_length=local_seq,
                    use_custom_sort_vjp=True,
                    num_experts_per_tok=top_k,
                    dtype=out_dtype,
                )

            routed_out = _shard_fn(hidden_states, router_logits, up_w, down_w, norm_w, bias)

        return routed_out, router_logits

    def forward(self, hidden_states: Array) -> tuple[Array, Array]:
        """Run routed experts (with per-expert post-output RMSNorm) plus shared expert.

        Args:
            hidden_states: Input activations ``(batch, seq_len, hidden_size)``
                in branch dtype.

        Returns:
            Tuple ``(output, router_logits)`` where ``output`` has shape
            ``(batch, seq_len, hidden_size)`` in branch dtype and
            ``router_logits`` has shape ``(batch * seq_len, num_experts)`` in
            ``float32``.
        """
        residuals = hidden_states
        if self.config.moe_expert_output_rms_norm:
            out, router_logits = self._routed_forward_with_post_norm(hidden_states)
        else:
            select_hook = self._select_hook(
                self.config,
                self.gate.e_score_correction_bias.value,
                jnp.dtype(hidden_states.dtype),
            )
            hooks = self.moe_hooks.replace(select_hook=select_hook)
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
                shared_expert=None,
            )

        shared_out = self.shared_experts(residuals)
        out = out + shared_out.astype(out.dtype)
        out = apply_logical_sharding(
            out,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class ErgoResidualGate(spx.Module):
    """Per-channel variance-preserving orthogonal residual gate in ``float32``.

    Computes::

        branch_gate = sigmoid(weight)
        residual_gate = sqrt(1 + branch_gate) * exp(-0.5 * softplus(weight))
        output = branch_gate * hidden_states + residual_gate * residual

    Note that ``branch_gate**2 + residual_gate**2 == 1`` for every channel.
    """

    def __init__(self, config: ErgoConfig, *, rngs: spx.Rngs):
        """Initialize a zero-centered FP32 residual gate.

        Args:
            config: Model configuration supplying ``hidden_size``.
            rngs: Random number generator state.
        """
        self.hidden_size = int(config.hidden_size)
        self.weight = ArrayParam.bound(
            shape=(self.hidden_size,),
            dtype=jnp.float32,
            init_method="zeros",
            key=rngs.parameters,
            sharding=sharding_for_layout(common_types.Replicated),
        )

    def forward(self, hidden_states: Array, residual: Array) -> Array:
        """Mix ``hidden_states`` and ``residual`` in ``float32``.

        Args:
            hidden_states: Post-normalized branch output ``(..., hidden_size)``.
            residual: Residual stream tensor ``(..., hidden_size)``.

        Returns:
            Float32 mixed residual tensor ``(..., hidden_size)``.
        """
        weight = self.weight.value.astype(jnp.float32)
        branch_gate = jax.nn.sigmoid(weight)
        residual_gate = jnp.sqrt(1.0 + branch_gate) * jnp.exp(-0.5 * jax.nn.softplus(weight))
        return branch_gate * hidden_states.astype(jnp.float32) + residual_gate * residual.astype(jnp.float32)


class ErgoDecoderLayer(spx.Module):
    """Single decoder layer for Amazon Ergo with FP32 residual stream and dual gates.

    Maintains the residual stream in ``float32`` while casting pre-normalized
    attention and MLP/MoE branch inputs to ``self.dtype`` (branch compute dtype),
    then upcasting branch outputs back to ``float32`` for post-normalization and
    orthogonal residual gating.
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
        self.attention_residual_gate = ErgoResidualGate(config=config, rngs=rngs)
        self.feedforward_residual_gate = ErgoResidualGate(config=config, rngs=rngs)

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
        self.rotary_emb: ErgoRotaryEmbedding | None = (
            ErgoRotaryEmbedding(config=config) if self._has_sliding_layers else None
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

    Wraps :class:`ErgoModel` with an unbiased :class:`ErgoLMHead` returning
    ``float32`` vocabulary logits, and supports both Amazon-FMR Hub checkpoints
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
            lm_head_class=ErgoLMHead,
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
    "ErgoExpertNorm",
    "ErgoExperts",
    "ErgoForCausalLM",
    "ErgoLMHead",
    "ErgoLinearWithFP32Output",
    "ErgoMLP",
    "ErgoMoE",
    "ErgoModel",
    "ErgoResidualGate",
    "ErgoRotaryEmbedding",
    "ErgoSharedExpert",
    "ErgoTopkRouter",
]
