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

"""Inkling 2 and Inkling 2 Loop text decoder and multimodal model implementations.

Composes EasyDeL's reusable building blocks cleanly across packages:

- **Cache**: native :class:`~easydel.caching.HybridCache` with
  :class:`~easydel.caching.ParallelHybridCacheView` (combining either dense
  :class:`~easydel.caching.TransformerCacheView` or paged eSurge
  :class:`~easydel.caching.RaggedPagesCacheView` with a packed 4-buffer float32
  :class:`~easydel.caching.RecurrentCacheView`), plus backward-compatible
  support for legacy :class:`~easydel.caching.ConvKVCache` (aliased as
  :class:`Inkling2Cache` / :class:`Inkling2CacheView` /
  :class:`Inkling2CacheConfig`).
- **Residual connections**: :class:`~easydel.layers.residual.BlockAttentionResidual`,
  :class:`~easydel.layers.residual.LoopMessageAttentionResidual`, and
  :class:`~easydel.layers.residual.LoopMessageGate`.
- **Short convolutions**: :class:`~easydel.layers.linear_attention.ResidualShortConvolution`
  and :class:`~easydel.layers.linear_attention.DynamicResidualShortConvolution`.
- **Attention**: :class:`~easydel.layers.attention.AttentionModule` wired to
  EasyDeL's registered ``relative_bias_attention`` (dense) or
  ``relative_bias_ragged_page_attention`` (paged eSurge) operation, fusing
  bounded low-rank relative position bias and per-token ``softmax_aux`` sinks
  without ``O(L^2)`` tensor materialization.
- **MoE FFN**: :class:`~easydel.layers.BaseMoeModule` +
  :func:`~easydel.layers.mlp.softcapped_swiglu`.
- **Vision tower**: :mod:`.modeling_inkling2_vision`.
- **Checkpoint conversion**: :mod:`._checkpoint`.
- **Pipeline parallelism (MPMD)**: full stage assignment, stage-local mesh
  contexts, and rank-safe ``sxstage_iter`` stage boundaries carrying both
  ``hidden_states`` and ``block_states`` across stages — including atomic
  single-stage placement of the looped core in :class:`Inkling2LoopTextModel`.
"""

from __future__ import annotations

import dataclasses
import math
import typing as tp
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import spectrax as spx
from eformer.pytree import auto_pytree
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding, PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import apply_logical_sharding, common_types, nn

from easydel.caching import (
    ConvKVCache,
    ConvKVCacheConfig,
    ConvKVCacheView,
    HybridCache,
    OperationsMetadata,
    ParallelHybridCacheView,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    DecoderLayerOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
    VLMCausalLMOutput,
)
from easydel.infra.utils import ArrayParam, auto_remat
from easydel.layers import (
    BaseMoeModule,
    BlockAttentionResidual,
    ColumnParallelLinear,
    ColumnParallelMoELinear,
    Embed,
    LoopMessageAttentionResidual,
    LoopMessageGate,
    MoeFusedHooks,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RowParallelLinear,
    RowParallelMoELinear,
    softcapped_swiglu,
    split_fused_gate_up_projection,
)
from easydel.layers.attention import AttentionModule
from easydel.layers.layouts import tensor_parallel_size
from easydel.layers.linear_attention import DynamicResidualShortConvolution, ResidualShortConvolution
from easydel.layers.linears import ParallelLinear, gather_shared_input, resolve_gather_shared_projection_input
from easydel.layers.moe import TopKRouter, moe_group_topk_select
from easydel.layers.norms import RMSNorm
from easydel.layers.residual._attention import PreNormalizedResidualBlock, pre_normalize_residual_block
from easydel.modules._base import BaseCausalLMModule, BaseVisionLanguageModule
from easydel.operations import OperationMetadata, OperationRegistry
from easydel.utils import is_inference_mode

from ._checkpoint import (
    FP32_PARAM_PATTERNS,
    INKLING2_CAUSAL_LM_KEY_RULES,
    INKLING2_LOOP_CAUSAL_LM_KEY_RULES,
    INKLING2_LOOP_TEXT_KEY_RULES,
    INKLING2_LOOP_VLM_KEY_RULES,
    INKLING2_LOOP_VLM_MODEL_KEY_RULES,
    INKLING2_TEXT_KEY_RULES,
    INKLING2_VISION_KEY_RULES,
    INKLING2_VLM_KEY_RULES,
    INKLING2_VLM_MODEL_KEY_RULES,
    LOOP_FP32_PARAM_PATTERNS,
    Inkling2KeyNormalizer,
    deinterleave_inkling2_gate_up,
    dequantize_inkling2_experts,
    interleave_inkling2_gate_up,
    merge_inkling2_loop_message_queries,
    pad_inkling2_lm_head,
    split_inkling2_loop_message_queries,
    tp_pack_expert_gate_up,
    tp_unpack_expert_gate_up,
    transpose_expert_3d,
    unpad_inkling2_lm_head,
)
from .inkling2_configuration import (
    Inkling2Config,
    Inkling2LoopConfig,
    Inkling2LoopTextConfig,
    Inkling2TextConfig,
)
from .modeling_inkling2_vision import (
    Inkling2VisionAttention,
    Inkling2VisionEmbeddings,
    Inkling2VisionEncoderLayer,
    Inkling2VisionMerger,
    Inkling2VisionMLP,
    Inkling2VisionModel,
    Inkling2VisionModelOutput,
    Inkling2VisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
)

# Public family aliases for the reusable shared layers and legacy cache.
Inkling2Cache = ConvKVCache
Inkling2CacheConfig = ConvKVCacheConfig
Inkling2CacheView = ConvKVCacheView
Inkling2ShortConvolution = ResidualShortConvolution
Inkling2DynamicShortConvolution = DynamicResidualShortConvolution
Inkling2BlockAttentionResidual = BlockAttentionResidual
Inkling2LoopMessageAttentionResidual = LoopMessageAttentionResidual
Inkling2LoopMessageGate = LoopMessageGate

Inkling2CacheViewType = ParallelHybridCacheView | ConvKVCacheView | RaggedPagesCacheView | TransformerCacheView
Inkling2CacheType = HybridCache | ConvKVCache
Inkling2CacheMetadataType = TransformerMetadata | RaggedPagesMetadata | OperationsMetadata


class _ScanSafeResidualShortConvolution(ResidualShortConvolution):
    """Static short convolution whose informational ``layer_idx`` does not split ``ModuleList.scan``."""

    _spx_scan_safe_static_fields: tp.ClassVar[frozenset[str]] = frozenset({"layer_idx"})


class _ScanSafeDynamicResidualShortConvolution(DynamicResidualShortConvolution):
    """Dynamic short convolution whose informational ``layer_idx`` does not split ``ModuleList.scan``."""

    _spx_scan_safe_static_fields: tp.ClassVar[frozenset[str]] = frozenset({"layer_idx"})


@jax.custom_vjp
def _chain_residual_grad(x: Array) -> Array:
    """Identity in forward; inserts a backward-only barrier so residual cotangents sum incrementally.

    Without chaining, a residual block tensor read by ``L`` downstream layers accumulates ``L``
    separate ``f32[B, S, H]`` cotangents in HBM until a single N-way ``add_any`` at the block's
    creation site. Threading the block tuple through this zero-forward-cost identity forces each
    layer/run's backward to immediately add its cotangent into the running sum and release its
    temporary buffer.
    """
    return x


def _chain_residual_grad_fwd(x: Array) -> tuple[Array, None]:
    return x, None


def _chain_residual_grad_bwd(_: None, ct: Array) -> tuple[Array]:
    return (jax.lax.optimization_barrier(ct),)


_chain_residual_grad.defvjp(_chain_residual_grad_fwd, _chain_residual_grad_bwd)


def _chain_block_states(
    block_states: tuple[PreNormalizedResidualBlock, ...],
) -> tuple[PreNormalizedResidualBlock, ...]:
    """Thread completed residual blocks through :func:`_chain_residual_grad`."""
    if not block_states:
        return block_states
    return tuple(
        PreNormalizedResidualBlock(normed=_chain_residual_grad(b.normed))
        if isinstance(b, PreNormalizedResidualBlock)
        else _chain_residual_grad(b)
        for b in block_states
    )


def _chain_message_context(
    message_context: tuple[tuple[Array, ...], Array, int],
) -> tuple[tuple[Array, ...], Array, int]:
    """Thread cross-pass message context tensors through :func:`_chain_residual_grad`."""
    normed_prev, pass_msg_weights, loop_start_idx = message_context
    return (
        tuple(_chain_residual_grad(nb) for nb in normed_prev),
        _chain_residual_grad(pass_msg_weights),
        loop_start_idx,
    )


def _partition_homogeneous_layer_runs(
    layers: tp.Sequence[tp.Any],
    start: int,
    stop: int,
) -> tuple[tuple[int, int, bool], ...]:
    """Partition ``layers[start:stop]`` into maximal scan-eligible homogeneous runs.

    Block-residual boundary layers grow the ``block_states`` tuple length and
    layer 0 has ``attention_input=None`` (structurally distinct graph), so they
    execute individually as ``(idx, idx + 1, False)``. Contiguous runs of 2 or
    more non-boundary layers with matching concrete class and non-``None``
    ``attention_input`` share a constant ``block_states`` arity and graph
    topology and are grouped as ``(run_start, run_stop, True)`` for lowering
    via :meth:`spectrax.nn.ModuleList.scan`.
    """
    runs: list[tuple[int, int, bool]] = []
    idx = start
    while idx < stop:
        layer = layers[idx]
        if getattr(layer, "is_block_boundary", True) or getattr(layer, "attention_input", None) is None:
            runs.append((idx, idx + 1, False))
            idx += 1
            continue
        layer_type = type(layer)
        run_end = idx + 1
        while run_end < stop:
            cand = layers[run_end]
            if (
                getattr(cand, "is_block_boundary", True)
                or getattr(cand, "attention_input", None) is None
                or type(cand) is not layer_type
            ):
                break
            run_end += 1
        runs.append((idx, run_end, (run_end - idx) >= 2))
        idx = run_end
    return tuple(runs)


def _resolve_inkling2_attn_impl(config: Inkling2TextConfig) -> str:
    """Resolve the registered relative-bias attention implementation from ``config``."""
    mech = getattr(config, "attn_mechanism", None)
    if mech is not None and hasattr(mech, "value"):
        mech = mech.value
    mech_str = str(mech).strip().lower() if mech is not None else ""
    if mech_str == "relative_bias_ragged_page_attention":
        return "relative_bias_ragged_page_attention"
    return "relative_bias_attention"


def _is_ragged_cache(cache_view: tp.Any, cache_metadata: tp.Any) -> bool:
    """Return whether ``cache_view`` / ``cache_metadata`` represent paged eSurge execution."""
    if isinstance(cache_metadata, RaggedPagesMetadata):
        return True
    if cache_view is None:
        return False
    if getattr(cache_view, "is_ragged", False):
        return True
    return isinstance(cache_view, RaggedPagesCacheView)


def _extract_dense_kv_view(cache_view: tp.Any) -> tp.Any:
    """Unwrap the inner dense KV view from ``ParallelHybridCacheView`` or legacy ``ConvKVCacheView``."""
    if isinstance(cache_view, ParallelHybridCacheView):
        return cache_view.transformer
    return getattr(cache_view, "kv", cache_view)


def create_inkling2_cache_config(
    config: Inkling2TextConfig,
    batch_size: int,
    sequence_length: int,
    pad_token_id: int | None = None,
) -> ConvKVCacheConfig:
    """Build a :class:`ConvKVCacheConfig` matching an Inkling 2 / Inkling 2 Loop text config.

    Each logical cache slot owns one KV view plus four float32 short-convolution
    buffers: ``(k_sconv, v_sconv, post_attention_conv, post_mlp_conv)``.
    """
    num_slots = config.total_num_hidden_layers
    layer_types = tuple(config.effective_layer_types)
    layer_kv_shapes = tuple(config.layer_kv_shape(i) for i in range(num_slots))
    layer_conv_dims = tuple(
        (kv_h * kv_d, kv_h * kv_d, int(config.hidden_size), int(config.hidden_size)) for kv_h, kv_d in layer_kv_shapes
    )
    layer_sliding_windows = tuple(
        int(config.sliding_window_size) if lt == "hybrid_sliding" else None for lt in layer_types
    )
    return ConvKVCacheConfig.create(
        batch_size=batch_size,
        sequence_length=sequence_length,
        conv_kernel_size=config.conv_kernel_size,
        layer_kv_shapes=layer_kv_shapes,
        layer_conv_dims=layer_conv_dims,
        layer_sliding_windows=layer_sliding_windows,
        pad_token_id=pad_token_id if pad_token_id is not None else config.pad_token_id,
        masking_details=config.get_mask_details(),
    )


# ---------------------------------------------------------------------------
# Norms, L2 clipping, logarithmic scaling, and relative position bias
# ---------------------------------------------------------------------------


def _safe_l2_norm(x_f32: Array) -> Array:
    """Compute the trailing-axis L2 norm with finite zero-input gradients."""
    sq_sum = jnp.sum(jnp.square(x_f32), axis=-1, keepdims=True)
    safe_sq = jnp.where(sq_sum > 0.0, sq_sum, 1.0)
    return jnp.where(sq_sum > 0.0, jnp.sqrt(safe_sq), 0.0)


def _compute_log_scale_tau(position_ids: Array, *, alpha: float, n_floor: float) -> Array:
    """Compute shared full-attention log-scaling factor ``1 + alpha * log(max((pos + 1) / n_floor, 1))``."""
    ratio = jnp.maximum((position_ids.astype(jnp.float32) + 1.0) / float(n_floor), 1.0)
    return 1.0 + float(alpha) * jnp.log(ratio)


def _can_fuse_column_linears(linears: tuple[tp.Any, ...], tp_size: int) -> bool:
    """Return whether ``linears`` can share a single TP-aligned fused GEMM with zero collectives."""
    if len(linears) < 2:
        return False
    first = linears[0]
    first_dtype = getattr(first, "dtype", None)
    first_prec = getattr(first, "precision", None)
    for lin in linears:
        if not isinstance(lin, ColumnParallelLinear):
            return False
        weight = getattr(lin, "weight", None)
        if weight is None or getattr(weight, "value", None) is None:
            return False
        if getattr(lin, "bias", None) is not None:
            return False
        if getattr(lin, "distributed_matmul", None) is not None:
            return False
        if getattr(lin, "output_scale", 1.0) != 1.0:
            return False
        if getattr(lin, "output_dtype", None) is not None:
            return False
        if getattr(lin, "input_cast_mode", "promote") != "promote":
            return False
        if getattr(lin, "sharding_layout", None) is not None:
            return False
        if getattr(lin, "dtype", None) != first_dtype or getattr(lin, "precision", None) != first_prec:
            return False
        if spx.quantization.rule_for(lin, "dot_general") is not None:
            return False
        out_dim = int(weight.value.shape[1])
        if tp_size > 1 and out_dim % tp_size != 0:
            return False
    return True


def _fused_column_linear_forward(
    inputs: Array,
    linears: tuple[ColumnParallelLinear, ...],
    tp_size: int,
) -> tuple[Array, ...]:
    """Run multiple ``ColumnParallelLinear`` projections on shared ``inputs`` as one TP-safe GEMM.

    Under ``tp_size > 1``, each rank locally concatenates its own TP slices via
    rank-interleaved reshape (``[H, tp, local_out_i] -> concat(axis=2) -> [H, sum_out]``)
    and slices them back locally after the matmul, incurring zero AllToAll/reshard
    collectives while leaving checkpoint parameter names and shapes untouched.
    """
    from easydel.layers.norms import promote_dtype

    first = linears[0]
    in_features = int(first.weight.value.shape[0])
    widths = tuple(int(lin.weight.value.shape[1]) for lin in linears)
    weights = tuple(lin.weight.value for lin in linears)
    promoted = promote_dtype((inputs, *weights), dtype=first.dtype)
    x_p = promoted[0]
    w_ps = promoted[1:]

    if tp_size > 1:
        local_widths = tuple(w // tp_size for w in widths)
        w_fused = jnp.concatenate(
            [w.reshape(in_features, tp_size, lw) for w, lw in zip(w_ps, local_widths, strict=True)],
            axis=2,
        ).reshape(in_features, sum(widths))
        y = jnp.einsum("...i,io->...o", x_p, w_fused, precision=first.precision)
        lead = y.shape[:-1]
        y_r = y.reshape(*lead, tp_size, sum(local_widths))
        outs: list[Array] = []
        offset = 0
        for w_full, lw in zip(widths, local_widths, strict=True):
            outs.append(y_r[..., offset : offset + lw].reshape(*lead, w_full))
            offset += lw
        return tuple(outs)

    w_fused = jnp.concatenate(w_ps, axis=-1)
    y = jnp.einsum("...i,io->...o", x_p, w_fused, precision=first.precision)
    split_pts: list[int] = []
    acc = 0
    for w_full in widths[:-1]:
        acc += w_full
        split_pts.append(acc)
    return tuple(jnp.split(y, split_pts, axis=-1))


class Inkling2RMSNorm(RMSNorm):
    """Inkling 2 RMSNorm: fp32 statistics and fp32 scale multiply, cast back once."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            dim=hidden_size,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            with_scale=True,
            fp32_scale=True,
            output_dtype=None,
            rngs=rngs,
        )


class Inkling2UnweightedRMSNorm(RMSNorm):
    """Parameter-free RMSNorm running statistics in fp32 and casting back to input dtype."""

    def __init__(self, eps: float = 1e-6, dtype: jnp.dtype = jnp.bfloat16):
        super().__init__(
            dim=1,
            eps=eps,
            dtype=dtype,
            param_dtype=jnp.float32,
            with_scale=False,
            fp32_scale=True,
            output_dtype=None,
            rngs=spx.Rngs(0),
        )


class Inkling2L2Clip(spx.Module):
    """Scales each trailing vector down to ``threshold`` when its L2 norm exceeds ``threshold``."""

    def __init__(self, threshold: float):
        self.threshold = float(threshold)

    def forward(self, hidden_states: Array) -> Array:
        input_dtype = hidden_states.dtype
        x = hidden_states.astype(jnp.float32)
        norm = _safe_l2_norm(x)
        scale = jnp.minimum(self.threshold / (norm + 1e-6), 1.0)
        return (x * scale).astype(input_dtype)


class Inkling2ScaledL2Clip(spx.Module):
    """Learned per-head/per-channel scale followed by :class:`Inkling2L2Clip`."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        threshold: float,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        self.scale = ArrayParam.bound(
            shape=(num_heads, head_dim),
            dtype=param_dtype,
            init_method="ones",
            key=rngs.param,
        )
        self.l2_clip = Inkling2L2Clip(threshold)

    def forward(
        self,
        hidden_states: Array,
        position_ids: Array | None = None,
        *,
        log_scale_tau: Array | None = None,
    ) -> Array:
        del position_ids, log_scale_tau
        input_dtype = hidden_states.dtype
        scaled = hidden_states.astype(jnp.float32) * self.scale.value.astype(jnp.float32)
        return self.l2_clip(scaled).astype(input_dtype)


class Inkling2LogScale(spx.Module):
    """Position-dependent logarithmic scaling ``1 + alpha * log(max((pos + 1) / n_floor, 1))``."""

    def __init__(self, config: Inkling2TextConfig):
        self.log_scaling_alpha = float(config.log_scaling_alpha)
        self.log_scaling_n_floor = float(config.log_scaling_n_floor)

    def forward(
        self,
        hidden_states: Array,
        position_ids: Array | None = None,
        *,
        log_scale_tau: Array | None = None,
    ) -> Array:
        input_dtype = hidden_states.dtype
        tau = (
            log_scale_tau
            if log_scale_tau is not None
            else _compute_log_scale_tau(
                position_ids,
                alpha=self.log_scaling_alpha,
                n_floor=self.log_scaling_n_floor,
            )
        )
        return (hidden_states.astype(jnp.float32) * tau[..., None, None]).astype(input_dtype)


class Inkling2LogScaledL2Clip(Inkling2ScaledL2Clip):
    """Learned scale + L2 clip followed by :class:`Inkling2LogScale` (used in full-attention layers)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        num_heads: int,
        head_dim: int,
        threshold: float,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            threshold=threshold,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.log_scale = Inkling2LogScale(config)

    def forward(
        self,
        hidden_states: Array,
        position_ids: Array | None = None,
        *,
        log_scale_tau: Array | None = None,
    ) -> Array:
        """Fuse learned scale, L2 clip, and log-scaling into one float32 pass."""
        input_dtype = hidden_states.dtype
        scaled = hidden_states.astype(jnp.float32) * self.scale.value.astype(jnp.float32)
        norm = _safe_l2_norm(scaled)
        clip_scale = jnp.minimum(self.l2_clip.threshold / (norm + 1e-6), 1.0)
        tau = (
            log_scale_tau
            if log_scale_tau is not None
            else _compute_log_scale_tau(
                position_ids,
                alpha=self.log_scale.log_scaling_alpha,
                n_floor=self.log_scale.log_scaling_n_floor,
            )
        )
        return (scaled * (clip_scale * tau[..., None, None])).astype(input_dtype)


class Inkling2RelativePositionBias(spx.Module):
    """Hidden-state conditioned relative position bias gathered by backward distance."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        num_heads: int,
        rel_extent: int,
        log_scaling: bool,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.num_heads = num_heads
        self.d_rel = config.d_rel
        self.rel_extent = rel_extent
        self.precision = precision
        self.linear = ColumnParallelLinear(
            config.hidden_size,
            num_heads * config.d_rel,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.norm = (
            Inkling2LogScaledL2Clip(
                config, num_heads, config.d_rel, config.rel_l2_clip_threshold, param_dtype=param_dtype, rngs=rngs
            )
            if log_scaling
            else Inkling2ScaledL2Clip(
                num_heads, config.d_rel, config.rel_l2_clip_threshold, param_dtype=param_dtype, rngs=rngs
            )
        )
        self.proj = ArrayParam.bound(
            shape=(config.d_rel, rel_extent),
            dtype=param_dtype,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            key=rngs.param,
        )

    def normalize_relative_states(
        self,
        projected: Array,
        position_ids: Int[Array, "batch q_len"],
        *,
        log_scale_tau: Array | None = None,
    ) -> Float[Array, "batch q_len num_heads d_rel"]:
        """Reshape and normalize pre-projected relative-bias states ``[B, Q, H * d_rel]``."""
        relative_states = projected.reshape(*projected.shape[:-1], self.num_heads, self.d_rel)
        return self.norm(relative_states, position_ids, log_scale_tau=log_scale_tau)

    def compute_relative_states(
        self,
        hidden_states: Float[Array, "batch q_len hidden_dim"],
        position_ids: Int[Array, "batch q_len"],
        *,
        log_scale_tau: Array | None = None,
    ) -> Float[Array, "batch q_len num_heads d_rel"]:
        """Project and normalize per-query low-rank relative-bias states ``[B, Q, H, d_rel]``."""
        return self.normalize_relative_states(
            self.linear(hidden_states),
            position_ids,
            log_scale_tau=log_scale_tau,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch q_len hidden_dim"],
        relative_distance: Int[Array, "... q_len kv_len"],
        position_ids: Int[Array, "batch q_len"],
    ) -> Float[Array, "batch num_heads q_len kv_len"]:
        relative_states = self.compute_relative_states(hidden_states, position_ids)

        proj = self.proj.value.astype(relative_states.dtype)
        rel_logits = jnp.matmul(relative_states, proj, precision=self.precision)
        rel_logits = jnp.swapaxes(rel_logits, 1, 2)  # [B, H, Q, rel_extent]

        dist = relative_distance
        if dist.ndim == 2:
            dist = dist[None, None, :, :]
        elif dist.ndim == 3:
            dist = dist[:, None, :, :]
        gather_idx = jnp.clip(dist, 0, self.rel_extent - 1)
        gather_idx = jnp.broadcast_to(gather_idx, (rel_logits.shape[0], self.num_heads, dist.shape[-2], dist.shape[-1]))
        position_bias = jnp.take_along_axis(rel_logits, gather_idx, axis=-1)
        in_range = (dist >= 0) & (dist < self.rel_extent)
        return jnp.where(in_range, position_bias, jnp.zeros((), dtype=position_bias.dtype))


# ---------------------------------------------------------------------------
# Attention projections & AttentionModule subclasses
# ---------------------------------------------------------------------------


class Inkling2QueryProjection(spx.Module):
    """Query projection with learned L2 clipping (and log scaling on full layers)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        num_heads: int,
        head_dim: int,
        log_scaling: bool,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.linear = ColumnParallelLinear(
            config.hidden_size,
            num_heads * head_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.norm = (
            Inkling2LogScaledL2Clip(
                config, num_heads, head_dim, config.qk_l2_clip_threshold, param_dtype=param_dtype, rngs=rngs
            )
            if log_scaling
            else Inkling2ScaledL2Clip(
                num_heads, head_dim, config.qk_l2_clip_threshold, param_dtype=param_dtype, rngs=rngs
            )
        )

    def normalize_states(
        self,
        projected: Array,
        position_ids: Array,
        *,
        log_scale_tau: Array | None = None,
    ) -> Float[Array, "batch seq_len num_heads head_dim"]:
        states = projected.reshape(*projected.shape[:-1], self.num_heads, self.head_dim)
        return self.norm(states, position_ids, log_scale_tau=log_scale_tau)

    def forward(
        self,
        hidden_states: Array,
        position_ids: Array,
        *,
        log_scale_tau: Array | None = None,
    ) -> Float[Array, "batch seq_len num_heads head_dim"]:
        return self.normalize_states(self.linear(hidden_states), position_ids, log_scale_tau=log_scale_tau)


class Inkling2KeyValueProjection(spx.Module):
    """Key or value projection followed by causal short conv and L2-clip (K) / unweighted RMSNorm (V)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        conv_idx: int,
        is_key: bool,
        dynamic: bool = False,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.linear = ColumnParallelLinear(
            config.hidden_size,
            num_heads * head_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.sconv = (
            _ScanSafeDynamicResidualShortConvolution(
                hidden_size=num_heads * head_dim,
                input_size=config.hidden_size,
                num_heads=num_heads,
                conv_kernel_size=config.conv_kernel_size,
                layer_idx=layer_idx,
                conv_idx=conv_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                initializer_range=config.initializer_range,
                config=config,
                rngs=rngs,
            )
            if dynamic
            else _ScanSafeResidualShortConvolution(
                hidden_size=num_heads * head_dim,
                conv_kernel_size=config.conv_kernel_size,
                layer_idx=layer_idx,
                conv_idx=conv_idx,
                config=config,
                rngs=rngs,
            )
        )
        self.norm = (
            Inkling2L2Clip(config.qk_l2_clip_threshold)
            if is_key
            else Inkling2UnweightedRMSNorm(eps=config.rms_norm_eps, dtype=dtype)
        )

    def apply_conv_and_norm(
        self,
        projected: Array,
        dynamic_input: Array,
        cache_view: Inkling2CacheViewType | None = None,
        conv_mask: Array | None = None,
        seq_idx: Array | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
    ) -> tuple[Float[Array, "batch seq_len num_kv_heads head_dim"], Inkling2CacheViewType | None]:
        states, cache_view = self.sconv(
            projected,
            dynamic_input=dynamic_input,
            cache_view=cache_view,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            cache_metadata=cache_metadata,
        )
        states = states.reshape(*states.shape[:-1], self.num_heads, self.head_dim)
        return self.norm(states), cache_view

    def forward(
        self,
        hidden_states: Array,
        cache_view: Inkling2CacheViewType | None = None,
        conv_mask: Array | None = None,
        seq_idx: Array | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
    ) -> tuple[Float[Array, "batch seq_len num_kv_heads head_dim"], Inkling2CacheViewType | None]:
        return self.apply_conv_and_norm(
            self.linear(hidden_states),
            dynamic_input=hidden_states,
            cache_view=cache_view,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            cache_metadata=cache_metadata,
        )


class Inkling2GatedOutputProjection(spx.Module):
    """Sigmoid-gated attention output projection ``linear(attn_out * sigmoid(gate_proj(x)))``."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        num_heads: int,
        head_dim: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.gate_proj = ColumnParallelLinear(
            config.hidden_size,
            num_heads * head_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.linear = RowParallelLinear(
            num_heads * head_dim,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        attn_output: Array,
        hidden_states: Array,
        *,
        gate_proj_out: Array | None = None,
    ) -> Array:
        gate_raw = self.gate_proj(hidden_states) if gate_proj_out is None else gate_proj_out
        gate = jax.nn.sigmoid(gate_raw.astype(jnp.float32))
        gated = (attn_output.astype(jnp.float32) * gate).astype(attn_output.dtype)
        return self.linear(gated)


class _Inkling2BaseAttention(AttentionModule):
    """Shared attention mechanics for Inkling 2 sliding and full attention layers.

    Dispatches through EasyDeL's registered ``relative_bias_attention``
    operation (:class:`~easydel.operations.RelativeBiasAttn`), fusing bounded
    low-rank backward relative position bias and per-token ``softmax_aux``
    sinks in tiled ``O(BQ * BKV)`` memory with TPU Pallas + sliding-window halo
    and Ulysses SP support and exact MPMD stage-submesh resolution.
    """

    # ``layer_idx`` only selects geometry at init (stored explicitly on self),
    # so identical attention layers share one lowered ``ModuleList.scan`` body.
    _spx_scan_safe_static_fields: tp.ClassVar[frozenset[str]] = frozenset({"layer_idx"})

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        *,
        is_full: bool,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        rngs: spx.Rngs,
    ):
        super().__init__(config=config)
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.is_sliding = config.is_sliding_layer(layer_idx)
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.num_heads = config.swa_num_attention_heads if self.is_sliding else config.num_attention_heads
        self.num_key_value_heads = config.swa_num_key_value_heads if self.is_sliding else config.num_key_value_heads
        self.sliding_window = config.sliding_window_size if self.is_sliding else None
        self.rel_extent = config.sliding_window_size if self.is_sliding else config.rel_extent
        self.scaling = float(self.head_dim**-0.5)

        self.q_proj = Inkling2QueryProjection(
            config,
            self.num_heads,
            self.head_dim,
            log_scaling=is_full,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.k_proj = Inkling2KeyValueProjection(
            config,
            self.num_key_value_heads,
            self.head_dim,
            layer_idx=layer_idx,
            conv_idx=0,
            is_key=True,
            dynamic=is_full,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.v_proj = Inkling2KeyValueProjection(
            config,
            self.num_key_value_heads,
            self.head_dim,
            layer_idx=layer_idx,
            conv_idx=1,
            is_key=False,
            dynamic=is_full,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.o_proj = Inkling2GatedOutputProjection(
            config,
            self.num_heads,
            self.head_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.sink_proj = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.relative_position_bias = Inkling2RelativePositionBias(
            config,
            self.num_heads,
            self.rel_extent,
            log_scaling=is_full,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.attention_metadata = OperationMetadata.from_config(config)
        self._attention_impl_name = _resolve_inkling2_attn_impl(config)
        self.attention_op = OperationRegistry.create(
            self._attention_impl_name,
            self.attention_metadata,
        )
        self.dropout_prob = float(getattr(config, "attention_dropout", 0.0) or 0.0)
        if self.dropout_prob > 0.0:
            self.rngs = rngs

    def _run_attention(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        key_hidden_states: Float[Array, "batch seq_len hidden_dim"],
        value_hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_view: Inkling2CacheViewType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        log_scale_tau: Array | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        batch_size, q_len = hidden_states.shape[:2]
        same_qk = key_hidden_states is hidden_states
        same_qv = value_hidden_states is hidden_states
        same_kv = key_hidden_states is value_hidden_states

        if resolve_gather_shared_projection_input(self.config, hidden_states):
            hidden_states = gather_shared_input(hidden_states, self.config)
            if same_qk:
                key_hidden_states = hidden_states
            if same_qv:
                value_hidden_states = hidden_states
        if not same_qk and same_kv and resolve_gather_shared_projection_input(self.config, key_hidden_states):
            key_hidden_states = gather_shared_input(key_hidden_states, self.config)
            value_hidden_states = key_hidden_states

        gate_proj_out: Array | None = None
        q_raw: Array | None = None
        k_raw: Array | None = None
        v_raw: Array | None = None
        rel_raw: Array | None = None
        sinks_bth: Array | None = None

        if is_inference_mode():
            tp_size = tensor_parallel_size(self.config, arr=hidden_states)
            q_group = (
                self.q_proj.linear,
                self.o_proj.gate_proj,
                self.relative_position_bias.linear,
                self.sink_proj,
            )
            if same_qk and same_qv:
                all_six = (*q_group, self.k_proj.linear, self.v_proj.linear)
                if _can_fuse_column_linears(all_six, tp_size):
                    q_raw, gate_proj_out, rel_raw, sinks_bth, k_raw, v_raw = _fused_column_linear_forward(
                        hidden_states, all_six, tp_size
                    )
            if q_raw is None and _can_fuse_column_linears(q_group, tp_size):
                q_raw, gate_proj_out, rel_raw, sinks_bth = _fused_column_linear_forward(hidden_states, q_group, tp_size)
            if k_raw is None and same_kv:
                kv_pair = (self.k_proj.linear, self.v_proj.linear)
                if _can_fuse_column_linears(kv_pair, tp_size):
                    k_raw, v_raw = _fused_column_linear_forward(key_hidden_states, kv_pair, tp_size)

        if q_raw is not None:
            query_states = self.q_proj.normalize_states(q_raw, position_ids, log_scale_tau=log_scale_tau)
        else:
            query_states = self.q_proj(hidden_states, position_ids, log_scale_tau=log_scale_tau)

        if k_raw is not None:
            key_states, cache_view = self.k_proj.apply_conv_and_norm(
                k_raw,
                dynamic_input=key_hidden_states,
                cache_view=cache_view,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                cache_metadata=cache_metadata,
            )
        else:
            key_states, cache_view = self.k_proj(
                key_hidden_states,
                cache_view=cache_view,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                cache_metadata=cache_metadata,
            )

        if v_raw is not None:
            value_states, cache_view = self.v_proj.apply_conv_and_norm(
                v_raw,
                dynamic_input=value_hidden_states,
                cache_view=cache_view,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                cache_metadata=cache_metadata,
            )
        else:
            value_states, cache_view = self.v_proj(
                value_hidden_states,
                cache_view=cache_view,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                cache_metadata=cache_metadata,
            )
        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        if sinks_bth is None:
            sinks_bth = self.sink_proj(hidden_states)  # [B, Q, Hq]
        if rel_raw is not None:
            rel_states = self.relative_position_bias.normalize_relative_states(
                rel_raw, position_ids, log_scale_tau=log_scale_tau
            )
        else:
            rel_states = self.relative_position_bias.compute_relative_states(
                hidden_states, position_ids, log_scale_tau=log_scale_tau
            )
        rel_proj = self.relative_position_bias.proj.value.astype(rel_states.dtype)

        if cache_view is not None and _is_ragged_cache(cache_view, cache_metadata):
            if self._attention_impl_name != "relative_bias_ragged_page_attention":
                raise ValueError(
                    "Paged eSurge execution for Inkling 2 requires "
                    "`config.attn_mechanism = 'relative_bias_ragged_page_attention'`, "
                    f"got {self._attention_impl_name!r}."
                )
            attn_res = self.attention_op(
                query=query_states,
                key=key_states,
                value=value_states,
                cache_view=cache_view,
                cache_metadata=cache_metadata,
                rel_states=rel_states,
                rel_proj=rel_proj,
                softmax_aux=sinks_bth,
                softmax_scale=self.scaling,
                sliding_window=self.sliding_window,
                compute_dtype=self.dtype,
            )
            if attn_res.cache_view is not None:
                cache_view = attn_res.cache_view
        else:
            if cache_view is not None:
                key_states, value_states, aligned_mask, cache_view, _ = cache_view.concatenate_to_cache(
                    query=query_states,
                    key=key_states,
                    value=value_states,
                    mode=mode,
                    quantizer=self.quantizer,
                    cache_metadata=cache_metadata,
                    mask_info=mask_info,
                    runtime_sharding_resolver=self.config.runtime_sharding_resolver,
                    causal=True,
                )
            else:
                aligned_mask = mask_info

            use_dropout = self.dropout_prob > 0.0 and mode == common_types.MODE_TRAIN and self.training
            dropout_rng = self.rngs.key("dropout") if use_dropout else None

            attn_res = self.attention_op(
                query=query_states,
                key=key_states,
                value=value_states,
                rel_states=rel_states,
                rel_proj=rel_proj,
                softmax_aux=sinks_bth,
                mask_info=aligned_mask,
                softmax_scale=self.scaling,
                causal=True,
                sliding_window=self.sliding_window,
                precision=self.precision,
                output_attentions=output_attentions,
                deterministic=not use_dropout,
                dropout_rng=dropout_rng,
                dropout_prob=self.dropout_prob,
                compute_dtype=self.dtype,
            )

        attn_output = attn_res.attention_outputs.reshape(batch_size, q_len, self.num_heads * self.head_dim)
        attn_output = checkpoint_name(
            self.o_proj(attn_output, hidden_states, gate_proj_out=gate_proj_out),
            "attn_output",
        )
        return AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_res.attention_weights if output_attentions else None,
            cache_view=cache_view,
        )


class Inkling2SlidingAttention(_Inkling2BaseAttention):
    """Inkling 2 sliding-window attention (static short conv on K/V, no log scaling)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            is_full=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_view: Inkling2CacheViewType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        key_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        value_hidden_states: Float[Array, "batch seq_len hidden_dim"] | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        log_scale_tau: Array | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        return self._run_attention(
            hidden_states=hidden_states,
            key_hidden_states=hidden_states if key_hidden_states is None else key_hidden_states,
            value_hidden_states=hidden_states if value_hidden_states is None else value_hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            log_scale_tau=log_scale_tau,
            output_attentions=output_attentions,
        )


class Inkling2FullAttention(_Inkling2BaseAttention):
    """Inkling 2 full attention (dynamic short conv on K/V, log scaling on Q and relative bias)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            is_full=True,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        key_hidden_states: Float[Array, "batch seq_len hidden_dim"],
        value_hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_view: Inkling2CacheViewType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        log_scale_tau: Array | None = None,
        output_attentions: bool = False,
    ) -> AttentionLayerOutput:
        return self._run_attention(
            hidden_states=hidden_states,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            log_scale_tau=log_scale_tau,
            output_attentions=output_attentions,
        )


# ---------------------------------------------------------------------------
# Softcapped SwiGLU MoE block
# ---------------------------------------------------------------------------


class Inkling2SoftcappedSwiGLU(spx.Module):
    """Module wrapper around :func:`~easydel.layers.mlp.softcapped_swiglu`."""

    def __init__(self, config: Inkling2TextConfig):
        self.gate_softcap = float(config.mlp_gate_softcap)
        self.up_softcap = float(config.mlp_up_softcap)

    def forward(self, gate: Array, up: Array) -> Array:
        return softcapped_swiglu(gate, up, gate_cap=self.gate_softcap, up_cap=self.up_softcap)


class Inkling2Experts(spx.Module):
    """Stacked routed-expert softcapped SwiGLU MLPs supporting HF and vendor checkpoint formats.

    Accepts canonical Hugging Face checkpoints (``gate_up_proj`` / ``down_proj``)
    as well as Thinking Machines' raw checkpoints (interleaved BF16, MXFP8, and
    NVFP4 ``w13_weight*`` / ``w2_weight*`` tensors).
    """

    def __init__(
        self,
        config: Inkling2TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.gate_softcap = float(config.mlp_gate_softcap)
        self.up_softcap = float(config.mlp_up_softcap)
        self.fused_act_name = "situ"
        self.fused_act_params = (self.gate_softcap, self.up_softcap)
        self.gate_up_proj = ColumnParallelMoELinear(
            num_experts=config.n_routed_experts,
            in_features=config.hidden_size,
            out_features=2 * config.moe_intermediate_size,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.down_proj = RowParallelMoELinear(
            num_experts=config.n_routed_experts,
            in_features=config.moe_intermediate_size,
            out_features=config.hidden_size,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            use_bias=False,
            partition_manager=config.runtime_sharding_resolver,
            use_expert_tensor_mode=config.use_expert_tensor_mode,
            dtype=dtype,
            param_dtype=param_dtype,
        )
        self.act_fn = Inkling2SoftcappedSwiGLU(config)

    @property
    def reform_param(self) -> dict[str, tp.Any]:
        """Checkpoint conversion rules for canonical HF and vendor BF16/MXFP8/NVFP4 experts."""
        cfg = self.config

        def _canonical_gate_up_in(x):
            return tp_pack_expert_gate_up(x, config=cfg)

        def _canonical_gate_up_out(x):
            return tp_unpack_expert_gate_up(x, config=cfg)

        def _raw_bf16_w13_in(x):
            return tp_pack_expert_gate_up(deinterleave_inkling2_gate_up(x), config=cfg)

        def _mxfp8_w13_in(weight, scale):
            return tp_pack_expert_gate_up(dequantize_inkling2_experts(weight, scale, deinterleave=True), config=cfg)

        def _nvfp4_w13_in(weight, scale, amax, denom):
            deq = dequantize_inkling2_experts(weight, scale, amax, denom, deinterleave=True)
            return tp_pack_expert_gate_up(deq, config=cfg)

        def _mxfp8_w2_in(weight, scale):
            return transpose_expert_3d(dequantize_inkling2_experts(weight, scale, deinterleave=False))

        def _nvfp4_w2_in(weight, scale, amax, denom):
            return transpose_expert_3d(dequantize_inkling2_experts(weight, scale, amax, denom, deinterleave=False))

        def _unimplemented_quant_export(tensor):
            del tensor
            raise NotImplementedError("Exporting EasyDeL experts to raw quantized vendor layouts is not supported.")

        return {
            "gate_up_proj$": {
                "splits": [{"name": "gate_up_proj.weight", "spliter": _canonical_gate_up_in}],
                "inverse_spliter": _canonical_gate_up_out,
            },
            "down_proj$": {
                "splits": [{"name": "down_proj.weight", "spliter": transpose_expert_3d}],
                "inverse_spliter": transpose_expert_3d,
            },
            "w13_weight$": {
                "splits": [{"name": "gate_up_proj.weight", "spliter": _raw_bf16_w13_in}],
                "inverse_spliter": lambda x: interleave_inkling2_gate_up(_canonical_gate_up_out(x)),
            },
            "w2_weight$": {
                "splits": [{"name": "down_proj.weight", "spliter": transpose_expert_3d}],
                "inverse_spliter": transpose_expert_3d,
            },
            "gate_up_proj.weight$": {
                "sources": ("w13_weight", "w13_weight_scale"),
                "fuser": _mxfp8_w13_in,
                "inverse_fuser": _unimplemented_quant_export,
                "already_converted": True,
                "log_label": "Inkling2 MXFP8 gate/up experts",
            },
            "gate_up_proj.weight": {
                "sources": (
                    "w13_weight",
                    "w13_weight_scale",
                    "w13_weight_amax",
                    "w13_weight_outer_scale_denominator",
                ),
                "fuser": _nvfp4_w13_in,
                "inverse_fuser": _unimplemented_quant_export,
                "already_converted": True,
                "log_label": "Inkling2 NVFP4 gate/up experts",
            },
            "down_proj.weight$": {
                "sources": ("w2_weight", "w2_weight_scale"),
                "fuser": _mxfp8_w2_in,
                "inverse_fuser": _unimplemented_quant_export,
                "already_converted": True,
                "log_label": "Inkling2 MXFP8 down experts",
            },
            "down_proj.weight": {
                "sources": (
                    "w2_weight",
                    "w2_weight_scale",
                    "w2_weight_amax",
                    "w2_weight_outer_scale_denominator",
                ),
                "fuser": _nvfp4_w2_in,
                "inverse_fuser": _unimplemented_quant_export,
                "already_converted": True,
                "log_label": "Inkling2 NVFP4 down experts",
            },
        }

    def forward(
        self,
        hidden_states: Float[Array, "tokens hidden_dim"],
        group_sizes: Array,
        sorted_experts: Array | None = None,
    ) -> Array:
        gate_up = self.gate_up_proj(hidden_states, group_sizes, sorted_experts)
        gate, up = split_fused_gate_up_projection(gate_up, config=self.config)
        intermediate = softcapped_swiglu(gate, up, gate_cap=self.gate_softcap, up_cap=self.up_softcap)
        return self.down_proj(intermediate, group_sizes, sorted_experts)


class Inkling2TopKRouter(TopKRouter):
    """Float32 MoE router with persistent fp32 ``e_score_correction_bias``."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Inkling 2 float32 top-k router."""
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=precision,
            compute_dtype=jnp.float32,
            use_score_correction_bias=True,
            init_method="normal",
            init_kwargs={"stddev": config.initializer_range},
            rngs=rngs,
        )
        self.config = config


class Inkling2SparseMoeBlock(BaseMoeModule):
    """Inkling 2 sparse MoE block (bias-steered top-k routing, softcapped SwiGLU experts)."""

    def __init__(
        self,
        config: Inkling2TextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            lbl_coef=None,
            rzl_coef=None,
            routing_strategy=MoeRoutingStrategy.TOP_K,
            load_balancing_strategy=MoeLoadBalancingStrategy.STANDARD,
        )
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.route_scale = float(config.route_scale)
        self.scoring_func = config.scoring_func

        self.gate = Inkling2TopKRouter(config=config, precision=precision, rngs=rngs)
        self.experts = Inkling2Experts(
            config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
        )
        self.moe_hooks = MoeFusedHooks(
            normalize_gate_logits=lambda x: x,
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=config.n_routed_experts,
                score_fn=config.scoring_func,
                e_score_correction_bias=None,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=config.route_scale,
                norm_eps=1e-20,
            ),
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        hooks = self.moe_hooks.replace(
            select_hook=partial(
                moe_group_topk_select,
                n_routed_experts=self.config.n_routed_experts,
                score_fn=self.scoring_func,
                e_score_correction_bias=self.gate.e_score_correction_bias.value,
                n_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=self.route_scale,
                norm_eps=1e-20,
            ),
        )
        gate_cap = self.experts.gate_softcap
        up_cap = self.experts.up_softcap

        def ffn_activation(w0: Array, w1: Array) -> Array:
            return softcapped_swiglu(w0, w1, gate_cap=gate_cap, up_cap=up_cap)

        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            ffn_activation=ffn_activation,
            hooks=hooks,
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


# ---------------------------------------------------------------------------
# Decoder layers (single shared base + thin sliding / full / looped variants)
# ---------------------------------------------------------------------------


class _Inkling2BaseDecoderLayer(spx.Module):
    """Shared decoder-layer forward body for Inkling 2 sliding, full, and looped blocks."""

    # ``layer_idx`` only determines ``is_block_boundary`` and ``attention_input``
    # at init (both recorded explicitly), so homogeneous runs share one scan body.
    _spx_scan_safe_static_fields: tp.ClassVar[frozenset[str]] = frozenset({"layer_idx"})

    def _init_common_sublayers(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        *,
        num_attn_queries: int,
        self_attn: _Inkling2BaseAttention,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.is_block_boundary = (layer_idx % config.n_layers_per_attn_res_block) == 0
        self.attention_input = (
            BlockAttentionResidual(config.hidden_size, num_queries=num_attn_queries, rngs=rngs)
            if layer_idx > 0
            else None
        )
        self.mlp_input = BlockAttentionResidual(config.hidden_size, num_queries=1, rngs=rngs)
        self.self_attn = self_attn
        self.mlp = Inkling2SparseMoeBlock(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        self.post_attention_layernorm = Inkling2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.post_attention_convolution = _ScanSafeResidualShortConvolution(
            config.hidden_size, config.conv_kernel_size, layer_idx=layer_idx, conv_idx=2, config=config, rngs=rngs
        )
        self.post_mlp_convolution = _ScanSafeResidualShortConvolution(
            config.hidden_size, config.conv_kernel_size, layer_idx=layer_idx, conv_idx=3, config=config, rngs=rngs
        )

    def _prepare_attn_inputs(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array, ...],
        messages: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        raise NotImplementedError

    def _apply_mlp_message(self, hidden_states: Array, mlp_message: Array | None) -> Array:
        del mlp_message
        return hidden_states

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        block_states: Float[Array, "batch seq_len num_blocks hidden_dim"]
        | tuple[Array | PreNormalizedResidualBlock, ...],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_view: Inkling2CacheViewType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        conv_mask: Bool[Array, "batch seq_len"] | None = None,
        seq_idx: Int[Array, "batch seq_len"] | None = None,
        messages: Float[Array, "batch seq_len 4 hidden_dim"] | None = None,
        message_context: tuple[tuple[Array, ...], Array, int | Array] | None = None,
        log_scale_tau: Array | None = None,
        closed_block: PreNormalizedResidualBlock | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
    ) -> DecoderLayerOutput:
        dtype = hidden_states.dtype
        block_residual = hidden_states
        if messages is None and message_context is not None:
            messages = LoopMessageAttentionResidual.mix_layer_messages(*message_context)

        q_in, k_in, v_in, mlp_message = self._prepare_attn_inputs(hidden_states, block_states, messages)
        q_in_cast = q_in.astype(dtype)
        k_in_cast = q_in_cast if k_in is q_in else k_in.astype(dtype)
        v_in_cast = q_in_cast if v_in is q_in else (k_in_cast if v_in is k_in else v_in.astype(dtype))
        attn_out = self.self_attn(
            hidden_states=q_in_cast,
            key_hidden_states=k_in_cast,
            value_hidden_states=v_in_cast,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            log_scale_tau=log_scale_tau,
            output_attentions=output_attentions,
        )
        cache_view = attn_out.cache_view
        attn_hidden, cache_view = self.post_attention_convolution(
            attn_out.attention_output,
            cache_view=cache_view,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            cache_metadata=cache_metadata,
            output_dtype=jnp.float32,
        )

        residual = hidden_states = attn_hidden
        if self.is_block_boundary:
            if isinstance(block_states, tuple):
                boundary_block = (
                    closed_block
                    if closed_block is not None
                    else pre_normalize_residual_block(block_residual, eps=self.mlp_input.norm.eps)
                )
                block_states = (*block_states, boundary_block)
            else:
                block_states = jnp.concatenate([block_states, block_residual[..., None, :]], axis=-2)
        else:
            residual = hidden_states = block_residual.astype(jnp.float32) + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        hidden_states = self._apply_mlp_message(hidden_states, mlp_message)
        mlp_out, router_logits = self.mlp(self.post_attention_layernorm(hidden_states).astype(dtype))
        mlp_out, cache_view = self.post_mlp_convolution(
            mlp_out,
            cache_view=cache_view,
            conv_mask=conv_mask,
            seq_idx=seq_idx,
            cache_metadata=cache_metadata,
            output_dtype=jnp.float32,
        )
        final_hidden = checkpoint_name((residual + mlp_out).astype(dtype), "layer_output")
        return DecoderLayerOutput(
            hidden_states=final_hidden,
            attention_weight=attn_out.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=cache_view,
        )


class Inkling2SlidingDecoderLayer(_Inkling2BaseDecoderLayer):
    """Inkling 2 sliding-window decoder layer with block attention residuals and short convs."""

    attention_type = "sliding_attention"

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self._init_common_sublayers(
            config,
            layer_idx,
            num_attn_queries=1,
            self_attn=Inkling2SlidingAttention(
                config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.input_layernorm = Inkling2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _prepare_attn_inputs(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array, ...],
        messages: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        del messages
        if self.attention_input is not None:
            hidden_states = self.attention_input(block_states, hidden_states)[0]
        normed = self.input_layernorm(hidden_states)
        return normed, normed, normed, None


class Inkling2FullDecoderLayer(_Inkling2BaseDecoderLayer):
    """Inkling 2 full-attention decoder layer with separate Q/K/V block-residual queries and input norms."""

    attention_type = "full_attention"

    def __init__(
        self,
        config: Inkling2TextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self._init_common_sublayers(
            config,
            layer_idx,
            num_attn_queries=3,
            self_attn=Inkling2FullAttention(
                config, layer_idx=layer_idx, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.q_input_layernorm = Inkling2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_input_layernorm = Inkling2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_input_layernorm = Inkling2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _prepare_attn_inputs(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array, ...],
        messages: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        del messages
        if self.attention_input is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = self.attention_input(block_states, hidden_states)
        return self.q_input_layernorm(q_h), self.k_input_layernorm(k_h), self.v_input_layernorm(v_h), None


class _Inkling2LoopMessageGatesMixin:
    """Shared four-gate cross-pass controller setup for looped decoder layers."""

    def _init_message_gates(
        self,
        config: Inkling2LoopTextConfig,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> None:
        gate_kwargs = dict(
            hidden_size=config.hidden_size,
            gate_rank=config.loop_gate_rank,
            eps=config.rms_norm_eps,
            initializer_range=config.initializer_range,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self.q_message_gate = LoopMessageGate(**gate_kwargs)
        self.k_message_gate = LoopMessageGate(**gate_kwargs)
        self.v_message_gate = LoopMessageGate(**gate_kwargs)
        self.mlp_message_gate = LoopMessageGate(**gate_kwargs)

    def _apply_mlp_message(self, hidden_states: Array, mlp_message: Array | None) -> Array:
        if mlp_message is None:
            return hidden_states
        return self.mlp_message_gate(hidden_states, mlp_message)


class Inkling2LoopSlidingLoopDecoderLayer(_Inkling2LoopMessageGatesMixin, Inkling2SlidingDecoderLayer):
    """Looped sliding-window decoder layer with four cross-pass :class:`LoopMessageGate` controllers."""

    def __init__(
        self,
        config: Inkling2LoopTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self._init_message_gates(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _prepare_attn_inputs(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array | PreNormalizedResidualBlock, ...],
        messages: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        hidden_states = self.attention_input(block_states, hidden_states)[0]  # type: ignore[misc]
        if messages is None:
            normed = self.input_layernorm(hidden_states)
            return normed, normed, normed, None
        h_f32 = hidden_states.astype(jnp.float32)
        norm_h = self.q_message_gate.norm(h_f32)
        q_in = self.input_layernorm(self.q_message_gate(h_f32, messages[:, :, 0, :], normed_hidden_states=norm_h))
        k_in = self.input_layernorm(self.k_message_gate(h_f32, messages[:, :, 1, :], normed_hidden_states=norm_h))
        v_in = self.input_layernorm(self.v_message_gate(h_f32, messages[:, :, 2, :], normed_hidden_states=norm_h))
        return q_in, k_in, v_in, messages[:, :, 3, :]


class Inkling2LoopFullLoopDecoderLayer(_Inkling2LoopMessageGatesMixin, Inkling2FullDecoderLayer):
    """Looped full-attention decoder layer with four cross-pass :class:`LoopMessageGate` controllers."""

    def __init__(
        self,
        config: Inkling2LoopTextConfig,
        layer_idx: int,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            layer_idx=layer_idx,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        self._init_message_gates(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _prepare_attn_inputs(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array, ...],
        messages: Array | None,
    ) -> tuple[Array, Array, Array, Array | None]:
        q_h, k_h, v_h = self.attention_input(block_states, hidden_states)  # type: ignore[misc]
        mlp_msg = None
        if messages is not None:
            q_h = self.q_message_gate(q_h, messages[:, :, 0, :])
            k_h = self.k_message_gate(k_h, messages[:, :, 1, :])
            v_h = self.v_message_gate(v_h, messages[:, :, 2, :])
            mlp_msg = messages[:, :, 3, :]
        return self.q_input_layernorm(q_h), self.k_input_layernorm(k_h), self.v_input_layernorm(v_h), mlp_msg


# ---------------------------------------------------------------------------
# Normed token embeddings & Text models (full MPMD pipeline parallelism)
# ---------------------------------------------------------------------------


class Inkling2NormedEmbedding(Embed):
    """Token embedding table followed by :class:`Inkling2RMSNorm`."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            num_embeddings=num_embeddings,
            features=embedding_dim,
            embedding_init=jax.nn.initializers.normal(stddev=initializer_range),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.embed_norm = Inkling2RMSNorm(embedding_dim, eps=norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def forward(self, inputs: Array) -> Array:
        return self.embed_norm(super().forward(inputs))


def _resolve_conv_mask_and_seq_idx(
    mask_info: MaskInfo,
    attention_mask: Array | None,
    batch_size: int,
    seq_len: int,
    has_cache: bool,
) -> tuple[Array | None, Array | None]:
    """Derive per-token convolution padding mask and optional packed segment ids."""
    conv_mask: Array | None = None
    seq_idx: Array | None = None
    q_seg = getattr(mask_info, "_q_segment_ids", None)
    if q_seg is not None and q_seg.shape == (batch_size, seq_len):
        conv_mask = q_seg >= 0
        if not has_cache:
            seq_idx = q_seg.astype(jnp.int32)
    elif attention_mask is not None and attention_mask.ndim == 2:
        if attention_mask.shape[1] == seq_len:
            conv_mask = attention_mask.astype(jnp.bool_)
        elif attention_mask.shape[1] > seq_len:
            conv_mask = attention_mask[:, -seq_len:].astype(jnp.bool_)
    return conv_mask, seq_idx


@auto_pytree
class Inkling2ModelOutput(MoeModelOutput):
    """Multimodal backbone output extending :class:`MoeModelOutput` with image features."""

    image_hidden_states: Array | None = None


@register_module(TaskType.BASE_MODULE, config=Inkling2TextConfig, model_type="inkling2_text")
class Inkling2TextModel(EasyDeLBaseModule):
    """Inkling 2 flat MoE text decoder backbone with full SPMD and MPMD pipeline support."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_TEXT_KEY_RULES

    def __init__(
        self,
        config: Inkling2TextConfig,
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
        )
        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Inkling2NormedEmbedding(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                norm_eps=config.rms_norm_eps,
                initializer_range=config.initializer_range,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        self.layers = self._build_layers(config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

        final_layer_idx = max(0, config.num_hidden_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=config.num_hidden_layers):
            self.norm = Inkling2RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
            )
            self.final_input = BlockAttentionResidual(config.hidden_size, num_queries=1, rngs=rngs)

    def _build_layers(
        self,
        config: Inkling2TextConfig,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> nn.ModuleList:
        remat_sliding = auto_remat(
            Inkling2SlidingDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        remat_full = auto_remat(
            Inkling2FullDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            layer_cls = remat_sliding if config.is_sliding_layer(layer_idx) else remat_full
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                layers.append(
                    layer_cls(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        return layers

    def _stage_boundary_edge_sharding(self, hidden_states: Array) -> PartitionSpec | None:
        """Resolve a 2-axis ``(batch, seq)`` edge sharding compatible with both 3-D and 4-D stage outputs.

        Inkling 2 carries both ``hidden_states`` ``[B, S, H]`` and
        ``block_states`` ``[B, S, num_blocks, H]`` across pipeline stages.
        SpectraX applies the stage marker's ``sharding`` to every stage output
        with ``strict=True``, so restricting the edge spec to the shared
        leading ``(batch, seq)`` axes preserves DP/SP sharding while avoiding
        attempting to shard ``num_blocks`` along ``tp``.
        """
        spec = self._layer_stage_boundary_sharding(hidden_states)
        if spec is None:
            return None
        entries = tuple(spec)
        if len(entries) >= 2:
            return PartitionSpec(entries[0], entries[1])
        return spec

    def _mark_residual_stage_boundary(
        self,
        hidden_states: Array,
        block_states: Array | tuple[Array, ...],
        layer_idx: int,
        *,
        next_layer_idx: int | None = None,
    ) -> tuple[Array, Array | tuple[Array, ...]]:
        """Emit an ``sxstage_iter`` boundary over ``(hidden_states, block_states)`` when crossing PP stages."""
        total = len(self.layers)
        pp = self._pipeline_stage_count()
        nxt_idx = layer_idx + 1 if next_layer_idx is None else next_layer_idx
        if pp <= 1 or nxt_idx >= total:
            return hidden_states, block_states
        current = self._pipeline_logical_stage(layer_idx, total)
        nxt = self._pipeline_logical_stage(nxt_idx, total)
        if current != nxt:
            edge_sharding = self._stage_boundary_edge_sharding(hidden_states)
            hidden_states, block_states = spx.sxstage_iter(
                (hidden_states, block_states),
                stage=current,
                sharding=edge_sharding,
            )
        return hidden_states, block_states

    def create_cache_config(
        self,
        batch_size: int,
        max_length: int,
        pad_token_id: int | None = None,
    ) -> ConvKVCacheConfig:
        """Return the :class:`ConvKVCacheConfig` for this decoder."""
        return create_inkling2_cache_config(
            config=self.config,
            batch_size=batch_size,
            sequence_length=max_length,
            pad_token_id=pad_token_id,
        )

    def _cache_slot_physical_layer(self, slot_idx: int) -> int:
        """Return the physical decoder layer index that owns logical cache slot ``slot_idx``."""
        return int(slot_idx)

    def _prepare_forward_inputs(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None,
        attention_mask: Bool[Array, "batch seq_len"] | None,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"] | None,
        mode: common_types.RUNTIME_MODE_TYPES | None,
        past_key_values: Inkling2CacheType | None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")
        if inputs_embeds is None:
            with self._layer_stage_context(0, layers=self.layers):
                inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")

        batch_size, seq_len = inputs_embeds.shape[:2]
        is_ragged_mode = isinstance(cache_metadata, RaggedPagesMetadata) or (
            past_key_values is not None
            and any(v is not None and _is_ragged_cache(v, cache_metadata) for v in past_key_values.views)
        )
        if not is_ragged_mode and seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds max_position_embeddings ({self.config.max_position_embeddings})."
            )

        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        has_cache = any(v is not None for v in past_key_values.views)

        if is_ragged_mode:
            mask_info = None
            if mode is None:
                mode = common_types.MODE_DECODE if seq_len == 1 else common_types.MODE_PREFILL
            if position_ids is None:
                raw_pos = None
                if cache_metadata is not None:
                    raw_pos = getattr(cache_metadata, "position_ids", None)
                    if raw_pos is None:
                        raw_pos = getattr(cache_metadata, "positions", None)
                if raw_pos is not None:
                    pos_arr = jnp.asarray(raw_pos, dtype=jnp.int32)
                    if pos_arr.ndim == 1:
                        position_ids = jnp.broadcast_to(pos_arr[None, :seq_len], (batch_size, seq_len))
                    else:
                        position_ids = pos_arr[:, :seq_len]
                else:
                    position_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch_size, seq_len))
            elif position_ids.ndim == 1:
                position_ids = jnp.broadcast_to(position_ids[None, :seq_len], (batch_size, seq_len))
            return inputs_embeds, mask_info, position_ids, mode, past_key_values, None, None

        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )

        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if (seq_len == 1 and has_cache)
                else (common_types.MODE_PREFILL if has_cache else common_types.MODE_TRAIN)
            )

        if position_ids is None:
            if has_cache and past_key_values.views[0] is not None:
                kv0 = _extract_dense_kv_view(past_key_values.views[0])
                past_offset = kv0.indexes - kv0.starts
                position_ids = past_offset[:, None] + jnp.arange(seq_len, dtype=jnp.int32)[None, :]
            else:
                position_ids = mask_info.q_position_ids

        conv_mask, seq_idx = _resolve_conv_mask_and_seq_idx(mask_info, attention_mask, batch_size, seq_len, has_cache)
        return inputs_embeds, mask_info, position_ids, mode, past_key_values, conv_mask, seq_idx

    def _run_layer_range_scanned(
        self,
        start: int,
        stop: int,
        hidden_states: Array,
        block_states: tuple[PreNormalizedResidualBlock, ...],
        *,
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,
        cache_metadata: Inkling2CacheMetadataType | None,
        conv_mask: Bool[Array, "batch seq_len"] | None,
        seq_idx: Int[Array, "batch seq_len"] | None,
        log_scale_tau: Array | None,
        scan_kwargs: dict[str, tp.Any],
        message_context: tuple[tuple[Array, ...], Array, int] | None = None,
    ) -> tuple[Array, tuple[PreNormalizedResidualBlock, ...]]:
        """Execute ``self.layers[start:stop]`` by scanning maximal homogeneous non-boundary runs.

        Caller must have verified via :meth:`_layer_scan_trace` that caching,
        per-layer diagnostic outputs, and MPMD pipeline parallelism are inactive.
        """
        runs = _partition_homogeneous_layer_runs(self.layers, start, stop)

        def _scan_run(
            run_start: int,
            run_stop: int,
            cur_hidden: Array,
            cur_blocks: tuple[PreNormalizedResidualBlock, ...],
        ) -> Array:
            if message_context is None:

                def _body(decoder_layer, hs):
                    layer_out = decoder_layer(
                        hidden_states=hs,
                        block_states=cur_blocks,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=None,
                        cache_metadata=cache_metadata,
                        conv_mask=conv_mask,
                        seq_idx=seq_idx,
                        log_scale_tau=log_scale_tau,
                        output_attentions=False,
                        output_router_logits=False,
                    )
                    return layer_out.hidden_states

                return self.layers[run_start:run_stop].scan(
                    _body,
                    cur_hidden,
                    trace=False,
                    **scan_kwargs,
                )

            normed_prev, pass_msg_weights, loop_start_idx = message_context

            def _msg_body(decoder_layer, carry):
                hs, local_loop_idx = carry
                layer_out = decoder_layer(
                    hidden_states=hs,
                    block_states=cur_blocks,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=None,
                    cache_metadata=cache_metadata,
                    conv_mask=conv_mask,
                    seq_idx=seq_idx,
                    message_context=(normed_prev, pass_msg_weights, local_loop_idx),
                    log_scale_tau=log_scale_tau,
                    output_attentions=False,
                    output_router_logits=False,
                )
                return layer_out.hidden_states, local_loop_idx + 1

            out_hidden, _ = self.layers[run_start:run_stop].scan(
                _msg_body,
                (cur_hidden, jnp.asarray(run_start - loop_start_idx, dtype=jnp.int32)),
                trace=False,
                **scan_kwargs,
            )
            return out_hidden

        chain_grads = not is_inference_mode()
        for run_start, run_stop, scannable in runs:
            if scannable:
                hidden_states = _scan_run(run_start, run_stop, hidden_states, block_states)
                if chain_grads:
                    block_states = _chain_block_states(block_states)
                    if message_context is not None:
                        message_context = _chain_message_context(message_context)
                continue
            for layer_idx in range(run_start, run_stop):
                decoder_layer = self.layers[layer_idx]
                layer_msg_ctx = None
                if message_context is not None:
                    normed_prev, pass_msg_weights, loop_start_idx = message_context
                    layer_msg_ctx = (normed_prev, pass_msg_weights, layer_idx - loop_start_idx)
                layer_in = hidden_states
                closed_block = (
                    pre_normalize_residual_block(layer_in, eps=decoder_layer.mlp_input.norm.eps)
                    if decoder_layer.is_block_boundary
                    else None
                )
                layer_out = decoder_layer(
                    hidden_states=layer_in,
                    block_states=block_states,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=None,
                    cache_metadata=cache_metadata,
                    conv_mask=conv_mask,
                    seq_idx=seq_idx,
                    message_context=layer_msg_ctx,
                    log_scale_tau=log_scale_tau,
                    closed_block=closed_block,
                    output_attentions=False,
                    output_router_logits=False,
                )
                if chain_grads:
                    block_states = _chain_block_states(block_states)
                    if message_context is not None:
                        message_context = _chain_message_context(message_context)
                if closed_block is not None:
                    block_states = (*block_states, closed_block)
                hidden_states = layer_out.hidden_states

        return hidden_states, block_states

    def _finalize_hidden_states(
        self,
        block_states: Array | tuple[Array, ...],
        hidden_states: Array,
        output_dtype: jnp.dtype,
    ) -> Array:
        """Apply terminal block attention residual and final RMSNorm inside the terminal PP stage."""
        final_layer_idx = max(0, len(self.layers) - 1)
        with self._layer_stage_context(final_layer_idx, layers=self.layers):
            hidden_states = self.final_input(block_states, hidden_states)[0]
            hidden_states = checkpoint_name(self.norm(hidden_states).astype(output_dtype), "model_output")
        return hidden_states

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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: Inkling2CacheType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
    ) -> MoeModelOutput:
        inputs_embeds, mask_info, position_ids, mode, past_key_values, conv_mask, seq_idx = self._prepare_forward_inputs(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        output_router_logits = self.config.output_router_logits if output_router_logits is None else output_router_logits

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        with self._layer_stage_context(0, layers=self.layers):
            hidden_states = apply_logical_sharding(
                inputs_embeds,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        block_states: tuple[PreNormalizedResidualBlock, ...] = ()
        views = list(past_key_values.views)
        has_full_layers = any(not self.config.is_sliding_layer(i) for i in range(len(self.layers)))
        pp_stages = self._pipeline_stage_count()
        shared_log_scale_tau = (
            _compute_log_scale_tau(
                position_ids,
                alpha=self.config.log_scaling_alpha,
                n_floor=self.config.log_scaling_n_floor,
            )
            if (has_full_layers and pp_stages <= 1)
            else None
        )

        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=bool(output_hidden_states),
            output_attentions=bool(output_attentions),
            cache_views=views,
            extra=bool(output_router_logits),
        )
        if not trace_layers:
            hidden_states, block_states = self._run_layer_range_scanned(
                0,
                len(self.layers),
                hidden_states,
                block_states,
                mask_info=mask_info,
                position_ids=position_ids,
                mode=mode,
                cache_metadata=cache_metadata,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                log_scale_tau=shared_log_scale_tau,
                scan_kwargs=self._layer_scan_kwargs("text"),
            )
        else:
            stage_tau_cache: dict[int, Array] = {}

            def _layer_loop(decoder_layer, carry):
                hs, bs, ah, aa, ar, idx = carry
                if output_hidden_states:
                    ah = (*ah, hs)
                with self._layer_stage_context(idx, layers=self.layers):
                    layer_tau = shared_log_scale_tau
                    if layer_tau is None and not self.config.is_sliding_layer(idx):
                        stage_id = self._pipeline_logical_stage(idx, len(self.layers))
                        layer_tau = stage_tau_cache.get(stage_id)
                        if layer_tau is None:
                            layer_tau = _compute_log_scale_tau(
                                position_ids,
                                alpha=self.config.log_scaling_alpha,
                                n_floor=self.config.log_scaling_n_floor,
                            )
                            stage_tau_cache[stage_id] = layer_tau
                    closed_block = (
                        pre_normalize_residual_block(hs, eps=decoder_layer.mlp_input.norm.eps)
                        if decoder_layer.is_block_boundary
                        else None
                    )
                    layer_out = decoder_layer(
                        hidden_states=hs,
                        block_states=bs,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=views[idx],
                        cache_metadata=cache_metadata,
                        conv_mask=conv_mask,
                        seq_idx=seq_idx,
                        log_scale_tau=layer_tau,
                        closed_block=closed_block,
                        output_attentions=bool(output_attentions),
                        output_router_logits=bool(output_router_logits),
                    )
                views[idx] = layer_out.cache_view
                if closed_block is not None:
                    bs = (*bs, closed_block)
                hs = layer_out.hidden_states
                hs, bs = self._mark_residual_stage_boundary(hs, bs, idx)
                if output_attentions:
                    aa = (*aa, layer_out.attention_weight)
                if output_router_logits:
                    ar = (*ar, layer_out.router_logits)
                return hs, bs, ah, aa, ar, idx + 1

            hidden_states, block_states, all_hidden_states, all_attentions, all_router_logits, _ = self.layers.scan(
                _layer_loop,
                (hidden_states, block_states, all_hidden_states, all_attentions, all_router_logits, 0),
                trace=True,
                **self._layer_scan_kwargs("text"),
            )

        hidden_states = self._finalize_hidden_states(block_states, hidden_states, inputs_embeds.dtype)
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        next_cache = ConvKVCache(views=views) if isinstance(past_key_values, ConvKVCache) else HybridCache(views=views)
        return MoeModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            router_logits=all_router_logits,
        )

    def get_encoder(self):
        raise NotImplementedError("Inkling2TextModel is a decoder-only backbone and has no encoder.")

    def get_decoder(self):
        return self

    def get_lm_head(self):
        raise NotImplementedError("Base Inkling2TextModel has no language model head.")

    def get_embedding(self):
        return self.embed_tokens


def _inkling2_loop_cache_slot_physical_layer(text_config: Inkling2LoopTextConfig, slot_idx: int) -> int:
    """Map any logical cache slot (primary or extra loop pass) to its owning physical decoder layer."""
    idx = int(slot_idx)
    if idx < text_config.num_hidden_layers:
        return idx
    return text_config.loop_layer_index_start + ((idx - text_config.num_hidden_layers) % text_config.num_loop_layers)


def _inkling2_loop_unit_count(text_config: Inkling2LoopTextConfig) -> int:
    """Return the acyclic MPMD pipeline unit count: pre-loop + 1 looped core + post-loop."""
    return (
        int(text_config.loop_layer_index_start)
        + 1
        + int(text_config.num_hidden_layers - text_config.loop_layer_index_end)
    )


def _inkling2_loop_pipeline_layer_position(
    module: EasyDeLBaseModule,
    text_config: Inkling2LoopTextConfig,
    layer_idx: int,
) -> tuple[int, int]:
    """Map a physical layer index or virtual cache slot onto Inkling 2 Loop's acyclic MPMD pipeline units.

    Extra-pass virtual cache slots (``layer_idx >= num_hidden_layers``) are first
    resolved to their owning physical layer inside ``[loop_start, loop_end)`` so
    that MPMD cache allocation and ``pipeline_plan.py`` place them on the looped
    core's stage rather than on post-loop stages.
    """
    loop_start = text_config.loop_layer_index_start
    loop_end = text_config.loop_layer_index_end
    idx = _inkling2_loop_cache_slot_physical_layer(text_config, int(layer_idx))
    if idx < loop_start:
        unit = idx
    elif idx < loop_end:
        unit = loop_start
    else:
        unit = loop_start + 1 + (idx - loop_end)
    total_units = _inkling2_loop_unit_count(text_config)
    offset = int(getattr(module.config, "pipeline_layer_offset", 0) or 0)
    explicit_total = getattr(module.config, "pipeline_layer_total", None)
    resolved_total = int(explicit_total) if explicit_total else total_units
    return offset + unit, module._pipeline_effective_layer_total(resolved_total)


@register_module(TaskType.BASE_MODULE, config=Inkling2LoopTextConfig, model_type="inkling2_loop_text")
class Inkling2LoopTextModel(Inkling2TextModel):
    """Inkling 2 Loop text decoder repeating ``[loop_layer_index_start, loop_layer_index_end)``.

    Under MPMD pipeline parallelism (``pp > 1``), the entire looped core
    ``[loop_layer_index_start, loop_layer_index_end)`` and its cross-pass
    :attr:`message_input` are mapped to one atomic pipeline unit so every pass
    executes locally on a single stage rank with zero cyclic dependencies or
    cross-rank weight transfers.
    """

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = LOOP_FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_LOOP_TEXT_KEY_RULES

    def __init__(
        self,
        config: Inkling2LoopTextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        self._validate_mpmd_loop_units(config)
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        with self.assign_layer_stage(config.loop_layer_index_start, total_layers=config.num_hidden_layers):
            self.message_input = LoopMessageAttentionResidual(
                hidden_size=config.hidden_size,
                num_loop_layers=config.num_loop_layers,
                num_messages=4,
                rngs=rngs,
            )

    def _pipeline_loop_unit_count(self, config: Inkling2LoopTextConfig | None = None) -> int:
        """Number of acyclic pipeline units: pre-loop layers + 1 looped-core unit + post-loop layers."""
        cfg: Inkling2LoopTextConfig = self.config if config is None else config  # type: ignore[assignment]
        return _inkling2_loop_unit_count(cfg)

    def _validate_mpmd_loop_units(self, config: Inkling2LoopTextConfig) -> None:
        """Ensure logical PP stage count does not exceed the acyclic pipeline unit count."""
        mesh_shape = getattr(getattr(config, "mesh", None), "shape", None)
        try:
            physical_pp = int(mesh_shape["pp"])
        except (KeyError, TypeError, AttributeError):
            physical_pp = 1
        logical_pp = physical_pp * int(getattr(config, "pipeline_virtual_stages", 1) or 1)
        total_units = self._pipeline_loop_unit_count(config)
        if logical_pp > 1 and logical_pp > total_units:
            raise ValueError(
                f"Inkling2LoopTextModel keeps its looped core [{config.loop_layer_index_start}, "
                f"{config.loop_layer_index_end}) on a single pipeline stage, leaving {total_units} "
                f"acyclic pipeline units ({config.loop_layer_index_start} pre-loop + 1 loop core + "
                f"{config.num_hidden_layers - config.loop_layer_index_end} post-loop), which is fewer "
                f"than logical_pp={logical_pp}. Reduce pp/pipeline_virtual_stages or increase non-loop layers."
            )

    def _cache_slot_physical_layer(self, slot_idx: int) -> int:
        """Map both primary and extra-pass logical cache slots to their owning physical layer."""
        cfg: Inkling2LoopTextConfig = self.config  # type: ignore[assignment]
        return _inkling2_loop_cache_slot_physical_layer(cfg, slot_idx)

    def _pipeline_layer_position(self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Map physical layer indices into acyclic pipeline unit positions for MPMD."""
        del total_layers
        cfg: Inkling2LoopTextConfig = self.config  # type: ignore[assignment]
        return _inkling2_loop_pipeline_layer_position(self, cfg, layer_idx)

    def _build_layers(
        self,
        config: Inkling2LoopTextConfig,  # type: ignore[override]
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        precision: jax.lax.PrecisionLike,
        rngs: spx.Rngs,
    ) -> nn.ModuleList:
        remat_kw = dict(
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        layer_classes = {
            (False, False): auto_remat(Inkling2FullDecoderLayer, **remat_kw),
            (True, False): auto_remat(Inkling2SlidingDecoderLayer, **remat_kw),
            (False, True): auto_remat(Inkling2LoopFullLoopDecoderLayer, **remat_kw),
            (True, True): auto_remat(Inkling2LoopSlidingLoopDecoderLayer, **remat_kw),
        }
        layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            is_sliding = config.is_sliding_layer(layer_idx)
            is_loop = config.loop_layer_index_start <= layer_idx < config.loop_layer_index_end
            layer_cls = layer_classes[(is_sliding, is_loop)]
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                layers.append(
                    layer_cls(
                        config=config,
                        layer_idx=layer_idx,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        precision=precision,
                        rngs=rngs,
                    )
                )
        return layers

    @property
    def reform_param(self) -> dict[str, tp.Any]:
        """Merge vendor ``middle_cycle_cross_pass_*queries`` into ``message_input.query``."""
        return {
            "message_input.query$": {
                "sources": ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"),
                "fuser": merge_inkling2_loop_message_queries,
                "inverse_fuser": split_inkling2_loop_message_queries,
                "already_converted": True,
                "log_label": "Inkling2Loop cross-pass message queries",
            }
        }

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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: Inkling2CacheType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
    ) -> MoeModelOutput:
        inputs_embeds, mask_info, position_ids, mode, past_key_values, conv_mask, seq_idx = self._prepare_forward_inputs(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
        )
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        output_router_logits = self.config.output_router_logits if output_router_logits is None else output_router_logits

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        with self._layer_stage_context(0, layers=self.layers):
            hidden_states = apply_logical_sharding(
                inputs_embeds,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
        block_states: tuple[PreNormalizedResidualBlock, ...] = ()
        views = list(past_key_values.views)

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start
        has_full_layers = any(not self.config.is_sliding_layer(i) for i in range(len(self.layers)))
        pp_stages = self._pipeline_stage_count()
        shared_log_scale_tau = (
            _compute_log_scale_tau(
                position_ids,
                alpha=self.config.log_scaling_alpha,
                n_floor=self.config.log_scaling_n_floor,
            )
            if (has_full_layers and pp_stages <= 1)
            else None
        )

        trace_layers = self._layer_scan_trace(
            False,
            output_hidden_states=bool(output_hidden_states),
            output_attentions=bool(output_attentions),
            cache_views=views,
            extra=bool(output_router_logits),
        )
        if not trace_layers:
            scan_kwargs = self._layer_scan_kwargs("text")
            common_kw = dict(
                mask_info=mask_info,
                position_ids=position_ids,
                mode=mode,
                cache_metadata=cache_metadata,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
                log_scale_tau=shared_log_scale_tau,
                scan_kwargs=scan_kwargs,
            )
            hidden_states, block_states = self._run_layer_range_scanned(
                0, loop_start, hidden_states, block_states, **common_kw
            )
            pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
            num_pre_loop_blocks = len(pre_loop_block_states)
            pre_loop_closed_block = pre_normalize_residual_block(
                pre_loop_hidden_states, eps=self.layers[loop_start].mlp_input.norm.eps
            )

            # Pass 0 through the looped core (no cross-pass messages).
            hidden_states, block_states = self._run_layer_range_scanned(
                loop_start, loop_end, hidden_states, block_states, **common_kw
            )

            num_extra_passes = self.config.loop_num_passes - 1
            if num_extra_passes > 0:
                chain_grads = not is_inference_mode()
                cur_pre_blocks = block_states[:num_pre_loop_blocks] if chain_grads else pre_loop_block_states
                cur_pre_hidden = _chain_residual_grad(pre_loop_hidden_states) if chain_grads else pre_loop_hidden_states

                def _run_extra_pass(
                    carry: tuple[tuple[PreNormalizedResidualBlock, ...], Array],
                    pass_pre_blocks: tuple[PreNormalizedResidualBlock, ...],
                    pass_pre_hidden: Array,
                ) -> tuple[
                    tuple[tuple[PreNormalizedResidualBlock, ...], Array],
                    tuple[PreNormalizedResidualBlock, ...],
                    Array,
                ]:
                    prev_blocks, prev_hidden = carry
                    normed_prev, pass_msg_weights = self.message_input.prepare_pass_weights(prev_blocks, prev_hidden)
                    pass_hidden, pass_blocks = self._run_layer_range_scanned(
                        loop_start,
                        loop_end,
                        pass_pre_hidden,
                        pass_pre_blocks,
                        message_context=(normed_prev, pass_msg_weights, loop_start),
                        **common_kw,
                    )
                    next_pre_blocks = pass_blocks[:num_pre_loop_blocks]
                    next_pre_hidden = _chain_residual_grad(pass_pre_hidden) if chain_grads else pass_pre_hidden
                    return (pass_blocks[num_pre_loop_blocks + 1 :], pass_hidden), next_pre_blocks, next_pre_hidden

                pass_carry = (block_states[num_pre_loop_blocks + 1 :], hidden_states)
                has_active_core_dropout = mode == common_types.MODE_TRAIN and any(
                    layer.self_attn.dropout_prob > 0.0 and layer.self_attn.training
                    for layer in self.layers[loop_start:loop_end]
                )
                # ``ModuleList.scan(..., prefetch_axes=...)`` lowers via ``custom_vjp`` +
                # ``jax.closure_convert``, which cannot be nested inside an outer ``jax.lax.scan``
                # without leaking enclosing tracers. When FSDP weight prefetch is active, keep
                # inner ``ModuleList.scan`` prefetch across every pass instead of wrapping in an
                # outer pass scan.
                use_outer_pass_scan = (
                    num_extra_passes >= 2 and not has_active_core_dropout and not scan_kwargs.get("prefetch_axes")
                )
                if use_outer_pass_scan:
                    pass_carry, _ = jax.lax.scan(
                        lambda carry, _unused: (
                            _run_extra_pass(carry, cur_pre_blocks, cur_pre_hidden)[0],
                            None,
                        ),
                        pass_carry,
                        xs=None,
                        length=num_extra_passes,
                    )
                else:
                    for _ in range(num_extra_passes):
                        pass_carry, cur_pre_blocks, cur_pre_hidden = _run_extra_pass(
                            pass_carry, cur_pre_blocks, cur_pre_hidden
                        )

                final_core_blocks, hidden_states = pass_carry
                # ``loop_start`` is guaranteed to be a block boundary by Inkling2LoopTextConfig,
                # so slot ``num_pre_loop_blocks`` is always ``pre_loop_closed_block``.
                block_states = (*cur_pre_blocks, pre_loop_closed_block, *final_core_blocks)

            hidden_states, block_states = self._run_layer_range_scanned(
                loop_end, self.config.num_hidden_layers, hidden_states, block_states, **common_kw
            )
        else:
            stage_tau_cache: dict[int, Array] = {}

            def _run_layer(
                layer_idx: int,
                cache_slot: int,
                cur_hidden: Array,
                cur_blocks: tuple[PreNormalizedResidualBlock, ...],
                messages: Array | None,
                *,
                message_context: tuple[tuple[Array, ...], Array, int | Array] | None = None,
                closed_block_override: PreNormalizedResidualBlock | None = None,
            ):
                nonlocal all_hidden_states, all_attentions, all_router_logits
                decoder_layer = self.layers[layer_idx]
                if output_hidden_states:
                    all_hidden_states = (*all_hidden_states, cur_hidden)
                with self._layer_stage_context(layer_idx, layers=self.layers):
                    layer_tau = shared_log_scale_tau
                    if layer_tau is None and not self.config.is_sliding_layer(layer_idx):
                        stage_id = self._pipeline_logical_stage(layer_idx, len(self.layers))
                        layer_tau = stage_tau_cache.get(stage_id)
                        if layer_tau is None:
                            layer_tau = _compute_log_scale_tau(
                                position_ids,
                                alpha=self.config.log_scaling_alpha,
                                n_floor=self.config.log_scaling_n_floor,
                            )
                            stage_tau_cache[stage_id] = layer_tau
                    if closed_block_override is not None:
                        closed_block: PreNormalizedResidualBlock | None = closed_block_override
                    elif decoder_layer.is_block_boundary:
                        closed_block = pre_normalize_residual_block(cur_hidden, eps=decoder_layer.mlp_input.norm.eps)
                    else:
                        closed_block = None
                    layer_out = decoder_layer(
                        hidden_states=cur_hidden,
                        block_states=cur_blocks,
                        mask_info=mask_info,
                        position_ids=position_ids,
                        mode=mode,
                        cache_view=views[cache_slot],
                        cache_metadata=cache_metadata,
                        conv_mask=conv_mask,
                        seq_idx=seq_idx,
                        messages=messages,
                        message_context=message_context,
                        log_scale_tau=layer_tau,
                        closed_block=closed_block,
                        output_attentions=bool(output_attentions),
                        output_router_logits=bool(output_router_logits),
                    )
                views[cache_slot] = layer_out.cache_view
                if closed_block is not None:
                    cur_blocks = (*cur_blocks, closed_block)
                if output_attentions:
                    all_attentions = (*all_attentions, layer_out.attention_weight)
                if output_router_logits:
                    all_router_logits = (*all_router_logits, layer_out.router_logits)
                return layer_out.hidden_states, cur_blocks

            # Pre-loop layers (may cross PP stage boundaries between layers and into the loop core).
            for layer_idx in range(loop_start):
                hidden_states, block_states = _run_layer(layer_idx, layer_idx, hidden_states, block_states, None)
                hidden_states, block_states = self._mark_residual_stage_boundary(hidden_states, block_states, layer_idx)

            pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
            num_pre_loop_blocks = len(pre_loop_block_states)
            with self._layer_stage_context(loop_start, layers=self.layers):
                pre_loop_closed_block = pre_normalize_residual_block(
                    pre_loop_hidden_states, eps=self.layers[loop_start].mlp_input.norm.eps
                )

            # All passes through the looped core execute on a single pipeline stage.
            for layer_idx in range(loop_start, loop_end):
                hidden_states, block_states = _run_layer(
                    layer_idx,
                    layer_idx,
                    hidden_states,
                    block_states,
                    None,
                    closed_block_override=pre_loop_closed_block if layer_idx == loop_start else None,
                )

            for loop_idx in range(1, self.config.loop_num_passes):
                previous_block_states = block_states[num_pre_loop_blocks + 1 :]
                previous_hidden_states = hidden_states
                hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

                with self._layer_stage_context(loop_start, layers=self.layers):
                    normed_prev, pass_msg_weights = self.message_input.prepare_pass_weights(
                        previous_block_states, previous_hidden_states
                    )

                cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
                for loop_layer_idx, layer_idx in enumerate(range(loop_start, loop_end)):
                    hidden_states, block_states = _run_layer(
                        layer_idx,
                        layer_idx + cache_offset,
                        hidden_states,
                        block_states,
                        None,
                        message_context=(normed_prev, pass_msg_weights, loop_layer_idx),
                        closed_block_override=pre_loop_closed_block if layer_idx == loop_start else None,
                    )

            # Transition from looped core into post-loop layers (emits boundary iff stages differ).
            hidden_states, block_states = self._mark_residual_stage_boundary(
                hidden_states, block_states, loop_end - 1, next_layer_idx=loop_end
            )

            # Post-loop layers
            for layer_idx in range(loop_end, self.config.num_hidden_layers):
                hidden_states, block_states = _run_layer(layer_idx, layer_idx, hidden_states, block_states, None)
                hidden_states, block_states = self._mark_residual_stage_boundary(hidden_states, block_states, layer_idx)

        hidden_states = self._finalize_hidden_states(block_states, hidden_states, inputs_embeds.dtype)
        if output_hidden_states:
            all_hidden_states = (*all_hidden_states, hidden_states)

        next_cache = ConvKVCache(views=views) if isinstance(past_key_values, ConvKVCache) else HybridCache(views=views)
        return MoeModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            router_logits=all_router_logits,
        )


# ---------------------------------------------------------------------------
# Shared unpadded LM head mixin & CausalLM heads
# ---------------------------------------------------------------------------


def _make_unpadded_lm_head_class(unpadded_vocab_size: int) -> type[ColumnParallelLinear]:
    """Return a :class:`ColumnParallelLinear` subclass projecting to ``unpadded_vocab_size``."""

    class _Inkling2LMHead(ColumnParallelLinear):
        def __init__(self, in_features: int, out_features: int, **kwargs):
            del out_features
            super().__init__(in_features, unpadded_vocab_size, **kwargs)

    return _Inkling2LMHead


class _Inkling2UnpaddedLMHeadMixin:
    """Shared unpadded ``lm_head`` checkpoint rules, TP-aligned eSurge padding, and fp32 logit softcapping."""

    vocab_size: int
    unpadded_vocab_size: int
    _final_logit_softcapping: float

    @property
    def reform_param(self) -> dict[str, tp.Any]:
        """Unpad ``lm_head.weight`` on load and zero-pad back to ``vocab_size`` on export."""
        unpadded_v = self.unpadded_vocab_size
        padded_v = self.vocab_size
        return {
            "lm_head.weight$": {
                "splits": [
                    {
                        "name": "lm_head.weight",
                        "spliter": lambda w: unpad_inkling2_lm_head(w, unpadded_v),
                    }
                ],
                "inverse_spliter": lambda w: pad_inkling2_lm_head(w, padded_v),
            }
        }

    def apply_logit_cap(self, logits: Array) -> Array:
        """Promote LM logits to fp32, apply ``tanh(logits / cap) * cap``, and mask padded vocab columns."""
        out = logits.astype(jnp.float32)
        cap = self._final_logit_softcapping
        if cap > 0.0:
            out = jnp.tanh(out / cap) * cap
        raw_unpadded = getattr(self, "unpadded_vocab_size", None)
        if raw_unpadded is not None and int(out.shape[-1]) > int(raw_unpadded):
            valid_mask = jnp.arange(int(out.shape[-1]), dtype=jnp.int32) < int(raw_unpadded)
            out = jnp.where(valid_mask, out, jnp.asarray(-jnp.inf, dtype=out.dtype))
        return out

    def get_lm_logit_postprocess(self) -> tp.Callable[[Array], Array] | None:
        """Snapshot the fp32 softcapping + padded-vocab masking transform for split LM-head paths."""
        cap = float(self._final_logit_softcapping)
        raw_unpadded = getattr(self, "unpadded_vocab_size", None)
        unpadded_v = int(raw_unpadded) if raw_unpadded is not None else None

        def _postprocess(logits: Array) -> Array:
            out = logits.astype(jnp.float32)
            if cap > 0.0:
                out = jnp.tanh(out / cap) * cap
            if unpadded_v is not None and int(out.shape[-1]) > unpadded_v:
                valid_mask = jnp.arange(int(out.shape[-1]), dtype=jnp.int32) < unpadded_v
                out = jnp.where(valid_mask, out, jnp.asarray(-jnp.inf, dtype=out.dtype))
            return out

        return _postprocess

    def _resolve_esurge_tp_lm_head_pad_target(self) -> tuple[int, tp.Any, PartitionSpec, PartitionSpec] | None:
        """Return ``(padded_vocab, stage_mesh, weight_spec, bias_spec)`` when eSurge should TP-pad ``lm_head``.

        Normal init and HF/OCDBT checkpoint loading keep ``lm_head`` at
        ``unpadded_vocab_size`` (e.g. ``200058``). When serving under tensor
        parallelism where ``unpadded_vocab_size`` is indivisible by ``tp`` (forcing
        ``lm_head`` to replicate on every chip and disabling vocab-sharded local
        argmax) while ``vocab_size`` (e.g. ``201024``) divides ``tp`` cleanly,
        eSurge compatibility zero-pads ``lm_head`` to ``vocab_size``, shards it
        over the vocab TP axis, sets ``total_vocab_size = vocab_size`` on the
        compatible config, and masks padded columns ``>= unpadded_vocab_size`` to
        ``-inf``.
        """
        lm_head = getattr(self, "lm_head", None)
        if not isinstance(lm_head, ParallelLinear):
            return None
        weight_param = getattr(lm_head, "weight", None)
        if weight_param is None:
            return None
        weight_val = getattr(weight_param, "value", None)
        if not isinstance(weight_val, jax.Array) or int(weight_val.ndim) != 2:
            return None

        text_config = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        unpadded_v = int(self.unpadded_vocab_size)
        padded_v = int(self.vocab_size)
        if padded_v <= unpadded_v or int(weight_val.shape[1]) != unpadded_v:
            return None

        stage_mesh = getattr(getattr(weight_val, "sharding", None), "mesh", None)
        if stage_mesh is None:
            cfg_mesh = getattr(text_config, "mesh", None)
            stage_mesh = getattr(cfg_mesh, "jax_mesh", cfg_mesh)
        if stage_mesh is None or not hasattr(stage_mesh, "shape"):
            return None

        resolver = getattr(text_config, "runtime_sharding_resolver", None)
        vocab_axis: tp.Any = None
        if resolver is not None:
            try:
                spec = resolver.with_mesh(stage_mesh).resolve(
                    axes=[common_types.VOCAB],
                    mode=common_types.MODE_TRAIN,
                    shape=(padded_v,),
                )
                vocab_axis = spec[0] if len(spec) > 0 else None
            except Exception:
                vocab_axis = None
        else:
            paxis = getattr(text_config, "partition_axis", None)
            if paxis is not None:
                vocab_axis = getattr(paxis, "vocab_axis", None)
        if isinstance(vocab_axis, (tuple, list)):
            vocab_axis = vocab_axis[0] if len(vocab_axis) == 1 else None
        if not isinstance(vocab_axis, str) or vocab_axis not in stage_mesh.shape:
            return None

        tp_size = int(stage_mesh.shape[vocab_axis])
        if tp_size <= 1 or unpadded_v % tp_size == 0 or padded_v % tp_size != 0:
            return None

        hidden_dim = int(weight_val.shape[0])
        if resolver is not None:
            weight_spec = resolver.with_mesh(stage_mesh).resolve(
                axes=list(common_types.ColumnWise.axes),
                mode=common_types.MODE_TRAIN,
                shape=(hidden_dim, padded_v),
            )
            bias_spec = resolver.with_mesh(stage_mesh).resolve(
                axes=list(common_types.SRowWise.axes),
                mode=common_types.MODE_TRAIN,
                shape=(padded_v,),
            )
        else:
            weight_spec = PartitionSpec(None, vocab_axis)
            bias_spec = PartitionSpec(vocab_axis)
        return padded_v, stage_mesh, weight_spec, bias_spec

    def get_esurge_compatible_model(self, decoding_engine: str | None = None):
        """Return an eSurge-compatible model with TP-aligned ``lm_head`` when beneficial."""
        compatible, update_kwargs = self._esurge_target_attention(decoding_engine)
        pad_info = self._resolve_esurge_tp_lm_head_pad_target()
        if pad_info is None:
            if compatible:
                return self
            compat_graphdef = self.new_graphdef(**update_kwargs)
            return self.merge_module(compat_graphdef, self.graphstate, self.graphother)

        padded_v, stage_mesh, weight_spec, bias_spec = pad_info
        unpadded_v = int(self.unpadded_vocab_size)
        pad_cols = padded_v - unpadded_v

        merged_updates = dict(update_kwargs)
        merged_updates["recursive_update"] = True
        merged_updates["total_vocab_size"] = padded_v
        compat_graphdef = self.new_graphdef(**merged_updates)

        weight_sharding = NamedSharding(stage_mesh, weight_spec)

        @partial(jax.jit, out_shardings=weight_sharding)
        def _pad_weight(w: Array) -> Array:
            return jnp.pad(w, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0)

        padded_weight = _pad_weight(self.lm_head.weight.value)

        flat_state = self.graphstate.flatten()
        overlay_flat: dict[str, tp.Any] = {}
        for key in flat_state:
            suffix = key.split("/", 1)[-1]
            if suffix == "lm_head.weight":
                overlay_flat[key] = padded_weight
            elif suffix == "lm_head.bias" and self.lm_head.bias is not None and self.lm_head.bias.value is not None:
                bias_sharding = NamedSharding(stage_mesh, bias_spec)

                @partial(jax.jit, out_shardings=bias_sharding)
                def _pad_bias(b: Array) -> Array:
                    return jnp.pad(b, ((0, pad_cols),), mode="constant", constant_values=0)

                overlay_flat[key] = _pad_bias(self.lm_head.bias.value)

        updated_graphstate = self.graphstate.overlay(spx.State.from_flat(overlay_flat))
        return self.merge_module(compat_graphdef, updated_graphstate, self.graphother)

    @property
    def esurge_compatible_model(self):
        """Return an eSurge-compatible model with paged relative-bias attention and TP-aligned ``lm_head``."""
        return self.get_esurge_compatible_model()


@register_module(TaskType.CAUSAL_LM, config=Inkling2TextConfig, model_type="inkling2_text")
@register_module(TaskType.CAUSAL_LM, config=Inkling2Config, model_type="inkling2")
class Inkling2ForCausalLM(_Inkling2UnpaddedLMHeadMixin, BaseCausalLMModule[Inkling2TextModel, Inkling2TextConfig]):
    """Inkling 2 text model with unpadded softcapped language-modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "inkling2_text"
    _config_class = Inkling2TextConfig
    _auto_register = False

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_CAUSAL_LM_KEY_RULES

    def __init__(
        self,
        config: Inkling2TextConfig | Inkling2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        _base_model_class: type[Inkling2TextModel] = Inkling2TextModel,
    ):
        text_config = config.get_text_config() if isinstance(config, Inkling2Config) else config
        self._final_logit_softcapping = float(text_config.final_logit_softcapping)
        lm_head_vocab_size = int(getattr(text_config, "total_vocab_size", None) or text_config.unpadded_vocab_size)
        super().__init__(
            config=text_config,
            base_model_class=_base_model_class,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            tie_word_embeddings=False,
            logit_cap=None,
            router_aux_loss_coef=getattr(text_config, "router_aux_loss_coef", 0.0) or None,
            lm_head_name="lm_head",
            lm_head_bias=False,
            lm_head_kernel_init=jax.nn.initializers.normal(text_config.initializer_range),
            lm_head_class=_make_unpadded_lm_head_class(lm_head_vocab_size),
        )
        self.vocab_size = text_config.vocab_size
        self.unpadded_vocab_size = text_config.unpadded_vocab_size

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: Inkling2CacheType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        apply_lm_head: bool = True,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> MoeCausalLMOutput:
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


@register_module(TaskType.CAUSAL_LM, config=Inkling2LoopTextConfig, model_type="inkling2_loop_text")
@register_module(TaskType.CAUSAL_LM, config=Inkling2LoopConfig, model_type="inkling2_loop")
class Inkling2LoopForCausalLM(Inkling2ForCausalLM):
    """Inkling 2 Loop text model with unpadded softcapped language-modeling head."""

    _task_type = TaskType.CAUSAL_LM
    _model_type = "inkling2_loop_text"
    _config_class = Inkling2LoopTextConfig
    _auto_register = False

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = LOOP_FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_LOOP_CAUSAL_LM_KEY_RULES

    def __init__(
        self,
        config: Inkling2LoopTextConfig | Inkling2LoopConfig,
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
            _base_model_class=Inkling2LoopTextModel,
        )

    def _pipeline_layer_position(self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Match :class:`Inkling2LoopTextModel` acyclic MPMD unit positions for task-head stage placement."""
        del total_layers
        text_cfg = self.config.get_text_config() if isinstance(self.config, Inkling2Config) else self.config
        return _inkling2_loop_pipeline_layer_position(self, text_cfg, layer_idx)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Multimodal models & ConditionalGeneration heads (MPMD + process_encoder + gen)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Inkling2ExpandedImagePrompt:
    """Prompt with Inkling 2 image placeholders expanded for eSurge admission."""

    token_ids: list[int]
    token_types: np.ndarray
    spans: list[tuple[int, int]]
    features: list[tp.Any]


class Inkling2ImageExpander:
    """Expands ``image_token_id`` placeholders into merged-patch grids for eSurge admission."""

    def __init__(self, config: Inkling2Config) -> None:
        vision_cfg = config.get_vision_config()
        self.patch_size = int(vision_cfg.patch_size)
        self.spatial_merge_size = int(vision_cfg.spatial_merge_size)
        self.cell_size = self.patch_size * self.spatial_merge_size
        self.num_channels = int(vision_cfg.num_channels)
        self.image_token_id = int(config.image_token_id)

    def _prepare_image(self, image: tp.Any) -> tuple[np.ndarray, np.ndarray]:
        """Normalize and tile one ``[H, W, C]`` image into Inkling 2's 4-D merged-patch layout."""
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] != self.num_channels:
            raise ValueError(
                f"Expected a non-empty [H, W, {self.num_channels}] image array, got shape {arr.shape} and dtype {arr.dtype}."
            )
        if np.issubdtype(arr.dtype, np.integer):
            arr_f32 = (arr.astype(np.float32) / 255.0 - 0.5) * 2.0
        else:
            arr_f32 = arr.astype(np.float32, copy=False)

        height, width, channels = arr_f32.shape
        cell = self.cell_size
        n_merged_h = max(1, math.ceil(height / cell))
        n_merged_w = max(1, math.ceil(width / cell))
        padded_h = n_merged_h * cell
        padded_w = n_merged_w * cell
        if padded_h != height or padded_w != width:
            canvas = np.zeros((padded_h, padded_w, channels), dtype=np.float32)
            canvas[:height, :width, :] = arr_f32
        else:
            canvas = arr_f32

        patches = (
            canvas.reshape(n_merged_h, cell, n_merged_w, cell, channels)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_merged_h * n_merged_w, cell, cell, channels)
        )
        grid_thw = np.asarray([[1, n_merged_h, n_merged_w]], dtype=np.int32)
        return patches, grid_thw

    def expand(
        self,
        prompt_token_ids: tp.Sequence[int],
        images: tp.Sequence[tp.Any],
    ) -> Inkling2ExpandedImagePrompt:
        """Expand each ``image_token_id`` placeholder to match its merged patch grid."""
        from easydel.inference.esurge.multimodal.types import MultiModalFeature, PlaceholderRange

        placeholders = sum(1 for tok in prompt_token_ids if int(tok) == self.image_token_id)
        if placeholders != len(images):
            raise ValueError(f"Found {placeholders} image tokens but got {len(images)} images.")

        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        features: list[tp.Any] = []
        image_iter = iter(images)
        for tok in prompt_token_ids:
            tok_int = int(tok)
            if tok_int != self.image_token_id:
                ids.append(tok_int)
                continue
            patches, grid_thw = self._prepare_image(next(image_iter))
            num_tokens = int(patches.shape[0])
            start = len(ids)
            stop = start + num_tokens
            ids.extend([self.image_token_id] * num_tokens)
            spans.append((start, stop))
            features.append(
                MultiModalFeature.from_image(
                    patches,
                    grid_thw=grid_thw,
                    placeholder_range=PlaceholderRange(offset=start, length=num_tokens, modality="image"),
                )
            )
        token_types = np.full((len(ids),), -1, dtype=np.int64)
        return Inkling2ExpandedImagePrompt(
            token_ids=ids,
            token_types=token_types,
            spans=spans,
            features=features,
        )


@register_module(TaskType.VISION_LM, config=Inkling2Config, model_type="inkling2")
@register_module(TaskType.BASE_MODULE, config=Inkling2Config, model_type="inkling2")
class Inkling2Model(EasyDeLBaseModule):
    """Multimodal Inkling 2 backbone combining :class:`Inkling2VisionModel` and :class:`Inkling2TextModel`."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_VLM_MODEL_KEY_RULES

    def __init__(
        self,
        config: Inkling2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        _language_model_class: type[Inkling2TextModel] = Inkling2TextModel,
    ):
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        # Pin the vision tower to stage 0 so MPMD schedules execute vision
        # encoding on the same rank as text token embeddings before stage 0 -> 1.
        with self.assign_layer_stage(0, total_layers=config.text_config.num_hidden_layers):
            self.vision_tower = Inkling2VisionModel(
                config.vision_config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        self.language_model = _language_model_class(
            config.text_config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def get_image_features(
        self,
        pixel_values: Array,
        image_grid_thw: Array | np.ndarray,
    ) -> Array:
        """Encode image patches into LM-width token embeddings ``[num_image_tokens, text_hidden]``."""
        with self.language_model._layer_stage_context(0, layers=self.language_model.layers):
            return self.vision_tower(pixel_values=pixel_values, image_grid_thw=image_grid_thw).pooler_output

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        **kwargs,
    ) -> Array:
        """Embed text tokens and scatter vision features (computed or precomputed) at ``image_token_id``."""
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` must be provided when calling `compute_embedding`.")
        if image_features is not None and image_embeds is not None:
            raise ValueError("Specify at most one of `image_features` or `image_embeds`.")
        if image_features is None:
            image_features = image_embeds
        vocab_size = self.config.text_config.vocab_size
        image_token_id = self.config.image_token_id
        safe_ids = jnp.where(input_ids == image_token_id, 0, input_ids) if image_token_id >= vocab_size else input_ids
        with self.language_model._layer_stage_context(0, layers=self.language_model.layers):
            inputs_embeds = checkpoint_name(self.language_model.embed_tokens(safe_ids.astype("i4")), "embeddings")

            if image_features is None and pixel_values is not None:
                if image_grid_thw is None:
                    raise ValueError("`image_grid_thw` must be provided when `pixel_values` is given.")
                image_features = self.get_image_features(pixel_values, image_grid_thw)

            if image_features is not None:
                flat_features = image_features.reshape(-1, image_features.shape[-1]).astype(inputs_embeds.dtype)
                if image_features_valid_length is not None:
                    valid_mask = jnp.arange(flat_features.shape[0], dtype=jnp.int32) < jnp.asarray(
                        image_features_valid_length, dtype=jnp.int32
                    )
                    flat_features = jnp.where(valid_mask[:, None], flat_features, jnp.zeros_like(flat_features))
                inputs_embeds = BaseVisionLanguageModule.merge_multimodal_embeddings(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=flat_features,
                    placeholder_token_id=image_token_id,
                    multimodal_embeddings_valid_length=image_features_valid_length,
                )
        return inputs_embeds

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: Inkling2CacheType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
    ) -> Inkling2ModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of `input_ids` or `inputs_embeds`.")
        if image_features is not None and image_embeds is not None:
            raise ValueError("Specify at most one of `image_features` or `image_embeds`.")
        if image_features is None:
            image_features = image_embeds
        if (pixel_values is not None or image_features is not None) and input_ids is None:
            raise ValueError("`input_ids` must be provided when `pixel_values` or `image_features` is given.")

        if image_features is None and pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("`image_grid_thw` must be provided when `pixel_values` is given.")
            image_features = self.get_image_features(pixel_values, image_grid_thw)

        if inputs_embeds is None:
            inputs_embeds = self.compute_embedding(
                input_ids,
                image_features=image_features,
                image_features_valid_length=image_features_valid_length,
            )

        outputs = self.language_model(
            input_ids=None,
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
        return Inkling2ModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_hidden_states=image_features,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: Int[Array, "batch seq_len"],
        max_length: int,
        pad_token_id: int,
        starts: int | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
    ) -> dict[str, tp.Any]:
        """Prepare KV + short-conv cache and multimodal inputs for autoregressive generation."""
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            attention_mask=attention_mask,
        )
        model_inputs["pixel_values"] = pixel_values
        model_inputs["image_grid_thw"] = image_grid_thw
        model_inputs["image_features"] = image_features
        model_inputs["image_embeds"] = image_embeds
        model_inputs["image_features_valid_length"] = image_features_valid_length
        return model_inputs

    def update_inputs_for_generation(self, model_outputs, model_kwargs) -> dict[str, tp.Any]:
        """Advance decode state and drop first-step-only multimodal inputs."""
        model_kwargs = self.language_model.update_inputs_for_generation(model_outputs, model_kwargs)
        for key in ("pixel_values", "image_grid_thw", "image_features", "image_embeds", "image_features_valid_length"):
            model_kwargs.pop(key, None)
        return model_kwargs

    def get_encoder(self):
        return self.vision_tower

    def get_decoder(self):
        return self.language_model.get_decoder()

    def get_lm_head(self):
        raise NotImplementedError("Base Inkling2Model has no language model head.")

    def get_embedding(self):
        return self.language_model.get_embedding()


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Inkling2Config, model_type="inkling2")
class Inkling2ForConditionalGeneration(
    _Inkling2UnpaddedLMHeadMixin,
    BaseVisionLanguageModule[Inkling2Model, Inkling2Config],  # type: ignore[type-var]
):
    """Inkling 2 multimodal vision-language model with unpadded softcapped LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "inkling2"
    _config_class = Inkling2Config
    _auto_register = False
    _supports_video = False
    _uses_mrope = False

    _vision_tower_name = "vision_tower"
    _projector_name = "merger"
    _language_model_name = "language_model"
    loss_type = "ForCausalLM"

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_VLM_KEY_RULES

    def __init__(
        self,
        config: Inkling2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        _base_model_class: type[Inkling2Model] = Inkling2Model,
    ):
        text_config = config.get_text_config()
        self._final_logit_softcapping = float(text_config.final_logit_softcapping)
        super().__init__(
            config=config,
            base_model_class=_base_model_class,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            image_token_index=config.image_token_id,
            spatial_merge_size=config.vision_config.spatial_merge_size,
            router_aux_loss_coef=getattr(text_config, "router_aux_loss_coef", 0.0) or None,
            tie_word_embeddings=False,
            logit_cap=None,
            lm_head_name="lm_head",
            create_lm_head=False,
            lm_head_bias=False,
            lm_head_kernel_init=jax.nn.initializers.normal(text_config.initializer_range),
        )
        head_cls = ColumnParallelLinear
        if self._gradient_checkpointing_feature.should_checkpoint():
            head_cls = auto_remat(head_cls, **self._gradient_checkpointing_feature.get_config())

        lm_head_vocab_size = int(
            getattr(config, "total_vocab_size", None)
            or getattr(text_config, "total_vocab_size", None)
            or text_config.unpadded_vocab_size
        )

        def _build_unpadded_head():
            return head_cls(
                text_config.hidden_size,
                lm_head_vocab_size,
                dtype=dtype,
                param_dtype=param_dtype,
                use_bias=False,
                kernel_init=jax.nn.initializers.normal(text_config.initializer_range),
                precision=precision,
                rngs=rngs,
            )

        self.lm_head = self._create_task_head_on_last_stage(_build_unpadded_head)
        self.vocab_size = text_config.vocab_size
        self.unpadded_vocab_size = text_config.unpadded_vocab_size

    @property
    def vision_tower(self):
        return self.base_model.vision_tower

    @property
    def language_model(self):
        return self.base_model.language_model

    def esurge_image_expander_builder(self) -> Inkling2ImageExpander:
        """eSurge hook: build the scheduler-side image placeholder expander."""
        return Inkling2ImageExpander(self.config)

    def get_image_features(self, pixel_values: Array, image_grid_thw: Array | np.ndarray, **kwargs) -> Array:
        del kwargs
        return self.base_model.get_image_features(pixel_values, image_grid_thw)

    def compute_embedding(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        **kwargs,
    ) -> Array:
        return self.base_model.compute_embedding(
            input_ids,
            image_features=image_features,
            image_embeds=image_embeds,
            image_features_valid_length=image_features_valid_length,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            **kwargs,
        )

    def compute_embedding_with_info(
        self,
        input_ids: Int[Array, "batch seq_len"] | None,
        *,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        **kwargs,
    ):
        return self.base_model.compute_embedding_with_info(
            input_ids,
            image_features=image_features,
            image_embeds=image_embeds,
            image_features_valid_length=image_features_valid_length,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            **kwargs,
        )

    def prepare_inputs_for_generation(self, input_ids, max_length, pad_token_id, starts=None, **kwargs):
        return self.base_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=pad_token_id,
            starts=starts,
            **kwargs,
        )

    def update_inputs_for_generation(self, model_outputs, model_kwargs):
        return self.base_model.update_inputs_for_generation(model_outputs, model_kwargs)

    def forward(
        self,
        input_ids: Int[Array, "batch seq_len"] | None = None,
        pixel_values: Array | None = None,
        image_grid_thw: Array | np.ndarray | None = None,
        image_features: Array | None = None,
        image_embeds: Array | None = None,
        image_features_valid_length: Int[Array, ""] | int | None = None,
        attention_mask: Bool[Array, "batch seq_len"] | None = None,
        mask_info: MaskInfo | None = None,
        position_ids: Int[Array, "batch seq_len"] | None = None,
        mode: common_types.RUNTIME_MODE_TYPES | None = None,
        past_key_values: Inkling2CacheType | None = None,
        cache_metadata: Inkling2CacheMetadataType | None = None,
        apply_lm_head: bool = True,
        inputs_embeds: Float[Array, "batch seq_len hidden_dim"] | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        output_router_logits: bool | None = None,
        **kwargs,
    ) -> VLMCausalLMOutput:
        del kwargs
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            image_features=image_features,
            image_embeds=image_embeds,
            image_features_valid_length=image_features_valid_length,
            attention_mask=attention_mask,
            mask_info=mask_info,
            position_ids=position_ids,
            mode=mode,
            past_key_values=past_key_values,
            cache_metadata=cache_metadata,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
        )
        hidden_states = self.prepare_lm_head_inputs(outputs.last_hidden_state)
        lm_logits = self.compute_lm_logits(hidden_states) if apply_lm_head else None
        aux_loss = self.compute_router_aux_loss(outputs, attention_mask=attention_mask)
        return VLMCausalLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            last_hidden_state=hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            aux_loss=aux_loss,
            image_hidden_states=outputs.image_hidden_states,
        )


@register_module(TaskType.VISION_LM, config=Inkling2LoopConfig, model_type="inkling2_loop")
@register_module(TaskType.BASE_MODULE, config=Inkling2LoopConfig, model_type="inkling2_loop")
class Inkling2LoopModel(Inkling2Model):
    """Multimodal Inkling 2 Loop backbone combining :class:`Inkling2VisionModel` and :class:`Inkling2LoopTextModel`."""

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = LOOP_FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_LOOP_VLM_MODEL_KEY_RULES

    def __init__(
        self,
        config: Inkling2LoopConfig,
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
            _language_model_class=Inkling2LoopTextModel,
        )

    def _pipeline_layer_position(self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Match :class:`Inkling2LoopTextModel` acyclic MPMD unit positions for vision-tower placement."""
        del total_layers
        return _inkling2_loop_pipeline_layer_position(self, self.config.get_text_config(), layer_idx)  # type: ignore[arg-type]


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Inkling2LoopConfig, model_type="inkling2_loop")
class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    """Inkling 2 Loop multimodal vision-language model with unpadded softcapped LM head."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "inkling2_loop"
    _config_class = Inkling2LoopConfig
    _auto_register = False

    fp32_param_patterns: tp.ClassVar[tuple[str, ...]] = LOOP_FP32_PARAM_PATTERNS
    checkpoint_key_rules: tp.ClassVar[Inkling2KeyNormalizer] = INKLING2_LOOP_VLM_KEY_RULES

    def __init__(
        self,
        config: Inkling2LoopConfig,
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
            _base_model_class=Inkling2LoopModel,
        )

    def _pipeline_layer_position(self, layer_idx: int, total_layers: int) -> tuple[int, int]:
        """Match :class:`Inkling2LoopTextModel` acyclic MPMD unit positions for LM-head placement."""
        del total_layers
        return _inkling2_loop_pipeline_layer_position(self, self.config.get_text_config(), layer_idx)  # type: ignore[arg-type]


__all__ = [
    "INKLING2_CAUSAL_LM_KEY_RULES",
    "INKLING2_LOOP_CAUSAL_LM_KEY_RULES",
    "INKLING2_LOOP_TEXT_KEY_RULES",
    "INKLING2_LOOP_VLM_KEY_RULES",
    "INKLING2_LOOP_VLM_MODEL_KEY_RULES",
    "INKLING2_TEXT_KEY_RULES",
    "INKLING2_VISION_KEY_RULES",
    "INKLING2_VLM_KEY_RULES",
    "INKLING2_VLM_MODEL_KEY_RULES",
    "Inkling2BlockAttentionResidual",
    "Inkling2Cache",
    "Inkling2CacheConfig",
    "Inkling2CacheView",
    "Inkling2DynamicShortConvolution",
    "Inkling2ExpandedImagePrompt",
    "Inkling2Experts",
    "Inkling2ForCausalLM",
    "Inkling2ForConditionalGeneration",
    "Inkling2FullAttention",
    "Inkling2FullDecoderLayer",
    "Inkling2GatedOutputProjection",
    "Inkling2ImageExpander",
    "Inkling2KeyNormalizer",
    "Inkling2KeyValueProjection",
    "Inkling2L2Clip",
    "Inkling2LogScale",
    "Inkling2LogScaledL2Clip",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopFullLoopDecoderLayer",
    "Inkling2LoopMessageAttentionResidual",
    "Inkling2LoopMessageGate",
    "Inkling2LoopModel",
    "Inkling2LoopSlidingLoopDecoderLayer",
    "Inkling2LoopTextModel",
    "Inkling2Model",
    "Inkling2ModelOutput",
    "Inkling2NormedEmbedding",
    "Inkling2QueryProjection",
    "Inkling2RMSNorm",
    "Inkling2RelativePositionBias",
    "Inkling2ScaledL2Clip",
    "Inkling2ShortConvolution",
    "Inkling2SlidingAttention",
    "Inkling2SlidingDecoderLayer",
    "Inkling2SoftcappedSwiGLU",
    "Inkling2SparseMoeBlock",
    "Inkling2TextModel",
    "Inkling2TopKRouter",
    "Inkling2UnweightedRMSNorm",
    "Inkling2VisionAttention",
    "Inkling2VisionEmbeddings",
    "Inkling2VisionEncoderLayer",
    "Inkling2VisionMLP",
    "Inkling2VisionMerger",
    "Inkling2VisionModel",
    "Inkling2VisionModelOutput",
    "Inkling2VisionRotaryEmbedding",
    "apply_rotary_pos_emb_vision",
    "create_inkling2_cache_config",
    "deinterleave_inkling2_gate_up",
    "dequantize_inkling2_experts",
    "interleave_inkling2_gate_up",
    "merge_inkling2_loop_message_queries",
    "pad_inkling2_lm_head",
    "split_inkling2_loop_message_queries",
    "unpad_inkling2_lm_head",
]
