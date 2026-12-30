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

"""Qwen3Next model implementation for EasyDeL.

This module implements the Qwen3Next hybrid attention architecture, which combines:

- Full attention layers with sigmoid output gating and partial RoPE.
- Linear attention layers using GatedDeltaNet (a recurrent gated delta-rule
  state-space attention).
- Mixture-of-Experts feedforward blocks with both routed and (optionally)
  shared experts.

The hybrid layout interleaves linear-attention layers - which scale
linearly with sequence length and carry their state in a per-head
recurrent matrix - with periodic full-attention layers that retain the
expressive power of standard softmax attention. This gives long-context
prefill and decode at near-linear cost while preserving accuracy.

Performance notes (decode):
    - On TPU, single-token decode dispatches to a fused Pallas kernel
      (``GatedDeltaRuleOp.grouped_gdr_decode`` and
      ``GatedDeltaRuleOp.fused_conv_decode``) that performs the depthwise
      conv shift, gated-delta-rule recurrent update, and output gather
      inside VMEM in a single kernel launch. The fused decode path
      avoids materializing the 5-D intermediate state ratio between
      query/key heads and value heads (see commit 090a03b2 for the
      gather + compute + scatter consolidation).
    - The packed-batch ``apply_qwen3_next_packed_updates`` pipeline
      implements a single-token "fast lane" alongside a scan-based
      multi-token prefill path so mixed decode/prefill batches share one
      kernel launch per linear-attention layer.

Public surface:
    - :class:`Qwen3NextRMSNorm`, :class:`Qwen3NextMLP`,
      :class:`Qwen3NextMLPStack`, :class:`Qwen3NextSparseMoeBlock`,
      :class:`Qwen3NextFullAttention`, :class:`Qwen3NextLinearAttention`,
      :class:`Qwen3NextDecoderLayer` provide the per-layer building
      blocks.
    - :class:`Qwen3NextModel` is the transformer trunk.
    - :class:`Qwen3NextForCausalLM` is the causal-LM task wrapper and
      computes the routed-MoE auxiliary load-balancing loss.
"""

import math
import typing
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.loggings import get_logger
from ejkernel.types import MaskInfo  # pyright: ignore[reportMissingTypeStubs]
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec
from jaxtyping import Array, Bool, Float, Int
from spectrax import (
    PartitionAxis,
    apply_logical_sharding,
    common_types,
    nn,
    with_sharding_constraint,
)

from easydel.axis import resolve_attention_data_parallel_axis
from easydel.caching import (
    HybridCache,
    OperationsMetadata,
    RaggedPagesCache,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    RecurrentCacheView,
    RecurrentMetadata,
    TransformerCache,
    TransformerCacheView,
    TransformerMetadata,
)
from easydel.caching.shared_prefix import is_shared_prefix_recurrent_view
from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.factory import TaskType, register_module
from easydel.infra.mixins.looping import compute_loop_gate_stats, materialize_missing_loop_state
from easydel.infra.modeling_outputs import (
    AttentionLayerOutput,
    DecoderLayerOutput,
    MoeCausalLMOutput,
    MoeModelOutput,
)
from easydel.infra.sequence_packing import causal_depthwise_conv1d_sp, resolve_sp_halo_context
from easydel.infra.sequence_packing import normalize_packed_segment_ids as _normalize_packed_segment_ids
from easydel.infra.sharding import (
    RuntimeShardingResolver,
    coerce_runtime_sharding_resolver,
    inference_mode_single_token_rows,
    is_mpmd_mesh,
    mesh_axis_size,
    resolve_stage_mesh,
)
from easydel.infra.utils import ACT2FN, ArrayParam, blockwise_ffn, resolve_hybrid_remat_layer_cls
from easydel.layers import (
    BaseMoeModule,
    ColumnParallelLinear,
    Embed,
    FusedColumnLayout,
    FusedSegment,
    GatedMoEExperts,
    LoopGate,
    MoeLoadBalancingStrategy,
    MoeRoutingStrategy,
    RMSNormGated,
    RowParallelLinear,
    build_fused_gate_up_projection,
    gated_mlp_forward,
    interleave_segments_last_axis,
    interleaved_fusion_reform_param,
    keep_interleaved_segments_last_axis,
    split_fused_gate_up_projection,
    split_interleaved_segments_last_axis,
    tensor_parallel_axis,
    tensor_parallel_size,
    torch_deinterleave_segments_for_tp,
    torch_interleave_segments_for_tp,
    with_tp_last_axis_sharding,
)
from easydel.layers.attention import UnifiedAttention
from easydel.layers.linear_attention import (
    apply_conv_with_state,
    apply_mask_to_padding_states,
    can_fuse_column_linears,
    fused_column_projections_and_split,
)
from easydel.layers.linears import tp_sharded_column_linear, tp_sharded_column_matmul
from easydel.layers.norms import RMSNorm, lowfloats
from easydel.modules._base import BaseCausalLMModule
from easydel.operations import OperationMetadata, resolve_operation
from easydel.operations.kernels import (
    GatedDeltaRuleOp,
    GatedDeltaRuleOutput,
    RaggedGatedDeltaRule,
    ragged_causal_conv1d_head_sharded,
    reorder_conv_features_for_sharding,
)
from easydel.utils import is_inference_mode
from easydel.utils.helpers import check_bool_flag

from .qwen3_next_configuration import Qwen3NextConfig

logger = get_logger(__name__)


def l2norm_decode(
    x: Array,
    *,
    axis: int = -1,
    eps: float = 1e-6,
) -> Array:
    """Decode-time L2 normalisation that matches ejkernel's reference path.

    Recomputes ``x / sqrt(sum(x**2) + eps)`` along ``axis`` using
    :func:`jax.lax.rsqrt` so the numerics line up bit-for-bit with the
    Pallas-fused decode kernel inside ``ejkernel.GatedDeltaRuleOp``.
    Used outside the kernel by the python-side Q/K normalisation step
    that runs immediately before grouped GDR dispatch - keeping a
    single normalised representation prevents drift between the
    fast-path kernel and the fallback math.

    Args:
        x: Input tensor with the channel dim to be normalised at
            ``axis``.
        axis: Axis along which to compute the L2 norm.
        eps: Numerical-stability constant added inside the square
            root.

    Returns:
        Tensor with the same shape and dtype as ``x``, normalised
        along ``axis``.
    """
    inv_norm = jax.lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)
    return x * inv_norm


def _apply_tp_last_axis_sharding(x: Array, config: Qwen3NextConfig) -> Array:
    """Keep projection products local on the TP axis while residuals stay replicated.

    Thin wrapper around :func:`with_tp_last_axis_sharding` that consumes
    the Qwen3-Next config object directly. Used immediately after the
    Q/K/V matmul (and after the attention output merge) to pin the
    trailing channel axis to the tensor-parallel mesh axis so the next
    row-parallel projection can avoid an all-gather.
    """
    return with_tp_last_axis_sharding(x, config)


def _qwen3_next_tp_size(config: Qwen3NextConfig) -> int:
    """Return the tensor-parallel mesh size from the Qwen3-Next config."""
    return tensor_parallel_size(config)


# Backward-compatible aliases for the shared TP column-matmul helpers.
_qwen3_next_tp_sharded_column_matmul = tp_sharded_column_matmul
_qwen3_next_tp_sharded_column_linear = tp_sharded_column_linear


def _qwen3_next_local_head_count(heads: int, config: Qwen3NextConfig) -> int:
    """Return the static local head count after sanitized TP head sharding."""
    tp_size = _qwen3_next_tp_size(config)
    if tp_size <= 1 or heads % tp_size != 0:
        return heads
    return heads // tp_size


def _qwen3_next_grouped_gdr_prefill_is_local_valid(
    *,
    num_k_heads: int,
    num_v_heads: int,
    config: Qwen3NextConfig,
) -> bool:
    """Whether grouped-GDR prefill remains valid after local TP head sharding."""
    local_k_heads = _qwen3_next_local_head_count(num_k_heads, config)
    local_v_heads = _qwen3_next_local_head_count(num_v_heads, config)
    return local_k_heads > 0 and local_v_heads % local_k_heads == 0


def _qwen3_next_full_attention_layout(*, q_size: int, kv_size: int) -> FusedColumnLayout:
    """Build the fused ``[Q | K | V]`` column-parallel layout for full attention.

    Args:
        q_size: Number of output channels in the Q (or Q+gate) segment.
        kv_size: Number of output channels in each of the K and V segments.

    Returns:
        :class:`FusedColumnLayout` describing the three labelled segments
        used by checkpoint reform and split helpers in
        :class:`Qwen3NextFullAttention`.
    """
    return FusedColumnLayout(
        segments=(
            FusedSegment("q", q_size, "q_proj"),
            FusedSegment("k", kv_size, "k_proj"),
            FusedSegment("v", kv_size, "v_proj"),
        ),
        log_label="full-attention Q/K/V groups",
    )


@dataclass(frozen=True, slots=True)
class Qwen3NextLinearAttentionLayout:
    """Packed Qwen3-Next linear-attention checkpoint layout.

    Qwen3-Next's linear attention is not stock dense QKV: HF stores
    ``in_proj_qkv`` plus a separate ``in_proj_z``, while the packed runtime
    projection is ``[q | k | v | z]``. Beta/alpha are similarly packed as
    ``[b | a]``. This layout owns that checkpoint reform contract so the
    model body no longer carries ad-hoc fuser functions.
    """

    key_dim: int
    value_dim: int
    config: Qwen3NextConfig

    @property
    def qkvz_segment_sizes(self) -> tuple[int, int, int, int]:
        """Per-segment widths of the packed ``[q | k | v | z]`` projection.

        Returns:
            Tuple ``(key_dim, key_dim, value_dim, value_dim)`` matching the
            four channel groups in the packed runtime projection.
        """
        return (self.key_dim, self.key_dim, self.value_dim, self.value_dim)

    def split_projected_qkvz(self, projected_qkvz: Array) -> tuple[Array, Array]:
        """Split the packed runtime ``[q | k | v | z]`` projection.

        Uses the TP-aware interleaved-segment helpers when the layout was
        interleaved by the parallel projection (so each TP rank holds a
        contiguous slice of every segment); falls back to a vanilla
        :func:`jnp.split` when the helpers report a non-interleaved
        layout.

        Args:
            projected_qkvz: Packed projection output, shape ``(..., key_dim
                * 2 + value_dim * 2)``.

        Returns:
            Tuple ``(conv_input, z)`` where ``conv_input`` carries the
            ``[q | k | v]`` slice fed to the depthwise conv and ``z`` is
            the gate stream used by the gated RMSNorm.
        """
        conv_input = keep_interleaved_segments_last_axis(
            projected_qkvz,
            self.qkvz_segment_sizes,
            (0, 1, 2),
            config=self.config,
        )
        z_parts = split_interleaved_segments_last_axis(
            projected_qkvz,
            self.qkvz_segment_sizes,
            config=self.config,
        )
        if conv_input is None or z_parts is None:
            return tuple(jnp.split(projected_qkvz, [self.key_dim * 2 + self.value_dim], axis=-1))
        return conv_input, z_parts[3]

    def split_projected_qkvz_pre_sharded(self, projected_qkvz: Array) -> tuple[Array, Array]:
        """Split TP-interleaved ``[q | k | v | z]`` keeping ``conv_input`` in per-shard ``[Q_r | K_r | V_r]`` order.

        Performs a strictly shard-local slice with zero ICI collectives: each TP
        rank already holds ``[Q_r | K_r | V_r | Z_r]``, so slicing off ``Z_r``
        leaves ``conv_input`` ready for head-sharded depthwise conv1d and GDN
        without ``reorder_conv_features_for_sharding``.
        """
        tp_size = _qwen3_next_tp_size(self.config)
        conv_dim = self.key_dim * 2 + self.value_dim
        if (
            tp_size <= 1
            or self.key_dim % tp_size != 0
            or self.value_dim % tp_size != 0
            or int(projected_qkvz.shape[-1]) != conv_dim + self.value_dim
        ):
            conv_part, z_part = jnp.split(projected_qkvz, [conv_dim], axis=-1)
            return conv_part, z_part
        local_conv = conv_dim // tp_size
        local_z = self.value_dim // tp_size
        interleaved = jnp.reshape(projected_qkvz, (*projected_qkvz.shape[:-1], tp_size, local_conv + local_z))
        conv_local = jnp.reshape(interleaved[..., :local_conv], (*projected_qkvz.shape[:-1], conv_dim))
        z_local = jnp.reshape(interleaved[..., local_conv:], (*projected_qkvz.shape[:-1], self.value_dim))
        return (
            with_tp_last_axis_sharding(conv_local, self.config),
            with_tp_last_axis_sharding(z_local, self.config),
        )

    def split_projected_ba(self, projected_ba: Array, num_v_heads: int) -> tuple[Array, Array]:
        """Split the packed ``[beta | alpha]`` projection into its halves.

        Args:
            projected_ba: Packed beta/alpha projection output, shape
                ``(..., 2 * num_v_heads)``.
            num_v_heads: Number of value heads - half of the packed
                channel dimension.

        Returns:
            Tuple ``(beta, alpha)`` of per-value-head gating streams.
        """
        ba_parts = split_interleaved_segments_last_axis(
            projected_ba,
            (num_v_heads, num_v_heads),
            config=self.config,
        )
        if ba_parts is None:
            return tuple(jnp.split(projected_ba, [num_v_heads], axis=-1))
        return ba_parts

    def reform_param(self) -> dict[str, typing.Any]:
        """Build the HuggingFace -> EasyDeL checkpoint reform rules.

        Produces a mapping that fuses the HF tensors ``in_proj_qkv`` and
        ``in_proj_z`` into the runtime ``in_proj_qkvz`` projection (and
        analogously ``in_proj_b`` / ``in_proj_a`` into ``in_proj_ba``)
        while respecting the TP interleave imposed by the column-parallel
        projection layout. The inverse direction (EasyDeL -> HF) is
        provided via ``inverse_fuser`` callbacks so the same registry is
        usable for round-trip conversion.

        Returns:
            Dictionary keyed by EasyDeL parameter-name regexes whose
            values describe the fuser / inverse_fuser callables consumed
            by :class:`StateDictConverter`.
        """

        def _qkvz(torch, qkv, z):
            """Fuse HF ``in_proj_qkv`` + ``in_proj_z`` into TP-interleaved QKVZ.

            Splits the HF ``in_proj_qkv`` tensor along axis 0 into its
            Q/K/V slices and re-interleaves them with the ``in_proj_z``
            tensor along the channel axis so each TP rank ends up with a
            contiguous slice of every segment.
            """
            q, k, v = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=0)
            return torch_interleave_segments_for_tp(
                torch,
                (q, k, v, z),
                tp_size=_qwen3_next_tp_size(self.config),
            )

        def _qkvz_inverse(torch, qkvz):
            """Inverse of :func:`_qkvz` - split TP-interleaved QKVZ back to HF.

            Deinterleaves the runtime ``in_proj_qkvz`` tensor into the
            individual Q/K/V/Z segments and re-concatenates Q/K/V to
            reproduce HF's ``in_proj_qkv`` plus the original
            ``in_proj_z``.
            """
            z_dim = int(qkvz.shape[0]) - self.key_dim - self.key_dim - self.value_dim
            q, k, v, z = torch_deinterleave_segments_for_tp(
                torch,
                qkvz,
                (self.key_dim, self.key_dim, self.value_dim, z_dim),
                tp_size=_qwen3_next_tp_size(self.config),
            )
            return torch.cat((q, k, v), dim=0).contiguous(), z

        def _qkvz_native(qkv, z):
            """Fuse native EasyDeL split QKV/Z leaves into runtime QKVZ layout."""
            q, k, v = jnp.split(qkv, [self.key_dim, self.key_dim * 2], axis=-1)
            return interleave_segments_last_axis(
                (q, k, v, z),
                tp_size=_qwen3_next_tp_size(self.config),
            )

        def _ba_native(beta, alpha):
            """Fuse native EasyDeL split beta/alpha leaves into runtime BA layout."""
            return interleave_segments_last_axis(
                (beta, alpha),
                tp_size=_qwen3_next_tp_size(self.config),
            )

        reform_param = {
            "in_proj_qkvz.weight$": {
                "sources": ("in_proj_qkv.weight", "in_proj_z.weight"),
                "fuser": _qkvz,
                "inverse_fuser": _qkvz_inverse,
                "native_fuser": _qkvz_native,
                "log_label": "linear-attention qkv/z weight groups",
            },
        }
        reform_param.update(
            interleaved_fusion_reform_param(
                "in_proj_ba.weight",
                ("in_proj_b.weight", "in_proj_a.weight"),
                config=self.config,
                log_label="linear-attention beta/alpha weight groups",
            )
        )
        reform_param["in_proj_ba.weight$"]["native_fuser"] = _ba_native
        return reform_param


def _build_qwen3_next_linear_attention_fusion_reform_param(
    *,
    key_dim: int,
    value_dim: int,
    config: Qwen3NextConfig,
) -> dict[str, typing.Any]:
    """Build the linear-attention QKVZ/BA fusion reform-param dict.

    Thin shim that instantiates :class:`Qwen3NextLinearAttentionLayout`
    with the layer's per-segment widths and forwards to its
    :meth:`reform_param` so callers do not have to manage the layout
    object lifetime.

    Args:
        key_dim: Total key dimension (``num_k_heads * head_k_dim``).
        value_dim: Total value dimension (``num_v_heads * head_v_dim``).
        config: Owning :class:`Qwen3NextConfig` carrying TP and partition
            info needed by the layout helpers.

    Returns:
        Reform-param mapping suitable for merging into a layer's
        ``reform_param`` registry.
    """
    return Qwen3NextLinearAttentionLayout(
        key_dim=key_dim,
        value_dim=value_dim,
        config=config,
    ).reform_param()


def _build_qwen3_next_linear_attention_reform_param(
    *,
    key_dim: int,
    value_dim: int,
    config: Qwen3NextConfig,
    include_qkvz_fusion: bool,
) -> dict[str, typing.Any]:
    """Build the full linear-attention checkpoint reform-param dict.

    Combines the conv1d weight permutation rule (HF stores conv weights
    as ``[conv_dim, 1, kernel_size]``; EasyDeL wants
    ``[kernel_size, 1, conv_dim]``) with, optionally, the QKVZ/BA
    fusion rules from
    :func:`_build_qwen3_next_linear_attention_fusion_reform_param` when
    the layer uses the merged-split projection variant.

    Args:
        key_dim: Total key dimension (``num_k_heads * head_k_dim``).
        value_dim: Total value dimension (``num_v_heads * head_v_dim``).
        config: Owning :class:`Qwen3NextConfig`.
        include_qkvz_fusion: When ``True``, also include the QKVZ/BA
            packing rules; used only by the merged-split projection
            variant.

    Returns:
        Reform-param mapping consumed by :class:`StateDictConverter`.
    """

    def _conv1d_weight(tensor):
        """Permute HF conv1d weight ``[conv_dim, 1, k]`` into EasyDeL's ``[k, 1, conv_dim]``."""
        if include_qkvz_fusion:
            tp_size = _qwen3_next_tp_size(config)
            if tp_size > 1 and key_dim % tp_size == 0 and value_dim % tp_size == 0:
                import torch

                q, k, v = torch.split(tensor, (key_dim, key_dim, value_dim), dim=0)
                tensor = torch_interleave_segments_for_tp(torch, (q, k, v), tp_size=tp_size)
        tensor = tensor.permute(2, 1, 0)
        return tensor.contiguous()

    def _conv1d_weight_inverse(torch, kernel):
        out = kernel.permute(2, 1, 0).contiguous()
        if include_qkvz_fusion:
            tp_size = _qwen3_next_tp_size(config)
            if tp_size > 1 and key_dim % tp_size == 0 and value_dim % tp_size == 0:
                q, k, v = torch_deinterleave_segments_for_tp(torch, out, (key_dim, key_dim, value_dim), tp_size=tp_size)
                out = torch.cat((q, k, v), dim=0).contiguous()
        return out

    reform_param = {
        "conv1d.weight$": {
            "splits": [{"name": "conv1d.weight", "spliter": _conv1d_weight}],
            "inverse_spliter": _conv1d_weight_inverse,
        },
    }
    if include_qkvz_fusion:
        reform_param.update(
            _build_qwen3_next_linear_attention_fusion_reform_param(
                key_dim=key_dim,
                value_dim=value_dim,
                config=config,
            )
        )
    return reform_param


def _preserve_array_sharding(
    value: Array,
    *,
    partition_manager: RuntimeShardingResolver | None,
    partition_axis: PartitionAxis | None,
) -> Array:
    """Re-impose recurrent-state sharding constraints on a freshly built array.

    The grouped-decode fast path constructs new recurrent-state
    tensors outside the fused Pallas kernel (which usually owns the
    sharding) and therefore drops the partitioning that the rest of
    the pipeline expects. This helper re-applies the canonical
    recurrent-state sharding spec
    (``[BATCH, HEAD, EMPTY, EMPTY]`` under ``MODE_PREFILL``) using
    :func:`with_sharding_constraint`, mirroring the layout the kernel
    would have produced.

    No-ops gracefully when there is no resolver / mesh available
    (e.g. during unit tests with a single-device default mesh) so the
    same code path runs in both sharded and unsharded settings.

    Args:
        value: Array whose sharding should be re-imposed.
        partition_manager: Active sharding resolver, or ``None`` to
            skip.
        partition_axis: Active partition axis policy, or ``None`` to
            skip.

    Returns:
        ``value`` with the sharding constraint applied when possible,
        otherwise the input unchanged.
    """
    if partition_manager is None or partition_axis is None:
        return value

    mesh = resolve_stage_mesh(getattr(partition_manager, "mesh", None))
    if mesh is None:
        return value
    resolver = coerce_runtime_sharding_resolver(partition_manager, mesh=mesh)
    spec = resolver.resolve(
        axes=[common_types.BATCH, common_types.HEAD, common_types.EMPTY, common_types.EMPTY],
        mode=common_types.MODE_PREFILL,
        shape=value.shape,
    )
    return typing.cast(Array, with_sharding_constraint(value, spec, mesh=mesh))


def apply_grouped_single_step_gdr(
    query: Float[Array, "batch 1 num_k_heads head_dim"],
    key: Float[Array, "batch 1 num_k_heads head_dim"],
    value: Float[Array, "batch 1 num_v_heads value_dim"],
    beta: Float[Array, "batch 1 num_v_heads"],
    decay: Float[Array, "batch 1 num_v_heads"] | None,
    recurrent_state: Float[Array, "batch num_v_heads head_dim value_dim"],
    *,
    gdr_op: GatedDeltaRuleOp | None = None,
    use_qk_l2norm: bool = True,
) -> tuple[
    Float[Array, "batch 1 num_v_heads value_dim"],
    Float[Array, "batch num_v_heads head_dim value_dim"],
]:
    """Decode-only GDR step for Qwen's repeated-q/k head layout.

    Qwen linear attention stores one recurrent state per value head, but the
    query/key heads are shared across groups of value heads. This helper keeps
    the recurrent-state layout unchanged while avoiding materializing repeated
    q/k heads during single-token decode.

    On TPU, dispatches to a fused Pallas kernel that performs the entire
    grouped state update in VMEM without materializing the 5D intermediate.

    Args:
        query: Per-step query, shape ``(batch, 1, num_k_heads, head_dim)``.
        key: Per-step key, same shape as ``query``.
        value: Per-step value with one entry per value head,
            shape ``(batch, 1, num_v_heads, value_dim)``.
        beta: Per-step beta (write-strength), shape
            ``(batch, 1, num_v_heads)``.
        decay: Per-step decay factor, shape ``(batch, 1, num_v_heads)``
            or ``None`` for pure delta updates with no exponential decay.
        recurrent_state: Carried per-value-head state, shape
            ``(batch, num_v_heads, head_dim, value_dim)``.
        gdr_op: Optional :class:`GatedDeltaRuleOp` providing the fused
            Pallas decode kernel. When ``None``, falls back to the pure
            JAX reference path (slower but device-agnostic).
        use_qk_l2norm: When ``True`` (the default) the Q/K are
            L2-normalised channel-wise via :func:`l2norm_decode` before
            being handed to the kernel - matches the runtime numerics
            elsewhere in the model.

    Returns:
        Tuple ``(output, new_recurrent_state)`` where ``output`` has
        shape ``(batch, 1, num_v_heads, value_dim)`` in the original
        ``query`` dtype and ``new_recurrent_state`` has the same shape
        as the input ``recurrent_state``.

    Raises:
        ValueError: If ``num_v_heads`` is not divisible by ``num_k_heads``.
        RuntimeError: When the underlying kernel returns ``None`` for the
            attention output.
    """
    batch_size, _, num_k_heads, _head_dim = query.shape
    num_v_heads = value.shape[2]
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    expand_ratio = num_v_heads // num_k_heads

    if use_qk_l2norm:
        query = l2norm_decode(query, axis=-1, eps=1e-6)
        key = l2norm_decode(key, axis=-1, eps=1e-6)

    input_dtype = query.dtype
    q_2d = query[:, 0, :, :]  # [batch, num_k_heads, head_dim]
    k_2d = key[:, 0, :, :]
    v_grouped = value[:, 0, :, :].reshape(batch_size, num_k_heads, expand_ratio, -1)
    beta_grouped = beta[:, 0, :].reshape(batch_size, num_k_heads, expand_ratio)

    decay_grouped = decay[:, 0, :].reshape(batch_size, num_k_heads, expand_ratio) if decay is not None else None

    if gdr_op is not None:
        output, new_state = gdr_op.grouped_gdr_decode(
            query=q_2d,
            key=k_2d,
            value=v_grouped,
            beta=beta_grouped,
            decay=decay_grouped,
            recurrent_state=recurrent_state,
        )
    else:
        output, new_state = GatedDeltaRuleOp.grouped_gdr_decode_jax(
            query=q_2d,
            key=k_2d,
            value=v_grouped,
            beta=beta_grouped,
            decay=decay_grouped,
            recurrent_state=recurrent_state,
        )

    return (
        output.reshape(batch_size, 1, num_v_heads, -1).astype(input_dtype),
        new_state,
    )


QWEN3_NEXT_PACKED_PREFILL_BATCH_CAP = 8


def _apply_qwen3_next_depthwise_conv_sequence(
    inputs: Float[Array, "batch seq_len conv_dim"],
    kernel: Float[Array, "conv_dim d_conv"],
    *,
    output_dtype: jnp.dtype,
) -> Float[Array, "batch seq_len conv_dim"]:
    """Run a causal depthwise 1-D convolution over a dense sequence batch.

    Delegates to the registered ``"causal_conv1d"`` EasyDeL operation with
    float32 accumulation and fused SiLU activation so each output position
    depends only on current and prior input positions.

    This is used during the prefill phase of packed batching, where each
    request's tokens are laid out contiguously and can be processed as a
    standard sequence convolution rather than the incremental shift-and-convolve
    used in single-token decode.

    Args:
        inputs: Dense input sequences, shape ``[batch, seq_len, conv_dim]``.
        kernel: Depthwise conv kernel, shape ``[conv_dim, d_conv]``.
        output_dtype: Desired dtype for the output tensor.

    Returns:
        Convolution output with SiLU activation applied,
        shape ``[batch, seq_len, conv_dim]``.
    """
    target_dtype = jnp.dtype(output_dtype)
    conv_op = resolve_operation("causal_conv1d", runtime_dtype=target_dtype)
    conv_inputs = (
        inputs
        if jnp.dtype(inputs.dtype) == target_dtype
        else inputs.astype(jnp.promote_types(inputs.dtype, jnp.float32))
    )
    conv_output = conv_op(conv_inputs, kernel, activation="silu")
    return conv_output if jnp.dtype(conv_output.dtype) == target_dtype else conv_output.astype(target_dtype)


def _scatter_qwen3_next_selected_updates(
    base: Array,
    slots: Int[Array, "selected_slots"],
    valid: Bool[Array, "selected_slots"],
    updates: Array,
) -> Array:
    """Scatter selected row updates into a base array via sequential ``dynamic_update_slice``.

    Given a set of ``updates`` indexed by ``slots``, this function writes each
    valid update row into the corresponding slot position of ``base``. Invalid
    entries (where ``valid[i]`` is False) leave the base unchanged at that slot.

    Implementation uses ``jax.lax.fori_loop`` with per-slot
    ``dynamic_update_slice_in_dim`` calls, which translates to per-slot DMA
    writes on TPU. This is more efficient than the alternative dense approach
    of building a one-hot index matrix and performing a full tensordot scatter,
    which would incur O(chunk_size * num_slots * D) HBM traffic versus the
    O(chunk_size * D) traffic of the sequential approach.

    Args:
        base: The target array to scatter into, shape ``[num_slots, ...]``.
        slots: Integer indices indicating which row of ``base`` each update
            should be written to, shape ``[selected_slots]``.
        valid: Boolean mask indicating which updates are active,
            shape ``[selected_slots]``. When ``valid[i]`` is False, the
            existing row in ``base`` at ``slots[i]`` is preserved.
        updates: The update values to scatter, shape ``[selected_slots, ...]``.
            Must have the same trailing dimensions as ``base``.

    Returns:
        A new array with the same shape and dtype as ``base``, with valid
        updates written at the specified slot positions.
    """
    num_updates = slots.shape[0]

    def _scatter_one(i, acc):
        """``fori_loop`` body: write one update row into ``acc``.

        For iteration ``i``: reads ``slots[i]`` to find the destination
        row in ``acc``, ``valid[i]`` to decide whether to overwrite,
        and ``updates[i]`` for the new row contents. When the slot is
        not valid, the existing row at ``acc[slots[i]]`` is preserved
        (i.e. the write is a no-op for that position) so downstream
        code does not need a separate guard.

        Compiles to a per-slot ``dynamic_update_slice_in_dim`` plus a
        single ``where`` per row, which the XLA compiler folds into a
        DMA-friendly write pattern on TPU.
        """
        slot = slots[i]
        is_valid = valid[i]
        update_row = jax.lax.dynamic_index_in_dim(updates, i, axis=0, keepdims=False)
        existing_row = jax.lax.dynamic_index_in_dim(acc, slot, axis=0, keepdims=False)
        row = jnp.where(is_valid, update_row.astype(acc.dtype), existing_row)
        return jax.lax.dynamic_update_slice_in_dim(acc, row[None], slot, axis=0)

    return jax.lax.fori_loop(0, num_updates, _scatter_one, base)


def _finalize_qwen3_next_conv_state_from_combined(
    combined_inputs: Float[Array, "batch total_seq_len conv_dim"],
    total_lengths: Int[Array, "batch"],
    *,
    d_conv: int,
    output_dtype: jnp.dtype,
) -> Float[Array, "batch conv_dim d_conv"]:
    """Extract the trailing conv-state window from combined (prefix + new tokens) sequences.

    After running a full causal depthwise convolution over the concatenation of
    the old conv state prefix and new input tokens, the conv state for
    subsequent decode steps is the last ``d_conv`` positions of that combined
    sequence. This function extracts that trailing window for each slot using
    ``jax.lax.dynamic_slice``, vectorized over the batch axis via ``jax.vmap``.

    The dynamic_slice approach produces contiguous DMA reads per slot on TPU,
    which is more efficient than a ``take_along_axis`` gather that would
    require non-contiguous index lookups.

    The output is transposed from ``[d_conv, conv_dim]`` to
    ``[conv_dim, d_conv]`` to match the conv-state layout convention used
    throughout the codebase.

    Args:
        combined_inputs: Concatenated old-state prefix and new input tokens,
            shape ``[batch, total_seq_len, conv_dim]``. ``total_seq_len``
            equals ``d_conv + request_seq_len``.
        total_lengths: The effective length of each slot's combined sequence,
            shape ``[batch]``. Used to compute the start index of the trailing
            window as ``clip(total_lengths - d_conv, 0, ...)``.
        d_conv: The convolution kernel width (number of positions to retain).
        output_dtype: Desired dtype for the output conv state.

    Returns:
        Extracted conv states, shape ``[batch, conv_dim, d_conv]``.
    """
    conv_dim = combined_inputs.shape[2]
    max_seq = combined_inputs.shape[1]

    def _extract_one(row, length):
        """``vmap`` body: trailing ``d_conv`` window of one slot's combined input.

        For one slot, the new conv state is the last ``d_conv``
        positions of the (prefix + new tokens) sequence. This helper
        computes the start index as ``clip(length - d_conv, 0,
        max_seq - d_conv)`` so short slots stay anchored at the
        beginning of the buffer, then uses :func:`jax.lax.dynamic_slice`
        to read a contiguous ``[d_conv, conv_dim]`` chunk and
        transposes it to the canonical ``[conv_dim, d_conv]`` conv-
        state layout used by the rest of the pipeline.
        """
        start = jnp.clip(length - d_conv, 0, max_seq - d_conv)
        window = jax.lax.dynamic_slice(row, (start, 0), (d_conv, conv_dim))
        return window.T.astype(output_dtype)  # [conv_dim, d_conv]

    return jax.vmap(_extract_one)(combined_inputs, total_lengths)


def _apply_qwen3_next_packed_updates_unified(
    *,
    conv_states: Float[Array, "num_slots conv_dim d_conv"],
    recurrent_states: Float[Array, "num_slots num_v_heads head_dim value_dim"],
    conv_input: Float[Array, "batch seq_len conv_dim"],
    beta: Float[Array, "batch seq_len num_v_heads"],
    decay: Float[Array, "batch seq_len num_v_heads"],
    beta_raw: Float[Array, "batch seq_len num_v_heads"] | None = None,
    alpha_raw: Float[Array, "batch seq_len num_v_heads"] | None = None,
    A_log: Float[Array, "num_v_heads"] | None = None,
    dt_bias: Float[Array, "num_v_heads"] | None = None,
    kernel: Float[Array, "conv_dim d_conv"],
    query_start_loc: Int[Array, "num_slots_plus_1"],
    num_requests: Int[Array, ""],
    key_dim: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    expand_ratio: int,
    conv_output_dtype: jnp.dtype,
    gdr_op: GatedDeltaRuleOp,
    context_lens: Int[Array, "num_slots"] | None = None,
    spec_recurrent_commit: Int[Array, "2 num_slots"] | None = None,
) -> tuple[
    Float[Array, "num_slots conv_dim d_conv"],
    Float[Array, "num_slots num_v_heads head_dim value_dim"],
    Float[Array, "seq_len num_v_heads head_v_dim"],
]:
    """Unified packed update implementation with a single-token fast lane and scan-based prefill.

    This is the production implementation for packed-batch inference in
    Qwen3Next's linear-attention layers. It handles mixed decode (single-token)
    and prefill (multi-token) requests within a single packed batch, optimizing
    each case separately.

    **Single-token fast lane**: Slots with exactly one scheduled token are
    detected via ``single_slot_mask`` and processed in a single batched
    operation (no loop). The conv state is updated using
    ``GatedDeltaRuleOp.fused_conv_decode``, and the GDR recurrent update is
    applied in parallel across all single-token slots. This path is guarded
    by ``jax.lax.cond`` so it is skipped entirely when there are no
    single-token slots.

    **Scan-based prefill**: Multi-token slots are grouped into chunks of
    ``QWEN3_NEXT_PACKED_PREFILL_BATCH_CAP`` and processed via
    ``jax.lax.scan`` (rather than ``fori_loop``), which enables XLA to
    overlap computation and memory transfers more effectively. Each chunk:
    - Gathers per-slot tokens and prepends the conv-state prefix.
    - Runs a full causal depthwise convolution over the combined sequence.
    - Applies the chunked GDR recurrent update.
    - Collects updated conv and recurrent states as scan outputs.

    After the scan, all prefill state updates are scattered back to the
    slot arrays in a single pass using ``_scatter_qwen3_next_selected_updates``.

    Unlike the legacy implementation, this function does NOT carry the full
    state arrays through the scan body, reducing loop-carry overhead and
    improving TPU performance.

    Args:
        conv_states: Per-slot conv state, shape ``[num_slots, conv_dim, d_conv]``.
        recurrent_states: Per-slot recurrent state,
            shape ``[num_slots, num_v_heads, head_dim, value_dim]``.
        conv_input: Packed input, shape ``[batch, seq_len, conv_dim]``.
        beta: Gating coefficients, shape ``[batch, seq_len, num_v_heads]``.
        decay: Decay factors, shape ``[batch, seq_len, num_v_heads]``.
        kernel: Depthwise conv kernel, shape ``[conv_dim, d_conv]``.
        query_start_loc: Cumulative token offsets, length ``num_slots + 1``.
        num_requests: Scalar number of active requests.
        key_dim: Total key dimension.
        num_k_heads: Number of key/query heads.
        head_k_dim: Per-head key dimension.
        num_v_heads: Number of value heads.
        head_v_dim: Per-head value dimension.
        expand_ratio: Value-head expansion ratio.
        conv_output_dtype: Dtype for conv outputs.
        gdr_op: GatedDeltaRuleOp instance.

    Returns:
        A tuple of (updated conv_states, updated recurrent_states,
        token_outputs of shape ``[seq_len, num_v_heads, head_v_dim]``).
    """
    seq_len = conv_input.shape[1]
    d_conv = kernel.shape[1]
    num_slots = min(conv_states.shape[0], query_start_loc.shape[0] - 1)
    prefill_chunk_size = QWEN3_NEXT_PACKED_PREFILL_BATCH_CAP
    num_prefill_chunks = max((num_slots + prefill_chunk_size - 1) // prefill_chunk_size, 1)
    slot_ids = jnp.arange(num_slots, dtype=jnp.int32)
    starts = query_start_loc[:num_slots]
    scheduled_tokens = query_start_loc[1 : num_slots + 1] - query_start_loc[:num_slots]
    active_slots = (slot_ids < num_requests) & (scheduled_tokens > 0)
    single_slot_mask = active_slots & (scheduled_tokens == 1)
    multi_slot_mask = active_slots & (scheduled_tokens > 1)
    token_outputs = jnp.zeros((seq_len, num_v_heads, head_v_dim), dtype=jnp.float32)

    if num_slots == 0:
        return conv_states, recurrent_states, token_outputs

    candidate_conv_states, candidate_recurrent_states = conv_states, recurrent_states
    extra_slots = conv_states.shape[0] - num_slots
    candidate_count = extra_slots // num_slots if num_slots > 0 and extra_slots > 0 else 0
    has_spec_candidates = candidate_count > 0
    if has_spec_candidates and spec_recurrent_commit is not None:
        commit = jnp.asarray(spec_recurrent_commit, dtype=jnp.int32)
        raw_prefix = commit[1, :num_slots]
        commit_active = (commit[0, :num_slots] > 0) & (raw_prefix > 0) & (raw_prefix <= int(candidate_count))
        # Prefix-major candidate layout: base + prefix * num_slots + slot.
        candidate_rows = num_slots + (raw_prefix - 1) * num_slots + slot_ids
        safe_rows = jnp.clip(candidate_rows, 0, conv_states.shape[0] - 1)
        row_valid = commit_active & (candidate_rows < conv_states.shape[0])
        conv_states = conv_states.at[:num_slots].set(
            jnp.where(row_valid[:, None, None], conv_states[safe_rows], conv_states[:num_slots]).astype(
                conv_states.dtype
            )
        )
        recurrent_states = recurrent_states.at[:num_slots].set(
            jnp.where(
                row_valid[:, None, None, None],
                recurrent_states[safe_rows],
                recurrent_states[:num_slots],
            ).astype(recurrent_states.dtype)
        )
        candidate_conv_states, candidate_recurrent_states = conv_states, recurrent_states
    if context_lens is None:
        context_lens_i = scheduled_tokens
    else:
        context_lens_i = jnp.asarray(context_lens, dtype=jnp.int32)[:num_slots]
    context_before = context_lens_i - scheduled_tokens
    spec_slot_mask = jnp.zeros_like(active_slots)
    if has_spec_candidates:
        spec_slot_mask = (
            active_slots & (scheduled_tokens > 1) & (scheduled_tokens <= int(candidate_count)) & (context_before > 0)
        )

    prefix_conv_states = conv_states[:num_slots]
    prefix_recurrent_states = recurrent_states[:num_slots]
    safe_single_indices = jnp.clip(starts, 0, seq_len - 1)
    single_tokens = conv_input[0, safe_single_indices, :]

    def _apply_single_token_fast_lane(operand):
        """Single-token decode fast lane for the unified packed update.

        Applies the fused depthwise-conv decode + grouped GDR step in
        VMEM for the single-token slots in the packed batch, then
        scatters the per-slot conv-state and recurrent-state updates
        back into the bulk buffers without materializing the 5-D
        intermediate state. See module docstring for performance notes
        on the fused Pallas decode kernel.
        """
        token_outputs_i, conv_states_i, recurrent_states_i = operand
        shifted_conv_states, conv_output = GatedDeltaRuleOp.fused_conv_decode(
            conv_state=conv_states_i,
            new_tokens=single_tokens,
            kernel=kernel,
            output_dtype=conv_output_dtype,
        )
        query_single = conv_output[:, :key_dim].reshape(num_slots, 1, num_k_heads, head_k_dim)
        key_single = conv_output[:, key_dim : key_dim * 2].reshape(num_slots, 1, num_k_heads, head_k_dim)
        value_single = conv_output[:, key_dim * 2 :].reshape(num_slots, 1, num_v_heads, head_v_dim)
        beta_single = beta[0, safe_single_indices].reshape(num_slots, 1, num_v_heads)
        decay_single = decay[0, safe_single_indices].reshape(num_slots, 1, num_v_heads)

        single_query_mask = single_slot_mask[:, None, None, None]
        single_token_mask = single_slot_mask[:, None, None]
        query_single = jnp.where(single_query_mask, query_single, 0)
        key_single = jnp.where(single_query_mask, key_single, 0)
        value_single = jnp.where(single_query_mask, value_single, 0)
        beta_single = jnp.where(single_token_mask, beta_single, 0)
        decay_single = jnp.where(single_token_mask, decay_single, 0)

        if expand_ratio > 1:
            single_output, single_recurrent = apply_grouped_single_step_gdr(
                query=query_single,
                key=key_single,
                value=value_single,
                beta=beta_single,
                decay=decay_single,
                recurrent_state=recurrent_states_i,
                gdr_op=gdr_op,
            )
        else:
            gdr_single: GatedDeltaRuleOutput = gdr_op(
                query=query_single,
                key=key_single,
                value=value_single,
                beta=beta_single,
                decay=decay_single,
                recurrent_state=recurrent_states_i,
            )
            single_output = gdr_single.attention_outputs
            single_recurrent = gdr_single.recurrent_state

        if single_output is None:
            raise RuntimeError("Grouped delta rule did not return attention outputs.")
        conv_states_i = jnp.where(
            single_slot_mask[:, None, None],
            shifted_conv_states.astype(conv_states_i.dtype),
            conv_states_i,
        )
        recurrent_states_i = jnp.where(
            single_slot_mask[:, None, None, None],
            single_recurrent.astype(recurrent_states_i.dtype),
            recurrent_states_i,
        )
        token_outputs_i = token_outputs_i.at[safe_single_indices].add(
            jnp.where(single_token_mask, single_output[:, 0].astype(token_outputs_i.dtype), 0)
        )
        return token_outputs_i, conv_states_i, recurrent_states_i

    token_outputs, base_conv_states, base_recurrent_states = jax.lax.cond(
        jnp.any(single_slot_mask),
        _apply_single_token_fast_lane,
        lambda operand: operand,
        (token_outputs, prefix_conv_states, prefix_recurrent_states),
    )

    def _apply_spec_decode_windows(operand):
        """Step the spec-decode draft window for every candidate prefix.

        Conditional branch invoked when ``spec_slot_mask`` is non-empty.
        Iterates over the ``candidate_count`` draft positions, advancing
        a rolling ``(conv, recurrent)`` state per slot using
        :meth:`GatedDeltaRuleOp.fused_conv_decode` plus a manual
        single-step gated-delta-rule, stacking each intermediate state and
        writing all candidate rows with one ``dynamic_update_slice`` in the
        prefix-major ``base + prefix * num_slots + slot`` layout so that
        later acceptance/rejection can rewind to any prefix length.
        """
        token_outputs_i, conv_states_i, recurrent_states_i, candidate_conv_i, candidate_recurrent_i = operand
        rolling_conv = conv_states_i
        rolling_recurrent = recurrent_states_i
        stacked_conv: list[Array] = []
        stacked_recurrent: list[Array] = []

        for prefix_idx in range(candidate_count):
            prefix_pos = jnp.asarray(prefix_idx, dtype=jnp.int32)
            token_positions = starts + prefix_pos
            safe_positions = jnp.clip(token_positions, 0, seq_len - 1)
            prefix_valid = spec_slot_mask & (prefix_pos < scheduled_tokens)

            new_tokens = conv_input[0, safe_positions, :]
            shifted_conv_states, conv_output = GatedDeltaRuleOp.fused_conv_decode(
                conv_state=rolling_conv,
                new_tokens=new_tokens,
                kernel=kernel,
                output_dtype=conv_output_dtype,
            )
            query = conv_output[:, :key_dim].reshape(num_slots, 1, num_k_heads, head_k_dim)
            key = conv_output[:, key_dim : key_dim * 2].reshape(num_slots, 1, num_k_heads, head_k_dim)
            value = conv_output[:, key_dim * 2 :].reshape(num_slots, 1, num_v_heads, head_v_dim)
            beta_step = beta[0, safe_positions].reshape(num_slots, 1, num_v_heads)
            decay_step = decay[0, safe_positions].reshape(num_slots, 1, num_v_heads)

            query_mask = prefix_valid[:, None, None, None]
            token_mask = prefix_valid[:, None, None]
            query = jnp.where(query_mask, query, 0)
            key = jnp.where(query_mask, key, 0)
            value = jnp.where(query_mask, value, 0)
            beta_step = jnp.where(token_mask, beta_step, 0)
            decay_step = jnp.where(token_mask, decay_step, 0)

            # Advance the draft state with the EXACT same op the single-token
            # decode fast lane uses (`apply_grouped_single_step_gdr` / `gdr_op`),
            # not a hand-inlined formula. The op keeps bf16 activation inputs
            # separate from the recurrent cache dtype (normally fp32) and delegates
            # the grouped update to eJKernel's XLA implementation. A manual copy can
            # still lower with different operation ordering and produce
            # low-bit-different candidate states. Reusing the op makes each
            # candidate row bit-identical to sequentially decoding the accepted
            # prefix, which is what lets the cheap candidate-commit rewind be exact
            # (no replay forward needed). See `_apply_single_token_fast_lane` above.
            if expand_ratio > 1:
                step_output, step_recurrent = apply_grouped_single_step_gdr(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta_step,
                    decay=decay_step,
                    recurrent_state=rolling_recurrent,
                    gdr_op=gdr_op,
                )
            else:
                gdr_step: GatedDeltaRuleOutput = gdr_op(
                    query=query,
                    key=key,
                    value=value,
                    beta=beta_step,
                    decay=decay_step,
                    recurrent_state=rolling_recurrent,
                )
                step_output = gdr_step.attention_outputs
                step_recurrent = gdr_step.recurrent_state
            if step_output is None:
                raise RuntimeError("Grouped delta rule did not return attention outputs.")

            rolling_conv = jnp.where(
                prefix_valid[:, None, None],
                shifted_conv_states.astype(rolling_conv.dtype),
                rolling_conv,
            )
            rolling_recurrent = jnp.where(
                prefix_valid[:, None, None, None],
                step_recurrent.astype(rolling_recurrent.dtype),
                rolling_recurrent,
            )
            token_outputs_i = token_outputs_i.at[safe_positions].add(
                jnp.where(token_mask, step_output[:, 0].astype(token_outputs_i.dtype), 0)
            )
            stacked_conv.append(rolling_conv.astype(candidate_conv_i.dtype))
            stacked_recurrent.append(rolling_recurrent.astype(candidate_recurrent_i.dtype))

        candidate_conv_i = jax.lax.dynamic_update_slice_in_dim(
            candidate_conv_i, jnp.concatenate(stacked_conv, axis=0), num_slots, axis=0
        )
        candidate_recurrent_i = jax.lax.dynamic_update_slice_in_dim(
            candidate_recurrent_i, jnp.concatenate(stacked_recurrent, axis=0), num_slots, axis=0
        )

        conv_states_i = jnp.where(spec_slot_mask[:, None, None], rolling_conv, conv_states_i)
        recurrent_states_i = jnp.where(spec_slot_mask[:, None, None, None], rolling_recurrent, recurrent_states_i)
        return token_outputs_i, conv_states_i, recurrent_states_i, candidate_conv_i, candidate_recurrent_i

    # lax.cond traces both branches even when the runtime mask is all false.
    # Without candidate rows, the window branch has no prefix states to stack.
    if has_spec_candidates:
        token_outputs, base_conv_states, base_recurrent_states, candidate_conv_states, candidate_recurrent_states = (
            jax.lax.cond(
                jnp.any(spec_slot_mask),
                _apply_spec_decode_windows,
                lambda operand: operand,
                (
                    token_outputs,
                    base_conv_states,
                    base_recurrent_states,
                    candidate_conv_states,
                    candidate_recurrent_states,
                ),
            )
        )

    prefill_slot_mask = multi_slot_mask & ~spec_slot_mask
    packed_slots = jnp.where(
        prefill_slot_mask,
        size=num_prefill_chunks * prefill_chunk_size,
        fill_value=0,
    )[0].reshape(num_prefill_chunks, prefill_chunk_size)
    packed_valid = (
        jnp.arange(num_prefill_chunks * prefill_chunk_size, dtype=jnp.int32)
        < jnp.sum(prefill_slot_mask.astype(jnp.int32))
    ).reshape(num_prefill_chunks, prefill_chunk_size)
    prefill_offsets = jnp.arange(seq_len, dtype=jnp.int32)[None, :]

    empty_conv_updates = jnp.zeros(
        (prefill_chunk_size, prefix_conv_states.shape[1], d_conv),
        dtype=prefix_conv_states.dtype,
    )
    empty_recurrent_updates = jnp.zeros(
        (prefill_chunk_size, *prefix_recurrent_states.shape[1:]),
        dtype=prefix_recurrent_states.dtype,
    )

    def _prefill_chunk_step(
        token_outputs_i: Float[Array, "seq_len num_v_heads head_v_dim"],
        scan_inputs: tuple[Int[Array, "chunk"], Bool[Array, "chunk"]],
    ) -> tuple[
        Float[Array, "seq_len num_v_heads head_v_dim"],
        tuple[
            Float[Array, "chunk conv_dim d_conv"],
            Float[Array, "chunk num_v_heads head_dim value_dim"],
            Int[Array, "chunk"],
            Bool[Array, "chunk"],
        ],
    ]:
        """``jax.lax.scan`` body that prefills one prefill-chunk per step.

        Gathers the active slots for this chunk, prepends each slot's
        conv-state prefix to its packed token stream, runs the full
        causal depthwise conv + chunked gated-delta-rule update, and
        accumulates per-token outputs while emitting the updated
        ``(conv, recurrent)`` slices for downstream scatter. Dispatches
        between ``_apply_chunk`` and ``_skip_chunk`` based on the
        chunk's validity mask to keep dead chunks free of work.
        """
        chunk_slots, chunk_valid = scan_inputs

        def _apply_chunk(operand):
            """Run the conv + GDR prefill update for a non-empty chunk.

            Active branch of the chunk-validity ``lax.cond`` inside
            ``_prefill_chunk_step``. Constructs per-slot token windows,
            applies the depthwise conv with state-prefix concatenation,
            runs the chunked gated-delta-rule, and accumulates the
            resulting per-token outputs into ``token_outputs_j``.
            """
            token_outputs_j, chunk_slots_j, chunk_valid_j = operand
            chunk_starts = starts[chunk_slots_j]
            chunk_lengths = scheduled_tokens[chunk_slots_j]
            chunk_token_mask = chunk_valid_j[:, None] & (prefill_offsets < chunk_lengths[:, None])

            chunk_token_indices = chunk_starts[:, None] + prefill_offsets
            safe_chunk_indices = jnp.clip(chunk_token_indices, 0, seq_len - 1)
            chunk_inputs = conv_input[0, safe_chunk_indices, :]
            chunk_inputs = jnp.where(chunk_token_mask[:, :, None], chunk_inputs, 0)

            chunk_prefix = base_conv_states[chunk_slots_j].transpose(0, 2, 1)
            combined_inputs = jnp.concatenate([chunk_prefix, chunk_inputs], axis=1)
            conv_output = _apply_qwen3_next_depthwise_conv_sequence(
                combined_inputs,
                kernel,
                output_dtype=conv_output_dtype,
            )[:, d_conv:, :]

            query_prefill = conv_output[:, :, :key_dim].reshape(
                prefill_chunk_size,
                seq_len,
                num_k_heads,
                head_k_dim,
            )
            key_prefill = conv_output[:, :, key_dim : key_dim * 2].reshape(
                prefill_chunk_size,
                seq_len,
                num_k_heads,
                head_k_dim,
            )
            value_prefill = conv_output[:, :, key_dim * 2 :].reshape(
                prefill_chunk_size,
                seq_len,
                num_v_heads,
                head_v_dim,
            )

            beta_prefill = beta[0, safe_chunk_indices]
            decay_prefill = decay[0, safe_chunk_indices]

            prefill_query_mask = chunk_token_mask[:, :, None, None]
            prefill_beta_mask = chunk_token_mask[:, :, None]
            if expand_ratio > 1:
                query_prefill = jnp.repeat(query_prefill, expand_ratio, axis=2)
                key_prefill = jnp.repeat(key_prefill, expand_ratio, axis=2)
            query_prefill = jnp.where(prefill_query_mask, query_prefill, 0)
            key_prefill = jnp.where(prefill_query_mask, key_prefill, 0)
            value_prefill = jnp.where(prefill_query_mask, value_prefill, 0)
            beta_prefill = jnp.where(prefill_beta_mask, beta_prefill, 0)
            decay_prefill = jnp.where(prefill_beta_mask, decay_prefill, 0)

            chunk_recurrent_states = base_recurrent_states[chunk_slots_j]
            gdr_prefill: GatedDeltaRuleOutput = gdr_op(
                query=query_prefill,
                key=key_prefill,
                value=value_prefill,
                beta=beta_prefill,
                decay=decay_prefill,
                recurrent_state=chunk_recurrent_states,
            )
            prefill_outputs = jnp.where(
                prefill_query_mask,
                gdr_prefill.attention_outputs.astype(token_outputs_j.dtype),
                0,
            )
            token_outputs_j = token_outputs_j.at[safe_chunk_indices.reshape(-1)].add(
                prefill_outputs.reshape(-1, num_v_heads, head_v_dim)
            )

            updated_chunk_conv_states = _finalize_qwen3_next_conv_state_from_combined(
                combined_inputs,
                chunk_lengths + d_conv,
                d_conv=d_conv,
                output_dtype=base_conv_states.dtype,
            )
            updated_chunk_recurrent_states = gdr_prefill.recurrent_state.astype(base_recurrent_states.dtype)
            return token_outputs_j, (
                updated_chunk_conv_states,
                updated_chunk_recurrent_states,
                chunk_slots_j,
                chunk_valid_j,
            )

        def _skip_chunk(operand):
            """No-op branch of the chunk-validity ``lax.cond``.

            Emits zeroed conv and recurrent updates and passes
            ``token_outputs_j`` through unchanged so the scan's pytree
            shape stays consistent with the active branch.
            """
            token_outputs_j, chunk_slots_j, chunk_valid_j = operand
            return token_outputs_j, (
                empty_conv_updates,
                empty_recurrent_updates,
                chunk_slots_j,
                chunk_valid_j,
            )

        return jax.lax.cond(
            jnp.any(chunk_valid),
            _apply_chunk,
            _skip_chunk,
            (token_outputs_i, chunk_slots, chunk_valid),
        )

    def _run_prefill_scan(operand):
        """Drive the prefill scan and scatter results back to the slot pool.

        Active branch of the prefill-slot ``lax.cond``: kicks off
        ``jax.lax.scan(_prefill_chunk_step, ...)`` over the packed
        prefill chunks, then writes the per-chunk conv/recurrent
        updates back into the slot-indexed buffers via
        :func:`_scatter_qwen3_next_selected_updates`.
        """
        token_outputs_i, conv_states_i, recurrent_states_i = operand
        token_outputs_i, scan_outputs = jax.lax.scan(
            _prefill_chunk_step,
            token_outputs_i,
            (packed_slots, packed_valid),
        )

        chunk_conv_updates, chunk_recurrent_updates, chunk_slots, chunk_valid = scan_outputs
        flat_slots = chunk_slots.reshape(-1)
        flat_valid = chunk_valid.reshape(-1)
        conv_states_i = _scatter_qwen3_next_selected_updates(
            conv_states_i,
            flat_slots,
            flat_valid,
            chunk_conv_updates.reshape(-1, *chunk_conv_updates.shape[2:]),
        )
        recurrent_states_i = _scatter_qwen3_next_selected_updates(
            recurrent_states_i,
            flat_slots,
            flat_valid,
            chunk_recurrent_updates.reshape(-1, *chunk_recurrent_updates.shape[2:]),
        )
        return token_outputs_i, conv_states_i, recurrent_states_i

    token_outputs, final_prefix_conv_states, final_prefix_recurrent_states = jax.lax.cond(
        jnp.any(prefill_slot_mask),
        _run_prefill_scan,
        lambda operand: operand,
        (token_outputs, base_conv_states, base_recurrent_states),
    )

    out_conv_states = conv_states.at[:num_slots].set(final_prefix_conv_states)
    out_recurrent_states = recurrent_states.at[:num_slots].set(final_prefix_recurrent_states)
    if conv_states.shape[0] > num_slots:
        out_conv_states = out_conv_states.at[num_slots:].set(candidate_conv_states[num_slots:])
        out_recurrent_states = out_recurrent_states.at[num_slots:].set(candidate_recurrent_states[num_slots:])

    return out_conv_states, out_recurrent_states, token_outputs


def _qwen3_next_spec_window_prep(
    *,
    conv_states: Float[Array, "num_slots conv_dim d_conv"],
    conv_input: Float[Array, "batch seq_len conv_dim"],
    query_start_loc: Int[Array, "num_slots_plus_1"],
    context_lens: Int[Array, "num_slots"] | None,
    num_requests: Int[Array, ""],
    split_sizes: tuple[int, ...],
    use_head_sharded: bool,
    pre_sharded: bool = False,
    mesh=None,
    head_axis=None,
) -> tuple[Int[Array, "base_slots num_steps"], Bool[Array, "base_slots num_steps"], int, Array] | None:
    """Speculative-window metadata + candidate CONV block for the extra cache rows.

    eSurge stores live recurrent state in rows ``[0, max_num_reqs)``. When the
    runner allocates speculative candidate rows, they are laid out PREFIX-MAJOR:
    ``base + prefix_index * max_num_reqs + request_row``. Prefix index 0 is
    the state after the real decode token, index 1 after the first accepted
    draft, and so on.

    This helper computes the per-slot window token positions and validity mask
    (consumed by the fused ragged-GDN-plus-window-states operation, which
    produces the RECURRENT candidate blocks inside the main pass's shard_map
    region) and the candidate CONV blocks, which are pure data movement: the
    conv state after ``p`` window tokens is the trailing ``d_conv`` window of
    ``[state columns .. window tokens]``. When the head-sharded conv is active
    the persistent conv-state pool lives in the interleaved per-shard feature
    layout, so the window token columns are reordered into that layout first.

    Rows whose slot is not in this step's spec window receive copies of that
    slot's (unchanged) window-entry state. Those rows are dead data: a
    candidate row is only ever read by the commit gather at the top of a LATER
    step, and a commit is only queued for a request that went through a spec
    window in THIS step - which wrote its rows here. For the same reason the
    blocks are computed UNconditionally whenever candidate rows exist (no
    ``lax.cond``): a conditional would force the full state pool through the
    cond output every step, which costs more than the block computation, and
    non-spec windows in a speculative runner are rare.

    Returns:
        ``(safe_positions, step_valid, candidate_count, conv_block)`` - or
        ``None`` when the cache carries no candidate rows (non-speculative
        runners).
    """
    base_slots = query_start_loc.shape[0] - 1
    if base_slots <= 0:
        return None

    extra_slots = conv_states.shape[0] - base_slots
    if extra_slots <= 0:
        return None

    candidate_count = extra_slots // base_slots
    if candidate_count <= 0:
        return None

    seq_len = conv_input.shape[1]
    d_conv = conv_states.shape[-1]
    slot_ids = jnp.arange(base_slots, dtype=jnp.int32)
    starts = query_start_loc[:base_slots]
    scheduled_tokens = query_start_loc[1 : base_slots + 1] - starts
    if context_lens is None:
        context_lens_i = scheduled_tokens
    else:
        context_lens_i = jnp.asarray(context_lens, dtype=jnp.int32)[:base_slots]
    context_before = context_lens_i - scheduled_tokens
    active_slots = (slot_ids < num_requests) & (scheduled_tokens > 0)
    spec_slot_mask = (
        active_slots & (scheduled_tokens > 1) & (scheduled_tokens <= (candidate_count + 1)) & (context_before > 0)
    )

    step_ids = jnp.arange(candidate_count, dtype=jnp.int32)
    positions = starts[:, None] + step_ids[None, :]
    safe_positions = jnp.clip(positions, 0, seq_len - 1)
    step_valid = spec_slot_mask[:, None] & (step_ids[None, :] < scheduled_tokens[:, None])

    token_cols = conv_input[0, safe_positions]
    if use_head_sharded and not pre_sharded:
        # The persistent conv-state pool is stored in the interleaved
        # per-shard feature layout (see ragged_causal_conv1d_head_sharded);
        # bring the window token columns into the same layout.
        token_cols = reorder_conv_features_for_sharding(
            token_cols, split_sizes, int(mesh_axis_size(mesh, head_axis)), -1
        )
    combined_cols = jnp.concatenate(
        [conv_states[:base_slots], token_cols.transpose(0, 2, 1).astype(conv_states.dtype)],
        axis=2,
    )
    rolling_conv = conv_states[:base_slots]
    stacked_conv: list[Array] = []
    for prefix_idx in range(candidate_count):
        window_p = jax.lax.slice_in_dim(combined_cols, prefix_idx + 1, prefix_idx + 1 + d_conv, axis=2)
        rolling_conv = jnp.where(step_valid[:, prefix_idx][:, None, None], window_p, rolling_conv)
        stacked_conv.append(rolling_conv)
    candidate_conv_block = jnp.concatenate(stacked_conv, axis=0).astype(conv_states.dtype)

    return safe_positions, step_valid, candidate_count, candidate_conv_block


def _deinterleave_pre_sharded_conv_inputs(
    conv_input: Array,
    kernel: Array,
    split_sizes: tuple[int, int, int],
    tp_size: int,
) -> tuple[Array, Array]:
    """Convert TP-interleaved ``conv_input`` ``[B, S, C]`` and ``kernel`` ``[C, d_conv]`` to canonical ``[Q|K|V]``."""
    parts_in = split_interleaved_segments_last_axis(conv_input, split_sizes, tp_size=tp_size, apply_sharding=False)
    parts_k = split_interleaved_segments_last_axis(kernel.T, split_sizes, tp_size=tp_size, apply_sharding=False)
    if parts_in is not None and parts_k is not None:
        conv_input = jnp.concatenate(parts_in, axis=-1)
        kernel = jnp.concatenate(parts_k, axis=-1).T
    return conv_input, kernel


def _normalize_axis_key(axis: object | None) -> object | None:
    """Normalize a 1-element mesh-axis tuple (e.g. ``('tp',)``) to its scalar name."""
    if isinstance(axis, tuple) and len(axis) == 1:
        return axis[0]
    return axis


def _compute_single_token_slot_maps(
    *,
    query_start_loc: Array,
    num_requests: Array,
    packed_recurrent_state_indices: Array | None,
    packed_context_lens: Array | None,
    seq_len: int,
    num_pool_slots: int,
) -> tuple[Array, Array]:
    """Build per-token ``(token_slots, token_init)`` maps for single-token decode rows."""
    num_rows = int(query_start_loc.shape[0]) - 1
    row_ids = jnp.arange(num_rows, dtype=jnp.int32)
    starts = query_start_loc[:-1]
    lens = query_start_loc[1:] - starts
    if packed_recurrent_state_indices is None:
        row_slots = row_ids
    else:
        row_slots = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)[:num_rows]
    advance = (
        (row_ids < num_requests)
        & (lens == 1)
        & (starts >= 0)
        & (starts < seq_len)
        & (row_slots >= 0)
        & (row_slots < num_pool_slots)
    )
    if packed_context_lens is None:
        has_prefix = jnp.ones((num_rows,), dtype=jnp.bool_)
    else:
        ctx_i = jnp.asarray(packed_context_lens, dtype=jnp.int32).reshape(-1)[:num_rows]
        has_prefix = (ctx_i - lens) > 0
    tok = jnp.clip(starts, 0, seq_len - 1)
    dest = jnp.where(advance, tok, seq_len)
    token_slots = jnp.full((seq_len,), -1, dtype=jnp.int32).at[dest].set(row_slots, mode="drop")
    token_init = jnp.zeros((seq_len,), dtype=jnp.bool_).at[dest].set(has_prefix, mode="drop")
    return token_slots, token_init


def _precompute_single_token_slot_maps(
    config: Qwen3NextConfig,
    views: list | tuple | None,
    cache_metadata: object | None,
    *,
    batch_size: int,
    seq_len: int,
) -> tuple[Array, Array] | None:
    """Hoist identical per-layer single-token decode slot scatters once per model step."""
    if (
        not is_inference_mode()
        or not inference_mode_single_token_rows()
        or not bool(getattr(config, "use_ragged_gdr", True))
        or int(batch_size) != 1
        or int(seq_len) <= 0
        or cache_metadata is None
        or views is None
    ):
        return None

    packed_query_start_loc = getattr(cache_metadata, "query_start_loc", None)
    packed_num_seqs = getattr(cache_metadata, "num_seqs", None)
    packed_spec_recurrent_commit = getattr(cache_metadata, "spec_recurrent_commit", None)
    if (
        packed_query_start_loc is None
        or getattr(packed_query_start_loc, "ndim", 0) != 1
        or packed_num_seqs is None
        or packed_spec_recurrent_commit is not None
    ):
        return None

    pool_sizes = {
        int(v.conv_state.shape[0])
        for v in views
        if v is not None
        and getattr(v, "conv_state", None) is not None
        and getattr(v, "recurrent_state", None) is not None
    }
    if len(pool_sizes) != 1:
        return None
    num_pool_slots = next(iter(pool_sizes))
    query_start_loc = jnp.asarray(packed_query_start_loc, dtype=jnp.int32)
    num_rows = int(query_start_loc.shape[0]) - 1
    if num_rows <= 0 or num_pool_slots <= 0:
        return None

    num_requests = jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)[0]
    return _compute_single_token_slot_maps(
        query_start_loc=query_start_loc,
        num_requests=num_requests,
        packed_recurrent_state_indices=getattr(cache_metadata, "recurrent_state_indices", None),
        packed_context_lens=getattr(cache_metadata, "context_lens", None),
        seq_len=int(seq_len),
        num_pool_slots=num_pool_slots,
    )


def _qwen3_next_gpu_direct_pool_eligible(
    *,
    ragged_gdr_op: RaggedGatedDeltaRule,
    conv_input_dtype: jnp.dtype,
    conv_states_dtype: jnp.dtype,
    kernel_dtype: jnp.dtype,
    conv_output_dtype: jnp.dtype,
    recurrent_states_dtype: jnp.dtype,
    num_pool_slots: int,
    num_recurrent_pool_slots: int,
    num_rows: int,
) -> bool:
    """Whether GPU TileLang ragged conv1d + ragged GDN v2 can operate directly on the full state pools.

    Eliminates per-layer ``conv_states`` / ``recurrent_states`` gather+scatter on prefill
    and mixed steps when TileLang TVM-FFI is active on GPU. Narrow recurrent pools
    (``bf16``/``fp16``) larger than ``num_rows`` keep gather+scatter so prefill never
    upcasts unused pool slots to float32.
    """
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    if int(num_pool_slots) <= 0 or int(num_pool_slots) != int(num_recurrent_pool_slots):
        return False
    try:
        from ejkernel.callib import has_tilelang_ffi_support
    except Exception:
        return False
    if not has_tilelang_ffi_support():
        return False

    supported = (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
    if any(
        jnp.dtype(dt) not in supported
        for dt in (conv_input_dtype, conv_states_dtype, kernel_dtype, conv_output_dtype, recurrent_states_dtype)
    ):
        return False
    if jnp.dtype(recurrent_states_dtype) != jnp.dtype(jnp.float32) and int(num_pool_slots) > int(num_rows):
        return False

    gdr_meta = ragged_gdr_op.get_impl_metadata()
    gdr_cfg = gdr_meta.get_operation_config("ragged_gated_delta_rule_v2")
    cfg_platform = getattr(gdr_cfg, "platform", None)
    cfg_platform_key = str(getattr(cfg_platform, "value", cfg_platform or "")).strip().lower()
    if cfg_platform_key and cfg_platform_key not in {"auto", "jax"}:
        platform_key = cfg_platform_key
    else:
        meta_platform = getattr(gdr_meta, "platform", None)
        platform_key = str(getattr(meta_platform, "value", meta_platform or "auto")).strip().lower()
    if platform_key not in {"", "auto", "jax", "tilelang"}:
        return False
    return True


def _qwen3_next_fast_pallas_chunk_eligible(
    *,
    ragged_gdr_op: RaggedGatedDeltaRule,
    stage_mesh: object | None,
    head_axis: object | None,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    chunk_size: int,
    conv_output_dtype: jnp.dtype,
    recurrent_states_dtype: jnp.dtype,
) -> bool:
    """Whether the direct-DMA Pallas TPU chunk/decode GDN kernel will be selected.

    Shared by ``use_direct_pool`` (outer pool gather/scatter bypass) and
    ``use_fast_pallas_chunk`` (inner recurrent-scan prefill bypass) so both
    predicates stay aligned with ``_pallas_impl_fwd.py`` and
    ``pallas_gdn_chunk_prefill_supported``.
    """
    if jax.default_backend() != "tpu" or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    if int(chunk_size) not in (64, 128):
        return False
    if int(head_k_dim) != 128 or int(head_v_dim) != 128:
        return False
    if jnp.dtype(conv_output_dtype) not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
        return False
    if jnp.dtype(recurrent_states_dtype) not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
        return False

    gdr_meta = ragged_gdr_op.get_impl_metadata()
    gdr_cfg = gdr_meta.get_operation_config("ragged_gated_delta_rule_v2")
    if bool(getattr(gdr_cfg, "use_fused_gdn_decode", False)):
        return False
    cfg_platform = getattr(gdr_cfg, "platform", None)
    cfg_platform_key = str(getattr(cfg_platform, "value", cfg_platform or "")).strip().lower()
    if cfg_platform_key and cfg_platform_key != "auto":
        platform_key = cfg_platform_key
    else:
        meta_platform = getattr(gdr_meta, "platform", None)
        platform_key = str(getattr(meta_platform, "value", meta_platform or "auto")).strip().lower()
    if platform_key not in {"", "auto", "pallas"}:
        return False

    tp_size = int(mesh_axis_size(stage_mesh, head_axis))
    split_sizes = (
        int(num_k_heads * head_k_dim),
        int(num_k_heads * head_k_dim),
        int(num_v_heads * head_v_dim),
    )
    use_head_sharded = (
        stage_mesh is not None
        and head_axis is not None
        and tp_size > 1
        and int(num_k_heads) % tp_size == 0
        and int(num_v_heads) % tp_size == 0
        and all(size % tp_size == 0 for size in split_sizes)
    )
    local_n_kq = int(num_k_heads) // tp_size if use_head_sharded else int(num_k_heads)
    local_n_v = int(num_v_heads) // tp_size if use_head_sharded else int(num_v_heads)
    if local_n_kq <= 0 or local_n_v <= 0 or local_n_v > 128 or local_n_v % local_n_kq != 0:
        return False
    if (local_n_v > 8 and local_n_v % 8 != 0) or (local_n_kq > 8 and local_n_kq % 8 != 0):
        return False
    return True


def _apply_qwen3_next_packed_updates_ragged(
    *,
    conv_states: Float[Array, "num_slots conv_dim d_conv"],
    recurrent_states: Float[Array, "num_slots num_v_heads head_dim value_dim"],
    conv_input: Float[Array, "batch seq_len conv_dim"],
    kernel: Float[Array, "conv_dim d_conv"],
    query_start_loc: Int[Array, "num_slots_plus_1"],
    num_requests: Int[Array, ""],
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    conv_output_dtype: jnp.dtype,
    ragged_gdr_op: RaggedGatedDeltaRule,
    alpha_raw: Float[Array, "batch seq_len num_v_heads"],
    beta_raw: Float[Array, "batch seq_len num_v_heads"],
    A_log: Float[Array, "num_v_heads"],
    dt_bias: Float[Array, "num_v_heads"],
    context_lens: Int[Array, "num_slots"] | None = None,
    spec_recurrent_commit: Int[Array, "2 num_slots"] | None = None,
    state_indices: Int[Array, "num_rows"] | None = None,
    pre_sharded_conv: bool = False,
    disable_recurrent_scan_prefill: bool = False,
    ragged_gdr_chunk_size: int = 16,
    force_recurrent_scan_prefill: bool = False,
    recurrent_scan_prefill_max_seq_len: int = 64,
    already_sharded_in_shard_map: bool = False,
) -> tuple[
    Float[Array, "num_slots conv_dim d_conv"],
    Float[Array, "num_slots num_v_heads head_dim value_dim"],
    Float[Array, "seq_len num_v_heads head_v_dim"],
]:
    """Packed update for ragged inference: one ragged conv + one ragged GDN.

    the entire per-layer linear-attention update collapses into exactly two
    kernel calls, sharing a single ``(query_start_loc, state_indices,
    distribution)`` triple to describe the packed batch layout. Decode
    (single-token) requests and prefill (multi-token) requests are handled
    uniformly - no separate fast lane, no scan over slot chunks.

    Stage A - Ragged depthwise conv + SiLU
        :func:`ragged_causal_conv1d` consumes the packed token stream
        ``conv_input[0]`` together with the per-slot rolling state
        ``conv_states``. It produces one conv output per token and refreshes
        the conv state for every valid slot in a single pass.

    Stage B - Ragged chunked gated delta rule
        ``ragged_gdr_op`` (a :class:`RaggedGatedDeltaRule`) consumes the
        post-conv stream plus the raw gating inputs (``alpha_raw`` /
        ``beta_raw`` / ``A_log`` / ``dt_bias``) and dispatches internally to
        either its decode-only branch (when all active slots have length 1)
        or its chunked mixed-prefill branch.

    The ``distribution`` tensor is built as
    ``(decode_count, num_rows, num_rows)`` where ``num_rows`` is the positional
    row prefix (``min(num_requests, num_slots)``, empty rows included - the
    kernels skip them). The middle slot is identical to the last slot because
    in Qwen3-Next every non-decode slot is a pure prefill - there is no
    chunked-prefill-mixed-with-decode class that would need a separate index.
    ``decode_count`` is ``num_rows`` when no row carries more than one token,
    so the ragged GDN branch predicate ``distribution[0] == distribution[2]``
    selects decode-only vs. mixed-prefill correctly.

    Args:
        conv_states: Rolling conv state pool,
            shape ``(num_slots, conv_dim, d_conv)``.
        recurrent_states: GDN state pool,
            shape ``(num_slots, num_v_heads, head_k_dim, head_v_dim)``.
        conv_input: Packed pre-conv tokens, shape ``(1, seq_len, conv_dim)``.
            The leading batch axis is unused beyond this function and always 1.
        kernel: Depthwise conv kernel, shape ``(conv_dim, d_conv)``.
        query_start_loc: Cumulative token offsets per slot, length
            ``num_slots + 1``; the trailing entry is the total number of
            valid packed tokens.
        num_requests: Scalar number of active requests in this batch.
        num_k_heads: Number of key/query heads.
        head_k_dim: Per-head key/query dimension.
        num_v_heads: Number of value heads.
        head_v_dim: Per-head value dimension.
        conv_output_dtype: Dtype for the post-conv tensor handed to GDN.
        ragged_gdr_op: Instance of :class:`RaggedGatedDeltaRule` used for
            Stage B. Built once per ``Qwen3NextLinearAttention`` module and
            passed in to share sharding metadata.
        alpha_raw: Raw alpha gating inputs from the A / B projection,
            shape ``(1, seq_len, num_v_heads)``. Consumed by the GDN op
            directly (the GDN op applies the
            ``-exp(A_log) * softplus(alpha + dt_bias)`` transform internally).
        beta_raw: Raw beta gating inputs, shape ``(1, seq_len, num_v_heads)``.
            The GDN op applies ``sigmoid`` internally.
        A_log: Per-value-head log-decay parameter, shape ``(num_v_heads,)``.
        dt_bias: Per-value-head delta-time bias, shape ``(num_v_heads,)``.

    Returns:
        A tuple of:

        - ``updated_conv_states``: Refreshed conv-state pool, same shape and
          dtype as ``conv_states``.
        - ``new_recurrent_state``: Refreshed GDN-state pool, same shape and
          dtype as ``recurrent_states``.
        - ``token_outputs``: Per-token linear-attention output,
          shape ``(seq_len, num_v_heads, head_v_dim)``, in ``conv_output_dtype``
          (or ``float32`` on speculative window passes / empty batches),
          consumed by :class:`RMSNormGated` which normalizes in ``float32``.

    Notes:
        When ``num_slots == 0`` (no active slots in the static shape) the
        function returns the inputs unchanged with a zeroed output tensor -
        this guards against degenerate eSurge configurations where the
        packed buffer is entirely padding.
    """
    seq_len = conv_input.shape[1]
    d_conv = kernel.shape[1]
    token_outputs = jnp.zeros((seq_len, num_v_heads, head_v_dim), dtype=jnp.float32)
    direct_pool_mode = state_indices is not None
    num_pool_slots = int(conv_states.shape[0])
    num_slots = (
        int(query_start_loc.shape[0]) - 1 if direct_pool_mode else min(num_pool_slots, int(query_start_loc.shape[0]) - 1)
    )
    slot_ids = jnp.arange(num_slots, dtype=jnp.int32)
    scheduled_tokens = query_start_loc[1 : num_slots + 1] - query_start_loc[:num_slots]

    if num_slots == 0 or num_pool_slots == 0:
        return conv_states, recurrent_states, token_outputs

    if direct_pool_mode:
        effective_state_indices = jnp.asarray(state_indices, dtype=jnp.int32).reshape(-1)[:num_slots]
        slot_ok = (effective_state_indices >= 0) & (effective_state_indices < num_pool_slots)
        active_slots = (slot_ids < num_requests) & (scheduled_tokens > 0) & slot_ok
        candidate_count = 0
    else:
        effective_state_indices = jnp.arange(num_slots, dtype=jnp.int32)
        active_slots = (slot_ids < num_requests) & (scheduled_tokens > 0)
        extra_slots = num_pool_slots - num_slots
        candidate_count = extra_slots // num_slots if num_slots > 0 and extra_slots > 0 else 0
        if candidate_count > 0 and spec_recurrent_commit is not None:
            commit = jnp.asarray(spec_recurrent_commit, dtype=jnp.int32)
            raw_prefix = commit[1, :num_slots]
            commit_active = (commit[0, :num_slots] > 0) & (raw_prefix > 0) & (raw_prefix <= int(candidate_count))
            # Prefix-major candidate layout: base + prefix * num_slots + slot.
            candidate_rows = num_slots + (raw_prefix - 1) * num_slots + slot_ids
            safe_rows = jnp.clip(candidate_rows, 0, num_pool_slots - 1)
            row_valid = commit_active & (candidate_rows < num_pool_slots)
            conv_states = conv_states.at[:num_slots].set(
                jnp.where(row_valid[:, None, None], conv_states[safe_rows], conv_states[:num_slots]).astype(
                    conv_states.dtype
                )
            )
            recurrent_states = recurrent_states.at[:num_slots].set(
                jnp.where(
                    row_valid[:, None, None, None],
                    recurrent_states[safe_rows],
                    recurrent_states[:num_slots],
                ).astype(recurrent_states.dtype)
            )

    qsl = query_start_loc[: num_slots + 1]
    if context_lens is None:
        has_initial_state = jnp.ones((num_slots,), dtype=jnp.bool_)
    else:
        context_lens_i = jnp.asarray(context_lens, dtype=jnp.int32)[:num_slots]
        has_initial_state = ((context_lens_i - scheduled_tokens) > 0) & active_slots
    # Rows are positional: the kernels treat ``distribution[2]`` as the row
    # prefix ``[0, num_rows)`` and skip empty (q_len == 0) rows inside it, so it
    # must count rows, not active rows. Empty rows count as decode rows when no
    # row carries more than one token, keeping such batches on the decode path.
    num_rows = jnp.clip(jnp.asarray(num_requests, dtype=jnp.int32), 0, num_slots)
    has_multi_token_row = jnp.any(active_slots & (scheduled_tokens > 1))
    single_count = jnp.sum(active_slots & (scheduled_tokens == 1), dtype=jnp.int32)
    decode_count = jnp.where(has_multi_token_row, single_count, num_rows)
    distribution = jnp.stack([decode_count, num_rows, num_rows]).astype(jnp.int32)

    gdr_metadata = ragged_gdr_op.get_impl_metadata()
    if already_sharded_in_shard_map:
        head_axis = None
        stage_mesh = None
        tp_size = 1
        cfg_tp_axis = None
        cfg_tp_size = 1
    else:
        gdr_mode = ragged_gdr_op.get_mode(query=jnp.expand_dims(conv_input[0], 0), BTHD=False)
        shardings_bthd = gdr_metadata.get_shardings(gdr_mode, layout="bthd")
        head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
        mesh = gdr_metadata.mesh
        stage_mesh = resolve_stage_mesh(mesh, arr=conv_input) or mesh
        tp_size = int(mesh_axis_size(stage_mesh, head_axis))
        cfg_tp_axis = tensor_parallel_axis(gdr_metadata.base_config)
        cfg_tp_size = int(mesh_axis_size(stage_mesh, cfg_tp_axis))
    split_sizes = (
        int(num_k_heads * head_k_dim),
        int(num_k_heads * head_k_dim),
        int(num_v_heads * head_v_dim),
    )
    use_head_sharded_conv = (
        stage_mesh is not None
        and head_axis is not None
        and tp_size > 1
        and int(num_k_heads) % tp_size == 0
        and int(num_v_heads) % tp_size == 0
        and all(size % tp_size == 0 for size in split_sizes)
    )
    pre_sharded_matches_head = (
        pre_sharded_conv
        and use_head_sharded_conv
        and _normalize_axis_key(head_axis) == _normalize_axis_key(cfg_tp_axis)
        and tp_size == cfg_tp_size
    )
    if pre_sharded_conv and not pre_sharded_matches_head and cfg_tp_size > 1:
        conv_input, kernel = _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, split_sizes, cfg_tp_size)
    effective_chunk_size = int(ragged_gdr_chunk_size)
    if effective_chunk_size == 128 and int(seq_len) <= 64:
        effective_chunk_size = 64

    _has_candidate_rows = not direct_pool_mode and candidate_count > 0
    # When the direct-DMA Pallas TPU chunked GDN kernel is active (cs in {64, 128})
    # on a non-speculative step, prefer it over the legacy recurrent-scan fallback
    # even for small seq_len buckets so mixed batches avoid serial scan overhead
    # and handle direct-pool state_indices uniformly.
    use_fast_pallas_chunk = not _has_candidate_rows and _qwen3_next_fast_pallas_chunk_eligible(
        ragged_gdr_op=ragged_gdr_op,
        stage_mesh=stage_mesh,
        head_axis=head_axis,
        num_k_heads=num_k_heads,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        chunk_size=effective_chunk_size,
        conv_output_dtype=conv_output_dtype,
        recurrent_states_dtype=recurrent_states.dtype,
    )
    use_recurrent_scan_prefill = (
        jax.default_backend() == "tpu"
        and not bool(disable_recurrent_scan_prefill)
        and not direct_pool_mode
        and (
            force_recurrent_scan_prefill
            or (not use_fast_pallas_chunk and 1 < seq_len <= recurrent_scan_prefill_max_seq_len)
            or (_has_candidate_rows and seq_len <= 256)
        )
    )

    def _run_normal_ragged_path(_):
        """Run the standard ragged conv + ragged GDR fast path.

        Composes :func:`ragged_causal_conv1d_head_sharded` with the
        chunked / decode-only branches of :class:`RaggedGatedDeltaRule`,
        sharing one ``(query_start_loc, state_indices, distribution)``
        triple. On speculative runners the per-prefix candidate recurrent
        states are computed INSIDE the main pass's shard_map region
        (:meth:`RaggedGatedDeltaRule.forward_with_window_states`) so the
        window scan adds no extra region boundary; the candidate conv
        windows (pure data movement) are built outside and both blocks are
        merged into the freshly produced pools in place.
        """
        conv_outputs_flat, updated_conv_states = ragged_causal_conv1d_head_sharded(
            conv_input[0],
            conv_states,
            kernel,
            qsl,
            effective_state_indices,
            distribution,
            split_sizes=split_sizes,
            mesh=stage_mesh,
            head_axis=head_axis if use_head_sharded_conv else None,
            d_conv=d_conv,
            apply_silu=not use_recurrent_scan_prefill,
            pre_sharded=pre_sharded_matches_head,
        )
        conv_outputs_flat = conv_outputs_flat.astype(conv_output_dtype)

        window_prep = (
            _qwen3_next_spec_window_prep(
                conv_states=conv_states,
                conv_input=conv_input,
                query_start_loc=query_start_loc,
                context_lens=context_lens,
                num_requests=num_requests,
                split_sizes=split_sizes,
                use_head_sharded=use_head_sharded_conv,
                pre_sharded=pre_sharded_matches_head,
                mesh=stage_mesh,
                head_axis=head_axis,
            )
            if _has_candidate_rows
            else None
        )

        if window_prep is not None:
            safe_positions, step_valid, candidate_count, conv_block = window_prep
            gdr_mesh_kwargs = {"mesh": None, "head_axis": None} if already_sharded_in_shard_map else {}
            new_recurrent_state, token_outputs_i, stacked_states = ragged_gdr_op.forward_with_window_states(
                mixed_qkv=conv_outputs_flat,
                b=beta_raw[0, :seq_len],
                a=alpha_raw[0, :seq_len],
                recurrent_state=recurrent_states,
                A_log=A_log,
                dt_bias=dt_bias,
                query_start_loc=qsl,
                state_indices=effective_state_indices,
                distribution=distribution,
                window_positions=safe_positions,
                window_valid=step_valid,
                has_initial_state=has_initial_state,
                num_base_slots=num_slots,
                n_kq=num_k_heads,
                n_v=num_v_heads,
                d_k=head_k_dim,
                d_v=head_v_dim,
                use_qk_norm_in_gdn=True,
                pre_sharded_mixed_qkv=use_head_sharded_conv,
                flat_tp_shard=use_head_sharded_conv,
                chunk_size=effective_chunk_size,
                apply_silu_in_gdr=use_recurrent_scan_prefill,
                use_recurrent_scan_prefill=use_recurrent_scan_prefill,
                mask_initial_state=context_lens is not None,
                **gdr_mesh_kwargs,
            )
            recurrent_block = stacked_states.reshape(candidate_count * num_slots, num_v_heads, head_k_dim, head_v_dim)
            token_outputs_i = token_outputs_i.reshape(seq_len, num_v_heads, head_v_dim)
            # The main-pass outputs are freshly produced, so these in-place
            # slice updates alias instead of copying the full state pools.
            updated_conv_states = jax.lax.dynamic_update_slice_in_dim(
                updated_conv_states, conv_block.astype(updated_conv_states.dtype), num_slots, axis=0
            )
            new_recurrent_state = jax.lax.dynamic_update_slice_in_dim(
                new_recurrent_state, recurrent_block.astype(new_recurrent_state.dtype), num_slots, axis=0
            )
            return updated_conv_states, new_recurrent_state, token_outputs_i.astype(jnp.float32)

        gdr_mesh_kwargs = {"mesh": None, "head_axis": None} if already_sharded_in_shard_map else {}
        new_recurrent_state, token_outputs_i = ragged_gdr_op(
            mixed_qkv=conv_outputs_flat,
            b=beta_raw[0, :seq_len],
            a=alpha_raw[0, :seq_len],
            recurrent_state=recurrent_states,
            A_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=qsl,
            state_indices=effective_state_indices,
            distribution=distribution,
            has_initial_state=has_initial_state,
            n_kq=num_k_heads,
            n_v=num_v_heads,
            d_k=head_k_dim,
            d_v=head_v_dim,
            use_qk_norm_in_gdn=True,
            pre_sharded_mixed_qkv=use_head_sharded_conv,
            flat_tp_shard=use_head_sharded_conv,
            chunk_size=effective_chunk_size,
            apply_silu_in_gdr=use_recurrent_scan_prefill,
            use_recurrent_scan_prefill=use_recurrent_scan_prefill,
            mask_initial_state=context_lens is not None,
            **gdr_mesh_kwargs,
        )
        token_outputs_i = token_outputs_i.reshape(seq_len, num_v_heads, head_v_dim)
        return updated_conv_states, new_recurrent_state, token_outputs_i

    return _run_normal_ragged_path(None)


def _apply_qwen3_next_packed_updates(
    *,
    conv_states: Float[Array, "num_slots conv_dim d_conv"],
    recurrent_states: Float[Array, "num_slots num_v_heads head_dim value_dim"],
    conv_input: Float[Array, "batch seq_len conv_dim"],
    beta: Float[Array, "batch seq_len num_v_heads"],
    decay: Float[Array, "batch seq_len num_v_heads"],
    kernel: Float[Array, "conv_dim d_conv"],
    query_start_loc: Int[Array, "num_slots_plus_1"],
    num_requests: Int[Array, ""],
    key_dim: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    expand_ratio: int,
    conv_output_dtype: jnp.dtype,
    gdr_op: GatedDeltaRuleOp,
    ragged_gdr_op: RaggedGatedDeltaRule,
    alpha_raw: Float[Array, "batch seq_len num_v_heads"] | None = None,
    beta_raw: Float[Array, "batch seq_len num_v_heads"] | None = None,
    A_log: Float[Array, "num_v_heads"] | None = None,
    dt_bias: Float[Array, "num_v_heads"] | None = None,
    context_lens: Int[Array, "num_slots"] | None = None,
    spec_recurrent_commit: Int[Array, "2 num_slots"] | None = None,
    state_indices: Int[Array, "num_rows"] | None = None,
    pre_sharded_conv: bool = False,
    disable_recurrent_scan_prefill: bool = False,
    use_ragged_gdr: bool = True,
    ragged_gdr_chunk_size: int = 16,
    force_recurrent_scan_prefill: bool = False,
    recurrent_scan_prefill_max_seq_len: int = 64,
) -> tuple[
    Float[Array, "num_slots conv_dim d_conv"],
    Float[Array, "num_slots num_v_heads head_dim value_dim"],
    Float[Array, "seq_len num_v_heads head_v_dim"],
]:
    """Dispatch function that selects the packed update implementation.

    This is the public entry point called by ``Qwen3NextLinearAttention`` during
    packed-batch (continuous batching) inference. In inference mode it uses the
    Rank-major ragged conv + ragged GDR path by default; the older unified path
    remains the non-inference fallback.

    Args:
        conv_states: Per-slot conv state, shape ``[num_slots, conv_dim, d_conv]``.
        recurrent_states: Per-slot recurrent state,
            shape ``[num_slots, num_v_heads, head_dim, value_dim]``.
        conv_input: Packed input, shape ``[batch, seq_len, conv_dim]``.
        beta: Gating coefficients, shape ``[batch, seq_len, num_v_heads]``.
        decay: Decay factors, shape ``[batch, seq_len, num_v_heads]``.
        kernel: Depthwise conv kernel, shape ``[conv_dim, d_conv]``.
        query_start_loc: Cumulative token offsets, length ``num_slots + 1``.
        num_requests: Scalar number of active requests.
        key_dim: Total key dimension.
        num_k_heads: Number of key/query heads.
        head_k_dim: Per-head key dimension.
        num_v_heads: Number of value heads.
        head_v_dim: Per-head value dimension.
        expand_ratio: Value-head expansion ratio.
        conv_output_dtype: Dtype for conv outputs.
        gdr_op: GatedDeltaRuleOp instance for the unified path.
        ragged_gdr_op: RaggedGatedDeltaRule instance for the ragged fast path.

    Returns:
        A tuple of (updated conv_states, updated recurrent_states,
        token_outputs of shape ``[seq_len, num_v_heads, head_v_dim]``).
    """

    use_ragged = is_inference_mode() and bool(use_ragged_gdr)
    if not use_ragged:
        deinterleaved_tp = 1
        segs = (int(key_dim), int(key_dim), int(num_v_heads * head_v_dim))
        if pre_sharded_conv:
            gdr_meta = gdr_op.get_impl_metadata()
            stage_mesh = resolve_stage_mesh(gdr_meta.mesh, arr=conv_input) or gdr_meta.mesh
            tp_size = int(mesh_axis_size(stage_mesh, tensor_parallel_axis(gdr_meta.base_config)))
            if tp_size > 1:
                conv_input, kernel = _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, segs, tp_size)
                parts_st = split_interleaved_segments_last_axis(
                    jnp.swapaxes(conv_states, 1, 2), segs, tp_size=tp_size, apply_sharding=False
                )
                if parts_st is not None:
                    conv_states = jnp.swapaxes(jnp.concatenate(parts_st, axis=-1), 1, 2)
                    deinterleaved_tp = tp_size
        updated_conv_states, updated_recurrent_states, token_outputs = _apply_qwen3_next_packed_updates_unified(
            conv_states=conv_states,
            recurrent_states=recurrent_states,
            conv_input=conv_input,
            beta=beta,
            decay=decay,
            beta_raw=beta_raw,
            alpha_raw=alpha_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            kernel=kernel,
            query_start_loc=query_start_loc,
            num_requests=num_requests,
            key_dim=key_dim,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            expand_ratio=expand_ratio,
            conv_output_dtype=conv_output_dtype,
            gdr_op=gdr_op,
            context_lens=context_lens,
            spec_recurrent_commit=spec_recurrent_commit,
        )
        if deinterleaved_tp > 1:
            offsets = (segs[0], segs[0] + segs[1])
            st_segs = jnp.split(jnp.swapaxes(updated_conv_states, 1, 2), offsets, axis=-1)
            updated_conv_states = jnp.swapaxes(interleave_segments_last_axis(st_segs, tp_size=deinterleaved_tp), 1, 2)
        return updated_conv_states, updated_recurrent_states, token_outputs

    return _apply_qwen3_next_packed_updates_ragged(
        conv_states=conv_states,
        recurrent_states=recurrent_states,
        conv_input=conv_input,
        kernel=kernel,
        query_start_loc=query_start_loc,
        num_requests=num_requests,
        num_k_heads=num_k_heads,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        conv_output_dtype=conv_output_dtype,
        ragged_gdr_op=ragged_gdr_op,
        alpha_raw=alpha_raw,
        beta_raw=beta_raw,
        A_log=A_log,
        dt_bias=dt_bias,
        context_lens=context_lens,
        spec_recurrent_commit=spec_recurrent_commit,
        state_indices=state_indices,
        pre_sharded_conv=pre_sharded_conv,
        disable_recurrent_scan_prefill=disable_recurrent_scan_prefill,
        ragged_gdr_chunk_size=ragged_gdr_chunk_size,
        force_recurrent_scan_prefill=force_recurrent_scan_prefill,
        recurrent_scan_prefill_max_seq_len=recurrent_scan_prefill_max_seq_len,
    )


class Qwen3NextRMSNorm(RMSNorm):
    """Qwen3-Next RMSNorm (HF ``Qwen3NextRMSNorm``): zero-centred ``(1 + w)``, float32 statistics and scale.

    Zero-initialised ``weight`` of size ``hidden_size``; the output is cast back to the input dtype.
    :class:`easydel.layers.norms.RMSNorm` with ``fp32_scale=True``.
    """

    kernel_init = staticmethod(jax.nn.initializers.zeros)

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
            hidden_size,
            eps=eps,
            dtype=dtype,
            param_dtype=param_dtype,
            scale_offset=1.0,
            fp32_scale=True,
        )
        # The zero init needs no key; drawing one from the shared ``rngs`` would shift every later layer's init.
        del rngs


class Qwen3NextMLP(spx.Module):
    """Qwen3Next dense MLP module.

    Standard gated MLP with SiLU activation, used for layers
    that don't use MoE.

    Attributes:
        config: Model configuration.
        dtype: Computation data type.
        param_dtype: Parameter data type.
        precision: JAX precision setting.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        intermediate_size: int | None = None,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3Next MLP block.

        Args:
            config (Qwen3NextConfig): Model configuration with MLP parameters.
            intermediate_size (int | None, optional): Override intermediate dimension.
                Uses config.intermediate_size if None. Defaults to None.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            precision=precision,
            rngs=rngs,
        )
        self.gate_up_proj = build_fused_gate_up_projection(
            config=config,
            intermediate_size=intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            use_bias=False,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Return the checkpoint reform rule for the fused gate/up projection.

        The HF Qwen3-Next checkpoint stores ``gate_proj`` and
        ``up_proj`` as two separate tensors; EasyDeL fuses them into a
        single ``gate_up_proj`` column-parallel projection. This
        property exposes the corresponding fuser registered on the
        fused projection layout.
        """
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def _separate_gate_up_projection(self, hidden_states: Array) -> tuple[Array, Array]:
        """Project gate/up halves with two matmuls using the fused checkpoint weight."""
        if self.gate_up_proj.bias is not None:
            raise ValueError("separate_mlp_gate_up_proj does not support biased fused gate/up projections.")

        weight_var = getattr(self.gate_up_proj, "weight", None)
        if weight_var is None:
            # Quantized ParallelLinear twins carry codes/scales, not a dense
            # `weight`; splitting fused quant codes is not implemented - fail
            # loud instead of AttributeError deep in the split helper.
            raise NotImplementedError(
                "separate_mlp_gate_up_proj cannot split a QUANTIZED fused gate/up projection. "
                "Exclude qwen3_next `gate_up_proj` from the quantization pattern or disable "
                "`separate_mlp_gate_up_proj`."
            )
        gate_kernel, up_kernel = split_fused_gate_up_projection(weight_var.value, config=self.config)
        if self.gate_up_proj.dtype is not None:
            hidden_states = jnp.asarray(hidden_states, dtype=self.gate_up_proj.dtype)
            gate_kernel = jnp.asarray(gate_kernel, dtype=self.gate_up_proj.dtype)
            up_kernel = jnp.asarray(up_kernel, dtype=self.gate_up_proj.dtype)
        gate_out = int(gate_kernel.shape[-1])
        up_out = int(up_kernel.shape[-1])
        gate_raw = None
        if self.config.use_tp_ring_mlp_column_matmul:
            gate_raw = tp_sharded_column_linear(
                self.gate_up_proj,
                hidden_states,
                gate_kernel,
                config=self.config,
                precision=self.precision,
            )
        if gate_raw is None:
            with jax.named_scope(f"easydel/linear/ColumnParallelLinear/in{self.gate_up_proj.in_features}/out{gate_out}"):
                gate_raw = jnp.einsum(
                    "...i,io->...o",
                    hidden_states,
                    gate_kernel,
                    precision=self.precision,
                )
                gate_raw = self.gate_up_proj._scale_operator(gate_raw)

        up = None
        if self.config.use_tp_ring_mlp_column_matmul:
            up = tp_sharded_column_linear(
                self.gate_up_proj,
                hidden_states,
                up_kernel,
                config=self.config,
                precision=self.precision,
            )
        if up is None:
            with jax.named_scope(f"easydel/linear/ColumnParallelLinear/in{self.gate_up_proj.in_features}/out{up_out}"):
                up = jnp.einsum(
                    "...i,io->...o",
                    hidden_states,
                    up_kernel,
                    precision=self.precision,
                )
                up = self.gate_up_proj._scale_operator(up)

        assert gate_raw is not None
        assert up is not None
        return with_tp_last_axis_sharding(gate_raw, self.config), with_tp_last_axis_sharding(up, self.config)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jnp.ndarray:
        """Apply SwiGLU feedforward transformation.

        The standard fused path delegates to
        :func:`easydel.layers.gated_mlp_forward` (ejkernel fused MLP where
        supported, legacy composition otherwise). The separate-projection
        branch (which also hosts the TP-ring column matmul) keeps its
        specialized implementation.

        Args:
            hidden_states: Input tensor [batch, seq_len, hidden_dim].

        Returns:
            Transformed hidden states [batch, seq_len, hidden_dim].
        """
        if self.config.separate_mlp_gate_up_proj:
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            gate_raw, up = self._separate_gate_up_projection(hidden_states)
            gate_raw = checkpoint_name(gate_raw, "mlp_gate_raw")
            up = checkpoint_name(up, "mlp_up")
            gate = checkpoint_name(self.act_fn(gate_raw), "mlp_gate")
            hidden_states = checkpoint_name(self.down_proj(gate * up), "mlp_down")
            hidden_states = apply_logical_sharding(
                hidden_states,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            return checkpoint_name(hidden_states, "mlp_output")
        return gated_mlp_forward(self, hidden_states)


class Qwen3NextMLPStack(GatedMoEExperts):
    """Qwen3Next MoE MLP using parallel MoE linear layers.

    Thin :class:`GatedMoEExperts` subclass implementing the expert MLPs for the
    Mixture of Experts architecture with fused ``gate_up_proj`` and
    ``down_proj`` layers.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3Next MoE MLP stack.

        Args:
            config (Qwen3NextConfig): Model configuration with MoE parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )


class Qwen3NextSparseMoeBlock(BaseMoeModule):
    """Sparse Mixture of Experts block for Qwen3Next.

    Routes input to selected experts and combines outputs.
    Includes optional shared expert that processes all tokens.

    Attributes:
        config: Model configuration.
        gate: Router linear layer.
        experts: Stack of expert MLPs.
        shared_expert: Optional shared expert MLP.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3Next Sparse MoE block.

        Args:
            config (Qwen3NextConfig): Model configuration with MoE parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision for operations.
                Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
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

        self.experts = Qwen3NextMLPStack(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.shared_expert = Qwen3NextMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

        self.shared_expert_gate = ColumnParallelLinear(
            config.hidden_size,
            1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> tuple[Array, Array]:
        """Route inputs through selected experts and combine outputs.

        Args:
            hidden_states: Input tensor [batch, seq_len, hidden_dim].

        Returns:
            Tuple of (output tensor, router logits) where output includes
            both routed expert outputs and shared expert contribution.
        """
        out, router_logits = self.moe_call(
            hidden_state=hidden_states,
            gate_layer=self.gate,
            expert_layer=self.experts,
            gate_up_kernel=self.experts.gate_up_proj.kernel_view(),
            wd_kernel=self.experts.down_proj.kernel_view(),
            act_fn=self.experts.act_fn,
            shared_expert=self.gated_shared_expert_call(
                self.shared_expert,
                self.shared_expert_gate,
                fp32_combine=self.dtype in lowfloats,
            ),
        )
        return checkpoint_name(out, "moe_expert_output"), checkpoint_name(router_logits, "moe_router_logits")


class Qwen3NextFullAttention(UnifiedAttention):
    """Qwen3Next full attention layer with sigmoid gating and partial RoPE.

    Features:
    - q_proj outputs 2x dimension (query + gate), matching HF structure
    - Per-head RMSNorm on Q/K
    - Sigmoid gating applied to attention output

    HuggingFace-compatible structure:
    - q_proj: [hidden_size -> num_heads * head_dim * 2] (query + gate concatenated)
    - k_proj, v_proj, o_proj: Standard projections
    - q_norm, k_norm: Per-head RMSNorm

    Attributes:
        config: Model configuration.
        layer_idx: Index of this layer.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Qwen3Next full attention layer.

        Args:
            config (Qwen3NextConfig): Model configuration with attention parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
            layer_idx (int): Index of this layer in the model.
        """
        super().__init__(
            config,
            dtype,
            param_dtype,
            precision,
            rngs=rngs,
            layer_idx=layer_idx,
            attention_type="standard",
            causal=True,
            sliding_window=None,
            use_qk_norm=True,
        )
        self.layer_idx = layer_idx
        self.attn_output_gate = bool(getattr(config, "attn_output_gate", True))

    def _q_proj_multiplier(self) -> int:
        """Return ``2`` when the query projection also produces an output gate.

        Qwen3-Next's full-attention layers use a doubled-width query
        projection so the second half of the matmul can serve as a
        per-head sigmoid gate applied to the attention output. When the
        ``attn_output_gate`` config field is disabled, the projection
        falls back to a vanilla ``num_heads * head_dim`` output and this
        helper returns ``1``.
        """
        return 2 if bool(getattr(self, "attn_output_gate", True)) else 1

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create packed ``[Q(+gate) | K | V]`` projection.

        Builds a single column-parallel projection whose output is
        partitioned into Q (optionally doubled for the gate), K, and V
        segments by a :class:`FusedColumnLayout`. This lets the runtime
        issue one matmul per layer instead of three and lets the
        downstream split helpers reuse the layout for both runtime
        ``split`` and checkpoint reform.

        Args:
            config: Owning :class:`Qwen3NextConfig`.
            dtype: Compute dtype for the projection.
            param_dtype: Parameter dtype for the kernel.
            precision: JAX precision flag forwarded to the matmul.
            rngs: Random number generator state for initialisation.

        Returns:
            :class:`ColumnParallelLinear` carrying the QKV layout.
        """
        q_out = self.num_heads * self.head_dim * (2 if getattr(config, "attn_output_gate", True) else 1)
        kv_out = self.num_key_value_heads * self.head_dim
        layout = _qwen3_next_full_attention_layout(q_size=q_out, kv_size=kv_out)
        return ColumnParallelLinear(
            config.hidden_size,
            layout.out_features,
            rngs=rngs,
            use_bias=getattr(config, "attention_bias", False),
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=jax.nn.initializers.normal(getattr(config, "initializer_range", 0.02)),
            precision=precision,
            layout=layout,
        )

    def _create_q_norm(self, config, dtype, param_dtype, rngs):
        """Build the per-head Qwen3-Next RMSNorm for the query projection.

        Qwen3-Next normalises the query per-head before attention
        using its own ``Qwen3NextRMSNorm`` layer (the ``(1 + weight)``
        variant). This override replaces the default RMSNorm so the
        normalisation matches the upstream PyTorch numerics exactly.

        Returns:
            Qwen3NextRMSNorm: Per-head norm of size ``head_dim``.
        """
        return Qwen3NextRMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Build the per-head Qwen3-Next RMSNorm for the key projection.

        Mirrors :meth:`_create_q_norm` for the key projection so that
        Q and K are normalised symmetrically before attention.

        Returns:
            Qwen3NextRMSNorm: Per-head norm of size ``head_dim``.
        """
        return Qwen3NextRMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply Q/K normalization after computing query, key, and value projections.

        Args:
            query_states: Query tensor from projection layer.
            key_states: Key tensor from projection layer.
            value_states: Value tensor from projection layer.

        Returns:
            Tuple of normalized query, normalized key, and value tensors.
        """
        query_states = self.query_normalization(query_states)
        key_states = self.key_normalization(key_states)
        return query_states, key_states, value_states

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | RecurrentCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesCacheView | OperationsMetadata | None = None,
        output_attentions: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        alibi: Float[Array, "batch_or_1 heads qseq_len_or_1 kvseq_len_or_1"] | None = None,
        shared_global_kv: tuple[Array, Array, MaskInfo | None, Array | None] | None = None,
        return_shared_kv: bool = False,
    ) -> AttentionLayerOutput | tuple[AttentionLayerOutput, tuple[Array, Array, MaskInfo | None, Array | None]]:
        """Forward pass for Qwen3Next full attention with gated query.

        The q_proj outputs 2x dimension (query + gate), which is split and the gate
        is applied to attention output via sigmoid activation.

        Args:
            hidden_states (Array): Input tensor of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo | None): Attention mask information including causal masks.
            position_ids (Array): Position indices for tokens, shape (batch, seq_len).
            mode (RUNTIME_MODE_TYPES): Runtime mode (train, decode) for optimization.
            cache_view (TransformerCacheView | RaggedPagesCacheView | RecurrentCacheView | None, optional):
                Cache view for KV caching. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesCacheView | OperationsMetadata | None, optional):
                Cache metadata. Defaults to None.
            output_attentions (bool, optional): Whether to return attention weights. Defaults to False.
            frequencies (Array | None, optional): Precomputed RoPE frequencies. Defaults to None.
            alibi (Array | None, optional): ALiBi attention biases. Defaults to None.

        Returns:
            AttentionLayerOutput: Contains attention output, optional weights, and cache view.
        """
        batch_size = hidden_states.shape[0]
        sequence_length = hidden_states.shape[1]

        q_multiplier = self._q_proj_multiplier()
        qkv_output = None
        if bool(getattr(self.config, "use_tp_ring_full_attention_qkv_matmul", False)):
            qkv_output = tp_sharded_column_linear(
                self.qkv_proj,
                hidden_states,
                config=self.config,
                precision=self.precision,
            )
        if qkv_output is None:
            qkv_output = self.qkv_proj(hidden_states)
        qkv_output = checkpoint_name(qkv_output, "attn_qkv")
        qkv_output = _apply_tp_last_axis_sharding(qkv_output, self.config)
        q_proj_output, key_states, value_states = self.qkv_proj.split(qkv_output, config=self.config)

        q_proj_output = q_proj_output.reshape(batch_size, sequence_length, -1, self.head_dim * q_multiplier)
        key_states = key_states.reshape(batch_size, sequence_length, -1, self.head_dim)
        value_states = value_states.reshape(batch_size, sequence_length, -1, self.head_dim)

        if self.attn_output_gate:
            query_states, gate = jnp.split(q_proj_output, 2, axis=-1)
        else:
            query_states = q_proj_output
            gate = None

        query_states, key_states, value_states = self._postprocess_qkv(query_states, key_states, value_states)

        query_states, key_states, value_states = self.apply_qkv_shardings(query_states, key_states, value_states)

        query_states, key_states = self._apply_rotary(query_states, key_states, position_ids, frequencies)

        attn_output, attn_weights_out, cache_view, captured_kv = self._run_attention_with_shared_kv(
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            mask_info=mask_info,
            mode=mode,
            cache_view=cache_view,
            cache_metadata=cache_metadata,
            output_attentions=output_attentions,
            respect_baked_mask=False,
            shared_global_kv=shared_global_kv,
            return_shared_kv=return_shared_kv,
        )

        # Re-apply QKV sharding so attn_output matches the gate's partition
        # (which retains "sp" on the sequence axis from HiddenStateSharding).
        # Without this, blocksparse's shard_map strips "sp" from the sequence
        # dimension, causing GSPMD to insert f32 all-gathers during backward.
        attn_output = apply_logical_sharding(
            attn_output,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        if gate is not None:
            if attn_output.dtype in lowfloats or gate.dtype in lowfloats:
                attn_output_dtype = attn_output.dtype
                attn_output = attn_output.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
                attn_output = attn_output.astype(attn_output_dtype)
            else:
                attn_output = attn_output * jax.nn.sigmoid(gate)

        attn_output = self._merge_heads(attn_output)
        if _qwen3_next_tp_size(self.config) > 1:
            attn_output = _apply_tp_last_axis_sharding(attn_output, self.config)
        else:
            attn_output = self.shard_attention_prod(attn_output)
        attn_output = self.o_proj(attn_output)
        attn_output = self.shard_attention_prod(attn_output)

        layer_out = AttentionLayerOutput(
            attention_output=attn_output,
            attention_weight=attn_weights_out,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return layer_out, captured_kv  # type: ignore[return-value]
        return layer_out


class Qwen3NextLinearAttention(spx.Module):
    """Qwen3Next linear attention layer using GatedDeltaNet.

    Implements linear attention with:
    - Causal 1D convolution for local context
    - Gated delta rule recurrence for global context
    - Learnable decay for state forgetting (A_log parameter)
    - Mamba-style dt_bias for time discretization

    HuggingFace-compatible parameter naming:
    - Packed mode (Qwen3-Next): in_proj_qkvz and in_proj_ba
    - Split mode (Qwen3.5): in_proj_qkv, in_proj_z, in_proj_b, and in_proj_a
    - Merged-split mode: load split HF tensors into packed TP-interleaved projections
    - A_log: Log of decay matrix A
    - dt_bias: Time discretization bias
    - conv1d: Causal convolution
    - norm: Gated RMSNorm
    - out_proj: Output projection

    Attributes:
        config: Model configuration.
        layer_idx: Index of this layer.
    """

    # eSurge (runners/slot_contract.py): row r of every serving step reads and writes pool slot
    # cache_metadata.recurrent_state_indices[r], so requests keep stable slots across row moves and row windows.
    esurge_recurrent_slot_contract: typing.ClassVar[str] = "slots"

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
        output_gate_activation: str | None = None,
        state_dtype: jnp.dtype | None = None,
    ):
        """Initialize Qwen3Next linear attention layer.

        Args:
            config (Qwen3NextConfig): Model configuration with linear attention parameters.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
            layer_idx (int): Index of this layer in the model.
            output_gate_activation (str | None, optional): Optional gating activation for
                :class:`RMSNormGated` (e.g. ``"sigmoid"`` or ``"silu"``). Defaults to
                ``None``, which uses ``"silu"``.
            state_dtype (jnp.dtype | None, optional): Optional runtime state dtype override
                for the GatedDeltaRule operations. Defaults to ``None``, which uses ``dtype``.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.linear_attention_layout = Qwen3NextLinearAttentionLayout(
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            config=config,
        )

        requested_split_proj = bool(config.linear_attention_separate_proj)
        requested_merged_split_proj = bool(config.linear_attention_merged_split_proj)
        if requested_split_proj and requested_merged_split_proj:
            raise ValueError("linear_attention_separate_proj and linear_attention_merged_split_proj are exclusive")
        active_tp_size = _qwen3_next_tp_size(config)
        can_merge_tp = active_tp_size <= 1 or (
            self.key_dim % active_tp_size == 0
            and self.value_dim % active_tp_size == 0
            and self.num_k_heads % active_tp_size == 0
            and self.num_v_heads % active_tp_size == 0
        )
        self.uses_merged_split_proj = requested_merged_split_proj and can_merge_tp
        self.uses_split_proj = requested_split_proj or (requested_merged_split_proj and not self.uses_merged_split_proj)
        if self.uses_merged_split_proj:
            self.in_proj_qkvz = ColumnParallelLinear(
                config.hidden_size,
                self.key_dim * 2 + self.value_dim * 2,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )

            self.in_proj_ba = ColumnParallelLinear(
                config.hidden_size,
                self.num_v_heads * 2,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )
        elif self.uses_split_proj:
            self.in_proj_qkv = ColumnParallelLinear(
                config.hidden_size,
                self.key_dim * 2 + self.value_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )
            self.in_proj_z = ColumnParallelLinear(
                config.hidden_size,
                self.value_dim,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )
            self.in_proj_b = ColumnParallelLinear(
                config.hidden_size,
                self.num_v_heads,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )
            self.in_proj_a = ColumnParallelLinear(
                config.hidden_size,
                self.num_v_heads,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )
        else:
            self.in_proj_qkvz = ColumnParallelLinear(
                config.hidden_size,
                self.key_dim * 2 + self.value_dim * 2,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )

            self.in_proj_ba = ColumnParallelLinear(
                config.hidden_size,
                self.num_v_heads * 2,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                kernel_init=jax.nn.initializers.normal(config.initializer_range),
            )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            config.hidden_size,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
        )
        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            activation=output_gate_activation if output_gate_activation is not None else "silu",
            rngs=rngs,
        )

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=config.linear_conv_kernel_dim,
            groups=self.conv_dim,
            padding=((config.linear_conv_kernel_dim - 1, 0),),
            dtype=dtype,
            rngs=rngs,
            use_bias=False,
            precision=precision,
        )

        # ``init_method`` is what ``sequential_init`` uses, since it cannot
        # replay the log-uniform draw: the log of the draw's midpoint.
        self.A_log = ArrayParam.bound(
            shape=(self.num_v_heads,),
            dtype=param_dtype,
            init_method="constant",
            init_kwargs={"value": math.log(8.5)},
            value=jnp.log(
                jax.random.uniform(
                    rngs.parameters,
                    (self.num_v_heads,),
                    dtype=param_dtype,
                    minval=1.0,
                    maxval=16.0,
                )
            ),
        )

        self.dt_bias = ArrayParam.bound(
            shape=(self.num_v_heads,),
            dtype=param_dtype,
            init_method="ones",
            value=jnp.ones((self.num_v_heads,), dtype=param_dtype),
        )

        resolved_state_dtype = self.dtype if state_dtype is None else jnp.dtype(state_dtype)
        metadata = OperationMetadata(
            runtime_dtype=resolved_state_dtype,
            runtime_softmax_dtype=jnp.float32,
            base_config=self.config,
        )
        # Packed inference and chunked training carry ``recurrent_state`` in its
        # own FP32 storage dtype (e.g. ``mamba_ssm_dtype="float32"`` on Qwen4),
        # so on GPU both ``gdr_op`` and ``ragged_gdr_op`` keep activation
        # ``runtime_dtype=self.dtype`` (bfloat16) to run Blackwell SM100 TMEM
        # Tensor-Core chunked WY kernels while preserving FP32 internal
        # accumulation and FP32 recurrent state. TPU/CPU stay untouched.
        gpu_gdr_metadata = (
            OperationMetadata(
                runtime_dtype=self.dtype,
                runtime_softmax_dtype=jnp.float32,
                base_config=self.config,
            )
            if jax.default_backend() in ("gpu", "cuda") and resolved_state_dtype != self.dtype
            else metadata
        )
        self.gdr_op = GatedDeltaRuleOp(gpu_gdr_metadata)
        self.ragged_gdr_op = RaggedGatedDeltaRule(gpu_gdr_metadata)

    @property
    def reform_param(self):
        return _build_qwen3_next_linear_attention_reform_param(
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            config=self.config,
            include_qkvz_fusion=self.uses_merged_split_proj,
        )

    def _stage_replicated_depthwise_conv(
        self,
        conv_input: Float[Array, "batch seq conv_dim"],
    ) -> Float[Array, "batch seq conv_dim"]:
        """Run the causal depthwise conv with a stable stage-local contract.

        Qwen3-Next's linear-attention convolution has ``groups == conv_dim``.
        On a TP-sharded stage the channel axis is split, which works for many
        SPMD graphs but can produce invalid grouped-convolution layouts once
        SpectraX also slices the program into PP stages. We therefore replicate
        only the channel axis (and the small depthwise kernel) on the current
        physical PP stage while preserving batch and sequence-parallel
        sharding ``(batch, sp, None)`` so GSPMD exchanges only the
        ``kernel_size - 1`` token halo across ``sp`` instead of a full-sequence
        ``all_gather``.

        Args:
            conv_input: Convolution input, shape
                ``(batch, seq, conv_dim)``; expected to be the
                concatenation of the Q/K/V projection streams.

        Returns:
            Convolution output with the same shape as ``conv_input``,
            constrained to the same ``(batch, seq, None)`` ``PartitionSpec``.
        """
        stage_mesh = resolve_stage_mesh(self.config.mesh, arr=conv_input)
        replicated_3d = PartitionSpec(None, None, None)
        if stage_mesh is not None:
            hidden_spec = self.config.runtime_sharding_resolver.with_mesh(stage_mesh).resolve(
                dynamic_axes=common_types.HiddenStateSharding,
                shape=conv_input.shape,
            )
            conv_spec = PartitionSpec(
                hidden_spec[0] if len(hidden_spec) > 0 else None,
                hidden_spec[1] if len(hidden_spec) > 1 else None,
                None,
            )
        else:
            conv_spec = replicated_3d
        conv_input = with_sharding_constraint(conv_input, conv_spec, mesh=stage_mesh)
        kernel = with_sharding_constraint(self.conv1d.weight.value, replicated_3d, mesh=stage_mesh)
        dim_numbers = jax.lax.conv_dimension_numbers(
            conv_input.shape,
            kernel.shape,
            ("NHC", "HIO", "NHC"),
        )
        conv_output = jax.lax.conv_general_dilated(
            lhs=conv_input,
            rhs=kernel,
            window_strides=self.conv1d.stride,
            padding=self.conv1d.padding,
            rhs_dilation=self.conv1d.dilation,
            dimension_numbers=dim_numbers,
            feature_group_count=self.conv1d.groups,
            precision=self.conv1d.precision,
        )
        return typing.cast(Array, with_sharding_constraint(conv_output, conv_spec, mesh=stage_mesh))

    def _segment_aware_depthwise_conv(
        self,
        conv_input: Float[Array, "batch seq conv_dim"],
        seg_ids: Int[Array, "batch seq"],
    ) -> Float[Array, "batch seq conv_dim"]:
        """Causal depthwise conv that does not mix across packed-document boundaries.

        The standard causal conv computes
        ``out[t] = sum_j w[j] * in[t - (K-1) + j]`` (left-padded by ``K-1``). For sequence
        packing, any tap whose source position ``t - (K-1) + j`` belongs to a different
        document than ``t`` must be dropped, otherwise the first ``K-1`` tokens of a packed
        document leak the previous document's tail. Implemented as an explicit shifted sum
        (``K`` is small, e.g. 4) with a per-tap same-segment mask - numerically identical to
        the monolithic conv when there are no boundaries.

        Args:
            conv_input: ``(batch, seq, conv_dim)`` Q/K/V projection stream.
            seg_ids: ``(batch, seq)`` per-token document id (padding may be ``-1``).

        Returns:
            Convolution output, same shape as ``conv_input`` (pre-activation).
        """
        kernel = self.conv1d.weight.value  # [kernel_size, 1, conv_dim] (HIO, depthwise)
        acc_dtype = jnp.promote_types(jnp.promote_types(conv_input.dtype, kernel.dtype), jnp.float32)
        return causal_depthwise_conv1d_sp(
            conv_input,
            kernel,
            seq_dim=1,
            segment_ids=seg_ids,
            compute_dtype=acc_dtype,
            accum_dtype=acc_dtype,
            output_dtype=conv_input.dtype,
            sp_axis=getattr(self.config, "sequence_axis_name", "sp"),
        )

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz: Float[Array, "batch seq proj_dim"],
        mixed_ba: Float[Array, "batch seq ba_dim"],
    ):
        """Unpack HF's grouped packed QKVZ/beta-alpha runtime layout.

        Qwen3-Next stores ``q``, ``k``, ``v``, ``z`` per *query head*
        (interleaved within the channel axis) and ``b``/``a`` per *value
        head* (also interleaved). This helper splits the packed
        projections into the four QKVZ streams plus the two BA streams
        with the correct per-head reshapes so the downstream
        gated-delta-rule code sees one tensor per logical role.

        Args:
            mixed_qkvz: Output of the packed ``in_proj_qkvz`` projection,
                shape ``(batch, seq, num_k_heads * (2 * head_k_dim +
                2 * expand_ratio * head_v_dim))``.
            mixed_ba: Output of the packed ``in_proj_ba`` projection,
                shape ``(batch, seq, num_k_heads * 2 * expand_ratio)``.

        Returns:
            Six-tuple ``(query, key, value, z, beta, alpha)`` with shapes
            ``(batch, seq, num_k_heads, head_k_dim)`` for query/key,
            ``(batch, seq, num_v_heads, head_v_dim)`` for value/z, and
            ``(batch, seq, num_v_heads)`` for beta/alpha.
        """
        batch, seq, _ = mixed_qkvz.shape

        expand_ratio = self.num_v_heads // self.num_k_heads
        per_head_dim = 2 * self.head_k_dim + 2 * self.head_v_dim * expand_ratio
        mixed_qkvz = mixed_qkvz.reshape(batch, seq, self.num_k_heads, per_head_dim)

        split_sizes = [
            self.head_k_dim,
            self.head_k_dim,
            expand_ratio * self.head_v_dim,
            expand_ratio * self.head_v_dim,
        ]
        query, key, value, z = jnp.split(
            mixed_qkvz,
            [split_sizes[0], split_sizes[0] + split_sizes[1], split_sizes[0] + split_sizes[1] + split_sizes[2]],
            axis=-1,
        )

        value = value.reshape(batch, seq, self.num_v_heads, self.head_v_dim)
        z = z.reshape(batch, seq, self.num_v_heads, self.head_v_dim)

        ba_per_head = 2 * expand_ratio
        mixed_ba = mixed_ba.reshape(batch, seq, self.num_k_heads, ba_per_head)
        beta, alpha = jnp.split(mixed_ba, [expand_ratio], axis=-1)
        beta = beta.reshape(batch, seq, self.num_v_heads)
        alpha = alpha.reshape(batch, seq, self.num_v_heads)

        return query, key, value, z, beta, alpha

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo | None,
        cache_view: RecurrentCacheView | None = None,
        cache_metadata: RecurrentMetadata | None = None,
        single_token_slot_maps: tuple[Array, Array] | None = None,
    ) -> AttentionLayerOutput:
        """Forward pass through the linear attention layer.

        Uses GatedDeltaNet for efficient linear complexity attention with:
        - Causal 1D convolution for local context
        - Delta rule recurrence for global context
        - Gated output normalization

        Args:
            hidden_states (Array): Input tensor of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo): Mask information for padding handling.
            cache_view (RecurrentCacheView | None, optional): Cache view for incremental
                decoding with conv and recurrent states. Defaults to None.
            cache_metadata (RecurrentMetadata | None, optional): Cache metadata. Defaults to None.

        Returns:
            AttentionLayerOutput: Contains attention output and updated cache view.
        """
        if mask_info is not None:
            q_mask: Array | None = typing.cast("Array | None", mask_info.q_attention_mask)
            if q_mask is not None and q_mask.shape[1] != hidden_states.shape[1]:
                q_mask = q_mask[:, : hidden_states.shape[1]]
            hidden_states = apply_mask_to_padding_states(hidden_states, q_mask)

        batch_size, seq_len, _ = hidden_states.shape
        is_inference = seq_len == 1 and cache_view is not None
        if is_shared_prefix_recurrent_view(cache_view):
            # Prefix-shared training views run only the multi-token chunked path (verified with gradients
            # through the initial state); keep them out of the packed, grouped-decode and single-step branches.
            if seq_len < 2:
                raise NotImplementedError("Prefix-shared linear attention requires at least two tokens per pass.")
            if cache_metadata is not None:
                raise NotImplementedError("Prefix-shared linear attention does not take cache metadata.")
        # Sequence packing: only treat stored segment ids as packed boundaries when the
        # mask is not trivially all-valid (MaskInfo.dynamic_init synthesizes an all-zero
        # ``_q_segment_ids`` with ``all_valid=True`` when ``attention_mask=None``).
        # Directly checking ``all_valid`` and reading ``_q_segment_ids`` keeps packed
        # training exact while avoiding unnecessary XLA segmented fallbacks on GPU.
        seg_ids = None
        if mask_info is not None and seq_len > 1 and not getattr(mask_info, "all_valid", False):
            # seq_len == 1 is autoregressive decode: slicing packed ids to one
            # position would keep position 0's id (-1 under left padding),
            # mismarking the live token; the decode paths carry state via the
            # cache and need no segment reset.
            seg_ids = getattr(mask_info, "_q_segment_ids", None)
        if seg_ids is not None:
            seg_ids = _normalize_packed_segment_ids(seg_ids, seq_len)

        sp_axis = getattr(self.config, "sequence_axis_name", "sp")
        expand_ratio = self.num_v_heads // self.num_k_heads
        active_tp_size = _qwen3_next_tp_size(self.config)
        pre_sharded_conv = self.uses_merged_split_proj and active_tp_size > 1
        split_qkv_raw: tuple[Array, Array, Array] | None = None
        if self.uses_merged_split_proj:
            merged_projs = (self.in_proj_qkvz, self.in_proj_ba)
            if (
                not pre_sharded_conv
                and cache_view is None
                and can_fuse_column_linears(
                    merged_projs,
                    hidden_states,
                    config=self.config,
                    tp_size=active_tp_size,
                )
            ):
                projected_qkvz, mixed_ba = fused_column_projections_and_split(
                    merged_projs,
                    hidden_states,
                    checkpoint_tag="ssm_input_proj",
                )
            else:
                projected_qkvz = checkpoint_name(self.in_proj_qkvz(hidden_states), "ssm_input_proj")
                mixed_ba = checkpoint_name(self.in_proj_ba(hidden_states), "ssm_input_proj")
            if pre_sharded_conv:
                conv_input, z_flat = self.linear_attention_layout.split_projected_qkvz_pre_sharded(projected_qkvz)
            else:
                conv_input, z_flat = self.linear_attention_layout.split_projected_qkvz(projected_qkvz)
            z = z_flat.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
            beta, alpha = self.linear_attention_layout.split_projected_ba(mixed_ba, self.num_v_heads)
        elif self.uses_split_proj:
            split_projs = (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
            can_fuse_split = cache_view is None and can_fuse_column_linears(
                split_projs,
                hidden_states,
                config=self.config,
                tp_size=active_tp_size,
            )
            use_split_qkv_gpu_conv = (
                can_fuse_split
                and seg_ids is None
                and jax.default_backend() == "gpu"
                and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                and not is_mpmd_mesh(self.config.mesh)
                and active_tp_size <= 1
                and hidden_states.dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
                and resolve_sp_halo_context(
                    hidden_states,
                    int(seq_len),
                    self.config.linear_conv_kernel_dim - 1,
                    seq_dim=1,
                    sp_axis=sp_axis,
                )[1]
                is None
            )
            if use_split_qkv_gpu_conv:
                # Split in_proj_qkv directly into (q_raw, k_raw, v_raw) inside the
                # single fused forward split and run causal_conv1d_split3 so we never
                # slice conv_output along axis -1 or concatenate [dq, dk, dv] in bwd.
                q_raw, k_raw, v_raw, z_flat, beta, alpha = fused_column_projections_and_split(
                    split_projs,
                    hidden_states,
                    checkpoint_tag="ssm_input_proj",
                    leaf_splits=((self.key_dim, self.key_dim, self.value_dim), None, None, None),
                )
                split_qkv_raw = (q_raw, k_raw, v_raw)
                conv_input = q_raw
            elif can_fuse_split:
                projected_qkv, z_flat, beta, alpha = fused_column_projections_and_split(
                    split_projs,
                    hidden_states,
                    checkpoint_tag="ssm_input_proj",
                )
                conv_input = projected_qkv
            else:
                projected_qkv = checkpoint_name(self.in_proj_qkv(hidden_states), "ssm_input_proj")
                z_flat = checkpoint_name(self.in_proj_z(hidden_states), "ssm_input_proj")
                beta = checkpoint_name(self.in_proj_b(hidden_states), "ssm_input_proj")
                alpha = checkpoint_name(self.in_proj_a(hidden_states), "ssm_input_proj")
                conv_input = projected_qkv
            z = z_flat.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        else:
            packed_projs = (self.in_proj_qkvz, self.in_proj_ba)
            if cache_view is None and can_fuse_column_linears(
                packed_projs,
                hidden_states,
                config=self.config,
                tp_size=active_tp_size,
            ):
                projected_qkvz, projected_ba = fused_column_projections_and_split(
                    packed_projs,
                    hidden_states,
                    checkpoint_tag="ssm_input_proj",
                )
            else:
                projected_qkvz = checkpoint_name(self.in_proj_qkvz(hidden_states), "ssm_input_proj")
                projected_ba = checkpoint_name(self.in_proj_ba(hidden_states), "ssm_input_proj")
            query, key, value, z, beta, alpha = self.fix_query_key_value_ordering(projected_qkvz, projected_ba)
            query_flat = query.reshape(batch_size, seq_len, -1)
            key_flat = key.reshape(batch_size, seq_len, -1)
            value_flat = value.reshape(batch_size, seq_len, -1)
            conv_input = jnp.concatenate([query_flat, key_flat, value_flat], axis=-1)

        alpha_raw = alpha
        beta_raw = beta

        A = -jnp.exp(self.A_log.value.astype(jnp.float32))
        alpha_biased = alpha.astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32)
        decay = A[None, None, :] * jax.nn.softplus(alpha_biased)
        beta = jax.nn.sigmoid(beta)

        new_conv_state = None

        packed_query_start_loc = getattr(cache_metadata, "query_start_loc", None) if cache_metadata is not None else None
        packed_num_seqs = getattr(cache_metadata, "num_seqs", None) if cache_metadata is not None else None
        packed_context_lens = getattr(cache_metadata, "context_lens", None) if cache_metadata is not None else None
        packed_recurrent_state_indices = (
            getattr(cache_metadata, "recurrent_state_indices", None) if cache_metadata is not None else None
        )
        packed_spec_recurrent_commit = (
            getattr(cache_metadata, "spec_recurrent_commit", None) if cache_metadata is not None else None
        )
        rank_major_packed = packed_query_start_loc is not None and getattr(packed_query_start_loc, "ndim", 0) == 2
        use_packed_state_updates = (
            cache_view is not None
            and cache_view.conv_state is not None
            and cache_view.recurrent_state is not None
            and (batch_size == 1 or rank_major_packed)
            and packed_query_start_loc is not None
            and packed_num_seqs is not None
        )

        output: jax.Array | None = None
        new_cache_view = None
        if use_packed_state_updates:
            conv_states = cache_view.conv_state
            recurrent_states = cache_view.recurrent_state
            # bf16 is the smallest dtype that preserves silu precision for conv outputs.
            conv_output_dtype = jnp.bfloat16 if self.dtype in lowfloats else self.dtype

            kernel = self.conv1d.weight  # [kernel_size, 1, conv_dim]
            kernel = jnp.squeeze(kernel, axis=1).T  # [conv_dim, kernel_size]

            if rank_major_packed:
                force_dp_recurrent_scan_prefill = bool(self.config.force_dp_recurrent_scan_prefill)
                dp_recurrent_scan_max_prefill = int(self.config.dp_recurrent_scan_prefill_max_seq_len)
                seq_len_static = int(conv_input.shape[1])
                use_dp_recurrent_scan_prefill = (
                    jax.default_backend() == "tpu"
                    and seq_len_static > 1
                    and (force_dp_recurrent_scan_prefill or seq_len_static <= dp_recurrent_scan_max_prefill)
                )
                # Direct-DMA Pallas GDN kernels (cs in {64, 128}) use PrefetchScalarGridSpec +
                # input_output_aliases inside shard_map, which cannot be jax.vmapped across DP ranks.
                use_dp_pallas_chunk_loop = (
                    jax.default_backend() == "tpu"
                    and is_inference_mode()
                    and bool(self.config.use_ragged_gdr)
                    and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                    and int(self.config.ragged_gdr_chunk_size) in (64, 128)
                    and int(self.head_k_dim) == 128
                    and int(self.head_v_dim) == 128
                )
                use_dp_rank_loop = use_dp_recurrent_scan_prefill or use_dp_pallas_chunk_loop
                query_start_loc_by_rank = jnp.asarray(packed_query_start_loc, dtype=jnp.int32)
                rows_per_rank = int(query_start_loc_by_rank.shape[1] - 1)
                dp_size = int(query_start_loc_by_rank.shape[0])
                state_rows = dp_size * rows_per_rank
                if conv_states.shape[0] < state_rows or recurrent_states.shape[0] < state_rows:
                    raise ValueError("Rank-major Qwen3-Next packed updates require one recurrent row per DP-local slot.")

                request_distribution = getattr(cache_metadata, "request_distribution", None)
                if request_distribution is not None and getattr(request_distribution, "ndim", 0) == 2:
                    num_requests_by_rank = jnp.asarray(request_distribution[:, 2], dtype=jnp.int32)
                else:
                    scheduled_by_rank = query_start_loc_by_rank[:, 1:] - query_start_loc_by_rank[:, :-1]
                    num_requests_by_rank = jnp.sum(scheduled_by_rank > 0, axis=1).astype(jnp.int32)

                conv_states_by_rank = conv_states[:state_rows].reshape(dp_size, rows_per_rank, *conv_states.shape[1:])
                recurrent_states_by_rank = recurrent_states[:state_rows].reshape(
                    dp_size,
                    rows_per_rank,
                    *recurrent_states.shape[1:],
                )
                if packed_recurrent_state_indices is None:
                    state_indices_by_rank = jnp.broadcast_to(
                        jnp.arange(rows_per_rank, dtype=jnp.int32)[None, :],
                        (dp_size, rows_per_rank),
                    )
                else:
                    state_indices_raw = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32)
                    state_indices_by_rank = state_indices_raw.reshape(dp_size, rows_per_rank)

                if packed_context_lens is None:
                    context_lens_by_rank = jnp.zeros((dp_size, rows_per_rank), dtype=jnp.int32)
                    use_context_lens = False
                else:
                    context_lens_by_rank = jnp.asarray(packed_context_lens, dtype=jnp.int32)[:state_rows].reshape(
                        dp_size,
                        rows_per_rank,
                    )
                    use_context_lens = True

                # Fast rank-major SPMD DP path: run one ``shard_map`` over ``(dp_axis, head_axis)``
                # so every (dp_rank, tp_rank) device executes its local single-token fused Pallas
                # decode kernel or direct-pool chunked Pallas GDN kernel in parallel with zero
                # cross-DP collectives, zero Python DP unrolling, and zero outer gather/scatter.
                use_ragged_dp = (
                    is_inference_mode()
                    and bool(self.config.use_ragged_gdr)
                    and packed_spec_recurrent_commit is None
                    and seq_len > 0
                    and rows_per_rank > 0
                )
                gdr_meta_dp = self.ragged_gdr_op.get_impl_metadata() if use_ragged_dp else None
                stage_mesh_dp = (
                    (resolve_stage_mesh(gdr_meta_dp.mesh, arr=conv_input) or gdr_meta_dp.mesh)
                    if gdr_meta_dp is not None
                    else None
                )
                dp_axis = (
                    resolve_attention_data_parallel_axis(self.config.runtime_sharding_resolver)
                    if stage_mesh_dp is not None
                    else None
                )
                use_dp_shard_map = (
                    use_ragged_dp
                    and stage_mesh_dp is not None
                    and dp_axis is not None
                    and int(mesh_axis_size(stage_mesh_dp, dp_axis)) == dp_size
                )

                if use_dp_shard_map:
                    assert gdr_meta_dp is not None
                    gdr_mode_dp = self.ragged_gdr_op.get_mode(query=conv_input, BTHD=False)
                    shardings_dp = gdr_meta_dp.get_shardings(gdr_mode_dp, layout="bthd")
                    raw_head_axis = shardings_dp.query[2] if shardings_dp.query is not None else None
                    dp_axis_set = {dp_axis} if isinstance(dp_axis, str) else set(dp_axis)
                    if raw_head_axis is not None:
                        head_axis_set = {raw_head_axis} if isinstance(raw_head_axis, str) else set(raw_head_axis)
                        if dp_axis_set & head_axis_set:
                            raw_head_axis = None
                    tp_size_dp = int(mesh_axis_size(stage_mesh_dp, raw_head_axis))
                    split_sizes_dp = (self.key_dim, self.key_dim, self.value_dim)
                    can_head_shard_dp = (
                        raw_head_axis is not None
                        and tp_size_dp > 1
                        and self.num_k_heads % tp_size_dp == 0
                        and self.num_v_heads % tp_size_dp == 0
                        and all(s % tp_size_dp == 0 for s in split_sizes_dp)
                    )
                    head_axis_dp = raw_head_axis if can_head_shard_dp else None
                    local_n_kq = self.num_k_heads // tp_size_dp if can_head_shard_dp else self.num_k_heads
                    local_n_v = self.num_v_heads // tp_size_dp if can_head_shard_dp else self.num_v_heads

                    cfg_tp_axis_dp = tensor_parallel_axis(self.config)
                    cfg_tp_size_dp = int(mesh_axis_size(stage_mesh_dp, cfg_tp_axis_dp))
                    pre_sharded_matches_head_dp = (
                        pre_sharded_conv
                        and can_head_shard_dp
                        and _normalize_axis_key(head_axis_dp) == _normalize_axis_key(cfg_tp_axis_dp)
                        and tp_size_dp == cfg_tp_size_dp
                    )
                    if pre_sharded_matches_head_dp:
                        conv_input_dp, kernel_dp = conv_input, kernel
                    elif can_head_shard_dp:
                        base_conv_in, base_kernel = (
                            _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, split_sizes_dp, cfg_tp_size_dp)
                            if (pre_sharded_conv and cfg_tp_size_dp > 1)
                            else (conv_input, kernel)
                        )
                        conv_input_dp = reorder_conv_features_for_sharding(base_conv_in, split_sizes_dp, tp_size_dp, -1)
                        kernel_dp = reorder_conv_features_for_sharding(base_kernel, split_sizes_dp, tp_size_dp, 0)
                    else:
                        conv_input_dp, kernel_dp = (
                            _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, split_sizes_dp, cfg_tp_size_dp)
                            if (pre_sharded_conv and cfg_tp_size_dp > 1)
                            else (conv_input, kernel)
                        )

                    local_meta_dp = OperationMetadata(
                        runtime_dtype=gdr_meta_dp.runtime_dtype,
                        runtime_softmax_dtype=gdr_meta_dp.runtime_softmax_dtype,
                        sequence_axis_name=gdr_meta_dp.sequence_axis_name,
                        platform=gdr_meta_dp.platform,
                        backend=gdr_meta_dp.backend,
                        axis_policy=gdr_meta_dp.axis_policy,
                        operation_configs=gdr_meta_dp.operation_configs,
                        _stored_mesh=None,
                    )
                    local_ragged_gdr_op = RaggedGatedDeltaRule(local_meta_dp)
                    use_single_token_decode_dp = inference_mode_single_token_rows()
                    jax_stage_mesh_dp = getattr(stage_mesh_dp, "jax_mesh", stage_mesh_dp)

                    def _dp_shard_body(
                        l_x,
                        l_b,
                        l_a,
                        l_w,
                        l_cp,
                        l_rp,
                        l_A,
                        l_dt,
                        l_qsl,
                        l_num_req,
                        l_ctx,
                        l_slots,
                    ):
                        qsl_i = l_qsl[0]
                        num_req_i = l_num_req[0]
                        ctx_i = l_ctx[0]
                        slots_i = l_slots[0]
                        if use_single_token_decode_dp:
                            row_ids = jnp.arange(rows_per_rank, dtype=jnp.int32)
                            starts = qsl_i[:-1]
                            lens = qsl_i[1:] - starts
                            advance = (
                                (row_ids < num_req_i)
                                & (lens == 1)
                                & (starts >= 0)
                                & (starts < seq_len)
                                & (slots_i >= 0)
                                & (slots_i < rows_per_rank)
                            )
                            has_prefix = (
                                (ctx_i - lens) > 0 if use_context_lens else jnp.ones((rows_per_rank,), dtype=jnp.bool_)
                            )
                            tok = jnp.clip(starts, 0, seq_len - 1)
                            dest = jnp.where(advance, tok, seq_len)
                            token_slots = jnp.full((seq_len,), -1, dtype=jnp.int32).at[dest].set(slots_i, mode="drop")
                            token_init = jnp.zeros((seq_len,), dtype=jnp.bool_).at[dest].set(has_prefix, mode="drop")
                            out_i, new_cp, new_rp = local_ragged_gdr_op.forward_conv_decode(
                                l_x[0],
                                l_b[0],
                                l_a[0],
                                l_w,
                                l_cp,
                                l_rp,
                                l_A,
                                l_dt,
                                token_slots,
                                token_init,
                                n_kq=local_n_kq,
                                n_v=local_n_v,
                                d_k=self.head_k_dim,
                                d_v=self.head_v_dim,
                                use_qk_l2norm=True,
                                apply_silu=True,
                                conv_output_dtype=conv_output_dtype,
                                out_dtype=jnp.float32,
                                pre_sharded=False,
                                mesh=None,
                                head_axis=None,
                                allow_axis_fallback=False,
                            )
                            return out_i[None, ...], new_cp, new_rp

                        new_cp, new_rp, out_i = _apply_qwen3_next_packed_updates_ragged(
                            conv_states=l_cp,
                            recurrent_states=l_rp,
                            conv_input=l_x,
                            kernel=l_w,
                            query_start_loc=qsl_i,
                            num_requests=num_req_i,
                            num_k_heads=local_n_kq,
                            head_k_dim=self.head_k_dim,
                            num_v_heads=local_n_v,
                            head_v_dim=self.head_v_dim,
                            conv_output_dtype=conv_output_dtype,
                            ragged_gdr_op=local_ragged_gdr_op,
                            alpha_raw=l_a,
                            beta_raw=l_b,
                            A_log=l_A,
                            dt_bias=l_dt,
                            context_lens=ctx_i if use_context_lens else None,
                            spec_recurrent_commit=None,
                            state_indices=slots_i,
                            pre_sharded_conv=False,
                            disable_recurrent_scan_prefill=not use_dp_recurrent_scan_prefill,
                            ragged_gdr_chunk_size=int(self.config.ragged_gdr_chunk_size),
                            force_recurrent_scan_prefill=bool(self.config.force_recurrent_scan_prefill),
                            recurrent_scan_prefill_max_seq_len=int(self.config.recurrent_scan_prefill_max_seq_len),
                            already_sharded_in_shard_map=True,
                        )
                        return out_i[None, ...], new_cp, new_rp

                    conv_states_dp = conv_states if int(conv_states.shape[0]) == state_rows else conv_states[:state_rows]
                    recurrent_states_dp = (
                        recurrent_states
                        if int(recurrent_states.shape[0]) == state_rows
                        else recurrent_states[:state_rows]
                    )
                    stream_spec = PartitionSpec(dp_axis, None, head_axis_dp)
                    kernel_spec = PartitionSpec(head_axis_dp, None)
                    conv_pool_spec = PartitionSpec(dp_axis, head_axis_dp, None)
                    rec_pool_spec = PartitionSpec(dp_axis, head_axis_dp, None, None)
                    head_vec_spec = PartitionSpec(head_axis_dp)
                    row_2d_spec = PartitionSpec(dp_axis, None)
                    row_1d_spec = PartitionSpec(dp_axis)
                    out_dp_spec = PartitionSpec(dp_axis, None, head_axis_dp, None)

                    token_outputs, updated_conv_dp, updated_rec_dp = jax.shard_map(
                        _dp_shard_body,
                        mesh=jax_stage_mesh_dp,
                        in_specs=(
                            stream_spec,
                            stream_spec,
                            stream_spec,
                            kernel_spec,
                            conv_pool_spec,
                            rec_pool_spec,
                            head_vec_spec,
                            head_vec_spec,
                            row_2d_spec,
                            row_1d_spec,
                            row_2d_spec,
                            row_2d_spec,
                        ),
                        out_specs=(out_dp_spec, conv_pool_spec, rec_pool_spec),
                        check_vma=False,
                    )(
                        conv_input_dp,
                        beta_raw[:, :seq_len],
                        alpha_raw[:, :seq_len],
                        kernel_dp,
                        conv_states_dp,
                        recurrent_states_dp,
                        self.A_log.value,
                        self.dt_bias.value,
                        query_start_loc_by_rank,
                        num_requests_by_rank,
                        context_lens_by_rank,
                        state_indices_by_rank,
                    )
                    if int(conv_states.shape[0]) == state_rows:
                        conv_states = updated_conv_dp
                    else:
                        conv_states = conv_states.at[:state_rows].set(updated_conv_dp)
                    if int(recurrent_states.shape[0]) == state_rows:
                        recurrent_states = updated_rec_dp
                    else:
                        recurrent_states = recurrent_states.at[:state_rows].set(updated_rec_dp)
                    output = token_outputs
                else:

                    def _rank_update(args):
                        (
                            conv_state_i,
                            recurrent_state_i,
                            conv_input_i,
                            qsl_i,
                            num_requests_i,
                            alpha_i,
                            beta_i,
                            ctx_i,
                            state_idx_i,
                        ) = args
                        row_ids = jnp.arange(rows_per_rank, dtype=jnp.int32)
                        row_lens_i = qsl_i[1 : rows_per_rank + 1] - qsl_i[:rows_per_rank]
                        live_rows = (
                            (row_ids < num_requests_i)
                            & (row_lens_i > 0)
                            & (state_idx_i >= 0)
                            & (state_idx_i < rows_per_rank)
                        )
                        safe_state_idx = jnp.clip(state_idx_i, 0, rows_per_rank - 1)
                        selected_conv_state = conv_state_i[safe_state_idx]
                        selected_recurrent_state = recurrent_state_i[safe_state_idx]
                        updated_conv_state, updated_recurrent_state, token_output = _apply_qwen3_next_packed_updates(
                            conv_states=selected_conv_state,
                            recurrent_states=selected_recurrent_state,
                            conv_input=conv_input_i[None, ...],
                            beta=jax.nn.sigmoid(beta_i[None, ...]),
                            decay=A[None, None, :]
                            * jax.nn.softplus(
                                alpha_i[None, ...].astype(jnp.float32) + self.dt_bias.value.astype(jnp.float32)
                            ),
                            kernel=kernel,
                            query_start_loc=qsl_i,
                            num_requests=num_requests_i,
                            key_dim=self.key_dim,
                            num_k_heads=self.num_k_heads,
                            head_k_dim=self.head_k_dim,
                            num_v_heads=self.num_v_heads,
                            head_v_dim=self.head_v_dim,
                            expand_ratio=expand_ratio,
                            conv_output_dtype=conv_output_dtype,
                            gdr_op=self.gdr_op,
                            ragged_gdr_op=self.ragged_gdr_op,
                            alpha_raw=alpha_i[None, ...],
                            beta_raw=beta_i[None, ...],
                            A_log=self.A_log.value,
                            dt_bias=self.dt_bias.value,
                            context_lens=ctx_i if use_context_lens else None,
                            spec_recurrent_commit=None,
                            pre_sharded_conv=pre_sharded_conv,
                            disable_recurrent_scan_prefill=not use_dp_recurrent_scan_prefill,
                            use_ragged_gdr=bool(self.config.use_ragged_gdr),
                            ragged_gdr_chunk_size=int(self.config.ragged_gdr_chunk_size),
                            force_recurrent_scan_prefill=bool(self.config.force_recurrent_scan_prefill),
                            recurrent_scan_prefill_max_seq_len=int(self.config.recurrent_scan_prefill_max_seq_len),
                        )
                        scatter_idx = jnp.where(live_rows, state_idx_i, rows_per_rank)
                        conv_state_i = conv_state_i.at[scatter_idx].set(updated_conv_state, mode="drop")
                        recurrent_state_i = recurrent_state_i.at[scatter_idx].set(updated_recurrent_state, mode="drop")
                        return conv_state_i, recurrent_state_i, token_output

                    if use_dp_rank_loop:
                        updated_conv_by_rank_list = []
                        updated_recurrent_by_rank_list = []
                        token_outputs_list = []
                        for rank_idx in range(dp_size):
                            conv_i, recurrent_i, output_i = _rank_update(
                                (
                                    conv_states_by_rank[rank_idx],
                                    recurrent_states_by_rank[rank_idx],
                                    conv_input[rank_idx],
                                    query_start_loc_by_rank[rank_idx],
                                    num_requests_by_rank[rank_idx],
                                    alpha_raw[rank_idx],
                                    beta_raw[rank_idx],
                                    context_lens_by_rank[rank_idx],
                                    state_indices_by_rank[rank_idx],
                                )
                            )
                            updated_conv_by_rank_list.append(conv_i)
                            updated_recurrent_by_rank_list.append(recurrent_i)
                            token_outputs_list.append(output_i)
                        updated_conv_by_rank = jnp.stack(updated_conv_by_rank_list, axis=0)
                        updated_recurrent_by_rank = jnp.stack(updated_recurrent_by_rank_list, axis=0)
                        token_outputs = jnp.stack(token_outputs_list, axis=0)
                    else:
                        updated_conv_by_rank, updated_recurrent_by_rank, token_outputs = jax.vmap(_rank_update)(
                            (
                                conv_states_by_rank,
                                recurrent_states_by_rank,
                                conv_input,
                                query_start_loc_by_rank,
                                num_requests_by_rank,
                                alpha_raw,
                                beta_raw,
                                context_lens_by_rank,
                                state_indices_by_rank,
                            )
                        )

                    conv_states = conv_states.at[:state_rows].set(
                        updated_conv_by_rank.reshape(state_rows, *conv_states.shape[1:])
                    )
                    recurrent_states = recurrent_states.at[:state_rows].set(
                        updated_recurrent_by_rank.reshape(state_rows, *recurrent_states.shape[1:])
                    )
                    output = token_outputs
            else:
                query_start_loc = jnp.asarray(packed_query_start_loc, dtype=jnp.int32)
                num_seqs_arr = jnp.asarray(packed_num_seqs, dtype=jnp.int32).reshape(-1)
                num_requests = num_seqs_arr[0]
                num_rows = int(query_start_loc.shape[0]) - 1
                num_pool_slots = int(conv_states.shape[0])
                use_ragged = is_inference_mode() and bool(self.config.use_ragged_gdr)
                single_token_eligible = (
                    use_ragged
                    and packed_spec_recurrent_commit is None
                    and seq_len > 0
                    and num_rows > 0
                    and num_pool_slots > 0
                )
                if single_token_eligible and inference_mode_single_token_rows():
                    # eSurge's single-token decode twin: every row carries at most one token.
                    # Run the fused in-place Conv1D + SiLU + L2Norm + GDN decode kernel
                    # directly on the full state pools (zero lax.switch, zero gather/scatter).
                    if single_token_slot_maps is not None and int(single_token_slot_maps[0].shape[0]) == int(seq_len):
                        token_slots, token_init = single_token_slot_maps
                    else:
                        token_slots, token_init = _compute_single_token_slot_maps(
                            query_start_loc=query_start_loc,
                            num_requests=num_requests,
                            packed_recurrent_state_indices=packed_recurrent_state_indices,
                            packed_context_lens=packed_context_lens,
                            seq_len=int(seq_len),
                            num_pool_slots=num_pool_slots,
                        )

                    gdr_metadata = self.ragged_gdr_op.get_impl_metadata()
                    gdr_mode = self.ragged_gdr_op.get_mode(query=conv_input, BTHD=False)
                    shardings_bthd = gdr_metadata.get_shardings(gdr_mode, layout="bthd")
                    head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
                    stage_mesh_dec = resolve_stage_mesh(gdr_metadata.mesh, arr=conv_input) or gdr_metadata.mesh
                    tp_size_dec = int(mesh_axis_size(stage_mesh_dec, head_axis))
                    split_sizes_dec = (self.key_dim, self.key_dim, self.value_dim)
                    use_head_sharded_dec = (
                        stage_mesh_dec is not None
                        and head_axis is not None
                        and tp_size_dec > 1
                        and self.num_k_heads % tp_size_dec == 0
                        and self.num_v_heads % tp_size_dec == 0
                        and all(s % tp_size_dec == 0 for s in split_sizes_dec)
                    )
                    cfg_tp_axis_dec = tensor_parallel_axis(self.config)
                    cfg_tp_size_dec = int(mesh_axis_size(stage_mesh_dec, cfg_tp_axis_dec))
                    pre_sharded_dec = (
                        pre_sharded_conv
                        and use_head_sharded_dec
                        and _normalize_axis_key(head_axis) == _normalize_axis_key(cfg_tp_axis_dec)
                        and tp_size_dec == cfg_tp_size_dec
                    )
                    if pre_sharded_conv and not pre_sharded_dec and cfg_tp_size_dec > 1:
                        conv_input_dec, kernel_dec = _deinterleave_pre_sharded_conv_inputs(
                            conv_input, kernel, split_sizes_dec, cfg_tp_size_dec
                        )
                    else:
                        conv_input_dec, kernel_dec = conv_input, kernel
                    token_outputs, conv_states, recurrent_states = self.ragged_gdr_op.forward_conv_decode(
                        conv_input_dec[0],
                        beta_raw[0, :seq_len],
                        alpha_raw[0, :seq_len],
                        kernel_dec,
                        conv_states,
                        recurrent_states,
                        self.A_log.value,
                        self.dt_bias.value,
                        token_slots,
                        token_init,
                        n_kq=self.num_k_heads,
                        n_v=self.num_v_heads,
                        d_k=self.head_k_dim,
                        d_v=self.head_v_dim,
                        use_qk_l2norm=True,
                        apply_silu=True,
                        conv_output_dtype=conv_output_dtype,
                        out_dtype=jnp.float32,
                        pre_sharded=pre_sharded_dec,
                        mesh=stage_mesh_dec,
                        head_axis=head_axis,
                        allow_axis_fallback=True,
                    )
                    output = token_outputs[None, ...]
                else:
                    # Direct-pool ragged mode avoids outer gather/scatter of the full state pools
                    # when using the in-place chunked Pallas GDN kernel (TPU, cs in {64, 128})
                    # or in-place TileLang ragged conv1d + ragged GDN v2 (GPU).
                    if use_ragged:
                        _dp_meta = self.ragged_gdr_op.get_impl_metadata()
                        _dp_mode = self.ragged_gdr_op.get_mode(query=conv_input, BTHD=False)
                        _dp_shardings = _dp_meta.get_shardings(_dp_mode, layout="bthd")
                        _dp_head_axis = _dp_shardings.query[2] if _dp_shardings.query is not None else None
                        _dp_mesh = resolve_stage_mesh(_dp_meta.mesh, arr=conv_input) or _dp_meta.mesh
                        _dp_chunk_size = int(self.config.ragged_gdr_chunk_size)
                        if _dp_chunk_size == 128 and int(seq_len) <= 64:
                            _dp_chunk_size = 64
                        _dp_direct_eligible = _qwen3_next_fast_pallas_chunk_eligible(
                            ragged_gdr_op=self.ragged_gdr_op,
                            stage_mesh=_dp_mesh,
                            head_axis=_dp_head_axis,
                            num_k_heads=self.num_k_heads,
                            head_k_dim=self.head_k_dim,
                            num_v_heads=self.num_v_heads,
                            head_v_dim=self.head_v_dim,
                            chunk_size=_dp_chunk_size,
                            conv_output_dtype=conv_output_dtype,
                            recurrent_states_dtype=recurrent_states.dtype,
                        ) or _qwen3_next_gpu_direct_pool_eligible(
                            ragged_gdr_op=self.ragged_gdr_op,
                            conv_input_dtype=conv_input.dtype,
                            conv_states_dtype=conv_states.dtype,
                            kernel_dtype=kernel.dtype,
                            conv_output_dtype=conv_output_dtype,
                            recurrent_states_dtype=recurrent_states.dtype,
                            num_pool_slots=num_pool_slots,
                            num_recurrent_pool_slots=int(recurrent_states.shape[0]),
                            num_rows=num_rows,
                        )
                    else:
                        _dp_direct_eligible = False
                    use_direct_pool = (
                        _dp_direct_eligible
                        and packed_recurrent_state_indices is not None
                        and packed_spec_recurrent_commit is None
                        and not bool(self.config.force_recurrent_scan_prefill)
                    )
                    pool_states = None
                    direct_state_indices = None
                    if use_direct_pool:
                        direct_state_indices = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)[
                            :num_rows
                        ]
                    elif packed_recurrent_state_indices is not None and packed_spec_recurrent_commit is None:
                        pool_states = (conv_states, recurrent_states)
                        row_slots = jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)[:num_rows]
                        read_slots = jnp.clip(row_slots, 0, num_pool_slots - 1)
                        conv_states = conv_states[read_slots]
                        recurrent_states = recurrent_states[read_slots]

                    conv_states, recurrent_states, token_outputs = _apply_qwen3_next_packed_updates(
                        conv_states=conv_states,
                        recurrent_states=recurrent_states,
                        conv_input=conv_input,
                        beta=beta,
                        decay=decay,
                        kernel=kernel,
                        query_start_loc=query_start_loc,
                        num_requests=num_requests,
                        key_dim=self.key_dim,
                        num_k_heads=self.num_k_heads,
                        head_k_dim=self.head_k_dim,
                        num_v_heads=self.num_v_heads,
                        head_v_dim=self.head_v_dim,
                        expand_ratio=expand_ratio,
                        conv_output_dtype=conv_output_dtype,
                        gdr_op=self.gdr_op,
                        ragged_gdr_op=self.ragged_gdr_op,
                        alpha_raw=alpha_raw,
                        beta_raw=beta_raw,
                        A_log=self.A_log.value,
                        dt_bias=self.dt_bias.value,
                        context_lens=packed_context_lens,
                        spec_recurrent_commit=packed_spec_recurrent_commit,
                        state_indices=direct_state_indices,
                        pre_sharded_conv=pre_sharded_conv,
                        use_ragged_gdr=bool(self.config.use_ragged_gdr),
                        ragged_gdr_chunk_size=int(self.config.ragged_gdr_chunk_size),
                        force_recurrent_scan_prefill=bool(self.config.force_recurrent_scan_prefill),
                        recurrent_scan_prefill_max_seq_len=int(self.config.recurrent_scan_prefill_max_seq_len),
                    )
                    if pool_states is not None:
                        # Rows without tokens (eSurge points padding rows at slot 0) and out-of-range slots write nothing.
                        row_lens = query_start_loc[1:] - query_start_loc[:-1]
                        live = (
                            (jnp.arange(num_rows, dtype=jnp.int32) < num_requests)
                            & (row_lens > 0)
                            & (row_slots >= 0)
                            & (row_slots < num_pool_slots)
                        )
                        write_slots = jnp.where(live, row_slots, num_pool_slots)
                        pool_conv, pool_recurrent = pool_states
                        conv_states = pool_conv.at[write_slots].set(
                            conv_states[:num_rows].astype(pool_conv.dtype), mode="drop"
                        )
                        recurrent_states = pool_recurrent.at[write_slots].set(
                            recurrent_states[:num_rows].astype(pool_recurrent.dtype), mode="drop"
                        )
                    output = token_outputs[None, ...]

            new_cache_view = cache_view.replace(
                conv_state=conv_states,
                recurrent_state=recurrent_states,
            )

        if use_packed_state_updates:
            if output is None or new_cache_view is None:
                raise RuntimeError("Packed state update did not produce output/cache state.")
            output = self.norm(output, z)
            output = output.reshape(batch_size, seq_len, -1)
            output = _apply_tp_last_axis_sharding(output, self.config)
            output = self.out_proj(output)
            output = apply_logical_sharding(
                output,
                dynamic_axes=common_types.HiddenStateSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

            return AttentionLayerOutput(attention_output=output, attention_weight=None, cache_view=new_cache_view)

        if split_qkv_raw is not None:
            from ejkernel.modules import causal_conv1d_split3 as _ejkernel_causal_conv1d_split3

            q_raw, k_raw, v_raw = split_qkv_raw
            kernel = self.conv1d.weight.value[:, 0, :].T
            bias_param = getattr(self.conv1d, "bias", None)
            bias_val = bias_param.value if bias_param is not None else None
            conv_mesh = conv_in_specs = conv_out_specs = None
            conv_platform: str | None = None
            ambient = jax.sharding.get_abstract_mesh()
            if ambient.empty or not ambient.manual_axes:
                stage_mesh = resolve_stage_mesh(self.config.mesh, arr=q_raw)
                jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
                if jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
                    resolver = getattr(self.config, "runtime_sharding_resolver", None)
                    b_ax = None
                    if resolver is not None:
                        h_spec = resolver.with_mesh(stage_mesh).resolve(
                            dynamic_axes=common_types.HiddenStateSharding,
                            shape=q_raw.shape,
                        )
                        cand_b_ax = h_spec[0] if len(h_spec) == 3 else None
                        b_size = int(mesh_axis_size(stage_mesh, cand_b_ax))
                        if b_size > 1 and batch_size % b_size == 0 and b_size == int(jax_mesh.size):
                            b_ax = cand_b_ax
                    if b_ax is not None:
                        conv_mesh = jax_mesh
                        conv_in_specs = (
                            PartitionSpec(b_ax, None, None),
                            PartitionSpec(None, None),
                            PartitionSpec(None),
                            PartitionSpec(b_ax, None, None),
                            PartitionSpec(b_ax, None),
                        )
                        conv_out_specs = PartitionSpec(b_ax, None, None)
                    else:
                        conv_platform = "xla"
            conv_query, conv_key, conv_value = _ejkernel_causal_conv1d_split3(
                q_raw,
                k_raw,
                v_raw,
                kernel,
                bias_val,
                None,
                activation="silu",
                platform=conv_platform,
                mesh=conv_mesh,
                in_specs=conv_in_specs,
                out_specs=conv_out_specs,
            )
            conv_query = checkpoint_name(conv_query.astype(q_raw.dtype), "ssm_conv_out")
            conv_key = checkpoint_name(conv_key.astype(k_raw.dtype), "ssm_conv_out")
            conv_value = checkpoint_name(conv_value.astype(v_raw.dtype), "ssm_conv_out")
        else:
            if cache_view is not None:
                conv_output_dtype = jnp.bfloat16 if self.dtype in lowfloats else self.dtype
                conv_output, new_conv_state = apply_conv_with_state(
                    conv_input,
                    self.conv1d,
                    cache_view.conv_state,
                    is_inference=is_inference,
                    d_conv=self.config.linear_conv_kernel_dim,
                    output_dtype=conv_output_dtype,
                    reuse_partial_state=False,
                    sp_axis=sp_axis,
                )
            elif seg_ids is not None:
                # Sequence packing: the causal depthwise conv reaches back ``d_conv-1`` tokens,
                # so the first tokens of a packed document would otherwise mix in the previous
                # document's tail. Run a segment-aware conv that zeros any tap crossing a
                # document boundary (exact; ``d_conv`` is small).
                conv_output = jax.nn.silu(self._segment_aware_depthwise_conv(conv_input, seg_ids))
            else:
                # Training/prefill without cache: use explicit (K-1)-token ppermute halo under SP > 1
                # so sequence-sharded training never gathers the full sequence; under SP == 1 preserve
                # the existing direct / stage-replicated conv dispatch.
                _, active_sp, _, _ = resolve_sp_halo_context(
                    conv_input,
                    int(seq_len),
                    self.config.linear_conv_kernel_dim - 1,
                    seq_dim=1,
                    sp_axis=sp_axis,
                )
                if active_sp is not None:
                    kernel = self.conv1d.weight.value
                    conv_dtype = getattr(self.conv1d, "dtype", None) or jnp.promote_types(conv_input.dtype, kernel.dtype)
                    conv_output = jax.nn.silu(
                        causal_depthwise_conv1d_sp(
                            conv_input,
                            kernel,
                            seq_dim=1,
                            compute_dtype=conv_dtype,
                            accum_dtype=jnp.promote_types(conv_dtype, jnp.float32),
                            output_dtype=conv_input.dtype,
                            sp_axis=sp_axis,
                        )
                    )
                elif (
                    jax.default_backend() == "gpu"
                    and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
                    and not is_mpmd_mesh(self.config.mesh)
                    and not pre_sharded_conv
                    and _qwen3_next_tp_size(self.config) <= 1
                    and conv_input.dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
                ):
                    from ejkernel.modules import causal_conv1d as _ejkernel_causal_conv1d

                    kernel = self.conv1d.weight.value[:, 0, :].T
                    bias_param = getattr(self.conv1d, "bias", None)
                    bias_val = bias_param.value if bias_param is not None else None
                    conv_mesh = conv_in_specs = conv_out_specs = None
                    ambient = jax.sharding.get_abstract_mesh()
                    if ambient.empty or not ambient.manual_axes:
                        stage_mesh = resolve_stage_mesh(self.config.mesh, arr=conv_input)
                        jax_mesh = getattr(stage_mesh, "jax_mesh", stage_mesh)
                        if jax_mesh is not None and getattr(jax_mesh, "size", 1) > 1:
                            resolver = getattr(self.config, "runtime_sharding_resolver", None)
                            b_ax = None
                            if resolver is not None:
                                h_spec = resolver.with_mesh(stage_mesh).resolve(
                                    dynamic_axes=common_types.HiddenStateSharding,
                                    shape=conv_input.shape,
                                )
                                cand_b_ax = h_spec[0] if len(h_spec) == 3 else None
                                b_size = int(mesh_axis_size(stage_mesh, cand_b_ax))
                                if b_size > 1 and batch_size % b_size == 0:
                                    b_ax = cand_b_ax
                            if b_ax is not None:
                                conv_mesh = jax_mesh
                                conv_in_specs = (
                                    PartitionSpec(b_ax, None, None),
                                    PartitionSpec(None, None),
                                    PartitionSpec(None),
                                    PartitionSpec(b_ax, None, None),
                                    PartitionSpec(b_ax, None),
                                )
                                conv_out_specs = PartitionSpec(b_ax, None, None)
                    conv_output = _ejkernel_causal_conv1d(
                        conv_input,
                        kernel,
                        bias_val,
                        None,
                        None,
                        activation="silu",
                        return_conv_state=False,
                        mesh=conv_mesh,
                        in_specs=conv_in_specs,
                        out_specs=conv_out_specs,
                    ).astype(conv_input.dtype)
                elif (self.uses_split_proj or self.uses_merged_split_proj) and not is_mpmd_mesh(self.config.mesh):
                    conv_output = jax.nn.silu(self.conv1d(conv_input))
                else:
                    conv_output = jax.nn.silu(self._stage_replicated_depthwise_conv(conv_input))
                conv_output = checkpoint_name(conv_output, "ssm_conv_out")

            deinterleaved_conv = (
                split_interleaved_segments_last_axis(
                    conv_output,
                    (self.key_dim, self.key_dim, self.value_dim),
                    config=self.config,
                )
                if pre_sharded_conv
                else None
            )
            if deinterleaved_conv is not None:
                conv_query, conv_key, conv_value = deinterleaved_conv
            else:
                conv_query = conv_output[:, :, : self.key_dim]
                conv_key = conv_output[:, :, self.key_dim : self.key_dim * 2]
                conv_value = conv_output[:, :, self.key_dim * 2 :]

        query = conv_query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = conv_key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = conv_value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        query = apply_logical_sharding(
            query,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        key = apply_logical_sharding(
            key,
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        value = apply_logical_sharding(
            value,
            dynamic_axes=common_types.AttnKVSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        recurrent_state = None
        if cache_view is not None and cache_view.recurrent_state is not None:
            recurrent_state = cache_view.recurrent_state

        if expand_ratio > 1:
            grouped_decode = is_inference and recurrent_state is not None
        else:
            grouped_decode = False

        use_grouped_gdr_prefill = bool(getattr(self.config, "use_grouped_gdr_prefill", True))
        use_grouped_gdr_prefill = use_grouped_gdr_prefill and _qwen3_next_grouped_gdr_prefill_is_local_valid(
            num_k_heads=self.num_k_heads,
            num_v_heads=self.num_v_heads,
            config=self.config,
        )
        if expand_ratio > 1 and not grouped_decode and not use_grouped_gdr_prefill:
            query = jnp.repeat(query, expand_ratio, axis=2)
            key = jnp.repeat(key, expand_ratio, axis=2)
            query = apply_logical_sharding(
                query,
                dynamic_axes=common_types.AttnQSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )
            key = apply_logical_sharding(
                key,
                dynamic_axes=common_types.AttnKVSharding,
                partition_manager=self.config.runtime_sharding_resolver,
            )

        if grouped_decode:
            output, new_recurrent_state = apply_grouped_single_step_gdr(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                recurrent_state=recurrent_state,
                gdr_op=self.gdr_op,
            )
            new_recurrent_state = _preserve_array_sharding(
                new_recurrent_state,
                partition_manager=self.config.runtime_sharding_resolver,
                partition_axis=self.config.partition_axis,
            )
        else:
            gdr_extra = {}
            if seg_ids is not None:
                gdr_extra["seg_ids"] = seg_ids  # packed training: reset recurrence per document
            gdr_output: GatedDeltaRuleOutput = self.gdr_op(
                query=query,
                key=key,
                value=value,
                beta=beta,
                decay=decay,
                conv_state=None,  # conv_state is handled separately above
                recurrent_state=recurrent_state,
                **gdr_extra,
            )
            output = gdr_output.attention_outputs
            new_recurrent_state = gdr_output.recurrent_state
        if output is None:
            raise RuntimeError("Grouped delta rule did not return attention outputs.")

        z = apply_logical_sharding(
            z,
            dynamic_axes=common_types.AttnQSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        output = self.norm(output, z)
        if cache_view is None:
            output = checkpoint_name(output, "ssm_norm_out")
        output = output.reshape(batch_size, seq_len, -1)
        output = _apply_tp_last_axis_sharding(output, self.config)
        output = self.out_proj(output)
        output = apply_logical_sharding(
            output,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        new_cache_view = cache_view
        if cache_view is not None and not use_packed_state_updates:
            new_cache_view = cache_view.replace(
                conv_state=new_conv_state if new_conv_state is not None else cache_view.conv_state,
                recurrent_state=new_recurrent_state,
            )

        return AttentionLayerOutput(
            attention_output=output,
            attention_weight=None,
            cache_view=new_cache_view,
        )  # pyright: ignore[reportReturnType]


class Qwen3NextDecoderLayer(spx.Module):
    """Qwen3Next transformer decoder layer.

    Combines either full or linear attention with MoE or dense MLP,
    based on layer configuration.

    Attributes:
        config: Model configuration.
        layer_idx: Index of this layer.
        is_full_attention: Whether this layer uses full attention.
        is_moe: Whether this layer uses MoE FFN.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        layer_idx: int,
    ):
        """Initialize Qwen3Next decoder layer.

        Args:
            config (Qwen3NextConfig): Model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
            layer_idx (int): Index of this layer in the model.
        """
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx

        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)

        if self.is_full_attention:
            self.self_attn = Qwen3NextFullAttention(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )
        else:
            self.linear_attn = Qwen3NextLinearAttention(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
                layer_idx=layer_idx,
            )

        if self.is_moe:
            self.mlp = Qwen3NextSparseMoeBlock(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )
        else:
            self.mlp = Qwen3NextMLP(
                config=config,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

        self.input_layernorm = Qwen3NextRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.post_attention_layernorm = Qwen3NextRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def forward(
        self,
        hidden_states: Float[Array, "batch seq_len hidden_dim"],
        mask_info: MaskInfo,
        position_ids: Int[Array, "batch seq_len"],
        mode: common_types.RUNTIME_MODE_TYPES,  # type: ignore
        cache_view: TransformerCacheView | RaggedPagesCacheView | RecurrentCacheView | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesCacheView | OperationsMetadata | None = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        frequencies: Float[Array, "seq_len head_dim"] | None = None,
        shared_global_kv: tuple[Array, Array, MaskInfo | None, Array | None] | None = None,
        return_shared_kv: bool = False,
        single_token_slot_maps: tuple[Array, Array] | None = None,
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple[Array, Array, MaskInfo | None, Array | None] | None]:
        """Forward pass through the decoder layer.

        Applies pre-normalization architecture with either full or linear attention,
        followed by either MoE or dense MLP based on layer configuration.

        Args:
            hidden_states (Array): Input tensor of shape (batch, seq_len, hidden_dim).
            mask_info (MaskInfo): Attention mask information including causal masks.
            position_ids (Array): Position indices for tokens, shape (batch, seq_len).
            mode (RUNTIME_MODE_TYPES): Runtime mode (train, decode) for optimization.
            cache_view (TransformerCacheView | RaggedPagesCacheView | RecurrentCacheView | None, optional):
                Cache view for KV or recurrent state caching. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesCacheView | OperationsMetadata | None, optional):
                Cache metadata. Defaults to None.
            output_attentions (bool, optional): Whether to return attention weights. Defaults to False.
            output_router_logits (bool, optional): Whether to return MoE router logits. Defaults to False.
            frequencies (Array | None, optional): Precomputed RoPE frequencies. Defaults to None.

        Returns:
            DecoderLayerOutput: Contains hidden states, optional attention weights,
                optional router logits, and cache view.
        """
        normed_hidden = self.input_layernorm(hidden_states)

        captured_kv = None
        if self.is_full_attention:
            attn_res = self.self_attn(
                normed_hidden,
                mask_info,
                position_ids,
                mode,
                cache_view,
                cache_metadata,
                output_attentions,
                frequencies,
                shared_global_kv=shared_global_kv,
                return_shared_kv=return_shared_kv,
            )
            if return_shared_kv:
                attn_outputs, captured_kv = attn_res
            else:
                attn_outputs = attn_res
        else:
            attn_outputs = self.linear_attn(
                normed_hidden,
                mask_info,
                cache_view,
                cache_metadata,
                single_token_slot_maps=single_token_slot_maps,
            )

        attn_output = attn_outputs.attention_output
        attn_weight = attn_outputs.attention_weight
        cache_view = attn_outputs.cache_view
        hidden_states = checkpoint_name(hidden_states + attn_output, "residual")

        feed_forward_input = self.post_attention_layernorm(hidden_states)

        router_logits = None
        if self.is_moe:
            feed_forward_output = self.mlp(feed_forward_input)
            feed_forward_output, router_logits = feed_forward_output
        elif self.config.use_scan_mlp:
            feed_forward_output = blockwise_ffn(
                self.mlp,
                feed_forward_input,
                self.config.scan_mlp_chunk_size,
            )
        else:
            feed_forward_output = self.mlp(feed_forward_input)

        hidden_states = checkpoint_name(hidden_states + feed_forward_output, "residual")

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )

        decoder_out = DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=cache_view,
        )
        if return_shared_kv:
            return decoder_out, captured_kv
        return decoder_out


class Qwen3NextLoopGate(LoopGate):
    """Per-token Gated Progressive Update block for Qwen3Next / Qwen3.5 looped execution.

    Thin alias of :class:`easydel.layers.LoopGate` pinned to :class:`Qwen3NextRMSNorm`
    for backward compatibility with existing Qwen3Next / Qwen3.5 checkpoints and imports.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        init_bias: float,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        super().__init__(
            config=config,
            init_bias=init_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            norm_cls=Qwen3NextRMSNorm,
            rngs=rngs,
        )


@register_module(TaskType.BASE_MODULE, config=Qwen3NextConfig, model_type="qwen3_next")
class Qwen3NextModel(EasyDeLBaseModule):
    """Qwen3Next base transformer model.

    Implements the core transformer architecture with hybrid attention
    (alternating between full and linear attention) and MoE FFN layers.

    Attributes:
        config: Model configuration.
        embed_tokens: Token embedding layer.
        layers: List of decoder layers.
        norm: Final layer normalization.
    """

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3Next base model.

        Args:
            config (Qwen3NextConfig): Model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        config.validate_loop_config()

        with self.assign_layer_stage(0, total_layers=config.num_hidden_layers):
            self.embed_tokens = Embed(
                config.vocab_size,
                config.hidden_size,
                embedding_init=jax.nn.initializers.normal(stddev=config.initializer_range),
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

        linear_ordinals: dict[int, int] = {}
        moe_ordinals: dict[int, int] = {}
        _lin_ord = 0
        _moe_ord = 0
        for _idx in range(config.num_hidden_layers):
            if not config.is_full_attention_layer(_idx):
                linear_ordinals[_idx] = _lin_ord
                _lin_ord += 1
            if config.is_moe_layer(_idx):
                moe_ordinals[_idx] = _moe_ord
                _moe_ord += 1

        def _build_layer(layer_idx: int) -> Qwen3NextDecoderLayer:
            remat_layer_block = resolve_hybrid_remat_layer_cls(
                Qwen3NextDecoderLayer,
                policy=config.gradient_checkpointing,
                is_full_attention=config.is_full_attention_layer(layer_idx),
                is_moe=config.is_moe_layer(layer_idx),
                layer_idx=layer_idx,
                linear_idx=linear_ordinals.get(layer_idx),
                moe_idx=moe_ordinals.get(layer_idx),
                save_names=config.gradient_checkpointing_targets,
                exclude_names=config.gradient_checkpointing_targets,
            )
            return remat_layer_block(
                config=config,
                layer_idx=layer_idx,
                dtype=dtype,
                param_dtype=param_dtype,
                precision=precision,
                rngs=rngs,
            )

        self.layers = nn.ModuleList([])
        for layer_idx in range(config.num_hidden_layers):
            with self.assign_layer_stage(layer_idx, total_layers=config.num_hidden_layers):
                self.layers.append(_build_layer(layer_idx))
        self._init_loop_modules(rngs=rngs, norm_cls=Qwen3NextRMSNorm, layer_builder=_build_layer)
        final_layer_idx = max(0, config.num_hidden_layers - 1)
        with self.assign_layer_stage(final_layer_idx, total_layers=config.num_hidden_layers):
            self.norm = Qwen3NextRMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )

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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        trace: bool = False,
    ) -> MoeModelOutput:
        """Forward pass through the Qwen3Next base model.

        Processes input tokens through embedding, all decoder layers with hybrid
        attention (full and linear), optional MoE layers, and final normalization.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch, seq_len).
                Must be provided if inputs_embeds is None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                (batch, seq_len, hidden_size). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask to avoid attention on
                padding tokens, shape (batch, seq_len). Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information for attention
                operations. Defaults to None.
            position_ids (Array | None, optional): Position indices for each token, shape
                (batch, seq_len). Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights
                from all layers. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return hidden states
                from all layers. Defaults to None.
            output_router_logits (bool | None, optional): Whether to return MoE router
                logits from all MoE layers. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode (train/decode) for
                optimizations. Auto-detected if None. Defaults to None.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cache with precomputed states for generation. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Metadata for cache management. Defaults to None.

        Returns:
            MoeModelOutput: Contains last_hidden_state, optional hidden_states, optional
                attentions, updated past_key_values, and optional router_logits.

        Raises:
            ValueError: If both input_ids and inputs_embeds are provided or both are None.
            AssertionError: If sequence_length exceeds max_position_embeddings.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )
        if inputs_embeds is None:
            inputs_embeds = checkpoint_name(self.embed_tokens(input_ids.astype("i4")), "embeddings")

        sequence_length = inputs_embeds.shape[1]
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        all_router_logits = () if output_router_logits else None
        all_attentions = () if output_attentions else None
        all_hidden_states = () if output_hidden_states else None
        assert sequence_length <= self.config.max_position_embeddings, (
            f"Maximum Position Embedding Reached ! "
            f"(Expected <= {self.config.max_position_embeddings} got {sequence_length})"
        )
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids

        hidden_states = inputs_embeds
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)

        hidden_states = apply_logical_sharding(
            hidden_states,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        views = past_key_values.views if past_key_values is not None else None
        has_cache_views = views is not None and any(v is not None for v in views)
        needs_trace_cache = mode == common_types.MODE_DECODE or has_cache_views

        trace_layers = self._layer_scan_trace(
            trace,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=needs_trace_cache or output_router_logits or self.config.is_looped,
        )
        cache_views = views if trace_layers else None

        frequencies = self.frequencies
        single_token_slot_maps = _precompute_single_token_slot_maps(
            self.config,
            views,
            cache_metadata,
            batch_size=int(hidden_states.shape[0]),
            seq_len=int(sequence_length),
        )

        loop_aux_hidden_states: tuple[Array, ...] | None = None
        if self.config.is_looped:

            def _loop_step(block, h, cache_view, shared_global_kv=None, return_shared_kv=False):
                return block(
                    hidden_states=h,
                    mask_info=mask_info,
                    position_ids=position_ids,
                    mode=mode,
                    cache_view=cache_view,
                    cache_metadata=cache_metadata,
                    output_attentions=output_attentions,
                    output_router_logits=output_router_logits,
                    frequencies=frequencies,
                    shared_global_kv=shared_global_kv,
                    return_shared_kv=return_shared_kv,
                    single_token_slot_maps=single_token_slot_maps,
                )

            (
                hidden_states,
                all_hidden_states,
                all_attentions,
                all_router_logits,
                loop_aux_hidden_states,
            ) = self._run_looped_layers(
                layers=self.layers,
                hidden_states=hidden_states,
                step_fn=_loop_step,
                mask_info=mask_info,
                cache_views=cache_views,
                past_key_values=past_key_values,
                trace_layers=trace_layers,
                can_scan=not trace and not needs_trace_cache,
                scan_scope="text",
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
                output_router_logits=output_router_logits,
                return_loop_aux_states=True,
            )
        else:

            def _layer_loop(block, carry):
                """Apply a single Qwen3Next decoder layer inside the layer-stack scan.

                Body of ``self.layers.scan``; runs ``block`` on the current
                hidden states (alternating full-attention and linear-attention
                layers), optionally accumulates per-layer hidden states,
                attention weights, and MoE router logits, and returns the
                updated carry tuple.
                """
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
                        output_attentions=output_attentions,
                        output_router_logits=output_router_logits,
                        frequencies=frequencies,
                        single_token_slot_maps=single_token_slot_maps,
                    )
                hidden_states = self._mark_layer_stage_boundary(layer_outputs.hidden_states, idx, layers=self.layers)
                if output_attentions:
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
        hidden_states = self.norm(hidden_states)
        hidden_states = checkpoint_name(hidden_states, "model_output")
        if loop_aux_hidden_states is not None:
            loop_aux_hidden_states = tuple(
                checkpoint_name(self.norm(aux_h), "model_output") for aux_h in loop_aux_hidden_states
            )
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
            loop_aux_hidden_states=loop_aux_hidden_states,
        )

    def get_encoder(self) -> None:
        """Get the encoder component of the model.

        Raises:
            NotImplementedError: Qwen3Next is a decoder-only model.
        """
        raise NotImplementedError("This is a decoder-only model and does not have an encoder.")

    def get_decoder(self) -> "Qwen3NextModel":
        """Get the decoder component of the model.

        Returns:
            The model itself as Qwen3Next is a decoder-only architecture.
        """
        return self

    def get_lm_head(self) -> None:
        """Get the language model head.

        Raises:
            NotImplementedError: Base model does not have a language model head.
        """
        raise NotImplementedError("The base model does not have a language model head.")

    def get_embedding(self) -> Embed:
        """Get the embedding layer of the model.

        Returns:
            The token embedding layer.
        """
        return self.embed_tokens


@register_module(TaskType.CAUSAL_LM, config=Qwen3NextConfig, model_type="qwen3_next")
class Qwen3NextForCausalLM(BaseCausalLMModule[Qwen3NextModel, Qwen3NextConfig]):  # type: ignore
    """Qwen3Next model with a causal language modeling head.

    Extends the base Qwen3NextModel with a linear output layer for
    next-token prediction.

    Attributes:
        model: Base Qwen3NextModel.
        lm_head: Linear projection to vocabulary.
    """

    _task_type = TaskType.CAUSAL_LM
    _model_type = "qwen3_next"
    _config_class = Qwen3NextConfig

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        """Initialize Qwen3Next model for causal language modeling.

        Args:
            config (Qwen3NextConfig): Model configuration.
            dtype (jnp.dtype, optional): Data type for computation. Defaults to jnp.bfloat16.
            param_dtype (jnp.dtype, optional): Data type for parameters. Defaults to jnp.bfloat16.
            precision (jax.lax.PrecisionLike, optional): Numerical precision. Defaults to None.
            rngs (spx.Rngs): Random number generator state.
        """
        super().__init__(
            config=config,
            base_model_class=Qwen3NextModel,
            base_model_name="model",
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
            lm_head_bias=False,
            router_aux_loss_coef=getattr(config, "router_aux_loss_coef", None),
        )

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
        mode: common_types.RUNTIME_MODE_TYPES | None = None,  # type: ignore
        past_key_values: TransformerCache | RaggedPagesCache | HybridCache | None = None,
        cache_metadata: TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None = None,
        apply_lm_head: bool = True,
    ) -> MoeCausalLMOutput:
        """Forward pass for causal language modeling with MoE auxiliary loss.

        Args:
            input_ids (Array | None, optional): Input token IDs of shape (batch, seq_len).
                Must be provided if inputs_embeds is None.
            inputs_embeds (Array | None, optional): Pre-computed input embeddings of shape
                (batch, seq_len, hidden_size). Defaults to None.
            attention_mask (Array | None, optional): Boolean mask to avoid attention on
                padding tokens, shape (batch, seq_len). Defaults to None.
            mask_info (MaskInfo | None, optional): Advanced mask information for attention
                operations. Defaults to None.
            position_ids (Array | None, optional): Position indices for each token, shape
                (batch, seq_len). Defaults to None.
            output_attentions (bool | None, optional): Whether to return attention weights
                from all layers. Defaults to None.
            output_hidden_states (bool | None, optional): Whether to return hidden states
                from all layers. Defaults to None.
            output_router_logits (bool | None, optional): Whether to return MoE router
                logits from all MoE layers. Defaults to None.
            mode (RUNTIME_MODE_TYPES | None, optional): Runtime mode (train/decode) for
                optimizations. Auto-detected if None. Defaults to None.
            past_key_values (TransformerCache | RaggedPagesCache | HybridCache | None, optional):
                Cache with precomputed states for generation. Defaults to None.
            cache_metadata (TransformerMetadata | RaggedPagesMetadata | OperationsMetadata | None, optional):
                Metadata for cache management. Defaults to None.
            apply_lm_head (bool, optional): Whether to apply the language model head
                projection. Defaults to True.

        Returns:
            MoeCausalLMOutput: Contains logits, optional hidden_states, optional attentions,
                updated past_key_values, optional router_logits, and optional aux_loss.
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
    "Qwen3NextConfig",
    "Qwen3NextForCausalLM",
    "Qwen3NextLoopGate",
    "Qwen3NextModel",
    "compute_loop_gate_stats",
    "materialize_missing_loop_state",
]
