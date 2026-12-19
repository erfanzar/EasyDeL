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

"""Qwen3Next hybrid full-attention, GatedDeltaNet linear-attention, and MoE implementation."""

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
from easydel.infra.utils import ACT2FN, ArrayParam, blockwise_ffn
from easydel.layers import (
    ColumnParallelLinear,
    FusedColumnLayout,
    FusedSegment,
    GatedMoEExperts,
    LoopGate,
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
)
from easydel.layers.linears import tp_sharded_column_linear, tp_sharded_column_matmul
from easydel.layers.moe._sparse_block import SharedExpertMoeBlock
from easydel.layers.norms import RMSNorm, lowfloats
from easydel.modules._base import BaseCausalLMModule, BaseDecoderModel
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


def l2norm_decode(x: Array, *, axis: int = -1, eps: float = 1e-6) -> Array:
    """Decode-time L2 normalization matching ejkernel's rsqrt reference path."""
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=axis, keepdims=True) + eps)


def _apply_tp_last_axis_sharding(x: Array, config: Qwen3NextConfig) -> Array:
    """Pin projection outputs to the TP axis while keeping residuals replicated."""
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
    return heads if tp_size <= 1 or heads % tp_size != 0 else heads // tp_size


def _qwen3_next_grouped_gdr_prefill_is_local_valid(
    *, num_k_heads: int, num_v_heads: int, config: Qwen3NextConfig
) -> bool:
    """Whether grouped-GDR prefill remains valid after local TP head sharding."""
    local_k_heads = _qwen3_next_local_head_count(num_k_heads, config)
    local_v_heads = _qwen3_next_local_head_count(num_v_heads, config)
    return local_k_heads > 0 and local_v_heads % local_k_heads == 0


def _qwen3_next_full_attention_layout(*, q_size: int, kv_size: int) -> FusedColumnLayout:
    """Build the fused ``[Q | K | V]`` column-parallel layout for full attention."""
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
    """Packed Qwen3-Next linear-attention ``[q|k|v|z]`` and ``[b|a]`` checkpoint/runtime layout."""

    key_dim: int
    value_dim: int
    config: Qwen3NextConfig

    @property
    def qkvz_segment_sizes(self) -> tuple[int, int, int, int]:
        """Per-segment widths ``(key_dim, key_dim, value_dim, value_dim)``."""
        return (self.key_dim, self.key_dim, self.value_dim, self.value_dim)

    def split_projected_qkvz(self, projected_qkvz: Array) -> tuple[Array, Array]:
        """Split packed ``[q|k|v|z]`` into ``(conv_input, z)`` respecting TP interleaving."""
        conv_input = keep_interleaved_segments_last_axis(
            projected_qkvz, self.qkvz_segment_sizes, (0, 1, 2), config=self.config
        )
        z_parts = split_interleaved_segments_last_axis(projected_qkvz, self.qkvz_segment_sizes, config=self.config)
        if conv_input is None or z_parts is None:
            return tuple(jnp.split(projected_qkvz, [self.key_dim * 2 + self.value_dim], axis=-1))
        return conv_input, z_parts[3]

    def split_projected_qkvz_pre_sharded(self, projected_qkvz: Array) -> tuple[Array, Array]:
        """Shard-local split of TP-interleaved ``[q|k|v|z]`` keeping ``[Q_r|K_r|V_r]`` order."""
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
        return with_tp_last_axis_sharding(conv_local, self.config), with_tp_last_axis_sharding(z_local, self.config)

    def split_projected_ba(self, projected_ba: Array, num_v_heads: int) -> tuple[Array, Array]:
        """Split packed ``[beta|alpha]`` into per-value-head ``(beta, alpha)``."""
        ba_parts = split_interleaved_segments_last_axis(projected_ba, (num_v_heads, num_v_heads), config=self.config)
        if ba_parts is None:
            return tuple(jnp.split(projected_ba, [num_v_heads], axis=-1))
        return ba_parts

    def reform_param(self) -> dict[str, typing.Any]:
        """Build HF <-> EasyDeL checkpoint reform rules for QKVZ and BA projections."""

        def _qkvz(torch, qkv, z):
            q, k, v = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=0)
            return torch_interleave_segments_for_tp(torch, (q, k, v, z), tp_size=_qwen3_next_tp_size(self.config))

        def _qkvz_inverse(torch, qkvz):
            z_dim = int(qkvz.shape[0]) - self.key_dim - self.key_dim - self.value_dim
            q, k, v, z = torch_deinterleave_segments_for_tp(
                torch,
                qkvz,
                (self.key_dim, self.key_dim, self.value_dim, z_dim),
                tp_size=_qwen3_next_tp_size(self.config),
            )
            return torch.cat((q, k, v), dim=0).contiguous(), z

        def _qkvz_native(qkv, z):
            q, k, v = jnp.split(qkv, [self.key_dim, self.key_dim * 2], axis=-1)
            return interleave_segments_last_axis((q, k, v, z), tp_size=_qwen3_next_tp_size(self.config))

        def _ba_native(beta, alpha):
            return interleave_segments_last_axis((beta, alpha), tp_size=_qwen3_next_tp_size(self.config))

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
    *, key_dim: int, value_dim: int, config: Qwen3NextConfig
) -> dict[str, typing.Any]:
    """Build linear-attention QKVZ/BA fusion reform-param rules."""
    return Qwen3NextLinearAttentionLayout(key_dim=key_dim, value_dim=value_dim, config=config).reform_param()


def _build_qwen3_next_linear_attention_reform_param(
    *, key_dim: int, value_dim: int, config: Qwen3NextConfig, include_qkvz_fusion: bool
) -> dict[str, typing.Any]:
    """Build conv1d permutation and optional QKVZ/BA fusion checkpoint reform rules."""

    def _conv1d_weight(tensor):
        if include_qkvz_fusion:
            tp_size = _qwen3_next_tp_size(config)
            if tp_size > 1 and key_dim % tp_size == 0 and value_dim % tp_size == 0:
                import torch

                q, k, v = torch.split(tensor, (key_dim, key_dim, value_dim), dim=0)
                tensor = torch_interleave_segments_for_tp(torch, (q, k, v), tp_size=tp_size)
        return tensor.permute(2, 1, 0).contiguous()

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
            _build_qwen3_next_linear_attention_fusion_reform_param(key_dim=key_dim, value_dim=value_dim, config=config)
        )
    return reform_param


def _preserve_array_sharding(
    value: Array,
    *,
    partition_manager: RuntimeShardingResolver | None,
    partition_axis: PartitionAxis | None,
) -> Array:
    """Re-impose canonical recurrent-state sharding on a freshly built array."""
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
    """Single-token grouped GDR decode step without materializing repeated Q/K heads."""
    batch_size, _, num_k_heads, _head_dim = query.shape
    num_v_heads = value.shape[2]
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    expand_ratio = num_v_heads // num_k_heads

    if use_qk_l2norm:
        query = l2norm_decode(query, axis=-1, eps=1e-6)
        key = l2norm_decode(key, axis=-1, eps=1e-6)

    input_dtype = query.dtype
    decode_fn = gdr_op.grouped_gdr_decode if gdr_op is not None else GatedDeltaRuleOp.grouped_gdr_decode_jax
    output, new_state = decode_fn(
        query=query[:, 0, :, :],
        key=key[:, 0, :, :],
        value=value[:, 0, :, :].reshape(batch_size, num_k_heads, expand_ratio, -1),
        beta=beta[:, 0, :].reshape(batch_size, num_k_heads, expand_ratio),
        decay=decay[:, 0, :].reshape(batch_size, num_k_heads, expand_ratio) if decay is not None else None,
        recurrent_state=recurrent_state,
    )
    return output.reshape(batch_size, 1, num_v_heads, -1).astype(input_dtype), new_state


QWEN3_NEXT_PACKED_PREFILL_BATCH_CAP = 8


def _apply_qwen3_next_depthwise_conv_sequence(
    inputs: Float[Array, "batch seq_len conv_dim"],
    kernel: Float[Array, "conv_dim d_conv"],
    *,
    output_dtype: jnp.dtype,
) -> Float[Array, "batch seq_len conv_dim"]:
    """Run causal depthwise 1-D convolution + SiLU over a dense sequence batch."""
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
    """Scatter valid row updates into ``base`` via sequential ``dynamic_update_slice``."""

    def _scatter_one(i, acc):
        slot = slots[i]
        update_row = jax.lax.dynamic_index_in_dim(updates, i, axis=0, keepdims=False)
        existing_row = jax.lax.dynamic_index_in_dim(acc, slot, axis=0, keepdims=False)
        row = jnp.where(valid[i], update_row.astype(acc.dtype), existing_row)
        return jax.lax.dynamic_update_slice_in_dim(acc, row[None], slot, axis=0)

    return jax.lax.fori_loop(0, slots.shape[0], _scatter_one, base)


def _finalize_qwen3_next_conv_state_from_combined(
    combined_inputs: Float[Array, "batch total_seq_len conv_dim"],
    total_lengths: Int[Array, "batch"],
    *,
    d_conv: int,
    output_dtype: jnp.dtype,
) -> Float[Array, "batch conv_dim d_conv"]:
    """Extract the trailing ``d_conv`` conv-state window per slot in ``[conv_dim, d_conv]`` layout."""
    conv_dim = combined_inputs.shape[2]
    max_seq = combined_inputs.shape[1]

    def _extract_one(row, length):
        start = jnp.clip(length - d_conv, 0, max_seq - d_conv)
        return jax.lax.dynamic_slice(row, (start, 0), (d_conv, conv_dim)).T.astype(output_dtype)

    return jax.vmap(_extract_one)(combined_inputs, total_lengths)


def _commit_spec_candidates(
    conv_states: Array,
    recurrent_states: Array,
    spec_recurrent_commit: Array | None,
    *,
    num_slots: int,
    slot_ids: Array,
    candidate_count: int,
) -> tuple[Array, Array]:
    """Promote accepted speculative prefix states from prefix-major candidate rows into base slots."""
    if candidate_count <= 0 or spec_recurrent_commit is None:
        return conv_states, recurrent_states
    num_pool_slots = conv_states.shape[0]
    commit = jnp.asarray(spec_recurrent_commit, dtype=jnp.int32)
    raw_prefix = commit[1, :num_slots]
    commit_active = (commit[0, :num_slots] > 0) & (raw_prefix > 0) & (raw_prefix <= int(candidate_count))
    candidate_rows = num_slots + (raw_prefix - 1) * num_slots + slot_ids
    safe_rows = jnp.clip(candidate_rows, 0, num_pool_slots - 1)
    row_valid = commit_active & (candidate_rows < num_pool_slots)
    conv_states = conv_states.at[:num_slots].set(
        jnp.where(row_valid[:, None, None], conv_states[safe_rows], conv_states[:num_slots]).astype(conv_states.dtype)
    )
    recurrent_states = recurrent_states.at[:num_slots].set(
        jnp.where(row_valid[:, None, None, None], recurrent_states[safe_rows], recurrent_states[:num_slots]).astype(
            recurrent_states.dtype
        )
    )
    return conv_states, recurrent_states


def _step_single_conv_gdr(
    *,
    conv_states_i: Array,
    recurrent_states_i: Array,
    token_outputs_i: Array,
    conv_input: Array,
    beta: Array,
    decay: Array,
    kernel: Array,
    safe_positions: Array,
    valid_mask: Array,
    num_slots: int,
    key_dim: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    expand_ratio: int,
    conv_output_dtype: jnp.dtype,
    gdr_op: GatedDeltaRuleOp,
) -> tuple[Array, Array, Array]:
    """Run one masked fused-conv + GDR decode step across ``num_slots`` and accumulate outputs."""
    shifted_conv, conv_out = GatedDeltaRuleOp.fused_conv_decode(
        conv_state=conv_states_i,
        new_tokens=conv_input[0, safe_positions, :],
        kernel=kernel,
        output_dtype=conv_output_dtype,
    )
    q_mask = valid_mask[:, None, None, None]
    t_mask = valid_mask[:, None, None]
    query = jnp.where(q_mask, conv_out[:, :key_dim].reshape(num_slots, 1, num_k_heads, head_k_dim), 0)
    key = jnp.where(q_mask, conv_out[:, key_dim : key_dim * 2].reshape(num_slots, 1, num_k_heads, head_k_dim), 0)
    value = jnp.where(q_mask, conv_out[:, key_dim * 2 :].reshape(num_slots, 1, num_v_heads, head_v_dim), 0)
    beta_step = jnp.where(t_mask, beta[0, safe_positions].reshape(num_slots, 1, num_v_heads), 0)
    decay_step = jnp.where(t_mask, decay[0, safe_positions].reshape(num_slots, 1, num_v_heads), 0)

    if expand_ratio > 1:
        step_out, step_rec = apply_grouped_single_step_gdr(
            query=query,
            key=key,
            value=value,
            beta=beta_step,
            decay=decay_step,
            recurrent_state=recurrent_states_i,
            gdr_op=gdr_op,
        )
    else:
        gdr_res: GatedDeltaRuleOutput = gdr_op(
            query=query,
            key=key,
            value=value,
            beta=beta_step,
            decay=decay_step,
            recurrent_state=recurrent_states_i,
        )
        step_out, step_rec = gdr_res.attention_outputs, gdr_res.recurrent_state
    if step_out is None:
        raise RuntimeError("Grouped delta rule did not return attention outputs.")

    conv_states_i = jnp.where(valid_mask[:, None, None], shifted_conv.astype(conv_states_i.dtype), conv_states_i)
    recurrent_states_i = jnp.where(q_mask, step_rec.astype(recurrent_states_i.dtype), recurrent_states_i)
    token_outputs_i = token_outputs_i.at[safe_positions].add(
        jnp.where(t_mask, step_out[:, 0].astype(token_outputs_i.dtype), 0)
    )
    return token_outputs_i, conv_states_i, recurrent_states_i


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
    """Unified packed linear-attention update: single-token fast lane, spec windows, and prefill scan."""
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

    extra_slots = conv_states.shape[0] - num_slots
    candidate_count = extra_slots // num_slots if num_slots > 0 and extra_slots > 0 else 0
    has_spec_candidates = candidate_count > 0
    conv_states, recurrent_states = _commit_spec_candidates(
        conv_states,
        recurrent_states,
        spec_recurrent_commit,
        num_slots=num_slots,
        slot_ids=slot_ids,
        candidate_count=candidate_count,
    )
    candidate_conv_states, candidate_recurrent_states = conv_states, recurrent_states
    context_lens_i = scheduled_tokens if context_lens is None else jnp.asarray(context_lens, dtype=jnp.int32)[:num_slots]
    context_before = context_lens_i - scheduled_tokens
    spec_slot_mask = (
        active_slots & (scheduled_tokens > 1) & (scheduled_tokens <= int(candidate_count)) & (context_before > 0)
        if has_spec_candidates
        else jnp.zeros_like(active_slots)
    )

    prefix_conv_states = conv_states[:num_slots]
    prefix_recurrent_states = recurrent_states[:num_slots]
    safe_single_indices = jnp.clip(starts, 0, seq_len - 1)
    step_common = dict(
        conv_input=conv_input,
        beta=beta,
        decay=decay,
        kernel=kernel,
        num_slots=num_slots,
        key_dim=key_dim,
        num_k_heads=num_k_heads,
        head_k_dim=head_k_dim,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        expand_ratio=expand_ratio,
        conv_output_dtype=conv_output_dtype,
        gdr_op=gdr_op,
    )

    def _apply_single_token_fast_lane(operand):
        token_outputs_i, conv_states_i, recurrent_states_i = operand
        return _step_single_conv_gdr(
            conv_states_i=conv_states_i,
            recurrent_states_i=recurrent_states_i,
            token_outputs_i=token_outputs_i,
            safe_positions=safe_single_indices,
            valid_mask=single_slot_mask,
            **step_common,
        )

    token_outputs, base_conv_states, base_recurrent_states = jax.lax.cond(
        jnp.any(single_slot_mask),
        _apply_single_token_fast_lane,
        lambda operand: operand,
        (token_outputs, prefix_conv_states, prefix_recurrent_states),
    )

    def _apply_spec_decode_windows(operand):
        token_outputs_i, conv_states_i, recurrent_states_i, candidate_conv_i, candidate_recurrent_i = operand
        rolling_conv, rolling_recurrent = conv_states_i, recurrent_states_i
        stacked_conv: list[Array] = []
        stacked_recurrent: list[Array] = []

        for prefix_idx in range(candidate_count):
            prefix_pos = jnp.asarray(prefix_idx, dtype=jnp.int32)
            safe_positions = jnp.clip(starts + prefix_pos, 0, seq_len - 1)
            prefix_valid = spec_slot_mask & (prefix_pos < scheduled_tokens)
            # Reuse the exact single-token decode op so candidate rows match sequential decode bit-for-bit.
            token_outputs_i, rolling_conv, rolling_recurrent = _step_single_conv_gdr(
                conv_states_i=rolling_conv,
                recurrent_states_i=rolling_recurrent,
                token_outputs_i=token_outputs_i,
                safe_positions=safe_positions,
                valid_mask=prefix_valid,
                **step_common,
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
        chunk_slots, chunk_valid = scan_inputs

        def _apply_chunk(operand):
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
            token_outputs_j, chunk_slots_j, chunk_valid_j = operand
            return token_outputs_j, (empty_conv_updates, empty_recurrent_updates, chunk_slots_j, chunk_valid_j)

        return jax.lax.cond(
            jnp.any(chunk_valid),
            _apply_chunk,
            _skip_chunk,
            (token_outputs_i, chunk_slots, chunk_valid),
        )

    def _run_prefill_scan(operand):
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
    """Build prefix-major speculative window positions, masks, and candidate conv blocks."""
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


def _resolve_gdr_head_sharding(
    *,
    ragged_gdr_op: RaggedGatedDeltaRule,
    conv_input: Array,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    mode_query: Array | None = None,
    config: Qwen3NextConfig | None = None,
    pre_sharded_conv: bool = False,
    excluded_axes: set[object] | None = None,
) -> tuple[object | None, object | None, int, int, tuple[int, int, int], bool, bool]:
    """Resolve ``(stage_mesh, head_axis, tp_size, cfg_tp_size, split_sizes, use_head_sharded, pre_sharded_ok)``."""
    gdr_metadata = ragged_gdr_op.get_impl_metadata()
    gdr_mode = ragged_gdr_op.get_mode(query=conv_input if mode_query is None else mode_query, BTHD=False)
    shardings_bthd = gdr_metadata.get_shardings(gdr_mode, layout="bthd")
    head_axis = shardings_bthd.query[2] if shardings_bthd.query is not None else None
    if head_axis is not None and excluded_axes:
        head_axis_set = {head_axis} if isinstance(head_axis, str) else set(head_axis)
        if excluded_axes & head_axis_set:
            head_axis = None
    stage_mesh = resolve_stage_mesh(gdr_metadata.mesh, arr=conv_input) or gdr_metadata.mesh
    tp_size = int(mesh_axis_size(stage_mesh, head_axis))
    cfg_tp_axis = tensor_parallel_axis(gdr_metadata.base_config if config is None else config)
    cfg_tp_size = int(mesh_axis_size(stage_mesh, cfg_tp_axis))
    split_sizes = (int(num_k_heads * head_k_dim), int(num_k_heads * head_k_dim), int(num_v_heads * head_v_dim))
    use_head_sharded = (
        stage_mesh is not None
        and head_axis is not None
        and tp_size > 1
        and int(num_k_heads) % tp_size == 0
        and int(num_v_heads) % tp_size == 0
        and all(size % tp_size == 0 for size in split_sizes)
    )
    pre_sharded_ok = (
        pre_sharded_conv
        and use_head_sharded
        and _normalize_axis_key(head_axis) == _normalize_axis_key(cfg_tp_axis)
        and tp_size == cfg_tp_size
    )
    return stage_mesh, head_axis, tp_size, cfg_tp_size, split_sizes, use_head_sharded, pre_sharded_ok


def _build_single_token_decode_slot_maps(
    *,
    qsl: Array,
    num_requests: Array,
    row_slots: Array,
    context_lens: Array | None,
    num_rows: int,
    seq_len: int,
    num_pool_slots: int,
) -> tuple[Array, Array]:
    """Map single-token decode rows onto per-token pool slot indices and init-state masks."""
    row_ids = jnp.arange(num_rows, dtype=jnp.int32)
    starts = qsl[:-1]
    lens = qsl[1:] - starts
    advance = (
        (row_ids < num_requests)
        & (lens == 1)
        & (starts >= 0)
        & (starts < seq_len)
        & (row_slots >= 0)
        & (row_slots < num_pool_slots)
    )
    has_prefix = jnp.ones((num_rows,), dtype=jnp.bool_) if context_lens is None else (context_lens - lens) > 0
    dest = jnp.where(advance, jnp.clip(starts, 0, seq_len - 1), seq_len)
    token_slots = jnp.full((seq_len,), -1, dtype=jnp.int32).at[dest].set(row_slots, mode="drop")
    token_init = jnp.zeros((seq_len,), dtype=jnp.bool_).at[dest].set(has_prefix, mode="drop")
    return token_slots, token_init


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
    """Packed ragged update: one ragged causal conv1d + one ragged GDN call."""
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
        conv_states, recurrent_states = _commit_spec_candidates(
            conv_states,
            recurrent_states,
            spec_recurrent_commit,
            num_slots=num_slots,
            slot_ids=slot_ids,
            candidate_count=candidate_count,
        )

    qsl = query_start_loc[: num_slots + 1]
    if context_lens is None:
        has_initial_state = jnp.ones((num_slots,), dtype=jnp.bool_)
    else:
        context_lens_i = jnp.asarray(context_lens, dtype=jnp.int32)[:num_slots]
        has_initial_state = ((context_lens_i - scheduled_tokens) > 0) & active_slots
    # Rows are positional: distribution[2] counts rows [0, num_rows); empty rows count as decode when no row > 1 token.
    num_rows = jnp.clip(jnp.asarray(num_requests, dtype=jnp.int32), 0, num_slots)
    has_multi_token_row = jnp.any(active_slots & (scheduled_tokens > 1))
    single_count = jnp.sum(active_slots & (scheduled_tokens == 1), dtype=jnp.int32)
    decode_count = jnp.where(has_multi_token_row, single_count, num_rows)
    distribution = jnp.stack([decode_count, num_rows, num_rows]).astype(jnp.int32)

    if already_sharded_in_shard_map:
        stage_mesh, head_axis, cfg_tp_size = None, None, 1
        split_sizes = (int(num_k_heads * head_k_dim), int(num_k_heads * head_k_dim), int(num_v_heads * head_v_dim))
        use_head_sharded_conv, pre_sharded_matches_head = False, False
    else:
        stage_mesh, head_axis, _, cfg_tp_size, split_sizes, use_head_sharded_conv, pre_sharded_matches_head = (
            _resolve_gdr_head_sharding(
                ragged_gdr_op=ragged_gdr_op,
                conv_input=conv_input,
                mode_query=jnp.expand_dims(conv_input[0], 0),
                num_k_heads=num_k_heads,
                head_k_dim=head_k_dim,
                num_v_heads=num_v_heads,
                head_v_dim=head_v_dim,
                pre_sharded_conv=pre_sharded_conv,
            )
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
    """Dispatch packed linear-attention updates to the ragged or unified path."""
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
    """Qwen3Next gated SwiGLU dense MLP with optional separate gate/up TP-ring projection."""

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
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        kinit = jax.nn.initializers.normal(config.initializer_range)
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            use_bias=False,
            kernel_init=kinit,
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
            kernel_init=kinit,
        )
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def reform_param(self):
        """Checkpoint reform rule fusing HF ``gate_proj``/``up_proj`` into ``gate_up_proj``."""
        return self.gate_up_proj.build_reform_param("gate_up_proj", config=self.config)

    def _separate_gate_up_projection(self, hidden_states: Array) -> tuple[Array, Array]:
        """Project gate/up halves with two matmuls using the fused checkpoint weight."""
        if self.gate_up_proj.bias is not None:
            raise ValueError("separate_mlp_gate_up_proj does not support biased fused gate/up projections.")
        weight_var = getattr(self.gate_up_proj, "weight", None)
        if weight_var is None:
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

        def _project(kernel: Array) -> Array:
            out = (
                tp_sharded_column_linear(
                    self.gate_up_proj, hidden_states, kernel, config=self.config, precision=self.precision
                )
                if self.config.use_tp_ring_mlp_column_matmul
                else None
            )
            if out is None:
                scope = (
                    f"easydel/linear/ColumnParallelLinear/in{self.gate_up_proj.in_features}/out{int(kernel.shape[-1])}"
                )
                with jax.named_scope(scope):
                    out = self.gate_up_proj._scale_operator(
                        jnp.einsum("...i,io->...o", hidden_states, kernel, precision=self.precision)
                    )
            return with_tp_last_axis_sharding(out, self.config)

        return _project(gate_kernel), _project(up_kernel)

    def forward(self, hidden_states: Float[Array, "batch seq_len hidden_dim"]) -> jnp.ndarray:
        """Apply SwiGLU feedforward transformation."""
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
    """Qwen3Next MoE MLP using parallel MoE linear layers."""

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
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


class Qwen3NextSparseMoeBlock(SharedExpertMoeBlock):
    """Sparse Mixture of Experts block for Qwen3Next with sigmoid-gated shared expert."""

    _lbl_coef_attr = None
    _rzl_coef_attr = None
    _routing_strategy_from_norm_topk = True
    _experts_class = Qwen3NextMLPStack
    _shared_expert_attr = "shared_expert"
    _shared_expert_class = Qwen3NextMLP
    _shared_expert_intermediate_size_attr = "shared_expert_intermediate_size"
    _shared_expert_gate_attr = "shared_expert_gate"

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        self._shared_expert_gate_fp32_combine = dtype in lowfloats
        super()._post_init(config, dtype, param_dtype, precision, rngs)


class Qwen3NextFullAttention(UnifiedAttention):
    """Qwen3Next full attention with optional sigmoid query output gate, Q/K RMSNorm, and partial RoPE."""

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
        """Return ``2`` when query projection includes the output gate, else ``1``."""
        return 2 if bool(getattr(self, "attn_output_gate", True)) else 1

    def _create_fused_qkv_proj(self, config, dtype, param_dtype, precision, rngs):
        """Create packed ``[Q(+gate) | K | V]`` column-parallel projection."""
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
        """Build per-head zero-centered ``Qwen3NextRMSNorm`` for queries."""
        return Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _create_k_norm(self, config, dtype, param_dtype, rngs):
        """Build per-head zero-centered ``Qwen3NextRMSNorm`` for keys."""
        return Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def _postprocess_qkv(self, query_states, key_states, value_states):
        """Apply per-head Q/K normalization."""
        return self.query_normalization(query_states), self.key_normalization(key_states), value_states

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
        """Forward pass for Qwen3Next full attention with optional sigmoid output gate."""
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
    """Qwen3Next GatedDeltaNet linear attention (causal depthwise conv1d + GDR + gated RMSNorm)."""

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
            key_dim=self.key_dim, value_dim=self.value_dim, config=config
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
        kinit = jax.nn.initializers.normal(config.initializer_range)
        lin_kw = dict(
            use_bias=False, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs, kernel_init=kinit
        )
        if self.uses_split_proj:
            self.in_proj_qkv = ColumnParallelLinear(config.hidden_size, self.key_dim * 2 + self.value_dim, **lin_kw)
            self.in_proj_z = ColumnParallelLinear(config.hidden_size, self.value_dim, **lin_kw)
            self.in_proj_b = ColumnParallelLinear(config.hidden_size, self.num_v_heads, **lin_kw)
            self.in_proj_a = ColumnParallelLinear(config.hidden_size, self.num_v_heads, **lin_kw)
        else:
            self.in_proj_qkvz = ColumnParallelLinear(config.hidden_size, self.key_dim * 2 + self.value_dim * 2, **lin_kw)
            self.in_proj_ba = ColumnParallelLinear(config.hidden_size, self.num_v_heads * 2, **lin_kw)

        self.out_proj = RowParallelLinear(self.value_dim, config.hidden_size, **lin_kw)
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
        # ``init_method`` is used by ``sequential_init`` (midpoint of log-uniform [1, 16]).
        self.A_log = ArrayParam.bound(
            shape=(self.num_v_heads,),
            dtype=param_dtype,
            init_method="constant",
            init_kwargs={"value": math.log(8.5)},
            value=jnp.log(
                jax.random.uniform(rngs.parameters, (self.num_v_heads,), dtype=param_dtype, minval=1.0, maxval=16.0)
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
            runtime_dtype=resolved_state_dtype, runtime_softmax_dtype=jnp.float32, base_config=self.config
        )
        self.gdr_op = GatedDeltaRuleOp(metadata)
        self.ragged_gdr_op = RaggedGatedDeltaRule(metadata)

    @property
    def reform_param(self):
        return _build_qwen3_next_linear_attention_reform_param(
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            config=self.config,
            include_qkvz_fusion=self.uses_merged_split_proj,
        )

    def _stage_replicated_depthwise_conv(
        self, conv_input: Float[Array, "batch seq conv_dim"]
    ) -> Float[Array, "batch seq conv_dim"]:
        """Run causal depthwise conv with channel replication and ``(batch, sp, None)`` sharding."""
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
        """Causal depthwise conv that zeros taps crossing packed-document boundaries."""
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
        """Unpack HF's grouped packed QKVZ/BA projections into ``(query, key, value, z, beta, alpha)``."""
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
    ) -> AttentionLayerOutput:
        """Forward pass through GatedDeltaNet linear attention."""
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
        expand_ratio = self.num_v_heads // self.num_k_heads
        pre_sharded_conv = self.uses_merged_split_proj and _qwen3_next_tp_size(self.config) > 1
        if self.uses_merged_split_proj:
            projected_qkvz = self.in_proj_qkvz(hidden_states)
            if pre_sharded_conv:
                conv_input, z_flat = self.linear_attention_layout.split_projected_qkvz_pre_sharded(projected_qkvz)
            else:
                conv_input, z_flat = self.linear_attention_layout.split_projected_qkvz(projected_qkvz)
            z = z_flat.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
            mixed_ba = self.in_proj_ba(hidden_states)
            beta, alpha = self.linear_attention_layout.split_projected_ba(mixed_ba, self.num_v_heads)
        elif self.uses_split_proj:
            projected_qkv = self.in_proj_qkv(hidden_states)
            z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
            beta = self.in_proj_b(hidden_states)
            alpha = self.in_proj_a(hidden_states)
            conv_input = projected_qkv
        else:
            projected_qkvz = self.in_proj_qkvz(hidden_states)
            projected_ba = self.in_proj_ba(hidden_states)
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

        # Sequence packing: use stored segment ids when they are already present.
        # Do not access ``mask_info.q_segment_ids`` here; that property can lazily
        # materialize padding-style ids from an ordinary attention mask. Directly
        # reading ``_q_segment_ids`` also survives earlier attention layers that may
        # have materialized ``_attention_mask`` on the same MaskInfo object.
        seg_ids = None
        if mask_info is not None and seq_len > 1:
            # seq_len == 1 is autoregressive decode: slicing packed ids to one
            # position would keep position 0's id (-1 under left padding),
            # mismarking the live token; the decode paths carry state via the
            # cache and need no segment reset.
            seg_ids = getattr(mask_info, "_q_segment_ids", None)
        if seg_ids is not None:
            seg_ids = _normalize_packed_segment_ids(seg_ids, seq_len)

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
                    dp_axis_set = {dp_axis} if isinstance(dp_axis, str) else set(dp_axis)
                    (
                        _,
                        raw_head_axis,
                        tp_size_dp,
                        cfg_tp_size_dp,
                        split_sizes_dp,
                        can_head_shard_dp,
                        pre_sharded_matches_head_dp,
                    ) = _resolve_gdr_head_sharding(
                        ragged_gdr_op=self.ragged_gdr_op,
                        conv_input=conv_input,
                        num_k_heads=self.num_k_heads,
                        head_k_dim=self.head_k_dim,
                        num_v_heads=self.num_v_heads,
                        head_v_dim=self.head_v_dim,
                        config=self.config,
                        pre_sharded_conv=pre_sharded_conv,
                        excluded_axes=dp_axis_set,
                    )
                    head_axis_dp = raw_head_axis if can_head_shard_dp else None
                    local_n_kq = self.num_k_heads // tp_size_dp if can_head_shard_dp else self.num_k_heads
                    local_n_v = self.num_v_heads // tp_size_dp if can_head_shard_dp else self.num_v_heads
                    if pre_sharded_matches_head_dp:
                        conv_input_dp, kernel_dp = conv_input, kernel
                    else:
                        conv_input_dp, kernel_dp = (
                            _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, split_sizes_dp, cfg_tp_size_dp)
                            if (pre_sharded_conv and cfg_tp_size_dp > 1)
                            else (conv_input, kernel)
                        )
                        if can_head_shard_dp:
                            conv_input_dp = reorder_conv_features_for_sharding(
                                conv_input_dp, split_sizes_dp, tp_size_dp, -1
                            )
                            kernel_dp = reorder_conv_features_for_sharding(kernel_dp, split_sizes_dp, tp_size_dp, 0)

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

                    def _dp_shard_body(l_x, l_b, l_a, l_w, l_cp, l_rp, l_A, l_dt, l_qsl, l_num_req, l_ctx, l_slots):
                        qsl_i, num_req_i, ctx_i, slots_i = l_qsl[0], l_num_req[0], l_ctx[0], l_slots[0]
                        if use_single_token_decode_dp:
                            token_slots, token_init = _build_single_token_decode_slot_maps(
                                qsl=qsl_i,
                                num_requests=num_req_i,
                                row_slots=slots_i,
                                context_lens=ctx_i if use_context_lens else None,
                                num_rows=rows_per_rank,
                                seq_len=seq_len,
                                num_pool_slots=rows_per_rank,
                            )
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
                    row_slots = (
                        jnp.arange(num_rows, dtype=jnp.int32)
                        if packed_recurrent_state_indices is None
                        else jnp.asarray(packed_recurrent_state_indices, dtype=jnp.int32).reshape(-1)[:num_rows]
                    )
                    ctx_i = (
                        None
                        if packed_context_lens is None
                        else jnp.asarray(packed_context_lens, dtype=jnp.int32).reshape(-1)[:num_rows]
                    )
                    token_slots, token_init = _build_single_token_decode_slot_maps(
                        qsl=query_start_loc,
                        num_requests=num_requests,
                        row_slots=row_slots,
                        context_lens=ctx_i,
                        num_rows=num_rows,
                        seq_len=seq_len,
                        num_pool_slots=num_pool_slots,
                    )
                    stage_mesh_dec, head_axis, _, cfg_tp_size_dec, split_sizes_dec, _, pre_sharded_dec = (
                        _resolve_gdr_head_sharding(
                            ragged_gdr_op=self.ragged_gdr_op,
                            conv_input=conv_input,
                            num_k_heads=self.num_k_heads,
                            head_k_dim=self.head_k_dim,
                            num_v_heads=self.num_v_heads,
                            head_v_dim=self.head_v_dim,
                            config=self.config,
                            pre_sharded_conv=pre_sharded_conv,
                        )
                    )
                    conv_input_dec, kernel_dec = (
                        _deinterleave_pre_sharded_conv_inputs(conv_input, kernel, split_sizes_dec, cfg_tp_size_dec)
                        if (pre_sharded_conv and not pre_sharded_dec and cfg_tp_size_dec > 1)
                        else (conv_input, kernel)
                    )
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
                    if use_ragged:
                        _dp_mesh, _dp_head_axis, *_ = _resolve_gdr_head_sharding(
                            ragged_gdr_op=self.ragged_gdr_op,
                            conv_input=conv_input,
                            num_k_heads=self.num_k_heads,
                            head_k_dim=self.head_k_dim,
                            num_v_heads=self.num_v_heads,
                            head_v_dim=self.head_v_dim,
                            config=self.config,
                        )
                        _dp_chunk_size = int(self.config.ragged_gdr_chunk_size)
                        if _dp_chunk_size == 128 and int(seq_len) <= 64:
                            _dp_chunk_size = 64
                        _dp_fast_pallas_eligible = _qwen3_next_fast_pallas_chunk_eligible(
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
                        )
                    else:
                        _dp_fast_pallas_eligible = False
                    use_direct_pool = (
                        _dp_fast_pallas_eligible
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

        sp_axis = getattr(self.config, "sequence_axis_name", "sp")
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
            elif (self.uses_split_proj or self.uses_merged_split_proj) and not is_mpmd_mesh(self.config.mesh):
                conv_output = jax.nn.silu(self.conv1d(conv_input))
            else:
                conv_output = jax.nn.silu(self._stage_replicated_depthwise_conv(conv_input))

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
    """Qwen3Next decoder layer combining full or linear attention with MoE or dense MLP."""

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
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision
        self.layer_idx = layer_idx
        self.is_full_attention = config.is_full_attention_layer(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)

        common = dict(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)
        if self.is_full_attention:
            self.self_attn = Qwen3NextFullAttention(**common, layer_idx=layer_idx)
        else:
            self.linear_attn = Qwen3NextLinearAttention(**common, layer_idx=layer_idx)

        self.mlp = Qwen3NextSparseMoeBlock(**common) if self.is_moe else Qwen3NextMLP(**common)
        norm_kw = dict(eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.input_layernorm = Qwen3NextRMSNorm(config.hidden_size, **norm_kw)
        self.post_attention_layernorm = Qwen3NextRMSNorm(config.hidden_size, **norm_kw)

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
    ) -> DecoderLayerOutput | tuple[DecoderLayerOutput, tuple[Array, Array, MaskInfo | None, Array | None] | None]:
        """Forward pass through one Qwen3Next decoder layer."""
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
            attn_outputs, captured_kv = attn_res if return_shared_kv else (attn_res, None)
        else:
            attn_outputs = self.linear_attn(normed_hidden, mask_info, cache_view, cache_metadata)

        hidden_states = checkpoint_name(hidden_states + attn_outputs.attention_output, "residual")
        feed_forward_input = self.post_attention_layernorm(hidden_states)

        router_logits = None
        if self.is_moe:
            feed_forward_output, router_logits = self.mlp(feed_forward_input)
        elif self.config.use_scan_mlp:
            feed_forward_output = blockwise_ffn(self.mlp, feed_forward_input, self.config.scan_mlp_chunk_size)
        else:
            feed_forward_output = self.mlp(feed_forward_input)

        hidden_states = apply_logical_sharding(
            checkpoint_name(hidden_states + feed_forward_output, "residual"),
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        decoder_out = DecoderLayerOutput(
            hidden_states=checkpoint_name(hidden_states, "layer_output"),
            attention_weight=attn_outputs.attention_weight if output_attentions else None,
            router_logits=router_logits if output_router_logits else None,
            cache_view=attn_outputs.cache_view,
        )
        return (decoder_out, captured_kv) if return_shared_kv else decoder_out


class Qwen3NextLoopGate(LoopGate):
    """Per-token Gated Progressive Update block pinned to :class:`Qwen3NextRMSNorm`."""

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
class Qwen3NextModel(BaseDecoderModel):
    """Qwen3Next base transformer model with hybrid full/linear attention and MoE."""

    _layer_class = Qwen3NextDecoderLayer
    _norm_class = Qwen3NextRMSNorm
    _output_router_logits_supported = True
    _init_loop_modules_enabled = False

    def __init__(
        self,
        config: Qwen3NextConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
    ):
        config.validate_loop_config()
        super().__init__(config=config, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs)

    def _build_norm(self, config, dtype, param_dtype, rngs):
        return Qwen3NextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def _post_init(self, config, dtype, param_dtype, precision, rngs):
        from easydel.infra.utils import auto_remat

        remat_layer = auto_remat(
            Qwen3NextDecoderLayer,
            policy=config.gradient_checkpointing,
            save_names=config.gradient_checkpointing_targets,
            exclude_names=config.gradient_checkpointing_targets,
        )
        self._init_loop_modules(
            rngs=rngs,
            norm_cls=Qwen3NextRMSNorm,
            layer_builder=lambda i: remat_layer(
                config=config, layer_idx=i, dtype=dtype, param_dtype=param_dtype, precision=precision, rngs=rngs
            ),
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
        """Forward pass through the Qwen3Next base model."""
        if past_key_values is None:
            past_key_values = HybridCache.init_empty(self.config.num_cache_layers)
        if not self.config.is_looped:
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
        assert sequence_length <= self.config.max_position_embeddings, (
            f"Maximum Position Embedding Reached ! (Expected <= {self.config.max_position_embeddings} got {sequence_length})"
        )
        mask_info = MaskInfo.dynamic_init(
            mask_info=mask_info, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )
        if position_ids is None:
            position_ids = mask_info.q_position_ids
        if mode is None:
            mode = (
                common_types.MODE_DECODE
                if sequence_length == 1 and past_key_values is not None
                else common_types.MODE_TRAIN
            )
        hidden_states = apply_logical_sharding(
            inputs_embeds,
            dynamic_axes=common_types.HiddenStateSharding,
            partition_manager=self.config.runtime_sharding_resolver,
        )
        views = past_key_values.views if past_key_values is not None else None
        needs_trace_cache = mode == common_types.MODE_DECODE or (views is not None and any(v is not None for v in views))
        trace_layers = self._layer_scan_trace(
            trace,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            cache_views=views,
            extra=True,
        )
        frequencies = self.frequencies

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
            )

        hidden_states, all_hidden_states, all_attentions, all_router_logits, loop_aux = self._run_looped_layers(
            layers=self.layers,
            hidden_states=hidden_states,
            step_fn=_loop_step,
            mask_info=mask_info,
            cache_views=views if trace_layers else None,
            past_key_values=past_key_values,
            trace_layers=trace_layers,
            can_scan=not trace and not needs_trace_cache,
            scan_scope="text",
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
            return_loop_aux_states=True,
        )
        hidden_states = checkpoint_name(self.norm(hidden_states), "model_output")
        if loop_aux is not None:
            loop_aux = tuple(checkpoint_name(self.norm(aux_h), "model_output") for aux_h in loop_aux)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return MoeModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
            past_key_values=past_key_values,
            router_logits=all_router_logits,
            loop_aux_hidden_states=loop_aux,
        )


@register_module(TaskType.CAUSAL_LM, config=Qwen3NextConfig, model_type="qwen3_next")
class Qwen3NextForCausalLM(BaseCausalLMModule[Qwen3NextModel, Qwen3NextConfig]):  # type: ignore
    """Qwen3Next model with a causal language modeling head."""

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
        """Forward pass for causal language modeling with MoE auxiliary loss."""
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
