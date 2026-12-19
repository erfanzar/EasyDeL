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

"""Utilities for MoE routing, permutation, row-gather kernels, and distributed communication."""

from __future__ import annotations

import enum
import functools
import typing
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array, Float, Int
from spectrax import common_types

from easydel.infra.sharding import MeshLike, RuntimeShardingResolver, coerce_runtime_sharding_resolver

from ._expert_stats import maybe_record_group_sizes

logger = get_logger(__name__)

BATCH = common_types.BATCH
EMPTY = common_types.EMPTY
EMBED = common_types.EMBED
EXPERT = common_types.EXPERT
MODE_TRAIN = common_types.MODE_TRAIN
EP = common_types.EP
DP = common_types.DP
FSDP = common_types.FSDP
TP = common_types.TP
SP = common_types.SP

_XLA_ROW_GATHER_MAX_HIDDEN = 2560
_XLA_ROW_GATHER_MAX_SOURCE_BYTES = 40 * 1024 * 1024


class MoEMethods(enum.StrEnum):
    """Execution methods for Mixture-of-Experts layers."""

    FUSED_MOE = "fused_moe"
    STANDARD_MOE = "standard_moe"
    DENSE_MOE = "dense_moe"


def rsum_scatter(x: jax.Array, axis_name: str, scatter_dimension: int, tiled: bool = True) -> jax.Array:
    """Sum over ``axis_name`` and scatter the result along ``scatter_dimension``."""
    return lax.psum_scatter(x, axis_name, scatter_dimension=scatter_dimension, tiled=tiled)


def argsort(x: jax.Array) -> jax.Array:
    """Return stable sorting indices for the last dimension of ``x``."""
    return jnp.argsort(x, axis=-1)


def take1d(x: jax.Array, idx: jax.Array) -> jax.Array:
    """Gather rows along axis 0."""
    return jnp.take(x, idx, axis=0)


def repeat_take_sorted(x: jax.Array, sort_idx: jax.Array, k: int) -> jax.Array:
    """Repeat each row ``k`` times implicitly and gather in ``sort_idx`` order."""
    return jnp.take(x, sort_idx // k, axis=0)


def bincount(x: jax.Array, length: int) -> jax.Array:
    """Count non-negative integer values in a fixed-width histogram (ignoring negative entries)."""
    return jnp.bincount(x, weights=(x >= 0).astype(jnp.int32), length=length)


def canon_dim(ndim: int, dim: int) -> int:
    """Canonicalize a possibly-negative dimension index into ``[0, ndim)``."""
    return dim if dim >= 0 else ndim + dim


def psum_maybe(
    x: jax.Array,
    axes: tuple[str, ...],
    mesh: MeshLike,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Sum only across axes present on ``mesh`` with size greater than one."""
    names = tuple(a for a in axes if a in mesh.axis_names and mesh.shape.get(a, 1) > 1)
    return lax.psum(x.astype(dtype), names).astype(x.dtype) if names else x


def rsum_scatter_maybe(
    x: jax.Array, axis_name: str, dim: int, mesh: MeshLike, dtype: jnp.dtype = jnp.float32
) -> jax.Array:
    """Reduce-scatter only when ``axis_name`` exists on ``mesh`` with size greater than one."""
    if axis_name not in mesh.axis_names or mesh.shape.get(axis_name, 1) == 1:
        return x
    return lax.psum_scatter(x.astype(dtype), axis_name, scatter_dimension=canon_dim(x.ndim, dim), tiled=True).astype(
        x.dtype
    )


def slice_k_for_param_shards(
    x_mat: jax.Array, chunk: int, axes: tuple[str, ...], mesh: MeshLike, axis: int = 1
) -> jax.Array:
    """Select the activation chunk corresponding to the local parameter shard."""
    idx, stride = 0, 1
    for ax in axes:
        size = mesh.shape.get(ax, 1)
        if size > 1:
            idx = idx + lax.axis_index(ax) * stride
            stride *= size
    if stride == 1 or chunk == x_mat.shape[axis]:
        return x_mat
    return lax.dynamic_slice_in_dim(x_mat, start_index=idx * chunk, slice_size=chunk, axis=axis)


def tp_global_topk(logits_shard: jax.Array, k: int, tp_axis: str) -> tuple[jax.Array, jax.Array]:
    """Compute global top-k over expert shards by all-gathering only local top-k candidates."""
    vals_l, idx_l = lax.top_k(logits_shard, min(k, logits_shard.shape[-1]))
    idx_l = idx_l + lax.axis_index(tp_axis) * logits_shard.shape[-1]
    vals_all = lax.all_gather(vals_l, tp_axis, axis=-1, tiled=True)
    idx_all = lax.all_gather(idx_l, tp_axis, axis=-1, tiled=True)
    vals_g, pos = lax.top_k(vals_all, k)
    return vals_g, jnp.take_along_axis(idx_all, pos, axis=-1)


def _inverse_permutation(sort_indices: jax.Array) -> jax.Array:
    """Invert a permutation via argsort (cheaper than an index scatter on TPU)."""
    return jnp.argsort(sort_indices).astype(sort_indices.dtype)


def sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    use_custom_vjp: bool = True,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Reorder ``inputs[sort_indices]`` along axis 0 with optional gather-only custom AD."""
    if inputs.shape[0] != sort_indices.shape[0]:
        raise ValueError("Input and indices dimensions must match")
    return (
        sort_activations_custom(inputs, sort_indices, inverse_indices) if use_custom_vjp else inputs[sort_indices, ...]
    )


def sort_activations_custom(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Permute rows with gather-only derivatives via ``custom_linear_solve``."""
    if inverse_indices is None:
        inverse_indices = _inverse_permutation(sort_indices)
    return jax.lax.custom_linear_solve(
        lambda sorted_rows: sorted_rows[inverse_indices, ...],
        inputs,
        solve=lambda _, rows: rows[sort_indices, ...],
        transpose_solve=lambda _, rows: rows[inverse_indices, ...],
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _repeat_sort(inputs: jax.Array, sort_indices: jax.Array, inverse_indices: jax.Array, repeats: int) -> jax.Array:
    """``jnp.repeat(inputs, repeats, axis=0)[sort_indices]`` as one row gather from ``inputs``."""
    del inverse_indices
    return inputs[jax.lax.div(sort_indices, jnp.asarray(repeats, dtype=sort_indices.dtype)), ...]


@_repeat_sort.defjvp
def _repeat_sort_jvp(repeats, primals, tangents):
    inputs, sort_indices, inverse_indices = primals
    out = _repeat_sort(inputs, sort_indices, inverse_indices, repeats)
    d_out = sort_activations_custom(jnp.repeat(tangents[0], repeats, axis=0), sort_indices, inverse_indices)
    return out, d_out


def repeat_sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    repeats: int,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """``jnp.repeat(inputs, repeats, axis=0)[sort_indices]`` without materializing the repeat buffer."""
    repeats = int(repeats)
    if inputs.shape[0] * repeats != sort_indices.shape[0]:
        raise ValueError(
            f"sort_indices must order the {inputs.shape[0]} x {repeats} repeated rows, got {sort_indices.shape[0]}"
        )
    if repeats == 1:
        return sort_activations_custom(inputs, sort_indices, inverse_indices)
    if inverse_indices is None:
        inverse_indices = _inverse_permutation(sort_indices)
    return _repeat_sort(inputs, sort_indices, inverse_indices, repeats)


def _moe_row_gather_kernels():
    """Return the registered ``(moe_row_gather, moe_row_gather_sum)`` operations."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_gather"), resolve_operation("moe_row_gather_sum")


def _moe_row_gather_quantized_kernel():
    """Return the registered ``moe_row_gather_quantized`` operation."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_gather_quantized")


def _moe_row_gather_sum_packed_kernel():
    """Return the registered ``moe_row_gather_sum_packed`` operation."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_gather_sum_packed")


def _moe_row_gather_sum_entry(*, live_slot_kernel: bool):
    """Return ``moe_row_gather_sum`` (auto/Pallas TPU when ``live_slot_kernel=True``, else forced XLA)."""
    from easydel.operations import resolve_operation

    op = resolve_operation("moe_row_gather_sum")
    return op if live_slot_kernel else functools.partial(op, platform="xla")


def _float0_zeros(x: jax.Array) -> np.ndarray:
    return np.zeros(x.shape, dtype=jax.dtypes.float0)


def row_gather_valid_prefix_unsupported_reason(inputs: jax.Array, out_hidden: int | None = None) -> str | None:
    """Why :func:`sort_activations_valid_prefix` cannot run its Pallas TPU kernel here (``None``: it can)."""
    from ejkernel.modules import row_gather_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    if inputs.ndim != 2:
        return f"rank-{inputs.ndim} inputs"
    rows, hidden = inputs.shape
    idx_struct = jax.ShapeDtypeStruct((rows,), jnp.int32)
    if (reason := row_gather_unsupported_reason(inputs, idx_struct)) is not None:
        return f"permute gather: {reason}"
    if out_hidden is not None and int(out_hidden) != hidden:
        reason = row_gather_unsupported_reason(jax.ShapeDtypeStruct((rows, int(out_hidden)), inputs.dtype), idx_struct)
        if reason is not None:
            return f"unsort gather: {reason}"
    return None


@jax.custom_vjp
def _kernel_sort_valid_prefix(
    inputs: jax.Array, sort_indices: jax.Array, inverse_indices: jax.Array, valid_rows: jax.Array
) -> jax.Array:
    return _moe_row_gather_kernels()[0](inputs, sort_indices, valid_rows=valid_rows)[0]


def _kernel_sort_valid_prefix_fwd(inputs, sort_indices, inverse_indices, valid_rows):
    return _kernel_sort_valid_prefix(inputs, sort_indices, inverse_indices, valid_rows), (
        sort_indices,
        inverse_indices,
        valid_rows,
    )


def _kernel_sort_valid_prefix_bwd(residuals, ct):
    sort_indices, inverse_indices, valid_rows = residuals
    d_inputs = _moe_row_gather_kernels()[0](ct, inverse_indices, valid_rows=valid_rows)[0]
    return d_inputs, _float0_zeros(sort_indices), _float0_zeros(inverse_indices), _float0_zeros(valid_rows)


_kernel_sort_valid_prefix.defvjp(_kernel_sort_valid_prefix_fwd, _kernel_sort_valid_prefix_bwd)


def sort_activations_valid_prefix(
    inputs: jax.Array,
    sort_indices: jax.Array,
    valid_rows: jax.Array,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Prefix-bounded ``inputs[sort_indices]`` via ``moe_row_gather(..., valid_rows=valid_rows)``."""
    sort_indices = sort_indices.astype(jnp.int32)
    inverse_indices = (
        _inverse_permutation(sort_indices) if inverse_indices is None else inverse_indices.astype(jnp.int32)
    )
    return _kernel_sort_valid_prefix(inputs, sort_indices, inverse_indices, jnp.asarray(valid_rows, dtype=jnp.int32))


def row_gather_dispatch_unsupported_reason(inputs: jax.Array, repeats: int) -> str | None:
    """Why :func:`kernel_repeat_sort_activations` cannot run its Pallas kernels here (``None``: it can)."""
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        row_gather_sum_unsupported_reason,
        row_gather_unsupported_reason,
    )

    if inputs.ndim != 2:
        return f"rank-{inputs.ndim} inputs"
    tokens, hidden = inputs.shape
    rows = tokens * int(repeats)
    if (reason := row_gather_unsupported_reason(inputs, jax.ShapeDtypeStruct((rows,), jnp.int32))) is not None:
        return f"forward gather: {reason}"
    reason = row_gather_sum_unsupported_reason(
        jax.ShapeDtypeStruct((rows, hidden), inputs.dtype),
        jax.ShapeDtypeStruct((tokens, int(repeats)), jnp.int32),
        jax.ShapeDtypeStruct((tokens, int(repeats)), jnp.float32),
        inputs.dtype,
    )
    return None if reason is None else f"backward gather-sum: {reason}"


def row_gather_combine_unsupported_reason(
    intermediate: jax.Array, weights: jax.Array, out_dtype: jnp.dtype
) -> str | None:
    """Why :func:`kernel_unsort_combine` cannot run its Pallas kernels here (``None``: it can)."""
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        row_gather_sum_unsupported_reason,
        row_gather_unsupported_reason,
    )

    if intermediate.ndim != 2 or weights.ndim != 2:
        return f"intermediate {tuple(intermediate.shape)} / weights {tuple(weights.shape)} must be 2-D"
    tokens, k = weights.shape
    rows, hidden = intermediate.shape
    if rows != tokens * k:
        return f"{rows} expert rows != {tokens} tokens x {k}"
    reason = row_gather_sum_unsupported_reason(
        intermediate, jax.ShapeDtypeStruct((tokens, k), jnp.int32), weights, out_dtype
    )
    if reason is not None:
        return f"forward gather-sum: {reason}"
    reason = row_gather_unsupported_reason(
        jax.ShapeDtypeStruct((tokens, hidden), jnp.dtype(out_dtype)),
        jax.ShapeDtypeStruct((rows,), jnp.int32),
        jax.ShapeDtypeStruct((rows,), jnp.float32),
        intermediate,
    )
    return None if reason is None else f"backward gather: {reason}"


def _prefer_xla_row_gather(tokens: int, hidden: int, dtype: jnp.dtype) -> bool:
    """Whether XLA ``jnp.take`` beats Pallas per-row DMA for narrow token tables on TPU."""
    return (
        int(hidden) <= _XLA_ROW_GATHER_MAX_HIDDEN
        and int(tokens) * int(hidden) * jnp.dtype(dtype).itemsize <= _XLA_ROW_GATHER_MAX_SOURCE_BYTES
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _kernel_repeat_sort(
    inputs: jax.Array, sort_indices: jax.Array, inverse_indices: jax.Array, repeats: int, use_xla_gather: bool
):
    rows = jax.lax.div(sort_indices, jnp.asarray(repeats, dtype=sort_indices.dtype))
    return jnp.take(inputs, rows, axis=0) if use_xla_gather else _moe_row_gather_kernels()[0](inputs, rows)[0]


def _kernel_repeat_sort_fwd(inputs, sort_indices, inverse_indices, repeats, use_xla_gather):
    return _kernel_repeat_sort(inputs, sort_indices, inverse_indices, repeats, use_xla_gather), (
        sort_indices,
        inverse_indices,
    )


def _kernel_repeat_sort_bwd(repeats, use_xla_gather, residuals, ct):
    del use_xla_gather
    sort_indices, inverse_indices = residuals
    tokens = inverse_indices.shape[0] // repeats
    d_inputs = _moe_row_gather_kernels()[1](
        ct, inverse_indices.reshape(tokens, repeats), jnp.ones((tokens, repeats), jnp.float32), ct.dtype
    )
    return d_inputs, _float0_zeros(sort_indices), _float0_zeros(inverse_indices)


_kernel_repeat_sort.defvjp(_kernel_repeat_sort_fwd, _kernel_repeat_sort_bwd)


def kernel_repeat_sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    repeats: int,
    inverse_indices: jax.Array | None = None,
    *,
    use_xla_gather: bool = False,
) -> jax.Array:
    """:func:`repeat_sort_activations` through the ejkernel Pallas TPU row-gather kernels."""
    if inverse_indices is None:
        inverse_indices = _inverse_permutation(sort_indices)
    return _kernel_repeat_sort(
        inputs, sort_indices.astype(jnp.int32), inverse_indices.astype(jnp.int32), int(repeats), bool(use_xla_gather)
    )


def _permute_by_key(key: jax.Array, values: jax.Array) -> jax.Array:
    """``out[key[i]] = values[i]`` for a permutation ``key`` via one key-value sort."""
    return jax.lax.sort((key.astype(jnp.int32), values), num_keys=1)[1]


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _kernel_unsort_combine(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather):
    del use_xla_gather
    return _moe_row_gather_kernels()[1](intermediate, inverse_indices.reshape(weights.shape), weights, out_dtype)


def _kernel_unsort_combine_fwd(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather):
    return _kernel_unsort_combine(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather), (
        intermediate,
        weights,
        sort_indices,
        inverse_indices,
    )


def _kernel_unsort_combine_bwd(out_dtype, use_xla_gather, residuals, d_out):
    del out_dtype
    intermediate, weights, sort_indices, inverse_indices = residuals
    rows = jax.lax.div(sort_indices, jnp.asarray(weights.shape[1], dtype=sort_indices.dtype))
    scale = _permute_by_key(inverse_indices, weights.reshape(-1).astype(jnp.float32))
    if use_xla_gather:
        gathered_f32 = jnp.take(d_out, rows, axis=0).astype(jnp.float32)
        d_intermediate = (gathered_f32 * scale[:, None]).astype(intermediate.dtype)
        d_sorted = jnp.sum(gathered_f32 * intermediate.astype(jnp.float32), axis=-1)
    else:
        d_intermediate, d_sorted = _moe_row_gather_kernels()[0](d_out, rows, scale, intermediate)
    d_weights = _permute_by_key(sort_indices, d_sorted).reshape(weights.shape).astype(weights.dtype)
    return (
        d_intermediate.astype(intermediate.dtype),
        d_weights,
        _float0_zeros(sort_indices),
        _float0_zeros(inverse_indices),
    )


_kernel_unsort_combine.defvjp(_kernel_unsort_combine_fwd, _kernel_unsort_combine_bwd)


def kernel_unsort_combine(
    intermediate: jax.Array,
    sort_indices: jax.Array,
    weights: jax.Array,
    out_dtype: jnp.dtype,
    *,
    use_xla_gather: bool = False,
) -> jax.Array:
    """Unsort and weighted-combine expert rows via ejkernel Pallas TPU row-gather kernels."""
    sort_indices = sort_indices.astype(jnp.int32)
    return _kernel_unsort_combine(
        intermediate,
        weights,
        sort_indices,
        _inverse_permutation(sort_indices),
        jnp.dtype(out_dtype),
        bool(use_xla_gather),
    )


@dataclass(frozen=True)
class MoeFusedHooks:
    """Optional callbacks executed at key points of the fused MoE pipeline."""

    before_gate: Callable | None = None
    after_gate: Callable | None = None
    normalize_gate_logits: Callable | None = None
    before_topk: Callable | None = None
    select_hook: Callable | None = None
    refine_inputs_hook: Callable | None = None
    scale_replicated_inputs: Callable | None = None
    after_ep_receive: Callable | None = None
    refine_weights_hook: Callable | None = None
    output_weights_hook: Callable | None = None
    after_wiwu: Callable | None = None
    before_wo: Callable | None = None
    after_wo: Callable | None = None
    before_combine: Callable | None = None
    finalize_output: Callable | None = None

    def __hash__(self) -> int:
        return hash(tuple(id(getattr(self, f.name)) for f in fields(self)))

    def replace(self, **kws) -> MoeFusedHooks:
        return replace(self, **kws)


def get_all_to_all_params(
    all_shards_group_sizes: jax.Array,
    shard_id: int,
    num_expert_parallelism: int,
    is_batch_sharded: bool,
    is_dispatch: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(input_offsets, send_sizes, output_offsets, recv_sizes)`` for ``lax.ragged_all_to_all``."""
    matrix = all_shards_group_sizes if is_dispatch else jnp.transpose(all_shards_group_sizes)
    zero1 = jnp.array([0], dtype=matrix.dtype)
    if is_batch_sharded:
        send = matrix[shard_id]
        in_off = jnp.concatenate([zero1, jnp.cumsum(send)[:-1]])
        zero_row = jnp.zeros((1, *matrix.shape[1:]), dtype=matrix.dtype)
        out_off = jnp.cumsum(jnp.concatenate([zero_row, matrix], axis=0), axis=0, dtype=matrix.dtype)[shard_id]
        recv = matrix[:, shard_id]
        return in_off, send, out_off, recv
    in_off = jnp.zeros(num_expert_parallelism, dtype=matrix.dtype)
    send = jnp.repeat(matrix[shard_id], num_expert_parallelism)
    base = jnp.concatenate([zero1, jnp.cumsum(matrix[:-1])])
    out_off = jnp.repeat(base[shard_id], num_expert_parallelism)
    return in_off, send, out_off, matrix


def replicated_expert_combine(inputs, counts, *, axis_name, output_rows):
    """Fan out disjoint expert prefixes via ``ragged_all_to_all`` with an exact additive transpose."""

    @jax.custom_jvp
    def combine(x, sizes):
        rank = jax.lax.axis_index(axis_name)
        params = get_all_to_all_params(sizes, rank, sizes.shape[0], is_batch_sharded=False)
        return jax.lax.ragged_all_to_all(
            x, jnp.zeros((output_rows, *x.shape[1:]), x.dtype), *params, axis_name=axis_name
        )

    @combine.defjvp
    def combine_jvp(primals, tangents):
        x, sizes = primals
        dx, _ = tangents
        rank = jax.lax.axis_index(axis_name)
        start = jnp.sum(jnp.where(jnp.arange(sizes.shape[0]) < rank, sizes, 0))
        index = jnp.arange(output_rows) - start
        valid = (index >= 0) & (index < sizes[rank])
        local = jnp.where(
            valid.reshape((output_rows,) + (1,) * (x.ndim - 1)), jnp.take(dx, index, axis=0, mode="clip"), 0
        )
        return combine(x, sizes), jax.lax.psum(local, axis_name)

    return combine(inputs, counts)


def replicated_expert_psum_unpermute(
    local_rows: jax.Array,
    counts: jax.Array,
    sorted_selected_experts: jax.Array,
    weights: jax.Array,
    *,
    axis_name: str,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    weight_modif_fn: typing.Callable[[jax.Array], jax.Array] | None = None,
    row_gather_kernel: bool | None = False,
) -> jax.Array:
    """Inference combine for replicated-batch expert parallelism: local unpermute + one ``psum``."""
    total = int(sorted_selected_experts.shape[0])
    rank = jax.lax.axis_index(axis_name)
    start = jnp.sum(jnp.where(jnp.arange(counts.shape[0]) < rank, counts, 0))
    index = jnp.arange(total, dtype=jnp.int32) - start.astype(jnp.int32)
    valid = (index >= 0) & (index < counts[rank])
    placed = jnp.take(local_rows, jnp.clip(index, 0, local_rows.shape[0] - 1), axis=0)
    placed = jnp.where(valid[:, None], placed, jnp.zeros_like(placed))
    partial = unpermute(
        placed,
        sorted_selected_experts,
        weights,
        batch_size=batch_size,
        sequence_length=sequence_length,
        use_custom_sort_vjp=True,
        row_gather_kernel=row_gather_kernel,
        weight_modif_fn=weight_modif_fn,
        num_experts_per_tok=num_experts_per_tok,
        dtype=jnp.float32,
    )
    return jax.lax.psum(partial, axis_name).astype(dtype)


def build_ep_traffic_matrix(global_group_sizes: jax.Array, ep_size: int, local_expert_size: int) -> jax.Array:
    """Fold ``[ep_size, num_experts]`` counts into ``[ep_size, ep_size]`` shard-to-shard row traffic."""
    return jnp.sum(global_group_sizes.reshape(ep_size, ep_size, local_expert_size), axis=2)


def ep_batch_receive_buffer_rows(
    local_tokens: int, num_experts_per_tok: int, ep_size: int, local_expert_size: int
) -> int:
    """Worst-case static row bound for the batch-sharded dispatch receive buffer."""
    return int(ep_size) * int(local_tokens) * min(int(num_experts_per_tok), int(local_expert_size))


def chunk_group_sizes(
    group_starts: jax.Array, group_ends: jax.Array, chunk_offset: jax.Array, chunk_rows: int
) -> jax.Array:
    """Per-expert row counts inside ``[chunk_offset, chunk_offset + chunk_rows)``."""
    lo = jnp.clip(group_starts, chunk_offset, chunk_offset + chunk_rows)
    hi = jnp.clip(group_ends, chunk_offset, chunk_offset + chunk_rows)
    return (hi - lo).astype(group_starts.dtype)


def get_experts_location(
    gate_logits,
    pre_bias_logits,
    select_hook: typing.Callable[[jax.Array, jax.Array, int], tuple[jax.Array, jax.Array]] | None = None,
    refine_weights_hook: typing.Callable[[jax.Array], jax.Array] | None = None,
    *,
    num_experts_per_tok: int,
):
    """Compute top-k experts and weights with optional selection and refinement hooks."""
    if select_hook:
        top_k_weights, top_k_indices = select_hook(gate_logits, pre_bias_logits, num_experts_per_tok)
    else:
        top_k_weights, top_k_indices = jax.lax.top_k(gate_logits, num_experts_per_tok)
    if refine_weights_hook:
        top_k_weights = refine_weights_hook(top_k_weights)
    return top_k_weights, top_k_indices


def permute(
    inputs: jax.Array,
    gate_logits: jax.Array,
    pre_bias_logits: jax.Array | None = None,
    use_custom_sort_vjp: bool = True,
    roll_to_expert_id=None,
    *,
    num_experts_per_tok: int,
    num_experts: int,
    dtype: jnp.dtype,
    layer_idx: int | None = None,
    select_hook: typing.Callable[[jax.Array, jax.Array, int], tuple[jax.Array, jax.Array]] | None = None,
    refine_weights_hook: typing.Callable[[jax.Array], jax.Array] | None = None,
    refine_inputs_hook: typing.Callable[[jax.Array, jax.Array, tuple[int]], jax.Array] | None = None,
    scale_replicated_inputs: typing.Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    preselected_routing: tuple[jax.Array, jax.Array] | None = None,
    record_replica_id: jax.Array | int | None = None,
    row_gather_kernel: bool | None = False,
) -> tuple[Array, Array, Array, Array, Array]:
    """Permute tokens by expert assignment for grouped matmul."""
    inputs_shape = inputs.shape
    bsz_times_seq_len = inputs_shape[0] * inputs_shape[1]
    inputs_2d = jnp.reshape(inputs, (bsz_times_seq_len, inputs_shape[2]))
    if preselected_routing is None:
        weights, selected_experts = get_experts_location(
            gate_logits=gate_logits,
            pre_bias_logits=pre_bias_logits,
            select_hook=select_hook,
            refine_weights_hook=refine_weights_hook,
            num_experts_per_tok=num_experts_per_tok,
        )
    else:
        weights, selected_experts = preselected_routing
        expected_shape = (bsz_times_seq_len, num_experts_per_tok)
        if weights.shape != expected_shape or selected_experts.shape != expected_shape:
            raise ValueError(f"preselected_routing weights and expert indices must have shape {expected_shape}.")
    if refine_inputs_hook:
        inputs_2d = refine_inputs_hook(inputs_2d, weights, inputs_shape)

    flatten_selected_experts = jnp.ravel(selected_experts)
    if roll_to_expert_id is not None:
        flatten_selected_experts = (flatten_selected_experts - roll_to_expert_id) % num_experts

    sorted_selected_experts = jnp.argsort(flatten_selected_experts)
    use_kernel = False
    if row_gather_kernel is None or row_gather_kernel:
        blockers = []
        if scale_replicated_inputs is not None:
            blockers.append("a scale_replicated_inputs hook")
        if not use_custom_sort_vjp:
            blockers.append("use_custom_sort_vjp=False")
        if (reason := row_gather_dispatch_unsupported_reason(inputs_2d, num_experts_per_tok)) is not None:
            blockers.append(reason)
        if not blockers:
            use_kernel = True
        elif row_gather_kernel:
            logger.warn_once(f"moe_row_gather_kernel: dispatch uses the XLA gather here ({'; '.join(blockers)}).")

    if use_kernel:
        sorted_inputs = kernel_repeat_sort_activations(
            inputs_2d,
            sorted_selected_experts,
            num_experts_per_tok,
            use_xla_gather=(
                row_gather_kernel is None
                and _prefer_xla_row_gather(inputs_2d.shape[0], inputs_2d.shape[1], inputs_2d.dtype)
            ),
        ).astype(dtype)
    elif scale_replicated_inputs is None and use_custom_sort_vjp:
        sorted_inputs = repeat_sort_activations(inputs_2d, sorted_selected_experts, num_experts_per_tok).astype(dtype)
    else:
        replicated = jnp.repeat(inputs_2d, num_experts_per_tok, axis=0)
        if scale_replicated_inputs is not None:
            replicated = scale_replicated_inputs(replicated, jnp.ravel(weights))
        sorted_inputs = sort_activations(replicated, sorted_selected_experts, use_custom_sort_vjp).astype(dtype)

    group_size = jnp.bincount(flatten_selected_experts, length=num_experts)
    maybe_record_group_sizes(
        group_size,
        num_experts=num_experts,
        roll_to_expert_id=roll_to_expert_id,
        layer_idx=layer_idx,
        replica_id=record_replica_id,
    )
    sorted_experts = jnp.repeat(
        jnp.arange(num_experts), repeats=group_size, total_repeat_length=flatten_selected_experts.shape[0]
    )
    return sorted_inputs, sorted_selected_experts, weights, group_size, sorted_experts


def unpermute(
    intermediate,
    sorted_selected_experts,
    weights,
    batch_size,
    sequence_length,
    use_custom_sort_vjp=True,
    weight_modif_fn: typing.Callable[[jax.Array], jax.Array] | None = None,
    *,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    row_gather_kernel: bool | None = False,
):
    """Invert expert permutation and weighted-combine expert outputs back to ``(batch, seq, hidden)``."""
    reshaped_weights = jnp.reshape(weights, (-1, num_experts_per_tok))
    if row_gather_kernel is None or row_gather_kernel:
        kernel_weights = weight_modif_fn(reshaped_weights) if weight_modif_fn is not None else reshaped_weights
        blockers = [] if use_custom_sort_vjp else ["use_custom_sort_vjp=False"]
        if (reason := row_gather_combine_unsupported_reason(intermediate, kernel_weights, dtype)) is not None:
            blockers.append(reason)
        if not blockers:
            output = kernel_unsort_combine(
                intermediate,
                sorted_selected_experts,
                kernel_weights,
                dtype,
                use_xla_gather=(
                    row_gather_kernel is None
                    and _prefer_xla_row_gather(kernel_weights.shape[0], intermediate.shape[1], dtype)
                ),
            )
            return output.reshape(batch_size, sequence_length, -1)
        if row_gather_kernel:
            logger.warn_once(f"moe_row_gather_kernel: combine uses the XLA path here ({'; '.join(blockers)}).")

    unsort_intermediate = sort_activations(
        intermediate,
        jnp.argsort(sorted_selected_experts),
        use_custom_sort_vjp,
        inverse_indices=sorted_selected_experts,
    )
    reshaped_intermediate = jnp.reshape(unsort_intermediate, (reshaped_weights.shape[0], num_experts_per_tok, -1))
    with jax.named_scope("weight_sum"):
        if weight_modif_fn is not None:
            reshaped_weights = weight_modif_fn(reshaped_weights)
        output = jnp.einsum(
            "BKE,BK -> BE", reshaped_intermediate.astype(jnp.float32), reshaped_weights.astype(jnp.float32)
        )
    return output.reshape(batch_size, sequence_length, -1).astype(dtype)


def local_permute(
    inputs: jax.Array,
    global_group_sizes: jax.Array,
    local_expert_size: int,
    shard_index: int,
    is_offset: bool = False,
    global_sorted_experts: jax.Array | None = None,
    use_custom_sort_vjp: bool = True,
    use_valid_prefix_kernel: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Reorder tokens on a single shard so tokens for each local expert are contiguous."""
    all_shard_local_sizes = jax.lax.dynamic_slice_in_dim(
        global_group_sizes, shard_index * local_expert_size, local_expert_size, axis=1
    )
    local_sizes = all_shard_local_sizes.reshape(-1)
    local_group_size = jnp.sum(all_shard_local_sizes, axis=0)

    if is_offset:
        divided = jnp.floor_divide(global_sorted_experts, local_expert_size)
        expert_indices = jnp.where(
            divided == shard_index, jnp.mod(global_sorted_experts, local_expert_size), local_expert_size
        )
    else:
        run_ends = jnp.cumsum(local_sizes, dtype=jnp.int32)
        valid_rows = run_ends[-1] if run_ends.shape[0] > 0 else jnp.asarray(0, dtype=jnp.int32)
        markers = jnp.zeros((inputs.shape[0],), dtype=jnp.int32).at[run_ends[:-1]].add(1, mode="drop")
        run_idx = jnp.cumsum(markers, dtype=jnp.int32)
        expert_indices = jnp.where(
            jnp.arange(inputs.shape[0], dtype=jnp.int32) < valid_rows,
            jnp.mod(run_idx, local_expert_size),
            jnp.asarray(local_expert_size, dtype=jnp.int32),
        )

    sorted_indices = jnp.argsort(expert_indices)
    if use_valid_prefix_kernel and use_custom_sort_vjp and not is_offset:
        sorted_inputs = sort_activations_valid_prefix(inputs, sorted_indices, valid_rows)
    else:
        sorted_inputs = sort_activations(inputs, sorted_indices, use_custom_sort_vjp)
    return sorted_inputs, sorted_indices, local_group_size, expert_indices[sorted_indices]


class MoeRoutingStrategy(enum.Enum):
    """Token routing strategies for MoE layers."""

    TOP_K = "top_k"
    TOP_K_NDIV = "top_k_ndiv"
    SWITCH = "switch"
    EMPTY_CHOICE = "expert_choice"
    HASH = "hash"


class MoeLoadBalancingStrategy(enum.Enum):
    """Load-balancing auxiliary loss strategies for MoE layers."""

    STANDARD = "standard"
    SWITCH_TRANSFORMER = "switch_transformer"
    EMPTY_CHOICE = "expert_choice"
    NONE = "none"


@dataclass
class MoeMetrics:
    """Container for routing metrics and auxiliary losses from an MoE layer."""

    expert_loads: Float[Array, "num_experts"]  # noqa
    router_probs: Float[Array, "batch_seq num_experts"]
    selected_experts: Int[Array, "batch_seq num_experts_per_tok"]
    selected_weights: Float[Array, "batch_seq num_experts_per_tok"]
    load_balancing_loss: float | None = None
    router_z_loss: float | None = None
    expert_utilization: float | None = None
    routing_entropy: float | None = None


def _coerce_axis_manager(manager: object | None) -> RuntimeShardingResolver | object:
    """Coerce a resolver or legacy axis manager into an object exposing ``paxis`` and ``resolve``."""
    if isinstance(manager, RuntimeShardingResolver):
        return manager
    if manager is None:
        return coerce_runtime_sharding_resolver(None)
    if hasattr(manager, "paxis") and hasattr(manager, "resolve"):
        return manager
    return coerce_runtime_sharding_resolver(manager)


def resolve_eformer_axis(axis: str | list[str], manager: object | None):
    """Resolve logical axis name(s) (TP/EP/DP/FSDP/SP) to physical mesh axis names."""
    manager = _coerce_axis_manager(manager)
    was_list = isinstance(axis, list | tuple)
    out = manager.paxis.resolve_axis(axes=axis if was_list else [axis], mode=MODE_TRAIN)
    return out if was_list else out[0]


def get_moe_partition_spec(
    runtime_sharding_resolver: object | None,
    direction: typing.Literal["row", "column"],
    tensors_are_expert: bool,
    is_bias: bool = False,
    fsdp_is_ep_bound: bool = True,
    sp_is_ep_bound: bool = True,
    module_view: bool = False,
    fsdp_shards_experts: bool = False,
) -> jax.sharding.PartitionSpec:
    """Build the :class:`PartitionSpec` for an MoE expert weight or bias tensor."""
    if direction not in ("row", "column"):
        raise ValueError(f"direction must be 'row' or 'column', got '{direction}'")
    axis_manager = _coerce_axis_manager(runtime_sharding_resolver)
    expert_axis, fsdp_axis, sp_axis, tensor_axis = resolve_eformer_axis([EP, FSDP, SP, TP], axis_manager)
    expert_place: tuple[str, ...] | str = (expert_axis,)
    if module_view:
        if sp_is_ep_bound:
            expert_place += (sp_axis,)
        if fsdp_is_ep_bound:
            expert_place += (fsdp_axis,)
    if fsdp_shards_experts and not fsdp_is_ep_bound and fsdp_axis not in expert_place:
        expert_place += (fsdp_axis,)
    if len(expert_place) == 1:
        expert_place = expert_place[0]
    if tensors_are_expert:
        if is_bias:
            return jax.sharding.PartitionSpec(tensor_axis, None)
        if fsdp_shards_experts and not fsdp_is_ep_bound:
            return jax.sharding.PartitionSpec(tensor_axis, fsdp_axis, None)
        return jax.sharding.PartitionSpec(tensor_axis, None, None)
    if is_bias:
        return jax.sharding.PartitionSpec(expert_place, tensor_axis)
    return (
        jax.sharding.PartitionSpec(expert_place, None, tensor_axis)
        if direction == "column"
        else jax.sharding.PartitionSpec(expert_place, tensor_axis, None)
    )
