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

"""Utilities for MoE routing, permutation, and distributed execution.

This module provides helper functions and small data containers used by the MoE
layers, including sorting utilities with custom VJP, communication parameter
computation for expert-parallel all-to-all, and convenience enums/contexts for
fused policies and metrics.
"""

from __future__ import annotations

import enum
import functools
import math
import typing
from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import numpy as np
from eformer.loggings import get_logger
from jax import lax
from jax import numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jaxtyping import Array, Float, Int
from spectrax import common_types

from easydel.infra.sharding import MeshLike, RuntimeShardingResolver, coerce_runtime_sharding_resolver
from easydel.layers import _gpu_dispatch as gd
from easydel.utils.helpers import check_bool_flag
from easydel.utils.inference_mode import is_inference_mode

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


class MoEMethods(enum.StrEnum):
    """Enumeration of available MoE execution methods.

    This enum defines different strategies for executing Mixture of Experts layers,
    each optimized for different use cases and hardware configurations.

    Attributes:
        FUSED_MOE: Fused execution path using grouped matrix multiplication and shard_map.
            Optimal for distributed training with expert parallelism on TPUs/GPUs.
            Uses ragged tensor operations and custom kernels for maximum efficiency.
            Automatically falls back to STANDARD_MOE when FSDP*SP axis size > 1.

        STANDARD_MOE: Standard token-by-token execution path.
            More flexible and easier to debug. Uses traditional permutation,
            expert computation, and unpermutation steps. Supports all sharding
            configurations and is the fallback when fused path is unavailable.

        DENSE_MOE: Dense batched execution using per-token matrix multiplications.
            Instead of ragged/grouped operations, uses dense einsum operations
            with expert selection via indexing. Useful for debugging or when
            grouped matmul kernels are not available.

    Example:
        >>> from easydel.layers import MoEMethods
        >>> # Configure in model config
        >>> config.moe_method = MoEMethods.FUSED_MOE
    """

    FUSED_MOE = "fused_moe"
    STANDARD_MOE = "standard_moe"
    DENSE_MOE = "dense_moe"


def rsum_scatter(x: jax.Array, axis_name: str, scatter_dimension: int, tiled: bool = True) -> jax.Array:
    """Sum over ``axis_name`` and scatter the result along ``scatter_dimension``.

    Args:
        x: Input array to reduce and scatter.
        axis_name: Bound mesh axis to reduce over.
        scatter_dimension: Dimension along which the reduced result is split.
        tiled: Whether to concatenate each device's tile along the scatter dimension.

    Returns:
        The local tile of the reduced array.
    """
    return lax.psum_scatter(x, axis_name, scatter_dimension=scatter_dimension, tiled=tiled)


def argsort(x: jax.Array) -> jax.Array:
    """Return stable sorting indices for the last dimension of ``x``.

    Args:
        x: Input array to sort.

    Returns:
        Indices with the same shape as ``x`` that sort its last dimension.
    """
    return jnp.argsort(x, axis=-1)


def take1d(x: jax.Array, idx: jax.Array) -> jax.Array:
    """Gather rows along the first dimension.

    Args:
        x: Input array of shape ``(N, ...)``.
        idx: Row indices of shape ``(M,)``.

    Returns:
        Selected rows with shape ``(M, ...)``.
    """
    return jnp.take(x, idx, axis=0)


def repeat_take_sorted(x: jax.Array, sort_idx: jax.Array, k: int) -> jax.Array:
    """Repeat each row ``k`` times implicitly and gather in ``sort_idx`` order.

    Args:
        x: Input rows of shape ``(N, ...)``.
        sort_idx: Indices into the repeated rows, of shape ``(N * k,)``.
        k: Repetition count, typically the number of experts selected per token.

    Returns:
        Repeated and reordered rows with shape ``(N * k, ...)``.
    """
    return jnp.take(x, sort_idx // k, axis=0)


def bincount(x: jax.Array, length: int) -> jax.Array:
    """Count non-negative integer values in a fixed-width histogram.

    Args:
        x: One-dimensional integer bin indices. Negative entries are ignored.
        length: Number of histogram bins.

    Returns:
        Counts of shape ``(length,)``.
    """
    # JAX clips negative entries into bin zero; mask them to honor this helper's contract.
    return jnp.bincount(x, weights=(x >= 0).astype(jnp.int32), length=length)


def canon_dim(ndim: int, dim: int) -> int:
    """Canonicalize a dimension index, accepting negative NumPy-style indices.

    Args:
        ndim: Rank of the indexed array.
        dim: Dimension index in ``[-ndim, ndim)``.

    Returns:
        Non-negative dimension index in ``[0, ndim)``.
    """
    return dim if dim >= 0 else ndim + dim


def psum_maybe(
    x: jax.Array,
    axes: tuple[str, ...],
    mesh: MeshLike,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Sum only across axes present on ``mesh`` with size greater than one.

    Args:
        x: Input array.
        axes: Candidate bound mesh axes to reduce over.
        mesh: Mesh describing the available axes and their sizes.
        dtype: Accumulation dtype; the result is cast back to the input dtype.

    Returns:
        Reduced array, or ``x`` unchanged if no axis qualifies.
    """
    names = tuple(a for a in axes if a in mesh.axis_names and mesh.shape.get(a, 1) > 1)
    return lax.psum(x.astype(dtype), names).astype(x.dtype) if names else x


def rsum_scatter_maybe(
    x: jax.Array, axis_name: str, dim: int, mesh: MeshLike, dtype: jnp.dtype = jnp.float32
) -> jax.Array:
    """Reduce-scatter only when ``axis_name`` exists and has size greater than one.

    Args:
        x: Input array.
        axis_name: Candidate bound mesh axis to reduce over.
        dim: Dimension to scatter, accepting negative indices.
        mesh: Mesh describing the available axes and sizes.
        dtype: Accumulation dtype; the result is cast back to the input dtype.

    Returns:
        The local tile of the reduced array, or ``x`` unchanged for a trivial axis.
    """
    if axis_name not in mesh.axis_names or mesh.shape.get(axis_name, 1) == 1:
        return x
    dim = canon_dim(x.ndim, dim)
    return lax.psum_scatter(x.astype(dtype), axis_name, scatter_dimension=dim, tiled=True).astype(x.dtype)


def slice_k_for_param_shards(
    x_mat: jax.Array, chunk: int, axes: tuple[str, ...], mesh: MeshLike, axis: int = 1
) -> jax.Array:
    """Select the activation chunk corresponding to the local parameter shard.

    Args:
        x_mat: Activation array.
        chunk: Width of the parameter shard along ``axis``.
        axes: Bound mesh axes, ordered fastest varying first.
        mesh: Mesh describing their sizes.
        axis: Activation dimension to slice.

    Returns:
        The local activation chunk, or the full array for unsharded parameters.
    """
    idx = 0
    stride = 1
    for ax in axes:
        size = mesh.shape.get(ax, 1)
        if size > 1:
            idx = idx + lax.axis_index(ax) * stride
            stride *= size
    if stride == 1 or chunk == x_mat.shape[axis]:
        return x_mat
    return lax.dynamic_slice_in_dim(x_mat, start_index=idx * chunk, slice_size=chunk, axis=axis)


def tp_global_topk(logits_shard: jax.Array, k: int, tp_axis: str) -> tuple[jax.Array, jax.Array]:
    """Compute global top-k over expert shards, gathering only local candidates.

    Args:
        logits_shard: Local router logits with shape ``(..., local_experts)``.
        k: Number of experts to select globally, at most the global expert count.
        tp_axis: Bound tensor-parallel axis holding the expert shards.

    Returns:
        Top-k values and global expert indices, each with shape ``(..., k)``.
    """
    vals_l, idx_l = lax.top_k(logits_shard, min(k, logits_shard.shape[-1]))
    idx_l = idx_l + lax.axis_index(tp_axis) * logits_shard.shape[-1]
    vals_all = lax.all_gather(vals_l, tp_axis, axis=-1, tiled=True)
    idx_all = lax.all_gather(idx_l, tp_axis, axis=-1, tiled=True)
    vals_g, pos = lax.top_k(vals_all, k)
    return vals_g, jnp.take_along_axis(idx_all, pos, axis=-1)


def sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    use_custom_vjp: bool = True,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Reorder ``inputs[sort_indices]`` along axis 0 with optional custom AD.

    Permutes the first dimension of ``inputs`` according to ``sort_indices``.
    With ``use_custom_vjp=True`` the operation uses
    :func:`sort_activations_custom`, whose reverse mode is a gather with the
    inverse permutation instead of the scatter-add JAX derives for a gather.
    The historical flag name is retained; forward mode, reverse mode, batching
    and higher-order derivatives are all supported.

    Args:
        inputs: Input activations to sort. Shape: (N, ...).
        sort_indices: Integer array of indices defining the permutation. Shape: (N,).
            Must be a valid permutation of range(N).
        use_custom_vjp: If True, uses the gather-transpose permutation.
            If False, uses standard JAX autodiff. Defaults to True.
        inverse_indices: Optional inverse of ``sort_indices``. Callers that
            unsort with ``argsort(p)`` should pass ``p`` to avoid recomputing it.

    Returns:
        Sorted activations where output[i] = inputs[sort_indices[i]].
        Shape: same as `inputs`.

    Raises:
        ValueError: If ``inputs.shape[0] != sort_indices.shape[0]``.

    Example:
        >>> x = jnp.array([[1, 2], [3, 4], [5, 6]])
        >>> indices = jnp.array([2, 0, 1])
        >>> sorted_x = sort_activations(x, indices)
        >>> # sorted_x = [[5, 6], [1, 2], [3, 4]]
    """
    if inputs.shape[0] != sort_indices.shape[0]:
        raise ValueError("Input and indices dimensions must match")

    if use_custom_vjp:
        return sort_activations_custom(inputs, sort_indices, inverse_indices)
    else:
        return inputs[sort_indices, ...]


def _inverse_permutation(sort_indices: jax.Array) -> jax.Array:
    """Invert a permutation of ``range(N)`` (O(N) scatter on GPU, argsort on TPU)."""
    if jax.default_backend() in ("gpu", "cuda"):
        n = sort_indices.shape[0]
        return (
            jnp.zeros((n,), dtype=sort_indices.dtype)
            .at[sort_indices]
            .set(jnp.arange(n, dtype=sort_indices.dtype), unique_indices=True)
        )
    return jnp.argsort(sort_indices).astype(sort_indices.dtype)


def sort_activations_custom(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Permute rows with gather-only derivatives in every autodiff mode.

    The permutation ``y = inputs[sort_indices]`` is posed as the linear solve
    ``y[inverse] = inputs``. Its solve is the forward gather and, because a
    permutation matrix is orthogonal, its transpose solve is the inverse gather.
    Reverse mode therefore gathers with ``inverse_indices`` rather than
    lowering the transpose of a gather, a row scatter-add, which on TPU costs
    roughly as much as the rest of the unpermute. JVP, batching and higher
    derivatives follow from :func:`jax.lax.custom_linear_solve`'s rules.
    Integer routing indices are nondifferentiable.

    Args:
        inputs: Input tensor to be sorted. Shape: (N, ...).
        sort_indices: Permutation of ``range(N)``. Shape: (N,).
        inverse_indices: Inverse of ``sort_indices``; computed when omitted.

    Returns:
        Sorted tensor where output[i] = inputs[sort_indices[i]].
    """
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
    rows = jax.lax.div(sort_indices, jnp.asarray(repeats, dtype=sort_indices.dtype))
    return inputs[rows, ...]


@_repeat_sort.defjvp
def _repeat_sort_jvp(repeats, primals, tangents):
    """The tangent is the repeat-then-sort composition, so reverse mode transposes to an inverse gather + row sum."""
    inputs, sort_indices, inverse_indices = primals
    d_inputs = tangents[0]
    out = _repeat_sort(inputs, sort_indices, inverse_indices, repeats)
    d_out = sort_activations_custom(jnp.repeat(d_inputs, repeats, axis=0), sort_indices, inverse_indices)
    return out, d_out


def repeat_sort_activations(
    inputs: jax.Array,
    sort_indices: jax.Array,
    repeats: int,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """``jnp.repeat(inputs, repeats, axis=0)[sort_indices]`` without materializing the repeat.

    The MoE dispatch replicates every token ``top_k`` times and sorts the copies by expert. Built literally, the
    repeat is a ``[tokens * top_k, H]`` buffer that XLA keeps (and that a remat recomputes) before the sorting gather.
    Here the forward gathers each sorted row straight from its token (``inputs[sort_indices // repeats]``); the tangent
    is the literal repeat followed by :func:`sort_activations_custom`, so reverse mode is an inverse-permutation gather
    of the cotangent followed by a sum over each token's ``repeats`` copies - the same backward as the literal form,
    with no scatter. Forward and reverse mode, higher derivatives and ``vmap`` all work. Values are bit-identical to
    the literal form (rows are moved, not computed).

    Args:
        inputs: Token rows ``[tokens, ...]``.
        sort_indices: Permutation of ``range(tokens * repeats)`` ordering the repeated rows.
        repeats: Copies per token (static).
        inverse_indices: Inverse of ``sort_indices``; computed when omitted.

    Returns:
        ``[tokens * repeats, ...]`` rows with ``out[i] = inputs[sort_indices[i] // repeats]``.

    Raises:
        ValueError: If ``sort_indices`` does not have ``tokens * repeats`` entries.
    """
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
    """The registered ``moe_row_gather`` / ``moe_row_gather_sum`` operations (Pallas TPU / TileLang GPU / XLA)."""
    from easydel.operations import resolve_operation

    return (
        resolve_operation("moe_row_gather"),
        resolve_operation("moe_row_gather_sum"),
    )


def _moe_row_scatter_kernel():
    """The registered ``moe_row_scatter`` operation (CuTe GPU / XLA)."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_scatter")


def _can_use_row_scatter(x, k: int, num_out_rows: int, out_dtype, **kw) -> bool:
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return False
    from ejkernel.modules import row_scatter_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    dst_spec = jax.ShapeDtypeStruct((int(x.shape[0]), int(k)), jnp.int32)
    return row_scatter_unsupported_reason(x, dst_spec, int(num_out_rows), out_dtype=out_dtype, **kw) is None


def _sort_routes(keys: jax.Array, num_experts: int, allow_gpu: bool = True):
    if allow_gpu and (rs := _try_gpu_moe_route_sort(keys, num_experts)) is not None:
        return rs
    return jnp.argsort(keys), None, None


def _try_gpu_moe_route_sort(sort_keys: jax.Array, num_experts: int) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    if jax.default_backend() not in ("gpu", "cuda") or check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if gd.is_batch_or_jvp_tracer(sort_keys) or gd.resolve_gpu_mesh(sort_keys) != (True, None):
        return None
    from ejkernel.modules import moe_route_sort_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    if moe_route_sort_unsupported_reason(sort_keys, num_experts) is not None:
        return None
    from easydel.operations import resolve_operation

    return resolve_operation("moe_route_sort")(sort_keys, num_experts)


def _moe_row_gather_quantized_kernel():
    """The registered ``moe_row_gather_quantized`` operation (int8 code rows + f32 row scales; XLA fallback)."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_gather_quantized")


def _moe_row_gather_sum_packed_kernel():
    """The registered ``moe_row_gather_sum_packed`` operation (rows in the int32 paired layout; XLA fallback)."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_gather_sum_packed")


def _moe_row_gather_sum_entry(*, live_slot_kernel: bool):
    """One ``moe_row_gather_sum`` operation entry: auto/Pallas TPU or forced XLA.

    Args:
        live_slot_kernel: Use the auto/Pallas TPU operation, which runs its DMA kernels (the live-slot kernel under
            ``skip_negative``) where ``row_gather_sum_unsupported_reason`` allows and the XLA entry elsewhere;
            ``False`` pins the operation to XLA directly.

    Returns:
        A callable ``(y, indices, weights, out_dtype=None, skip_negative=False) -> [tokens, hidden]``.
    """
    from easydel.operations import resolve_operation

    op = resolve_operation("moe_row_gather_sum")
    if live_slot_kernel:
        return op
    return functools.partial(op, platform="xla")


def _float0_zeros(x: jax.Array) -> np.ndarray:
    return np.zeros(x.shape, dtype=jax.dtypes.float0)


def row_gather_valid_prefix_unsupported_reason(
    inputs: jax.Array,
    out_hidden: int | None = None,
) -> str | None:
    """Why :func:`sort_activations_valid_prefix` cannot run its accelerator row-gather kernel here (``None``: it can)."""
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "FORCE_NATIVE_RUNTIME selects the native path"
    from ejkernel.modules import row_gather_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    if inputs.ndim != 2:
        return f"rank-{inputs.ndim} inputs"
    rows, hidden = inputs.shape
    idx_struct = jax.ShapeDtypeStruct((rows,), jnp.int32)
    reason = row_gather_unsupported_reason(inputs, idx_struct)
    if reason is not None:
        return f"permute gather: {reason}"
    if out_hidden is not None and int(out_hidden) != hidden:
        reason = row_gather_unsupported_reason(
            jax.ShapeDtypeStruct((rows, int(out_hidden)), inputs.dtype),
            idx_struct,
        )
        if reason is not None:
            return f"unsort gather: {reason}"
    return None


@jax.custom_vjp
def _kernel_sort_valid_prefix(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array,
    valid_rows: jax.Array,
) -> jax.Array:
    gather, _ = _moe_row_gather_kernels()
    return gather(inputs, sort_indices, valid_rows=valid_rows)[0]


def _kernel_sort_valid_prefix_fwd(inputs, sort_indices, inverse_indices, valid_rows):
    out = _kernel_sort_valid_prefix(inputs, sort_indices, inverse_indices, valid_rows)
    return out, (sort_indices, inverse_indices, valid_rows)


def _kernel_sort_valid_prefix_bwd(residuals, ct):
    sort_indices, inverse_indices, valid_rows = residuals
    gather, _ = _moe_row_gather_kernels()
    d_inputs = gather(ct, inverse_indices, valid_rows=valid_rows)[0]
    return (
        d_inputs,
        _float0_zeros(sort_indices),
        _float0_zeros(inverse_indices),
        _float0_zeros(valid_rows),
    )


_kernel_sort_valid_prefix.defvjp(_kernel_sort_valid_prefix_fwd, _kernel_sort_valid_prefix_bwd)


def sort_activations_valid_prefix(
    inputs: jax.Array,
    sort_indices: jax.Array,
    valid_rows: jax.Array,
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """Prefix-bounded ``inputs[sort_indices]`` via ``moe_row_gather(..., valid_rows=valid_rows)``.

    Requires ``sort_indices[:valid_rows]`` to be a bijection on ``[0, valid_rows)``. Only rows ``[0, valid_rows)``
    of ``inputs`` (and of the backward cotangent) are read; rows at or past ``valid_rows`` of the output (and of
    ``d_inputs``) are unspecified and never read by downstream prefix-bounded consumers.
    """
    sort_indices = sort_indices.astype(jnp.int32)
    if inverse_indices is None:
        inverse_indices = _inverse_permutation(sort_indices)
    else:
        inverse_indices = inverse_indices.astype(jnp.int32)
    return _kernel_sort_valid_prefix(
        inputs,
        sort_indices,
        inverse_indices,
        jnp.asarray(valid_rows, dtype=jnp.int32),
    )


def row_gather_dispatch_unsupported_reason(inputs: jax.Array, repeats: int) -> str | None:
    """Why :func:`kernel_repeat_sort_activations` cannot run its accelerator kernels here (``None``: it can).

    Checks ``FORCE_NATIVE_RUNTIME``, the forward gather, and the backward gather-sum. Only shapes and dtypes are read.
    """
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "FORCE_NATIVE_RUNTIME selects the native path"
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        row_gather_sum_unsupported_reason,
        row_gather_unsupported_reason,
    )

    if inputs.ndim != 2:
        return f"rank-{inputs.ndim} inputs"
    tokens, hidden = inputs.shape
    rows = tokens * int(repeats)
    reason = row_gather_unsupported_reason(inputs, jax.ShapeDtypeStruct((rows,), jnp.int32))
    if reason is not None:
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
    """Why :func:`kernel_unsort_combine` cannot run its accelerator kernels here (``None``: it can).

    Checks ``FORCE_NATIVE_RUNTIME``, the forward gather-sum, and the backward scaled gather with its fused row dot.
    """
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return "FORCE_NATIVE_RUNTIME selects the native path"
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


_XLA_ROW_GATHER_MAX_HIDDEN = 2560
_XLA_ROW_GATHER_MAX_SOURCE_BYTES = 40 * 1024 * 1024


def _prefer_xla_row_gather(tokens: int, hidden: int, dtype: jnp.dtype) -> bool:
    """Whether XLA ``jnp.take`` beats Pallas per-row DMA for narrow token tables on TPU.

    Measured on TPU v5p (``N=4096..8192``, ``M=32768..65536``): for ``H <= 2560``
    (e.g. ``H=2048, 2304``) where the token table fits in ``<= 40 MiB``, XLA's
    gather beats Pallas ``moe_row_gather`` by 1.30x-1.48x and avoids the packed
    source buffer, whereas at ``H >= 3072`` Pallas wins by 1.8x-2.4x. Fused
    gather-sum (combine forward and dispatch VJP) stays on Pallas at all widths.
    """
    if jax.default_backend() in ("gpu", "cuda"):
        return False
    return (
        int(hidden) <= _XLA_ROW_GATHER_MAX_HIDDEN
        and int(tokens) * int(hidden) * jnp.dtype(dtype).itemsize <= _XLA_ROW_GATHER_MAX_SOURCE_BYTES
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _kernel_repeat_sort(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array,
    repeats: int,
    use_xla_gather: bool,
):
    if not use_xla_gather and _can_use_row_scatter(inputs, repeats, int(inverse_indices.shape[0]), inputs.dtype):
        return _moe_row_scatter_kernel()(
            inputs, inverse_indices.reshape(int(inputs.shape[0]), repeats), int(inverse_indices.shape[0])
        )[0]
    rows = jax.lax.div(sort_indices, jnp.asarray(repeats, dtype=sort_indices.dtype))
    if use_xla_gather:
        return jnp.take(inputs, rows, axis=0)
    gather, _ = _moe_row_gather_kernels()
    return gather(inputs, rows)[0]


def _kernel_repeat_sort_fwd(inputs, sort_indices, inverse_indices, repeats, use_xla_gather):
    return _kernel_repeat_sort(inputs, sort_indices, inverse_indices, repeats, use_xla_gather), (
        sort_indices,
        inverse_indices,
    )


def _kernel_repeat_sort_bwd(repeats, use_xla_gather, residuals, ct):
    del use_xla_gather
    sort_indices, inverse_indices = residuals
    _, gather_sum = _moe_row_gather_kernels()
    tokens = inverse_indices.shape[0] // repeats
    ones = jnp.ones((tokens, repeats), jnp.float32)
    d_inputs = gather_sum(ct, inverse_indices.reshape(tokens, repeats), ones, ct.dtype)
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
    """:func:`repeat_sort_activations` through the ejkernel Pallas TPU row-gather kernels.

    Forward: ``out[i] = inputs[sort_indices[i] // repeats]`` by per-row DMA (``moe_row_gather``) or XLA ``jnp.take``
    when ``use_xla_gather=True``, bit-identical to the gather. Backward: ``d_inputs[t] = sum_j
    ct[inverse_indices[t * repeats + j]]`` by a fused gather-sum (``moe_row_gather_sum``, fp32 accumulation). A
    ``jax.custom_vjp``: first-order reverse mode only (no ``jvp``). Callers check
    :func:`row_gather_dispatch_unsupported_reason` first; unsupported shapes would still compute through the
    kernels' XLA fallback.

    Args:
        inputs: Token rows ``[tokens, H]``.
        sort_indices: Permutation of ``range(tokens * repeats)``.
        repeats: Copies per token (static).
        inverse_indices: Inverse of ``sort_indices``; computed when omitted.
        use_xla_gather: Use XLA ``jnp.take`` for the forward gather while keeping Pallas ``moe_row_gather_sum`` for
            the backward reduction (faster for narrow tables ``H <= 2560`` on TPU v5p).

    Returns:
        ``[tokens * repeats, H]`` rows in ``inputs.dtype``.
    """
    if inverse_indices is None:
        inverse_indices = _inverse_permutation(sort_indices)
    return _kernel_repeat_sort(
        inputs,
        sort_indices.astype(jnp.int32),
        inverse_indices.astype(jnp.int32),
        int(repeats),
        bool(use_xla_gather),
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _kernel_unsort_combine(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather):
    del use_xla_gather
    _, gather_sum = _moe_row_gather_kernels()
    return gather_sum(intermediate, inverse_indices.reshape(weights.shape), weights, out_dtype)


def _kernel_unsort_combine_fwd(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather):
    out = _kernel_unsort_combine(intermediate, weights, sort_indices, inverse_indices, out_dtype, use_xla_gather)
    return out, (intermediate, weights, sort_indices, inverse_indices)


def _permute_by_key(key: jax.Array, values: jax.Array) -> jax.Array:
    """``out[key[i]] = values[i]`` for a permutation ``key`` of ``range(values.shape[0])``, as one key-value sort.

    Element ``i`` lands at the rank of ``key[i]`` among the keys, which is ``key[i]`` itself. No value is computed, so
    the result is bit-identical to a gather by the inverse permutation. In a 45-layer GLM-5.3-Flash training step on
    TPU v5p at 131072 tokens per sequence, the combine backward's 1-D gathers (262,144 fp32 values per 32768-token
    chunk) took 1.32 s of one chip's op time and the sorts that replace them 0.05 s.
    """
    if jax.default_backend() in ("gpu", "cuda"):
        return jnp.zeros_like(values).at[key.astype(jnp.int32)].set(values, unique_indices=True)
    return jax.lax.sort((key.astype(jnp.int32), values), num_keys=1)[1]


def _kernel_unsort_combine_bwd(out_dtype, use_xla_gather, residuals, d_out):
    del out_dtype
    intermediate, weights, sort_indices, inverse_indices = residuals
    k, n_rows, idt = int(weights.shape[1]), int(intermediate.shape[0]), intermediate.dtype
    if not use_xla_gather and _can_use_row_scatter(d_out, k, n_rows, idt, scale=weights, dot_with=intermediate):
        di, dw = _moe_row_scatter_kernel()(
            d_out, inverse_indices.reshape(weights.shape), n_rows, scale=weights, dot_with=intermediate, out_dtype=idt
        )
        return di.astype(idt), dw.astype(weights.dtype), _float0_zeros(sort_indices), _float0_zeros(inverse_indices)
    rows = jax.lax.div(sort_indices, jnp.asarray(k, dtype=sort_indices.dtype))
    is_gpu, w_flat = jax.default_backend() in ("gpu", "cuda"), weights.reshape(-1).astype(jnp.float32)
    scale = w_flat[sort_indices] if is_gpu else _permute_by_key(inverse_indices, w_flat)
    if use_xla_gather:
        gathered_f32 = jnp.take(d_out, rows, axis=0).astype(jnp.float32)
        d_intermediate = (gathered_f32 * scale[:, None]).astype(idt)
        d_sorted = jnp.sum(gathered_f32 * intermediate.astype(jnp.float32), axis=-1)
    else:
        gather, _ = _moe_row_gather_kernels()
        d_intermediate, d_sorted = gather(d_out, rows, scale, intermediate)
    dw_src = d_sorted[inverse_indices] if is_gpu else _permute_by_key(sort_indices, d_sorted)
    return (
        d_intermediate.astype(idt),
        dw_src.reshape(weights.shape).astype(weights.dtype),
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
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """The :func:`unpermute` unsort + weighted top-k sum through the ejkernel row-gather kernels.

    Args:
        intermediate: Expert outputs in expert-sorted order ``[tokens * k, H]``.
        sort_indices: The dispatch permutation (``permute``'s ``sorted_selected_experts``).
        weights: Combine weights ``[tokens, k]``.
        out_dtype: Output dtype.
        use_xla_gather: Use XLA ``jnp.take`` + fused multiply/dot for the backward gather.
        inverse_indices: Optional precomputed inverse permutation of ``sort_indices``.

    Returns:
        ``[tokens, H]`` in ``out_dtype``.
    """
    sort_indices = sort_indices.astype(jnp.int32)
    inv_indices = (
        inverse_indices.astype(jnp.int32) if inverse_indices is not None else _inverse_permutation(sort_indices)
    )
    return _kernel_unsort_combine(
        intermediate,
        weights,
        sort_indices,
        inv_indices,
        jnp.dtype(out_dtype),
        bool(use_xla_gather),
    )


@dataclass(frozen=True)
class MoeFusedHooks:
    """Optional callbacks executed at key points of the fused MoE pipeline.

    Hooks allow fine-grained customization of the MoE execution flow without modifying
    core logic. Each hook is invoked at a specific stage of the pipeline and can
    inspect/modify tensors.

    **Routing & Selection Hooks:**
        before_gate: Invoked before gate/router layer. Can preprocess hidden states.
            Signature: (hidden_states: Array) -> Array

        after_gate: Invoked after gate/router logits are computed. Can postprocess logits.
            Signature: (gate_logits: Array) -> Array

        normalize_gate_logits: Invoked to compute gate weights from logits. If set, replaces
            the default softmax normalization. Useful for models using sigmoid-based routing
            (e.g., Llama4) instead of softmax.
            Signature: (gate_logits: Array) -> Array
            Default: softmax(gate_logits)

        before_topk: Invoked before top-k expert selection. Can modify logits before selection.
            Signature: (gate_logits: Array) -> Array

        select_hook: Invoked after top-k selection to refine expert weights/scores.
            Used for custom routing logic or weight normalization.
            Signature: (selected_weights: Array, selected_experts: Array) -> (weights: Array, experts: Array)

            Default for TOP_K routing: Normalizes weights by their sum (softmax-like normalization).

    **Expert Processing Hooks:**
        refine_weights_hook: Invoked before W_i and W_u (gate/up) projections.
            Can refine expert weights before linear transformations.
            Signature: (weights: Array) -> Array

        after_wiwu: Invoked after W_i and W_u (gate/up) projections.
            Can post-process expert intermediate activations.
            Signature: (intermediate: Array) -> Array

        before_wo: Invoked before W_o (output) projection.
            Can modify combined expert outputs before final projection.
            Signature: (combined_output: Array) -> Array

        after_wo: Invoked after W_o (output) projection.
            Can post-process final expert layer outputs.
            Signature: (output: Array) -> Array

    **Distributed Execution Hooks:**
        refine_inputs_hook: Invoked before expert-parallel all-to-all communication.
            Can refine token representations or route them to specific experts.
            Signature: (inputs: Array, weights: Array, shape: Tuple) -> Array

        after_ep_receive: Invoked after receiving tokens from other expert shards.
            Can refine received token representations before expert computation.
            Signature: (received_tokens: Array) -> Array

    **Output Combination Hooks:**
        before_combine: Invoked before combining outputs from multiple experts per token.
            Can adjust expert weights or outputs before weighted sum.
            Signature: (outputs: Array, weights: Array) -> (outputs: Array, weights: Array)

        finalize_output: Invoked at the very end of MoE computation.
            Can apply final normalization, residual connections, etc.
            Signature: (final_output: Array) -> Array

    Default behavior: All hooks are `None`, so the pipeline proceeds without intervention.
    """

    before_gate: Callable | None = None
    after_gate: Callable | None = None
    normalize_gate_logits: Callable | None = None  # If set, replaces default softmax normalization
    before_topk: Callable | None = None
    select_hook: Callable | None = None
    refine_inputs_hook: Callable | None = None
    scale_replicated_inputs: Callable | None = None  # Scale inputs after replication for input-scaling MoE
    after_ep_receive: Callable | None = None
    refine_weights_hook: Callable | None = None
    output_weights_hook: Callable | None = None  # Modify weights during output combination (unpermute)
    after_wiwu: Callable | None = None
    before_wo: Callable | None = None
    after_wo: Callable | None = None
    before_combine: Callable | None = None
    finalize_output: Callable | None = None

    def __hash__(self) -> int:
        """Makes the hooks dataclass hashable for SpecTrax graph hashing.

        Returns:
            Hash value based on the identity of all hook callables.

            Uses id() of callables rather than hashing the functions themselves,
            which works correctly for functions, lambdas, and partials.
        """
        return hash(
            (
                id(self.before_gate),
                id(self.after_gate),
                id(self.normalize_gate_logits),
                id(self.before_topk),
                id(self.select_hook),
                id(self.refine_inputs_hook),
                id(self.scale_replicated_inputs),
                id(self.after_ep_receive),
                id(self.refine_weights_hook),
                id(self.output_weights_hook),
                id(self.after_wiwu),
                id(self.before_wo),
                id(self.after_wo),
                id(self.before_combine),
                id(self.finalize_output),
            )
        )

    def replace(self, **kws) -> MoeFusedHooks:
        """Create a new MoeFusedHooks instance with some fields replaced.

        This method creates a copy of the current hooks with specified fields
        updated to new values, leaving other fields unchanged. Uses dataclass
        replace() for immutable updates.

        Args:
            **kws: Keyword arguments specifying which hooks to replace and
                their new values. Valid keys match the hook attribute names:
                before_gate, after_gate, normalize_gate_logits, before_topk,
                select_hook, refine_inputs_hook, scale_replicated_inputs,
                after_ep_receive, refine_weights_hook, output_weights_hook,
                after_wiwu, before_wo, after_wo, before_combine, finalize_output.

        Returns:
            A new MoeFusedHooks instance with the specified fields replaced.

        Example:
            >>> hooks = MoeFusedHooks(before_gate=my_hook)
            >>> new_hooks = hooks.replace(after_gate=another_hook, before_wo=third_hook)
            >>> # hooks.before_gate is preserved, after_gate and before_wo are updated
        """
        return replace(self, **kws)


class _Transform(enum.Enum):
    """Enumeration of transformation strategies for all-to-all communication parameters.

    This enum defines different strategies for computing offsets and sizes used in
    ragged all-to-all communication patterns during expert parallel execution. Each
    strategy corresponds to a different parameter needed for `jax.lax.ragged_all_to_all`.

    Ragged all-to-all is used when different devices need to exchange variable-sized
    chunks of data, which is common in MoE when tokens are redistributed across expert
    shards based on routing decisions.

    Attributes:
        INPUT_OFFSET: Strategy for computing input buffer offsets.
            Determines where to read from in the local input buffer when sending
            data to each destination device.

        SEND_SIZE: Strategy for computing send buffer sizes.
            Specifies how many elements to send to each destination device.

        OUTPUT_OFFSET: Strategy for computing output buffer offsets.
            Determines where to write received data in the local output buffer.

        RECV_SIZE: Strategy for computing receive buffer sizes.
            Specifies how many elements to receive from each source device.

    Note:
        This enum is used internally by `get_all_to_all_params` to compute
        the communication parameters for expert-parallel token redistribution.
    """

    INPUT_OFFSET = enum.auto()
    SEND_SIZE = enum.auto()
    OUTPUT_OFFSET = enum.auto()
    RECV_SIZE = enum.auto()


def get_all_to_all_params(
    all_shards_group_sizes: jax.Array,
    shard_id: int,
    num_expert_parallelism: int,
    is_batch_sharded: bool,
    is_dispatch: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute send/receive offsets and sizes for a ragged expert-parallel all-to-all.

    Builds the four index vectors required by :func:`jax.lax.ragged_all_to_all`
    when expert-parallel ranks redistribute tokens that were assigned to
    experts owned by different shards. Handles the two layouts of
    ``all_shards_group_sizes`` (per-(batch_shard, expert) vs per-expert).

    Args:
        all_shards_group_sizes: Array containing the number of tokens assigned to each
            expert across all shards. Shape is either [num_batch_shards, num_experts]
            when batch is sharded, or [num_experts] when batch is replicated.
        shard_id: The ID of the current shard/device in the expert parallel dimension.
        num_expert_parallelism: Total number of expert parallel shards.
        is_batch_sharded: Whether the batch dimension is also sharded across devices.
            If True, tokens are distributed across both batch and expert dimensions.
            If False, the batch is replicated and only experts are distributed.
        is_dispatch: Direction of the exchange. ``True`` computes parameters
            for the dispatch all-to-all (tokens travel from their home batch
            shard to the shard owning their expert); ``False`` computes the
            combine direction (expert outputs travel back to the tokens' home
            shards). The combine is the same exchange with the traffic matrix
            transposed: ``matrix[i, j]`` - rows batch shard *i* sends expert
            shard *j* at dispatch - becomes the rows *j* returns to *i*.
            Transposition is a no-op for the 1-D replicated-batch layout, so
            this flag only matters when ``is_batch_sharded=True``.

    Returns:
        A tuple containing four arrays:
            - input_offsets: Offsets into the input buffer for each expert. Shape: (num_experts,).
            - send_sizes: Number of tokens to send to each expert shard. Shape: (num_experts,).
            - output_offsets: Offsets into the output buffer for received tokens. Shape: (num_experts,).
            - recv_sizes: Number of tokens to receive from each shard. Shape: (num_experts,).

    """

    def transform(inp, shard_id, strategy, is_batch_sharded):
        """Compute one of four ragged-all-to-all parameter vectors.

        Selects between sharded-batch and replicated-batch layouts and emits
        the offsets/sizes for the requested ``strategy`` (one of the
        :class:`_Transform` members).

        Args:
            inp: Group-size table. ``int[num_batch_shards, num_experts]`` when
                ``is_batch_sharded`` is ``True``, otherwise
                ``int[num_experts]``.
            shard_id: Index of the local shard along the EP axis.
            strategy: Which parameter to compute (input offsets, send sizes,
                output offsets, or receive sizes).
            is_batch_sharded: Whether the batch axis is also sharded across
                devices (controls the layout of ``inp``).

        Returns:
            Array with the requested offsets/sizes, sized for the local
            shard's view of the all-to-all communication.

        Raises:
            ValueError: When ``strategy`` falls through both branches without
                matching any case (defensive guard, should not happen for
                valid :class:`_Transform` values).
        """
        if is_batch_sharded:
            if strategy == _Transform.INPUT_OFFSET:
                local = inp[shard_id]
                return jnp.concatenate([jnp.array([0], dtype=inp.dtype), jnp.cumsum(local)[:-1]])
            elif strategy == _Transform.SEND_SIZE:
                return inp[shard_id]
            elif strategy == _Transform.OUTPUT_OFFSET:
                zero = jnp.zeros((1, *inp.shape[1:]), dtype=inp.dtype)
                cum = jnp.cumsum(jnp.concatenate([zero, inp], axis=0), axis=0, dtype=inp.dtype)
                return cum[shard_id]
            elif strategy == _Transform.RECV_SIZE:
                return inp[:, shard_id]
        else:
            if strategy == _Transform.INPUT_OFFSET:
                return jnp.zeros(num_expert_parallelism, dtype=inp.dtype)
            elif strategy == _Transform.SEND_SIZE:
                return jnp.repeat(inp[shard_id], num_expert_parallelism)
            elif strategy == _Transform.OUTPUT_OFFSET:
                base = jnp.concatenate([jnp.array([0], dtype=inp.dtype), jnp.cumsum(inp[:-1])])
                return jnp.repeat(base[shard_id], num_expert_parallelism)
            elif strategy == _Transform.RECV_SIZE:
                return inp
        raise ValueError("Unknown transform")

    matrix = all_shards_group_sizes if is_dispatch else jnp.transpose(all_shards_group_sizes)
    in_off = transform(matrix, shard_id, _Transform.INPUT_OFFSET, is_batch_sharded)
    send = transform(matrix, shard_id, _Transform.SEND_SIZE, is_batch_sharded)
    out_off = transform(matrix, shard_id, _Transform.OUTPUT_OFFSET, is_batch_sharded)
    recv = transform(matrix, shard_id, _Transform.RECV_SIZE, is_batch_sharded)
    return in_off, send, out_off, recv


def replicated_expert_combine(inputs, counts, *, axis_name, output_rows):
    """Fan out disjoint expert prefixes with a correct additive transpose.

    The primal retains ragged-all-to-all. With replicated batches every peer
    reads the same local prefix. Its transpose therefore needs to SUM peer
    cotangents; overlapping ragged receive writes do not implement that sum.
    A gather-plus-psum tangent gives the same linear map and a valid transpose.
    Counts must be replicated, nonnegative, and sum to at most output_rows;
    each local prefix must fit inputs. This is not the batch-sharded exchange.
    """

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
        local = jnp.take(dx, index, axis=0, mode="clip")
        local = jnp.where(valid.reshape((output_rows,) + (1,) * (x.ndim - 1)), local, 0)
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
    inverse_selected_experts: jax.Array | None = None,
) -> jax.Array:
    """Combine for replicated-batch expert parallelism: local unpermute + one ``psum``."""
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
        inverse_selected_experts=inverse_selected_experts,
    )
    return jax.lax.psum(partial, axis_name).astype(dtype)


def build_ep_traffic_matrix(global_group_sizes: jax.Array, ep_size: int, local_expert_size: int) -> jax.Array:
    """Fold a per-shard routing table into the EP dispatch traffic matrix.

    Args:
        global_group_sizes: Per-source-shard token counts per global expert,
            as produced by ``all_gather`` of each shard's ``group_sizes``.
            Shape ``[ep_size, num_experts]``.
        ep_size: Number of expert-parallel shards.
        local_expert_size: Experts owned by each shard
            (``num_experts // ep_size``).

    Returns:
        Integer matrix of shape ``[ep_size, ep_size]`` where entry ``[i, j]``
        is the number of token rows batch shard *i* sends to expert shard *j*
        during the batch-sharded dispatch all-to-all (experts
        ``[j * local_expert_size, (j + 1) * local_expert_size)`` are owned by
        shard *j*, and the dispatch buffer is sorted by global expert id, so
        each destination's rows are contiguous on the sender).
    """
    return jnp.sum(global_group_sizes.reshape(ep_size, ep_size, local_expert_size), axis=2)


def ep_batch_receive_buffer_rows(
    local_tokens: int,
    num_experts_per_tok: int,
    ep_size: int,
    local_expert_size: int,
) -> int:
    """Worst-case static row bound for the batch-sharded dispatch receive buffer.

    ``jax.lax.ragged_all_to_all`` needs a statically-shaped receive buffer.
    In the worst routing case every token in the EP group routes to a single
    shard's experts, so the bound starts at ``ep_size * local_tokens * k``
    rows (all ``ep_size`` source shards send all their replicated rows to
    one destination). A token's ``k`` chosen experts are distinct, so a
    single token can contribute at most ``min(k, local_expert_size)`` rows
    to any one shard, which tightens the bound to
    ``ep_size * local_tokens * min(k, local_expert_size)`` - MaxText's
    ``min(ep, num_experts / k)`` worst-case factor expressed in integer
    arithmetic. Balanced routing fills only ``local_tokens * k`` of these
    rows; the slack tail is zero-filled and masked out of every grouped
    matmul (a capacity-style ``ragged_buffer_factor`` truncation is a noted
    follow-up, not implemented).

    Args:
        local_tokens: Tokens resident on one shard (``batch_local * seq``).
        num_experts_per_tok: Routing top-k width.
        ep_size: Number of expert-parallel shards.
        local_expert_size: Experts owned by each shard.

    Returns:
        Static row count for the receive buffer.
    """
    per_source_rows = int(local_tokens) * min(int(num_experts_per_tok), int(local_expert_size))
    return int(ep_size) * per_source_rows


def ep_batch_all_to_all_peer_capacity(
    local_tokens: int, num_experts_per_tok: int, ep_size: int, local_expert_size: int, *, capacity_factor=None, align=128
) -> int:
    """Static per-peer row capacity for fixed-shape GPU ``jax.lax.all_to_all``."""
    worst = int(local_tokens) * min(int(num_experts_per_tok), int(local_expert_size))
    if capacity_factor is None:
        return worst
    if not math.isfinite(cf := float(capacity_factor)) or cf <= 0.0:
        raise ValueError(f"capacity_factor must be positive and finite, got {capacity_factor!r}.")
    bounded = max(1, math.ceil((int(local_tokens) * int(num_experts_per_tok) / max(1, int(ep_size))) * cf))
    a = int(align)
    return min(worst, ((bounded + a - 1) // a) * a if a > 1 else bounded)


def build_ep_all_to_all_recv_expert_indices(
    global_group_sizes, ep_size: int, local_expert_size: int, shard_index, cap: int
):
    """Assign local expert IDs (or sentinel ``local_expert_size``) to ``all_to_all`` receive slots."""
    ep, les = int(ep_size), int(local_expert_size)
    loc_2d = jax.lax.dynamic_slice_in_dim(global_group_sizes.astype(jnp.int32), shard_index * les, les, axis=1)
    run_ends = jnp.cumsum(loc_2d, axis=1, dtype=jnp.int32)
    run_idx = jnp.zeros((ep, int(cap)), jnp.int32)
    if les > 1:
        src = jnp.broadcast_to(jnp.arange(ep, dtype=jnp.int32)[:, None], (ep, les - 1))
        run_idx = jnp.cumsum(run_idx.at[src, run_ends[:, :-1]].add(1, mode="drop"), axis=1, dtype=jnp.int32)
    exp_idx = jnp.where(jnp.arange(int(cap), dtype=jnp.int32)[None, :] < run_ends[:, -1:], run_idx, jnp.int32(les))
    return exp_idx.reshape(-1), jnp.sum(loc_2d, axis=0, dtype=jnp.int32)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _bijective_masked_gather(src, idx_pack, use_kernel: bool) -> jax.Array:
    fi, fv, _, _ = idx_pack
    if use_kernel:
        return _moe_row_gather_kernels()[0](
            src, jnp.where(fv, fi, jnp.int32(-1)), out_dtype=src.dtype, skip_negative=True
        )[0]
    g = jnp.take(src, fi, axis=0)
    return jnp.where(fv[:, None], g, jnp.zeros_like(g))


def _bijective_masked_gather_bwd(uk, idx_pack, ct):
    fi, fv, bi, bv = idx_pack
    return _bijective_masked_gather(ct, (bi, bv, fi, fv), uk), jax.tree_util.tree_map(_float0_zeros, idx_pack)


_bijective_masked_gather.defvjp(
    lambda s, ip, uk: (_bijective_masked_gather(s, ip, uk), ip), _bijective_masked_gather_bwd
)


def _ep_slot_2d(inv_idx, u_slot, u_v, shape) -> jax.Array:
    inv_2d = inv_idx.reshape(shape)
    return jnp.where(u_v[inv_2d], u_slot[inv_2d], jnp.int32(-1))


def ep_local_masked_permute(buf, loc_route, *, unsort: bool = False, row_gather_kernel=None) -> jax.Array:
    """Compact (``unsort=False``) or scatter (``unsort=True``) EP receive-buffer rows with hermetic tail zeroing."""
    from ejkernel.modules import row_gather_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    valid_rows, loc_s, loc_i, recv_v = loc_route
    n = int(buf.shape[0])
    pref_v = jnp.arange(n, dtype=jnp.int32) < jnp.asarray(valid_rows, jnp.int32)
    fi, fv, bi, bv = (loc_i, recv_v, loc_s, pref_v) if unsort else (loc_s, pref_v, loc_i, recv_v)
    probe = jax.ShapeDtypeStruct((n,), jnp.int32)
    use_k = (
        jax.default_backend() in ("gpu", "cuda")
        and row_gather_kernel is not False
        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        and buf.ndim == 2
        and row_gather_unsupported_reason(buf, probe, out_dtype=buf.dtype, skip_negative=True) is None
    )
    return _bijective_masked_gather(buf, (fi.astype(jnp.int32), fv, bi.astype(jnp.int32), bv), use_k)


def scatter_or_gather_ep_rows(
    src_2d, ep_pack, *, n_rows: int, k: int, dtype, row_gather_kernel=None, scale=None, dot_with=None
):
    """Route ``[tokens, H]`` rows into sorted or EP-packed slots via CuTe scatter, TileLang gather, or XLA take."""
    from ejkernel.modules import row_gather_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    is_ep, s_sel, i_sel = len(ep_pack) == 6, ep_pack[0], ep_pack[1]
    allow = row_gather_kernel is not False and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
    if is_ep:
        p_src, p_v, u_slot, u_v = ep_pack[2:]
        allow = allow and jax.default_backend() in ("gpu", "cuda")
        sc_kw = {"skip_negative": True, "valid_out_mask": p_v}
        dst, routes = _ep_slot_2d(i_sel, u_slot, u_v, (int(src_2d.shape[0]), k)), s_sel[p_src]
    else:
        p_v = u_slot = u_v = None
        sc_kw, dst, routes = {"skip_negative": False}, i_sel.reshape(-1, k), s_sel
    if scale is not None:
        sc_kw["scale"] = scale
    if dot_with is not None:
        sc_kw["dot_with"] = dot_with
    if allow and _can_use_row_scatter(src_2d, k, n_rows, dtype, **sc_kw):
        return _moe_row_scatter_kernel()(src_2d, dst, n_rows, out_dtype=dtype, **sc_kw)
    tok = jax.lax.div(routes, jnp.int32(k))
    idx = jnp.where(p_v, tok, jnp.int32(-1)) if is_ep else tok.astype(jnp.int32)
    src_c = src_2d.astype(dtype)
    r_sc = None if scale is None else scale.reshape(-1).astype(jnp.float32)[routes]
    if is_ep and r_sc is not None:
        r_sc = jnp.where(p_v, r_sc, jnp.float32(0.0))
    if allow and row_gather_unsupported_reason(src_c, idx, r_sc, dot_with, out_dtype=dtype, skip_negative=is_ep) is None:
        out, d_dot = _moe_row_gather_kernels()[0](src_c, idx, r_sc, dot_with, out_dtype=dtype, skip_negative=is_ep)
    else:
        raw = jnp.take(src_c, tok, axis=0)
        out = raw if r_sc is None else (raw.astype(jnp.float32) * r_sc[:, None]).astype(dtype)
        out = jnp.where(p_v[:, None], out, jnp.asarray(0, dtype=dtype)) if is_ep else out
        d_dot = (
            jnp.sum(raw.astype(jnp.float32) * dot_with.astype(jnp.float32), axis=-1) if dot_with is not None else None
        )
    if dot_with is None:
        return out, None
    dw = jnp.where(u_v[i_sel], d_dot[u_slot[i_sel]], jnp.float32(0.0)) if is_ep else d_dot[i_sel]
    return out, dw.reshape(scale.shape)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _kernel_ep_permute_and_pack(inputs_2d, ep_pack, meta):
    k, _in_dt, out_dt, rgk = meta
    return scatter_or_gather_ep_rows(
        inputs_2d, ep_pack, n_rows=int(ep_pack[2].shape[0]), k=k, dtype=out_dt, row_gather_kernel=rgk
    )[0]


def _kernel_ep_permute_and_pack_bwd(meta, ep_pack, ct):
    k, in_dt = meta[0], meta[1]
    _, i_sel, _, _, u_slot, u_v = ep_pack
    t = i_sel.shape[0] // k
    d_in = _moe_row_gather_kernels()[1](
        ct, _ep_slot_2d(i_sel, u_slot, u_v, (t, k)), jnp.ones((t, k), jnp.float32), in_dt, skip_negative=True
    )
    return d_in, jax.tree_util.tree_map(_float0_zeros, ep_pack)


_kernel_ep_permute_and_pack.defvjp(
    lambda x, ep, m: (_kernel_ep_permute_and_pack(x, ep, m), ep), _kernel_ep_permute_and_pack_bwd
)


def ep_permute_and_pack(
    inputs, gate_logits, ep_size, local_expert_size, cap_per_peer, num_experts_per_tok, num_experts, dtype, **kw
):
    """Route local tokens and pack directly into ``[ep_size * cap_per_peer, H]`` for ``jax.lax.all_to_all``."""
    t, k = int(inputs.shape[0]) * int(inputs.shape[1]), int(num_experts_per_tok)
    ep, les, cap = int(ep_size), int(local_expert_size), int(cap_per_peer)
    inputs_2d = jnp.reshape(inputs, (t, inputs.shape[2]))
    weights, selected = get_experts_location(
        gate_logits, None, kw.get("select_hook"), kw.get("refine_weights_hook"), num_experts_per_tok=k
    )
    if (rih := kw.get("refine_inputs_hook")) is not None:
        inputs_2d = rih(inputs_2d, weights, inputs.shape)
    flat_sel, rgk = jnp.ravel(selected), kw.get("row_gather_kernel")
    s_sel, i_sel, group_size = _sort_routes(flat_sel, num_experts, rgk is not False)
    if i_sel is None:
        i_sel, group_size = _inverse_permutation(s_sel), jnp.bincount(flat_sel, length=num_experts)
    maybe_record_group_sizes(
        group_size, num_experts=num_experts, layer_idx=kw.get("layer_idx"), replica_id=kw.get("record_replica_id")
    )
    raw_2d = group_size.astype(jnp.int32).reshape(ep, les)
    raw_sz = jnp.sum(raw_2d, axis=1, dtype=jnp.int32)
    raw_ends = jnp.cumsum(raw_sz, dtype=jnp.int32)
    raw_off = raw_ends - raw_sz
    clip_cum = jnp.minimum(jnp.cumsum(raw_2d, axis=1, dtype=jnp.int32), jnp.int32(cap))
    clipped_gs = jnp.diff(clip_cum, axis=1, prepend=jnp.zeros((ep, 1), jnp.int32)).reshape(-1)
    slot_j = jnp.arange(cap, dtype=jnp.int32)[None, :]
    p_v = (slot_j < clip_cum[:, -1:]).reshape(-1)
    p_src = jnp.where(p_v.reshape(ep, cap), raw_off[:, None] + slot_j, jnp.int32(0)).reshape(-1)
    peer_of = jnp.cumsum(jnp.zeros((t * k,), jnp.int32).at[raw_ends[:-1]].add(1, mode="drop"), dtype=jnp.int32)
    pos_in = jnp.arange(t * k, dtype=jnp.int32) - raw_off[peer_of]
    u_v = pos_in < jnp.int32(cap)
    u_slot = jnp.where(u_v, peer_of * jnp.int32(cap) + pos_in, jnp.int32(0))
    ep_pack = (s_sel.astype(jnp.int32), i_sel.astype(jnp.int32), p_src, p_v, u_slot, u_v)
    if not is_inference_mode():
        ep_pack = tuple(checkpoint_name(a, "moe_route_meta") for a in ep_pack)
    if (sri := kw.get("scale_replicated_inputs")) is None:
        send_buf = _kernel_ep_permute_and_pack(
            inputs_2d, ep_pack, (k, jnp.dtype(inputs_2d.dtype), jnp.dtype(dtype), rgk)
        )
    else:
        rep_x = sri(jnp.repeat(inputs_2d, k, axis=0), jnp.ravel(weights))
        x_s = sort_activations(rep_x, ep_pack[0], True, inverse_indices=ep_pack[1]).astype(dtype)
        send_buf = _bijective_masked_gather(x_s, ep_pack[2:], False)
    return send_buf, weights, clipped_gs, ep_pack


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _kernel_ep_unpack_and_unpermute(recv_combine, weights, ep_pack, meta):
    _, i_sel, _, _, u_slot, u_v = ep_pack
    return _moe_row_gather_kernels()[1](
        recv_combine, _ep_slot_2d(i_sel, u_slot, u_v, weights.shape), weights, meta[0], skip_negative=True
    )


def _kernel_ep_unpack_and_unpermute_bwd(meta, res, d_out):
    recv, weights, ep_pack = res
    n_r, k = int(recv.shape[0]), int(weights.shape[1])
    d_r, d_w = scatter_or_gather_ep_rows(
        d_out, ep_pack, n_rows=n_r, k=k, dtype=recv.dtype, row_gather_kernel=meta[1], scale=weights, dot_with=recv
    )
    return d_r.astype(recv.dtype), d_w.astype(weights.dtype), jax.tree_util.tree_map(_float0_zeros, ep_pack)


_kernel_ep_unpack_and_unpermute.defvjp(
    lambda r, w, ep, m: (_kernel_ep_unpack_and_unpermute(r, w, ep, m), (r, w, ep)), _kernel_ep_unpack_and_unpermute_bwd
)


def ep_unpack_and_unpermute(
    recv_combine,
    weights,
    ep_pack,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    *,
    weight_modif_fn=None,
    row_gather_kernel=None,
) -> jax.Array:
    """Unpack ``[ep * cap_per_peer, H_out]`` combine slots and weighted-sum into ``[B, S, H_out]``."""
    kw = jnp.reshape(weights, (-1, num_experts_per_tok))
    kw = weight_modif_fn(kw) if weight_modif_fn is not None else kw
    return _kernel_ep_unpack_and_unpermute(recv_combine, kw, ep_pack, (jnp.dtype(dtype), row_gather_kernel)).reshape(
        batch_size, sequence_length, -1
    )


def chunk_group_sizes(
    group_starts: jax.Array,
    group_ends: jax.Array,
    chunk_offset: jax.Array,
    chunk_rows: int,
) -> jax.Array:
    """Per-expert row counts inside one contiguous chunk of a sorted buffer.

    For a buffer sorted by expert id with per-expert row ranges
    ``[group_starts[e], group_ends[e])``, returns how many of each expert's
    rows fall inside the chunk ``[chunk_offset, chunk_offset + chunk_rows)``.
    Rows past ``group_ends[-1]`` (buffer padding/slack) fall outside every
    group and are counted by none - exactly what grouped matmul needs so it
    never writes the tail. Used by the ep-carries-batch chunked FFN scan,
    where chunk boundaries cut through the ragged expert groups.

    Args:
        group_starts: Cumulative start row of each expert group,
            ``int[num_local_experts]``.
        group_ends: Cumulative end row of each expert group (exclusive),
            ``int[num_local_experts]``.
        chunk_offset: First row of the chunk (may be traced).
        chunk_rows: Static number of rows per chunk.

    Returns:
        ``int[num_local_experts]`` group sizes local to the chunk; they sum
        to the number of valid rows inside the chunk.
    """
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
    """Compute top-k experts and weights with optional overrides.

    If a custom `select_hook` is provided, it is used to compute the top-k selection
    from the provided logits. Otherwise, `jax.lax.top_k` is used on
    `gate_logits`. After selection, an optional `refine_weights_hook` can adjust the raw
    weights (e.g., apply softmax, temperature scaling, or masking).

    Args:
        gate_logits: Router logits used for expert selection, typically after any
            preprocessing. Shape: (tokens, num_experts).
        pre_bias_logits: Optional pre-bias logits that some custom `select_hook`
            might consume. Shape should align with `gate_logits` if used.
        select_hook: Optional function `(gate_logits, pre_bias_logits, k) -> (vals, idx)`
            to compute the top-k scores and indices.
        refine_weights_hook: Optional function to modify the selected weights after top-k.
        num_experts_per_tok: Number of experts to select per token (k).

    Returns:
        A tuple `(top_k_weights, top_k_indices)` where:
        - `top_k_weights`: Selected weights per token. Shape: (tokens, k).
        - `top_k_indices`: Expert indices per token. Shape: (tokens, k).
    """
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
    return_inverse: bool = False,
) -> tuple[Array, Array, Array, Array, Array] | tuple[Array, Array, Array, Array, Array, Array | None]:
    """Permute tokens by expert assignment for grouped matmul.

    This routine selects top-k experts per token, optionally refines the input or
    weights, and then repeats and sorts token representations so that tokens
    belonging to the same expert are contiguous. The output layout is suitable
    for ragged or grouped matrix multiplications used in expert FFNs.

    **Algorithm Overview:**

        1. **Expert Selection**: For each token, select top-k experts based on router logits
        2. **Token Replication**: Replicate each token k times (once per selected expert)
        3. **Sorting**: Sort all replicated tokens by their assigned expert ID
        4. **Group Computation**: Compute how many tokens are assigned to each expert

    This creates a layout where tokens for expert 0 are first, then expert 1, etc.,
    enabling efficient grouped/ragged matrix multiplication where each expert processes
    its assigned tokens as a contiguous batch.

    Args:
        inputs: Token representations. Shape: (batch, seq, hidden).
        gate_logits: Router logits for expert selection. Shape: (batch*seq, E)
            if flattened, or broadcastable to that shape.
        pre_bias_logits: Optional alternate logits for custom `select_hook`.
        use_custom_sort_vjp: Whether to use the custom VJP sorter for efficiency.
        roll_to_expert_id: Optional expert ID offset to rotate indices (e.g., when
            each shard processes a subset of experts in ring-of-experts setups).
            This is used in ring-of-experts mode where each device processes a
            contiguous subset of experts. The offset makes expert IDs local to each shard.
        num_experts_per_tok: Number of experts selected per token (k).
        num_experts: Total number of experts (E).
        dtype: Output dtype for the sorted inputs.
        layer_idx: Owning layer index, recorded with the router histogram when
            an expert-load recording scope is active. Purely observational.
        select_hook: Optional function for top-k selection; otherwise `lax.top_k`.
        refine_weights_hook: Optional function to modify selected weights.
        refine_inputs_hook: Optional function to refine or modify token representations based
            on the selected weights and original input shape.
        scale_replicated_inputs: Optional function to scale replicated tokens by selected weights.
        preselected_routing: Optional ``(weights, expert_indices)`` pair, each shaped
            ``(batch * seq, num_experts_per_tok)``. When provided, bypasses
            ``gate_logits``, ``pre_bias_logits``, ``select_hook`` and
            ``refine_weights_hook``; weights must already be refined. This allows
            full-block routing/capacity decisions to be reused by chunked dispatch
            without selecting or normalizing again. Input hooks still apply.
        record_replica_id: Optional index among shards holding identical router
            histograms. Only replica zero is recorded; distinct token shards must
            each use zero so genuine calls/chunks remain additive.
        row_gather_kernel: Gather the sorted token copies with the ejkernel Pallas TPU row-gather kernels
            (:func:`kernel_repeat_sort_activations`; first-order reverse mode only). Applies with
            ``use_custom_sort_vjp`` and no ``scale_replicated_inputs`` on shapes the kernels run (see
            :func:`row_gather_dispatch_unsupported_reason`). ``True`` warns once where it does not apply, ``None``
            keeps the default gather there silently, and ``False`` always keeps it.

    Returns:
        A 5-tuple `(sorted_inputs, sorted_selected_experts, weights, group_size, sorted_experts)`
        where:
        - `sorted_inputs`: Tokens repeated k times and sorted by selected expert.
          Shape: (tokens*k, hidden).
        - `sorted_selected_experts`: Sorting indices (permutation of range(tokens*k)).
          Shape: (tokens*k,).
        - `weights`: Selected expert weights per repeated token. Shape: (tokens*k,).
        - `group_size`: Number of tokens per expert. Shape: (E,).
        - `sorted_experts`: Expert id per sorted row. Shape: (tokens*k,).

    Example:
        >>> # 2 tokens, 2 experts per token, 4 total experts
        >>> inputs = jnp.ones((1, 2, 128))  # (batch, seq, hidden)
        >>> gate_logits = jnp.array([[0.9, 0.1, 0.8, 0.2],  # token 0 -> experts 0, 2
        ...                           [0.3, 0.7, 0.4, 0.6]]) # token 1 -> experts 1, 3
        >>>
        >>> sorted_inputs, indices, weights, sizes, expert_ids = permute(
        ...     inputs, gate_logits, num_experts_per_tok=2, num_experts=4, dtype=jnp.bfloat16
        ... )
        >>>
        >>> # sorted_inputs: tokens grouped as [tok0_exp0, tok1_exp1, tok0_exp2, tok1_exp3]
        >>> # sizes: [1, 1, 1, 1] - one token per expert
        >>> # expert_ids: [0, 1, 2, 3] - expert ID for each sorted token

    Note:
        The router histogram is offered to the expert-load recorder for
        calibration. That is a no-op -- a single ``is None`` check, nothing
        traced -- unless an ``easydel.layers.moe.record_expert_load`` scope is
        open.
    """
    # reshape inputs (batch, sequence, emb) to (batch * sequence, emb)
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

    sorted_selected_experts, inverse_selected_experts, group_size = _sort_routes(
        flatten_selected_experts, num_experts, row_gather_kernel is None or row_gather_kernel
    )
    use_kernel = False
    if row_gather_kernel is None or row_gather_kernel:
        blockers = []
        if scale_replicated_inputs is not None:
            blockers.append("a scale_replicated_inputs hook")
        if not use_custom_sort_vjp:
            blockers.append("use_custom_sort_vjp=False")
        reason = row_gather_dispatch_unsupported_reason(inputs_2d, num_experts_per_tok)
        if reason is not None:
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
            inverse_indices=inverse_selected_experts,
            use_xla_gather=(
                row_gather_kernel is None
                and _prefer_xla_row_gather(inputs_2d.shape[0], inputs_2d.shape[1], inputs_2d.dtype)
            ),
        ).astype(dtype)
    elif scale_replicated_inputs is None and use_custom_sort_vjp:
        # Gather the sorted copies straight from the token rows: no [tokens*k, H] repeat buffer.
        sorted_inputs = repeat_sort_activations(
            inputs_2d, sorted_selected_experts, num_experts_per_tok, inverse_indices=inverse_selected_experts
        ).astype(dtype)
    else:
        replicated_inputs_2d = jnp.repeat(inputs_2d, num_experts_per_tok, axis=0)

        # Input-scaling MoE (e.g. Llama4): scale each replicated row by its flattened (tokens, k) routing weight.
        if scale_replicated_inputs is not None:
            flattened_weights = jnp.ravel(weights)  # (tokens*k,)
            replicated_inputs_2d = scale_replicated_inputs(replicated_inputs_2d, flattened_weights)

        sorted_inputs = sort_activations(
            replicated_inputs_2d, sorted_selected_experts, use_custom_sort_vjp, inverse_indices=inverse_selected_experts
        ).astype(dtype)
    if group_size is None:
        group_size = jnp.bincount(flatten_selected_experts, length=num_experts)
    maybe_record_group_sizes(
        group_size,
        num_experts=num_experts,
        roll_to_expert_id=roll_to_expert_id,
        layer_idx=layer_idx,
        replica_id=record_replica_id,
    )

    expert_indices = jnp.arange(num_experts)
    sorted_experts = jnp.repeat(
        expert_indices,
        repeats=group_size,
        total_repeat_length=flatten_selected_experts.shape[0],
    )
    if return_inverse:
        return sorted_inputs, sorted_selected_experts, weights, group_size, sorted_experts, inverse_selected_experts
    return (
        sorted_inputs,
        sorted_selected_experts,
        weights,
        group_size,
        sorted_experts,
    )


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
    inverse_selected_experts: jax.Array | None = None,
):
    """Invert expert permutation and combine expert outputs per token.

    This function undoes the expert-grouped permutation applied by `permute`,
    sums across the per-expert dimension using the provided weights, and restores
    the original `(batch, seq, hidden)` layout.

    **Algorithm Overview:**

        1. **Unsort**: Apply inverse permutation to restore original token order
        2. **Reshape**: Reshape from (tokens*k, hidden) to (tokens, k, hidden)
        3. **Weighted Sum**: Combine k expert outputs per token using weights
        4. **Restore Shape**: Reshape from (tokens, hidden) to (batch, seq, hidden)

    The weighted combination computes: output[i] = sum_j(weights[i,j] * expert_outputs[i,j])
    where j ranges over the k selected experts for token i.

    Args:
        intermediate: Outputs computed in expert-grouped order. Shape:
            (tokens*k, out_dim).
        sorted_selected_experts: Indices used to sort tokens during `permute`.
            Shape: (tokens*k,).
        weights: Expert weights per token before unpermutation. Shape:
            (tokens*k,) or reshaped to (tokens, k).
        batch_size: Original batch size.
        sequence_length: Original sequence length.
        use_custom_sort_vjp: Whether to use the custom VJP sorter for efficiency.
        weight_modif_fn: Optional function to post-process weights prior to
            combining (e.g., re-normalization).
        num_experts_per_tok: Number of experts per token (k).
        dtype: Output dtype after combining.
        row_gather_kernel: Unsort and combine in one ejkernel Pallas TPU gather-sum
            (:func:`kernel_unsort_combine`; fp32 accumulation, first-order reverse mode only) instead of a sorted
            copy plus an einsum. Applies with ``use_custom_sort_vjp`` on shapes the kernels run (see
            :func:`row_gather_combine_unsupported_reason`). ``True`` warns once where it does not apply, ``None``
            keeps the default combine there silently, and ``False`` always keeps it.

    Returns:
        Output tensor with original layout. Shape: (batch_size, sequence_length, out_dim).

    Example:
        >>> # Following the permute example
        >>> # intermediate outputs from experts (4 tokens, 128 dim)
        >>> intermediate = expert_outputs  # Shape: (4, 128)
        >>> sorted_indices = jnp.array([0, 1, 2, 3])  # From permute
        >>> weights = jnp.array([0.6, 0.4, 0.7, 0.3])  # Expert weights
        >>>
        >>> output = unpermute(
        ...     intermediate,
        ...     sorted_indices,
        ...     weights,
        ...     batch_size=1,
        ...     sequence_length=2,
        ...     num_experts_per_tok=2,
        ...     dtype=jnp.bfloat16
        ... )
        >>>
        >>> # output.shape = (1, 2, 128)
        >>> # output[0,0] = 0.6*expert0_out + 0.7*expert2_out  # token 0's combined output
        >>> # output[0,1] = 0.4*expert1_out + 0.3*expert3_out  # token 1's combined output
    """

    if row_gather_kernel is None or row_gather_kernel:
        kernel_weights = jnp.reshape(weights, (-1, num_experts_per_tok))
        if weight_modif_fn is not None:
            kernel_weights = weight_modif_fn(kernel_weights)
        blockers = [] if use_custom_sort_vjp else ["use_custom_sort_vjp=False"]
        reason = row_gather_combine_unsupported_reason(intermediate, kernel_weights, dtype)
        if reason is not None:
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
                inverse_indices=inverse_selected_experts,
            )
            return output.reshape(batch_size, sequence_length, -1)
        if row_gather_kernel:
            logger.warn_once(f"moe_row_gather_kernel: combine uses the XLA path here ({'; '.join(blockers)}).")

    inv_indices = (
        inverse_selected_experts.astype(jnp.int32)
        if inverse_selected_experts is not None
        else _inverse_permutation(sorted_selected_experts)
    )
    unsort_intermediate = sort_activations(
        intermediate,
        inv_indices,
        use_custom_sort_vjp,
        inverse_indices=sorted_selected_experts,
    )
    reshaped_weights = jnp.reshape(weights, (-1, num_experts_per_tok))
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
    return_inverse: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]
):
    """Reorder tokens on a single shard so tokens for the same local expert are contiguous.

    Used after an expert-parallel all-to-all has delivered tokens to the
    shard that owns their target expert. Computes the local expert id per
    token (either from ``global_sorted_experts`` when ``is_offset=True`` or
    by reproducing the group order from ``global_group_sizes`` otherwise)
    and argsorts so the per-expert groups are contiguous for the subsequent
    grouped matmul.

    Args:
        inputs: Local token representations. Shape: (tokens_local, hidden_dim).
        global_group_sizes: Number of tokens per expert across all shards.
            Shape: (num_batch_shards, num_experts) or (1, num_experts).
        local_expert_size: Number of experts handled by this shard.
        shard_index: Index of the current expert-parallel shard.
        is_offset: If True, uses global_sorted_experts to determine expert assignments.
            If False, generates expert indices based on token counts.
        global_sorted_experts: Optional pre-computed expert assignments for each token.
            Required when is_offset=True. Shape: (tokens_local,).
        use_custom_sort_vjp: Whether to use custom VJP for sorting operations.
        use_valid_prefix_kernel: When ``True`` (with ``use_custom_sort_vjp=True``), permute only the active
            ``[0, sum(local_group_size))`` prefix with :func:`sort_activations_valid_prefix` (skipping HBM
            traffic on inactive receive-buffer tail rows).

    Returns:
        A tuple containing:
            - sorted_inputs: Tokens sorted by expert assignment. Shape: (tokens_local, hidden_dim).
            - sorted_indices: Indices used for sorting, needed for unpermutation.
            - local_group_size: Number of tokens per local expert. Shape: (local_expert_size,).
            - sorted_experts_ids: Expert IDs after sorting. Shape: (tokens_local,).

    """
    all_shard_local_sizes = jax.lax.dynamic_slice_in_dim(
        global_group_sizes, shard_index * local_expert_size, local_expert_size, axis=1
    )
    local_sizes = all_shard_local_sizes.reshape(-1)
    local_group_size = jnp.sum(all_shard_local_sizes, axis=0)

    if is_offset:
        divided = jnp.floor_divide(global_sorted_experts, local_expert_size)
        expert_indices = jnp.where(
            divided == shard_index,
            jnp.mod(global_sorted_experts, local_expert_size),
            local_expert_size,
        )
    else:
        # Build the repeated local-expert run ids without ``jnp.repeat``'s 1-D
        # gather_fusion (~67 ms/step at N=131072 on TPU v5p): scatter +1 at each
        # run boundary, cumsum to get the run index, and take ``run_idx % E``.
        run_ends = jnp.cumsum(local_sizes, dtype=jnp.int32)
        valid_rows = run_ends[-1] if run_ends.shape[0] > 0 else jnp.asarray(0, dtype=jnp.int32)
        markers = jnp.zeros((inputs.shape[0],), dtype=jnp.int32).at[run_ends[:-1]].add(1, mode="drop")
        run_idx = jnp.cumsum(markers, dtype=jnp.int32)
        expert_indices = jnp.where(
            jnp.arange(inputs.shape[0], dtype=jnp.int32) < valid_rows,
            jnp.mod(run_idx, local_expert_size),
            jnp.asarray(local_expert_size, dtype=jnp.int32),
        )

    sorted_indices, inv_indices, _ = _sort_routes(expert_indices, local_expert_size)
    if use_valid_prefix_kernel and use_custom_sort_vjp and not is_offset:
        sorted_inputs = sort_activations_valid_prefix(inputs, sorted_indices, valid_rows, inverse_indices=inv_indices)
    else:
        sorted_inputs = sort_activations(inputs, sorted_indices, use_custom_sort_vjp, inverse_indices=inv_indices)
    sorted_experts_ids = expert_indices[sorted_indices]
    if return_inverse:
        return sorted_inputs, sorted_indices, local_group_size, sorted_experts_ids, inv_indices
    return sorted_inputs, sorted_indices, local_group_size, sorted_experts_ids


class MoeRoutingStrategy(enum.Enum):
    """Defines the available strategies for routing tokens to experts in an MoE layer.

    Each strategy determines how tokens are assigned to experts and how expert weights
    are computed. When using fused MoE, hooks are automatically configured based on
    the routing strategy to ensure correct behavior.

    **Attributes:**

        TOP_K: Standard top-k routing with weight normalization (softmax).
            - Each token is routed to the k experts with the highest router logits.
            - Expert weights are normalized by their sum (softmax normalization).
            - Default hook: `select_hook` normalizes weights so they sum to 1.0.
            - Use case: Most common approach, works well for balanced expert utilization.

        TOP_K_NDIV: Top-k routing WITHOUT weight normalization.
            - Each token is routed to the k experts with the highest router logits.
            - Expert weights are NOT normalized (raw logit values used as weights).
            - Default hook: `select_hook` passes weights through unchanged.
            - Use case: When you want to use raw logits directly for expert combination.

        SWITCH: Switch Transformer-style routing (token -> 1 expert only).
            - Each token is routed to ONLY the single top-1 expert.
            - Expert weight is enforced as exactly 1.0 (hard assignment).
            - Default hook: `select_hook` sets weights to 1.0 (hard gating).
            - Use case: Sparse, efficient routing with reduced computational cost.

        EMPTY_CHOICE: Expert Choice routing (expert -> k tokens).
            - INVERTED routing: each expert selects its top-k tokens.
            - Better load balancing compared to top-k token routing.
            - Default hook: `select_hook` uses uniform weights (1/k per expert).
            - Use case: Scenarios requiring strict expert load balancing.

        HASH: Hash-based routing (token -> expert by token_id % num_experts).
            - Simple deterministic routing based on token IDs.
            - All experts receive equal number of tokens.
            - Default hook: `select_hook` uses uniform weights (1/k per expert).
            - Use case: Debugging, baseline comparisons, or fully deterministic execution.

    **Hook Auto-Configuration:**
        When using `MoeFusedHooks` with fused MoE execution, the `select_hook` is
        automatically configured based on the routing strategy if not explicitly set:

        - TOP_K: Normalize weights → sum to 1.0 (probability distribution)
        - TOP_K_NDIV: Passthrough → raw weights unchanged
        - SWITCH: Hard gating → weights = 1.0
        - EMPTY_CHOICE: Uniform → weights = 1/k
        - HASH: Uniform → weights = 1/k

        Custom hooks can override the defaults by setting them on `self.moe_hooks`
        before calling the MoE layer.
    """

    TOP_K = "top_k"
    TOP_K_NDIV = "top_k_ndiv"
    SWITCH = "switch"
    EMPTY_CHOICE = "expert_choice"
    HASH = "hash"


class MoeLoadBalancingStrategy(enum.Enum):
    """Defines the available strategies for calculating the load balancing loss.

    Attributes:
        STANDARD: A common load balancing loss based on the product of expert
            loads and mean router probabilities.
        SWITCH_TRANSFORMER: The load balancing loss used in the Switch
            Transformer paper.
        EMPTY_CHOICE: A load balancing loss variant suitable for Expert Choice
            routing, often based on the variance of expert loads.
        NONE: No load balancing loss is applied.
    """

    STANDARD = "standard"
    SWITCH_TRANSFORMER = "switch_transformer"
    EMPTY_CHOICE = "expert_choice"
    NONE = "none"


@dataclass
class MoeMetrics:
    """A container for storing metrics and auxiliary losses from an MoE layer.

    Attributes:
        expert_loads: An array representing the number of tokens routed to each
            expert. Shape: (num_experts,).
        router_probs: The probabilities output by the router for each token and
            expert. Shape: (num_tokens, num_experts).
        selected_experts: The indices of the experts selected for each token.
            Shape: (num_tokens, num_experts_per_tok).
        selected_weights: The weights assigned to the selected experts for each
            token. Shape: (num_tokens, num_experts_per_tok).
        load_balancing_loss: The calculated auxiliary loss to encourage balanced
            load across experts.
        router_z_loss: The calculated auxiliary loss to encourage small router
            logits, promoting stability.
        expert_utilization: The fraction of experts that were utilized (i.e.,
            received at least one token).
        routing_entropy: The entropy of the router probabilities, measuring routing
            confidence.
    """

    expert_loads: Float[Array, "num_experts"]  # noqa
    router_probs: Float[Array, "batch_seq num_experts"]
    selected_experts: Int[Array, "batch_seq num_experts_per_tok"]
    selected_weights: Float[Array, "batch_seq num_experts_per_tok"]
    load_balancing_loss: float | None = None
    router_z_loss: float | None = None
    expert_utilization: float | None = None
    routing_entropy: float | None = None


def _coerce_axis_manager(manager: object | None) -> RuntimeShardingResolver | object:
    """Coerce arbitrary input into a runtime sharding resolver-like object.

    Accepts a :class:`RuntimeShardingResolver`, an EFormer-style legacy axis
    manager (must expose both ``paxis`` and ``resolve``), or anything else that
    :func:`coerce_runtime_sharding_resolver` knows how to convert.

    Args:
        manager: Object to coerce. ``None`` produces the default resolver.

    Returns:
        A :class:`RuntimeShardingResolver` or a legacy axis manager that is
        guaranteed to expose ``paxis`` and ``resolve``.
    """
    if isinstance(manager, RuntimeShardingResolver):
        return manager
    if manager is None:
        return coerce_runtime_sharding_resolver(None)
    if hasattr(manager, "paxis") and hasattr(manager, "resolve"):
        return manager
    return coerce_runtime_sharding_resolver(manager)


def resolve_eformer_axis(axis: str | list[str], manager: object | None):
    """Resolve logical axis name(s) (TP/EP/DP/FSDP/SP) to physical mesh axis names.

    Symbolic axis names like ``"tp"`` / ``"ep"`` are mapped onto their
    actual mesh-axis names via the supplied EFormer runtime sharding
    resolver (or compatible legacy axis manager). Different deployments
    can map the same logical axis onto different mesh axes, so this
    indirection is needed wherever the MoE pipeline talks about a
    parallelism axis by its EFormer name.

    Args:
        axis: A single axis name or list of axis names to resolve. Common values:
            - "tp": Tensor parallel axis
            - "ep": Expert parallel axis
            - "dp": Data parallel axis
            - "fsdp": Fully sharded data parallel axis
            - "sp": Sequence parallel axis
        manager: Runtime sharding resolver or legacy axis manager providing
            logical-axis resolution.

    Returns:
        If input was a string, returns a single resolved axis name (str).
        If input was a list/tuple, returns a list of resolved axis names preserving order.

    Example:
        >>> # Single axis
        >>> resolved = resolve_eformer_axis("tp", partition_manager)
        >>> # resolved might be "tensor" or "model" depending on config
        >>>
        >>> # Multiple axes
        >>> resolved = resolve_eformer_axis(["tp", "ep"], partition_manager)
        >>> # resolved might be ["tensor", "expert"]
    """
    manager = _coerce_axis_manager(manager)
    was_list = isinstance(axis, list | tuple)
    if not was_list:
        axis = [axis]
    out = manager.paxis.resolve_axis(axes=axis, mode=MODE_TRAIN)
    if not was_list:
        return out[0]
    return out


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
    """Build the :class:`PartitionSpec` for an MoE expert weight or bias tensor.

    Supports both standard expert parallelism (experts laid out along the EP
    axis, tensor dim along TP) and "expert tensor" mode (experts spread
    across TP). Two weight orientations are supported:

    * Column-wise (wi/wu kernels) - partitions the intermediate (output) dim.
    * Row-wise (wd kernel) - partitions the intermediate (input) dim.

    Args:
        runtime_sharding_resolver: Runtime sharding resolver providing semantic
            axis resolution. Legacy axis managers that expose ``paxis`` and
            ``resolve`` are still accepted at this internal boundary.
        direction: Weight matrix orientation determining which dimension is sharded:
            - "column": For gate (wi) and up (wu) projections. Shape [E, H, M] with
              TP sharding on M (intermediate) dimension.
            - "row": For down (wd) projection. Shape [E, M, H] with TP sharding
              on M (intermediate) dimension.
        tensors_are_expert: Sharding mode selector:
            - True: Expert tensor mode - all experts sharded across TP axis.
              Returns [tp, None, None] for weights ([tp, fsdp, None] with
              ``fsdp_shards_experts`` and an fsdp axis that is not ep-bound),
              [tp, None] for bias.
            - False: Standard mode - experts on EP axis, features on TP axis.
              Returns [expert, None, tp] or [expert, tp, None] based on direction.
        is_bias: Whether generating spec for bias (2D) vs weight (3D) tensor.
            Bias tensors have shape [E, dim] instead of [E, dim1, dim2].
        fsdp_is_ep_bound: If True and module_view=True, includes FSDP axis in
            expert sharding. Allows FSDP and EP to jointly shard experts.
        sp_is_ep_bound: If True and module_view=True, includes SP axis in
            expert sharding. Allows SP and EP to jointly shard experts.
        module_view: If True, combines EP with FSDP and/or SP axes for joint
            sharding. Creates a tuple axis like (ep, sp, fsdp) for the expert
            dimension. If False, only uses EP axis for expert dimension.
        fsdp_shards_experts: If True (and fsdp is not ep-bound), append the
            FSDP axis to the expert-dimension placement so specs match
            expert weights that are FSDP-sharded at rest
            (``moe_fsdp_shard_expert_weights``). In expert tensor mode the
            FSDP axis shards the second (feature) dimension of weights
            instead; biases stay FSDP-replicated.

    Returns:
        PartitionSpec appropriate for the tensor configuration. Examples:
            - Standard column weight: PartitionSpec(expert, None, tp)
            - Standard row weight: PartitionSpec(expert, tp, None)
            - Standard bias: PartitionSpec(expert, tp)
            - Expert tensor weight: PartitionSpec(tp, None, None)
            - Expert tensor bias: PartitionSpec(tp, None)

    Raises:
        ValueError: If direction is not "row" or "column".

    Example:
        >>> from spectrax import PartitionManager
        >>> pm = PartitionManager(mesh, ...)
        >>>
        >>> # Get spec for gate projection kernel [E, H, M]
        >>> wi_spec = get_moe_partition_spec(pm, "column", False)
        >>> # wi_spec = PartitionSpec("expert", None, "tensor")
        >>>
        >>> # Get spec for down projection kernel [E, M, H]
        >>> wd_spec = get_moe_partition_spec(pm, "row", False)
        >>> # wd_spec = PartitionSpec("expert", "tensor", None)
        >>>
        >>> # Expert tensor mode (all experts on TP)
        >>> wi_spec_et = get_moe_partition_spec(pm, "column", True)
        >>> # wi_spec_et = PartitionSpec("tensor", None, None)
    """
    if direction not in ("row", "column"):
        raise ValueError(f"direction must be 'row' or 'column', got '{direction}'")

    axis_manager = _coerce_axis_manager(runtime_sharding_resolver)
    expert_axis_name = resolve_eformer_axis(EP, axis_manager)
    fsdp_axis_name = resolve_eformer_axis(FSDP, axis_manager)
    sp_axis_name = resolve_eformer_axis(SP, axis_manager)
    tensor_axis_name = resolve_eformer_axis(TP, axis_manager)
    expert_place = (expert_axis_name,)
    if module_view:
        if sp_is_ep_bound:
            expert_place += (sp_axis_name,)
        if fsdp_is_ep_bound:
            expert_place += (fsdp_axis_name,)
    if fsdp_shards_experts and not fsdp_is_ep_bound and fsdp_axis_name not in expert_place:
        expert_place += (fsdp_axis_name,)
    if len(expert_place) == 1:
        expert_place = expert_place[0]
    if tensors_are_expert:
        # Expert tensor mode: all experts sharded across TP axis. FSDP-sharded expert weights split the second
        # (feature) dimension, matching ``_moe_parameter_layout``; biases stay fsdp-replicated.
        if is_bias:
            return jax.sharding.PartitionSpec(tensor_axis_name, None)
        if fsdp_shards_experts and not fsdp_is_ep_bound:
            return jax.sharding.PartitionSpec(tensor_axis_name, fsdp_axis_name, None)
        return jax.sharding.PartitionSpec(tensor_axis_name, None, None)
    else:
        # Standard mode: experts on EP, features on TP
        if is_bias:
            return jax.sharding.PartitionSpec(expert_place, tensor_axis_name)
        else:
            if direction == "column":
                # Column-wise: [expert, None, tp] for wi/wu
                return jax.sharding.PartitionSpec(expert_place, None, tensor_axis_name)
            else:  # direction == "row"
                # Row-wise: [expert, tp, None] for wd
                return jax.sharding.PartitionSpec(expert_place, tensor_axis_name, None)
