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
    """Invert a permutation of ``range(N)``.

    On GPU, a direct scatter ``inv[p[i]] = i`` lowers to a single O(N) non-atomic
    kernel instead of a multi-pass CUB radix ``argsort``. On TPU (and other
    backends), ``jnp.argsort`` remains cheaper than a 1-D VPU index scatter.
    """
    if jax.default_backend() in ("gpu", "cuda"):
        n = sort_indices.shape[0]
        return (
            jnp.zeros((n,), dtype=sort_indices.dtype)
            .at[sort_indices]
            .set(
                jnp.arange(n, dtype=sort_indices.dtype),
                unique_indices=True,
            )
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
    """The registered ``moe_row_scatter`` operation (Blackwell SM100 CuTe DSL / XLA)."""
    from easydel.operations import resolve_operation

    return resolve_operation("moe_row_scatter")


def _can_use_row_scatter(
    x: jax.Array,
    k: int,
    num_out_rows: int,
    out_dtype: jnp.dtype,
    *,
    scale: jax.Array | None = None,
    dot_with: jax.Array | None = None,
    skip_negative: bool = False,
    valid_out_mask: jax.Array | None = None,
) -> bool:
    """Return whether Blackwell SM100 ``moe_row_scatter`` can accelerate this dispatch/combine-bwd call."""
    if jax.default_backend() not in ("gpu", "cuda"):
        return False
    from ejkernel.modules import row_scatter_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    dst_spec = jax.ShapeDtypeStruct((int(x.shape[0]), int(k)), jnp.int32)
    return (
        row_scatter_unsupported_reason(
            x,
            dst_spec,
            int(num_out_rows),
            scale,
            dot_with,
            out_dtype,
            skip_negative=skip_negative,
            valid_out_mask=valid_out_mask,
        )
        is None
    )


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


def _is_batch_tracer(arr: jax.Array) -> bool:
    """Return whether ``arr`` is a ``jax.vmap`` ``BatchTracer``."""
    batch_tracer_cls = getattr(getattr(jax, "interpreters", None), "batching", None)
    batch_tracer_cls = getattr(batch_tracer_cls, "BatchTracer", None)
    return batch_tracer_cls is not None and isinstance(arr, batch_tracer_cls)


def _in_shard_map_context() -> bool:
    """Return whether execution is currently traced inside ``jax.shard_map``."""
    try:
        mesh = jax.sharding.get_abstract_mesh()
        return bool(mesh is not None and not mesh.empty and len(mesh.manual_axes) > 0)
    except Exception:
        return False


def _is_multi_device_sharded(arr: jax.Array) -> bool:
    """Return whether ``arr`` is sharded across multiple devices."""
    sharding = getattr(arr, "sharding", None)
    if sharding is None:
        aval = getattr(arr, "aval", None)
        sharding = getattr(aval, "sharding", None)
    if sharding is None:
        return False
    mesh = getattr(sharding, "mesh", None)
    if mesh is not None:
        try:
            mesh_size = int(getattr(mesh, "size", 0))
            if mesh_size > 1:
                return True
            if mesh_size == 1:
                return False
        except Exception:
            pass
    for attr_name in ("device_set", "devices"):
        try:
            attr = getattr(sharding, attr_name, None)
            if attr is None:
                continue
            devices = attr() if callable(attr) else attr
        except Exception:
            continue
        if devices is not None and len(devices) > 1:
            return True
    return False


def _try_gpu_moe_route_sort(
    sort_keys: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Run registered ``moe_route_sort`` on NVIDIA GPU when eligible, else return ``None``."""
    if jax.default_backend() not in ("gpu", "cuda"):
        return None
    if check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        return None
    if _is_batch_tracer(sort_keys):
        return None
    if not _in_shard_map_context() and _is_multi_device_sharded(sort_keys):
        return None
    from ejkernel.modules import moe_route_sort_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

    if moe_route_sort_unsupported_reason(sort_keys, num_experts) is not None:
        return None
    from easydel.operations import resolve_operation

    return resolve_operation("moe_route_sort")(sort_keys, num_experts)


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


@jax.custom_vjp
def _kernel_sort_full(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array,
) -> jax.Array:
    """Full-buffer permutation ``inputs[sort_indices]`` via ``moe_row_gather`` without prefix clamping."""
    gather, _ = _moe_row_gather_kernels()
    return gather(inputs, sort_indices)[0]


def _kernel_sort_full_fwd(inputs, sort_indices, inverse_indices):
    out = _kernel_sort_full(inputs, sort_indices, inverse_indices)
    return out, (sort_indices, inverse_indices)


def _kernel_sort_full_bwd(residuals, ct):
    sort_indices, inverse_indices = residuals
    gather, _ = _moe_row_gather_kernels()
    d_inputs = gather(ct, inverse_indices)[0]
    return (
        d_inputs,
        _float0_zeros(sort_indices),
        _float0_zeros(inverse_indices),
    )


_kernel_sort_full.defvjp(_kernel_sort_full_fwd, _kernel_sort_full_bwd)


def sort_activations_kernel(
    inputs: jax.Array,
    sort_indices: jax.Array,
    inverse_indices: jax.Array | None = None,
    *,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Full-buffer ``inputs[sort_indices]`` via ``moe_row_gather`` when eligible, else :func:`sort_activations`.

    Unlike :func:`sort_activations_valid_prefix`, this never clamps source row
    indices to ``valid_rows``, making it safe when valid rows are scattered
    across non-contiguous per-peer slots (such as after fixed-shape
    ``jax.lax.all_to_all`` EP dispatch).
    """
    sort_i32 = sort_indices.astype(jnp.int32)
    inv_i32 = inverse_indices.astype(jnp.int32) if inverse_indices is not None else _inverse_permutation(sort_i32)
    if (
        (row_gather_kernel is None or row_gather_kernel)
        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        and inputs.ndim == 2
    ):
        from ejkernel.modules import row_gather_unsupported_reason  # pyright: ignore[reportMissingTypeStubs]

        if row_gather_unsupported_reason(inputs, sort_i32) is None:
            return _kernel_sort_full(inputs, sort_i32, inv_i32)
    return sort_activations(inputs, sort_i32, use_custom_vjp=True, inverse_indices=inv_i32)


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

    On GPU, the TileLang ``moe_row_gather`` kernel has no pack pass and fuses
    scale + row dot in one 128-bit pass, so it is always preferred over XLA.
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
    if not use_xla_gather:
        tokens = int(inputs.shape[0])
        num_out_rows = int(inverse_indices.shape[0])
        if _can_use_row_scatter(inputs, repeats, num_out_rows, inputs.dtype):
            scatter = _moe_row_scatter_kernel()
            return scatter(inputs, inverse_indices.reshape(tokens, repeats), num_out_rows)[0]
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
    """:func:`repeat_sort_activations` through the ejkernel row-gather kernels (Pallas TPU / TileLang GPU).

    Forward: ``out[i] = inputs[sort_indices[i] // repeats]`` via ``moe_row_gather`` or XLA ``jnp.take`` when
    ``use_xla_gather=True``, bit-identical to the gather. Backward: ``d_inputs[t] = sum_j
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
    """``out[key[i]] = values[i]`` for a permutation ``key`` of ``range(values.shape[0])``.

    Element ``i`` lands at the rank of ``key[i]`` among the keys, which is ``key[i]`` itself. No value is computed, so
    the result is bit-identical to a gather by the inverse permutation. On TPU a single key-value sort avoids slow 1-D
    VPU gathers (0.05 s vs 1.32 s in a 45-layer GLM-5.3-Flash 131K step on TPU v5p); on GPU a direct non-atomic scatter
    is a single O(N) kernel without multi-pass CUB radix sorting.
    """
    if jax.default_backend() in ("gpu", "cuda"):
        return jnp.zeros_like(values).at[key.astype(jnp.int32)].set(values, unique_indices=True)
    return jax.lax.sort((key.astype(jnp.int32), values), num_keys=1)[1]


def _kernel_unsort_combine_bwd(out_dtype, use_xla_gather, residuals, d_out):
    del out_dtype
    intermediate, weights, sort_indices, inverse_indices = residuals
    k = int(weights.shape[1])
    if not use_xla_gather and _can_use_row_scatter(
        d_out,
        k,
        int(intermediate.shape[0]),
        intermediate.dtype,
        scale=weights,
        dot_with=intermediate,
    ):
        scatter = _moe_row_scatter_kernel()
        d_intermediate, d_weights_f32 = scatter(
            d_out,
            inverse_indices.reshape(weights.shape),
            int(intermediate.shape[0]),
            scale=weights,
            dot_with=intermediate,
            out_dtype=intermediate.dtype,
        )
        return (
            d_intermediate.astype(intermediate.dtype),
            d_weights_f32.astype(weights.dtype),
            _float0_zeros(sort_indices),
            _float0_zeros(inverse_indices),
        )
    rows = jax.lax.div(sort_indices, jnp.asarray(k, dtype=sort_indices.dtype))
    is_gpu = jax.default_backend() in ("gpu", "cuda")
    # weights.reshape(-1)[sort_indices], since sort_indices[inverse_indices[i]] == i.
    if is_gpu:
        scale = weights.reshape(-1).astype(jnp.float32)[sort_indices]
    else:
        scale = _permute_by_key(inverse_indices, weights.reshape(-1).astype(jnp.float32))
    # Expert row i belongs to route sort_indices[i]: d_intermediate[i] = w[route] * d_out[token], and the weight's
    # gradient is the dot of that token's output cotangent with the (unscaled) expert row.
    if use_xla_gather:
        gathered_f32 = jnp.take(d_out, rows, axis=0).astype(jnp.float32)
        d_intermediate = (gathered_f32 * scale[:, None]).astype(intermediate.dtype)
        d_sorted = jnp.sum(gathered_f32 * intermediate.astype(jnp.float32), axis=-1)
    else:
        gather, _ = _moe_row_gather_kernels()
        d_intermediate, d_sorted = gather(d_out, rows, scale, intermediate)
    # d_sorted[inverse_indices], since inverse_indices[sort_indices[j]] == j.
    if is_gpu:
        d_weights = d_sorted[inverse_indices].reshape(weights.shape).astype(weights.dtype)
    else:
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
    inverse_indices: jax.Array | None = None,
) -> jax.Array:
    """The :func:`unpermute` unsort + weighted top-k sum through the ejkernel row-gather kernels (Pallas TPU / TileLang GPU).

    Forward: ``out[t] = sum_j weights[t, j] * intermediate[inverse[t * k + j]]`` (``moe_row_gather_sum``, fp32
    accumulation, one cast to ``out_dtype``) without materializing the unsorted ``[tokens * k, H]`` copy. Backward:
    one scaled row gather of the output cotangent with a fused row dot against ``intermediate``
    (``moe_row_gather`` or XLA ``jnp.take`` when ``use_xla_gather=True``), giving both input gradients. A
    ``jax.custom_vjp``: first-order reverse mode only.

    Args:
        intermediate: Expert outputs in expert-sorted order ``[tokens * k, H]``.
        sort_indices: The dispatch permutation (``permute``'s ``sorted_selected_experts``).
        weights: Combine weights ``[tokens, k]``.
        out_dtype: Output dtype.
        use_xla_gather: Use XLA ``jnp.take`` + fused multiply/dot for the backward gather while keeping Pallas
            ``moe_row_gather_sum`` for the forward combine (faster for narrow tables ``H <= 2560`` on TPU v5p).
        inverse_indices: Optional precomputed inverse permutation of ``sort_indices`` (e.g. from ``moe_route_sort``
            in :func:`permute`), avoiding a redundant ``_inverse_permutation`` scatter.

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
    raw_all_shards_group_sizes: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute send/receive offsets and sizes for a ragged expert-parallel all-to-all.

    Builds the four index vectors required by :func:`jax.lax.ragged_all_to_all`
    when expert-parallel ranks redistribute tokens that were assigned to
    experts owned by different shards. Handles the two layouts of
    ``all_shards_group_sizes`` (per-(batch_shard, expert) vs per-expert).

    When ``raw_all_shards_group_sizes`` is provided alongside a capacity-clipped
    ``all_shards_group_sizes`` (see :func:`clip_ep_group_sizes`) in the
    batch-sharded regime, sender-side source offsets on dispatch
    (``INPUT_OFFSET``) and receiver-side home offsets on combine
    (``OUTPUT_OFFSET``) are computed from the unclipped ``raw`` matrix so every
    transmitted row is read from and returned to its exact original sorted
    position while capacity-dropped tail rows remain zero and every write stays
    strictly within ``recv_rows``.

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
        raw_all_shards_group_sizes: Optional unclipped ``[ep, ep]`` traffic matrix
            when ``all_shards_group_sizes`` was capacity-clipped to a bounded
            receive buffer. ``None`` uses ``all_shards_group_sizes`` for all
            four vectors.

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
    raw_src = all_shards_group_sizes if raw_all_shards_group_sizes is None else raw_all_shards_group_sizes
    raw_matrix = raw_src if is_dispatch else jnp.transpose(raw_src)
    in_off_matrix = raw_matrix if (is_batch_sharded and is_dispatch) else matrix
    out_off_matrix = raw_matrix if (is_batch_sharded and not is_dispatch) else matrix
    in_off = transform(in_off_matrix, shard_id, _Transform.INPUT_OFFSET, is_batch_sharded)
    send = transform(matrix, shard_id, _Transform.SEND_SIZE, is_batch_sharded)
    out_off = transform(out_off_matrix, shard_id, _Transform.OUTPUT_OFFSET, is_batch_sharded)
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


@functools.partial(jax.custom_vjp, nondiff_argnums=(6,))
def _kernel_local_psum_unpermute(
    local_rows: jax.Array,
    weights: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    start: jax.Array,
    local_count: jax.Array,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Fused shard-local ``moe_row_gather_sum(..., skip_negative=True)`` with zero-copy VJP on GPU.

    Eliminates the full ``[tokens * k, H]`` ``placed`` buffer allocation and
    backward scatter-add in :func:`replicated_expert_psum_unpermute` by reading
    only this shard's ``[0, local_count)`` rows directly from ``local_rows``.
    """
    _, gather_sum = _moe_row_gather_kernels()
    inv_2d = inv_indices.reshape(weights.shape)
    end = start + local_count
    local_slots = jnp.where((inv_2d >= start) & (inv_2d < end), inv_2d - start, -1)
    return gather_sum(local_rows, local_slots, weights.astype(jnp.float32), out_dtype, skip_negative=True)


def _kernel_local_psum_unpermute_fwd(
    local_rows: jax.Array,
    weights: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    start: jax.Array,
    local_count: jax.Array,
    out_dtype: jnp.dtype,
):
    out = _kernel_local_psum_unpermute(
        local_rows,
        weights,
        sorted_selected_experts,
        inv_indices,
        start,
        local_count,
        out_dtype,
    )
    return out, (local_rows, weights, sorted_selected_experts, inv_indices, start, local_count)


def _kernel_local_psum_unpermute_bwd(out_dtype, residuals, d_out):
    del out_dtype
    local_rows, weights, sorted_selected_experts, inv_indices, start, local_count = residuals
    total = int(sorted_selected_experts.shape[0])
    k = int(weights.shape[1])
    local_idx = jnp.arange(total, dtype=jnp.int32)
    valid_local = local_idx < local_count
    global_idx = jnp.clip(start + local_idx, 0, total - 1)
    routes = sorted_selected_experts[global_idx]
    tok_rows = jax.lax.div(routes, jnp.asarray(k, dtype=jnp.int32))
    w_flat = weights.reshape(-1).astype(jnp.float32)
    scale = jnp.where(valid_local, w_flat[routes], jnp.float32(0.0))
    gather, _ = _moe_row_gather_kernels()
    d_local_rows, d_dot = gather(d_out, tok_rows, scale, local_rows, out_dtype=local_rows.dtype)
    d_local_rows = jnp.where(valid_local[:, None], d_local_rows, jnp.zeros_like(d_local_rows))
    end = start + local_count
    in_shard = (inv_indices >= start) & (inv_indices < end)
    local_pos = jnp.clip(inv_indices - start, 0, total - 1)
    d_weights = jnp.where(in_shard, d_dot[local_pos], jnp.float32(0.0)).reshape(weights.shape).astype(weights.dtype)
    return (
        d_local_rows.astype(local_rows.dtype),
        d_weights,
        _float0_zeros(sorted_selected_experts),
        _float0_zeros(inv_indices),
        _float0_zeros(start),
        _float0_zeros(local_count),
    )


_kernel_local_psum_unpermute.defvjp(_kernel_local_psum_unpermute_fwd, _kernel_local_psum_unpermute_bwd)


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
    """Inference combine for replicated-batch expert parallelism: local unpermute + one ``psum``.

    Same result as ``unpermute(replicated_expert_combine(local_rows, counts, ...), ...)`` without the
    ``[tokens * k, H]`` ragged all-to-all. With a replicated batch every shard holds the same globally
    sorted row order, and shard ``r`` owns the contiguous global rows ``[start_r, start_r + counts[r])``,
    which ``local_permute(is_offset=True)`` leaves at local rows ``[0, counts[r])`` in that order.
    ``unpermute`` is linear in its rows, so each shard places its rows at their global offset (zeros
    elsewhere, which also drops the TPU grouped-matmul garbage tail), combines them into an fp32
    ``[tokens, H]`` partial, and one ``psum`` over ``axis_name`` sums the disjoint partials. The
    payload is ``[tokens, H]`` fp32 instead of ``[tokens * k, H]`` rows.

    On NVIDIA GPU with ``row_gather_kernel`` enabled (``True`` or ``None``), the TileLang
    ``moe_row_gather_sum(..., skip_negative=True)`` path reads each shard's local rows directly
    without materializing the ``[tokens * k, H]`` ``placed`` copy or backward scatter-add.

    Differentiable as written: every shard's partial is a linear function of its own rows, so the
    ``psum`` transpose returns each shard exactly its rows' cotangents (input, router and expert-weight
    gradients match the ragged combine and a dense reference; see
    ``tests/layers/moe/test_expert_tensor_inference_combine.py``). The MoE block still uses it only
    under inference mode: measured on four TPU v5 chips, the ``[tokens, H]`` fp32 all-reduce is 5-8%
    slower than the ragged all-to-all of :func:`replicated_expert_combine` per train step at top-4,
    and only ~1.5% faster at top-6.

    Args:
        local_rows: Expert outputs in local sorted order ``[tokens * k, H]`` (static full length).
        counts: Rows owned by each expert shard ``[ep]`` (replicated).
        sorted_selected_experts: Global sort permutation from ``permute`` ``[tokens * k]``.
        weights: Top-k combine weights ``[tokens, k]`` or ``[tokens * k]``.
        axis_name: Expert mesh axis.
        batch_size: Local batch size.
        sequence_length: Local sequence length.
        num_experts_per_tok: ``k``.
        dtype: Output dtype.
        weight_modif_fn: Optional weight post-processing, as in :func:`unpermute`.
        row_gather_kernel: Forwarded to :func:`unpermute` (``moe_row_gather_kernel``); on TPU the fp32 partial
            combine is outside the Pallas kernels' bfloat16 contract, while on GPU TileLang supports fp32
            accumulation natively.

    Returns:
        Combined outputs ``[batch_size, sequence_length, H]`` in ``dtype``, identical on every shard.
    """
    total = int(sorted_selected_experts.shape[0])
    rank = jax.lax.axis_index(axis_name)
    start = jnp.sum(jnp.where(jnp.arange(counts.shape[0]) < rank, counts, 0)).astype(jnp.int32)
    local_count = counts[rank].astype(jnp.int32)
    if (
        jax.default_backend() in ("gpu", "cuda")
        and (row_gather_kernel is None or row_gather_kernel)
        and local_rows.ndim == 2
        and int(local_rows.shape[0]) == total
    ):
        kernel_weights = jnp.reshape(weights, (-1, num_experts_per_tok))
        if weight_modif_fn is not None:
            kernel_weights = weight_modif_fn(kernel_weights)
        if row_gather_combine_unsupported_reason(local_rows, kernel_weights, jnp.float32) is None:
            sort_i32 = sorted_selected_experts.astype(jnp.int32)
            inv_i32 = (
                inverse_selected_experts.astype(jnp.int32)
                if inverse_selected_experts is not None
                else _inverse_permutation(sort_i32)
            )
            partial_2d = _kernel_local_psum_unpermute(
                local_rows,
                kernel_weights,
                sort_i32,
                inv_i32,
                start,
                local_count,
                jnp.dtype(jnp.float32),
            )
            partial = partial_2d.reshape(batch_size, sequence_length, -1)
            return jax.lax.psum(partial, axis_name).astype(dtype)
    index = jnp.arange(total, dtype=jnp.int32) - start
    valid = (index >= 0) & (index < local_count)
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


def clip_ep_group_sizes(
    global_group_sizes: jax.Array,
    ep_size: int,
    local_expert_size: int,
    recv_rows: int,
) -> jax.Array:
    """Clip per-shard expert counts so every EP shard receives at most ``recv_rows`` rows.

    Operates in the exact arrival order of the batch-sharded dispatch
    ``ragged_all_to_all`` on each destination shard ``dst``:
    ``(src=0, local_e=0..L-1), (src=1, local_e=0..L-1), ...``. When every
    destination shard's total incoming rows fit within ``recv_rows`` (the
    standard case for balanced routing with ``capacity_factor >= 1.5``), the
    output is bit-identical to ``global_group_sizes`` and zero tokens are
    dropped. Under pathological routing skew, trailing incoming rows past
    ``recv_rows`` are truncated cleanly so neither forward nor backward
    ``ragged_all_to_all`` can ever write out of bounds, while keeping
    :func:`local_permute` counts strictly consistent with the transmitted
    prefix.

    Args:
        global_group_sizes: Per-source-shard token counts per global expert,
            shape ``[ep_size, ep_size * local_expert_size]``.
        ep_size: Number of expert-parallel shards.
        local_expert_size: Experts owned by each shard.
        recv_rows: Static row capacity of each shard's receive buffer.

    Returns:
        Clipped counts with the same shape and dtype as ``global_group_sizes``
        satisfying ``sum_{src, le} out[src, dst * L + le] <= recv_rows`` for
        every destination shard ``dst``.
    """
    ep = int(ep_size)
    les = int(local_expert_size)
    cap = jnp.asarray(int(recv_rows), dtype=global_group_sizes.dtype)
    # Arrival order on destination shard dst is (src, local_expert).
    by_dst = jnp.swapaxes(global_group_sizes.reshape(ep, ep, les), 0, 1).reshape(ep, ep * les)
    cum = jnp.cumsum(by_dst, axis=1, dtype=global_group_sizes.dtype)
    clipped_cum = jnp.minimum(cum, cap)
    prev_cum = jnp.concatenate([jnp.zeros((ep, 1), dtype=clipped_cum.dtype), clipped_cum[:, :-1]], axis=1)
    clipped_by_dst = clipped_cum - prev_cum
    return jnp.swapaxes(clipped_by_dst.reshape(ep, ep, les), 0, 1).reshape(ep, ep * les)


def ep_batch_receive_buffer_rows(
    local_tokens: int,
    num_experts_per_tok: int,
    ep_size: int,
    local_expert_size: int,
    *,
    capacity_factor: float | None = None,
    align: int = 256,
) -> int:
    """Static row bound for the batch-sharded dispatch receive buffer.

    ``jax.lax.ragged_all_to_all`` needs a statically-shaped receive buffer.
    With ``capacity_factor=None`` (the default dropless worst-case bound),
    every token in the EP group could route to a single shard's experts,
    tightened by distinct top-k selection to
    ``ep_size * local_tokens * min(k, local_expert_size)`` - MaxText's
    ``min(ep, num_experts / k)`` worst-case factor expressed in integer
    arithmetic.

    With a positive ``capacity_factor`` (e.g. ``1.5`` or ``2.0``), bounds the
    static buffer to ``min(worst_case, align_up(ceil(local_tokens * k * capacity_factor), align))``.
    Balanced routing fills ``local_tokens * k`` rows (``capacity_factor=1.0``),
    so ``capacity_factor=1.5..2.0`` cuts receive-buffer and ``moe_up_fwd`` HBM
    by 4.0-5.3x at ``ep=8`` with zero dropped tokens under normal routing;
    callers passing ``capacity_factor`` pair it with :func:`clip_ep_group_sizes`
    and ``raw_all_shards_group_sizes`` in :func:`get_all_to_all_params` so
    skewed routing stays strictly in-bounds.

    Args:
        local_tokens: Tokens resident on one shard (``batch_local * seq``).
        num_experts_per_tok: Routing top-k width.
        ep_size: Number of expert-parallel shards.
        local_expert_size: Experts owned by each shard.
        capacity_factor: Optional multiplier over balanced load
            ``local_tokens * num_experts_per_tok``. ``None`` keeps the exact
            dropless worst-case bound.
        align: Alignment multiple for capacity-bounded row counts (defaults to
            ``256`` to match Blackwell 2-CTA ``bm_tile=256`` grouped-matmul
            tiling). Ignored when ``capacity_factor is None``.

    Returns:
        Static row count for the receive buffer.

    Raises:
        ValueError: When ``capacity_factor`` is non-positive or non-finite.
    """
    per_source_rows = int(local_tokens) * min(int(num_experts_per_tok), int(local_expert_size))
    worst_case = int(ep_size) * per_source_rows
    if capacity_factor is None:
        return worst_case
    cf = float(capacity_factor)
    if not math.isfinite(cf) or cf <= 0.0:
        raise ValueError(f"capacity_factor must be a positive finite number, got {capacity_factor!r}.")
    balanced = int(local_tokens) * int(num_experts_per_tok)
    bounded = max(1, math.ceil(balanced * cf))
    align_i = int(align)
    if align_i > 1:
        bounded = ((bounded + align_i - 1) // align_i) * align_i
    return min(worst_case, bounded)


def ep_batch_all_to_all_peer_capacity(
    local_tokens: int,
    num_experts_per_tok: int,
    ep_size: int,
    local_expert_size: int,
    *,
    capacity_factor: float | None = None,
    align: int = 128,
) -> int:
    """Static per-peer row capacity ``cap_per_peer`` for fixed-shape GPU ``jax.lax.all_to_all``.

    On NVIDIA GPUs (e.g. NVLink-5 B300), XLA:GPU's ``jax.lax.ragged_all_to_all``
    currently drops to ~15 GB/s whereas fixed-shape ``jax.lax.all_to_all``
    saturates multi-channel NVLink at 300-450 GB/s (~20x faster). Each EP shard
    packs its sorted rows into a fixed ``[ep_size * cap_per_peer, H]`` buffer
    (``cap_per_peer`` contiguous slots per destination peer) and calls
    ``jax.lax.all_to_all(..., split_axis=0, concat_axis=0, tiled=True)``.

    Args:
        local_tokens: Tokens resident on one shard (``batch_local * seq``).
        num_experts_per_tok: Routing top-k width.
        ep_size: Number of expert-parallel shards.
        local_expert_size: Experts owned by each shard.
        capacity_factor: Optional multiplier over balanced per-peer load
            ``(local_tokens * k) / ep_size``. ``None`` returns the exact
            dropless worst-case bound ``local_tokens * min(k, local_expert_size)``.
        align: Alignment multiple for ``cap_per_peer`` when ``capacity_factor``
            is set (defaults to ``128`` so ``ep_size * cap_per_peer`` aligns to
            Blackwell 2-CTA grouped-matmul tiles).

    Returns:
        Static per-peer slot count ``cap_per_peer``.

    Raises:
        ValueError: When ``capacity_factor`` is non-positive or non-finite.
    """
    worst_case_per_peer = int(local_tokens) * min(int(num_experts_per_tok), int(local_expert_size))
    if capacity_factor is None:
        return worst_case_per_peer
    cf = float(capacity_factor)
    if not math.isfinite(cf) or cf <= 0.0:
        raise ValueError(f"capacity_factor must be a positive finite number, got {capacity_factor!r}.")
    mean_per_peer = (int(local_tokens) * int(num_experts_per_tok)) / max(1, int(ep_size))
    bounded = max(1, math.ceil(mean_per_peer * cf))
    align_i = int(align)
    if align_i > 1:
        bounded = ((bounded + align_i - 1) // align_i) * align_i
    return min(worst_case_per_peer, bounded)


def clip_ep_per_peer_group_sizes(
    group_sizes: jax.Array,
    ep_size: int,
    local_expert_size: int,
    cap_per_peer: int,
) -> jax.Array:
    """Clip one source shard's ``[E]`` expert counts so each peer receives ``<= cap_per_peer`` rows.

    Operates locally on one source shard without cross-rank communication:
    within each destination peer ``d in 0..ep_size-1``, local-expert counts
    ``group_sizes[d * L : (d + 1) * L]`` are prefix-clipped so their sum is at
    most ``cap_per_peer``. Under balanced routing with ``capacity_factor >= 1.5``
    this is bit-identical to ``group_sizes``; under extreme skew it cleanly drops
    overflowing tail rows while keeping per-peer slices strictly contiguous and
    in-bounds for ``jax.lax.all_to_all``.
    """
    ep = int(ep_size)
    les = int(local_expert_size)
    cap = jnp.asarray(int(cap_per_peer), dtype=group_sizes.dtype)
    gs_2d = group_sizes.reshape(ep, les)
    cum = jnp.cumsum(gs_2d, axis=1, dtype=group_sizes.dtype)
    clipped_cum = jnp.minimum(cum, cap)
    prev = jnp.concatenate([jnp.zeros((ep, 1), dtype=clipped_cum.dtype), clipped_cum[:, :-1]], axis=1)
    return (clipped_cum - prev).reshape(ep * les)


def build_ep_all_to_all_slot_maps(
    group_sizes: jax.Array,
    ep_size: int,
    local_expert_size: int,
    cap_per_peer: int,
    local_rows: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build local bijective pack/unpack index maps for fixed-shape ``jax.lax.all_to_all``.

    Computes all five outputs locally on the source shard with zero cross-rank
    communication:

    * ``clipped_group_sizes`` (``[E]`` int32): per-expert counts clipped so each
      peer receives ``<= cap_per_peer`` rows.
    * ``pack_src_idx`` (``[ep * cap_per_peer]`` int32) and ``pack_valid``
      (``[ep * cap_per_peer]`` bool): for each slot ``q = d * cap + j`` of the
      send buffer, the source index ``r in [0, local_rows)`` in the global
      expert-sorted token sequence.
    * ``unpack_slot_idx`` (``[local_rows]`` int32) and ``unpack_valid``
      (``[local_rows]`` bool): exact inverse map sending each kept sorted row
      ``r`` back to its unique slot ``q = d * cap + j`` in the receive-combine
      buffer.

    Returns:
        ``(clipped_group_sizes, pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid)``.
    """
    ep = int(ep_size)
    les = int(local_expert_size)
    cap = int(cap_per_peer)
    m = int(local_rows)

    raw_gs_2d = group_sizes.astype(jnp.int32).reshape(ep, les)
    raw_send_sz = jnp.sum(raw_gs_2d, axis=1, dtype=jnp.int32)
    raw_peer_ends = jnp.cumsum(raw_send_sz, dtype=jnp.int32)
    raw_peer_off = raw_peer_ends - raw_send_sz

    clipped_group_sizes = clip_ep_per_peer_group_sizes(group_sizes.astype(jnp.int32), ep, les, cap)
    kept_send_sz = jnp.sum(clipped_group_sizes.reshape(ep, les), axis=1, dtype=jnp.int32)

    slot_j = jnp.arange(cap, dtype=jnp.int32)[None, :]
    pack_valid_2d = slot_j < kept_send_sz[:, None]
    pack_src_idx_2d = jnp.where(
        pack_valid_2d,
        raw_peer_off[:, None] + slot_j,
        jnp.asarray(0, dtype=jnp.int32),
    )
    pack_valid = pack_valid_2d.reshape(-1)
    pack_src_idx = pack_src_idx_2d.reshape(-1)

    # Identify destination peer d in [0, ep) for every global-sorted row r in [0, m)
    # without jnp.repeat, scattering only (ep - 1) boundary markers.
    peer_markers = jnp.zeros((m,), dtype=jnp.int32).at[raw_peer_ends[:-1]].add(1, mode="drop")
    peer_of_row = jnp.cumsum(peer_markers, dtype=jnp.int32)
    pos_in_peer = jnp.arange(m, dtype=jnp.int32) - raw_peer_off[peer_of_row]
    unpack_valid = pos_in_peer < jnp.asarray(cap, dtype=jnp.int32)
    unpack_slot_idx = jnp.where(
        unpack_valid,
        peer_of_row * jnp.asarray(cap, dtype=jnp.int32) + pos_in_peer,
        jnp.asarray(0, dtype=jnp.int32),
    )
    return clipped_group_sizes, pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid


def build_ep_all_to_all_recv_expert_indices(
    global_group_sizes: jax.Array,
    ep_size: int,
    local_expert_size: int,
    shard_index: jax.Array | int,
    cap_per_peer: int,
) -> tuple[jax.Array, jax.Array]:
    """Assign local expert IDs (or sentinel ``local_expert_size``) to every slot of an ``all_to_all`` receive buffer.

    After ``jax.lax.all_to_all(..., split_axis=0, concat_axis=0, tiled=True)``,
    destination shard ``shard_index`` holds ``ep_size`` contiguous peer blocks of
    ``cap_per_peer`` rows each. Peer ``src``'s block contains valid rows
    ``[0, sum_le counts[src, le])`` in local-expert-sorted order followed by
    padding slots up to ``cap_per_peer``. This assigns each valid slot its local
    expert ID in ``[0, local_expert_size)`` and every padding slot the sentinel
    ``local_expert_size`` so a single ``moe_route_sort`` compacts all valid rows
    into ``[0, valid_rows)`` grouped by local expert.

    Returns:
        ``(expert_indices [ep_size * cap_per_peer], local_group_sizes [local_expert_size])``.
    """
    ep = int(ep_size)
    les = int(local_expert_size)
    cap = int(cap_per_peer)

    all_shard_local_sizes = jax.lax.dynamic_slice_in_dim(
        global_group_sizes.astype(jnp.int32),
        shard_index * les,
        les,
        axis=1,
    )
    local_group_sizes = jnp.sum(all_shard_local_sizes, axis=0, dtype=jnp.int32)
    run_ends_2d = jnp.cumsum(all_shard_local_sizes, axis=1, dtype=jnp.int32)
    recv_sz = run_ends_2d[:, -1]

    if les > 1:
        src_idx = jnp.broadcast_to(jnp.arange(ep, dtype=jnp.int32)[:, None], (ep, les - 1))
        markers = jnp.zeros((ep, cap), dtype=jnp.int32).at[src_idx, run_ends_2d[:, :-1]].add(1, mode="drop")
        run_idx = jnp.cumsum(markers, axis=1, dtype=jnp.int32)
    else:
        run_idx = jnp.zeros((ep, cap), dtype=jnp.int32)

    slot_j = jnp.arange(cap, dtype=jnp.int32)[None, :]
    expert_indices_2d = jnp.where(
        slot_j < recv_sz[:, None],
        run_idx,
        jnp.asarray(les, dtype=jnp.int32),
    )
    return expert_indices_2d.reshape(-1), local_group_sizes


@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def _bijective_masked_gather(
    src: jax.Array,
    fwd_idx: jax.Array,
    fwd_valid: jax.Array,
    bwd_idx: jax.Array,
    bwd_valid: jax.Array,
    use_kernel: bool,
) -> jax.Array:
    """Gather rows along a masked partial bijection whose exact transpose is the inverse masked gather."""
    del bwd_idx, bwd_valid
    if use_kernel:
        signed_idx_1d = jnp.where(fwd_valid, fwd_idx, jnp.asarray(-1, dtype=jnp.int32))
        if jax.default_backend() in ("gpu", "cuda"):
            gather, _ = _moe_row_gather_kernels()
            return gather(src, signed_idx_1d, out_dtype=src.dtype, skip_negative=True)[0]
        _, gather_sum = _moe_row_gather_kernels()
        ones = jnp.ones((fwd_idx.shape[0], 1), dtype=jnp.float32)
        return gather_sum(src, signed_idx_1d[:, None], ones, src.dtype, skip_negative=True)
    gathered = jnp.take(src, fwd_idx, axis=0)
    return jnp.where(fwd_valid[:, None], gathered, jnp.zeros_like(gathered))


def _bijective_masked_gather_fwd(src, fwd_idx, fwd_valid, bwd_idx, bwd_valid, use_kernel):
    out = _bijective_masked_gather(src, fwd_idx, fwd_valid, bwd_idx, bwd_valid, use_kernel)
    return out, (fwd_idx, fwd_valid, bwd_idx, bwd_valid)


def _bijective_masked_gather_bwd(use_kernel, residuals, ct):
    fwd_idx, fwd_valid, bwd_idx, bwd_valid = residuals
    d_src = _bijective_masked_gather(ct, bwd_idx, bwd_valid, fwd_idx, fwd_valid, use_kernel)
    return (
        d_src,
        _float0_zeros(fwd_idx),
        _float0_zeros(fwd_valid),
        _float0_zeros(bwd_idx),
        _float0_zeros(bwd_valid),
    )


_bijective_masked_gather.defvjp(_bijective_masked_gather_fwd, _bijective_masked_gather_bwd)


def _can_use_masked_gather_kernel(
    x: jax.Array,
    fwd_rows: int,
    bwd_rows: int,
    row_gather_kernel: bool | None,
) -> bool:
    """Return whether ``_bijective_masked_gather`` can run the accelerator ``skip_negative`` kernel."""
    if not (
        (row_gather_kernel is None or row_gather_kernel)
        and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
        and x.ndim == 2
    ):
        return False
    from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
        row_gather_sum_unsupported_reason,
        row_gather_unsupported_reason,
    )

    hidden = int(x.shape[1])
    if jax.default_backend() in ("gpu", "cuda"):
        fwd_ok = (
            row_gather_unsupported_reason(
                x,
                jax.ShapeDtypeStruct((fwd_rows,), jnp.int32),
                out_dtype=x.dtype,
                skip_negative=True,
            )
            is None
        )
        bwd_ok = (
            row_gather_unsupported_reason(
                jax.ShapeDtypeStruct((fwd_rows, hidden), x.dtype),
                jax.ShapeDtypeStruct((bwd_rows,), jnp.int32),
                out_dtype=x.dtype,
                skip_negative=True,
            )
            is None
        )
        return fwd_ok and bwd_ok
    fwd_ok = (
        row_gather_sum_unsupported_reason(
            x,
            jax.ShapeDtypeStruct((fwd_rows, 1), jnp.int32),
            jax.ShapeDtypeStruct((fwd_rows, 1), jnp.float32),
            x.dtype,
            skip_negative=True,
        )
        is None
    )
    bwd_ok = (
        row_gather_sum_unsupported_reason(
            jax.ShapeDtypeStruct((fwd_rows, hidden), x.dtype),
            jax.ShapeDtypeStruct((bwd_rows, 1), jnp.int32),
            jax.ShapeDtypeStruct((bwd_rows, 1), jnp.float32),
            x.dtype,
            skip_negative=True,
        )
        is None
    )
    return fwd_ok and bwd_ok


def ep_all_to_all_pack(
    x: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    *,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Pack sorted local rows ``[local_rows, H]`` into fixed per-peer slots ``[ep * cap, H]`` with gather-only VJP."""
    use_kernel = _can_use_masked_gather_kernel(
        x,
        int(pack_src_idx.shape[0]),
        int(x.shape[0]),
        row_gather_kernel,
    )
    return _bijective_masked_gather(
        x,
        pack_src_idx.astype(jnp.int32),
        pack_valid,
        unpack_slot_idx.astype(jnp.int32),
        unpack_valid,
        use_kernel,
    )


def ep_all_to_all_unpack(
    recv_combine: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    *,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Unpack fixed per-peer combine slots ``[ep * cap, H]`` back to ``[local_rows, H]`` with gather-only VJP."""
    use_kernel = _can_use_masked_gather_kernel(
        recv_combine,
        int(unpack_slot_idx.shape[0]),
        int(recv_combine.shape[0]),
        row_gather_kernel,
    )
    return _bijective_masked_gather(
        recv_combine,
        unpack_slot_idx.astype(jnp.int32),
        unpack_valid,
        pack_src_idx.astype(jnp.int32),
        pack_valid,
        use_kernel,
    )


def ep_local_sort_masked(
    recv_buf: jax.Array,
    local_sorted_indices: jax.Array,
    valid_rows: jax.Array,
    local_inv_indices: jax.Array,
    recv_valid: jax.Array,
    *,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Compact valid EP receive-buffer rows into ``[0, valid_rows)`` with hermetic tail zeroing in fwd and bwd.

    Forward gathers ``out[i] = recv_buf[local_sorted_indices[i]]`` for
    ``i < valid_rows`` and writes exact zeros for ``i >= valid_rows``. Backward
    gathers ``d_recv[s] = ct[local_inv_indices[s]]`` for valid receive slots
    ``recv_valid[s]`` and writes exact zeros for padding slots without reading
    ``ct[valid_rows:]``.
    """
    n_rows = int(recv_buf.shape[0])
    fwd_valid = jnp.arange(n_rows, dtype=jnp.int32) < jnp.asarray(valid_rows, dtype=jnp.int32)
    use_kernel = _can_use_masked_gather_kernel(recv_buf, n_rows, n_rows, row_gather_kernel)
    return _bijective_masked_gather(
        recv_buf,
        local_sorted_indices.astype(jnp.int32),
        fwd_valid,
        local_inv_indices.astype(jnp.int32),
        recv_valid,
        use_kernel,
    )


def ep_local_unsort_masked(
    sorted_rows: jax.Array,
    local_inv_indices: jax.Array,
    recv_valid: jax.Array,
    local_sorted_indices: jax.Array,
    valid_rows: jax.Array,
    *,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Scatter valid expert-sorted rows ``[0, valid_rows)`` back to EP receive slots with hermetic tail sealing.

    Exact transpose of :func:`ep_local_sort_masked`: forward reads only
    ``sorted_rows[:valid_rows]`` for ``recv_valid[s]`` slots and zeros padding
    slots; backward compacts ``ct`` into ``[0, valid_rows)`` and zeros
    ``d_sorted[valid_rows:]``.
    """
    n_rows = int(sorted_rows.shape[0])
    bwd_valid = jnp.arange(n_rows, dtype=jnp.int32) < jnp.asarray(valid_rows, dtype=jnp.int32)
    use_kernel = _can_use_masked_gather_kernel(sorted_rows, n_rows, n_rows, row_gather_kernel)
    return _bijective_masked_gather(
        sorted_rows,
        local_inv_indices.astype(jnp.int32),
        recv_valid,
        local_sorted_indices.astype(jnp.int32),
        bwd_valid,
        use_kernel,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9))
def _kernel_ep_permute_and_pack(
    inputs_2d: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    repeats: int,
    in_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Fused token permute + fixed per-peer slot pack via ``moe_row_gather_sum(..., skip_negative=True)``.

    Gathers directly from ``inputs_2d [local_tokens, H]`` into the fixed
    ``[ep * cap_per_peer, H]`` send buffer without materializing the intermediate
    ``[local_tokens * k, H]`` permuted copy in either forward or backward.
    """
    del in_dtype
    n_slots = int(pack_src_idx.shape[0])
    if _can_use_row_scatter(
        inputs_2d,
        repeats,
        n_slots,
        out_dtype,
        skip_negative=True,
        valid_out_mask=pack_valid,
    ):
        local_tokens = int(inputs_2d.shape[0])
        inv_2d = inv_indices.reshape(local_tokens, repeats)
        slot_2d = jnp.where(unpack_valid[inv_2d], unpack_slot_idx[inv_2d], jnp.asarray(-1, dtype=jnp.int32))
        scatter = _moe_row_scatter_kernel()
        return scatter(
            inputs_2d,
            slot_2d,
            n_slots,
            out_dtype=out_dtype,
            skip_negative=True,
            valid_out_mask=pack_valid,
        )[0]
    tok_of_slot = jax.lax.div(sorted_selected_experts[pack_src_idx], jnp.asarray(repeats, dtype=jnp.int32))
    signed_idx_1d = jnp.where(pack_valid, tok_of_slot, jnp.asarray(-1, dtype=jnp.int32))
    if jax.default_backend() in ("gpu", "cuda"):
        gather, _ = _moe_row_gather_kernels()
        return gather(inputs_2d, signed_idx_1d, out_dtype=out_dtype, skip_negative=True)[0]
    _, gather_sum = _moe_row_gather_kernels()
    ones = jnp.ones((pack_src_idx.shape[0], 1), dtype=jnp.float32)
    return gather_sum(inputs_2d, signed_idx_1d[:, None], ones, out_dtype, skip_negative=True)


def _kernel_ep_permute_and_pack_fwd(
    inputs_2d,
    pack_src_idx,
    pack_valid,
    unpack_slot_idx,
    unpack_valid,
    sorted_selected_experts,
    inv_indices,
    repeats,
    in_dtype,
    out_dtype,
):
    out = _kernel_ep_permute_and_pack(
        inputs_2d,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        sorted_selected_experts,
        inv_indices,
        repeats,
        in_dtype,
        out_dtype,
    )
    return out, (pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid, sorted_selected_experts, inv_indices)


def _kernel_ep_permute_and_pack_bwd(repeats, in_dtype, out_dtype, residuals, ct):
    del out_dtype
    pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid, sorted_selected_experts, inv_indices = residuals
    _, gather_sum = _moe_row_gather_kernels()
    local_tokens = inv_indices.shape[0] // repeats
    inv_2d = inv_indices.reshape(local_tokens, repeats)
    slot_2d = jnp.where(unpack_valid[inv_2d], unpack_slot_idx[inv_2d], jnp.asarray(-1, dtype=jnp.int32))
    ones = jnp.ones((local_tokens, repeats), dtype=jnp.float32)
    d_inputs = gather_sum(ct, slot_2d, ones, in_dtype, skip_negative=True)
    return (
        d_inputs,
        _float0_zeros(pack_src_idx),
        _float0_zeros(pack_valid),
        _float0_zeros(unpack_slot_idx),
        _float0_zeros(unpack_valid),
        _float0_zeros(sorted_selected_experts),
        _float0_zeros(inv_indices),
    )


_kernel_ep_permute_and_pack.defvjp(_kernel_ep_permute_and_pack_fwd, _kernel_ep_permute_and_pack_bwd)


def ep_permute_and_pack(
    inputs: jax.Array,
    gate_logits: jax.Array,
    *,
    ep_size: int,
    local_expert_size: int,
    cap_per_peer: int,
    num_experts_per_tok: int,
    num_experts: int,
    dtype: jnp.dtype,
    layer_idx: int | None = None,
    select_hook: typing.Callable[[jax.Array, jax.Array, int], tuple[jax.Array, jax.Array]] | None = None,
    refine_weights_hook: typing.Callable[[jax.Array], jax.Array] | None = None,
    refine_inputs_hook: typing.Callable[[jax.Array, jax.Array, tuple[int]], jax.Array] | None = None,
    scale_replicated_inputs: typing.Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    record_replica_id: jax.Array | int | None = None,
    row_gather_kernel: bool | None = None,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Route local tokens and pack them directly into ``[ep_size * cap_per_peer, H]`` for ``jax.lax.all_to_all``.

    When ``scale_replicated_inputs is None`` and ``moe_row_gather_sum`` is
    eligible (the standard GPU training fast path across all 5 target MoE
    architectures), fuses token gather and per-peer slot packing into one
    ``moe_row_gather_sum(..., skip_negative=True)`` kernel (forward) and one
    ``moe_row_gather_sum(..., skip_negative=True)`` kernel (backward), eliminating
    the ``[local_tokens * k, H]`` intermediate buffer entirely. Falls back to
    :func:`permute` + :func:`ep_all_to_all_pack` when hooks or shapes require it.

    Returns:
        ``(send_buf, sorted_selected_experts, inverse_selected_experts, weights,
        clipped_group_sizes, pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid)``.
    """
    inputs_shape = inputs.shape
    local_tokens = int(inputs_shape[0]) * int(inputs_shape[1])
    local_rows = local_tokens * int(num_experts_per_tok)
    n_slots = int(ep_size) * int(cap_per_peer)

    if scale_replicated_inputs is None and (row_gather_kernel is None or row_gather_kernel):
        inputs_2d = jnp.reshape(inputs, (local_tokens, inputs_shape[2]))
        from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
            row_gather_sum_unsupported_reason,
            row_gather_unsupported_reason,
        )

        is_gpu = jax.default_backend() in ("gpu", "cuda")
        fwd_ok = (
            row_gather_unsupported_reason(
                inputs_2d,
                jax.ShapeDtypeStruct((n_slots,), jnp.int32),
                out_dtype=dtype,
                skip_negative=True,
            )
            is None
            if is_gpu
            else row_gather_sum_unsupported_reason(
                inputs_2d,
                jax.ShapeDtypeStruct((n_slots, 1), jnp.int32),
                jax.ShapeDtypeStruct((n_slots, 1), jnp.float32),
                dtype,
                skip_negative=True,
            )
            is None
        )
        can_fuse = (
            not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            and fwd_ok
            and row_gather_sum_unsupported_reason(
                jax.ShapeDtypeStruct((n_slots, inputs_shape[2]), dtype),
                jax.ShapeDtypeStruct((local_tokens, int(num_experts_per_tok)), jnp.int32),
                jax.ShapeDtypeStruct((local_tokens, int(num_experts_per_tok)), jnp.float32),
                inputs_2d.dtype,
                skip_negative=True,
            )
            is None
        )
        if can_fuse:
            weights, selected_experts = get_experts_location(
                gate_logits=gate_logits,
                pre_bias_logits=None,
                select_hook=select_hook,
                refine_weights_hook=refine_weights_hook,
                num_experts_per_tok=num_experts_per_tok,
            )
            if refine_inputs_hook is not None:
                inputs_2d = refine_inputs_hook(inputs_2d, weights, inputs_shape)
            flatten_selected_experts = jnp.ravel(selected_experts)
            route_sorted = _try_gpu_moe_route_sort(flatten_selected_experts, num_experts)
            if route_sorted is not None:
                sorted_selected_experts, inverse_selected_experts, group_size = route_sorted
            else:
                sorted_selected_experts = jnp.argsort(flatten_selected_experts).astype(jnp.int32)
                inverse_selected_experts = _inverse_permutation(sorted_selected_experts)
                group_size = jnp.bincount(flatten_selected_experts, length=num_experts)
            maybe_record_group_sizes(
                group_size,
                num_experts=num_experts,
                roll_to_expert_id=None,
                layer_idx=layer_idx,
                replica_id=record_replica_id,
            )
            clipped_gs, pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid = build_ep_all_to_all_slot_maps(
                group_size,
                ep_size,
                local_expert_size,
                cap_per_peer,
                local_rows,
            )
            if not is_inference_mode():
                # Tag compact non-differentiable int32/bool routing maps BEFORE the
                # token gather so even policies that replay ``send_buf`` never replay
                # ``moe_route_sort`` or ``build_ep_all_to_all_slot_maps`` in backward.
                sorted_selected_experts = checkpoint_name(sorted_selected_experts, "moe_route_meta")
                inverse_selected_experts = checkpoint_name(inverse_selected_experts, "moe_route_meta")
                pack_src_idx = checkpoint_name(pack_src_idx, "moe_route_meta")
                pack_valid = checkpoint_name(pack_valid, "moe_route_meta")
                unpack_slot_idx = checkpoint_name(unpack_slot_idx, "moe_route_meta")
                unpack_valid = checkpoint_name(unpack_valid, "moe_route_meta")
            send_buf = _kernel_ep_permute_and_pack(
                inputs_2d,
                pack_src_idx,
                pack_valid,
                unpack_slot_idx,
                unpack_valid,
                sorted_selected_experts.astype(jnp.int32),
                inverse_selected_experts.astype(jnp.int32),
                int(num_experts_per_tok),
                jnp.dtype(inputs_2d.dtype),
                jnp.dtype(dtype),
            )
            return (
                send_buf,
                sorted_selected_experts,
                inverse_selected_experts,
                weights,
                clipped_gs,
                pack_src_idx,
                pack_valid,
                unpack_slot_idx,
                unpack_valid,
            )

    x_sorted, sorted_selected_experts, weights, group_size, _selected_experts, inverse_selected_experts = permute(
        inputs=inputs,
        gate_logits=gate_logits,
        pre_bias_logits=None,
        use_custom_sort_vjp=True,
        row_gather_kernel=row_gather_kernel,
        roll_to_expert_id=None,
        num_experts_per_tok=num_experts_per_tok,
        num_experts=num_experts,
        dtype=dtype,
        select_hook=select_hook,
        refine_weights_hook=refine_weights_hook,
        refine_inputs_hook=refine_inputs_hook,
        scale_replicated_inputs=scale_replicated_inputs,
        layer_idx=layer_idx,
        record_replica_id=record_replica_id,
        return_inverse=True,
    )
    if inverse_selected_experts is None:
        inverse_selected_experts = _inverse_permutation(sorted_selected_experts.astype(jnp.int32))
    clipped_gs, pack_src_idx, pack_valid, unpack_slot_idx, unpack_valid = build_ep_all_to_all_slot_maps(
        group_size,
        ep_size,
        local_expert_size,
        cap_per_peer,
        local_rows,
    )
    if not is_inference_mode():
        sorted_selected_experts = checkpoint_name(sorted_selected_experts, "moe_route_meta")
        inverse_selected_experts = checkpoint_name(inverse_selected_experts, "moe_route_meta")
        pack_src_idx = checkpoint_name(pack_src_idx, "moe_route_meta")
        pack_valid = checkpoint_name(pack_valid, "moe_route_meta")
        unpack_slot_idx = checkpoint_name(unpack_slot_idx, "moe_route_meta")
        unpack_valid = checkpoint_name(unpack_valid, "moe_route_meta")
    send_buf = ep_all_to_all_pack(
        x_sorted,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        row_gather_kernel=row_gather_kernel,
    )
    return (
        send_buf,
        sorted_selected_experts,
        inverse_selected_experts,
        weights,
        clipped_gs,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(8,))
def _kernel_ep_unpack_and_unpermute(
    recv_combine: jax.Array,
    weights: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    sorted_selected_experts: jax.Array,
    inv_indices: jax.Array,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Fused per-peer slot unpack + weighted top-k unpermute via ``moe_row_gather_sum(..., skip_negative=True)``.

    Eliminates the ``[local_tokens * k, H]`` unpacked combine buffer in both
    forward (one ``moe_row_gather_sum``) and backward (one ``moe_row_gather``
    with fused row dot for ``d_weights``).
    """
    del pack_src_idx, pack_valid, sorted_selected_experts
    _, gather_sum = _moe_row_gather_kernels()
    inv_2d = inv_indices.reshape(weights.shape)
    slot_2d = jnp.where(unpack_valid[inv_2d], unpack_slot_idx[inv_2d], jnp.asarray(-1, dtype=jnp.int32))
    return gather_sum(recv_combine, slot_2d, weights, out_dtype, skip_negative=True)


def _kernel_ep_unpack_and_unpermute_fwd(
    recv_combine,
    weights,
    pack_src_idx,
    pack_valid,
    unpack_slot_idx,
    unpack_valid,
    sorted_selected_experts,
    inv_indices,
    out_dtype,
):
    out = _kernel_ep_unpack_and_unpermute(
        recv_combine,
        weights,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        sorted_selected_experts,
        inv_indices,
        out_dtype,
    )
    return out, (
        recv_combine,
        weights,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        sorted_selected_experts,
        inv_indices,
    )


def _kernel_ep_unpack_and_unpermute_bwd(out_dtype, residuals, d_out):
    del out_dtype
    (
        recv_combine,
        weights,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        sorted_selected_experts,
        inv_indices,
    ) = residuals
    k = int(weights.shape[1])
    n_slots = int(recv_combine.shape[0])
    if _can_use_row_scatter(
        d_out,
        k,
        n_slots,
        recv_combine.dtype,
        scale=weights,
        dot_with=recv_combine,
        skip_negative=True,
        valid_out_mask=pack_valid,
    ):
        inv_2d = inv_indices.reshape(weights.shape)
        slot_2d = jnp.where(unpack_valid[inv_2d], unpack_slot_idx[inv_2d], jnp.asarray(-1, dtype=jnp.int32))
        scatter = _moe_row_scatter_kernel()
        d_recv, d_weights_f32 = scatter(
            d_out,
            slot_2d,
            n_slots,
            scale=weights,
            dot_with=recv_combine,
            out_dtype=recv_combine.dtype,
            skip_negative=True,
            valid_out_mask=pack_valid,
        )
        return (
            d_recv.astype(recv_combine.dtype),
            d_weights_f32.astype(weights.dtype),
            _float0_zeros(pack_src_idx),
            _float0_zeros(pack_valid),
            _float0_zeros(unpack_slot_idx),
            _float0_zeros(unpack_valid),
            _float0_zeros(sorted_selected_experts),
            _float0_zeros(inv_indices),
        )
    routes = sorted_selected_experts[pack_src_idx]
    tok_of_slot = jax.lax.div(routes, jnp.asarray(k, dtype=jnp.int32))
    w_flat = weights.reshape(-1).astype(jnp.float32)
    scale_of_slot = jnp.where(pack_valid, w_flat[routes], jnp.float32(0.0))
    gather, _ = _moe_row_gather_kernels()
    if jax.default_backend() in ("gpu", "cuda"):
        signed_tok = jnp.where(pack_valid, tok_of_slot, jnp.asarray(-1, dtype=jnp.int32))
        d_recv, d_dot = gather(
            d_out,
            signed_tok,
            scale_of_slot,
            recv_combine,
            out_dtype=recv_combine.dtype,
            skip_negative=True,
        )
    else:
        d_recv, d_dot = gather(d_out, tok_of_slot, scale_of_slot, recv_combine, out_dtype=recv_combine.dtype)
        d_recv = jnp.where(pack_valid[:, None], d_recv, jnp.zeros_like(d_recv))
    d_weights = (
        jnp.where(unpack_valid[inv_indices], d_dot[unpack_slot_idx[inv_indices]], jnp.float32(0.0))
        .reshape(weights.shape)
        .astype(weights.dtype)
    )
    return (
        d_recv.astype(recv_combine.dtype),
        d_weights,
        _float0_zeros(pack_src_idx),
        _float0_zeros(pack_valid),
        _float0_zeros(unpack_slot_idx),
        _float0_zeros(unpack_valid),
        _float0_zeros(sorted_selected_experts),
        _float0_zeros(inv_indices),
    )


_kernel_ep_unpack_and_unpermute.defvjp(_kernel_ep_unpack_and_unpermute_fwd, _kernel_ep_unpack_and_unpermute_bwd)


def ep_unpack_and_unpermute(
    recv_combine: jax.Array,
    sorted_selected_experts: jax.Array,
    inverse_selected_experts: jax.Array,
    weights: jax.Array,
    pack_src_idx: jax.Array,
    pack_valid: jax.Array,
    unpack_slot_idx: jax.Array,
    unpack_valid: jax.Array,
    *,
    batch_size: int,
    sequence_length: int,
    num_experts_per_tok: int,
    dtype: jnp.dtype,
    weight_modif_fn: typing.Callable[[jax.Array], jax.Array] | None = None,
    row_gather_kernel: bool | None = None,
) -> jax.Array:
    """Unpack ``[ep * cap_per_peer, H_out]`` combine slots and weighted-sum into ``[batch_size, sequence_length, H_out]``.

    Uses the fused single-kernel :func:`_kernel_ep_unpack_and_unpermute` path
    whenever ``moe_row_gather_sum`` and ``moe_row_gather`` are eligible, falling
    back cleanly to :func:`ep_all_to_all_unpack` + :func:`unpermute` otherwise.
    """
    if (row_gather_kernel is None or row_gather_kernel) and not check_bool_flag("FORCE_NATIVE_RUNTIME", False):
        kernel_weights = jnp.reshape(weights, (-1, num_experts_per_tok))
        if weight_modif_fn is not None:
            kernel_weights = weight_modif_fn(kernel_weights)
        tokens, k = int(kernel_weights.shape[0]), int(kernel_weights.shape[1])
        n_slots, hidden_out = int(recv_combine.shape[0]), int(recv_combine.shape[1])
        from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
            row_gather_sum_unsupported_reason,
            row_gather_unsupported_reason,
        )

        fwd_ok = (
            row_gather_sum_unsupported_reason(
                recv_combine,
                jax.ShapeDtypeStruct((tokens, k), jnp.int32),
                kernel_weights,
                dtype,
                skip_negative=True,
            )
            is None
        )
        bwd_ok = (
            row_gather_unsupported_reason(
                jax.ShapeDtypeStruct((tokens, hidden_out), jnp.dtype(dtype)),
                jax.ShapeDtypeStruct((n_slots,), jnp.int32),
                jax.ShapeDtypeStruct((n_slots,), jnp.float32),
                recv_combine,
                recv_combine.dtype,
                skip_negative=jax.default_backend() in ("gpu", "cuda"),
            )
            is None
        )
        if fwd_ok and bwd_ok:
            out_2d = _kernel_ep_unpack_and_unpermute(
                recv_combine,
                kernel_weights,
                pack_src_idx.astype(jnp.int32),
                pack_valid,
                unpack_slot_idx.astype(jnp.int32),
                unpack_valid,
                sorted_selected_experts.astype(jnp.int32),
                inverse_selected_experts.astype(jnp.int32),
                jnp.dtype(dtype),
            )
            return out_2d.reshape(batch_size, sequence_length, -1)

    unpacked = ep_all_to_all_unpack(
        recv_combine,
        pack_src_idx,
        pack_valid,
        unpack_slot_idx,
        unpack_valid,
        row_gather_kernel=row_gather_kernel,
    )
    return unpermute(
        unpacked,
        sorted_selected_experts,
        weights,
        batch_size=batch_size,
        sequence_length=sequence_length,
        use_custom_sort_vjp=True,
        row_gather_kernel=row_gather_kernel,
        weight_modif_fn=weight_modif_fn,
        num_experts_per_tok=num_experts_per_tok,
        dtype=dtype,
        inverse_selected_experts=inverse_selected_experts,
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
        row_gather_kernel: Gather the sorted token copies with the ejkernel row-gather kernels
            (Pallas TPU / TileLang GPU via :func:`kernel_repeat_sort_activations`; first-order reverse mode only).
            Applies with ``use_custom_sort_vjp`` and no ``scale_replicated_inputs`` on shapes the kernels run (see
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

    route_sorted = (
        _try_gpu_moe_route_sort(flatten_selected_experts, num_experts)
        if (row_gather_kernel is None or row_gather_kernel)
        else None
    )
    if route_sorted is not None:
        sorted_selected_experts, inverse_selected_experts, group_size = route_sorted
    else:
        sorted_selected_experts = jnp.argsort(flatten_selected_experts)
        inverse_selected_experts = None
        group_size = None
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
            inputs_2d,
            sorted_selected_experts,
            num_experts_per_tok,
            inverse_indices=inverse_selected_experts,
        ).astype(dtype)
    else:
        replicated_inputs_2d = jnp.repeat(inputs_2d, num_experts_per_tok, axis=0)

        # Input-scaling MoE (e.g. Llama4): scale each replicated row by its flattened (tokens, k) routing weight.
        if scale_replicated_inputs is not None:
            flattened_weights = jnp.ravel(weights)  # (tokens*k,)
            replicated_inputs_2d = scale_replicated_inputs(replicated_inputs_2d, flattened_weights)

        sorted_inputs = sort_activations(
            replicated_inputs_2d,
            sorted_selected_experts,
            use_custom_sort_vjp,
            inverse_indices=inverse_selected_experts,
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
        return (
            sorted_inputs,
            sorted_selected_experts,
            weights,
            group_size,
            sorted_experts,
            inverse_selected_experts,
        )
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
        row_gather_kernel: Unsort and combine in one ejkernel gather-sum (Pallas TPU / TileLang GPU via
            :func:`kernel_unsort_combine`; fp32 accumulation, first-order reverse mode only) instead of a sorted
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

    route_sorted = _try_gpu_moe_route_sort(expert_indices, local_expert_size)
    if route_sorted is not None:
        sorted_indices, inv_indices, _ = route_sorted
    else:
        sorted_indices = jnp.argsort(expert_indices)
        inv_indices = None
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
