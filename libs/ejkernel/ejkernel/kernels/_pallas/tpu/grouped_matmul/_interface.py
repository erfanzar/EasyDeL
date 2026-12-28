# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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


"""Grouped Matrix Multiplication for TPU using Pallas kernels.

This module provides a TPU-optimized implementation of grouped matrix multiplication
for efficient Mixture of Experts (MoE) computations and similar routing-based
operations. It performs batched matrix multiplications where different row slices
of the input are multiplied with different weight matrices.

Grouped matrix multiplication is essential for:
1. Mixture of Experts (MoE) layers in transformers
2. Efficient routing-based computations
3. Sparse expert models where different groups use different weights
4. High-throughput batched linear layers with variable group sizes

Key Features:
    - Custom VJP: Explicit forward and backward passes for efficient gradients
    - Flexible tiling: Configurable or auto-tuned tile dimensions
    - Group offsetting: Support for sharded/distributed computation
    - RHS transposition: Handle different weight layouts
    - Accumulation: Support for incremental output accumulation
    - Interpret mode: Debug mode for kernel development

Mathematical Operation:
    For each group i with size g_i starting at position s_i:
        out[s_i:s_i+g_i, :] = lhs[s_i:s_i+g_i, :] @ rhs[i, :, :]

    This effectively performs N separate matrix multiplications where each
    group's rows are multiplied with a group-specific weight matrix.

TPU Optimizations:
    - Tiles sized to match TPU's Matrix Multiply Units (typically 128x128)
    - VMEM scratch space for accumulation to minimize HBM traffic
    - Prefetch scheduling for hiding memory latency
    - Efficient masking for partial tiles at group boundaries
    - Custom VJP avoids inefficient generic gradient computation

Example:
    >>> import jax.numpy as jnp
    >>> from ejkernel.kernels._pallas.tpu.grouped_matmul import grouped_matmul
    >>>
    >>> # MoE-style computation: 3 experts, variable tokens per expert
    >>> total_tokens, hidden_dim, expert_dim = 300, 64, 32
    >>> num_experts = 3
    >>>
    >>> lhs = jnp.ones((total_tokens, hidden_dim))  # Token features
    >>> rhs = jnp.ones((num_experts, hidden_dim, expert_dim))  # Expert weights
    >>> group_sizes = jnp.array([100, 150, 50], dtype=jnp.int32)  # Tokens per expert
    >>>
    >>> # Each expert processes its assigned tokens
    >>> result = grouped_matmul(lhs, rhs, group_sizes)
    >>> assert result.shape == (total_tokens, expert_dim)

Reference:
    GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding
    https://arxiv.org/abs/2006.16668
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ...._registry import Backend, Platform, kernel_registry
from ._pallas_impl import LutFn
from ._pallas_impl import grouped_matmul as back_grouped_matmul
from ._pallas_impl import transposed_grouped_matmul as back_tgrouped_matmul

# Index 9 is ``vmem_limit_bytes``: custom_vjp binds every default, so each trailing static parameter of the impl
# must be listed here and accepted by both rules.
_back_grouped_matmul = jax.custom_vjp(back_grouped_matmul, nondiff_argnums=(3, 4, 7, 8, 9))


def _grouped_matmul_fwd(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: jnp.ndarray,
    preferred_element_type: DTypeLike = jnp.float32,
    tiling: tuple[int, int, int] = (128, 128, 128),
    group_offset: jnp.ndarray | None = None,
    existing_out: jnp.ndarray | None = None,
    transpose_rhs: bool = False,
    interpret: bool = False,
    vmem_limit_bytes: int | None = None,
) -> tuple[
    jnp.ndarray,
    tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray | None, int],
]:
    """Forward pass for grouped matrix multiplication with custom VJP.

    Computes the grouped matrix multiplication and saves necessary tensors
    for the backward pass. This function is called during the forward pass
    of automatic differentiation.

    Args:
        lhs: Left-hand side matrix of shape [m, k].
        rhs: Right-hand side tensor of shape [num_groups, k, n] or
            [num_groups, n, k] if transpose_rhs is True.
        group_sizes: Array of group sizes with shape [num_groups], dtype int32.
            Each element specifies the number of rows from lhs for that group.
        preferred_element_type: Output dtype, defaults to float32.
        tiling: Tile dimensions (tm, tk, tn) for kernel execution.
        group_offset: Starting group index for computation (for sharding).
        existing_out: Optional existing output array to accumulate into.
        transpose_rhs: Whether to transpose the last two dimensions of rhs.
        interpret: Whether to run in interpret mode for debugging.
        vmem_limit_bytes: Scoped-VMEM limit of the kernels (``None``: Mosaic's default).

    Returns:
        Tuple of:
            - out: Result of grouped matmul with shape [m, n]
            - residual: Tuple of tensors needed for backward pass
                (lhs, rhs, group_sizes, group_offset, num_groups)
    """
    out = back_grouped_matmul(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        existing_out,
        transpose_rhs=transpose_rhs,
        interpret=interpret,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    return out, (lhs, rhs, group_sizes, group_offset, rhs.shape[0])


def _resolve_bwd_lhs_tiling(
    tiling: tuple[int, int, int] | LutFn,
    *,
    k_bwd: int,
    n_bwd: int,
) -> tuple[int, int, int] | LutFn:
    """Keep both Megacore TensorCores busy when backward swaps K and N.

    ``grouped_matmul`` parallelizes its grid over ``tiles_n = ceil(n / tn)``.
    When a wide-output projection (e.g. MoE down ``[E, 1152, 2304]``) runs
    ``grad_lhs``, K and N swap (``k_bwd = 2304, n_bwd = 1152``); reusing the
    forward ``tn = 1152`` leaves ``tiles_n = 1`` so the second Megacore
    TensorCore sits idle. Splitting ``tn`` across 2 128-lane-aligned tiles
    restores full 2-core utilization (1.6x-1.8x faster on TPU v5p) and
    widening ``tk`` to ``k_bwd`` when VMEM allows avoids an extra K pass.
    """
    if callable(tiling):
        return tiling
    tm, tk, tn = (int(t) for t in tiling)
    if tn <= 0 or n_bwd < 256:
        return tiling
    tiles_n = -(-n_bwd // tn)
    if tiles_n != 1:
        return tiling
    tn_bwd = ((-(-n_bwd // 2) + 127) // 128) * 128
    tk_bwd = k_bwd if (k_bwd % 128 == 0 and k_bwd <= 2 * tk and (tm + tn_bwd) * k_bwd <= 2_097_152) else tk
    return (tm, tk_bwd, tn_bwd)


def _grouped_matmul_bwd(
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int],
    transpose_rhs: bool,
    interpret: bool,
    vmem_limit_bytes: int | None,
    residual: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray | None, int],
    grad: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, None, None, jnp.ndarray]:
    """Backward pass for grouped matrix multiplication with custom VJP.

    Computes gradients with respect to lhs and rhs using the gradient of the
    output and saved tensors from the forward pass. This function is called
    during the backward pass of automatic differentiation.

    Args:
        preferred_element_type: Output dtype (unused in backward).
        tiling: Tile dimensions (tm, tk, tn) for kernel execution.
        transpose_rhs: Whether rhs was transposed in forward pass.
        interpret: Whether to run in interpret mode for debugging.
        vmem_limit_bytes: Scoped-VMEM limit of the backward kernels (``None``: Mosaic's default).
        residual: Saved tensors from forward pass containing
            (lhs, rhs, group_sizes, group_offset, num_actual_groups).
        grad: Gradient of the loss with respect to the output, shape [m, n].

    Returns:
        Tuple of gradients:
            - grad_lhs: Gradient w.r.t. lhs, shape [m, k]
            - grad_rhs: Gradient w.r.t. rhs, same shape as original rhs
            - None: Placeholder for group_sizes gradient (non-differentiable)
            - None: Placeholder for group_offset gradient (non-differentiable)
            - grad: Pass-through gradient for existing_out
    """

    del preferred_element_type
    lhs, rhs, group_sizes, group_offset, num_actual_groups = residual
    lhs_tiling = _resolve_bwd_lhs_tiling(tiling, k_bwd=int(grad.shape[1]), n_bwd=int(lhs.shape[1]))
    grad_lhs = back_grouped_matmul(
        grad,
        rhs,
        group_sizes,
        lhs[0].dtype,
        lhs_tiling,
        group_offset,
        transpose_rhs=not transpose_rhs,
        interpret=interpret,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    grad_rhs = back_tgrouped_matmul(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        rhs.dtype,
        tiling,
        group_offset,
        num_actual_groups,
        interpret=interpret,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    grad_rhs = grad_rhs.swapaxes(1, 2) if transpose_rhs else grad_rhs
    return grad_lhs, grad_rhs, None, None, grad


_back_grouped_matmul.defvjp(_grouped_matmul_fwd, _grouped_matmul_bwd)


@kernel_registry.register("grouped_matmul", Platform.PALLAS, Backend.TPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def grouped_matmul(
    lhs: Float[Array, "m k"],
    rhs: Float[Array, "num_groups k n"] | Float[Array, "num_groups n k"],
    group_sizes: Int[Array, "num_groups_or_shards"],
    preferred_element_type: DTypeLike = jnp.float32,
    tiling: tuple[int, int, int] | LutFn | None = (128, 128, 128),
    group_offset: Int[Array, "..."] | None = None,
    existing_out: Float[Array, "m out_n"] | None = None,
    transpose_rhs: bool = False,
    interpret: bool = False,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
    fuse_act: str | None = None,
) -> Float[Array, "m out_n"]:
    """Grouped Matrix Multiplication: Compute separate matrix products for each group.

    This function performs grouped matrix multiplication where different row slices of
    the left-hand side matrix are multiplied with different matrices from the right-hand
    side tensor. Mathematically, for each group i:
        out[start_i:end_i, :] = lhs[start_i:end_i, :] @ rhs[i, :, :]
    where start_i and end_i are determined by group_sizes.

    The implementation uses Pallas to generate efficient TPU kernels that:
    - Process multiple groups in a single kernel launch
    - Handle groups that don't align with tile boundaries
    - Support incremental accumulation for memory efficiency
    - Optimize memory access patterns for TPU's memory hierarchy

    Args:
        lhs: Left-hand side matrix of shape [m, k] where m is the total number
            of rows across all groups and k is the inner dimension.
        rhs: Right-hand side tensor of shape [num_groups, k, n] containing a
            separate matrix for each group. Can be transposed if transpose_rhs=True.
        group_sizes: 1D array of shape [num_groups] with int32 dtype. Each element
            specifies the number of rows in lhs belonging to that group.
            Must sum to m (first dimension of lhs).
        preferred_element_type: Output dtype. Defaults to float32. The kernel uses
            float32 for accumulation regardless, then casts to this type.
        tiling: Tile sizes as (tm, tk, tn) tuple, or a callable that returns tile
            sizes based on problem dimensions. Typical TPU tiles are 128x128.
            The callable signature is (m, k, n) -> (tm, tk, tn) | None.
        group_offset: Starting group index for sharded execution. Defaults to 0.
            Useful when distributing groups across multiple devices.
        existing_out: Optional pre-existing output tensor to accumulate into.
            Must have shape [m, n] and dtype matching preferred_element_type.
            Enables incremental computation and memory reuse.
        transpose_rhs: If True, expects rhs shape [num_groups, n, k] and transposes
            during multiplication. Useful for certain memory layouts.
        interpret: Run kernel in interpret mode for debugging. Slower but provides
            better error messages and doesn't require compilation.

    Returns:
        Output matrix of shape [m, n] containing the concatenated results of all
        group matrix multiplications.

    Algorithm Overview:
        1. Validate inputs and determine computation parameters
        2. Create group metadata for efficient tile-to-group mapping
        3. Define Pallas kernel that:
           - Loads tiles from lhs and group-specific slices from rhs
           - Accumulates partial products in on-chip memory
           - Masks and stores results respecting group boundaries
        4. Launch kernel with appropriate grid dimensions
        5. Zero unprocessed regions if doing partial computation

    TPU Optimizations:
        - Tiles sized to match TPU's Matrix Multiply Units (typically 128x128)
        - Prefetch scheduling for hiding memory latency
        - VMEM scratch space for accumulation to minimize HBM traffic
        - Efficient masking for partial tiles using TPU's predication
        - Dimension semantics hints for XLA compiler optimization

    Example:
        >>>
        >>> lhs = jnp.randn(300, 64)
        >>> rhs = jnp.randn(3, 64, 32)
        >>> group_sizes = jnp.array([100, 150, 50], dtype=jnp.int32)
        >>> result = grouped_matmul(lhs, rhs, group_sizes)

    Notes:
        - The k dimension can have partial tiles (handled via masking)
        - The m dimension must be divisible by tm for correctness
        - Empty groups (size 0) are skipped for efficiency
        - Cost estimation helps XLA make scheduling decisions
    """
    if fuse_act is not None:
        raise NotImplementedError(f"fuse_act={fuse_act!r} is not supported by TPU Pallas grouped_matmul.")
    return _back_grouped_matmul(
        lhs=lhs,
        rhs=rhs,
        group_sizes=group_sizes,
        preferred_element_type=preferred_element_type,
        tiling=tiling if tiling is not None else (128, 128, 128),
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=transpose_rhs,
        interpret=interpret,
    )
