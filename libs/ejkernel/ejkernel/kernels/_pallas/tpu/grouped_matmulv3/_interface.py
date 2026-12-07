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

"""Grouped Matrix Multiplication v3 for TPU using upstream-style Pallas kernels."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ...._registry import Backend, Platform, kernel_registry
from ...._xla.grouped_matmulv3._interface import (
    _active_group_sizes,
    _apply_rhs_scale_bias,
    _tail_row_mask,
    grouped_matmulv3_reference,
)
from ..grouped_matmul._pallas_impl import LutFn
from ..grouped_matmulv2._pallas_impl import grouped_matmul as back_grouped_matmul
from ..grouped_matmulv2._pallas_impl import transposed_grouped_matmul as back_tgrouped_matmul
from ._pallas_impl import TileSizes, align_to, calculate_tiling, grouped_matmulv3_pallas_impl


def _normalize_tiling(
    tiling: tuple[int, int, int] | LutFn | None,
    lhs: jax.Array,
    rhs: jax.Array,
) -> TileSizes | Callable:
    """Normalize ejkernel-style tiling spec into the v3 ``TileSizes | TileFn`` format.

    The ejkernel public API accepts ``(tm, tk, tn)`` tuples or ``LutFn``
    callables with signature ``(m, k, n) -> (tm, tk, tn) | None``.  The v3
    implementation expects either a ``TileSizes`` dataclass or a ``TileFn``
    with signature ``(dims, lhs_cfgs, rhs_cfgs, vmem_limit, fuse_act)``.
    ``None`` maps to the automatic ``calculate_tiling`` heuristic.

    Args:
        tiling: Tile spec in ejkernel format: a ``(tm, tk, tn)`` tuple, a
            ``LutFn`` callable, or ``None`` to use automatic tiling.
        lhs: LHS array (used only for type annotations; not inspected here).
        rhs: RHS array (used only for type annotations; not inspected here).

    Returns:
        A ``TileSizes`` instance or a ``TileFn`` callable compatible with
        ``grouped_matmulv3_pallas_impl``.
    """
    if tiling is None:
        return calculate_tiling
    if isinstance(tiling, tuple):
        tm, tk, tn = int(tiling[0]), int(tiling[1]), int(tiling[2])
        if tk <= 0 or tn <= 0:

            def _auto_kn_tile_fn(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act):
                auto = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
                resolved_tm = min(tm, dims.size_m) if tm > 0 else auto.tile_m
                sublane = dims.size_lhs_sublane
                if dims.size_m >= sublane:
                    resolved_tm = max(sublane, resolved_tm)
                if resolved_tm > sublane and resolved_tm % sublane != 0:
                    resolved_tm = align_to(resolved_tm, sublane)
                if resolved_tm > dims.size_m:
                    resolved_tm = (dims.size_m // sublane) * sublane if dims.size_m >= sublane else dims.size_m
                out_n = dims.size_n // 2 if fuse_act is not None else dims.size_n
                return TileSizes(
                    tile_m=resolved_tm,
                    tile_k=auto.tile_k if tk <= 0 else min(tk, dims.size_k),
                    tile_n=auto.tile_n if tn <= 0 else min(tn, out_n),
                )

            return _auto_kn_tile_fn
        return TileSizes(tile_m=tm, tile_k=tk, tile_n=tn)

    def _wrapped_tile_fn(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act):
        tile = tiling(dims.size_m, dims.size_k, dims.size_n)
        if tile is None:
            return calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
        return TileSizes(tile_m=int(tile[0]), tile_k=int(tile[1]), tile_n=int(tile[2]))

    return _wrapped_tile_fn


def _call_grouped_matmulv3(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int] | LutFn | None,
    group_offset: jax.Array | None,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    transpose_rhs: bool,
    interpret: bool,
    precision: jax.lax.PrecisionLike,
    fuse_act: str | None = None,
    zero_initialize: bool = True,
    fuse_act_params: tuple[float, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Run the v3 Pallas kernel and return the output and the pre-processed RHS."""
    del precision
    rhs_prepped = rhs.swapaxes(1, 2) if transpose_rhs else rhs
    out = grouped_matmulv3_pallas_impl(
        lhs=lhs,
        rhs=rhs_prepped,
        group_sizes=group_sizes,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_offset=group_offset,
        tile_info=_normalize_tiling(tiling, lhs, rhs_prepped),
        preferred_element_type=preferred_element_type,
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        fuse_act_params=fuse_act_params,
        interpret=interpret,
    )
    return out, rhs_prepped


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 9, 10, 11, 12, 13, 14))
def _grouped_matmulv3_core(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int] | LutFn | None,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    transpose_rhs: bool,
    interpret: bool,
    precision: jax.lax.PrecisionLike,
    fuse_act: str | None = None,
    zero_initialize: bool = True,
    fuse_act_params: tuple[float, ...] = (),
) -> jax.Array:
    """Custom-VJP wrapper for the v3 grouped matmul."""
    out, _ = _call_grouped_matmulv3(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        rhs_scale,
        rhs_bias,
        transpose_rhs,
        interpret,
        precision,
        fuse_act=fuse_act,
        zero_initialize=zero_initialize,
        fuse_act_params=fuse_act_params,
    )
    return out if existing_out is None else out + existing_out


def _grouped_matmulv3_fwd(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int] | LutFn | None,
    group_offset: jax.Array | None,
    existing_out: jax.Array | None,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    transpose_rhs: bool,
    interpret: bool,
    precision: jax.lax.PrecisionLike,
    fuse_act: str | None = None,
    zero_initialize: bool = True,
    fuse_act_params: tuple[float, ...] = (),
):
    """Forward rule for the v3 grouped matmul custom VJP."""
    out, rhs_prepped = _call_grouped_matmulv3(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        rhs_scale,
        rhs_bias,
        transpose_rhs,
        interpret,
        precision,
        fuse_act=fuse_act,
        zero_initialize=zero_initialize,
        fuse_act_params=fuse_act_params,
    )
    if existing_out is not None:
        out = out + existing_out
    return out, (
        lhs,
        rhs,
        rhs_prepped,
        group_sizes,
        group_offset,
        rhs_scale,
        rhs_bias,
        rhs.shape[0],
        existing_out is not None,
    )


def _grouped_matmulv3_bwd(
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int] | LutFn | None,
    transpose_rhs: bool,
    interpret: bool,
    precision: jax.lax.PrecisionLike,
    fuse_act: str | None,
    zero_initialize: bool,
    fuse_act_params: tuple[float, ...],
    residual,
    grad: jax.Array,
):
    """Backward rule for the v3 grouped matmul custom VJP."""
    del zero_initialize
    (
        lhs,
        rhs,
        rhs_prepped,
        group_sizes,
        group_offset,
        rhs_scale,
        rhs_bias,
        num_actual_groups,
        has_existing_out,
    ) = residual

    if fuse_act is not None:
        _, pullback = jax.vjp(
            lambda lhs_, rhs_, scale_, bias_: grouped_matmulv3_reference(
                lhs_,
                rhs_,
                group_sizes,
                preferred_element_type,
                tiling,
                group_offset,
                None,
                scale_,
                bias_,
                transpose_rhs,
                interpret,
                precision,
                fuse_act=fuse_act,
                fuse_act_params=fuse_act_params,
            ),
            lhs,
            rhs,
            rhs_scale,
            rhs_bias,
        )
        grad_lhs, grad_rhs, grad_rhs_scale, grad_rhs_bias = pullback(grad)
        active_sizes = _active_group_sizes(group_sizes, num_actual_groups, group_offset)
        grad_lhs = jnp.where(
            _tail_row_mask(active_sizes, lhs.shape[0])[:, None],
            grad_lhs,
            jnp.zeros((), dtype=grad_lhs.dtype),
        )
        grad_existing_out = grad if has_existing_out else None
        return grad_lhs, grad_rhs, None, None, grad_existing_out, grad_rhs_scale, grad_rhs_bias

    rhs_effective, _ = _apply_rhs_scale_bias(
        rhs,
        rhs_scale,
        None,
        transpose_rhs=transpose_rhs,
    )
    resolved_tiling = tiling if isinstance(tiling, tuple) and all(int(t) > 0 for t in tiling) else (128, 128, 128)
    grad_lhs = back_grouped_matmul(
        grad,
        rhs_effective,
        group_sizes,
        lhs[0].dtype,
        resolved_tiling,
        input_buffer_count=2,
        group_offset=group_offset,
        transpose_rhs=not transpose_rhs,
        interpret=interpret,
    )
    grad_rhs = back_tgrouped_matmul(
        lhs.swapaxes(0, 1),
        grad,
        group_sizes,
        rhs_prepped.dtype,
        resolved_tiling,
        group_offset=group_offset,
        num_actual_groups=num_actual_groups,
        interpret=interpret,
    )
    if rhs_scale is not None:
        block_size = rhs_prepped.shape[1] // rhs_scale.shape[1]
        scale = jnp.repeat(rhs_scale[:, :, 0, :], block_size, axis=1)
        grad_rhs = grad_rhs * scale.astype(grad_rhs.dtype)
    grad_rhs = grad_rhs.swapaxes(1, 2) if transpose_rhs else grad_rhs

    grad_rhs_scale = None
    grad_rhs_bias = None
    if rhs_scale is not None:
        _, pullback = jax.vjp(
            lambda scale: grouped_matmulv3_reference(
                lhs,
                rhs,
                group_sizes,
                preferred_element_type,
                tiling,
                group_offset,
                None,
                scale,
                rhs_bias,
                transpose_rhs,
                interpret,
                precision,
            ),
            rhs_scale,
        )
        (grad_rhs_scale,) = pullback(grad)
    if rhs_bias is not None:
        _, pullback = jax.vjp(
            lambda bias: grouped_matmulv3_reference(
                lhs,
                rhs,
                group_sizes,
                preferred_element_type,
                tiling,
                group_offset,
                None,
                rhs_scale,
                bias,
                transpose_rhs,
                interpret,
                precision,
            ),
            rhs_bias,
        )
        (grad_rhs_bias,) = pullback(grad)

    grad_existing_out = grad if has_existing_out else None
    return grad_lhs, grad_rhs, None, None, grad_existing_out, grad_rhs_scale, grad_rhs_bias


_grouped_matmulv3_core.defvjp(_grouped_matmulv3_fwd, _grouped_matmulv3_bwd)


@kernel_registry.register("grouped_matmulv3", Platform.PALLAS, Backend.TPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def grouped_matmulv3(
    lhs: Float[Array, "m k"],
    rhs: (
        Float[Array, "num_groups k n"]
        | Float[Array, "num_groups n k"]
        | Int[Array, "num_groups k n"]
        | Int[Array, "num_groups n k"]
    ),
    group_sizes: Int[Array, "num_groups_or_shards"],
    preferred_element_type: DTypeLike = jnp.float32,
    tiling: tuple[int, int, int] | LutFn | None = (128, 128, 128),
    group_offset: Int[Array, "..."] | None = None,
    existing_out: Float[Array, "m out_n"] | None = None,
    rhs_scale: Float[Array, "num_groups num_blocks 1 n"] | None = None,
    rhs_bias: Float[Array, "num_groups 1 n"] | None = None,
    transpose_rhs: bool = False,
    interpret: bool = False,
    precision: jax.lax.PrecisionLike = jax.lax.Precision.DEFAULT,
    fuse_act: str | None = None,
    zero_initialize: bool = True,
    fuse_act_params: tuple[float, ...] = (),
) -> Float[Array, "m out_n"]:
    """Grouped Matrix Multiplication v3 on TPU using the upstream emit_pipeline kernel.

    Performs the same per-group batched matmul as v1/v2 but with the v3 kernel
    that uses ``pltpu.emit_pipeline`` for pipelined execution, metadata-driven
    tile scheduling, and optional fused per-group RHS scale / bias for
    quantised weight formats.

    For each group ``i`` with token slice ``[s_i, s_i + g_i)``:

    .. code-block::

        out[s_i:s_i+g_i, :] = lhs[s_i:s_i+g_i, :] @ rhs_effective[i, :, :]

    where ``rhs_effective`` is derived from ``rhs``, ``rhs_scale``, and
    ``rhs_bias`` via ``_apply_rhs_scale_bias``.

    Args:
        lhs: Token features ``[m, k]``.
        rhs: Per-group weight tensor ``[num_groups, k, n]``, or
            ``[num_groups, n, k]`` when ``transpose_rhs=True``.
        group_sizes: Number of tokens per group, shape ``[num_groups_or_shards]``,
            dtype int32.
        preferred_element_type: Output dtype.  Defaults to float32.
        tiling: ``(tm, tk, tn)`` tile sizes, or a ``LutFn`` callable with
            signature ``(m, k, n) -> (tm, tk, tn) | None``.  ``None`` falls
            back to the v3 automatic tiling heuristic (``calculate_tiling``).
        group_offset: Scalar array giving the first active group index for
            sharded execution.  Defaults to 0.
        existing_out: If provided, the kernel output is added to this array
            element-wise before returning.  Shape ``[m, n]``.
        rhs_scale: Optional per-group block-wise scale tensor
            ``[num_groups, num_blocks, 1, n]``.  Used for quantised weights.
        rhs_bias: Optional per-group additive bias ``[num_groups, 1, n]``.
            Applied after scaling on the last k-step.
        transpose_rhs: If True, ``rhs`` has shape ``[num_groups, n, k]`` and
            the last two dimensions are swapped before the kernel runs.
        interpret: Run the Pallas kernel in interpreter mode for debugging.
            Significantly slower; do not use in production.
        precision: JAX precision hint.  Currently ignored by the v3 kernel
            (the kernel always computes in the dtype implied by the inputs and
            ``preferred_element_type``).
        fuse_act: Optional fused gated activation name (``"silu"``, ``"gelu"``,
            ``"swigluoai"``, or ``"situ"``).
        zero_initialize: Zero output rows outside the active group range.
        fuse_act_params: Optional tuple of float parameters for parameterized
            fused activations (e.g. ``(beta, linear_beta)`` for ``"situ"``).

    Returns:
        Output tensor ``[m, n]`` of dtype ``preferred_element_type``.

    Note:
        - The backward pass falls back to the v2 Pallas kernel for ``grad_lhs``
          and ``grad_rhs``.  Gradients for ``rhs_scale`` and ``rhs_bias`` are
          computed via a full reference re-run through ``grouped_matmulv3_reference``
          which is slower.
        - ``precision`` is accepted but has no effect; pass it for API
          compatibility only.
    """
    preferred_element_type = jnp.dtype(preferred_element_type) if preferred_element_type is not None else None
    normalized_params = tuple(float(p) for p in fuse_act_params)
    return _grouped_matmulv3_core(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        existing_out,
        rhs_scale,
        rhs_bias,
        transpose_rhs,
        interpret,
        precision,
        fuse_act,
        zero_initialize,
        normalized_params,
    )


__all__ = ("grouped_matmulv3",)
