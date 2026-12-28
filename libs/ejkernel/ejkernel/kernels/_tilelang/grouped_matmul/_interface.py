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

"""Tile-lang grouped matmul (v1 + v2).

``grouped_matmulv2`` has the same numerics as v1 in the XLA reference —
both register against the active-tile Tensor-Core TileLang implementation.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from ._impl import grouped_matmul_trainable_tilelang

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]

_SUPPORTED_OUT_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})


def _resolve_tiling(tiling, m: int, k: int, n: int) -> tuple[int, int, int]:
    """Extract ``(block_m, block_n, block_k)`` from a ``(tm, tk, tn)`` hint or ``LutFn``.

    Treats ``None`` and the TPU default ``(128, 128, 128)`` as ``(0, 0, 0)`` so
    the Blackwell tile selector chooses optimal GPU tiles adaptively.
    """
    if callable(tiling):
        tiling = tiling(m, k, n)
    if isinstance(tiling, (tuple, list)) and len(tiling) == 3 and all(v is not None for v in tiling):
        tm, tk, tn = int(tiling[0]), int(tiling[1]), int(tiling[2])
        if tm > 0 and tk > 0 and tn > 0 and (tm, tk, tn) != (128, 128, 128):
            return tm, tn, tk
    return 0, 0, 0


def _check_common_options(preferred_element_type, interpret, precision):
    """Validate options that apply to both ``grouped_matmul`` and ``grouped_matmulv2``.

    Args:
        preferred_element_type: Output dtype (float16, bfloat16, float32, or None).
        interpret: Must be ``False``; interpreted mode is not supported.
        precision: Must be ``None`` or ``jax.lax.Precision.DEFAULT``.

    Raises:
        EjkernelRuntimeError: If any unsupported option is passed.
    """
    if preferred_element_type is not None and jnp.dtype(preferred_element_type) not in _SUPPORTED_OUT_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmul supports float16/bfloat16/float32 outputs, got {preferred_element_type}."
        )
    if interpret:
        raise EjkernelRuntimeError("tile-lang grouped_matmul does not support interpret=True.")
    if precision not in (None, jax.lax.Precision.DEFAULT):
        raise EjkernelRuntimeError("tile-lang grouped_matmul does not yet support custom precision.")


def _impl(
    lhs,
    rhs,
    group_sizes,
    preferred_element_type,
    tiling,
    group_offset,
    existing_out,
    transpose_rhs,
    fuse_act=None,
):
    """Resolve ``(tm, tk, tn)`` tiling and dispatch to the active-tile trainable kernel."""
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    bm, bn, bk = _resolve_tiling(tiling, m, k, n)
    return grouped_matmul_trainable_tilelang(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=preferred_element_type,
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=transpose_rhs,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        fuse_act=fuse_act,
    )


@kernel_registry.register("grouped_matmul", Platform.TILELANG, Backend.GPU)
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
    """Compute a grouped matrix multiplication on GPU via active-tile TileLang.

    Computes ``out[g_rows] = lhs[g_rows] @ rhs[g]`` (or with ``rhs[g].T`` when
    ``transpose_rhs=True``) for each active group ``g`` using an on-device
    active-tile schedule and Blackwell/Hopper Tensor-Core GEMMs for both forward
    and backward (``dlhs``, ``drhs``, ``dexisting_out``).

    Args:
        lhs: ``[m, k]`` activation matrix (float16, bfloat16, or float32).
        rhs: ``[num_groups, k, n]`` weight matrix, or
            ``[num_groups, n, k]`` when ``transpose_rhs=True``.
        group_sizes: ``[num_groups]`` or ``[num_shards]`` int32 vector of
            per-group row counts.
        preferred_element_type: Output dtype (float16, bfloat16, or float32).
        tiling: Optional ``(tm, tk, tn)`` tile-size hint, ``LutFn`` callable, or
            ``None`` for adaptive Blackwell tile selection.
        group_offset: Optional int32 scalar or 1-D vector used to index into
            ``group_sizes`` when operating on a shard.
        existing_out: Optional ``[m, out_n]`` tensor accumulated into the output.
        transpose_rhs: If ``True``, ``rhs`` is interpreted as
            ``[num_groups, n, k]`` instead of ``[num_groups, k, n]``.
        interpret: Must be ``False``; not supported by this backend.
        precision: Must be ``None`` or ``jax.lax.Precision.DEFAULT``.
        fuse_act: Optional fused activation epilogue (``"relu2"``, ``"silu"``,
            ``"gelu"``, ``"swiglu"``, ``"geglu"``).

    Returns:
        ``[m, out_n]`` output tensor in ``preferred_element_type``.

    Raises:
        EjkernelRuntimeError: If unsupported options are passed.
    """
    _check_common_options(preferred_element_type, interpret, precision)
    return _impl(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        existing_out,
        transpose_rhs,
        fuse_act=fuse_act,
    )


@kernel_registry.register("grouped_matmulv2", Platform.TILELANG, Backend.GPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def grouped_matmulv2(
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
    """Grouped matrix multiplication v2 — identical active-tile kernel to v1.

    See :func:`grouped_matmul` for full argument documentation.
    """
    _check_common_options(preferred_element_type, interpret, precision)
    return _impl(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type,
        tiling,
        group_offset,
        existing_out,
        transpose_rhs,
        fuse_act=fuse_act,
    )


__all__ = ["grouped_matmul", "grouped_matmulv2"]
