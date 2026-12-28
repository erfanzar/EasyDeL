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

"""Tile-lang grouped matmul v3."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ejkernel.errors import EjkernelRuntimeError

from ..._registry import Backend, Platform, kernel_registry
from ._impl import grouped_matmulv3_tilelang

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


def _check_common_options(
    preferred_element_type,
    group_offset,
    interpret,
    precision,
    fuse_act,
    zero_initialize,
    fuse_act_params,
):
    """Validate the options specific to ``grouped_matmulv3``.

    Args:
        preferred_element_type: Output dtype (float16, bfloat16, float32, or None).
        group_offset: Accepted for API compatibility; validated in the impl layer.
        interpret: Must be ``False``; interpreted mode is not supported.
        precision: Must be ``None`` or ``jax.lax.Precision.DEFAULT``.
        fuse_act: Must be ``None``; fused gated activations are not yet
            supported by the TileLang backend.
        zero_initialize: Must be ``True``; skipping output zero-initialization
            is not supported by the TileLang backend.
        fuse_act_params: Must be empty; parameterized fused activations are not
            yet supported by the TileLang backend.

    Raises:
        EjkernelRuntimeError: If any unsupported option is passed.
    """
    _ = group_offset
    if preferred_element_type is not None and jnp.dtype(preferred_element_type) not in _SUPPORTED_OUT_DTYPES:
        raise EjkernelRuntimeError(
            f"tile-lang grouped_matmulv3 supports float16/bfloat16/float32 outputs, got {preferred_element_type}."
        )
    if interpret:
        raise EjkernelRuntimeError("tile-lang grouped_matmulv3 does not support interpret=True.")
    if precision not in (None, jax.lax.Precision.DEFAULT):
        raise EjkernelRuntimeError("tile-lang grouped_matmulv3 does not yet support custom precision.")
    if fuse_act is not None or bool(fuse_act_params):
        raise EjkernelRuntimeError("tile-lang grouped_matmulv3 does not yet support fuse_act.")
    if not zero_initialize:
        raise EjkernelRuntimeError("tile-lang grouped_matmulv3 requires zero_initialize=True.")


@kernel_registry.register("grouped_matmulv3", Platform.TILELANG, Backend.GPU)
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
    """Compute grouped matrix multiplication v3 on GPU via active-tile TileLang.

    Extends v1/v2 with optional block-wise weight scaling, per-group bias
    addition, and accumulation into an existing output tensor. Provides full
    native Tensor-Core forward and VJP for ``lhs``, ``rhs``, ``rhs_scale``,
    ``rhs_bias``, and ``existing_out``.

    Args:
        lhs: ``[m, k]`` activation matrix (float16, bfloat16, or float32).
        rhs: ``[num_groups, k, n]`` weight matrix, or
            ``[num_groups, n, k]`` when ``transpose_rhs=True``.
        group_sizes: ``[num_groups]`` or ``[num_shards]`` int32 row counts.
        preferred_element_type: Output dtype (float16, bfloat16, or float32).
        tiling: Optional ``(tm, tk, tn)`` tile-size hint, ``LutFn`` callable,
            or ``None`` for adaptive Blackwell tile selection.
        group_offset: Optional int32 scalar or 1-D vector used to index into
            ``group_sizes`` for shard-local operation.
        existing_out: Optional ``[m, n]`` tensor accumulated into the output.
        rhs_scale: Optional ``[num_groups, num_blocks, 1, n]`` block-wise
            per-column scale applied to ``rhs``; ``num_blocks`` must divide ``k``.
        rhs_bias: Optional ``[num_groups, 1, n]`` per-group bias added after
            the matmul.
        transpose_rhs: If ``True``, ``rhs`` is stored as ``[num_groups, n, k]``.
        interpret: Must be ``False``; not supported.
        precision: Must be ``None`` or ``jax.lax.Precision.DEFAULT``.
        fuse_act: Must be ``None``; not yet supported on TileLang.
        zero_initialize: Must be ``True`` on TileLang.
        fuse_act_params: Must be empty on TileLang.

    Returns:
        ``[m, n]`` output tensor in ``preferred_element_type``.

    Raises:
        EjkernelRuntimeError: If unsupported options are passed.
    """
    _check_common_options(
        preferred_element_type,
        group_offset,
        interpret,
        precision,
        fuse_act,
        zero_initialize,
        fuse_act_params,
    )

    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])
    bm, bn, bk = _resolve_tiling(tiling, m, k, n)

    return grouped_matmulv3_tilelang(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=preferred_element_type,
        group_offset=group_offset,
        existing_out=existing_out,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        transpose_rhs=transpose_rhs,
        block_m=bm,
        block_n=bn,
        block_k=bk,
    )


__all__ = ["grouped_matmulv3"]
