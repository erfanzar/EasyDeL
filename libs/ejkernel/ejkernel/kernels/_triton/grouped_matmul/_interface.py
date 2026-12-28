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

"""Grouped matrix multiplication public interface for the Triton GPU backend.

Registers the ``Platform.TRITON`` / ``Backend.GPU`` kernel with
``priority=100`` (the NVIDIA GPU auto-dispatch default for ``grouped_matmul``)
matching the exact signature of
:func:`ejkernel.kernels._xla.grouped_matmul.grouped_matmul` plus an optional
fused activation epilogue ``fuse_act``. Unsupported dtypes or degenerate shapes
fall back cleanly to the XLA implementation.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._triton_impl_bwd import grouped_matmul_triton
from ._triton_impl_fwd import (
    _SUPPORTED_DTYPES,
    _apply_fuse_act_jax,
    _normalize_fuse_act,
    _resolve_tiling_hint,
    _use_ieee_dot,
)

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]


@kernel_registry.register("grouped_matmul", Platform.TRITON, Backend.GPU, priority=100)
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
    """Grouped Matrix Multiplication using a tile-scheduled Triton GPU kernel.

    Computes per-group matrix products for each active group ``g``:
        ``out[start_g:end_g, :] = lhs[start_g:end_g, :] @ rhs[g, :, :]``
    (or with ``rhs[g].T`` when ``transpose_rhs=True``), optionally applying a
    fused FP32 activation epilogue (``"relu2"``, ``"silu"``, ``"gelu"``,
    ``"swiglu"``, or ``"geglu"``), with full forward and backward (``dlhs``,
    ``drhs``, ``dexisting_out``) support via ``jax.custom_vjp``.

    Args:
        lhs: Left-hand side matrix of shape ``[m, k]``.
        rhs: Per-group weight matrices of shape ``[num_groups, k, n]`` (or
            ``[num_groups, n, k]`` when ``transpose_rhs=True``).
        group_sizes: Per-group row counts of shape ``[num_groups_or_shards]``.
        preferred_element_type: Output dtype. Defaults to ``float32``.
        tiling: Optional ``(tm, tk, tn)`` tile-size hint, a ``LutFn`` callable
            ``(m, k, n) -> (tm, tk, tn) | None``, or ``None`` for adaptive
            tile selection.
        group_offset: Optional scalar (0-D) or 1-D starting index into
            ``group_sizes`` for sharded expert execution.
        existing_out: Optional ``[m, out_n]`` tensor added to the output.
        transpose_rhs: If ``True``, ``rhs`` is stored as ``[num_groups, n, k]``.
        interpret: Accepted for API compatibility; ignored by Triton.
        precision: JAX ``lax.Precision`` controlling FP32 dot precision.
        fuse_act: Optional fused activation epilogue: ``None``, ``"relu2"``,
            ``"silu"``, ``"gelu"``, ``"swiglu"``, or ``"geglu"``.

    Returns:
        Output matrix of shape ``[m, out_n]`` with dtype ``preferred_element_type``
        (``out_n == n // 2`` for gated activations, else ``n``).
    """
    _ = interpret
    out_dtype = jnp.dtype(preferred_element_type) if preferred_element_type is not None else lhs.dtype
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])

    canonical_act, _, is_gated = _normalize_fuse_act(fuse_act)
    if is_gated and (n % 2) != 0:
        raise ValueError(f"Gated fuse_act={canonical_act!r} requires even RHS output dim, got n={n}.")
    out_n = n // 2 if is_gated else n
    if existing_out is not None and tuple(existing_out.shape) != (m, out_n):
        raise ValueError(f"existing_out must have shape ({m}, {out_n}), got {existing_out.shape}.")

    if (
        m <= 0
        or k <= 0
        or n <= 0
        or num_groups <= 0
        or num_groups > 65535
        or int(group_sizes.shape[0]) < num_groups
        or lhs.dtype not in _SUPPORTED_DTYPES
        or rhs.dtype != lhs.dtype
        or out_dtype not in _SUPPORTED_DTYPES
        or (existing_out is not None and existing_out.dtype not in _SUPPORTED_DTYPES)
    ):
        reference = kernel_registry.get("grouped_matmul", platform=Platform.XLA, backend=Backend.ANY)
        if canonical_act is None:
            return reference(
                lhs,
                rhs,
                group_sizes,
                preferred_element_type=preferred_element_type,
                tiling=tiling,
                group_offset=group_offset,
                existing_out=existing_out,
                transpose_rhs=transpose_rhs,
                interpret=interpret,
                precision=precision,
            )
        raw = reference(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=jnp.float32,
            tiling=tiling,
            group_offset=group_offset,
            existing_out=None,
            transpose_rhs=transpose_rhs,
            interpret=interpret,
            precision=precision,
        )
        out = _apply_fuse_act_jax(raw, canonical_act).astype(out_dtype)
        if existing_out is not None:
            out = (out.astype(jnp.float32) + existing_out.astype(out_dtype).astype(jnp.float32)).astype(out_dtype)
        return out

    resolved_tiling = _resolve_tiling_hint(tiling, m, k, n)
    use_ieee_dot = _use_ieee_dot(lhs.dtype, precision)
    return grouped_matmul_triton(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=out_dtype,
        tiling=resolved_tiling,
        group_offset=group_offset,
        existing_out=existing_out,
        transpose_rhs=bool(transpose_rhs),
        use_ieee_dot=use_ieee_dot,
        fuse_act=canonical_act,
    )


__all__ = ("grouped_matmul",)
