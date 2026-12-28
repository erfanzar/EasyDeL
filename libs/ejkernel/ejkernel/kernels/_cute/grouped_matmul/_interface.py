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

"""Grouped matrix multiplication public interface for the CuTe DSL GPU backend.

Registers the ``Platform.CUTE`` / ``Backend.GPU`` kernel with ``priority=200``
for Blackwell SM100+ persistent ``tcgen05`` BF16 grouped matmul (forward,
``dlhs``, and ``drhs`` via ``jax.custom_vjp``). Direct calls that fall outside
the native Blackwell fast path (non-Blackwell GPUs, FP16/FP32 dtypes, gated
activations, ``existing_out``, ``group_offset``, unaligned ``K``/``N``, or tiny
``m < 128``) delegate cleanly to Triton on GPU or XLA otherwise.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._cute_impl_bwd import grouped_matmul_cute
from ._cute_impl_fwd import _apply_fuse_act_jax, _resolve_tiling_hint
from ._cute_kernels import _normalize_cute_fuse_act, is_cute_grouped_matmul_eligible

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]


def _delegate_fallback(
    lhs: Array,
    rhs: Array,
    group_sizes: Array,
    *,
    preferred_element_type: DTypeLike,
    tiling: tuple[int, int, int] | LutFn | None,
    group_offset: Array | None,
    existing_out: Array | None,
    transpose_rhs: bool,
    interpret: bool,
    precision: jax.lax.PrecisionLike,
    canonical_act: str | None,
    out_dtype: jnp.dtype,
) -> Array:
    """Delegate non-fast-path calls to Triton on GPU when available, else XLA."""
    if jax.default_backend() == "gpu":
        try:
            triton_impl = kernel_registry.get("grouped_matmul", platform=Platform.TRITON, backend=Backend.GPU)
            return triton_impl(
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
                fuse_act=canonical_act,
            )
        except Exception:
            pass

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


@kernel_registry.register("grouped_matmul", Platform.CUTE, Backend.GPU, priority=200)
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
    """Grouped Matrix Multiplication using Blackwell SM100+ CUTLASS CuTe DSL kernels.

    Computes per-group matrix products for each active group ``g``:
        ``out[start_g:end_g, :] = lhs[start_g:end_g, :] @ rhs[g, :, :]``
    (or with ``rhs[g].T`` when ``transpose_rhs=True``), optionally applying a
    fused FP32 epilogue activation (``"relu2"``, ``"silu"``, or ``"gelu"``),
    with full forward and backward (``dlhs`` and ``drhs``) support via
    ``jax.custom_vjp``. Calls outside the Blackwell BF16 fast path delegate
    cleanly to Triton on GPU or XLA otherwise.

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
        interpret: Accepted for API compatibility; triggers fallback when True.
        precision: JAX ``lax.Precision`` controlling matmul precision.
        fuse_act: Optional fused activation epilogue: ``None``, ``"relu2"``,
            ``"silu"``, ``"gelu"``, ``"swiglu"``, or ``"geglu"``.

    Returns:
        Output matrix of shape ``[m, out_n]`` with dtype ``preferred_element_type``
        (``out_n == n // 2`` for gated activations, else ``n``).
    """
    out_dtype = jnp.dtype(preferred_element_type) if preferred_element_type is not None else lhs.dtype
    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    num_groups = int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])

    canonical_act, _, is_gated = _normalize_cute_fuse_act(fuse_act)
    if is_gated and (n % 2) != 0:
        raise ValueError(f"Gated fuse_act={canonical_act!r} requires even RHS output dim, got n={n}.")
    out_n = n // 2 if is_gated else n
    if existing_out is not None and tuple(existing_out.shape) != (m, out_n):
        raise ValueError(f"existing_out must have shape ({m}, {out_n}), got {existing_out.shape}.")

    if not is_cute_grouped_matmul_eligible(
        m,
        k,
        n,
        num_groups,
        int(group_sizes.shape[0]),
        lhs.dtype,
        rhs.dtype,
        out_dtype,
        fuse_act=canonical_act,
        existing_out=existing_out,
        group_offset=group_offset,
        precision=precision,
        interpret=interpret,
        require_large_m=False,
    ):
        return _delegate_fallback(
            lhs,
            rhs,
            group_sizes,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            group_offset=group_offset,
            existing_out=existing_out,
            transpose_rhs=bool(transpose_rhs),
            interpret=bool(interpret),
            precision=precision,
            canonical_act=canonical_act,
            out_dtype=out_dtype,
        )

    # Default interface sentinel (128, 128, 128) selects the adaptive Blackwell tile policy.
    resolved_tiling = None if tiling == (128, 128, 128) else _resolve_tiling_hint(tiling, m, k, n)
    return grouped_matmul_cute(
        lhs,
        rhs,
        group_sizes,
        tiling=resolved_tiling,
        transpose_rhs=bool(transpose_rhs),
        fuse_act=canonical_act,
    )


__all__ = ("grouped_matmul",)
