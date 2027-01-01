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

"""Grouped matrix multiplication public interface for the CuTe DSL GPU backend."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._cute_impl import _apply_fuse_act_jax, _resolve_tiling_hint, grouped_matmul_cute
from ._cute_kernels import _normalize_cute_fuse_act, is_cute_grouped_matmul_eligible

LutFn = Callable[[int, int, int], tuple[int, int, int] | None]


def _delegate_fallback(lhs, rhs, group_sizes, *, canonical_act, out_dtype, existing_out, preferred_element_type, **kw):
    """Delegate non-fast-path calls to the mandatory ``Platform.XLA`` fallback."""
    ref = kernel_registry.get("grouped_matmul", platform=Platform.XLA, backend=Backend.ANY)
    if canonical_act is None:
        return ref(lhs, rhs, group_sizes, preferred_element_type=preferred_element_type, existing_out=existing_out, **kw)
    raw = ref(lhs, rhs, group_sizes, preferred_element_type=jnp.float32, existing_out=None, **kw)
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
    """Blackwell SM100+ CUTLASS CuTe DSL grouped matmul with ``Platform.XLA`` fallback."""
    out_dtype = jnp.dtype(preferred_element_type) if preferred_element_type is not None else lhs.dtype
    m, k, num_groups = int(lhs.shape[0]), int(lhs.shape[1]), int(rhs.shape[0])
    n = int(rhs.shape[1] if transpose_rhs else rhs.shape[2])

    canonical_act, _, is_gated = _normalize_cute_fuse_act(fuse_act)
    if is_gated and (n % 2) != 0:
        raise ValueError(f"Gated fuse_act={canonical_act!r} requires even RHS output dim, got n={n}.")
    out_n = n // 2 if is_gated else n
    if existing_out is not None and tuple(existing_out.shape) != (m, out_n):
        raise ValueError(f"existing_out must have shape ({m}, {out_n}), got {existing_out.shape}.")

    common = dict(group_offset=group_offset, existing_out=existing_out, precision=precision, interpret=bool(interpret))
    if not is_cute_grouped_matmul_eligible(
        m, k, n, num_groups, int(group_sizes.shape[0]), lhs.dtype, rhs.dtype, out_dtype, fuse_act=canonical_act, **common
    ):
        return _delegate_fallback(
            lhs,
            rhs,
            group_sizes,
            canonical_act=canonical_act,
            out_dtype=out_dtype,
            preferred_element_type=preferred_element_type,
            tiling=tiling,
            transpose_rhs=bool(transpose_rhs),
            **common,
        )

    resolved_tiling = None if tiling == (128, 128, 128) else _resolve_tiling_hint(tiling, m, k, n)
    return grouped_matmul_cute(
        lhs, rhs, group_sizes, tiling=resolved_tiling, transpose_rhs=bool(transpose_rhs), fuse_act=canonical_act
    )


__all__ = ("grouped_matmul",)
