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

"""TileLang GPU registry entry for Sinkhorn-Knopp doubly-stochastic projection."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.sinkhorn_knopp._interface import sinkhorn_knopp as _xla_sinkhorn_knopp
from ._impl import sinkhorn_knopp_tilelang

_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_MAX_REGISTER_ENTRIES = 64


@kernel_registry.register("sinkhorn_knopp", Platform.TILELANG, Backend.GPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def sinkhorn_knopp(
    matrix: Float[Array, "batch seq rows cols"],
    n_iters: int = 20,
    eps: float = 1e-6,
) -> Float[Array, "batch seq rows cols"]:
    """Project ``matrix`` onto the doubly-stochastic manifold in one TileLang kernel launch."""
    rows, cols = int(matrix.shape[-2]), int(matrix.shape[-1])
    if not (
        int(n_iters) >= 1
        and rows > 0
        and cols > 0
        and rows * cols <= _MAX_REGISTER_ENTRIES
        and jnp.dtype(matrix.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_sinkhorn_knopp(matrix, n_iters=n_iters, eps=eps)
    return sinkhorn_knopp_tilelang(matrix, n_iters=int(n_iters), eps=float(eps))


__all__ = ("sinkhorn_knopp",)
