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

"""TileLang GPU registry entries for fused ``mhc_collapse`` and ``mhc_expand``."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.mhc_fused._xla_impl_fwd import check_hc
from ..._xla.mhc_fused._xla_impl_fwd import mhc_collapse as _xla_mhc_collapse
from ..._xla.mhc_fused._xla_impl_fwd import mhc_expand as _xla_mhc_expand
from ._impl import mhc_collapse_tilelang, mhc_expand_tilelang

_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_MAX_REGISTER_HC = 8


@kernel_registry.register("mhc_collapse", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def mhc_collapse(
    x: Float[Array, "batch seq hc width"],
    fn: Float[Array, "mix hc width"],
    base: Float[Array, "mix"],
    scale: Float[Array, "three"],
    *,
    hidden_size: int | None = None,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    rms_eps: float = 1e-6,
    axis_name: str | tuple[str, ...] | None = None,
    tile_rows: int = 256,
    fn_pieces: int = 3,
    grad_pieces: int = 3,
    interpret: bool | None = None,
) -> tuple[Float[Array, "batch seq hc"], Float[Array, "batch seq hc hc"], Float[Array, "batch seq width"]]:
    """Fused ``mhc_collapse`` on NVIDIA GPU via TileLang (with XLA fallback)."""
    _ = tile_rows, fn_pieces, grad_pieces, interpret
    batch, seq, hc, width = (int(s) for s in x.shape)
    check_hc(hc)
    if not (
        batch * seq > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and int(sinkhorn_iters) >= 1
        and jnp.dtype(x.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(fn.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_mhc_collapse(
            x,
            fn,
            base,
            scale,
            hidden_size=hidden_size,
            sinkhorn_iters=sinkhorn_iters,
            eps=eps,
            rms_eps=rms_eps,
            axis_name=axis_name,
        )
    return mhc_collapse_tilelang(
        x,
        fn,
        base,
        scale,
        hidden_size=hidden_size,
        sinkhorn_iters=int(sinkhorn_iters),
        eps=float(eps),
        rms_eps=float(rms_eps),
        axis_name=axis_name,
    )


@kernel_registry.register("mhc_expand", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def mhc_expand(
    x: Float[Array, "batch seq hc width"],
    out: Float[Array, "batch seq width"],
    post: Float[Array, "batch seq hc"],
    comb: Float[Array, "batch seq hc hc"],
    *,
    axis_name: str | tuple[str, ...] | None = None,
    tile_rows: int = 256,
    interpret: bool | None = None,
) -> Float[Array, "batch seq hc width"]:
    """Fused 128-bit ``mhc_expand`` on NVIDIA GPU via TileLang (with XLA fallback)."""
    _ = axis_name, tile_rows, interpret
    batch, seq, hc, width = (int(s) for s in x.shape)
    if not (
        batch * seq > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(x.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_mhc_expand(x, out, post, comb)
    return mhc_expand_tilelang(x, out, post, comb)


__all__ = ("mhc_collapse", "mhc_expand")
