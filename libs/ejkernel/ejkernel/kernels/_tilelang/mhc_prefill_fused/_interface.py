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

"""TileLang GPU registry entries for ``mhc_prefill_project``, ``mhc_prefill_read`` & ``mhc_prefill_write``."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.mhc_prefill_fused._xla_impl import (
    mhc_prefill_project_xla,
    mhc_prefill_read_xla,
    mhc_prefill_write_xla,
    validate_project,
    validate_read,
    validate_write,
)
from ._impl import (
    mhc_prefill_project_tilelang,
    mhc_prefill_read_tilelang,
    mhc_prefill_write_tilelang,
)

_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_MAX_REGISTER_HC = 8


@kernel_registry.register("mhc_prefill_project", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_prefill_project(
    streams: Float[Array, "num_tokens hc_width"],
    fn: Float[Array, "mix hc_width"],
) -> Float[Array, "stats_rows num_tokens"]:
    """Projection logits and sum of squares on NVIDIA GPU via TileLang (with XLA fallback)."""
    tokens, hc, width = validate_project(streams, fn)
    if not (
        tokens > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(streams.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(fn.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return mhc_prefill_project_xla(streams, fn)
    return mhc_prefill_project_tilelang(streams, fn, tokens=tokens, hc=hc, width=width)


@kernel_registry.register("mhc_prefill_read", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_prefill_read(
    stats: Float[Array, "stats_rows num_tokens"],
    base: Float[Array, "mix"],
    scale: Float[Array, "3"],
    streams: Float[Array, "num_tokens hc_width"],
    global_width: int,
    norm_eps: float = 1e-6,
    n_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Float[Array, "num_tokens lanes"], Float[Array, "num_tokens width"]]:
    """Gates and collapse of a prefill token block on NVIDIA GPU via TileLang (with XLA fallback)."""
    tokens, hc, width = validate_read(stats, base, scale, streams, global_width, n_iters)
    if not (
        tokens > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(streams.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return mhc_prefill_read_xla(
            stats,
            base,
            scale,
            streams,
            global_width=global_width,
            norm_eps=norm_eps,
            n_iters=n_iters,
            eps=eps,
        )
    return mhc_prefill_read_tilelang(
        stats,
        base,
        scale,
        streams,
        tokens=tokens,
        hc=hc,
        width=width,
        global_width=int(global_width),
        norm_eps=float(norm_eps),
        n_iters=int(n_iters),
        eps=float(eps),
    )


@kernel_registry.register("mhc_prefill_write", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_prefill_write(
    streams: Float[Array, "num_tokens hc_width"],
    out: Float[Array, "num_tokens width"],
    table: Float[Array, "num_tokens lanes"],
) -> Float[Array, "num_tokens hc_width"]:
    """Residual write from a prefill gate table on NVIDIA GPU via TileLang (with XLA fallback)."""
    tokens, hc, width = validate_write(streams, out, table)
    if not (
        tokens > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(streams.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return mhc_prefill_write_xla(streams, out, table)
    return mhc_prefill_write_tilelang(streams, out, table, tokens=tokens, hc=hc, width=width)


__all__ = ("mhc_prefill_project", "mhc_prefill_read", "mhc_prefill_write")
