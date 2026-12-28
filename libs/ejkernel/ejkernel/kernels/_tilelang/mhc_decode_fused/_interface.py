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

"""TileLang GPU registry entries for ``mhc_decode_read`` and ``mhc_decode_write``."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.mhc_decode_fused._xla_impl import (
    mhc_decode_read_xla,
    mhc_decode_write_xla,
    validate_read,
    validate_write,
)
from ._impl import mhc_decode_read_tilelang, mhc_decode_write_tilelang

_SUPPORTED_DTYPES = frozenset({jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)})
_MAX_REGISTER_HC = 8


@kernel_registry.register("mhc_decode_read", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_decode_read(
    logits: Float[Array, "num_tokens mix"],
    base: Float[Array, "mix"],
    scale: Float[Array, "3"],
    streams: Float[Array, "num_tokens hc_width"],
    n_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Float[Array, "splits num_tokens lanes"], Float[Array, "num_tokens width"]]:
    """Gates and collapse of a token block on NVIDIA GPU via TileLang (with XLA fallback)."""
    tokens, hc, width = validate_read(logits, base, scale, streams, n_iters)
    if not (
        tokens > 0
        and width > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(streams.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return mhc_decode_read_xla(logits, base, scale, streams, n_iters=n_iters, eps=eps)
    return mhc_decode_read_tilelang(
        logits,
        base,
        scale,
        streams,
        tokens=tokens,
        hc=hc,
        width=width,
        n_iters=int(n_iters),
        eps=float(eps),
    )


@kernel_registry.register("mhc_decode_write", Platform.TILELANG, Backend.GPU, priority=200)
def mhc_decode_write(
    streams: Float[Array, "num_tokens hc_width"],
    out: Float[Array, "num_tokens width"],
    table: Float[Array, "splits num_tokens lanes"],
) -> Float[Array, "num_tokens hc_width"]:
    """Residual write ``post_i * out + sum_j comb_ji x_j`` from a gate table on NVIDIA GPU via TileLang."""
    tokens, hc, width = validate_write(streams, out, table)
    if not (
        tokens > 0
        and width > 0
        and int(table.shape[0]) > 0
        and 1 <= hc <= _MAX_REGISTER_HC
        and jnp.dtype(streams.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return mhc_decode_write_xla(streams, out, table)
    return mhc_decode_write_tilelang(
        streams,
        out,
        table,
        tokens=tokens,
        hc=hc,
        width=width,
    )


__all__ = ("mhc_decode_read", "mhc_decode_write")
