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

"""TileLang GPU registry entries for ``gated_residual_mix_mean`` and ``gated_residual_inject``."""

from __future__ import annotations

import math

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float

from ejkernel.callib._tilelang_ffi import has_tilelang_ffi_support

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.gated_residual._interface import gated_residual_inject as _xla_gated_residual_inject
from ..._xla.gated_residual._interface import gated_residual_mix_mean as _xla_gated_residual_mix_mean
from ._impl import gated_residual_inject_tilelang, gated_residual_mix_mean_tilelang
from ._kernel import TILELANG_MAX_HC

_SUPPORTED_DTYPES = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
    }
)


@kernel_registry.register("gated_residual_mix_mean", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"],
    normed: Float[Array, "... hc_hidden"],
    *,
    hc_count: int = 4,
) -> Float[Array, "... hidden"]:
    """Compute ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])`` on NVIDIA GPU via TileLang."""
    hc = int(hc_count)
    if hc < 1:
        raise ValueError(f"gated_residual_mix_mean requires hc_count >= 1, got {hc}.")
    if up_logits.ndim < 1 or tuple(int(s) for s in up_logits.shape) != tuple(int(s) for s in normed.shape):
        raise ValueError(
            f"gated_residual_mix_mean expects matching rank>=1 shapes, got {up_logits.shape} and {normed.shape}."
        )
    hc_hidden = int(up_logits.shape[-1])
    if hc_hidden <= 0 or hc_hidden % hc != 0:
        raise ValueError(f"gated_residual_mix_mean trailing dim ({hc_hidden}) must be divisible by hc_count ({hc}).")
    n_tokens = math.prod(up_logits.shape[:-1])
    if not (
        n_tokens > 0
        and 1 <= hc <= TILELANG_MAX_HC
        and jnp.dtype(up_logits.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(normed.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_gated_residual_mix_mean(up_logits, normed, hc_count=hc)
    return gated_residual_mix_mean_tilelang(up_logits, normed, hc_count=hc)


@kernel_registry.register("gated_residual_inject", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
) -> Float[Array, "... hc_hidden"]:
    """Compute ``hyper_input + flatten(sublayer_output * injection_weights)`` on NVIDIA GPU via TileLang."""
    if hyper_input.ndim < 1 or sublayer_output.ndim != hyper_input.ndim or injection_weights.ndim != hyper_input.ndim:
        raise ValueError(
            "gated_residual_inject expects matching ranks >= 1, got "
            f"{hyper_input.shape}, {sublayer_output.shape}, {injection_weights.shape}."
        )
    hc = int(injection_weights.shape[-1])
    hidden = int(sublayer_output.shape[-1])
    if hc < 1 or hidden <= 0 or int(hyper_input.shape[-1]) != hc * hidden:
        raise ValueError(
            f"gated_residual_inject trailing dim mismatch: hyper={hyper_input.shape}, "
            f"sublayer={sublayer_output.shape}, weights={injection_weights.shape}."
        )
    if tuple(int(s) for s in hyper_input.shape[:-1]) != tuple(int(s) for s in sublayer_output.shape[:-1]) or tuple(
        int(s) for s in hyper_input.shape[:-1]
    ) != tuple(int(s) for s in injection_weights.shape[:-1]):
        raise ValueError(
            f"gated_residual_inject leading shape mismatch: hyper={hyper_input.shape}, "
            f"sublayer={sublayer_output.shape}, weights={injection_weights.shape}."
        )
    n_tokens = math.prod(hyper_input.shape[:-1])
    if not (
        n_tokens > 0
        and 1 <= hc <= TILELANG_MAX_HC
        and jnp.dtype(hyper_input.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(sublayer_output.dtype) in _SUPPORTED_DTYPES
        and jnp.dtype(injection_weights.dtype) in _SUPPORTED_DTYPES
        and has_tilelang_ffi_support()
    ):
        return _xla_gated_residual_inject(hyper_input, sublayer_output, injection_weights)
    return gated_residual_inject_tilelang(hyper_input, sublayer_output, injection_weights)


__all__ = ("gated_residual_inject", "gated_residual_mix_mean")
