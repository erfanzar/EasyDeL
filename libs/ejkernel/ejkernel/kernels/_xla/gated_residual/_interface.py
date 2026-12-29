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

"""XLA reference & mandatory fallback for Qwen4-style gated residual operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float

from ..._registry import Backend, Platform, kernel_registry


@kernel_registry.register("gated_residual_mix_mean", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_mix_mean(
    up_logits: Float[Array, "... hc_hidden"],
    normed: Float[Array, "... hc_hidden"],
    *,
    hc_count: int = 4,
) -> Float[Array, "... hidden"]:
    """Compute ``mean_c(sigmoid(up_logits[..., c, :]) * normed[..., c, :])`` via XLA.

    Args:
        up_logits: Unactivated elementwise gate logits of shape ``(..., hc_count * hidden)``.
        normed: Grouped-RMSNorm streams of shape ``(..., hc_count * hidden)``.
        hc_count: Number of parallel residual streams dividing the last dimension.

    Returns:
        Collapsed sub-layer input of shape ``(..., hidden)``.
    """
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
    hidden = hc_hidden // hc
    lead = up_logits.shape[:-1]
    mix = jax.nn.sigmoid(up_logits).reshape(*lead, hc, hidden)
    gated = mix * normed.reshape(*lead, hc, hidden)
    return jnp.mean(gated, axis=-2)


@kernel_registry.register("gated_residual_inject", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def gated_residual_inject(
    hyper_input: Float[Array, "... hc_hidden"],
    sublayer_output: Float[Array, "... hidden"],
    injection_weights: Float[Array, "... hc"],
) -> Float[Array, "... hc_hidden"]:
    """Compute ``hyper_input + flatten(sublayer_output * injection_weights)`` via XLA.

    Args:
        hyper_input: Flattened residual streams of shape ``(..., hc * hidden)``.
        sublayer_output: Sub-layer output of shape ``(..., hidden)``.
        injection_weights: Per-stream scalar write gates of shape ``(..., hc)``.

    Returns:
        Updated residual streams of shape ``(..., hc * hidden)``.
    """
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
    injection = sublayer_output[..., None, :] * injection_weights[..., None]
    return hyper_input + injection.reshape(hyper_input.shape)


__all__ = ("gated_residual_inject", "gated_residual_mix_mean")
