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

"""XLA registry entry (priority 0 fallback) for dense causal depthwise 1D convolution."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import causal_conv1d_xla


@kernel_registry.register("causal_conv1d", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def causal_conv1d(
    x: Float[Array, "batch seq dim"],
    weight: Float[Array, "dim width"],
    bias: Float[Array, "dim"] | None = None,
    conv_state: Float[Array, "batch dim state_len"] | None = None,
    segment_ids: Int[Array, "batch seq"] | None = None,
    *,
    dilation: int = 1,
    activation: str | None = None,
    return_conv_state: bool = False,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch seq dim"] | tuple[Float[Array, "batch seq dim"], Float[Array, "batch dim state_len"]]:
    """Causal depthwise 1D convolution (XLA reference and mandatory fallback).

    Args:
        x: Input activations ``[batch, seq, dim]``.
        weight: Depthwise convolution weights ``[dim, width]`` ordered oldest-to-newest
            (``weight[:, -1]`` is lag 0).
        bias: Optional per-channel bias ``[dim]``.
        conv_state: Optional rolling history ``[batch, dim, state_len]`` ordered
            oldest-to-newest along the last axis.
        segment_ids: Optional packed-document segment ids ``[batch, seq]``
            (negative entries mark padding; taps never cross segment boundaries).
        dilation: Kernel dilation factor (default: 1).
        activation: Optional activation: ``None``, ``"silu"``, or ``"swish"``.
        return_conv_state: If ``True``, return ``(out, updated_conv_state)``.
        precision: Optional convolution precision for wide kernels.

    Returns:
        Output ``[batch, seq, dim]`` in ``x.dtype``, or ``(out, updated_conv_state)``.
    """
    return causal_conv1d_xla(
        x=x,
        weight=weight,
        bias=bias,
        conv_state=conv_state,
        segment_ids=segment_ids,
        dilation=dilation,
        activation=activation,
        return_conv_state=return_conv_state,
        precision=precision,
    )
