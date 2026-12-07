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

"""Pallas TPU registry entry for ``ragged_short_conv_decode``."""

from __future__ import annotations

from typing import Literal

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ...._registry import Backend, Platform, kernel_registry
from ...._xla.ragged_short_conv_decode._xla_impl_fwd import (
    ragged_short_conv_decode_xla,
    validate_ragged_short_conv_decode_inputs,
)
from ._pallas_impl import ragged_short_conv_decode_pallas, unsupported_reason


@kernel_registry.register("ragged_short_conv_decode", Platform.PALLAS, Backend.TPU, priority=10)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_short_conv_decode(
    x: Float[Array, "num_tokens channels"],
    conv_state: Float[Array, "max_slots channels d_conv"],
    token_slots: Int[Array, "num_tokens"],
    weight: Float[Array, "channels d_conv"] | None = None,
    *,
    dynamic_weight: Float[Array, "num_tokens num_heads d_conv"] | None = None,
    bias: Float[Array, "channels"] | None = None,
    residual_scale: Float[Array, "channels"] | Float[Array, ""] | float | None = None,
    output_scale: float | None = None,
    valid_mask: Bool[Array, "num_tokens"] | None = None,
    activation: Literal["silu", "swish"] | None = None,
    block_tokens: int = 0,
) -> tuple[Float[Array, "num_tokens channels"], Float[Array, "max_slots channels d_conv"]]:
    """Single-token ragged short causal conv decode on TPU via Pallas (in-place pool).

    Gracefully falls back to the XLA reference implementation for channels or
    dynamic head dimensions not divisible by 128, unsupported dtypes, or token
    counts without a valid VMEM block plan.

    Args:
        x: Packed decode tokens ``[num_tokens, channels]``.
        conv_state: Rolling state pool ``[max_slots, channels, d_conv]`` in
            chronological order (index ``0`` oldest, ``d_conv - 1`` most recent).
        token_slots: Target pool slot per token ``[num_tokens]`` (negative or
            ``>= max_slots`` marks inactive tokens).
        weight: Optional static depthwise kernel ``[channels, d_conv]`` in
            chronological order (tap ``d_conv - 1`` weights the current token).
        dynamic_weight: Optional per-token per-head dynamic kernel
            ``[num_tokens, num_heads, d_conv]`` in chronological order.
        bias: Optional per-channel additive bias ``[channels]``.
        residual_scale: Optional residual scale (scalar or ``[channels]``
            vector) applied as ``x + residual_scale * conv_out``.
        output_scale: Optional scalar multiplier applied after any residual
            addition.
        valid_mask: Optional boolean mask ``[num_tokens]`` marking active rows.
        activation: Optional activation (``"silu"`` or ``"swish"``).
        block_tokens: Tokens per grid step (``0`` for automatic VMEM planning).

    Returns:
        Tuple ``(output, updated_conv_state)`` where ``output`` has shape
        ``[num_tokens, channels]`` (same dtype as ``x``) and
        ``updated_conv_state`` matches ``conv_state``.
    """
    validate_ragged_short_conv_decode_inputs(
        x,
        conv_state,
        token_slots,
        weight,
        dynamic_weight=dynamic_weight,
        bias=bias,
        residual_scale=residual_scale,
        output_scale=output_scale,
        valid_mask=valid_mask,
        activation=activation,
    )
    reason = unsupported_reason(
        x,
        conv_state,
        weight,
        dynamic_weight=dynamic_weight,
        bias=bias,
        residual_scale=residual_scale,
        block_tokens=block_tokens,
    )
    if reason is not None:
        return ragged_short_conv_decode_xla(
            x,
            conv_state,
            token_slots,
            weight,
            dynamic_weight=dynamic_weight,
            bias=bias,
            residual_scale=residual_scale,
            output_scale=output_scale,
            valid_mask=valid_mask,
            activation=activation,
        )
    return ragged_short_conv_decode_pallas(
        x,
        conv_state,
        token_slots,
        weight,
        dynamic_weight=dynamic_weight,
        bias=bias,
        residual_scale=residual_scale,
        output_scale=output_scale,
        valid_mask=valid_mask,
        activation=activation,
        block_tokens=int(block_tokens),
    )


__all__ = ("ragged_short_conv_decode",)
