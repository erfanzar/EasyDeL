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

"""XLA reference and fallback implementation for ``ragged_short_conv_decode``.

Advances one decode token per active packed row in an in-place conv-state pool
``[max_slots, channels, d_conv]``.  Both ``conv_state`` windows and convolution
taps follow chronological (window-aligned) order: tap ``0`` corresponds to the
oldest entry in the updated window (``t - (d_conv - 1)``) and tap ``d_conv - 1``
corresponds to the current decode token ``x[t]``.

For each live token ``t`` (where ``0 <= token_slots[t] < max_slots`` and
``valid_mask[t]`` is True when provided):

1. Shift the slot's rolling window:
   ``new_window = concat([conv_state[slot, :, 1:], x[t, :, None]], axis=-1)``.
2. Compute the depthwise convolution in float32 using static ``weight[C, K]``,
   per-head ``dynamic_weight[T, H, K]``, or their sum when both are supplied,
   accumulating taps in ascending order ``0 .. d_conv - 1``.
3. Optionally add ``bias[C]`` and apply ``activation`` (``"silu"`` / ``"swish"``).
4. Optionally apply ``residual_scale`` (scalar or ``[C]``) as
   ``x + residual_scale * conv_out`` and optional scalar ``output_scale`` as
   ``out * output_scale``.
5. Cast output to ``x.dtype`` and write ``new_window.astype(conv_state.dtype)``
   back into ``conv_state[slot]``.

Inactive rows (``token_slots[t] < 0``, ``token_slots[t] >= max_slots``, or
``valid_mask[t] == False``) output zeros and leave ``conv_state`` untouched.
"""

from __future__ import annotations

from typing import Literal

import jax
from jax import numpy as jnp
from jaxtyping import Array


def validate_ragged_short_conv_decode_inputs(
    x: Array,
    conv_state: Array,
    token_slots: Array,
    weight: Array | None,
    *,
    dynamic_weight: Array | None = None,
    bias: Array | None = None,
    residual_scale: Array | float | None = None,
    output_scale: float | None = None,
    valid_mask: Array | None = None,
    activation: Literal["silu", "swish"] | None = None,
) -> tuple[int, int, int, int, int]:
    """Validate array shapes and arguments for ``ragged_short_conv_decode``.

    Args:
        x: Packed decode tokens ``[num_tokens, channels]``.
        conv_state: Rolling state pool ``[max_slots, channels, d_conv]``.
        token_slots: Target pool slot per token ``[num_tokens]`` (negative or
            out-of-range marks inactive/padding tokens).
        weight: Optional static depthwise kernel ``[channels, d_conv]`` in
            chronological order (last tap weights current token).
        dynamic_weight: Optional per-token per-head dynamic kernel
            ``[num_tokens, num_heads, d_conv]`` in chronological order.
        bias: Optional per-channel bias ``[channels]``.
        residual_scale: Optional residual scale (scalar or ``[channels]``
            vector) applied as ``x + residual_scale * conv_out``.
        output_scale: Optional scalar multiplier applied to the output after
            any residual addition (e.g. ``residual_scale=1.0, output_scale=s``
            computes ``(x + conv_out) * s``).
        valid_mask: Optional boolean mask ``[num_tokens]`` indicating active tokens.
        activation: Optional activation name (``"silu"`` or ``"swish"``).

    Returns:
        Tuple ``(num_tokens, channels, max_slots, d_conv, num_heads)`` where
        ``num_heads`` is ``0`` when ``dynamic_weight is None``.

    Raises:
        ValueError: If any shape, divisibility, or option violates the contract.
    """
    if x.ndim != 2:
        raise ValueError(f"x must have shape [num_tokens, channels], got {x.shape}.")
    num_tokens, channels = int(x.shape[0]), int(x.shape[1])

    if conv_state.ndim != 3:
        raise ValueError(f"conv_state must have shape [max_slots, channels, d_conv], got {conv_state.shape}.")
    max_slots, state_channels, d_conv = (int(d) for d in conv_state.shape)
    if state_channels != channels:
        raise ValueError(f"conv_state.shape[1] ({state_channels}) must match x.shape[1] ({channels}).")
    if d_conv < 1:
        raise ValueError(f"d_conv must be >= 1, got {d_conv}.")

    if token_slots.ndim != 1 or int(token_slots.shape[0]) != num_tokens:
        raise ValueError(f"token_slots must have shape [{num_tokens}], got {token_slots.shape}.")

    if weight is None and dynamic_weight is None:
        raise ValueError("At least one of weight or dynamic_weight must be provided.")

    if weight is not None and weight.shape != (channels, d_conv):
        raise ValueError(f"weight must have shape [{channels}, {d_conv}], got {weight.shape}.")

    num_heads = 0
    if dynamic_weight is not None:
        if dynamic_weight.ndim != 3:
            raise ValueError(
                f"dynamic_weight must have shape [num_tokens, num_heads, d_conv], got {dynamic_weight.shape}."
            )
        if int(dynamic_weight.shape[0]) != num_tokens or int(dynamic_weight.shape[2]) != d_conv:
            raise ValueError(
                f"dynamic_weight must have shape [{num_tokens}, num_heads, {d_conv}], got {dynamic_weight.shape}."
            )
        num_heads = int(dynamic_weight.shape[1])
        if num_heads < 1 or channels % num_heads != 0:
            raise ValueError(
                f"dynamic_weight num_heads ({num_heads}) must be >= 1 and evenly divide channels ({channels})."
            )

    if bias is not None and bias.shape != (channels,):
        raise ValueError(f"bias must have shape [{channels}], got {bias.shape}.")

    if residual_scale is not None and not isinstance(residual_scale, (int, float)):
        if residual_scale.ndim != 0 and residual_scale.shape != (channels,):
            raise ValueError(f"residual_scale must be a scalar or have shape [{channels}], got {residual_scale.shape}.")

    if output_scale is not None and not isinstance(output_scale, (int, float)):
        raise ValueError(f"output_scale must be a Python float or None, got {type(output_scale).__name__}.")

    if valid_mask is not None and valid_mask.shape != (num_tokens,):
        raise ValueError(f"valid_mask must have shape [{num_tokens}], got {valid_mask.shape}.")

    if activation is not None and activation not in ("silu", "swish"):
        raise ValueError(f"Unsupported activation {activation!r}; expected None, 'silu', or 'swish'.")

    return num_tokens, channels, max_slots, d_conv, num_heads


def ragged_short_conv_decode_xla(
    x: Array,
    conv_state: Array,
    token_slots: Array,
    weight: Array | None = None,
    *,
    dynamic_weight: Array | None = None,
    bias: Array | None = None,
    residual_scale: Array | float | None = None,
    output_scale: float | None = None,
    valid_mask: Array | None = None,
    activation: Literal["silu", "swish"] | None = None,
) -> tuple[Array, Array]:
    """XLA reference implementation for single-token ragged short causal conv decode.

    Args:
        x: Packed decode tokens ``[num_tokens, channels]``.
        conv_state: Rolling state pool ``[max_slots, channels, d_conv]``.
        token_slots: Target pool slot per token ``[num_tokens]``.
        weight: Optional static depthwise kernel ``[channels, d_conv]``
            (chronological order: tap ``d_conv - 1`` weights current token).
        dynamic_weight: Optional per-token per-head dynamic kernel
            ``[num_tokens, num_heads, d_conv]`` (chronological order).
        bias: Optional per-channel bias ``[channels]``.
        residual_scale: Optional residual scale (scalar or ``[channels]``
            vector) applied as ``x + residual_scale * conv_out``.
        output_scale: Optional scalar multiplier applied after any residual
            addition.
        valid_mask: Optional boolean mask ``[num_tokens]`` for active tokens.
        activation: Optional activation (``"silu"`` or ``"swish"``).

    Returns:
        Tuple ``(out, updated_conv_state)`` where ``out`` has shape
        ``[num_tokens, channels]`` and dtype ``x.dtype``, and
        ``updated_conv_state`` has the same shape and dtype as ``conv_state``.
    """
    num_tokens, channels, max_slots, d_conv, num_heads = validate_ragged_short_conv_decode_inputs(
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
    if num_tokens == 0 or max_slots == 0:
        return jnp.zeros_like(x), conv_state

    f32 = jnp.float32
    slots = jnp.asarray(token_slots, dtype=jnp.int32)
    live = (slots >= 0) & (slots < max_slots)
    if valid_mask is not None:
        live = live & jnp.asarray(valid_mask, dtype=jnp.bool_)

    read_slots = jnp.clip(slots, 0, max_slots - 1)
    write_slots = jnp.where(live, slots, max_slots)

    x_f32 = x.astype(f32)
    if d_conv > 1:
        old_window = conv_state[read_slots]
        taps = [old_window[:, :, j].astype(f32) for j in range(1, d_conv)] + [x_f32]
        new_window = jnp.concatenate([old_window[:, :, 1:], x.astype(conv_state.dtype)[:, :, None]], axis=-1)
    else:
        taps = [x_f32]
        new_window = x.astype(conv_state.dtype)[:, :, None]

    w_static = weight.astype(f32) if weight is not None else None
    if dynamic_weight is not None:
        head_dim = channels // num_heads
        dw_f32 = dynamic_weight.astype(f32)  # [T, H, K]
        w_static_h = w_static.reshape(num_heads, head_dim, d_conv) if w_static is not None else None

        w0 = dw_f32[:, :, 0:1]
        if w_static_h is not None:
            w0 = w0 + w_static_h[None, :, :, 0]
        acc_h = taps[0].reshape(num_tokens, num_heads, head_dim) * w0
        for j in range(1, d_conv):
            wj = dw_f32[:, :, j : j + 1]
            if w_static_h is not None:
                wj = wj + w_static_h[None, :, :, j]
            acc_h = acc_h + taps[j].reshape(num_tokens, num_heads, head_dim) * wj
        conv_out = acc_h.reshape(num_tokens, channels)
    else:
        assert w_static is not None
        conv_out = taps[0] * w_static[None, :, 0]
        for j in range(1, d_conv):
            conv_out = conv_out + taps[j] * w_static[None, :, j]

    if bias is not None:
        conv_out = conv_out + bias.astype(f32)[None, :]
    if activation in ("silu", "swish"):
        conv_out = jax.nn.silu(conv_out)
    if residual_scale is not None:
        if isinstance(residual_scale, (int, float)):
            conv_out = x_f32 + jnp.float32(residual_scale) * conv_out
        elif residual_scale.ndim == 0:
            conv_out = x_f32 + residual_scale.astype(f32) * conv_out
        else:
            conv_out = x_f32 + residual_scale.astype(f32)[None, :] * conv_out
    if output_scale is not None:
        conv_out = conv_out * jnp.float32(output_scale)

    out = jnp.where(live[:, None], conv_out.astype(x.dtype), jnp.zeros((), dtype=x.dtype))
    updated_state = conv_state.at[write_slots].set(new_window, mode="drop", wrap_negative_indices=False)
    return out, updated_state


__all__ = (
    "ragged_short_conv_decode_xla",
    "validate_ragged_short_conv_decode_inputs",
)
