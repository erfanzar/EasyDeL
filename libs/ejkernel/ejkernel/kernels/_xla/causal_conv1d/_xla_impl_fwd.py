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

"""Pure JAX/XLA implementation for dense causal depthwise 1D convolution."""

from __future__ import annotations

import jax
from jax import numpy as jnp
from jaxtyping import Array, Float, Int

_SUPPORTED_ACTIVATIONS = (None, "silu", "swish")


def causal_conv1d_xla(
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
    """Causal depthwise 1D convolution with optional dilation, segment masking, and state carry.

    Computes for each batch ``b``, time ``t``, and channel ``c``::

        out[b, t, c] = act(bias[c] + sum_{k=0}^{width-1} weight[c, k] * src[b, t - (width - 1 - k) * dilation, c])

    where ``weight[:, width - 1]`` is the current-token tap (lag 0) and
    ``weight[:, 0]`` is the oldest tap (lag ``(width - 1) * dilation``).

    Accumulation runs in ``promote_types(promote_types(x.dtype, weight.dtype), float32)``
    and the final output is cast back to ``x.dtype``.

    Args:
        x: Input sequence ``[batch, seq, dim]``.
        weight: Depthwise convolution kernel ``[dim, width]``.
        bias: Optional per-channel bias ``[dim]``.
        conv_state: Optional rolling state ``[batch, dim, state_len]`` ordered
            oldest-to-newest along the last axis. Trailing ``(width - 1) * dilation``
            entries supply historical context preceding ``t = 0`` (left zero-padded
            if ``state_len < (width - 1) * dilation``).
        segment_ids: Optional packed-document segment ids ``[batch, seq]``.
            Negative ids denote padding (zeroed in the output); taps never cross
            segment boundaries.
        dilation: Kernel dilation factor (``>= 1``).
        activation: Optional post-convolution activation: ``None``, ``"silu"``,
            or ``"swish"``.
        return_conv_state: When ``True``, return ``(out, updated_conv_state)``.
            The returned state preserves ``conv_state.shape[-1]`` and
            ``conv_state.dtype`` when ``conv_state`` is provided, or defaults to
            length ``(width - 1) * dilation + 1`` (``width`` when ``dilation == 1``)
            and ``x.dtype`` otherwise.
        precision: Optional JAX matmul/conv precision for the wide-kernel path.

    Returns:
        Convolved tensor ``[batch, seq, dim]`` in ``x.dtype``, or
        ``(out, updated_conv_state)`` when ``return_conv_state=True``.

    Raises:
        ValueError: On invalid tensor ranks, shape mismatches, invalid dilation,
            or unsupported activation name.
    """
    if x.ndim != 3:
        raise ValueError(f"causal_conv1d expects 3D x [batch, seq, dim], got shape {x.shape}.")
    if weight.ndim != 2:
        raise ValueError(f"causal_conv1d expects 2D weight [dim, width], got shape {weight.shape}.")
    batch, seq_len, dim = x.shape
    w_dim, width = weight.shape
    if w_dim != dim:
        raise ValueError(f"causal_conv1d channel mismatch: x has dim={dim}, weight has dim={w_dim}.")
    if width < 1:
        raise ValueError(f"causal_conv1d requires width >= 1, got {width}.")
    dilation = int(dilation)
    if dilation < 1:
        raise ValueError(f"causal_conv1d requires dilation >= 1, got {dilation}.")
    if bias is not None and bias.shape != (dim,):
        raise ValueError(f"causal_conv1d expects bias shape ({dim},), got {bias.shape}.")
    if conv_state is not None and (conv_state.ndim != 3 or conv_state.shape[0] != batch or conv_state.shape[1] != dim):
        raise ValueError(f"causal_conv1d expects conv_state shape ({batch}, {dim}, state_len), got {conv_state.shape}.")
    if segment_ids is not None and segment_ids.shape != (batch, seq_len):
        raise ValueError(f"causal_conv1d expects segment_ids shape ({batch}, {seq_len}), got {segment_ids.shape}.")

    act = activation.lower() if isinstance(activation, str) else activation
    if act not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported causal_conv1d activation {activation!r}; expected one of {('silu', 'swish')}.")

    max_lag = (width - 1) * dilation
    acc_dtype = jnp.promote_types(jnp.promote_types(x.dtype, weight.dtype), jnp.float32)
    w_f32 = weight.astype(acc_dtype)

    halo_x: Array | None = None
    if conv_state is not None and max_lag > 0:
        state_len = int(conv_state.shape[2])
        if state_len >= max_lag:
            halo_x = conv_state[:, :, -max_lag:].transpose(0, 2, 1)
        else:
            halo_x = jnp.pad(
                conv_state.transpose(0, 2, 1),
                ((0, 0), (max_lag - state_len, 0), (0, 0)),
            )

    if seq_len == 0:
        out = jnp.zeros((batch, 0, dim), dtype=x.dtype)
    else:
        if segment_ids is None and width > 8:
            if halo_x is not None:
                lhs = jnp.concatenate([halo_x.astype(acc_dtype), x.astype(acc_dtype)], axis=1)
                padding: str | tuple[tuple[int, int], ...] = "VALID"
            else:
                lhs = x.astype(acc_dtype)
                padding = ((max_lag, 0),)
            rhs = w_f32.T[:, None, :]
            out_acc = jax.lax.conv_general_dilated(
                lhs,
                rhs,
                window_strides=(1,),
                padding=padding,
                rhs_dilation=(dilation,),
                dimension_numbers=("NWC", "WIO", "NWC"),
                feature_group_count=dim,
                precision=jax.lax.Precision.HIGHEST if precision is None else precision,
            )
        else:
            seg_i32 = segment_ids.astype(jnp.int32) if segment_ids is not None else None
            halo_seg: Array | None = None
            if seg_i32 is not None and halo_x is not None:
                first_seg = jnp.where(seg_i32[:, :1] >= 0, seg_i32[:, :1], jnp.int32(-2))
                halo_seg = jnp.broadcast_to(first_seg, (batch, max_lag))

            out_acc = jnp.zeros((batch, seq_len, dim), dtype=acc_dtype)
            for kernel_idx in range(width):
                lag = dilation * (width - 1 - kernel_idx)
                w = w_f32[:, kernel_idx]
                if lag == 0:
                    if seg_i32 is not None:
                        term = jnp.where((seg_i32 >= 0)[..., None], x.astype(acc_dtype), 0.0)
                    else:
                        term = x.astype(acc_dtype)
                    out_acc = out_acc + term * w
                elif halo_x is not None:
                    if lag <= seq_len:
                        shifted = jnp.concatenate([halo_x[:, -lag:, :], x[:, : seq_len - lag, :]], axis=1)
                        if seg_i32 is not None and halo_seg is not None:
                            shifted_seg = jnp.concatenate([halo_seg[:, -lag:], seg_i32[:, : seq_len - lag]], axis=1)
                            valid = (seg_i32 >= 0) & (shifted_seg == seg_i32)
                            term = jnp.where(valid[..., None], shifted.astype(acc_dtype), 0.0)
                        else:
                            term = shifted.astype(acc_dtype)
                    else:
                        start = max_lag - lag
                        shifted = halo_x[:, start : start + seq_len, :]
                        if seg_i32 is not None and halo_seg is not None:
                            shifted_seg = halo_seg[:, start : start + seq_len]
                            valid = (seg_i32 >= 0) & (shifted_seg == seg_i32)
                            term = jnp.where(valid[..., None], shifted.astype(acc_dtype), 0.0)
                        else:
                            term = shifted.astype(acc_dtype)
                    out_acc = out_acc + term * w
                elif lag < seq_len:
                    shifted = jnp.pad(x[:, : seq_len - lag, :], ((0, 0), (lag, 0), (0, 0)))
                    if seg_i32 is not None:
                        same_seg = jnp.pad(
                            (seg_i32[:, : seq_len - lag] == seg_i32[:, lag:]) & (seg_i32[:, lag:] >= 0),
                            ((0, 0), (lag, 0)),
                            constant_values=False,
                        )
                        term = jnp.where(same_seg[..., None], shifted.astype(acc_dtype), 0.0)
                    else:
                        term = shifted.astype(acc_dtype)
                    out_acc = out_acc + term * w

        if bias is not None:
            out_acc = out_acc + bias.astype(acc_dtype)[None, None, :]
        if act in ("silu", "swish"):
            out_acc = jax.nn.silu(out_acc)
        if segment_ids is not None:
            out_acc = jnp.where((segment_ids >= 0)[..., None], out_acc, jnp.asarray(0.0, dtype=acc_dtype))
        out = out_acc.astype(x.dtype)

    if not return_conv_state:
        return out

    x_for_state = jnp.where((segment_ids >= 0)[..., None], x, 0.0) if (segment_ids is not None and seq_len > 0) else x
    if conv_state is not None:
        target_state_len = int(conv_state.shape[2])
        state_dtype = conv_state.dtype
        if target_state_len == 0 or seq_len == 0:
            new_state = conv_state
        elif seq_len >= target_state_len:
            new_state = x_for_state[:, -target_state_len:, :].transpose(0, 2, 1).astype(state_dtype)
        else:
            new_state = jnp.concatenate(
                [conv_state[:, :, seq_len:], x_for_state.transpose(0, 2, 1).astype(state_dtype)],
                axis=-1,
            )
    else:
        target_state_len = max_lag + 1
        state_dtype = x.dtype
        if seq_len >= target_state_len:
            new_state = x_for_state[:, -target_state_len:, :].transpose(0, 2, 1).astype(state_dtype)
        else:
            new_state = jnp.pad(
                x_for_state.transpose(0, 2, 1),
                ((0, 0), (0, 0), (target_state_len - seq_len, 0)),
            ).astype(state_dtype)
    return out, new_state
