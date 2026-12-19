# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Depthwise-convolution state helpers for linear-attention modules."""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from spectrax import nn

from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    normalize_packed_segment_ids,
    segmented_depthwise_causal_conv1d,
)
from easydel.layers.norms import lowfloats


def shift_conv_state_left(conv_state: Array, new_value: Array) -> Array:
    """Shift a ``[batch, dim, d_conv]`` causal conv buffer one step left and append ``new_value`` ``[batch, dim]``."""
    return jnp.concatenate(
        (jax.lax.dynamic_slice_in_dim(conv_state, 1, conv_state.shape[-1] - 1, axis=-1), new_value[..., None]),
        axis=-1,
    )


def apply_manual_depthwise_conv(
    conv_state: Array,
    kernel: Array,
    *,
    output_dtype: jnp.dtype,
    activation: tp.Callable[[Array], Array] | None = jax.nn.silu,
) -> Array:
    """Compute a single-token depthwise conv over ``conv_state`` ``[B, D, K]`` and ``kernel`` ``[D, K]``."""
    compute_dtype = (
        jnp.float32
        if conv_state.dtype in lowfloats or kernel.dtype in lowfloats
        else jnp.promote_types(conv_state.dtype, kernel.dtype)
    )
    conv_output = jnp.sum(conv_state.astype(compute_dtype) * kernel.astype(compute_dtype)[None, :, :], axis=-1)
    if activation is not None:
        conv_output = activation(conv_output)
    return conv_output.astype(output_dtype)


def apply_conv_with_state(
    x: Float[Array, "batch seq_len dim"],
    conv_layer: nn.Conv1d | nn.Conv2d,
    conv_state: Float[Array, "batch dim d_conv"] | None,
    *,
    is_inference: bool,
    d_conv: int,
    output_dtype: jnp.dtype,
    activation: tp.Callable[[Array], Array] | None = jax.nn.silu,
    reuse_partial_state: bool = False,
    segment_ids: Array | None = None,
    sp_axis: str = "sp",
) -> tuple[Float[Array, "batch seq_len dim"], Float[Array, "batch dim d_conv"] | None]:
    """Run a causal depthwise convolution and update its rolling ``[batch, dim, d_conv]`` state."""
    _, seq_len, _ = x.shape

    if is_inference and conv_state is not None:
        new_state = shift_conv_state_left(conv_state, x[:, 0, :].astype(conv_state.dtype))
        kernel = conv_layer.weight.value.squeeze(1).T
        output = apply_manual_depthwise_conv(new_state, kernel, output_dtype=output_dtype, activation=activation)[
            :, None, :
        ]
        if segment_ids is not None:
            valid = normalize_packed_segment_ids(segment_ids, 1, pad_from_last=False)[:, 0] >= 0
            new_state = jnp.where(valid[:, None, None], new_state, conv_state)
            output = jnp.where(valid[:, None, None], output, 0).astype(output.dtype)
        return output, new_state

    bias = getattr(conv_layer, "bias", None)
    bias_value = None if bias is None else bias.value

    if segment_ids is not None:
        kernel = conv_layer.weight.value.squeeze(1).T
        seg = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
        return segmented_depthwise_causal_conv1d(
            x,
            kernel,
            seg,
            bias=bias_value,
            initial_state=conv_state if reuse_partial_state else None,
            activation=activation,
            output_dtype=output_dtype,
            sp_axis=sp_axis,
        )

    has_prefix = conv_state is not None and seq_len > 1
    weight = getattr(getattr(conv_layer, "weight", None), "value", None)
    is_depthwise_1d = (
        weight is not None
        and weight.ndim == 3
        and int(weight.shape[0]) == d_conv
        and int(weight.shape[1]) == 1
        and int(weight.shape[2]) == int(x.shape[-1])
        and getattr(conv_layer, "groups", 1) == int(x.shape[-1])
        and getattr(conv_layer, "stride", (1,)) in (1, (1,))
        and getattr(conv_layer, "dilation", (1,)) in (1, (1,))
    )
    is_causal_conv = is_depthwise_1d and getattr(conv_layer, "padding", None) in (((d_conv - 1, 0),), [(d_conv - 1, 0)])

    if is_depthwise_1d and (has_prefix or is_causal_conv) and weight is not None:
        conv_dtype = getattr(conv_layer, "dtype", None) or jnp.promote_types(x.dtype, weight.dtype)
        prefix = conv_state[:, :, 1:].transpose(0, 2, 1) if has_prefix and conv_state is not None else None
        output = causal_depthwise_conv1d_sp(
            x,
            weight,
            seq_dim=1,
            bias=bias_value,
            prefix=prefix,
            compute_dtype=conv_dtype,
            accum_dtype=jnp.promote_types(conv_dtype, jnp.float32),
            output_dtype=output_dtype,
            sp_axis=sp_axis,
        )
        if activation is not None:
            output = activation(output).astype(output_dtype)
    else:
        conv_input = (
            jnp.concatenate((conv_state[:, :, 1:].transpose(0, 2, 1).astype(x.dtype), x), axis=1) if has_prefix else x
        )
        output = conv_layer(conv_input).astype(output_dtype)
        if activation is not None:
            output = activation(output).astype(output_dtype)
        if has_prefix:
            output = output[:, -seq_len:, :]

    if seq_len >= d_conv:
        new_state = x[:, -d_conv:, :].transpose(0, 2, 1)
    elif conv_state is not None and (reuse_partial_state or has_prefix):
        new_state = jnp.concatenate((conv_state[:, :, seq_len:], x.transpose(0, 2, 1)), axis=-1)
    else:
        new_state = jnp.pad(x.transpose(0, 2, 1), ((0, 0), (0, 0), (d_conv - seq_len, 0)))
    return output, new_state
