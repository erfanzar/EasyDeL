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

"""Depthwise-convolution state helpers for linear-attention modules.

Linear-attention architectures (GatedDeltaNet, KDA, Mamba, etc.) typically use a
short causal depthwise convolution to inject local context before the recurrent
kernel.  During training/prefill this convolution runs normally, but during
single-token decode it must be implemented as a rolling state buffer plus a
manual dot-product over the cached window.

This module extracts that logic into reusable free functions so that every
linear-attention model can share a single, tested implementation instead of
inlining it in each ``__call__``.

Key Functions:
    ``shift_conv_state_left``
        Shift a ``[batch, dim, d_conv]`` state buffer one position left and
        insert the newest token at the rightmost slot.

    ``apply_manual_depthwise_conv``
        Compute the depthwise-conv output from the cached state window and
        the conv kernel, with optional activation (default: SiLU).

    ``apply_conv_with_state``
        All-in-one helper that handles both the training path (full ``nn.Conv``)
        and the decode path (shift + manual conv), returning the updated state
        in both cases.
"""

from __future__ import annotations

import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from spectrax import nn

from easydel.infra.sequence_packing import (
    causal_depthwise_conv1d_sp,
    normalize_packed_segment_ids,
    resolve_sp_halo_context,
    segmented_depthwise_causal_conv1d,
)
from easydel.layers.norms import lowfloats
from easydel.utils.helpers import check_bool_flag


def shift_conv_state_left(
    conv_state: Array,
    new_value: Array,
) -> Array:
    """Shift a causal convolution cache one position left and append the newest token.

    This implements the rolling-buffer update for depthwise causal convolution
    state during autoregressive decoding.  The oldest (leftmost) time step is
    discarded and ``new_value`` is placed at the rightmost position.

    Args:
        conv_state: Existing convolution state of shape
            ``[batch, dim, d_conv]``.
        new_value: The new token's features, shape ``[batch, dim]``.

    Returns:
        Updated convolution state with the same shape as ``conv_state``.
    """
    return jnp.concatenate(
        (
            jax.lax.dynamic_slice_in_dim(conv_state, 1, conv_state.shape[-1] - 1, axis=-1),
            new_value[..., None],
        ),
        axis=-1,
    )


def apply_manual_depthwise_conv(
    conv_state: Array,
    kernel: Array,
    *,
    output_dtype: jnp.dtype,
    activation: tp.Callable[[Array], Array] | None = jax.nn.silu,
) -> Array:
    """Compute a depthwise convolution from the cached state and kernel.

    During decode (``seq_len == 1``), the full ``nn.Conv`` is replaced by a
    manual element-wise multiply-and-reduce over the state buffer.  This avoids
    the overhead of JAX's general convolution for a single output position.

    Upcasts to ``float32`` when either operand is a low-precision float
    (fp8 / fp4) to preserve numerical fidelity through the SiLU activation.

    Args:
        conv_state: Convolution state of shape ``[batch, dim, d_conv]``.
        kernel: Depthwise convolution kernel of shape ``[dim, d_conv]``
            (already transposed from SpecTrax's ``[kernel_size, 1, dim]`` layout).
        output_dtype: Data type to cast the output to.
        activation: Pointwise activation applied after the dot product.
            Defaults to ``jax.nn.silu``.  Pass ``None`` to skip.

    Returns:
        Convolution output of shape ``[batch, dim]``, cast to ``output_dtype``.
    """
    if conv_state.dtype in lowfloats or kernel.dtype in lowfloats:
        compute_dtype = jnp.float32
    else:
        compute_dtype = jnp.promote_types(conv_state.dtype, kernel.dtype)
    conv_output = jnp.sum(
        conv_state.astype(compute_dtype) * kernel.astype(compute_dtype)[None, :, :],
        axis=-1,
    )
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
    fused_mesh: tp.Any = None,
    fused_batch_axis: tp.Any = None,
    return_state: bool = True,
) -> tuple[
    Float[Array, "batch seq_len dim"],
    Float[Array, "batch dim d_conv"] | None,
]:
    """Run a causal depthwise convolution and maintain its rolling state.

    Transparently handles two execution modes:

    **Decode** (``is_inference=True`` and ``conv_state`` is not ``None``):
        Shifts the state buffer left, inserts the single input token, then
        computes the output via :func:`apply_manual_depthwise_conv`.

    **Train / prefill** (all other cases):
        Runs the full ``nn.Conv`` layer, then captures the trailing ``d_conv``
        inputs as the new state for future decode steps.

    The ``reuse_partial_state`` flag controls what happens when the input
    sequence is shorter than ``d_conv`` during prefill:

    - ``False`` (default, Qwen3Next convention): pad the state with zeros on
      the left.
    - ``True`` (KDA convention): keep the rightmost portion of the existing
      ``conv_state`` as prefix.

    Args:
        x: Input tensor of shape ``[batch, seq_len, dim]``.
        conv_layer: A Spectrux ``nn.Conv1d`` or ``nn.Conv2d`` module configured for depthwise causal
            convolution.
        conv_state: Previous convolution state of shape
            ``[batch, dim, d_conv]``, or ``None`` if no cache exists yet.
        is_inference: Whether the model is in single-token decode mode.
        d_conv: Convolution kernel / state window size.
        output_dtype: Data type for the convolution output.
        activation: Pointwise activation applied to the convolution output.
            Defaults to ``jax.nn.silu``.
        reuse_partial_state: When ``True`` and ``seq_len < d_conv``, preserve
            the rightmost cached prefix instead of zero-padding.
        segment_ids: Optional packed segment ids. When provided, the prefill
            convolution resets its rolling window at segment boundaries.
        return_state: When ``False``, skip extracting and transposing the
            trailing ``d_conv`` state slice and return ``(output, None)``
            (used on uncached training steps where conv state is discarded).

    Returns:
        A tuple of ``(output, new_state)`` where:

        - ``output`` has shape ``[batch, seq_len, dim]``.
        - ``new_state`` has shape ``[batch, dim, d_conv]`` (or ``None`` when
          no cache was provided and the layer is in training mode without
          cache).
    """
    _, seq_len, _ = x.shape

    if is_inference and conv_state is not None:
        new_state = shift_conv_state_left(conv_state, x[:, 0, :].astype(conv_state.dtype))
        kernel = conv_layer.weight.value.squeeze(1).T
        output = apply_manual_depthwise_conv(
            new_state,
            kernel,
            output_dtype=output_dtype,
            activation=activation,
        )[:, None, :]
        if segment_ids is not None:
            # Padding tokens (negative segment id) keep the cached window and emit zeros.
            valid = normalize_packed_segment_ids(segment_ids, 1, pad_from_last=False)[:, 0] >= 0
            new_state = jnp.where(valid[:, None, None], new_state, conv_state)
            output = jnp.where(valid[:, None, None], output, 0).astype(output.dtype)
        return output, new_state

    if segment_ids is not None:
        kernel = conv_layer.weight.value.squeeze(1).T
        bias = getattr(conv_layer, "bias", None)
        bias_value = None if bias is None else bias.value
        segment_ids = normalize_packed_segment_ids(segment_ids, seq_len, pad_from_last=False)
        output, new_state = segmented_depthwise_causal_conv1d(
            x,
            kernel,
            segment_ids,
            bias=bias_value,
            initial_state=conv_state if reuse_partial_state else None,
            activation=activation,
            output_dtype=output_dtype,
            sp_axis=sp_axis,
        )
        return output, new_state

    # For a cached multi-token continuation, the first d_conv-1 outputs
    # depend on projections from the preceding chunk. Avoid concatenating the
    # prefix onto ``x`` (which creates an L + d_conv - 1 tensor that breaks SP
    # divisibility) by running the length-preserving causal conv helper instead.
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
    conv_padding = getattr(conv_layer, "padding", None)
    is_causal_conv = is_depthwise_1d and conv_padding in (((d_conv - 1, 0),), [(d_conv - 1, 0)])

    use_sp_length_preserving = is_depthwise_1d and (has_prefix or is_causal_conv)

    if use_sp_length_preserving and weight is not None:
        bias = getattr(conv_layer, "bias", None)
        bias_value = None if bias is None else bias.value
        conv_dtype = getattr(conv_layer, "dtype", None) or jnp.promote_types(x.dtype, weight.dtype)
        prefix = conv_state[:, :, 1:].transpose(0, 2, 1) if has_prefix and conv_state is not None else None
        _, active_sp, _, _ = resolve_sp_halo_context(x, seq_len, d_conv - 1, seq_dim=1, sp_axis=sp_axis)
        act_name = "silu" if activation is jax.nn.silu else (None if activation is None else "unsupported")
        if (
            jax.default_backend() == "gpu"
            and not check_bool_flag("FORCE_NATIVE_RUNTIME", False)
            and active_sp is None
            and prefix is None
            and act_name != "unsupported"
            and x.dtype in (jnp.bfloat16, jnp.float16, jnp.float32)
        ):
            from ejkernel.modules import causal_conv1d as _ejkernel_causal_conv1d
            from jax.sharding import PartitionSpec

            kernel_2d = weight[:, 0, :].T
            conv_mesh = conv_in_specs = conv_out_specs = None
            ambient = jax.sharding.get_abstract_mesh()
            if (ambient.empty or not ambient.manual_axes) and fused_mesh is not None and fused_batch_axis is not None:
                conv_mesh = fused_mesh
                conv_in_specs = (
                    PartitionSpec(fused_batch_axis, None, None),
                    PartitionSpec(None, None),
                    PartitionSpec(None),
                    PartitionSpec(fused_batch_axis, None, None),
                    PartitionSpec(fused_batch_axis, None),
                )
                conv_out_specs = PartitionSpec(fused_batch_axis, None, None)
            output = _ejkernel_causal_conv1d(
                x,
                kernel_2d,
                bias_value,
                None,
                None,
                activation=act_name,
                return_conv_state=False,
                mesh=conv_mesh,
                in_specs=conv_in_specs,
                out_specs=conv_out_specs,
            ).astype(output_dtype)
        else:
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
        # Match the decode path by promoting the conv result before the activation.
        output = conv_layer(conv_input).astype(output_dtype)
        if activation is not None:
            output = activation(output).astype(output_dtype)
        if has_prefix:
            output = output[:, -seq_len:, :]

    if not return_state:
        return output, None

    if seq_len >= d_conv:
        new_state = x[:, -d_conv:, :].transpose(0, 2, 1)
    else:
        x_transposed = x.transpose(0, 2, 1)
        if conv_state is not None and (reuse_partial_state or has_prefix):
            new_state = jnp.concatenate(
                (
                    conv_state[:, :, seq_len:],
                    x_transposed,
                ),
                axis=-1,
            )
        else:
            new_state = jnp.pad(
                x_transposed,
                ((0, 0), (0, 0), (d_conv - seq_len, 0)),
            )

    return output, new_state
