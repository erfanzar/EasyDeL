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

"""Low-level bit-unpacking and scale-expansion primitives for checkpoint adapters."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp

if tp.TYPE_CHECKING:
    from jax import Array

AWQ_REVERSE_ORDER: tuple[int, ...] = (0, 4, 1, 5, 2, 6, 3, 7)
SUPPORTED_AFFINE_GROUP_SIZES: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)


def _unpack_bitcast(
    packed: Array,
    *,
    expected_dtype: jnp.dtype,
    target_dtype: jnp.dtype,
    factor: int,
    axis: int,
    label: str,
    lane_perm: tuple[int, ...] | None = None,
) -> Array:
    if packed.dtype != expected_dtype:
        raise ValueError(f"Expected {label}, got {packed.dtype}.")
    axis = axis % packed.ndim
    lanes = jax.lax.bitcast_convert_type(packed, target_dtype)
    if lane_perm is not None:
        lanes = lanes[..., lane_perm]
    lanes = jnp.moveaxis(lanes, -1, axis + 1)
    shape = list(packed.shape)
    shape[axis] = packed.shape[axis] * factor
    return lanes.reshape(shape)


def unpack_uint32_to_uint4(packed: Array, *, axis: int = -1, awq_order: bool = False) -> Array:
    """Expand ``uint32`` lanes into eight packed ``uint4`` values along ``axis``."""
    return _unpack_bitcast(
        packed,
        expected_dtype=jnp.uint32,
        target_dtype=jnp.uint4,
        factor=8,
        axis=axis,
        label="uint32 packed codes",
        lane_perm=AWQ_REVERSE_ORDER if awq_order else None,
    )


def unpack_uint8_to_e2m1(packed: Array, *, axis: int = -1) -> Array:
    """Expand ``uint8`` lanes into two packed ``float4_e2m1fn`` values along ``axis``."""
    return _unpack_bitcast(
        packed,
        expected_dtype=jnp.uint8,
        target_dtype=jnp.float4_e2m1fn,
        factor=2,
        axis=axis,
        label="uint8 packed E2M1 codes",
    )


def decode_e8m0_scale(codes: Array, *, dtype: jnp.dtype = jnp.float32) -> Array:
    """Decode MX shared-exponent (E8M0) ``uint8`` codes (or pass floats through)."""
    if codes.dtype != jnp.uint8:
        return codes.astype(dtype)
    return jax.lax.bitcast_convert_type(codes, jnp.float8_e8m0fnu).astype(dtype)


def decode_e4m3_scale(codes: Array, *, dtype: jnp.dtype = jnp.float32) -> Array:
    """Decode NVFP4 per-block (E4M3) ``uint8`` codes (or cast float/fp8 inputs)."""
    if codes.dtype == jnp.uint8:
        return jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn).astype(dtype)
    return codes.astype(dtype)


def _resolve_channel_axis(length: int, shape: tuple[int, ...], channel_axis: int | None) -> int:
    if channel_axis is not None:
        axis = channel_axis % len(shape)
        if shape[axis] != length:
            raise ValueError(
                f"channel_axis={channel_axis} selects a weight axis of {shape[axis]}, but the scale has "
                f"{length} entries (weight shape {shape})."
            )
        return axis
    matches = [axis for axis, dim in enumerate(shape) if dim == length]
    if not matches:
        raise ValueError(f"1-D scale of length {length} matches neither axis of weight shape {shape}.")
    if len(matches) > 1:
        raise ValueError(
            f"1-D scale of length {length} is ambiguous for square weight shape {shape}: it could index "
            f"either axis. Pass channel_axis to say which one the checkpoint's layout uses."
        )
    return matches[0]


def expand_scale(
    scale: Array,
    shape: tp.Sequence[int],
    *,
    block_shape: tp.Sequence[int] | None = None,
    channel_axis: int | None = None,
) -> Array:
    """Broadcast per-tensor, per-channel, per-group, or per-block scales to ``shape`` in float32."""
    scale = scale.astype(jnp.float32)
    shape = tuple(int(dim) for dim in shape)
    if scale.ndim == 0:
        return jnp.broadcast_to(scale, shape)
    if scale.ndim == 1 and len(shape) == 2:
        entries = scale.shape[0]
        axis = _resolve_channel_axis(entries, shape, channel_axis)
        scale = scale.reshape((entries, 1) if axis == 0 else (1, entries))
    if scale.ndim != len(shape):
        raise ValueError(f"Scale rank {scale.ndim} cannot be expanded to weight shape {shape}.")

    blocks: tuple[int | None, ...] = (None,) * len(shape)
    if block_shape:
        declared = tuple(int(dim) for dim in block_shape)
        if len(declared) <= len(shape):
            blocks = (None,) * (len(shape) - len(declared)) + declared

    for axis, (scale_dim, target_dim) in enumerate(zip(scale.shape, shape, strict=True)):
        if scale_dim == target_dim:
            continue
        if scale_dim > target_dim:
            raise ValueError(
                f"Scale axis {axis} has {scale_dim} entries for a weight axis of {target_dim}; scales must be "
                f"coarser than or equal to the weight."
            )
        block = blocks[axis]
        repeats = (
            block
            if (block is not None and block > 0 and scale_dim == -(-target_dim // block))
            else -(-target_dim // scale_dim)
        )
        scale = jnp.repeat(scale, repeats, axis=axis)

    return jax.lax.slice(scale, [0] * len(shape), list(shape))


def dequantize_with_scale(
    codes: Array,
    scale: Array,
    *,
    zero_point: Array | None = None,
    dtype: jnp.dtype = jnp.float32,
    block_shape: tp.Sequence[int] | None = None,
    channel_axis: int | None = None,
) -> Array:
    """Reconstruct dense float values from quantized codes, scales, and optional zero-points."""
    values = codes.astype(jnp.float32)
    if zero_point is not None:
        values = values - expand_scale(zero_point, codes.shape, block_shape=block_shape, channel_axis=channel_axis)
    return (values * expand_scale(scale, codes.shape, block_shape=block_shape, channel_axis=channel_axis)).astype(dtype)


def largest_supported_group_size(contracting_dim: int) -> int:
    """Return the largest affine group size dividing ``contracting_dim`` (or the minimum supported size)."""
    for group_size in sorted(SUPPORTED_AFFINE_GROUP_SIZES, reverse=True):
        if contracting_dim % group_size == 0:
            return group_size
    return min(SUPPORTED_AFFINE_GROUP_SIZES)
