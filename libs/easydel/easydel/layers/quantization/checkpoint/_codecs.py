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

"""Pure per-encoding decoders producing dense ``[in_features, out_features]`` float arrays."""

from __future__ import annotations

import typing as tp

from jax import numpy as jnp

from ._decode import (
    decode_e4m3_scale,
    decode_e8m0_scale,
    dequantize_with_scale,
    expand_scale,
    unpack_uint8_to_e2m1,
    unpack_uint32_to_uint4,
)

if tp.TYPE_CHECKING:
    from jax import Array


def _swap_last_two(array: Array) -> Array:
    return jnp.swapaxes(array, -1, -2)


def decode_scaled_elements(
    weight: Array,
    scale: Array,
    *,
    transpose: bool = True,
    dtype: jnp.dtype = jnp.float32,
    block_shape: tp.Sequence[int] | None = None,
    scale_fmt: str | None = None,
) -> Array:
    """Decode element-wise-scaled weights (fp8, mxfp8, int8, per-tensor/channel/block)."""
    fmt = str(scale_fmt or "").lower()
    if fmt in {"ue8m0", "e8m0"} or scale.dtype == jnp.float8_e8m0fnu:
        scale = decode_e8m0_scale(scale, dtype=jnp.float32)
    dense = dequantize_with_scale(weight, scale, dtype=dtype, block_shape=block_shape, channel_axis=-2)
    return _swap_last_two(dense) if transpose else dense


def decode_awq_int4(
    qweight: Array,
    scales: Array,
    qzeros: Array | None,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    """Decode an AWQ ``uint4`` weight (already in ``[in, out]`` layout)."""
    codes = unpack_uint32_to_uint4(qweight.astype(jnp.uint32), axis=-1, awq_order=True)
    zeros = (
        unpack_uint32_to_uint4(qzeros.astype(jnp.uint32), axis=-1, awq_order=True).astype(jnp.float32)
        if qzeros is not None
        else None
    )
    return dequantize_with_scale(codes, scales, zero_point=zeros, dtype=dtype, channel_axis=-1)


def _unpack_gptq_codes(packed: Array, bits: int, axis: int) -> Array:
    """Unpack GPTQ's little-endian bitstream (2, 3, 4, or 8 bits, including cross-word 3-bit lanes)."""
    words = jnp.moveaxis(packed.astype(jnp.uint32), axis, -1)
    bit_positions = jnp.arange(words.shape[-1] * 32 // bits, dtype=jnp.uint32) * bits
    word_index, shift = bit_positions // 32, bit_positions % 32
    low = jnp.take(words, word_index, axis=-1) >> shift
    high = jnp.take(words, jnp.minimum(word_index + 1, words.shape[-1] - 1), axis=-1)
    high = jnp.where(shift + bits > 32, high << ((32 - shift) % 32), 0)
    codes = ((low | high) & ((1 << bits) - 1)).astype(jnp.uint8)
    return jnp.moveaxis(codes, -1, axis)


def decode_gptq_int4(
    qweight: Array,
    scales: Array,
    qzeros: Array | None,
    *,
    g_idx: Array | None = None,
    zero_point_offset: int = 1,
    dtype: jnp.dtype = jnp.float32,
    bits: int = 4,
) -> Array:
    """Decode a GPTQ 2/3/4/8-bit weight (with optional ``desc_act`` ``g_idx``) into ``[in, out]``."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported GPTQ source bit width: {bits}.")
    codes = _unpack_gptq_codes(qweight, bits, axis=-2)
    if g_idx is not None:
        codes = codes[..., : g_idx.shape[-1], :]
    zeros = None
    if qzeros is not None:
        zeros = _unpack_gptq_codes(qzeros, bits, axis=-1)[..., : scales.shape[-1]].astype(jnp.float32) + float(
            zero_point_offset
        )
    if g_idx is not None:
        row_index = g_idx.astype(jnp.int32)
        row_scales = jnp.take(scales.astype(jnp.float32), row_index, axis=-2)
        values = codes.astype(jnp.float32)
        if zeros is not None:
            values = values - jnp.take(zeros, row_index, axis=-2)
        return (values * row_scales).astype(dtype)
    return dequantize_with_scale(codes, scales, zero_point=zeros, dtype=dtype, channel_axis=-1)


def decode_compressed_int4(
    weight_packed: Array,
    weight_scale: Array,
    *,
    transpose: bool = True,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    """Decode a compressed-tensors symmetric ``pack-quantized`` int4 weight."""
    codes = unpack_uint32_to_uint4(weight_packed.astype(jnp.uint32), axis=-1, awq_order=False)
    dense = ((codes.astype(jnp.float32) - 8.0) * expand_scale(weight_scale, codes.shape, channel_axis=-2)).astype(dtype)
    return _swap_last_two(dense) if transpose else dense


def _decode_e2m1_blocks(
    packed: Array,
    scales: Array,
    scale_decoder: tp.Callable[[Array], Array],
    *,
    transpose: bool,
    dtype: jnp.dtype,
) -> Array:
    codes = unpack_uint8_to_e2m1(packed, axis=-1).astype(jnp.float32)
    dense = (codes * expand_scale(scale_decoder(scales), codes.shape, channel_axis=-2)).astype(dtype)
    return _swap_last_two(dense) if transpose else dense


def decode_mxfp4(
    blocks: Array,
    scales: Array,
    *,
    transpose: bool = True,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    """Decode an MXFP4 weight (E2M1 elements with E8M0 shared exponents)."""
    return _decode_e2m1_blocks(blocks, scales, decode_e8m0_scale, transpose=transpose, dtype=dtype)


def decode_nvfp4(
    weight_packed: Array,
    weight_scale: Array,
    *,
    transpose: bool = True,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    """Decode an NVFP4 weight's block level (E2M1 + E4M3), leaving its global scale out."""
    return _decode_e2m1_blocks(weight_packed, weight_scale, decode_e4m3_scale, transpose=transpose, dtype=dtype)
