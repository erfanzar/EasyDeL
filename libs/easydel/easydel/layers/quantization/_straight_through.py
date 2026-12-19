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

"""Table-driven straight-through estimator (STE) functions for quantization-aware training."""

from __future__ import annotations

import typing as tp

import jax
from eformer.jaximus import ste
from ejkernel.quantization import dequantize as ej_dequantize  # pyright: ignore[reportMissingTypeStubs]
from ejkernel.quantization import quantize as ej_quantize  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp

from ._configs import (
    QuantizationConfig,
    QuantizationType,
    resolve_ejkernel_quant_params,
    resolve_jax_native_dtype,
)

_EJKERNEL_STE_TYPES = frozenset(
    {
        QuantizationType.AFFINE,
        QuantizationType.INT8,
        QuantizationType.NF4,
        QuantizationType.MXFP4,
        QuantizationType.MXFP8,
        QuantizationType.NVFP4,
        QuantizationType.NVFP8,
    }
)


def _ejkernel_dequantized(weights: jax.Array, *, mode: str, group_size: int, bits: int) -> jax.Array:
    """Round-trip ``weights`` through ejkernel quantize/dequantize, undoing the layout swap."""
    if weights.ndim < 2:
        raise ValueError(
            f"Quantization-aware training needs a 2-D or higher weight to group over, got shape {weights.shape}. "
            "1-D tensors (norm gains, biases) are not quantization targets; select layers by module path instead of "
            "mapping the straight-through estimator over every leaf."
        )
    if mode == "affine":
        wq, scales, biases = ej_quantize(weights, group_size=group_size, bits=bits, mode=mode)
    else:
        wq, scales = ej_quantize(weights, group_size=group_size, bits=bits, mode=mode)
        biases = None
    dequantized = ej_dequantize(wq, scales, biases, group_size=group_size, bits=bits, mode=mode)
    return jnp.swapaxes(dequantized, -2, -1).astype(weights.dtype)


def _straight_through_ejkernel(weights: jax.Array, *, mode: str, group_size: int, bits: int) -> jax.Array:
    """Straight-through wrapper around :func:`_ejkernel_dequantized` (closing over static params for ``custom_vjp``)."""

    @ste
    def round_trip(w: jax.Array) -> jax.Array:
        return _ejkernel_dequantized(w, mode=mode, group_size=group_size, bits=bits)

    return round_trip(weights)


def _straight_through_cast(weights: jax.Array, *, dtype: jnp.dtype) -> jax.Array:
    """Straight-through cast to a JAX-native low-precision dtype."""

    @ste
    def cast(w: jax.Array) -> jax.Array:
        return w.astype(dtype)

    return cast(weights)


def _make_fixed_ejkernel_ste(mode: str, group_size: int, bits: int, doc: str) -> tp.Callable[[jax.Array], jax.Array]:
    def _fn(weights: jax.Array) -> jax.Array:
        return _straight_through_ejkernel(weights, mode=mode, group_size=group_size, bits=bits)

    _fn.__doc__ = doc
    return _fn


straight_through_mxfp8 = _make_fixed_ejkernel_ste(
    "mxfp8", 32, 8, "STE-quantize ``weights`` to MXFP8 (E4M3 + E8M0 per 32-wide group)."
)
straight_through_mxfp8.__name__ = "straight_through_mxfp8"

straight_through_nvfp8 = _make_fixed_ejkernel_ste(
    "nvfp8", 16, 8, "STE-quantize ``weights`` to NVIDIA FP8 (E4M3 per 16-wide group)."
)
straight_through_nvfp8.__name__ = "straight_through_nvfp8"

straight_through_mxfp4 = _make_fixed_ejkernel_ste(
    "mxfp4", 32, 4, "STE-quantize ``weights`` to MXFP4 (E2M1 + E8M0 per 32-wide group)."
)
straight_through_mxfp4.__name__ = "straight_through_mxfp4"


def straight_through_nf4(weights: jax.Array, block_size: int = 64) -> jax.Array:
    """STE-quantize ``weights`` to 4-bit NormalFloat (QLoRA's NF4)."""
    return _straight_through_ejkernel(weights, mode="nf4", group_size=int(block_size), bits=4)


def straight_through_8bit(weights: jax.Array, axis: int | None = None, *, group_size: int = 64) -> jax.Array:
    """STE-quantize ``weights`` to 8-bit affine (per-group scale + bias)."""
    del axis
    return _straight_through_ejkernel(weights, mode="affine", group_size=int(group_size), bits=8)


def straight_through_channelwise(weights: jax.Array, bits: int = 8) -> jax.Array:
    """STE-quantize ``weights`` per output channel over the full contraction axis."""
    if bits not in (8, 4):
        raise ValueError(f"Channelwise quantization supports 8 or 4 bits, got {bits}.")
    if weights.ndim < 2:
        raise ValueError(
            f"Channelwise quantization reduces over the contraction axis and needs a 2-D or higher weight, "
            f"got shape {weights.shape}."
        )
    from easydel.layers.linears._linear_quantized import channelwise_quantize_array

    @ste
    def round_trip(w: jax.Array) -> jax.Array:
        codes, scales, _ = channelwise_quantize_array(w, bits)
        return (codes.astype(jnp.float32) * scales).astype(w.dtype)

    return round_trip(weights)


def straight_through_1bit(weights: jax.Array, axis: int | None = None) -> jax.Array:
    """STE-quantize ``weights`` to 1-bit ``{-1, +1}`` via sign (mapping exact zeros to ``+1``)."""
    del axis

    @ste
    def binarize(w: jax.Array) -> jax.Array:
        signs = jnp.sign(w)
        return jnp.where(signs == 0, 1, signs).astype(w.dtype)

    return binarize(weights)


def _ste_ternary(array: jax.Array, _config: QuantizationConfig | None, _gs: int | None) -> jax.Array:
    from ._quants import quantize

    @ste
    def ternarize(weights: jax.Array) -> jax.Array:
        return quantize(weights, dtype=QuantizationType.TERNARY, simulate=True)

    return ternarize(array)


def _ste_channelwise(array: jax.Array, config: QuantizationConfig | None, _gs: int | None) -> jax.Array:
    bits = config.bits if config is not None and config.bits is not None else 8
    return straight_through_channelwise(array, bits=bits)


_SPECIAL_STE_HANDLERS: dict[
    QuantizationType, tp.Callable[[jax.Array, QuantizationConfig | None, int | None], jax.Array]
] = {
    QuantizationType.BINARY: lambda a, _c, _g: straight_through_1bit(a),
    QuantizationType.TERNARY: _ste_ternary,
    QuantizationType.CHANNELWISE: _ste_channelwise,
}


def straight_through(
    array: jax.Array,
    config: QuantizationConfig | None = None,
    dtype: QuantizationType | str | None = None,
    group_size: int | None = None,
) -> jax.Array:
    """Dispatch to the appropriate STE quantization for ``dtype`` (the QAT entry point)."""
    if config is not None:
        dtype = config.dtype
        group_size = config.group_size
    elif dtype is None:
        dtype = QuantizationType.NF4
    if isinstance(dtype, str):
        dtype = QuantizationType(dtype)

    if handler := _SPECIAL_STE_HANDLERS.get(dtype):
        return handler(array, config, group_size)

    if config is not None and config.jax_native:
        jax_dtype = resolve_jax_native_dtype(dtype)
        if jax_dtype is not None:
            return _straight_through_cast(array, dtype=jax_dtype)

    if dtype in _EJKERNEL_STE_TYPES:
        cfg = config if config is not None else QuantizationConfig(dtype=dtype, group_size=group_size)
        mode, resolved_gs, bits, _ = resolve_ejkernel_quant_params(cfg)
        return _straight_through_ejkernel(array, mode=mode, group_size=resolved_gs, bits=bits)

    supported = ", ".join(t.value for t in QuantizationType)
    raise ValueError(f"Unsupported quantization type: {dtype}. Supported types: {supported}")
