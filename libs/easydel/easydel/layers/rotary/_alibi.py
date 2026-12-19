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

"""Shared ALiBi (Attention with Linear Biases) slope and bias builders (BLOOM/Falcon & MPT)."""

from __future__ import annotations

import math
import typing as tp

from jax import numpy as jnp
from jaxtyping import Array

AlibiStyle = tp.Literal["bloom", "mpt"]

__all__ = ("AlibiStyle", "build_alibi_bias", "compute_alibi_slopes")


def compute_alibi_slopes(
    num_heads: int,
    *,
    style: AlibiStyle = "bloom",
    alibi_bias_max: int = 8,
) -> Array:
    """Compute per-head geometric ALiBi slopes in float32."""
    num_heads = int(num_heads)
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}.")
    if style == "bloom":
        cp2 = 2 ** math.floor(math.log2(num_heads))
        base = jnp.asarray(2 ** (-(2 ** -(math.log2(cp2) - 3))), dtype=jnp.float32)
        slopes = jnp.power(base, jnp.arange(1, 1 + cp2, dtype=jnp.float32))
        if cp2 != num_heads:
            extra_base = jnp.asarray(2 ** (-(2 ** -(math.log2(2 * cp2) - 3))), dtype=jnp.float32)
            num_rem = min(cp2, num_heads - cp2)
            slopes = jnp.concatenate(
                [slopes, jnp.power(extra_base, jnp.arange(1, 1 + 2 * num_rem, 2, dtype=jnp.float32))], axis=0
            )
        return slopes
    if style == "mpt":
        p2 = 2 ** math.ceil(math.log2(num_heads))
        base = jnp.arange(1, p2 + 1, dtype=jnp.int32).astype(jnp.float32) * (alibi_bias_max / p2)
        slopes = 1.0 / jnp.power(2, base)
        return jnp.concatenate([slopes[1::2], slopes[::2]], axis=0)[:num_heads] if p2 != num_heads else slopes
    raise ValueError(f"Unknown ALiBi style {style!r}; expected 'bloom' or 'mpt'.")


def build_alibi_bias(
    num_heads: int,
    *,
    style: AlibiStyle = "bloom",
    sequence_length: int | None = None,
    attention_mask: Array | None = None,
    kv_positions: Array | None = None,
    alibi_bias_max: int = 8,
    dtype: jnp.dtype | None = None,
) -> Array:
    """Build additive ALiBi position biases of shape ``(batch_or_1, num_heads, 1, sequence_length)``."""
    slopes = compute_alibi_slopes(num_heads, style=style, alibi_bias_max=alibi_bias_max)
    if style == "bloom":
        if kv_positions is not None:
            pos = jnp.asarray(kv_positions, dtype=jnp.int32)
            batch_size, seq_len = pos.shape
            if attention_mask is not None:
                pos = pos * jnp.asarray(attention_mask, dtype=jnp.int32)
            arange_tensor = pos[:, jnp.newaxis, :]
        elif attention_mask is not None:
            batch_size, seq_len = attention_mask.shape
            arange_tensor = (((jnp.cumsum(attention_mask, axis=-1)) - 1) * attention_mask)[:, jnp.newaxis, :]
        elif sequence_length is not None:
            if sequence_length < 0:
                raise ValueError(f"sequence_length must be non-negative, got {sequence_length}.")
            batch_size, seq_len = 1, int(sequence_length)
            arange_tensor = jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, jnp.newaxis, :]
        else:
            raise ValueError("style='bloom' requires attention_mask, kv_positions, or sequence_length.")
        alibi = slopes[..., jnp.newaxis].astype(jnp.bfloat16 if dtype is None else dtype) * arange_tensor
        return alibi.reshape(batch_size, int(num_heads), 1, seq_len)

    if style == "mpt":
        if sequence_length is None or sequence_length < 0:
            raise ValueError(f"style='mpt' requires a non-negative sequence_length, got {sequence_length}.")
        seq_len = int(sequence_length)
        bias = jnp.arange(1 - seq_len, 1, dtype=jnp.int32).reshape(1, 1, 1, seq_len) * slopes.reshape(
            1, int(num_heads), 1, 1
        )
        return bias if dtype is None else bias.astype(dtype)

    raise ValueError(f"Unknown ALiBi style {style!r}; expected 'bloom' or 'mpt'.")
