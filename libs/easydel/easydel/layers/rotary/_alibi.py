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

"""Shared ALiBi (Attention with Linear Biases) slope and bias builders.

Unifies the two ALiBi conventions used in EasyDeL's model zoo:

- ``"bloom"`` (BLOOM / Falcon): geometric series based on the largest power of
  two ``<= num_heads``, extending extra heads via odd powers of the next
  power-of-two base.
- ``"mpt"`` (MosaicML MPT): geometric series based on the smallest power of
  two ``>= num_heads`` capped by ``alibi_bias_max``, interleaving odd/even
  entries and truncating when ``num_heads`` is not a power of two.
"""

from __future__ import annotations

import math
import typing as tp

from jax import numpy as jnp
from jaxtyping import Array

AlibiStyle = tp.Literal["bloom", "mpt"]

__all__ = (
    "AlibiStyle",
    "build_alibi_bias",
    "compute_alibi_slopes",
)


def compute_alibi_slopes(
    num_heads: int,
    *,
    style: AlibiStyle = "bloom",
    alibi_bias_max: int = 8,
) -> Array:
    """Compute per-head geometric ALiBi slopes in float32.

    Args:
        num_heads: Positive number of attention heads.
        style: Slope schedule convention: ``"bloom"`` (BLOOM / Falcon) or
            ``"mpt"`` (MosaicML MPT).
        alibi_bias_max: Maximum slope exponent numerator used by ``"mpt"``
            (default ``8``). Ignored for ``"bloom"``.

    Returns:
        Float32 array of shape ``(num_heads,)``.

    Raises:
        ValueError: If ``num_heads < 1`` or ``style`` is unknown.
    """
    num_heads = int(num_heads)
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}.")
    if style == "bloom":
        cp2 = 2 ** math.floor(math.log2(num_heads))
        base = jnp.asarray(2 ** (-(2 ** -(math.log2(cp2) - 3))), dtype=jnp.float32)
        powers = jnp.arange(1, 1 + cp2, dtype=jnp.float32)
        slopes = jnp.power(base, powers)
        if cp2 != num_heads:
            extra_base = jnp.asarray(2 ** (-(2 ** -(math.log2(2 * cp2) - 3))), dtype=jnp.float32)
            num_rem_heads = min(cp2, num_heads - cp2)
            extra_power = jnp.arange(1, 1 + 2 * num_rem_heads, 2, dtype=jnp.float32)
            slopes = jnp.concatenate([slopes, jnp.power(extra_base, extra_power)], axis=0)
        return slopes
    if style == "mpt":
        num_heads_power_of_2 = 2 ** math.ceil(math.log2(num_heads))
        base = jnp.arange(1, num_heads_power_of_2 + 1, dtype=jnp.int32).astype(jnp.float32)
        base = base * (alibi_bias_max / num_heads_power_of_2)
        slopes = 1.0 / jnp.power(2, base)
        if num_heads_power_of_2 != num_heads:
            slopes = jnp.concatenate([slopes[1::2], slopes[::2]], axis=0)[:num_heads]
        return slopes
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
    """Build additive ALiBi position biases for attention logits.

    - For ``style="bloom"`` (Falcon / BLOOM): multiplies per-head slopes by
      ``kv_positions`` (or cumulative ``attention_mask`` positions when
      ``kv_positions is None``, or ``arange(sequence_length)`` when both are
      omitted), returning shape ``(batch_size, num_heads, 1, sequence_length)``.
      Defaults to ``bfloat16`` to match Falcon's historical bias dtype unless
      ``dtype`` is explicitly specified.
    - For ``style="mpt"`` (MosaicML MPT): multiplies per-head slopes by
      non-positive key offsets ``arange(1 - sequence_length, 1)``, returning
      shape ``(1, num_heads, 1, sequence_length)`` in ``float32`` (or ``dtype``).

    Args:
        num_heads: Positive number of attention heads.
        style: ``"bloom"`` or ``"mpt"``.
        sequence_length: Sequence length (required for ``"mpt"``; optional fallback
            for ``"bloom"`` when neither ``attention_mask`` nor ``kv_positions`` is given).
        attention_mask: Optional ``(batch_size, sequence_length)`` token mask
            for ``"bloom"`` (marks real tokens as ``1`` and padding as ``0``).
        kv_positions: Optional ``(batch_size, sequence_length)`` per-key position
            indices for packed multi-document ``"bloom"`` sequences.
        alibi_bias_max: Maximum slope exponent numerator for ``"mpt"`` (default ``8``).
        dtype: Optional output dtype override.

    Returns:
        Additive ALiBi bias tensor of shape ``(batch_or_1, num_heads, 1, sequence_length)``.

    Raises:
        ValueError: If required length/mask inputs are missing or ``style`` is unknown.
    """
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
        slope_dtype = jnp.bfloat16 if dtype is None else dtype
        alibi = slopes[..., jnp.newaxis].astype(slope_dtype) * arange_tensor
        return alibi.reshape(batch_size, int(num_heads), 1, seq_len)

    if style == "mpt":
        if sequence_length is None or sequence_length < 0:
            raise ValueError(f"style='mpt' requires a non-negative sequence_length, got {sequence_length}.")
        seq_len = int(sequence_length)
        alibi = jnp.arange(1 - seq_len, 1, dtype=jnp.int32).reshape(1, 1, 1, seq_len)
        bias = alibi * slopes.reshape(1, int(num_heads), 1, 1)
        return bias if dtype is None else bias.astype(dtype)

    raise ValueError(f"Unknown ALiBi style {style!r}; expected 'bloom' or 'mpt'.")
