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

"""Shared sinusoidal positional embedding helpers (Whisper / Qwen3-Omni audio encoders)."""

from __future__ import annotations

import math

import jax
from jax import Array
from jax import numpy as jnp

__all__ = (
    "create_sinusoidal_positions",
    "sinusoidal_embedding_init",
)


def create_sinusoidal_positions(
    length: int,
    channels: int,
    max_timescale: float = 10000.0,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    """Create sinusoidal positional embeddings of shape ``(length, channels)``.

    Matches the Whisper / Qwen3-Omni-MoE audio encoder convention:
    ``[sin(t * inv_timescales), cos(t * inv_timescales)]`` with logarithmically
    spaced inverse timescales spanning ``1.0`` down to ``1.0 / max_timescale``.

    Args:
        length: Sequence length (non-negative integer).
        channels: Embedding channel width (must be a positive even integer).
        max_timescale: Maximum sinusoidal period (defaults to ``10000.0``).
        dtype: Output array dtype (defaults to ``jnp.float32``).

    Returns:
        Array of shape ``(length, channels)`` with dtype ``dtype``.

    Raises:
        ValueError: If ``length < 0``, ``channels`` is not a positive even
            integer, or ``max_timescale <= 0``.
    """
    length = int(length)
    channels = int(channels)
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}.")
    if channels < 2 or channels % 2 != 0:
        raise ValueError(
            f"Number of channels has to be a positive even integer for sinusoidal positional embeddings, got {channels}."
        )
    if max_timescale <= 0:
        raise ValueError(f"max_timescale must be positive, got {max_timescale}.")

    half = channels // 2
    if half == 1:
        inv_timescales = jnp.ones((1,), dtype=jnp.float32)
    else:
        log_timescale_increment = math.log(float(max_timescale)) / (half - 1)
        inv_timescales = jnp.exp(-log_timescale_increment * jnp.arange(half, dtype=jnp.float32))
    scaled_time = jnp.arange(length, dtype=jnp.float32)[:, None] * inv_timescales[None, :]
    return jnp.concatenate([jnp.sin(scaled_time), jnp.cos(scaled_time)], axis=1).astype(dtype)


def sinusoidal_embedding_init(
    key: jax.Array | None,
    shape: tuple[int, int],
    dtype: jnp.dtype = jnp.float32,
    *,
    max_timescale: float = 10000.0,
) -> Array:
    """JAX initializer wrapper around :func:`create_sinusoidal_positions`.

    Args:
        key: Unused PRNG key (accepted for standard JAX initializer compatibility).
        shape: ``(length, channels)`` matrix shape.
        dtype: Target dtype of the embedding table.
        max_timescale: Maximum sinusoidal period (defaults to ``10000.0``).

    Returns:
        Sinusoidal positional embedding array of shape ``shape`` and dtype ``dtype``.
    """
    del key
    length, channels = shape
    return create_sinusoidal_positions(length, channels, max_timescale=max_timescale, dtype=dtype)
