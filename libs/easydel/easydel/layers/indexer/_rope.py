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

"""RoPE helpers for indexer heads."""

from __future__ import annotations

from jax import numpy as jnp
from jaxtyping import Array, Float

from easydel.layers.rotary import apply_rope_interleaved, apply_rope_split_half

__all__ = ("apply_half_freq_rope", "apply_indexer_rope", "truncate_cos_sin")


def truncate_cos_sin(
    cos: Float[Array, "... rotary"],
    sin: Float[Array, "... rotary"],
    width: int | None,
) -> tuple[Float[Array, "... rope"], Float[Array, "... rope"]]:
    """Truncate cos/sin tables along the last axis to ``width`` (or leave unchanged when ``None``)."""
    return (cos, sin) if width is None else (cos[..., :width], sin[..., :width])


def apply_indexer_rope(
    x: Float[Array, "... dim"],
    cos: Float[Array, "... rope"],
    sin: Float[Array, "... rope"],
    *,
    style: str = "split_half",
) -> Float[Array, "... dim"]:
    """Apply indexer-head RoPE (``"split_half"``, ``"interleaved"``, or ``"none"``) to leading channels."""
    if style == "none":
        return x
    if style not in ("split_half", "interleaved"):
        raise ValueError(f"rope style must be 'split_half', 'interleaved' or 'none', got {style!r}.")

    rotary_dim = cos.shape[-1]
    if style == "split_half":
        if rotary_dim > x.shape[-1]:
            raise ValueError(
                f"split_half RoPE received a cos table (width {rotary_dim}) wider than the feature dim "
                f"({x.shape[-1]}); truncate the table or use a narrower rope_dim."
            )
        return apply_rope_split_half(x, cos, sin, unsqueeze_dim=None, compute_dtype=None)

    width = min(rotary_dim * 2, x.shape[-1])
    width -= width % 2
    x_rot, x_pass = x[..., :width], x[..., width:]
    cos_w, sin_w = cos[..., : width // 2], sin[..., : width // 2]
    rotated = apply_rope_interleaved(x_rot, cos_w, sin_w)
    return rotated if width == x.shape[-1] else jnp.concatenate([rotated, x_pass], axis=-1)


def apply_half_freq_rope(
    query: Array,
    key: Array,
    frequencies: Array,
    position_ids: Array,
    *,
    rope_dim: int,
    interleave: bool,
) -> tuple[Array, Array]:
    """Apply prefix RoPE from a concatenated half-width ``[cos_half | sin_half]`` table.

    Supports both batched ``(q [B, S, H, D], k [B, S, D], pos [B, S])`` and packed
    ``(q [T, H, D], k [T, D], pos [T])`` inputs.
    """
    cos, sin = jnp.split(frequencies[position_ids], 2, axis=-1)
    dim = min(int(rope_dim), int(query.shape[-1]), int(cos.shape[-1]) * 2)
    dim -= dim % 2
    if dim <= 0:
        return query, key
    cos, sin = cos[..., : dim // 2], sin[..., : dim // 2]
    q_pe, k_pe = query[..., :dim], key[..., :dim]
    if interleave:
        q_pe = apply_rope_interleaved(q_pe, cos[..., None, :], sin[..., None, :])
        k_pe = apply_rope_interleaved(k_pe, cos, sin)
    else:
        cos_f, sin_f = jnp.concatenate((cos, cos), -1), jnp.concatenate((sin, sin), -1)
        q_pe = apply_rope_split_half(q_pe, cos_f, sin_f, unsqueeze_dim=-2, compute_dtype=None)
        k_pe = apply_rope_split_half(k_pe, cos_f, sin_f, unsqueeze_dim=None, compute_dtype=None)
    if dim == query.shape[-1]:
        return q_pe, k_pe
    return jnp.concatenate((q_pe, query[..., dim:]), -1), jnp.concatenate((k_pe, key[..., dim:]), -1)
