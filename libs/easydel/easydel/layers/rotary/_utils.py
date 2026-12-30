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

"""Low-level rotation and scaling utilities for Rotary Position Embeddings (RoPE)."""

from __future__ import annotations

import math
import typing as tp
from collections.abc import Mapping
from copy import deepcopy

import jax
from jax import numpy as jnp
from jaxtyping import Array, Float


def rope_scaling_from_rope_parameters(
    rope_parameters: Mapping[str, tp.Any] | None,
    rope_scaling: Mapping[str, tp.Any] | None,
    default: Mapping[str, tp.Any] | None = None,
    *,
    alias_parameter_type: bool = True,
    copy_explicit_scaling: bool = True,
    deep_copy_default: bool = True,
) -> dict[str, tp.Any] | None:
    """Normalize HF RoPE parameters into an EasyDeL scaling mapping."""
    if rope_scaling is not None:
        needs_alias = "type" in rope_scaling and "rope_type" not in rope_scaling
        if copy_explicit_scaling or needs_alias or not isinstance(rope_scaling, dict):
            result = dict(rope_scaling)
            if needs_alias:
                result["rope_type"] = result["type"]
            return result
        return rope_scaling
    if rope_parameters is None:
        if default is None:
            return None
        if deep_copy_default:
            return deepcopy(dict(default))
        return {key: (list(value) if isinstance(value, list) else value) for key, value in default.items()}

    from ._configs import RopeConfig

    parameters = dict(rope_parameters)
    if not alias_parameter_type:
        parameters["rope_type"] = parameters.get("rope_type", "default")
    return RopeConfig.from_dict(parameters).to_dict()


def rotate_half(x: Array) -> Array:
    """Return the NeoX split-half rotation partner ``[-x2, x1]``."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope_split_half(
    x: Array,
    cos: Array,
    sin: Array,
    *,
    unsqueeze_dim: int | None = -2,
    compute_dtype: jnp.dtype | None = jnp.float32,
) -> Array:
    """NeoX split-half RoPE ``x * cos + rotate_half(x) * sin`` on the leading ``cos.shape[-1]`` channels."""
    if unsqueeze_dim is not None:
        cos = jnp.expand_dims(cos, unsqueeze_dim)
        sin = jnp.expand_dims(sin, unsqueeze_dim)
    orig_dtype = x.dtype
    rot_dim = cos.shape[-1]
    if compute_dtype is not None:
        cos, sin = cos.astype(compute_dtype), sin.astype(compute_dtype)
    if rot_dim == x.shape[-1]:
        x_rot = x.astype(compute_dtype) if compute_dtype is not None else x
        out = (x_rot * cos) + (rotate_half(x_rot) * sin)
        return out if compute_dtype is None else out.astype(orig_dtype)
    x_rot = x[..., :rot_dim]
    if compute_dtype is not None:
        x_rot = x_rot.astype(compute_dtype)
    rot_out = (x_rot * cos) + (rotate_half(x_rot) * sin)
    if compute_dtype is not None:
        rot_out = rot_out.astype(orig_dtype)
    return jnp.concatenate([rot_out, x[..., rot_dim:]], axis=-1)


@jax.named_scope("easydel-rotary-yarn-find-correction-dim")
def _yarn_find_correction_dim(
    num_rotations: int,
    dim: int,
    base: float = 10000,
    max_position_embeddings: int = 2048,
) -> float | Array:
    """Solve for the rotation-plane index whose wavelength matches ``num_rotations``."""
    return (dim * jnp.log(max_position_embeddings / (num_rotations * 2 * jnp.pi))) / (2 * jnp.log(base))


@jax.named_scope("easydel-rotary-yarn-find-correction-range")
def _yarn_find_correction_range(  # pyright: ignore[reportUnusedFunction]
    low_rot: int,
    high_rot: int,
    dim: int,
    base: float = 10000,
    max_position_embeddings: int = 2048,
    truncate: bool = True,
) -> tuple[int | Array, int | Array]:
    """Compute the YaRN correction band ``[low, high]`` from rotation budgets."""
    hr = _yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    lr = _yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    if truncate:
        hr = jnp.ceil(hr)
        lr = jnp.floor(lr)
    return jax.lax.max(lr, 0.0), jax.lax.min(hr, jnp.array(dim - 1, dtype=jnp.float32))


@jax.named_scope("easydel-rotary-yarn-linear-ramp-mask")
def _yarn_linear_ramp_mask(  # pyright: ignore[reportUnusedFunction]
    low: float,
    high: float,
    dim: int,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Build the YaRN linear ramp blending interpolation and extrapolation."""
    high = jax.lax.cond(low == high, lambda x: x + 0.001, lambda x: x, high)
    return jnp.clip((jnp.arange(dim, dtype=dtype) - low) / (high - low), 0, 1)


@jax.named_scope("easydel-rotary-rotate-neox")
def _rotate_neox(x: Float[Array, "... seq_len head_dim"]) -> Float[Array, "... seq_len head_dim"]:  # pyright: ignore[reportUnusedFunction]
    """Apply the NeoX-style 90-degree rotation to the last axis."""
    return rotate_half(x)


@jax.named_scope("easydel-rotary-rotate-gptj")
def _rotate_gptj(x: Float[Array, "... seq_len head_dim"]) -> Float[Array, "... seq_len head_dim"]:  # pyright: ignore[reportUnusedFunction]
    """Apply the GPT-J-style 90-degree rotation to the last axis."""
    x_rot = jnp.stack((-x[..., 1::2], x[..., ::2]), axis=-1)
    return x_rot.reshape((*x_rot.shape[:-2], -1))


@jax.named_scope("easydel-rotary-apply-rotary-emb")
def _apply_rotary_emb(  # pyright: ignore[reportUnusedFunction]
    x: jnp.ndarray,
    cos: jnp.ndarray,
    sin: jnp.ndarray,
    is_neox_style: bool,
    compute_dtype: jnp.dtype | None = None,
) -> jnp.ndarray:
    """Apply RoPE to a query- or key-shaped tensor (NeoX or GPT-J layout)."""
    orig_dtype = x.dtype
    work_dtype = orig_dtype if compute_dtype is None else compute_dtype
    x_work = x.astype(work_dtype) if work_dtype != orig_dtype else x
    cos = cos[:, :, None].astype(work_dtype)
    sin = sin[:, :, None].astype(work_dtype)
    if sin.ndim != x_work.ndim:
        raise ValueError(f"sin.ndim ({sin.ndim}) must match x.ndim ({x_work.ndim})")
    if is_neox_style:
        x1, x2 = jnp.split(x_work, 2, axis=-1)
        out = jnp.concatenate((x1 * cos - x2 * sin, x2 * cos + x1 * sin), axis=-1)
    else:
        out = apply_rope_interleaved(x_work, cos, sin)
    return out.astype(orig_dtype) if work_dtype != orig_dtype else out


def yarn_get_mscale(scale: float = 1, mscale: float = 1) -> float:
    """DeepSeek-YaRN magnitude rescale: ``1 + 0.1 * mscale * log(scale)``."""
    return 1.0 if scale <= 1 else (0.1 * mscale * math.log(scale) + 1.0)


def apply_rope_interleaved(x, cos, sin):
    """Apply RoPE where the rotated channels are even/odd interleaved (GPT-J pairing)."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), axis=-1).reshape(x.shape)


def cos_sin_from_inv_frequencies(
    inv_freq: Array | tp.Sequence[float],
    position_ids: Array,
    dtype: jnp.dtype,
    attention_scaling: float = 1.0,
    *,
    use_x64_angles: bool = False,
) -> tuple[Array, Array]:
    """Half-width ``(cos, sin)`` tables at ``position_ids`` (one entry per rotation pair)."""
    pos = position_ids[None, :] if position_ids.ndim == 1 else position_ids
    angle_dtype = jnp.float64 if (use_x64_angles and jax.config.jax_enable_x64) else jnp.float32
    inv = jnp.asarray(inv_freq, dtype=angle_dtype)
    freqs = pos.astype(angle_dtype)[..., None] * inv[None, None, :]
    return (jnp.cos(freqs) * attention_scaling).astype(dtype), (jnp.sin(freqs) * attention_scaling).astype(dtype)


def apply_rope_interleaved_partial(x: Array, cos: Array, sin: Array, unsqueeze_dim: int = 1) -> Array:
    """Interleaved (GPT-J pair) RoPE on the trailing ``2 * cos.shape[-1]`` channels in float32."""
    half = cos.shape[-1]
    rope_dim = 2 * half
    cos = jnp.expand_dims(cos, unsqueeze_dim).astype(jnp.float32)
    sin = jnp.expand_dims(sin, unsqueeze_dim).astype(jnp.float32)
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    pairs = rope.astype(jnp.float32).reshape(*rope.shape[:-1], half, 2)
    x1, x2 = pairs[..., 0], pairs[..., 1]
    rotated = jnp.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), axis=-1).reshape(rope.shape).astype(x.dtype)
    return jnp.concatenate([nope, rotated], axis=-1)


def gather_mla_cos_sin(frequencies, position_ids, dtype):
    """Split an MLA frequency table into per-position ``(cos, sin)`` ``[batch, 1, seq, dim // 2]``."""
    table = frequencies.value if hasattr(frequencies, "value") else frequencies
    cos, sin = jnp.split(table[position_ids], 2, -1)
    return cos[:, None, :, :].astype(dtype), sin[:, None, :, :].astype(dtype)


def apply_mla_rope(
    q_pe: Array, k_pe: Array, frequencies, position_ids: Array, *, interleave: bool
) -> tuple[Array, Array]:
    """Rotate the positional MLA query and key components at ``position_ids``."""
    cos, sin = gather_mla_cos_sin(frequencies, position_ids, q_pe.dtype)
    if interleave:
        return apply_rope_interleaved(q_pe, cos, sin), apply_rope_interleaved(k_pe, cos, sin)
    q1, q2 = jnp.split(q_pe, 2, axis=-1)
    k1, k2 = jnp.split(k_pe, 2, axis=-1)
    return (
        jnp.concatenate([q1 * cos - q2 * sin, q2 * cos + q1 * sin], axis=-1),
        jnp.concatenate([k1 * cos - k2 * sin, k2 * cos + k1 * sin], axis=-1),
    )
