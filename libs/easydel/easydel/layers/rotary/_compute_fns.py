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

"""Computation functions for Rotary Position Embeddings (RoPE)."""

from __future__ import annotations

import math
from numbers import Real

import jax
import jax.numpy as jnp
import numpy as np

from ._utils import (
    _apply_rotary_emb,
    _rotate_neox,
    _yarn_find_correction_range,
    _yarn_linear_ramp_mask,
    cos_sin_from_inv_frequencies,
    yarn_get_mscale,
)


def _cos_sin_table(inv_freq: jnp.ndarray, max_positions: int, scale: float = 1.0) -> jnp.ndarray:
    """Build a ``[max_positions, rotary_dim]`` ``[cos | sin]`` cache from inverse frequencies."""
    freqs = jnp.einsum("i,j -> ij", jnp.arange(max_positions, dtype=jnp.float32), inv_freq)
    if scale == 1.0:
        return jnp.concatenate([jnp.cos(freqs), jnp.sin(freqs)], axis=-1)
    return jnp.concatenate([jnp.cos(freqs) * scale, jnp.sin(freqs) * scale], axis=-1)


@jax.named_scope("easydel-rotary-compute-basic-inv-frequencies")
def compute_basic_inv_frequencies(base: int, rotary_dim: int):
    """Compute the unscaled RoPE inverse-frequency vector ``1 / base^(2i/d)``."""
    if isinstance(base, Real):
        return jnp.asarray([float(base) ** (-plane / rotary_dim) for plane in range(0, rotary_dim, 2)], jnp.float32)
    return 1.0 / (base ** (jnp.arange(0, rotary_dim, 2, dtype="f4") / rotary_dim))


@jax.named_scope("easydel-rotary-compute-yarn-inv-frequencies")
def compute_yarn_inv_frequencies(
    base: float,
    rotary_dim: int,
    beta_fast: float,
    beta_slow: float,
    max_position_embeddings: int,
    scaling_factor: float,
    extrapolation_factor: float,
    truncate: bool = True,
) -> jnp.ndarray:
    """Compute YaRN-adjusted inverse frequencies (interpolated + extrapolated mix)."""
    pos_freqs = base ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / rotary_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (scaling_factor * pos_freqs)
    low, high = _yarn_find_correction_range(
        low_rot=beta_fast,
        high_rot=beta_slow,
        dim=rotary_dim,
        base=base,
        max_position_embeddings=max_position_embeddings,
        truncate=truncate,
    )
    mask = (1 - _yarn_linear_ramp_mask(low, high, rotary_dim // 2, dtype=jnp.float32)) * extrapolation_factor
    return inv_freq_interpolation * (1 - mask) + inv_freq_extrapolation * mask


def compute_labeled_inv_frequencies(
    params: dict,
    head_dim: int,
    max_position_embeddings: int,
) -> tuple[jnp.ndarray, float]:
    """Inverse frequencies and attention scaling for one entry of a label-keyed ``rope_parameters`` dict."""
    base = float(params["rope_theta"])
    dim = int(head_dim * float(params.get("partial_rotary_factor", 1.0)))
    rope_type = params.get("rope_type", params.get("type", "default"))
    if rope_type in ("default", None):
        return compute_basic_inv_frequencies(base, dim), 1.0
    if rope_type != "yarn":
        raise NotImplementedError(f"Labeled rope_type {rope_type!r} is not supported.")
    original_max = params.get("original_max_position_embeddings", max_position_embeddings)
    factor = params.get("factor")
    if factor is None:
        factor = max_position_embeddings / original_max
    attention_factor = params.get("attention_factor")
    if attention_factor is None:
        attention_factor = 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0
    inv_freq = compute_yarn_inv_frequencies(
        base=base,
        rotary_dim=dim,
        beta_fast=params.get("beta_fast") or 32,
        beta_slow=params.get("beta_slow") or 1,
        max_position_embeddings=original_max,
        scaling_factor=factor,
        extrapolation_factor=1.0,
        truncate=params.get("truncate", True),
    )
    return inv_freq, float(attention_factor)


def labeled_rope_cos_sin(config, label: str, position_ids, dtype) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Half-width ``(cos, sin)`` at ``position_ids`` for one rope label of a label-keyed config."""
    inv_freq, scaling = compute_labeled_inv_frequencies(
        config.rope_parameters_for_label(label), int(config.head_dim), int(config.max_position_embeddings)
    )
    return cos_sin_from_inv_frequencies(inv_freq, position_ids, dtype, scaling)


@jax.named_scope("easydel-rotary-compute-llama3-inv-frequencies")
def compute_llama3_inv_frequencies(
    base,
    rotary_dim,
    low_freq_factor,
    high_freq_factor,
    orig_max_position,
    scaling_factor,
):
    """Compute Llama-3 piecewise wavelength-based inverse frequencies."""
    inv_freqs = compute_basic_inv_frequencies(base, rotary_dim)
    low_freq_wavelen = orig_max_position / low_freq_factor
    high_freq_wavelen = orig_max_position / high_freq_factor
    wave_len = 2 * jnp.pi / inv_freqs
    smooth = (
        (orig_max_position / wave_len - low_freq_factor) / (high_freq_factor - low_freq_factor)
        if low_freq_factor != high_freq_factor
        else 0
    )
    return jnp.where(
        wave_len < high_freq_wavelen,
        inv_freqs,
        jnp.where(
            wave_len > low_freq_wavelen,
            inv_freqs / scaling_factor,
            (1 - smooth) * inv_freqs / scaling_factor + smooth * inv_freqs,
        ),
    )


@jax.named_scope("easydel-rotary-compute-basic-frequencies")
def compute_basic_frequencies(base: int, rotary_dim: int, max_position_embeddings: int):
    """Compute the unscaled RoPE ``[cos | sin]`` cache for all positions."""
    return _cos_sin_table(compute_basic_inv_frequencies(base, rotary_dim), max_position_embeddings)


@jax.named_scope("easydel-rotary-compute-linear-frequencies")
def compute_linear_frequencies(
    base: int,
    rotary_dim: int,
    max_position_embeddings: int,
    scaling_factors: list[float],
):
    """Compute linearly-scaled RoPE frequencies (Position Interpolation)."""
    if not isinstance(scaling_factors, (list, tuple)):
        scaling_factors = [scaling_factors]
    inv_freq = compute_basic_inv_frequencies(base=base, rotary_dim=rotary_dim)
    cache_list = []
    for factor in scaling_factors:
        t = jnp.arange(max_position_embeddings * factor, dtype=jnp.float32) / factor
        freqs = jnp.einsum("i,j -> ij", t, inv_freq)
        cache_list.append(jnp.concatenate([jnp.cos(freqs), jnp.sin(freqs)], axis=-1))
    return jnp.concatenate(cache_list, axis=0)


@jax.named_scope("easydel-rotary-compute-dynamic-frequencies")
def compute_dynamic_frequencies(
    base: int,
    rotary_dim: int,
    max_position_embeddings: int,
    scaling_factor: float,
    max_positions: int | None = None,
):
    """Compute Dynamic-NTK-scaled RoPE frequencies."""
    max_length = int(max_position_embeddings * scaling_factor) if max_positions is None else int(max_positions)
    times = jnp.arange(max_length, dtype=jnp.float32)
    if isinstance(base, Real) and isinstance(scaling_factor, Real):
        seq_len = np.maximum(np.arange(max_length, dtype=np.float64) + 1, max_position_embeddings)
        stretch = (float(scaling_factor) * seq_len / max_position_embeddings) - (float(scaling_factor) - 1)
        planes = np.arange(0, rotary_dim, 2, dtype=np.float64)
        unscaled = float(base) ** (-planes / rotary_dim)
        inv_frequencies = jnp.asarray(
            unscaled[None, :] * stretch[:, None] ** (-planes[None, :] / (rotary_dim - 2)), dtype=jnp.float32
        )
    else:
        seq_len = jnp.maximum(times + 1.0, max_position_embeddings)
        stretch = (scaling_factor * seq_len / max_position_embeddings) - (scaling_factor - 1)
        planes = jnp.arange(0, rotary_dim, 2, dtype=jnp.float32)
        unscaled = compute_basic_inv_frequencies(base, rotary_dim)
        inv_frequencies = unscaled[None, :] * stretch[:, None] ** (-planes[None, :] / (rotary_dim - 2))
        inv_frequencies = jnp.where(seq_len[:, None] > max_position_embeddings, inv_frequencies, unscaled[None, :])
    frequencies = times[:, None] * inv_frequencies
    return jnp.concatenate([jnp.cos(frequencies), jnp.sin(frequencies)], -1)


@jax.named_scope("easydel-rotary-compute-yarn-frequencies")
def compute_yarn_frequencies(
    base: float,
    rotary_dim: int,
    beta_fast: float,
    beta_slow: float,
    max_position_embeddings: int,
    scaling_factor: float,
    extrapolation_factor: float,
    attn_factor: float,
    truncate: bool = True,
    attention_factor: float | None = None,
    max_positions: int | None = None,
) -> jnp.ndarray:
    """Compute YaRN-scaled RoPE frequencies with attention magnitude rescaling."""
    inv_freq = compute_yarn_inv_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        max_position_embeddings=max_position_embeddings,
        scaling_factor=scaling_factor,
        extrapolation_factor=extrapolation_factor,
        truncate=truncate,
    )
    mscale = attention_factor if attention_factor is not None else yarn_get_mscale(scaling_factor) * attn_factor
    return _cos_sin_table(
        inv_freq,
        max_position_embeddings * scaling_factor if max_positions is None else max_positions,
        scale=mscale,
    )


@jax.named_scope("easydel-rotary-compute-phi3-frequencies")
def compute_phi3_frequencies(
    base,
    head_size,
    rotary_dim,
    max_position_embeddings,
    original_max_position_embeddings,
    short_factor,
    long_factor,
    factor: float | None = None,
    attention_factor: float | None = None,
    short_mscale: float | None = None,
    long_mscale: float | None = None,
):
    """Compute Phi-3 LongRoPE frequencies (per-dimension short/long scaling factors)."""
    del head_size
    inv_freq_shape = jnp.arange(0, rotary_dim, 2, dtype=jnp.int32).astype(jnp.float32) / rotary_dim
    short_inv_freq = 1.0 / (jnp.array(short_factor, dtype=jnp.float32) * (base**inv_freq_shape))
    long_inv_freq = 1.0 / (jnp.array(long_factor, dtype=jnp.float32) * (base**inv_freq_shape))

    positions = jnp.arange(max_position_embeddings, dtype=jnp.int32)
    use_long = (positions >= original_max_position_embeddings)[:, None]
    position_values = positions.astype(jnp.float32)[:, None]
    freqs = jnp.where(use_long, position_values * long_inv_freq[None, :], position_values * short_inv_freq[None, :])
    emb = jnp.concatenate((freqs, freqs), axis=-1)

    if short_mscale is not None and long_mscale is not None:
        scaling_factor = jnp.where(use_long, jnp.float32(long_mscale), jnp.float32(short_mscale))
    elif attention_factor is not None:
        scaling_factor = attention_factor
    else:
        scale = factor if factor is not None else max_position_embeddings / original_max_position_embeddings
        scaling_factor = (
            1.0 if scale <= 1.0 else math.sqrt(1 + math.log(scale) / math.log(original_max_position_embeddings))
        )

    return jnp.concatenate([jnp.cos(emb) * scaling_factor, jnp.sin(emb) * scaling_factor], axis=-1)[None]


@jax.named_scope("easydel-rotary-compute-llama3-frequencies")
def compute_llama3_frequencies(
    base,
    rotary_dim,
    low_freq_factor,
    high_freq_factor,
    scaling_factor,
    max_position_embeddings: int,
    orig_max_position: int | None = None,
):
    """Compute Llama-3 wavelength-piecewise RoPE frequencies."""
    inv = compute_llama3_inv_frequencies(
        base,
        rotary_dim,
        low_freq_factor,
        high_freq_factor,
        max_position_embeddings if orig_max_position is None else orig_max_position,
        scaling_factor,
    )
    return _cos_sin_table(inv, max_position_embeddings)


@jax.named_scope("easydel-rotary-compute-deepseek-frequencies")
def compute_deepseek_frequencies(
    base,
    rotary_dim,
    scaling_factor,
    extrapolation_factor,
    beta_fast,
    beta_slow,
    max_position_embeddings,
    mscale,
    mscale_all_dim,
    attn_factor,
    attention_factor: float | None = None,
    max_positions: int | None = None,
    truncate: bool = True,
) -> jnp.ndarray:
    """Compute DeepSeek-YaRN-scaled RoPE frequencies with two-mscale rescaling."""
    inv_freq = compute_yarn_inv_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        max_position_embeddings=max_position_embeddings,
        scaling_factor=scaling_factor,
        extrapolation_factor=extrapolation_factor,
        truncate=truncate,
    )
    if attention_factor is None:
        attention_factor = (
            yarn_get_mscale(scaling_factor, mscale) / yarn_get_mscale(scaling_factor, mscale_all_dim) * attn_factor
        )
    return _cos_sin_table(
        inv_freq,
        max_position_embeddings * scaling_factor if max_positions is None else max_positions,
        scale=attention_factor,
    )


@jax.named_scope("easydel-rotary-apply-phi3-rope")
def apply_phi3_rope(
    query,
    key,
    positions,
    frequencies,
    offsets: jax.Array | None = None,
    dtype: jnp.dtype = jnp.float32,
):
    """Apply Phi-3 LongRoPE rotation to query and key tensors."""
    if offsets is not None:
        positions = positions + offsets
    cos, sin = jnp.split(frequencies[0, positions], 2, axis=-1)
    cos, sin = jnp.expand_dims(cos, 2), jnp.expand_dims(sin, 2)
    rotary_dim = cos.shape[-1]
    with jax.default_matmul_precision("float32"):
        if rotary_dim < query.shape[-1]:
            q_rot = (query[..., :rotary_dim] * cos + _rotate_neox(query[..., :rotary_dim]) * sin).astype(dtype)
            k_rot = (key[..., :rotary_dim] * cos + _rotate_neox(key[..., :rotary_dim]) * sin).astype(dtype)
            q_pass = query[..., rotary_dim:]
            k_pass = key[..., rotary_dim:]
            if q_pass.dtype != dtype:
                q_pass = q_pass.astype(dtype)
            if k_pass.dtype != dtype:
                k_pass = k_pass.astype(dtype)
            return jnp.concatenate((q_rot, q_pass), axis=-1), jnp.concatenate((k_rot, k_pass), axis=-1)
        query_rot = query * cos + _rotate_neox(query) * sin
        key_rot = key * cos + _rotate_neox(key) * sin
    return query_rot.astype(dtype), key_rot.astype(dtype)


@jax.named_scope("easydel-rotary-apply-basic-rope")
def apply_basic_rope(
    query: jax.Array,
    key: jax.Array | None,
    positions: jax.Array,
    frequencies: jax.Array | tuple[jax.Array, jax.Array],
    rotary_dim: int,
    is_neox_style: bool,
    offsets: jax.Array | None = None,
    dtype: jnp.dtype | None = jnp.float32,
    compute_dtype: jnp.dtype | None = None,
):
    """Apply (optionally partial) RoPE rotation to query and optional key tensors."""
    if isinstance(frequencies, tuple) and len(frequencies) == 2:
        cos, sin = frequencies
    else:
        if offsets is not None:
            positions = positions + offsets
        if positions.ndim == 1 and query.ndim == 4:
            positions = positions[None, :]
        cos, sin = jnp.split(frequencies[positions], 2, -1)

    def _rot(x):
        if rotary_dim != x.shape[-1]:
            return jnp.concatenate(
                (_apply_rotary_emb(x[..., :rotary_dim], cos, sin, is_neox_style, compute_dtype), x[..., rotary_dim:]),
                axis=-1,
            )
        return _apply_rotary_emb(x, cos, sin, is_neox_style, compute_dtype)

    query = _rot(query)
    key = None if key is None else _rot(key)
    return (
        query.astype(dtype) if dtype is not None else query,
        None if key is None else (key.astype(dtype) if dtype is not None else key),
    )
