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

"""Declarative RoPE strategy registry and SpectraX rotary-embedding modules."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import spectrax as spx

from easydel.layers.norms import lowfloats

from ._compute_fns import (
    apply_basic_rope,
    apply_phi3_rope,
    compute_basic_frequencies,
    compute_basic_inv_frequencies,
    compute_deepseek_frequencies,
    compute_dynamic_frequencies,
    compute_linear_frequencies,
    compute_llama3_frequencies,
    compute_llama3_inv_frequencies,
    compute_phi3_frequencies,
    compute_yarn_frequencies,
    compute_yarn_inv_frequencies,
)
from ._utils import _rotate_gptj, _rotate_neox, cos_sin_from_inv_frequencies, yarn_get_mscale


@dataclass(frozen=True)
class RopeStrategy:
    """Declarative descriptor binding a RoPE type to its module class and frequency hooks."""

    name: str
    cls: type
    build_kwargs: tp.Callable[[dict[str, tp.Any], int], dict[str, tp.Any]] | None = None
    compute_freqs: tp.Callable[..., jax.Array] | None = None
    compute_inv_freqs: tp.Callable[..., jax.Array] | None = None


AVAILABLE_ROPE_TYPES: dict[str, type] = {}
ROPE_STRATEGIES: dict[str, RopeStrategy] = {}

_T = tp.TypeVar("_T")


def _promote_rotary_operands(*operands: jax.Array) -> tuple[jax.Array, ...]:
    """Promote rotary operands to a common dtype, escalating to float32 for low-precision."""
    if any(operand.dtype in lowfloats for operand in operands):
        compute_dtype = jnp.float32
    else:
        compute_dtype = operands[0].dtype
        for operand in operands[1:]:
            compute_dtype = jnp.promote_types(compute_dtype, operand.dtype)
    return tuple(operand.astype(compute_dtype) for operand in operands)


def register_rope_strategy(
    rope_type: str,
    *,
    build_kwargs: tp.Callable[[dict[str, tp.Any], int], dict[str, tp.Any]] | None = None,
    compute_freqs: tp.Callable[..., jax.Array] | None = None,
    compute_inv_freqs: tp.Callable[..., jax.Array] | None = None,
) -> tp.Callable[[_T], _T]:
    """Register a rotary module class and optional factory/frequency hooks under ``rope_type``."""

    def decorator(rope_cls: _T) -> _T:
        AVAILABLE_ROPE_TYPES[rope_type] = rope_cls  # type: ignore[assignment]
        ROPE_STRATEGIES[rope_type] = RopeStrategy(
            name=rope_type,
            cls=rope_cls,  # type: ignore[arg-type]
            build_kwargs=build_kwargs,
            compute_freqs=compute_freqs,
            compute_inv_freqs=compute_inv_freqs,
        )
        rope_cls.__str__ = lambda self: str(self.__class__.__name__)  # type: ignore[attr-defined]
        rope_cls.__repr__ = lambda self: repr(self.__class__.__name__)  # type: ignore[attr-defined]
        rope_cls._type = rope_type  # type: ignore[attr-defined]
        return rope_cls

    return decorator


def rope_wrapper(type: str) -> tp.Callable[[_T], _T]:  # noqa: A002
    """Backward-compatible alias for :func:`register_rope_strategy`."""
    return register_rope_strategy(type)


# ---------------------------------------------------------------------------
# Strategy hook helpers (kwargs mapping + frequency/inv-frequency builders)
# ---------------------------------------------------------------------------


def _default_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size, scaling
    return compute_basic_frequencies(base=base, rotary_dim=rotary_dim, max_position_embeddings=max_position)


def _default_inv_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size, max_position, scaling
    return compute_basic_inv_frequencies(base=base, rotary_dim=rotary_dim)


def _linear_inv_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size, max_position
    factor = scaling["factor"]
    if isinstance(factor, (list, tuple)):
        if len(factor) != 1:
            raise ValueError("A single inverse-frequency vector requires one linear scaling factor.")
        factor = factor[0]
    if factor <= 0:
        raise ValueError("The linear scaling factor must be positive.")
    return compute_basic_inv_frequencies(base=base, rotary_dim=rotary_dim) / factor


def _dynamic_kwargs(scaling, max_position):
    orig = scaling.get("original_max_position_embeddings", max_position)
    factor = scaling["factor"]
    return {
        "scaling_factor": factor,
        "max_position_embeddings": orig,
        "max_positions": max(int(max_position), int(orig * factor)),
    }


def _dynamic_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size
    factor = scaling["factor"]
    orig = scaling.get("original_max_position_embeddings", max_position)
    return compute_dynamic_frequencies(
        rotary_dim=rotary_dim,
        max_position_embeddings=orig,
        base=base,
        scaling_factor=factor,
        max_positions=max(int(max_position), int(orig * factor)),
    )


def _dynamic_inv_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size
    factor = scaling["factor"]
    orig = scaling.get("original_max_position_embeddings", max_position)
    seq_len = max(max_position, orig)
    adjusted_base = base * ((factor * seq_len / orig) - (factor - 1)) ** (rotary_dim / (rotary_dim - 2))
    return compute_basic_inv_frequencies(base=adjusted_base, rotary_dim=rotary_dim)


def _yarn_kwargs(scaling, max_position, *, deepseek: bool = False):
    scaling_factor = scaling.get("factor", scaling.get("scaling_factor"))
    if scaling_factor is None:
        raise ValueError("YaRN rope_scaling must contain 'factor' or 'scaling_factor' key")
    extra_keys = {"extrapolation_factor", "attn_factor", "beta_fast", "beta_slow", "truncate"}
    extra_keys.update(("mscale", "mscale_all_dim") if deepseek else ("attention_factor",))
    out = {
        "scaling_factor": scaling_factor,
        "max_position_embeddings": scaling.get("original_max_position_embeddings", max_position),
    }
    out.update({k: v for k, v in scaling.items() if k in extra_keys})
    return out


def _yarn_freqs(head_size, rotary_dim, max_position, base, scaling, *, force_deepseek: bool = False):
    del head_size
    factor = scaling["factor"]
    orig = (
        scaling["original_max_position_embeddings"]
        if force_deepseek
        else scaling.get("original_max_position_embeddings", max_position)
    )
    max_pos = max(int(max_position), int(orig * factor))
    truncate = bool(scaling.get("truncate", True))
    attention_factor = scaling.get("attention_factor")
    if force_deepseek or ("mscale" in scaling and "mscale_all_dim" in scaling):
        return compute_deepseek_frequencies(
            base,
            rotary_dim,
            factor,
            scaling.get("extrapolation_factor", 1.0),
            scaling.get("beta_fast", 32),
            scaling.get("beta_slow", 1),
            orig,
            scaling["mscale"],
            scaling["mscale_all_dim"],
            scaling.get("attn_factor", 1),
            attention_factor=attention_factor,
            max_positions=max_pos,
            truncate=truncate,
        )
    return compute_yarn_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        beta_fast=scaling.get("beta_fast", 32),
        beta_slow=scaling.get("beta_slow", 1),
        max_position_embeddings=orig,
        scaling_factor=factor,
        extrapolation_factor=scaling.get("extrapolation_factor", 1.0),
        attn_factor=scaling.get("attn_factor", 1),
        truncate=truncate,
        attention_factor=attention_factor,
        max_positions=max_pos,
    )


def _yarn_inv_freqs(head_size, rotary_dim, max_position, base, scaling, *, require_orig: bool = False):
    del head_size
    orig = (
        scaling["original_max_position_embeddings"]
        if require_orig
        else scaling.get("original_max_position_embeddings", max_position)
    )
    return compute_yarn_inv_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        beta_fast=scaling.get("beta_fast", 32),
        beta_slow=scaling.get("beta_slow", 1),
        max_position_embeddings=orig,
        scaling_factor=scaling["factor"],
        extrapolation_factor=scaling.get("extrapolation_factor", 1.0),
        truncate=bool(scaling.get("truncate", True)),
    )


def _phi3_freqs(head_size, rotary_dim, max_position, base, scaling):
    return compute_phi3_frequencies(
        base=base,
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position,
        original_max_position_embeddings=scaling["original_max_position_embeddings"],
        short_factor=scaling["short_factor"],
        long_factor=scaling["long_factor"],
        factor=scaling.get("factor"),
        attention_factor=scaling.get("attention_factor"),
        short_mscale=scaling.get("short_mscale"),
        long_mscale=scaling.get("long_mscale"),
    )


def _phi3_inv_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size
    ext = (
        scaling["long_factor"] if max_position > scaling["original_max_position_embeddings"] else scaling["short_factor"]
    )
    inv_freq_shape = jnp.arange(0, rotary_dim, 2, dtype=jnp.int32).astype(jnp.float32) / rotary_dim
    return 1.0 / (jnp.array(ext, dtype=jnp.float32) * (base**inv_freq_shape))


def _llama3_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size
    return compute_llama3_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        low_freq_factor=scaling["low_freq_factor"],
        high_freq_factor=scaling["high_freq_factor"],
        scaling_factor=scaling["factor"],
        max_position_embeddings=max_position,
        orig_max_position=scaling["original_max_position_embeddings"],
    )


def _llama3_inv_freqs(head_size, rotary_dim, max_position, base, scaling):
    del head_size, max_position
    return compute_llama3_inv_frequencies(
        base=base,
        rotary_dim=rotary_dim,
        low_freq_factor=scaling["low_freq_factor"],
        high_freq_factor=scaling["high_freq_factor"],
        orig_max_position=scaling["original_max_position_embeddings"],
        scaling_factor=scaling["factor"],
    )


# ---------------------------------------------------------------------------
# Registered RotaryEmbedding modules
# ---------------------------------------------------------------------------


@register_rope_strategy(
    "default",
    build_kwargs=lambda scaling, max_pos: {},
    compute_freqs=_default_freqs,
    compute_inv_freqs=_default_inv_freqs,
)
class RotaryEmbedding(spx.Module):
    """Vanilla (un-scaled) Rotary Position Embedding module and base for scaled variants."""

    _supports_on_the_fly: bool = True
    _supports_compute_dtype: bool = True
    _named_scope: str = "easydel-rope-embedding"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        *,
        on_the_fly: bool = False,
        compute_dtype: jnp.dtype | None = None,
    ):
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style
        self.dtype = dtype
        self.on_the_fly = bool(on_the_fly)
        self.compute_dtype = compute_dtype

    def _get_on_the_fly_inv_freq(self) -> tuple[tuple[float, ...] | jnp.ndarray, float]:
        inv_freq = tuple(float(self.base) ** (-plane / self.rotary_dim) for plane in range(0, self.rotary_dim, 2))
        return inv_freq, 1.0

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_basic_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_position_embeddings,
        )

    def _apply_frequencies(
        self,
        positions: jnp.ndarray,
        query: jnp.ndarray,
        key: jnp.ndarray,
        offsets: jnp.ndarray | None,
        frequencies: jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return apply_basic_rope(
            query=query,
            key=key,
            positions=positions,
            frequencies=frequencies,
            rotary_dim=self.rotary_dim,
            is_neox_style=self.is_neox_style,
            offsets=offsets,
            dtype=self.dtype,
            compute_dtype=self.compute_dtype,
        )

    def compute_cos_sin(
        self,
        positions: jnp.ndarray,
        offsets: jnp.ndarray | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Compute half-width float32 ``(cos, sin)`` dynamically at ``positions``."""
        if offsets is not None:
            positions = positions + offsets
        inv_freq, attention_scaling = self._get_on_the_fly_inv_freq()
        return cos_sin_from_inv_frequencies(
            inv_freq, positions, dtype=jnp.float32, attention_scaling=attention_scaling, use_x64_angles=True
        )

    def _apply_dynamic_or_precomputed(
        self,
        positions: jnp.ndarray,
        query: jnp.ndarray,
        key: jnp.ndarray,
        offsets: jnp.ndarray | None,
        frequencies: jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray] | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray] | None:
        if isinstance(frequencies, tuple) and len(frequencies) == 2:
            return self._apply_frequencies(positions, query, key, offsets, frequencies)
        if self.on_the_fly and frequencies is None:
            return self._apply_frequencies(positions, query, key, None, self.compute_cos_sin(positions, offsets=offsets))
        return None

    def forward(
        self,
        positions: jnp.ndarray,
        query: jnp.ndarray,
        key: jnp.ndarray,
        offsets: jnp.ndarray | None = None,
        frequencies: jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply rotary positional embeddings to query and key tensors."""
        with jax.named_scope(self._named_scope):
            if self._supports_on_the_fly:
                dynamic = self._apply_dynamic_or_precomputed(positions, query, key, offsets, frequencies)
                if dynamic is not None:
                    return dynamic
            with jax.ensure_compile_time_eval():
                if frequencies is None:
                    frequencies = self._build_frequencies()
                if hasattr(frequencies, "value"):
                    frequencies = frequencies.value
                return self._apply_frequencies(positions, query, key, offsets, frequencies)


@register_rope_strategy(
    "mrope",
    compute_freqs=_default_freqs,
    compute_inv_freqs=_default_inv_freqs,
)
class MultiModalRotaryEmbedding(RotaryEmbedding):
    """Multi-dimensional RoPE (MRoPE) with chunked or interleaved THW layout for VLMs."""

    _supports_on_the_fly: bool = False
    _supports_compute_dtype: bool = False
    _named_scope: str = "easydel-mrope"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        mrope_section: tuple[int, int, int] | None = None,
        attention_scaling: float = 1.0,
        mrope_interleaved: bool = True,
        repetition_style: bool = False,
        rope_scaling: dict[str, tp.Any] | None = None,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        section = tuple(mrope_section) if mrope_section is not None else (24, 20, 20)
        expected = self.rotary_dim // 2
        actual = sum(section)
        if expected <= 0:
            raise ValueError(f"rotary_dim must be positive for mRoPE; got rotary_dim={self.rotary_dim}.")
        if actual != expected:
            scaled_section: list[int] = []
            for size in section:
                num = size * expected
                if num % actual != 0:
                    raise ValueError(
                        "mrope_section is incompatible with rotary_dim. "
                        f"Expected sum(mrope_section)={expected}, got {actual} for rotary_dim={self.rotary_dim}."
                    )
                scaled_section.append(num // actual)
            if sum(scaled_section) != expected:
                scaled_section[-1] += expected - sum(scaled_section)
            section = tuple(scaled_section)
        self.repetition_style = repetition_style
        self.mrope_section = section
        self.attention_scaling = attention_scaling
        self.mrope_interleaved = mrope_interleaved
        self.rope_scaling = None if rope_scaling is None else dict(rope_scaling)
        if self.rope_scaling is not None and self.rope_scaling.get("rope_type", "default") in ("default", "mrope"):
            self.rope_scaling = None

    def _apply_chunked_mrope(self, emb: jax.Array) -> jax.Array:
        if self.repetition_style:
            chunks = jax.lax.split(emb, list(self.mrope_section) * 2, axis=-1)
            return jnp.concatenate([chunk[i % 3] for i, chunk in enumerate(chunks)], axis=-1)
        t_size_doubled = self.mrope_section[0] * 2
        h_size_doubled = self.mrope_section[1] * 2
        return jnp.concatenate(
            [
                emb[0, ..., :t_size_doubled],
                emb[1, ..., t_size_doubled : t_size_doubled + h_size_doubled],
                emb[2, ..., t_size_doubled + h_size_doubled :],
            ],
            axis=-1,
        )

    def _apply_interleaved_mrope(self, freqs: jax.Array) -> jax.Array:
        channels = jnp.arange(freqs.shape[-1], dtype=jnp.int32)
        out = freqs[0]
        for dim_idx, offset in enumerate((1, 2), start=1):
            take_dim = (channels % 3 == offset) & (channels < self.mrope_section[dim_idx] * 3)
            out = jnp.where(take_dim, freqs[dim_idx], out)
        return out

    def _merged_cos_sin(self, positions, frequencies=None):
        if frequencies is None and self.rope_scaling is not None:
            from ._rotary import get_frequencies

            frequencies = get_frequencies(
                self.head_size, self.rotary_dim, self.max_position_embeddings, self.base, self.rope_scaling
            )
        if frequencies is None:
            angles = positions[..., None].astype(jnp.float32) * compute_basic_inv_frequencies(self.base, self.rotary_dim)
            cos_half, sin_half = jnp.cos(angles), jnp.sin(angles)
        else:
            cache = jnp.asarray(getattr(frequencies, "value", frequencies))
            if cache.ndim == 3 and cache.shape[0] == 1:
                cache = cache[0]
            cos_half, sin_half = jnp.split(cache[positions], 2, axis=-1)
        if self.mrope_interleaved:
            cos_half = self._apply_interleaved_mrope(cos_half)
            sin_half = self._apply_interleaved_mrope(sin_half)
            cos, sin = jnp.concatenate([cos_half, cos_half], axis=-1), jnp.concatenate([sin_half, sin_half], axis=-1)
        else:
            cos = self._apply_chunked_mrope(jnp.concatenate([cos_half, cos_half], axis=-1))
            sin = self._apply_chunked_mrope(jnp.concatenate([sin_half, sin_half], axis=-1))
        return cos * self.attention_scaling, sin * self.attention_scaling

    def _normalize_positions(self, positions: jax.Array) -> jax.Array:
        if positions.ndim == 2:
            return jnp.broadcast_to(positions[jnp.newaxis, ...], (3, *positions.shape))
        if positions.ndim != 3 or positions.shape[0] != 3:
            raise ValueError(f"Position IDs must have shape (batch, seq) or (3, batch, seq); got {positions.shape}.")
        return positions

    def compute_cos_sin(
        self,
        positions: jax.Array,
        dtype: jnp.dtype | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute merged mRoPE ``(cos, sin)`` tables without applying them."""
        cos, sin = self._merged_cos_sin(self._normalize_positions(positions))
        if not self.is_neox_style:
            cos = jnp.repeat(cos[..., : cos.shape[-1] // 2], 2, axis=-1)
            sin = jnp.repeat(sin[..., : sin.shape[-1] // 2], 2, axis=-1)
        out_dtype = dtype or self.dtype
        return cos.astype(out_dtype), sin.astype(out_dtype)

    @jax.named_scope("easydel-mrope")
    def forward(
        self,
        positions: jax.Array,
        query: jax.Array,
        key: jax.Array,
        offsets: jax.Array | None = None,
        frequencies: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Apply multimodal rotary position embedding (mRoPE) to query/key."""
        positions = self._normalize_positions(positions)
        if offsets is not None:
            positions = positions + offsets
        cos, sin = self._merged_cos_sin(positions, frequencies)
        if not self.is_neox_style:
            cos = jnp.repeat(cos[..., : cos.shape[-1] // 2], 2, axis=-1)
            sin = jnp.repeat(sin[..., : sin.shape[-1] // 2], 2, axis=-1)
        cos, sin = cos[:, :, jnp.newaxis, :], sin[:, :, jnp.newaxis, :]
        rotary_dim = min(int(cos.shape[-1]), int(query.shape[-1]), int(key.shape[-1]))
        q_rot, k_rot, cos, sin = _promote_rotary_operands(
            query[..., :rotary_dim], key[..., :rotary_dim], cos[..., :rotary_dim], sin[..., :rotary_dim]
        )
        rotate_fn = _rotate_neox if self.is_neox_style else _rotate_gptj
        q_embed = ((q_rot * cos) + (rotate_fn(q_rot) * sin)).astype(self.dtype)
        k_embed = ((k_rot * cos) + (rotate_fn(k_rot) * sin)).astype(self.dtype)
        if rotary_dim < query.shape[-1]:
            q_pass = query[..., rotary_dim:]
            k_pass = key[..., rotary_dim:]
            if q_pass.dtype != self.dtype:
                q_pass = q_pass.astype(self.dtype)
            if k_pass.dtype != self.dtype:
                k_pass = k_pass.astype(self.dtype)
            q_embed = jnp.concatenate([q_embed, q_pass], axis=-1)
            k_embed = jnp.concatenate([k_embed, k_pass], axis=-1)
        return q_embed, k_embed


@register_rope_strategy(
    "linear",
    build_kwargs=lambda scaling, max_pos: {"scaling_factors": scaling["factor"]},
    compute_freqs=lambda hs, rd, mp, base, s: compute_linear_frequencies(
        base=base, rotary_dim=rd, max_position_embeddings=mp, scaling_factors=s["factor"]
    ),
    compute_inv_freqs=_linear_inv_freqs,
)
class LinearScalingRotaryEmbedding(RotaryEmbedding):
    """RoPE variant using Position Interpolation (linear position scaling)."""

    _named_scope: str = "easydel-rope-linear-scaling"

    def __init__(
        self,
        scaling_factors: list[float] | float,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.scaling_factors = scaling_factors

    def _get_on_the_fly_inv_freq(self) -> tuple[tuple[float, ...] | jnp.ndarray, float]:
        factor = float(
            self.scaling_factors[0] if isinstance(self.scaling_factors, (list, tuple)) else self.scaling_factors
        )
        return tuple(
            (float(self.base) ** (-plane / self.rotary_dim)) / factor for plane in range(0, self.rotary_dim, 2)
        ), 1.0

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_linear_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_position_embeddings,
            scaling_factors=self.scaling_factors,
        )


@register_rope_strategy(
    "dynamic",
    build_kwargs=_dynamic_kwargs,
    compute_freqs=_dynamic_freqs,
    compute_inv_freqs=_dynamic_inv_freqs,
)
class DynamicNTKScalingRotaryEmbedding(RotaryEmbedding):
    """RoPE variant using Dynamic NTK-aware scaling."""

    _named_scope: str = "easydel-rope-dynamic-ntk-scaling"

    def __init__(
        self,
        scaling_factor: list[float] | float,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        max_positions: int | None = None,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.scaling_factor = scaling_factor
        self.max_positions = max_positions

    def compute_cos_sin(
        self,
        positions: jnp.ndarray,
        offsets: jnp.ndarray | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Compute Dynamic-NTK ``(cos, sin)`` on-the-fly from active ``positions``."""
        if offsets is not None:
            positions = positions + offsets
        factor = float(self.scaling_factor[0] if isinstance(self.scaling_factor, (list, tuple)) else self.scaling_factor)
        seq_len = jnp.maximum(jnp.max(positions) + 1, self.max_position_embeddings).astype(jnp.float32)
        stretch = (factor * seq_len / float(self.max_position_embeddings)) - (factor - 1.0)
        planes = jnp.arange(0, self.rotary_dim, 2, dtype=jnp.float32)
        base_eff = float(self.base) * (stretch ** (self.rotary_dim / (self.rotary_dim - 2)))
        return cos_sin_from_inv_frequencies(
            base_eff ** (-planes / self.rotary_dim),
            positions,
            dtype=jnp.float32,
            attention_scaling=1.0,
            use_x64_angles=True,
        )

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_dynamic_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_position_embeddings,
            scaling_factor=self.scaling_factor,
            max_positions=self.max_positions,
        )


@register_rope_strategy(
    "yarn",
    build_kwargs=lambda s, mp: _yarn_kwargs(s, mp, deepseek=False),
    compute_freqs=lambda hs, rd, mp, base, s: _yarn_freqs(hs, rd, mp, base, s, force_deepseek=False),
    compute_inv_freqs=lambda hs, rd, mp, base, s: _yarn_inv_freqs(hs, rd, mp, base, s, require_orig=False),
)
class YaRNScalingRotaryEmbedding(RotaryEmbedding):
    """RoPE variant using YaRN (Yet another RoPE extensioN) scaling."""

    _named_scope: str = "easydel-rope-yarn-scaling"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        scaling_factor: float | int = 1.0,
        extrapolation_factor: float = 1.0,
        attn_factor: float = 1.0,
        beta_fast: int = 32,
        beta_slow: int = 1,
        truncate: bool = True,
        attention_factor: float | None = None,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.truncate = truncate
        self.attention_factor = attention_factor

    def _get_on_the_fly_inv_freq(self) -> tuple[tuple[float, ...] | jnp.ndarray, float]:
        inv_freq = compute_yarn_inv_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            beta_fast=self.beta_fast,
            beta_slow=self.beta_slow,
            max_position_embeddings=self.max_position_embeddings,
            scaling_factor=self.scaling_factor,
            extrapolation_factor=self.extrapolation_factor,
            truncate=self.truncate,
        )
        attn_scale = (
            float(self.attention_factor)
            if self.attention_factor is not None
            else float(yarn_get_mscale(self.scaling_factor) * self.attn_factor)
        )
        return inv_freq, attn_scale

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_yarn_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_position_embeddings,
            scaling_factor=self.scaling_factor,
            beta_fast=self.beta_fast,
            beta_slow=self.beta_slow,
            extrapolation_factor=self.extrapolation_factor,
            attn_factor=self.attn_factor,
            truncate=self.truncate,
            attention_factor=self.attention_factor,
        )


@register_rope_strategy(
    "deepseek_yarn",
    build_kwargs=lambda s, mp: _yarn_kwargs(s, mp, deepseek=True),
    compute_freqs=lambda hs, rd, mp, base, s: _yarn_freqs(hs, rd, mp, base, s, force_deepseek=True),
    compute_inv_freqs=lambda hs, rd, mp, base, s: _yarn_inv_freqs(hs, rd, mp, base, s, require_orig=True),
)
class DeepseekScalingRotaryEmbedding(RotaryEmbedding):
    """RoPE variant for DeepSeek models: YaRN with a two-mscale rescaling."""

    _supports_on_the_fly: bool = False
    _supports_compute_dtype: bool = False
    _named_scope: str = "easydel-rope-deepseek"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        scaling_factor: float,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
        truncate: bool = True,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        self.truncate = truncate

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_deepseek_frequencies(
            self.base,
            self.rotary_dim,
            self.scaling_factor,
            self.extrapolation_factor,
            self.beta_fast,
            self.beta_slow,
            self.max_position_embeddings,
            self.mscale,
            self.mscale_all_dim,
            self.attn_factor,
            truncate=self.truncate,
        )


@register_rope_strategy(
    "longrope",
    build_kwargs=lambda s, mp: {
        "original_max_position_embeddings": s["original_max_position_embeddings"],
        "short_factor": s["short_factor"],
        "long_factor": s["long_factor"],
    },
    compute_freqs=_phi3_freqs,
    compute_inv_freqs=_phi3_inv_freqs,
)
class Phi3LongRoPEScaledRotaryEmbedding(RotaryEmbedding):
    """RoPE variant implementing Phi-3 LongRoPE per-dimension scaling."""

    _supports_on_the_fly: bool = False
    _supports_compute_dtype: bool = False
    _named_scope: str = "easydel-rope-phi3-long"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        original_max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        short_factor: list[float],
        long_factor: list[float],
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.original_max_position_embeddings = original_max_position_embeddings
        self.short_factor = short_factor
        self.long_factor = long_factor

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_phi3_frequencies(
            base=self.base,
            head_size=self.head_size,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.max_position_embeddings,
            original_max_position_embeddings=self.original_max_position_embeddings,
            short_factor=self.short_factor,
            long_factor=self.long_factor,
        )

    def _apply_frequencies(self, positions, query, key, offsets, frequencies):
        return apply_phi3_rope(
            query=query, key=key, positions=positions, frequencies=frequencies, offsets=offsets, dtype=self.dtype
        )


@register_rope_strategy(
    "llama3",
    build_kwargs=lambda s, mp: {
        "scaling_factor": s["factor"],
        "low_freq_factor": s["low_freq_factor"],
        "high_freq_factor": s["high_freq_factor"],
        "orig_max_position": s["original_max_position_embeddings"],
    },
    compute_freqs=_llama3_freqs,
    compute_inv_freqs=_llama3_inv_freqs,
)
class Llama3RotaryEmbedding(RotaryEmbedding):
    """RoPE variant implementing Llama-3's wavelength-piecewise scaling."""

    _named_scope: str = "easydel-rope-llama3"

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: jnp.dtype,
        scaling_factor: float,
        low_freq_factor: float,
        high_freq_factor: float,
        orig_max_position: int,
    ):
        super().__init__(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=max_position_embeddings,
            base=base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
        self.scaling_factor = scaling_factor
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor
        self.orig_max_position = orig_max_position

    def _get_on_the_fly_inv_freq(self) -> tuple[tuple[float, ...] | jnp.ndarray, float]:
        return (
            compute_llama3_inv_frequencies(
                base=self.base,
                rotary_dim=self.rotary_dim,
                low_freq_factor=self.low_freq_factor,
                high_freq_factor=self.high_freq_factor,
                orig_max_position=self.orig_max_position,
                scaling_factor=self.scaling_factor,
            ),
            1.0,
        )

    def _build_frequencies(self) -> jnp.ndarray:
        return compute_llama3_frequencies(
            base=self.base,
            rotary_dim=self.rotary_dim,
            low_freq_factor=self.low_freq_factor,
            high_freq_factor=self.high_freq_factor,
            scaling_factor=self.scaling_factor,
            max_position_embeddings=self.max_position_embeddings,
            orig_max_position=self.orig_max_position,
        )
