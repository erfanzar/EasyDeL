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

"""Factory functions for creating RoPE modules and computing frequency caches."""

from __future__ import annotations

import typing as tp
from collections.abc import Mapping
from functools import wraps

import jax
import jax.numpy as jnp

from easydel.utils import ejit

from ._modules import AVAILABLE_ROPE_TYPES, ROPE_STRATEGIES, RotaryEmbedding


class _StaticScaling(Mapping):
    """Immutable, hashable snapshot of a public RoPE configuration mapping."""

    def __init__(self, mapping):
        def freeze(value):
            if isinstance(value, Mapping):
                return _StaticScaling(value)
            if isinstance(value, (list, tuple)):
                return tuple(freeze(item) for item in value)
            return value

        self._items = tuple(sorted((key, freeze(value)) for key, value in mapping.items()))
        self._implementation = AVAILABLE_ROPE_TYPES.get(mapping.get("rope_type", "default"))

    def __getitem__(self, key):
        for name, value in self._items:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _ in self._items)

    def __len__(self):
        return len(self._items)

    def __hash__(self):
        return hash((self._items, self._implementation))

    def __repr__(self):
        return f"{type(self).__name__}({dict(self)!r}, implementation={self._implementation!r})"

    def __eq__(self, other):
        return (
            isinstance(other, _StaticScaling)
            and self._items == other._items
            and self._implementation is other._implementation
        )


def _hashable_rope_scaling(function):
    """Snapshot dict/list configuration before it reaches the static JIT cache."""

    @wraps(function)
    def wrapped(head_size, rotary_dim, max_position, base, rope_scaling=None, partial_rotary_factor=1.0):
        scaling = None if rope_scaling is None else _StaticScaling(rope_scaling)
        return function(head_size, rotary_dim, max_position, base, scaling, partial_rotary_factor)

    return wrapped


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: int,
    is_neox_style: bool = True,
    rope_scaling: dict[str, tp.Any] | None = None,
    dtype: jnp.dtype | None = None,
    partial_rotary_factor: float = 1.0,
    *,
    on_the_fly: bool = False,
    compute_dtype: jnp.dtype | None = None,
) -> RotaryEmbedding:
    """Build the rotary-embedding module specified by ``rope_scaling``."""
    if dtype is None:
        dtype = jnp.float32
    if partial_rotary_factor < 1.0:
        rotary_dim = int(rotary_dim * partial_rotary_factor)

    scaling = {} if rope_scaling is None else rope_scaling
    scaling_type = scaling.get("rope_type") or scaling.get("type") or "default"
    multimodal = "mrope_section" in scaling or scaling_type == "mrope"
    try:
        rope_class = AVAILABLE_ROPE_TYPES[scaling_type]
    except KeyError as error:
        raise ValueError(
            f"Unknown RoPE scaling type {scaling_type}. Registered rope types: {sorted(AVAILABLE_ROPE_TYPES)}."
        ) from error

    kwargs: dict[str, tp.Any] = dict(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position,
        base=base,
        is_neox_style=is_neox_style,
        dtype=dtype,
    )
    if multimodal:
        rope = AVAILABLE_ROPE_TYPES["mrope"](
            **kwargs,
            mrope_section=scaling.get("mrope_section"),
            mrope_interleaved=scaling.get("mrope_interleaved", False),
            repetition_style=scaling.get("repetition_style", False),
            rope_scaling=dict(scaling),
        )
    else:
        strategy = ROPE_STRATEGIES.get(scaling_type)
        if strategy is not None and strategy.build_kwargs is not None:
            kwargs.update(strategy.build_kwargs(scaling, max_position))
        elif scaling_type != "default":
            kwargs.update({k: v for k, v in scaling.items() if k != "rope_type"})
        rope = rope_class(**kwargs)

    if on_the_fly:
        if not getattr(rope, "_supports_on_the_fly", False):
            raise NotImplementedError(f"`on_the_fly=True` is not supported for {type(rope).__name__}.")
        rope.on_the_fly = True
    if compute_dtype is not None:
        if not getattr(rope, "_supports_compute_dtype", False):
            raise NotImplementedError(f"`compute_dtype` is not supported for {type(rope).__name__}.")
        rope.compute_dtype = compute_dtype
    return rope


@_hashable_rope_scaling
@ejit(  # pyright: ignore[reportUntypedFunctionDecorator]
    static_argnames=["head_size", "rotary_dim", "max_position", "base", "rope_scaling", "partial_rotary_factor"],
)
def get_frequencies(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: int,
    rope_scaling: dict[str, tp.Any] | None = None,
    partial_rotary_factor: float = 1.0,
) -> jax.Array:
    """Compute the cos/sin frequency cache for the configured RoPE variant."""
    if partial_rotary_factor < 1.0:
        rotary_dim = int(rotary_dim * partial_rotary_factor)

    scaling_type = "default" if rope_scaling is None else rope_scaling.get("rope_type", "default")
    rope_class = AVAILABLE_ROPE_TYPES.get(scaling_type)
    if rope_class is None:
        raise ValueError(f"Unknown RoPE scaling type {scaling_type}")
    custom_fn = getattr(rope_class, "compute_frequencies", None)
    if custom_fn is not None:
        return custom_fn(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position=max_position,
            base=base,
            rope_scaling=rope_scaling,
        )

    strategy = ROPE_STRATEGIES.get(scaling_type)
    if strategy is None or strategy.compute_freqs is None:
        raise ValueError(f"Unknown RoPE scaling type {scaling_type}")
    return strategy.compute_freqs(
        head_size, rotary_dim, max_position, base, {} if rope_scaling is None else rope_scaling
    )


@_hashable_rope_scaling
@ejit(  # pyright: ignore[reportUntypedFunctionDecorator]
    static_argnames=["head_size", "rotary_dim", "max_position", "base", "rope_scaling", "partial_rotary_factor"],
)
def get_inv_frequencies(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: int,
    rope_scaling: dict[str, tp.Any] | None = None,
    partial_rotary_factor: float = 1.0,
) -> jax.Array:
    """Compute the inverse-frequency vector for the configured RoPE variant."""
    if partial_rotary_factor < 1.0:
        rotary_dim = int(rotary_dim * partial_rotary_factor)

    scaling_type = "default" if rope_scaling is None else rope_scaling.get("rope_type", "default")
    rope_class = AVAILABLE_ROPE_TYPES.get(scaling_type)
    custom_fn = getattr(rope_class, "compute_inv_frequencies", None) if rope_class is not None else None
    if custom_fn is not None:
        return jnp.asarray(
            custom_fn(
                head_size=head_size,
                rotary_dim=rotary_dim,
                max_position=max_position,
                base=base,
                rope_scaling=rope_scaling,
            )
        )

    strategy = ROPE_STRATEGIES.get(scaling_type)
    if strategy is None or strategy.compute_inv_freqs is None:
        raise ValueError(f"Unknown RoPE scaling type {scaling_type}")
    return jnp.asarray(
        strategy.compute_inv_freqs(
            head_size, rotary_dim, max_position, base, {} if rope_scaling is None else rope_scaling
        )
    )


def partial_rope_frequencies(
    head_dim: int,
    max_position: int,
    base: float,
    partial_rotary_factor: float = 1.0,
    rope_type: str = "default",
    factor: float = 1.0,
) -> jax.Array:
    """Cos/sin cache ``[max_position, head_dim]`` for partial or proportional RoPE (Gemma-4 style)."""
    if rope_type == "proportional":
        rope_angles = int(partial_rotary_factor * head_dim // 2)
        inv_freq = 1.0 / (base ** (jnp.arange(0, 2 * rope_angles, 2, dtype=jnp.float32) / head_dim))
        nope_angles = head_dim // 2 - rope_angles
        if nope_angles > 0:
            inv_freq = jnp.concatenate((inv_freq, jnp.zeros((nope_angles,), dtype=jnp.float32)), axis=0)
        phase = jnp.arange(max_position, dtype=jnp.float32)[:, None] * (inv_freq / factor)[None, :]
        return jnp.concatenate((jnp.cos(phase), jnp.sin(phase)), axis=-1)
    if partial_rotary_factor < 1.0:
        rotated_dim = int(head_dim * partial_rotary_factor)
        rotated = get_frequencies(
            head_size=rotated_dim,
            rotary_dim=rotated_dim,
            max_position=max_position,
            base=base,
            rope_scaling=None,
            partial_rotary_factor=1.0,
        )
        cos, sin = jnp.split(rotated, 2, axis=-1)
        pass_dim = head_dim // 2 - cos.shape[-1]
        return jnp.concatenate(
            (
                jnp.concatenate((cos, jnp.ones((cos.shape[0], pass_dim), dtype=cos.dtype)), axis=-1),
                jnp.concatenate((sin, jnp.zeros((sin.shape[0], pass_dim), dtype=sin.dtype)), axis=-1),
            ),
            axis=-1,
        )
    return get_frequencies(head_size=head_dim, rotary_dim=head_dim, max_position=max_position, base=base)
