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
"""Native pytree leaf-merge methods and registry for :mod:`easydel.trainers.merge_callback`."""

from __future__ import annotations

import functools
import typing as tp
from dataclasses import dataclass

import jax
import jax.numpy as jnp

MergeMethodName = tp.Literal["linear", "ties", "dare_ties", "slerp"]


@dataclass(frozen=True)
class MergeLeafContext:
    """Immutable per-leaf merge parameters."""

    policy_weight: float
    target_weight: float
    density: float
    t_value: float
    seed: int
    leaf_index: int


MergeMethod = tp.Callable[[jax.Array, jax.Array, MergeLeafContext], jax.Array]
_MERGE_METHODS: dict[str, MergeMethod] = {}


def register_merge_method(name: str, fn: MergeMethod) -> None:
    """Register or replace a leaf merge implementation."""
    _MERGE_METHODS[name] = fn


def get_merge_method(name: str) -> MergeMethod:
    """Resolve a registered leaf merge method by name."""
    try:
        return _MERGE_METHODS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_MERGE_METHODS))
        raise ValueError(f"Unknown merge method {name!r}. Known methods: {known}.") from exc


def registered_merge_methods() -> tuple[str, ...]:
    """Return all registered merge method names sorted alphabetically."""
    return tuple(sorted(_MERGE_METHODS))


def _concrete_named_sharding(arr: jax.Array) -> jax.sharding.NamedSharding | None:
    if isinstance(arr, jax.core.Tracer) or not isinstance(arr, jax.Array):
        return None
    sharding = getattr(arr, "sharding", None)
    return sharding if isinstance(sharding, jax.sharding.NamedSharding) else None


def _linear_merge(policy: jax.Array, target: jax.Array, ctx: MergeLeafContext) -> jax.Array:
    return ctx.policy_weight * policy + ctx.target_weight * target


def _slerp_merge(policy: jax.Array, target: jax.Array, ctx: MergeLeafContext) -> jax.Array:
    """Spherical linear interpolation with automatic linear fallback for near-collinear leaves."""
    out_dtype = jnp.result_type(policy, target)
    compute_dtype = jnp.promote_types(out_dtype, jnp.float32)
    policy_f = policy.astype(compute_dtype)
    target_f = target.astype(compute_dtype)
    t = jnp.asarray(ctx.t_value, dtype=compute_dtype)
    lerp = (1.0 - t) * policy_f + t * target_f

    policy_mag = jnp.sqrt(jnp.sum(policy_f * policy_f))
    target_mag = jnp.sqrt(jnp.sum(target_f * target_f))
    eps = jnp.asarray(1e-12, dtype=compute_dtype)
    one = jnp.asarray(1.0, dtype=compute_dtype)
    policy_unit = policy_f / jnp.where(policy_mag > eps, policy_mag, one)
    target_unit = target_f / jnp.where(target_mag > eps, target_mag, one)

    dot = jnp.clip(jnp.sum(policy_unit * target_unit), -1.0, 1.0)
    omega = jnp.arccos(dot)
    sin_omega = jnp.sin(omega)
    use_slerp = (policy_mag > eps) & (target_mag > eps) & (jnp.abs(dot) < 0.9995) & (sin_omega > 1e-6)
    safe_sin = jnp.where(use_slerp, sin_omega, one)
    slerp = (jnp.sin((1.0 - t) * omega) / safe_sin) * policy_f + (jnp.sin(t * omega) / safe_sin) * target_f
    return jnp.where(use_slerp, slerp, lerp).astype(out_dtype)


def _topk_density_mask_impl(values: jax.Array, keep: int) -> jax.Array:
    """Bit-exact sharding-friendly top-``keep`` magnitude mask via IEEE-754 binary search."""
    use_64 = values.dtype == jnp.float64 and bool(jax.config.jax_enable_x64)
    float_dtype = jnp.float64 if use_64 else jnp.float32
    uint_dtype = jnp.uint64 if use_64 else jnp.uint32
    num_bits = 64 if use_64 else 32

    abs_f = jnp.abs(values).astype(float_dtype)
    abs_f = jnp.where(jnp.isnan(abs_f), jnp.asarray(0.0, dtype=float_dtype), abs_f) + jnp.asarray(0.0, dtype=float_dtype)
    bits = jax.lax.bitcast_convert_type(abs_f, uint_dtype)
    lo, hi = jnp.min(bits), jnp.max(bits)
    one = jnp.asarray(1, dtype=uint_dtype)
    count_dtype = jnp.uint64 if bool(jax.config.jax_enable_x64) else jnp.uint32
    keep_target = jnp.asarray(keep, dtype=count_dtype)

    def body(_i: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        low, high = bounds
        diff = high - low
        mid = low + (diff >> one) + (diff & one)
        go_right = jnp.sum((bits >= mid).astype(count_dtype)) >= keep_target
        return jnp.where(go_right, mid, low), jnp.where(go_right, high, jnp.where(mid > low, mid - one, low))

    threshold_bits, _ = jax.lax.fori_loop(0, num_bits, body, (lo, hi))
    return bits >= threshold_bits


@functools.partial(jax.jit, static_argnames=("sharding",))
def _topk_density_mask_sharded(values: jax.Array, keep: jax.Array, sharding: tp.Any) -> jax.Array:
    values = jax.lax.with_sharding_constraint(values, sharding)
    return jax.lax.with_sharding_constraint(_topk_density_mask_impl(values, keep), sharding)


def _topk_density_mask(values: jax.Array, density: float) -> jax.Array:
    density = float(density)
    if values.size == 0 or density >= 1.0:
        return jnp.ones_like(values, dtype=bool)
    if density <= 0.0:
        return jnp.zeros_like(values, dtype=bool)
    keep = max(1, round(values.size * density))
    if keep >= values.size:
        return jnp.ones_like(values, dtype=bool)
    sharding = _concrete_named_sharding(values)
    if sharding is not None:
        count_dtype = jnp.uint64 if bool(jax.config.jax_enable_x64) else jnp.uint32
        return _topk_density_mask_sharded(values, jnp.asarray(keep, dtype=count_dtype), sharding)
    return _topk_density_mask_impl(values, keep)


def _ties_merge(policy: jax.Array, target: jax.Array, ctx: MergeLeafContext) -> jax.Array:
    task = target - policy
    mask = _topk_density_mask(task, ctx.density)
    return policy + ctx.target_weight * jnp.where(mask, task, jnp.zeros_like(task))


def _dare_ties_apply(
    p: jax.Array,
    t: jax.Array,
    seed: jax.Array,
    density: jax.Array,
    target_weight: jax.Array,
    policy_sharding: tp.Any,
) -> jax.Array:
    if policy_sharding is not None:
        p = jax.lax.with_sharding_constraint(p, policy_sharding)
    task = t - p
    keep = jax.random.uniform(jax.random.PRNGKey(seed), task.shape) < density.astype(jnp.float32)
    if policy_sharding is not None:
        keep = jax.lax.with_sharding_constraint(keep, policy_sharding)
    pruned = jnp.where(keep, task / density.astype(task.dtype), jnp.zeros_like(task))
    out = p + target_weight.astype(pruned.dtype) * pruned
    return jax.lax.with_sharding_constraint(out, policy_sharding) if policy_sharding is not None else out


_dare_ties_sharded = jax.jit(_dare_ties_apply, static_argnames=("policy_sharding",))


def _dare_ties_merge(policy: jax.Array, target: jax.Array, ctx: MergeLeafContext) -> jax.Array:
    density = float(ctx.density)
    if density <= 0.0:
        return policy
    if density >= 1.0:
        return policy + ctx.target_weight * (target - policy)
    seed = int(ctx.seed) + int(ctx.leaf_index) * 1_000_003
    seed_arr = (
        jnp.asarray(seed & 0xFFFFFFFFFFFFFFFF, dtype=jnp.uint64)
        if bool(jax.config.jax_enable_x64)
        else jnp.asarray(seed & 0xFFFFFFFF, dtype=jnp.uint32)
    )
    density_arr = jnp.asarray(density, dtype=jnp.float32)
    weight_arr = jnp.asarray(float(ctx.target_weight), dtype=jnp.float32)
    policy_sharding = _concrete_named_sharding(policy)
    if policy_sharding is not None:
        return _dare_ties_sharded(policy, target, seed_arr, density_arr, weight_arr, policy_sharding)
    return _dare_ties_apply(policy, target, seed_arr, density_arr, weight_arr, None)


register_merge_method("linear", _linear_merge)
register_merge_method("slerp", _slerp_merge)
register_merge_method("ties", _ties_merge)
register_merge_method("dare_ties", _dare_ties_merge)
