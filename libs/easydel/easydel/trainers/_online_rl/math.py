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
"""Numerical primitives shared by online actor-critic trainers."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp


def target_aligned_token_ids(input_ids: jax.Array) -> jax.Array:
    """Return next-token causal-LM targets ``input_ids[..., 1:]``."""
    input_ids = jnp.asarray(input_ids)
    if input_ids.ndim == 0:
        raise ValueError("input_ids must have a sequence axis")
    return input_ids[..., 1:]


def target_aligned_action_mask(action_mask: jax.Array, attention_mask: jax.Array | None = None) -> jax.Array:
    """Shift a token-role mask onto next-token targets, intersecting with valid attention pairs."""
    action_mask = jnp.asarray(action_mask)
    if action_mask.ndim == 0:
        raise ValueError("action_mask must have a sequence axis")
    aligned = action_mask[..., 1:].astype(jnp.bool_)
    if attention_mask is not None:
        attention_mask = jnp.asarray(attention_mask)
        if attention_mask.shape != action_mask.shape:
            raise ValueError(
                "attention_mask and action_mask must have identical shapes; "
                f"got {attention_mask.shape} and {action_mask.shape}"
            )
        aligned = aligned & attention_mask[..., :-1].astype(jnp.bool_) & attention_mask[..., 1:].astype(jnp.bool_)
    return aligned.astype(action_mask.dtype)


def length_adaptive_lambda(optimized_token_count: jax.Array | int, *, alpha: float = 1.5) -> jax.Array:
    """Compute length-adaptive GAE lambda ``clip(1 - 1 / (alpha * l), 0, 1)``."""
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    lengths = jnp.asarray(optimized_token_count, dtype=jnp.float32)
    scheduled = 1.0 - 1.0 / (float(alpha) * jnp.maximum(lengths, 1.0))
    return jnp.where(lengths > 0, jnp.clip(scheduled, 0.0, 1.0), 0.0)


def global_token_denominator(token_mask: jax.Array, *, axis_name: tp.Hashable | None = None) -> jax.Array:
    """Return a globally reduced, non-zero float32 token-count denominator."""
    denom = jnp.sum(jnp.asarray(token_mask, dtype=jnp.float32))
    if axis_name is not None:
        denom = jax.lax.psum(denom, axis_name)
    return jnp.maximum(denom, 1.0)


def global_token_mean(values: jax.Array, token_mask: jax.Array, *, axis_name: tp.Hashable | None = None) -> jax.Array:
    """Average ``values`` over ``token_mask`` using a single global token denominator."""
    values, token_mask = jnp.asarray(values, dtype=jnp.float32), jnp.asarray(token_mask, dtype=jnp.float32)
    if values.shape != token_mask.shape:
        raise ValueError(f"values and token_mask must have identical shapes; got {values.shape} and {token_mask.shape}")
    numerator = jnp.sum(values * token_mask)
    if axis_name is not None:
        numerator = jax.lax.psum(numerator, axis_name)
    return numerator / global_token_denominator(token_mask, axis_name=axis_name)


def _broadcast_per_trajectory(value: jax.Array | float, leading_shape: tuple[int, ...], name: str) -> jax.Array:
    value = jnp.asarray(value, dtype=jnp.float32)
    try:
        return jnp.broadcast_to(value, leading_shape)
    except ValueError as exc:
        raise ValueError(
            f"{name} with shape {value.shape} cannot broadcast to trajectory shape {leading_shape}"
        ) from exc


def skip_observation_gae(
    rewards: jax.Array,
    values: jax.Array,
    action_mask: jax.Array,
    *,
    gamma: float = 1.0,
    lam: jax.Array | float = 0.95,
    transition_mask: jax.Array | None = None,
    bootstrap_values: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute GAE along the action-token chain while bridging across observation tokens."""
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    rewards, values, action_mask = (
        jnp.asarray(rewards, dtype=jnp.float32),
        jnp.asarray(values, dtype=jnp.float32),
        jnp.asarray(action_mask).astype(jnp.bool_),
    )
    if rewards.ndim == 0:
        raise ValueError("rewards must have a sequence axis")
    if rewards.shape != values.shape or rewards.shape != action_mask.shape:
        raise ValueError(
            "rewards, values, and action_mask must have identical shapes; "
            f"got {rewards.shape}, {values.shape}, and {action_mask.shape}"
        )
    explicit_transitions = transition_mask is not None
    if transition_mask is None:
        trans_arr = jnp.zeros_like(action_mask)
    else:
        trans_arr = jnp.asarray(transition_mask).astype(jnp.bool_)
        if trans_arr.shape != rewards.shape:
            raise ValueError(f"transition_mask must match rewards; got {trans_arr.shape} and {rewards.shape}")

    leading = rewards.shape[:-1]
    lam_arr = _broadcast_per_trajectory(lam, leading, "lam")
    boot_arr = _broadcast_per_trajectory(bootstrap_values, leading, "bootstrap_values")

    def scan_step(carry, inputs):
        next_v, next_adv, seen = carry
        r_t, v_t, is_act, trans_t = inputs
        cont = trans_t if explicit_transitions else seen
        adv_t = r_t + float(gamma) * next_v * cont - v_t + float(gamma) * lam_arr * next_adv * cont
        return (
            jnp.where(is_act, v_t, next_v),
            jnp.where(is_act, adv_t, next_adv),
            seen | is_act,
        ), jnp.where(is_act, adv_t, 0.0)

    rev_inputs = tuple(jnp.moveaxis(a[..., ::-1], -1, 0) for a in (rewards, values, action_mask, trans_arr))
    init = (boot_arr, jnp.zeros(leading, dtype=jnp.float32), jnp.zeros(leading, dtype=jnp.bool_))
    _, rev_adv = jax.lax.scan(scan_step, init, rev_inputs)
    advantages = jnp.where(action_mask, jnp.moveaxis(rev_adv, 0, -1)[..., ::-1], 0.0)
    return advantages, jnp.where(action_mask, advantages + values, 0.0)


def following_segment_token_counts(segment_ids: jax.Array, action_mask: jax.Array) -> jax.Array:
    """Count optimized action tokens in chronologically later contiguous segments."""
    segment_ids, action_mask = jnp.asarray(segment_ids, dtype=jnp.int32), jnp.asarray(action_mask).astype(jnp.bool_)
    if action_mask.ndim == 0:
        raise ValueError("action_mask must have a sequence axis")
    if segment_ids.shape != action_mask.shape:
        raise ValueError(
            f"segment_ids and action_mask must have identical shapes; got {segment_ids.shape} and {action_mask.shape}"
        )
    leading = action_mask.shape[:-1]

    def scan_step(carry, inputs):
        cur_seg, cur_cnt, fin_cnt, seen = carry
        seg_t, is_act = inputs
        changed = is_act & seen & (seg_t != cur_seg)
        upd_fin = fin_cnt + jnp.where(changed, cur_cnt, 0)
        upd_cnt = jnp.where(is_act, jnp.where(changed | ~seen, 1, cur_cnt + 1), cur_cnt)
        return (jnp.where(is_act, seg_t, cur_seg), upd_cnt, upd_fin, seen | is_act), jnp.where(is_act, upd_fin, 0)

    rev_inputs = (jnp.moveaxis(segment_ids[..., ::-1], -1, 0), jnp.moveaxis(action_mask[..., ::-1], -1, 0))
    z = jnp.zeros(leading, dtype=jnp.int32)
    _, rev_counts = jax.lax.scan(scan_step, (z, z, z, jnp.zeros(leading, dtype=jnp.bool_)), rev_inputs)
    return jnp.moveaxis(rev_counts, 0, -1)[..., ::-1]


def cross_segment_discount_factors(tokens_after: jax.Array, *, gamma: float, lam: jax.Array | float) -> jax.Array:
    """Compute ``(gamma * lam) ** tokens_after`` for cross-segment advantage discounting."""
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    return jnp.power(float(gamma) * jnp.asarray(lam, dtype=jnp.float32), jnp.asarray(tokens_after))


def cross_segment_advantage_correction(
    advantages: jax.Array,
    segment_ids: jax.Array,
    action_mask: jax.Array,
    *,
    gamma: float = 1.0,
    lam: jax.Array | float = 0.95,
) -> jax.Array:
    """Apply CompactionRL cross-segment credit discount ``(gamma * lam) ** N_after``."""
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    advantages, segment_ids, action_mask = (
        jnp.asarray(advantages, dtype=jnp.float32),
        jnp.asarray(segment_ids, dtype=jnp.int32),
        jnp.asarray(action_mask).astype(jnp.bool_),
    )
    if advantages.ndim == 0:
        raise ValueError("advantages must have a sequence axis")
    if advantages.shape != segment_ids.shape or advantages.shape != action_mask.shape:
        raise ValueError(
            "advantages, segment_ids, and action_mask must have identical shapes; "
            f"got {advantages.shape}, {segment_ids.shape}, and {action_mask.shape}"
        )
    counts = following_segment_token_counts(segment_ids, action_mask)
    lam_arr = _broadcast_per_trajectory(lam, advantages.shape[:-1], "lam")
    return jnp.where(
        action_mask, advantages * cross_segment_discount_factors(counts, gamma=gamma, lam=lam_arr[..., None]), 0.0
    )


__all__ = (
    "cross_segment_advantage_correction",
    "cross_segment_discount_factors",
    "following_segment_token_counts",
    "global_token_denominator",
    "global_token_mean",
    "length_adaptive_lambda",
    "skip_observation_gae",
    "target_aligned_action_mask",
    "target_aligned_token_ids",
)
