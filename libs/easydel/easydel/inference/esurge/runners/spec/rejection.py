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

"""Batched, jitted speculative-decoding rejection sampling with position-hashed uniforms."""

from __future__ import annotations

import jax
from jax import numpy as jnp

DRAFT_PROB_PENALTY = 5e-5
DRAFT_POS_HASH_MUL = 10000019

_STREAM_BONUS = 0
_STREAM_REJECT = 1
_STREAM_ACCEPT = 2


def _inverse_cdf_sample(weights: jax.Array, uniforms: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Sample one index per row from unnormalized non-negative weights via inverse CDF."""
    vocab = weights.shape[-1]
    cdf = jnp.cumsum(weights, axis=-1)
    total = cdf[:, -1]
    idx = jnp.sum((cdf <= (uniforms * total)[:, None]).astype(jnp.int32), axis=-1)
    positions = jnp.arange(vocab, dtype=jnp.int32)[None, :]
    last_positive = jnp.max(jnp.where(weights > 0, positions, 0), axis=-1)
    return jnp.minimum(idx, last_positive).astype(jnp.int32), total


@jax.jit
def rejection_sample_from_uniforms(
    target_log_probs: jax.Array,
    draft_log_probs: jax.Array,
    draft_tokens: jax.Array,
    num_verified: jax.Array,
    accept_uniforms: jax.Array,
    sample_uniforms: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Verify draft windows across all rows using caller-supplied uniforms.

    Args:
        target_log_probs: ``[R, k+1, V]`` filtered target log-probs.
        draft_log_probs: ``[R, k, V]`` drafter log-probs.
        draft_tokens: ``[R, k]`` int32 draft token ids.
        num_verified: ``[R]`` int32 verified draft count per row (``0..k``).
        accept_uniforms: ``[R, k]`` float32 acceptance uniforms in ``[0, 1)``.
        sample_uniforms: ``[R, k+1]`` float32 residual/bonus uniforms in ``[0, 1)``.

    Returns:
        ``(accepted [R], emitted [R, k+1])`` int32 arrays (``emitted`` padded with ``-1``).
    """
    target = target_log_probs.astype(jnp.float32)
    draft = draft_log_probs.astype(jnp.float32)
    tokens = draft_tokens.astype(jnp.int32)
    n_rows, k_plus_1, _vocab = target.shape
    k = k_plus_1 - 1
    verified = jnp.clip(num_verified.astype(jnp.int32), 0, k)

    if k > 0:
        t_lp = jnp.take_along_axis(target[:, :k, :], tokens[:, :, None], axis=-1)[..., 0]
        d_lp = jnp.take_along_axis(draft, tokens[:, :, None], axis=-1)[..., 0]
        zero_target_mass = (t_lp == -jnp.inf) | (jnp.exp(t_lp) == 0.0) | ~jnp.isfinite(t_lp)
        accept_lp = jnp.where(zero_target_mass, -jnp.inf, jnp.minimum(t_lp - d_lp, 0.0))
        steps = jnp.arange(k, dtype=jnp.int32)[None, :]
        accept = (accept_uniforms.astype(jnp.float32) < jnp.exp(accept_lp)) & (steps < verified[:, None])
        accepted = jnp.sum(jnp.cumprod(accept.astype(jnp.int32), axis=-1), axis=-1).astype(jnp.int32)
    else:
        accepted = jnp.zeros((n_rows,), dtype=jnp.int32)
    rejected = accepted < verified

    row_ids = jnp.arange(n_rows, dtype=jnp.int32)
    target_row = target[row_ids, accepted]
    p_target = jnp.exp(target_row)
    if k > 0:
        draft_row = draft[row_ids, jnp.minimum(accepted, k - 1)]
        residual = jnp.maximum(p_target - jnp.exp(draft_row - DRAFT_PROB_PENALTY), 0.0)
        weights = jnp.where(rejected[:, None], residual, p_target)
    else:
        weights = p_target
    u_sample = sample_uniforms.astype(jnp.float32)[row_ids, accepted]
    sampled, mass = _inverse_cdf_sample(weights, u_sample)
    final = jnp.where(mass > 0, sampled, jnp.argmax(target_row, axis=-1).astype(jnp.int32))

    cols = jnp.arange(k_plus_1, dtype=jnp.int32)[None, :]
    padded_drafts = jnp.concatenate([tokens, jnp.full((n_rows, 1), -1, dtype=jnp.int32)], axis=1)
    emitted = jnp.where(
        cols < accepted[:, None],
        padded_drafts,
        jnp.where(cols == accepted[:, None], final[:, None], jnp.int32(-1)),
    )
    return accepted, emitted.astype(jnp.int32)


def spec_rejection_uniforms(
    rng_key: jax.Array,
    positions: jax.Array,
    num_verified: jax.Array,
    num_drafts: int,
) -> tuple[jax.Array, jax.Array]:
    """Derive position-hashed ``(accept_uniforms [R, k], sample_uniforms [R, k+1])``."""
    steps = jnp.arange(num_drafts + 1, dtype=jnp.uint32)
    counters = positions.astype(jnp.uint32)[:, None] + steps[None, :] * jnp.uint32(DRAFT_POS_HASH_MUL)

    def _grid(stream: int) -> jax.Array:
        return jax.vmap(
            jax.vmap(
                lambda c: jax.random.uniform(jax.random.fold_in(jax.random.fold_in(rng_key, c), stream), (), jnp.float32)
            )
        )(counters)

    accept_u = _grid(_STREAM_ACCEPT)[:, :num_drafts]
    reject_u = _grid(_STREAM_REJECT)
    bonus_u = _grid(_STREAM_BONUS)
    is_bonus = steps.astype(jnp.int32)[None, :] >= num_verified.astype(jnp.int32)[:, None]
    return accept_u, jnp.where(is_bonus, bonus_u, reject_u)


@jax.jit
def spec_rejection_sample(
    target_log_probs: jax.Array,
    draft_log_probs: jax.Array,
    draft_tokens: jax.Array,
    num_verified: jax.Array,
    rng_key: jax.Array,
    positions: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Batched speculative rejection sampling with position-hashed randomness."""
    accept_u, sample_u = spec_rejection_uniforms(rng_key, positions, num_verified, int(draft_tokens.shape[1]))
    return rejection_sample_from_uniforms(
        target_log_probs, draft_log_probs, draft_tokens, num_verified, accept_u, sample_u
    )


__all__ = (
    "DRAFT_POS_HASH_MUL",
    "DRAFT_PROB_PENALTY",
    "rejection_sample_from_uniforms",
    "spec_rejection_sample",
    "spec_rejection_uniforms",
)
