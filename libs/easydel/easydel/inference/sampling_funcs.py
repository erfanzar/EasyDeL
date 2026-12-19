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

"""JAX-based token sampling functions (top-p nucleus and penalized dynamic sampling)."""

from __future__ import annotations

import os
from functools import partial

import jax
from jax import numpy as jnp

from .logits_process import (
    FrequencyPenaltyLogitsProcessor,
    LogitsProcessorList,
    PresencePenaltyLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
)

TOPK_FOR_COMPUTE = int(os.getenv("EASYDEL_TOPK_FOR_COMPUTE", "64"))


def sample_top_p_efficient(
    logits: jax.Array,
    top_p: jax.Array,
    temperature: jax.Array,
    rng: jax.random.PRNGKey,
    top_k_for_computation: int = TOPK_FOR_COMPUTE,
) -> jax.Array:
    """Two-stage top-k then nucleus (top-p) sampling with float32 temperature scaling.

    Args:
        logits: Unnormalized logits of shape ``(..., vocab_size)``.
        top_p: Cumulative probability threshold in ``(0, 1]``.
        temperature: Scaling temperature; ``<= 1e-6`` falls back to greedy argmax.
        rng: JAX PRNG key.
        top_k_for_computation: Candidate cap before softmax/cumsum.

    Returns:
        Sampled token indices of shape ``logits.shape[:-1]``.
    """
    effective_k = min(top_k_for_computation, logits.shape[-1])
    logits_f32 = logits.astype(jnp.float32)
    temp_f32 = jnp.asarray(temperature, dtype=jnp.float32)
    top_p_f32 = jnp.asarray(top_p, dtype=jnp.float32)
    is_greedy = temp_f32 <= 1e-6
    safe_temp = jnp.where(is_greedy, jnp.ones_like(temp_f32), temp_f32)
    top_k_logits, top_k_indices = jax.lax.top_k(logits_f32 / jnp.expand_dims(safe_temp, axis=-1), k=effective_k)
    top_k_probs = jax.nn.softmax(top_k_logits, axis=-1)
    # Retain every token whose preceding cumulative mass is below top_p (includes the crossing token).
    preceding_mass = jnp.cumsum(top_k_probs, axis=-1) - top_k_probs
    keep_mask = (preceding_mass < jnp.expand_dims(top_p_f32, axis=-1)).at[..., 0].set(True)
    sampled_k = jax.random.categorical(rng, jnp.where(keep_mask, top_k_logits, -jnp.inf))
    sampled = jnp.take_along_axis(top_k_indices, jnp.expand_dims(sampled_k, axis=-1), axis=-1).squeeze(-1)
    return jnp.where(is_greedy, top_k_indices[..., 0], sampled)


def vmaped_sample_top_p_efficient(
    logits: jax.Array,
    top_p: jax.Array,
    temperature: jax.Array,
    rng: jax.random.PRNGKey,
    top_k_for_computation: int = TOPK_FOR_COMPUTE,
) -> jax.Array:
    """Vectorized ``sample_top_p_efficient`` with independent per-row PRNG keys."""
    row_rngs = jax.random.split(rng, logits.shape[0])
    return jax.vmap(sample_top_p_efficient, in_axes=(0, 0, 0, 0, None), out_axes=0)(
        logits, top_p, temperature, row_rngs, top_k_for_computation
    )


def dynamic_sample_tokens(
    tokens: jax.Array,
    length: jax.Array,
    logits: jax.Array,
    top_p: jax.Array,
    temperature: jax.Array,
    random_sampling: jax.Array,
    presence_penalty: jax.Array,
    frequency_penalty: jax.Array,
    repetition_penalty: jax.Array,
    rngs: jax.Array,
) -> jax.Array:
    """Sample a batch with per-row penalties and greedy/nucleus dispatch; returns ``(B, 1, 1)``."""
    return _dynamic_sample_tokens(
        tokens,
        length,
        logits,
        top_p,
        temperature,
        random_sampling,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        jax.random.split(rngs, logits.shape[0]),
    )


@partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0), out_axes=0)
def _dynamic_sample_tokens(
    tokens: jax.Array,
    length: jax.Array,
    logits: jax.Array,
    top_p: jax.Array,
    temperature: jax.Array,
    random_sampling: jax.Array,
    presence_penalty: jax.Array,
    frequency_penalty: jax.Array,
    repetition_penalty: jax.Array,
    rngs: jax.Array,
) -> jax.Array:
    penalized = LogitsProcessorList(
        [
            PresencePenaltyLogitsProcessor(presence_penalty.astype(jnp.float32)),
            FrequencyPenaltyLogitsProcessor(frequency_penalty.astype(jnp.float32)),
            RepetitionPenaltyLogitsProcessor(repetition_penalty.astype(jnp.float32)),
        ]
    )(tokens.reshape(1, -1), logits.reshape(1, -1), length)
    return jax.lax.cond(
        random_sampling,
        lambda s, p, t: sample_top_p_efficient(s, p, t, rngs)[:, None],
        lambda s, _p, _t: jnp.argmax(s, axis=-1)[:, None],
        penalized,
        top_p.astype(jnp.float32),
        temperature.astype(jnp.float32),
    )
