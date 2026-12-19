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

"""Pure-JAX token sampling and history-penalty functions for eSurge."""

import jax
from jax import lax
from jax import numpy as jnp

from .binary_search import (
    apply_min_p_mask,
    apply_penalties,
    apply_topk_mask,
    apply_topk_mask_bf16,
    apply_topp_mask,
    apply_topp_mask_bf16,
)
from .sampling_metadata import SamplingMetadata


def _greedy_sample(logits: jax.Array) -> jax.Array:
    """Return int32 argmax token IDs along the vocabulary axis."""
    return jnp.argmax(logits, axis=-1).astype(jnp.int32)


def _regular_sample(
    logits: jax.Array,
    sampling_metadata: SamplingMetadata,
    rng: jax.Array,
    *,
    per_row_rng: jax.Array | None = None,
) -> jax.Array:
    """Stochastic sampling (top-k -> top-p -> temperature -> min-p) with per-row greedy override."""
    min_val = -1e10
    need_top_k = jnp.any(sampling_metadata.top_ks > 0)
    need_top_p = jnp.any(sampling_metadata.top_ps < 1.0)
    need_temp = jnp.any(sampling_metadata.temperatures != 1.0)
    need_filter_math = need_top_k | need_top_p | need_temp | sampling_metadata.need_min_p_sampling
    batch_size = logits.shape[0]

    if per_row_rng is not None:
        row_rngs = per_row_rng[:batch_size]

        def sample_direct(legi):
            return jax.vmap(lambda row, key: jax.random.categorical(key, row).astype(jnp.int32))(legi, row_rngs)
    else:
        seeds = (
            jnp.arange(batch_size, dtype=jnp.int32)
            if sampling_metadata.sampling_seeds is None
            else sampling_metadata.sampling_seeds[:batch_size].astype(jnp.int32)
        )

        def sample_direct(legi):
            return jax.vmap(
                lambda row, seed: jax.random.categorical(jax.random.fold_in(rng, seed), row).astype(jnp.int32)
            )(legi, seeds)

    def sample_filtered(legi):
        use_bf16 = legi.dtype == jnp.bfloat16
        topk_fn = apply_topk_mask_bf16 if use_bf16 else apply_topk_mask
        topp_fn = apply_topp_mask_bf16 if use_bf16 else apply_topp_mask
        if not use_bf16:
            legi = legi.astype(jnp.float32)

        legi = lax.cond(
            need_top_k,
            lambda x: jax.vmap(
                lambda row, k: lax.cond(k > 0, lambda: topk_fn(row[None, :], k, min_val)[0], lambda: row)
            )(x, sampling_metadata.top_ks),
            lambda x: x,
            legi,
        )
        legi = lax.cond(
            need_top_p,
            lambda x: jax.vmap(
                lambda row, p: lax.cond(p < 1.0, lambda: topp_fn(row[None, :], p, min_val)[0], lambda: row)
            )(x, sampling_metadata.top_ps),
            lambda x: x,
            legi,
        )
        legi = legi.astype(jnp.float32)
        # Guard sentinel/zero temperatures <= 0 with 1.0 so mixed greedy+sampling batches stay finite.
        legi = lax.cond(
            need_temp,
            lambda x: x / jnp.where(sampling_metadata.temperatures <= 0.0, 1.0, sampling_metadata.temperatures),
            lambda x: x,
            legi,
        )
        legi = lax.cond(
            sampling_metadata.need_min_p_sampling,
            lambda x: apply_min_p_mask(x, sampling_metadata),
            lambda x: x,
            legi,
        )
        return sample_direct(legi)

    sampled = lax.cond(need_filter_math, sample_filtered, sample_direct, logits)
    is_greedy_row = (sampling_metadata.temperatures <= 0.0).reshape(-1)
    return jnp.where(is_greedy_row, _greedy_sample(logits), sampled)


def sample_top_p_rows(
    logits: jax.Array,
    temperatures: jax.Array,
    top_ps: jax.Array,
    sampling_seeds: jax.Array,
    rng: jax.Array,
    *,
    unroll_search: bool = False,
) -> jax.Array:
    """Straight-line top-p + temperature sampling for host-classified batches without top-k/min-p."""
    min_val = -1e10
    if logits.dtype == jnp.bfloat16:
        legi = jax.vmap(lambda row, p: apply_topp_mask_bf16(row[None, :], p, min_val, unroll_search)[0])(logits, top_ps)
    else:
        legi = jax.vmap(lambda row, p: apply_topp_mask(row[None, :], p, min_val)[0])(logits.astype(jnp.float32), top_ps)
    legi = legi.astype(jnp.float32) / jnp.where(temperatures <= 0.0, 1.0, temperatures)
    return jax.vmap(lambda row, seed: jax.random.categorical(jax.random.fold_in(rng, seed), row).astype(jnp.int32))(
        legi, sampling_seeds.astype(jnp.int32)
    )


def build_history_token_counts(
    *,
    token_history: jax.Array,
    seq_lens: jax.Array,
    active_mask: jax.Array,
    vocab_size: int,
    count_dtype: jnp.dtype = jnp.uint32,
) -> jax.Array:
    """Build exact per-row token occurrence counts ``[batch, vocab_size]``."""
    batch_size, history_width = token_history.shape
    valid = (jnp.arange(history_width, dtype=jnp.int32)[None, :] < seq_lens[:, None]) & active_mask[:, None]
    safe_history = jnp.where(valid, token_history, 0)
    rows = jnp.broadcast_to(jnp.arange(batch_size, dtype=jnp.int32)[:, None], safe_history.shape)
    return jnp.zeros((batch_size, vocab_size), dtype=count_dtype).at[rows, safe_history].add(valid.astype(count_dtype))


def apply_history_penalties_from_counts(
    logits: jax.Array,
    *,
    token_counts: jax.Array,
    active_mask: jax.Array,
    presence_penalties: jax.Array,
    frequency_penalties: jax.Array,
    repetition_penalties: jax.Array,
) -> jax.Array:
    """Apply presence, frequency, and CTRL repetition penalties using precomputed token counts."""
    b = logits.shape[0]
    active_mask = active_mask[:b].astype(jnp.bool_)
    presence_penalties = presence_penalties[:b].astype(logits.dtype)
    frequency_penalties = frequency_penalties[:b].astype(logits.dtype)
    repetition_penalties = repetition_penalties[:b].astype(logits.dtype)
    need = jnp.any(
        active_mask & ((presence_penalties != 0.0) | (frequency_penalties != 0.0) | (repetition_penalties != 1.0))
    )

    def _apply(legi: jax.Array) -> jax.Array:
        counts = token_counts[:b]
        present = counts > 0
        adj = (
            legi
            - present.astype(legi.dtype) * presence_penalties[:, None]
            - counts.astype(legi.dtype) * frequency_penalties[:, None]
        )
        rep = repetition_penalties[:, None]
        repeated = jnp.where(adj > 0, adj / rep, jnp.where(adj < 0, adj * rep, adj))
        return jnp.where(active_mask[:, None], jnp.where(present, repeated, adj), legi)

    return lax.cond(need, _apply, lambda x: x, logits)


def update_token_counts(
    token_counts: jax.Array,
    *,
    row_indices: jax.Array,
    sampled_tokens: jax.Array,
    valid_mask: jax.Array,
) -> jax.Array:
    """Increment exact token counts for rows with ``valid_mask == True``."""
    valid = valid_mask.astype(jnp.bool_)
    safe_rows = jnp.where(valid, row_indices.astype(jnp.int32), 0)
    safe_tokens = jnp.where(valid, sampled_tokens.astype(jnp.int32), 0)
    return token_counts.at[safe_rows, safe_tokens].add(valid.astype(token_counts.dtype))


def overwrite_token_count_rows(
    token_counts: jax.Array,
    *,
    row_indices: jax.Array,
    token_ids: jax.Array,
    counts: jax.Array,
) -> jax.Array:
    """Replace whole count rows from sparse ``(token_ids, counts)`` entries (dropping out-of-range rows)."""
    rows = row_indices.astype(jnp.int32)
    return (
        token_counts.at[rows]
        .set(0, mode="drop")
        .at[rows[:, None], token_ids.astype(jnp.int32)]
        .add(counts.astype(token_counts.dtype), mode="drop")
    )


def apply_history_penalties(
    logits: jax.Array,
    *,
    token_history: jax.Array,
    seq_lens: jax.Array,
    active_mask: jax.Array,
    presence_penalties: jax.Array,
    frequency_penalties: jax.Array,
    repetition_penalties: jax.Array,
) -> jax.Array:
    """One-shot reference wrapper combining ``build_history_token_counts`` and ``apply_history_penalties_from_counts``."""
    b = logits.shape[0]
    active = active_mask[:b].astype(jnp.bool_)
    counts = build_history_token_counts(
        token_history=token_history[:b],
        seq_lens=seq_lens[:b].astype(jnp.int32),
        active_mask=active,
        vocab_size=logits.shape[1],
    )
    return apply_history_penalties_from_counts(
        logits,
        token_counts=counts,
        active_mask=active,
        presence_penalties=presence_penalties[:b].astype(logits.dtype),
        frequency_penalties=frequency_penalties[:b].astype(logits.dtype),
        repetition_penalties=repetition_penalties[:b].astype(logits.dtype),
    )


def sample_tokens(
    logits: jax.Array,
    sampling_metadata: SamplingMetadata,
    rng: jax.Array,
    *,
    per_row_rng: jax.Array | None = None,
) -> jax.Array:
    """Main eSurge token sampling entry point (penalties + greedy/stochastic dispatch)."""
    logits = lax.cond(
        sampling_metadata.do_penalties,
        lambda x: apply_penalties(x, sampling_metadata),
        lambda x: x,
        logits,
    )
    return lax.cond(
        sampling_metadata.is_all_greedy,
        lambda: _greedy_sample(logits),
        lambda: _regular_sample(logits, sampling_metadata, rng, per_row_rng=per_row_rng),
    )
