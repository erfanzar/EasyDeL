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

"""Sampled-distribution scores shared by synchronous and deferred runner output.

Only compact top-token summaries cross to the host. Scoring does not draw RNGs
or alter the sampler's penalty counters.
"""

from functools import lru_cache, partial

import jax
from jax import numpy as jnp

from easydel.inference.sampling_processors import apply_sparse_sampling_constraints

from ...core.binary_search import apply_topk_mask, apply_topk_mask_bf16, apply_topp_mask, apply_topp_mask_bf16
from ...core.sampler import apply_history_penalties


@partial(jax.jit, static_argnames=("num_logprobs",))
def summarize_logprobs(log_probs, sampled_tokens, *, num_logprobs: int):
    """Return sampled-first candidate IDs, scores and vocabulary ranks per position.

    ``log_probs`` is the actual behavior distribution, not raw model logits.
    The sampled token is always included, including when ``num_logprobs=0``.
    """
    sampled_tokens = jnp.maximum(sampled_tokens.reshape(-1).astype(jnp.int32), 0)
    sampled_scores = jnp.take_along_axis(log_probs, sampled_tokens[:, None], axis=-1)
    ranks = jnp.sum(log_probs > sampled_scores, axis=-1).astype(jnp.int32)
    k = min(max(0, int(num_logprobs)), int(log_probs.shape[-1]))
    if k == 0:
        return sampled_tokens[:, None], sampled_scores, ranks
    top_scores, top_ids = jax.lax.top_k(log_probs, k)
    return (
        jnp.concatenate((sampled_tokens[:, None], top_ids), axis=-1),
        jnp.concatenate((sampled_scores, top_scores), axis=-1),
        ranks,
    )


def _score_sampled_tokens_core(
    logits,
    sampled_tokens,
    token_history,
    seq_lens,
    temperature,
    top_p,
    top_k,
    min_p,
    frequency_penalty,
    presence_penalty,
    repetition_penalty,
    *,
    num_logprobs: int,
    apply_penalties: bool = True,
    apply_topk: bool = True,
    apply_topp: bool = True,
    apply_minp: bool = True,
    sparse_constraints=None,
):
    """Unjitted core of :func:`score_sampled_tokens`, shared by the replicated and row-sharded entrypoints."""
    if sparse_constraints is not None:
        logits = apply_sparse_sampling_constraints(logits, *sparse_constraints)
    if apply_penalties:
        active = jnp.ones((logits.shape[0],), dtype=jnp.bool_)
        logits = apply_history_penalties(
            logits,
            token_history=token_history,
            seq_lens=seq_lens,
            active_mask=active,
            presence_penalties=presence_penalty,
            frequency_penalties=frequency_penalty,
            repetition_penalties=repetition_penalty,
        )
    temperature = temperature.astype(logits.dtype).reshape(-1, 1)
    top_p = top_p.astype(logits.dtype)
    min_p = min_p.astype(logits.dtype).reshape(-1, 1)
    topk_mask = apply_topk_mask_bf16 if logits.dtype == jnp.bfloat16 else apply_topk_mask
    topp_mask = apply_topp_mask_bf16 if logits.dtype == jnp.bfloat16 else apply_topp_mask
    if logits.dtype != jnp.bfloat16:
        logits = logits.astype(jnp.float32)
    min_val = -1e10
    if apply_topk:
        logits = jax.vmap(
            lambda row, k: jax.lax.cond(k > 0, lambda: topk_mask(row[None, :], k, min_val)[0], lambda: row)
        )(logits, top_k)
    if apply_topp:
        logits = jax.vmap(
            lambda row, p: jax.lax.cond(p < 1.0, lambda: topp_mask(row[None, :], p, min_val)[0], lambda: row)
        )(logits, top_p)
    logits = logits.astype(jnp.float32) / jnp.where(temperature <= 0, 1.0, temperature)
    if apply_minp:
        probs = jax.nn.softmax(logits, axis=-1)
        logits = jnp.where(probs >= min_p * jnp.max(probs, axis=-1, keepdims=True), logits, min_val)
    safe_tokens = jnp.maximum(sampled_tokens.reshape(-1).astype(jnp.int32), 0)
    greedy = temperature <= 0
    k = min(max(0, int(num_logprobs)), int(logits.shape[-1]))
    if k == 0:
        # Avoid materializing full [batch, vocab] log_probs and point_mass buffers when only the sampled token is needed.
        sampled_logit = jnp.take_along_axis(logits, safe_tokens[:, None], axis=-1)
        lse = jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
        raw_scores = sampled_logit - lse
        sampled_scores = jnp.where(greedy, jnp.zeros_like(raw_scores), raw_scores)
        raw_ranks = jnp.sum(logits > sampled_logit, axis=-1).astype(jnp.int32)
        ranks = jnp.where(greedy[:, 0], jnp.zeros_like(raw_ranks), raw_ranks)
        return safe_tokens[:, None], sampled_scores, ranks
    log_probs = jax.nn.log_softmax(logits, axis=-1)

    def _apply_greedy_point_mass(lp):
        point_mass = jnp.where(jnp.arange(lp.shape[-1])[None, :] == safe_tokens[:, None], 0.0, -jnp.inf)
        return jnp.where(greedy, point_mass, lp)

    log_probs = jax.lax.cond(jnp.any(greedy), _apply_greedy_point_mass, lambda lp: lp, log_probs)
    return summarize_logprobs(log_probs, safe_tokens, num_logprobs=k)


@partial(
    jax.jit,
    static_argnames=("num_logprobs", "apply_penalties", "apply_topk", "apply_topp", "apply_minp"),
)
def score_sampled_tokens(
    logits,
    sampled_tokens,
    token_history,
    seq_lens,
    temperature,
    top_p,
    top_k,
    min_p,
    frequency_penalty,
    presence_penalty,
    repetition_penalty,
    *,
    num_logprobs: int,
    apply_penalties: bool = True,
    apply_topk: bool = True,
    apply_topp: bool = True,
    apply_minp: bool = True,
    sparse_constraints=None,
):
    """Score normal sampler output with its exact dtype, constraints, penalties and filters.

    Parameter casts and filter order mirror SamplerExecutor and core.sampler:
    sparse sampling constraints, history penalties, top-k, top-p, temperature,
    min-p. Greedy rows are a point mass, so their emitted token has behavior
    log probability zero. All probability reductions accumulate in float32.

    The static boolean fastpath flags (``apply_penalties``, ``apply_topk``,
    ``apply_topp``, ``apply_minp``) default to ``True`` for full generality and
    may be set to ``False`` by callers that have verified on host that no row
    in the batch activates the corresponding transform, avoiding unnecessary
    full-vocabulary passes and large ``token_history`` transfers.
    """
    return _score_sampled_tokens_core(
        logits,
        sampled_tokens,
        token_history,
        seq_lens,
        temperature,
        top_p,
        top_k,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        num_logprobs=num_logprobs,
        apply_penalties=apply_penalties,
        apply_topk=apply_topk,
        apply_topp=apply_topp,
        apply_minp=apply_minp,
        sparse_constraints=sparse_constraints,
    )


@lru_cache(maxsize=64)
def build_sharded_score_sampled_tokens(
    row_sharding: jax.sharding.NamedSharding,
    *,
    num_logprobs: int,
    apply_penalties: bool,
    apply_topk: bool,
    apply_topp: bool,
    apply_minp: bool,
):
    """Build a row-sharded ``score_sampled_tokens`` program over ``row_sharding.mesh``.

    Splits ``[batch, vocab]`` logits and per-row parameters across all mesh devices via
    ``jax.shard_map`` so each device scores only ``batch // mesh.size`` rows, then
    all-gathers the compact ``(ids, scores, ranks)`` outputs into a replicated result.
    """
    mesh = row_sharding.mesh
    axes = tuple(mesh.axis_names)
    row_spec = jax.sharding.PartitionSpec(axes)
    row_2d_spec = jax.sharding.PartitionSpec(axes, None)
    replicated = jax.sharding.PartitionSpec()
    in_specs = (
        row_2d_spec,  # logits [B, V]
        row_spec,  # sampled_tokens [B]
        row_2d_spec,  # token_history [B, H]
        row_spec,  # seq_lens [B]
        row_spec,  # temperature [B]
        row_spec,  # top_p [B]
        row_spec,  # top_k [B]
        row_spec,  # min_p [B]
        row_spec,  # frequency_penalty [B]
        row_spec,  # presence_penalty [B]
        row_spec,  # repetition_penalty [B]
    )
    out_specs = (replicated, replicated, replicated)
    out_sharding = jax.sharding.NamedSharding(mesh, replicated)

    def _local_score(
        logits,
        sampled_tokens,
        token_history,
        seq_lens,
        temperature,
        top_p,
        top_k,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
    ):
        ids, scores, ranks = _score_sampled_tokens_core(
            logits,
            sampled_tokens,
            token_history,
            seq_lens,
            temperature,
            top_p,
            top_k,
            min_p,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            num_logprobs=num_logprobs,
            apply_penalties=apply_penalties,
            apply_topk=apply_topk,
            apply_topp=apply_topp,
            apply_minp=apply_minp,
            sparse_constraints=None,
        )
        return (
            jax.lax.all_gather(ids, axes, tiled=True),
            jax.lax.all_gather(scores, axes, tiled=True),
            jax.lax.all_gather(ranks, axes, tiled=True),
        )

    sharded_fn = jax.shard_map(
        _local_score,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )
    return jax.jit(sharded_fn, out_shardings=(out_sharding, out_sharding, out_sharding))
