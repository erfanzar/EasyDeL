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

"""Sampled-distribution logprob scoring shared by synchronous and deferred runner output."""

from functools import lru_cache, partial

import jax
from jax import numpy as jnp

from easydel.inference.sampling_processors import apply_sparse_sampling_constraints

from ...core.binary_search import apply_topk_mask, apply_topk_mask_bf16, apply_topp_mask, apply_topp_mask_bf16
from ...core.sampler import apply_history_penalties


@partial(jax.jit, static_argnames=("num_logprobs",))
def summarize_logprobs(log_probs, sampled_tokens, *, num_logprobs: int):
    """Return sampled-first candidate IDs, scores, and vocabulary ranks per position."""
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
    """Unjitted core shared by replicated and row-sharded sampled-token scoring."""
    if sparse_constraints is not None:
        logits = apply_sparse_sampling_constraints(logits, *sparse_constraints)
    if apply_penalties:
        logits = apply_history_penalties(
            logits,
            token_history=token_history,
            seq_lens=seq_lens,
            active_mask=jnp.ones((logits.shape[0],), dtype=jnp.bool_),
            presence_penalties=presence_penalty,
            frequency_penalties=frequency_penalty,
            repetition_penalties=repetition_penalty,
        )
    temperature = temperature.astype(logits.dtype).reshape(-1, 1)
    top_p = top_p.astype(logits.dtype)
    min_p = min_p.astype(logits.dtype).reshape(-1, 1)
    use_bf16 = logits.dtype == jnp.bfloat16
    topk_mask = apply_topk_mask_bf16 if use_bf16 else apply_topk_mask
    topp_mask = apply_topp_mask_bf16 if use_bf16 else apply_topp_mask
    if not use_bf16:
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
        sampled_logit = jnp.take_along_axis(logits, safe_tokens[:, None], axis=-1)
        raw_scores = sampled_logit - jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)
        sampled_scores = jnp.where(greedy, jnp.zeros_like(raw_scores), raw_scores)
        raw_ranks = jnp.sum(logits > sampled_logit, axis=-1).astype(jnp.int32)
        return safe_tokens[:, None], sampled_scores, jnp.where(greedy[:, 0], jnp.zeros_like(raw_ranks), raw_ranks)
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
    """Score sampler outputs with exact sampler dtype, constraints, penalties, and filters."""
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
    """Build a row-sharded ``score_sampled_tokens`` program over ``row_sharding.mesh``."""
    mesh = row_sharding.mesh
    axes = tuple(mesh.axis_names)
    row_spec = jax.sharding.PartitionSpec(axes)
    row_2d_spec = jax.sharding.PartitionSpec(axes, None)
    replicated = jax.sharding.PartitionSpec()
    in_specs = (row_2d_spec, row_spec, row_2d_spec, *((row_spec,) * 8))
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
        outs = _score_sampled_tokens_core(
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
        return tuple(jax.lax.all_gather(x, axes, tiled=True) for x in outs)

    sharded_fn = jax.shard_map(
        _local_score, mesh=mesh, in_specs=in_specs, out_specs=(replicated, replicated, replicated), check_vma=False
    )
    return jax.jit(sharded_fn, out_shardings=(out_sharding, out_sharding, out_sharding))
