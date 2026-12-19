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
"""Self-Normalized Shadow Bridge (SN-Bridge) off-policy RL stabilizer.

Implements Algorithm 1 and Propositions 3.1-3.4 of SN-Bridge: local ``(M + 1)``-way
self-normalized geometric bridge weights directly from unnormalized logits without
full-vocabulary softmax on the loss path.
"""

from __future__ import annotations

import typing as tp

import jax
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array

from .._logprob_utils import compute_token_logps_and_entropies_chunked, resolve_lmhead_projection_module


def _resolve_chunked_lm_head(model: tp.Any, vocab_shard_stage: int | None) -> tuple[tp.Any, tp.Callable, bool]:
    """Resolve projection module, LM-head callable, and input-prep flag."""
    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        raise TypeError(f"{type(model).__name__} does not expose `compute_lm_logits` for chunked SN-Bridge.")
    lm_head_fn = (
        projection_model.make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if hasattr(projection_model, "make_lm_head_fn")
        else projection_model.compute_lm_logits
    )
    return projection_model, lm_head_fn, hasattr(projection_model, "prepare_lm_head_inputs")


def _run_sequence_chunks(seq_len: int, chunk_size: int, step_fn: tp.Callable, init_carry: tp.Any) -> tp.Any:
    """Execute ``step_fn(start, length, chunk_idx, carry)`` over full chunks plus optional tail."""
    num_full_chunks = seq_len // chunk_size
    tail = seq_len % chunk_size
    carry = init_carry
    if num_full_chunks > 0:
        carry = lax.fori_loop(0, num_full_chunks, lambda i, c: step_fn(i * chunk_size, chunk_size, i, c), carry)
    if tail > 0:
        carry = step_fn(num_full_chunks * chunk_size, tail, num_full_chunks, carry)
    return carry


def compute_sn_bridge_per_token_loss(
    gathered_logits: Array,
    shadow_logp_deltas: Array,
    advantages: Array,
    *,
    gamma: float = 0.5,
) -> tuple[Array, dict[str, Array]]:
    """Compute per-token SN-Bridge surrogate loss from ``M + 1`` gathered unnormalized logits."""
    gamma_f = float(gamma)
    if not (0.0 <= gamma_f <= 1.0):
        raise ValueError(f"`gamma` must lie in [0.0, 1.0]; got {gamma}.")
    num_total = int(gathered_logits.shape[-1])
    if num_total < 2:
        raise ValueError(f"SN-Bridge requires at least 1 shadow token (M + 1 >= 2); got shape {gathered_logits.shape}.")
    num_shadows = num_total - 1
    if int(shadow_logp_deltas.shape[-1]) != num_shadows:
        raise ValueError(
            f"`shadow_logp_deltas` last axis ({shadow_logp_deltas.shape[-1]}) must match M = {num_shadows}."
        )

    logits_f32 = gathered_logits.astype(jnp.float32)
    deltas_f32 = jnp.concatenate(
        [jnp.zeros((*shadow_logp_deltas.shape[:-1], 1), dtype=jnp.float32), shadow_logp_deltas.astype(jnp.float32)],
        axis=-1,
    )
    alpha = jax.nn.softmax(jax.lax.stop_gradient(gamma_f * (logits_f32 - deltas_f32)), axis=-1)
    c_m = jnp.asarray(((num_shadows + 1.0) ** 2) / float(num_shadows), dtype=jnp.float32)

    alpha_0 = alpha[..., 0:1]
    w_shadows = -c_m * alpha_0 * alpha[..., 1:]
    w_0 = -jnp.sum(w_shadows, axis=-1, keepdims=True)
    weights = jax.lax.stop_gradient(jnp.concatenate([w_0, w_shadows], axis=-1))

    weighted_logit_score = jnp.sum(weights * logits_f32, axis=-1)
    adv_f32 = jax.lax.stop_gradient(jnp.asarray(advantages, dtype=jnp.float32))
    if adv_f32.ndim < weighted_logit_score.ndim:
        adv_f32 = jnp.expand_dims(adv_f32, axis=-1)
    return -adv_f32 * weighted_logit_score, {
        "alpha_0": jax.lax.stop_gradient(alpha_0.squeeze(-1)),
        "eff_weight": jax.lax.stop_gradient(w_0.squeeze(-1)),
    }


def sample_shadow_tokens_and_deltas(
    behavior_logits: Array,
    emitted_ids: Array,
    *,
    rng_key: Array,
    num_shadows: int = 8,
    temperature: float = 1.0,
) -> tuple[Array, Array]:
    """Draw ``M`` i.i.d. shadow tokens from ``softmax(behavior_logits / T)`` and compute ``Delta_k^q``."""
    m = int(num_shadows)
    if m < 1:
        raise ValueError(f"`num_shadows` must be >= 1; got {num_shadows}.")
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")

    scaled_logits = behavior_logits.astype(jnp.float32) * jnp.asarray(1.0 / temp, dtype=jnp.float32)
    shadow_ids = jnp.stack(
        [jax.random.categorical(k, scaled_logits, axis=-1).astype(jnp.int32) for k in jax.random.split(rng_key, m)],
        axis=-1,
    )
    emitted_logit = jnp.take_along_axis(scaled_logits, emitted_ids[..., None], axis=-1)
    shadow_logits = jnp.take_along_axis(scaled_logits, shadow_ids, axis=-1)
    return jax.lax.stop_gradient(shadow_ids), jax.lax.stop_gradient(shadow_logits - emitted_logit)


def sample_sn_bridge_shadows_and_logps_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    emitted_ids: Array,
    *,
    rng_key: Array,
    token_chunk_size: int,
    num_shadows: int = 8,
    temperature: float = 1.0,
    vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> tuple[Array, Array, Array]:
    """Sample ``M`` shadow tokens, ``Delta_k^q`` offsets, and emitted log-probs in sequence chunks."""
    m = int(num_shadows)
    if m < 1:
        raise ValueError(f"`num_shadows` must be >= 1; got {num_shadows}.")
    if float(temperature) <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")
    projection_model, lm_head_fn, has_prepare = _resolve_chunked_lm_head(model, vocab_shard_stage)

    batch_size, seq_len = emitted_ids.shape
    if seq_len == 0:
        return (
            jnp.zeros((batch_size, 0), dtype=jnp.float32),
            jnp.zeros((batch_size, 0, m), dtype=jnp.int32),
            jnp.zeros((batch_size, 0, m), dtype=jnp.float32),
        )

    chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))

    def _sample_chunk(start, length, chunk_idx, carry):
        cur_logps, cur_sids, cur_deltas = carry
        c_h = lax.dynamic_slice_in_dim(hidden_states, start, length, axis=1)
        c_ids = lax.dynamic_slice_in_dim(emitted_ids, start, length, axis=1)
        if has_prepare:
            c_h = projection_model.prepare_lm_head_inputs(c_h)
        c_logits = lm_head_fn(c_h)
        c_logps, _ = compute_token_logps_and_entropies_chunked(
            c_logits, c_ids, return_entropy=False, chunk_size=vocab_chunk_size
        )
        c_sids, c_deltas = sample_shadow_tokens_and_deltas(
            c_logits, c_ids, rng_key=jax.random.fold_in(rng_key, chunk_idx), num_shadows=m, temperature=temperature
        )
        return (
            lax.dynamic_update_slice(cur_logps, jax.lax.stop_gradient(c_logps.astype(jnp.float32)), (0, start)),
            lax.dynamic_update_slice(cur_sids, c_sids.astype(jnp.int32), (0, start, 0)),
            lax.dynamic_update_slice(cur_deltas, c_deltas.astype(jnp.float32), (0, start, 0)),
        )

    init = (
        jnp.zeros((batch_size, seq_len), dtype=jnp.float32),
        jnp.zeros((batch_size, seq_len, m), dtype=jnp.int32),
        jnp.zeros((batch_size, seq_len, m), dtype=jnp.float32),
    )
    return _run_sequence_chunks(seq_len, chunk_size, _sample_chunk, init)


def compute_sn_bridge_loss_and_logps_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    emitted_ids: Array,
    shadow_ids: Array,
    shadow_logp_deltas: Array,
    advantages: Array,
    *,
    token_chunk_size: int,
    gamma: float = 0.5,
    temperature: float = 1.0,
    return_logps: bool = False,
    vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> tuple[Array, Array | None, dict[str, Array]]:
    """Compute per-token SN-Bridge loss (and optional emitted log-probs) in rematerialized chunks."""
    if float(temperature) <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")
    projection_model, lm_head_fn, has_prepare = _resolve_chunked_lm_head(model, vocab_shard_stage)

    batch_size, seq_len = emitted_ids.shape
    if seq_len == 0:
        empty = jnp.zeros((batch_size, 0), dtype=jnp.float32)
        return empty, (empty if return_logps else None), {"alpha_0": empty, "eff_weight": empty}

    chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))
    inv_temp = jnp.asarray(1.0 / float(temperature), dtype=jnp.float32) if float(temperature) != 1.0 else None
    all_token_ids = jnp.concatenate([emitted_ids[..., None], shadow_ids], axis=-1)
    adv_2d = jnp.broadcast_to(
        jnp.expand_dims(advantages, axis=-1) if advantages.ndim == 1 else advantages,
        (batch_size, seq_len),
    ).astype(jnp.float32)

    @partial_checkpoint
    def _score_chunk(chunk_hidden: Array, chunk_ids: Array, chunk_deltas: Array, chunk_adv: Array):
        if has_prepare:
            chunk_hidden = projection_model.prepare_lm_head_inputs(chunk_hidden)
        chunk_logits = lm_head_fn(chunk_hidden)
        gathered = jnp.take_along_axis(chunk_logits, chunk_ids, axis=-1).astype(jnp.float32)
        if inv_temp is not None:
            gathered = gathered * inv_temp
        loss_tok, aux = compute_sn_bridge_per_token_loss(
            gathered_logits=gathered, shadow_logp_deltas=chunk_deltas, advantages=chunk_adv, gamma=gamma
        )
        if return_logps:
            logps_tok, _ = compute_token_logps_and_entropies_chunked(
                chunk_logits, chunk_ids[..., 0], return_entropy=False, chunk_size=vocab_chunk_size
            )
            return loss_tok, aux["alpha_0"], aux["eff_weight"], logps_tok.astype(jnp.float32)
        return loss_tok, aux["alpha_0"], aux["eff_weight"]

    def _write_chunk(start, length, _chunk_idx, carry):
        c_h = lax.dynamic_slice_in_dim(hidden_states, start, length, axis=1)
        c_ids = lax.dynamic_slice_in_dim(all_token_ids, start, length, axis=1)
        c_del = lax.dynamic_slice_in_dim(shadow_logp_deltas, start, length, axis=1)
        c_adv = lax.dynamic_slice_in_dim(adv_2d, start, length, axis=1)
        vals = _score_chunk(c_h, c_ids, c_del, c_adv)
        return tuple(
            lax.dynamic_update_slice(cur, val.astype(jnp.float32), (0, start))
            for cur, val in zip(carry, vals, strict=True)
        )

    zeros = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
    init = (zeros, zeros, zeros, zeros) if return_logps else (zeros, zeros, zeros)
    out = _run_sequence_chunks(seq_len, chunk_size, _write_chunk, init)
    logps_arr = out[3] if return_logps else None
    return out[0], logps_arr, {"alpha_0": out[1], "eff_weight": out[2]}


def partial_checkpoint(fn: tp.Callable) -> tp.Callable:
    """Wrap ``fn`` with ``jax.checkpoint(..., prevent_cse=False)``."""
    return jax.checkpoint(fn, prevent_cse=False)


def compute_sn_bridge_loss_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    emitted_ids: Array,
    shadow_ids: Array,
    shadow_logp_deltas: Array,
    advantages: Array,
    *,
    token_chunk_size: int,
    gamma: float = 0.5,
    temperature: float = 1.0,
    vocab_shard_stage: int | None = None,
) -> tuple[Array, dict[str, Array]]:
    """Compute per-token SN-Bridge loss from hidden states in rematerialized sequence chunks."""
    loss_arr, _, aux = compute_sn_bridge_loss_and_logps_from_hidden_states(
        model,
        hidden_states,
        emitted_ids,
        shadow_ids,
        shadow_logp_deltas,
        advantages,
        token_chunk_size=token_chunk_size,
        gamma=gamma,
        temperature=temperature,
        return_logps=False,
        vocab_shard_stage=vocab_shard_stage,
    )
    return loss_arr, aux
