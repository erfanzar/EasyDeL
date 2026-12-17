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

Implements Algorithm 1 and Propositions 3.1-3.4 of
"SN-Bridge: Stabilizing Off-Policy LLM Reinforcement Learning via Joint Self-Normalization":

At each token position ``t``, given the emitted token ``X_0 = y_t`` and ``M`` i.i.d.
shadow tokens ``X_1, ..., X_M ~ q(. | h_t)`` with behavior log-prob offsets
``Delta_k^q = log q(X_k) - log q(X_0)`` (``Delta_0^q = 0``), SN-Bridge computes
local ``(M + 1)``-way self-normalized geometric bridge weights directly from
unnormalized logits ``z``:

    alpha^(gamma) = softmax_{k=0..M}(gamma * (z_{X_k} - Delta_k^q))
    c_M           = (M + 1)^2 / M
    w_k           = -c_M * alpha_0 * alpha_k       (k >= 1)
    w_0           = -sum_{k=1..M} w_k = c_M * alpha_0 * (1 - alpha_0)
    L_t           = -A_t * sum_{k=0..M} sg[w_k] * z_{X_k}

Key theoretical guarantees satisfied identically for every finite ``M >= 1``:
  1. Exact logit gradient of the sampled-selection objective ``-(c_M / gamma) * A * alpha_0^(gamma)``.
  2. Exact finite-``M`` baseline-shift invariance (``E_S[G(S)] = 0`` for arbitrary ``p_theta, q``).
  3. Uniformly bounded per-token logit update ``||g||_1 <= ((M + 1)^2 / (2M)) * |A|`` without clipping.
  4. Exact loss-path cancellation of the vocabulary log-partition ``log Z(z)`` (no full-vocab softmax).
"""

from __future__ import annotations

import typing as tp

import jax
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array

from .._logprob_utils import (
    compute_token_logps_and_entropies_chunked,
    resolve_lmhead_projection_module,
)


def compute_sn_bridge_per_token_loss(
    gathered_logits: Array,
    shadow_logp_deltas: Array,
    advantages: Array,
    *,
    gamma: float = 0.5,
) -> tuple[Array, dict[str, Array]]:
    """Compute per-token SN-Bridge surrogate loss from ``M + 1`` gathered unnormalized logits.

    Args:
        gathered_logits: Float array of shape ``[..., M + 1]`` where index ``0`` is the
            emitted token logit ``z_{X_0}`` and indices ``1..M`` are shadow token logits
            ``z_{X_1..M}``.
        shadow_logp_deltas: Float array of shape ``[..., M]`` holding behavior-policy
            log-probability offsets ``Delta_k^q = log q(X_k) - log q(X_0)`` for ``k = 1..M``.
        advantages: Float array broadcastable to ``gathered_logits.shape[:-1]`` holding
            per-token or per-sequence advantages ``A(X_0)``.
        gamma: Geometric bridge temperature in ``[0.0, 1.0]``. ``0.0`` recovers Monte Carlo
            Score Centering, ``0.5`` is the Hellinger geometric bridge default, and ``1.0``
            gives clip-free self-normalized IS.

    Returns:
        Tuple ``(per_token_loss, aux)`` where ``per_token_loss`` has shape
        ``gathered_logits.shape[:-1]`` and ``aux`` contains detached diagnostic arrays
        (``alpha_0``, ``eff_weight``).
    """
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
        [
            jnp.zeros((*shadow_logp_deltas.shape[:-1], 1), dtype=jnp.float32),
            shadow_logp_deltas.astype(jnp.float32),
        ],
        axis=-1,
    )
    bridge_scores = jax.lax.stop_gradient(gamma_f * (logits_f32 - deltas_f32))
    alpha = jax.nn.softmax(bridge_scores, axis=-1)
    c_m = jnp.asarray(((num_shadows + 1.0) ** 2) / float(num_shadows), dtype=jnp.float32)

    alpha_0 = alpha[..., 0:1]
    w_shadows = -c_m * alpha_0 * alpha[..., 1:]
    w_0 = -jnp.sum(w_shadows, axis=-1, keepdims=True)
    weights = jax.lax.stop_gradient(jnp.concatenate([w_0, w_shadows], axis=-1))

    weighted_logit_score = jnp.sum(weights * logits_f32, axis=-1)
    adv_f32 = jax.lax.stop_gradient(jnp.asarray(advantages, dtype=jnp.float32))
    if adv_f32.ndim < weighted_logit_score.ndim:
        adv_f32 = jnp.expand_dims(adv_f32, axis=-1)
    per_token_loss = -adv_f32 * weighted_logit_score

    aux = {
        "alpha_0": jax.lax.stop_gradient(alpha_0.squeeze(-1)),
        "eff_weight": jax.lax.stop_gradient(w_0.squeeze(-1)),
    }
    return per_token_loss, aux


def sample_shadow_tokens_and_deltas(
    behavior_logits: Array,
    emitted_ids: Array,
    *,
    rng_key: Array,
    num_shadows: int = 8,
    temperature: float = 1.0,
) -> tuple[Array, Array]:
    """Draw ``M`` i.i.d. shadow tokens from ``softmax(behavior_logits / T)`` and compute ``Delta_k^q``.

    Because ``Delta_k^q = log q(X_k) - log q(X_0) = (z^q_{X_k} - z^q_{X_0}) / T``, the
    vocabulary log-partition cancels and no full-vocabulary ``log_softmax`` is needed.

    Args:
        behavior_logits: Unnormalized rollout/behavior logits of shape ``[..., vocab_size]``.
        emitted_ids: Emitted token indices of shape ``[...]``.
        rng_key: JAX PRNG key used to draw ``M`` i.i.d. shadow tokens per position.
        num_shadows: Number of shadow tokens ``M >= 1``.
        temperature: Positive sampling temperature ``T``.

    Returns:
        Tuple ``(shadow_ids, shadow_logp_deltas)`` both of shape ``[..., M]``.
    """
    m = int(num_shadows)
    if m < 1:
        raise ValueError(f"`num_shadows` must be >= 1; got {num_shadows}.")
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")

    scaled_logits = behavior_logits.astype(jnp.float32) * jnp.asarray(1.0 / temp, dtype=jnp.float32)
    keys = jax.random.split(rng_key, m)
    shadow_list = [jax.random.categorical(k, scaled_logits, axis=-1).astype(jnp.int32) for k in keys]
    shadow_ids = jnp.stack(shadow_list, axis=-1)

    emitted_logit = jnp.take_along_axis(scaled_logits, emitted_ids[..., None], axis=-1)
    shadow_logits = jnp.take_along_axis(scaled_logits, shadow_ids, axis=-1)
    shadow_logp_deltas = jax.lax.stop_gradient(shadow_logits - emitted_logit)
    return jax.lax.stop_gradient(shadow_ids), shadow_logp_deltas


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
    """Sample ``M`` shadow tokens, ``Delta_k^q`` offsets, and emitted log-probs in sequence chunks.

    Projects only ``[batch, token_chunk_size, hidden_dim]`` through the LM head at a time so
    long-context rollouts never materialize ``[batch, seq_len, vocab_size]``.
    """
    m = int(num_shadows)
    if m < 1:
        raise ValueError(f"`num_shadows` must be >= 1; got {num_shadows}.")
    if float(temperature) <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")
    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        raise TypeError(f"{type(model).__name__} does not expose `compute_lm_logits` for chunked SN-Bridge.")

    batch_size, seq_len = emitted_ids.shape
    if seq_len == 0:
        return (
            jnp.zeros((batch_size, 0), dtype=jnp.float32),
            jnp.zeros((batch_size, 0, m), dtype=jnp.int32),
            jnp.zeros((batch_size, 0, m), dtype=jnp.float32),
        )

    chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))
    lm_head_fn = (
        projection_model.make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if hasattr(projection_model, "make_lm_head_fn")
        else projection_model.compute_lm_logits
    )
    has_prepare = hasattr(projection_model, "prepare_lm_head_inputs")

    out_logps = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
    out_shadow_ids = jnp.zeros((batch_size, seq_len, m), dtype=jnp.int32)
    out_deltas = jnp.zeros((batch_size, seq_len, m), dtype=jnp.float32)

    num_full_chunks = seq_len // chunk_size
    tail = seq_len % chunk_size

    def _sample_chunk(
        start: int | Array,
        length: int,
        chunk_idx: int | Array,
        carry: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        cur_logps, cur_sids, cur_deltas = carry
        c_h = lax.dynamic_slice_in_dim(hidden_states, start, length, axis=1)
        c_ids = lax.dynamic_slice_in_dim(emitted_ids, start, length, axis=1)
        if has_prepare:
            c_h = projection_model.prepare_lm_head_inputs(c_h)
        c_logits = lm_head_fn(c_h)
        c_logps, _ = compute_token_logps_and_entropies_chunked(
            c_logits,
            c_ids,
            return_entropy=False,
            chunk_size=vocab_chunk_size,
        )
        c_sids, c_deltas = sample_shadow_tokens_and_deltas(
            c_logits,
            c_ids,
            rng_key=jax.random.fold_in(rng_key, chunk_idx),
            num_shadows=m,
            temperature=temperature,
        )
        return (
            lax.dynamic_update_slice(cur_logps, jax.lax.stop_gradient(c_logps.astype(jnp.float32)), (0, start)),
            lax.dynamic_update_slice(cur_sids, c_sids.astype(jnp.int32), (0, start, 0)),
            lax.dynamic_update_slice(cur_deltas, c_deltas.astype(jnp.float32), (0, start, 0)),
        )

    carry = (out_logps, out_shadow_ids, out_deltas)
    if num_full_chunks > 0:
        carry = lax.fori_loop(
            0,
            num_full_chunks,
            lambda i, c: _sample_chunk(i * chunk_size, chunk_size, i, c),
            carry,
        )
    if tail > 0:
        carry = _sample_chunk(num_full_chunks * chunk_size, tail, num_full_chunks, carry)
    return carry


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
    """Compute per-token SN-Bridge loss (and optional emitted log-probs) in rematerialized chunks.

    Projects only ``[batch, token_chunk_size, hidden_dim]`` through the LM head once per chunk,
    gathers the ``M + 1`` emitted+shadow logits for SN-Bridge, and optionally computes emitted-token
    log-probabilities from the same chunk logits when a reference-KL or behavior-contract term needs
    them — avoiding both a second LM-head pass and any ``[batch, seq_len, vocab_size]`` allocation.
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")
    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        raise TypeError(f"{type(model).__name__} does not expose `compute_lm_logits` for chunked SN-Bridge.")

    batch_size, seq_len = emitted_ids.shape
    if seq_len == 0:
        empty = jnp.zeros((batch_size, 0), dtype=jnp.float32)
        return empty, (empty if return_logps else None), {"alpha_0": empty, "eff_weight": empty}

    chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))
    lm_head_fn = (
        projection_model.make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if hasattr(projection_model, "make_lm_head_fn")
        else projection_model.compute_lm_logits
    )
    has_prepare = hasattr(projection_model, "prepare_lm_head_inputs")
    inv_temp = jnp.asarray(1.0 / float(temperature), dtype=jnp.float32) if float(temperature) != 1.0 else None

    all_token_ids = jnp.concatenate([emitted_ids[..., None], shadow_ids], axis=-1)
    adv_2d = jnp.broadcast_to(
        jnp.expand_dims(advantages, axis=-1) if advantages.ndim == 1 else advantages,
        (batch_size, seq_len),
    ).astype(jnp.float32)

    if return_logps:

        def _score_chunk_with_logps(
            chunk_hidden: Array,
            chunk_ids: Array,
            chunk_deltas: Array,
            chunk_adv: Array,
        ) -> tuple[Array, Array, Array, Array]:
            if has_prepare:
                chunk_hidden = projection_model.prepare_lm_head_inputs(chunk_hidden)
            chunk_logits = lm_head_fn(chunk_hidden)
            gathered = jnp.take_along_axis(chunk_logits, chunk_ids, axis=-1).astype(jnp.float32)
            if inv_temp is not None:
                gathered = gathered * inv_temp
            loss_tok, aux = compute_sn_bridge_per_token_loss(
                gathered_logits=gathered,
                shadow_logp_deltas=chunk_deltas,
                advantages=chunk_adv,
                gamma=gamma,
            )
            logps_tok, _ = compute_token_logps_and_entropies_chunked(
                chunk_logits,
                chunk_ids[..., 0],
                return_entropy=False,
                chunk_size=vocab_chunk_size,
            )
            return loss_tok, logps_tok.astype(jnp.float32), aux["alpha_0"], aux["eff_weight"]

        _score_chunk_with_logps = jax.checkpoint(_score_chunk_with_logps, prevent_cse=False)

        out_loss = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
        out_logps = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
        out_alpha0 = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
        out_eff_w = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)

        num_full_chunks = seq_len // chunk_size
        tail = seq_len % chunk_size

        def _write_chunk_with_logps(
            start: int | Array,
            length: int,
            carry: tuple[Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array]:
            cur_loss, cur_logps, cur_a0, cur_ew = carry
            c_h = lax.dynamic_slice_in_dim(hidden_states, start, length, axis=1)
            c_ids = lax.dynamic_slice_in_dim(all_token_ids, start, length, axis=1)
            c_del = lax.dynamic_slice_in_dim(shadow_logp_deltas, start, length, axis=1)
            c_adv = lax.dynamic_slice_in_dim(adv_2d, start, length, axis=1)
            l_tok, lp_tok, a0, ew = _score_chunk_with_logps(c_h, c_ids, c_del, c_adv)
            return (
                lax.dynamic_update_slice(cur_loss, l_tok.astype(jnp.float32), (0, start)),
                lax.dynamic_update_slice(cur_logps, lp_tok.astype(jnp.float32), (0, start)),
                lax.dynamic_update_slice(cur_a0, a0.astype(jnp.float32), (0, start)),
                lax.dynamic_update_slice(cur_ew, ew.astype(jnp.float32), (0, start)),
            )

        carry_lp = (out_loss, out_logps, out_alpha0, out_eff_w)
        if num_full_chunks > 0:
            carry_lp = lax.fori_loop(
                0,
                num_full_chunks,
                lambda i, c: _write_chunk_with_logps(i * chunk_size, chunk_size, c),
                carry_lp,
            )
        if tail > 0:
            carry_lp = _write_chunk_with_logps(num_full_chunks * chunk_size, tail, carry_lp)
        loss_arr, logps_arr, alpha0_arr, eff_w_arr = carry_lp
        return loss_arr, logps_arr, {"alpha_0": alpha0_arr, "eff_weight": eff_w_arr}

    def _score_chunk(
        chunk_hidden: Array,
        chunk_ids: Array,
        chunk_deltas: Array,
        chunk_adv: Array,
    ) -> tuple[Array, Array, Array]:
        if has_prepare:
            chunk_hidden = projection_model.prepare_lm_head_inputs(chunk_hidden)
        chunk_logits = lm_head_fn(chunk_hidden)
        gathered = jnp.take_along_axis(chunk_logits, chunk_ids, axis=-1).astype(jnp.float32)
        if inv_temp is not None:
            gathered = gathered * inv_temp
        loss_tok, aux = compute_sn_bridge_per_token_loss(
            gathered_logits=gathered,
            shadow_logp_deltas=chunk_deltas,
            advantages=chunk_adv,
            gamma=gamma,
        )
        return loss_tok, aux["alpha_0"], aux["eff_weight"]

    _score_chunk = jax.checkpoint(_score_chunk, prevent_cse=False)

    out_loss = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
    out_alpha0 = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)
    out_eff_w = jnp.zeros((batch_size, seq_len), dtype=jnp.float32)

    num_full_chunks = seq_len // chunk_size
    tail = seq_len % chunk_size

    def _write_chunk(
        start: int | Array,
        length: int,
        carry: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        cur_loss, cur_a0, cur_ew = carry
        c_h = lax.dynamic_slice_in_dim(hidden_states, start, length, axis=1)
        c_ids = lax.dynamic_slice_in_dim(all_token_ids, start, length, axis=1)
        c_del = lax.dynamic_slice_in_dim(shadow_logp_deltas, start, length, axis=1)
        c_adv = lax.dynamic_slice_in_dim(adv_2d, start, length, axis=1)
        l_tok, a0, ew = _score_chunk(c_h, c_ids, c_del, c_adv)
        return (
            lax.dynamic_update_slice(cur_loss, l_tok.astype(jnp.float32), (0, start)),
            lax.dynamic_update_slice(cur_a0, a0.astype(jnp.float32), (0, start)),
            lax.dynamic_update_slice(cur_ew, ew.astype(jnp.float32), (0, start)),
        )

    carry = (out_loss, out_alpha0, out_eff_w)
    if num_full_chunks > 0:
        carry = lax.fori_loop(
            0,
            num_full_chunks,
            lambda i, c: _write_chunk(i * chunk_size, chunk_size, c),
            carry,
        )
    if tail > 0:
        carry = _write_chunk(num_full_chunks * chunk_size, tail, carry)
    loss_arr, alpha0_arr, eff_w_arr = carry
    return loss_arr, None, {"alpha_0": alpha0_arr, "eff_weight": eff_w_arr}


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
    """Compute per-token SN-Bridge loss from hidden states in rematerialized sequence chunks.

    Projects only ``[batch, token_chunk_size, hidden_dim]`` through the LM head at a time,
    gathers the ``M + 1`` emitted+shadow logits per token, and discards chunk logits without
    ever computing a full-vocabulary softmax or holding ``[batch, seq_len, vocab_size]``.
    """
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
