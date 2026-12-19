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
"""Memory-efficient chunked log-probability and entropy utilities for trainers.

Provides vocabulary-chunked streaming log-softmax/entropy and sequence-chunked
LM-head projection helpers wrapped with ``jax.checkpoint`` and ``jax.lax.fori_loop``
so trainers score sequences without materializing ``[batch, seq_len, vocab_size]``.
"""

from __future__ import annotations

import typing as tp

import jax
from jax import lax
from jax import numpy as jnp
from jaxtyping import Array


def _run_chunked_loop(
    total: int,
    chunk_size: int,
    init_carry: tp.Any,
    step_fn: tp.Callable[[int, int, tp.Any], tp.Any],
    *,
    checkpoint_step: bool = False,
) -> tp.Any:
    """Iterate ``step_fn(start, size, carry)`` across full chunks plus any tail."""
    if checkpoint_step:
        step_fn = jax.checkpoint(step_fn, prevent_cse=False, static_argnums=(1,))
    num_full_chunks = total // chunk_size
    tail = total - num_full_chunks * chunk_size
    carry = init_carry
    if num_full_chunks > 0:
        carry = lax.fori_loop(
            0,
            num_full_chunks,
            lambda i, acc: step_fn(i * chunk_size, chunk_size, acc),
            carry,
        )
    if tail:
        carry = step_fn(num_full_chunks * chunk_size, tail, carry)
    return carry


def _make_lm_head_projector(model: tp.Any, vocab_shard_stage: int | None) -> tp.Callable[[Array], Array]:
    """Build a trace-safe, checkpointed LM-head projection callable for ``model``."""
    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        raise TypeError(f"{type(model).__name__} does not expose `compute_lm_logits` for headless scoring.")

    # Resolve once before entering fori_loop/checkpoint so remat-wrapped modules remain trace-safe.
    lm_head_fn = (
        projection_model.make_lm_head_fn(vocab_shard_stage=vocab_shard_stage)
        if hasattr(projection_model, "make_lm_head_fn")
        else projection_model.compute_lm_logits
    )
    has_prepare = hasattr(projection_model, "prepare_lm_head_inputs")

    def _project_chunk(chunk_hidden_states: Array) -> Array:
        if has_prepare:
            chunk_hidden_states = projection_model.prepare_lm_head_inputs(chunk_hidden_states)
        return lm_head_fn(chunk_hidden_states)

    return jax.checkpoint(_project_chunk, prevent_cse=False)


def resolve_lmhead_projection_module(model: tp.Any) -> tp.Any | None:
    """Return ``model`` or ``model.model`` exposing ``compute_lm_logits``, else ``None``."""
    if hasattr(model, "compute_lm_logits"):
        return model
    if hasattr(model, "model") and hasattr(model.model, "compute_lm_logits"):
        return model.model
    return None


def resolve_lmhead_chunksize(model: tp.Any) -> int | None:
    """Return the configured positive ``config.lmhead_chunksize`` when headless scoring is supported."""
    projection_model = resolve_lmhead_projection_module(model)
    if projection_model is None:
        return None
    chunk_size = getattr(getattr(model, "config", None), "lmhead_chunksize", None)
    if chunk_size is None and projection_model is not model:
        chunk_size = getattr(getattr(projection_model, "config", None), "lmhead_chunksize", None)
    if chunk_size is None:
        return None
    chunk_size = int(chunk_size)
    return chunk_size if chunk_size > 0 else None


def compute_token_logps_and_entropies_chunked(
    logits: Array,
    targets: Array,
    *,
    return_entropy: bool,
    chunk_size: int | None,
) -> tuple[Array, Array | None]:
    """Compute per-token log-probabilities and optional entropies via vocab-chunked streaming passes.

    Args:
        logits: Raw logits of shape ``[..., vocab_size]``.
        targets: Target token indices of shape ``[...]``.
        return_entropy: Whether to also compute per-position Shannon entropy.
        chunk_size: Vocabulary chunk size; ``None``, ``<= 0``, or ``>= vocab_size`` uses dense log-softmax.

    Returns:
        Tuple ``(token_log_probs, entropies)`` in float32 (``entropies`` is ``None`` if disabled).
    """
    vocab_size = logits.shape[-1]
    if chunk_size is None or chunk_size <= 0 or chunk_size >= vocab_size:
        log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        token_log_probs = jnp.squeeze(
            jnp.take_along_axis(log_probs, targets[..., None], axis=-1).astype(jnp.float32),
            axis=-1,
        )
        if not return_entropy:
            return token_log_probs, None
        probs = jnp.exp(log_probs)
        return token_log_probs, -jnp.sum(probs * jnp.where(probs > 0, log_probs, 0.0), axis=-1)

    chunk_size = int(chunk_size)

    def _max_step(start: int, size: int, running_max: Array) -> Array:
        chunk = lax.dynamic_slice_in_dim(logits, start, size, axis=-1).astype(jnp.float32)
        return jnp.maximum(running_max, jnp.max(chunk, axis=-1))

    logit_max = _run_chunked_loop(
        vocab_size,
        chunk_size,
        jnp.full(logits.shape[:-1], -jnp.inf, dtype=jnp.float32),
        _max_step,
        checkpoint_step=True,
    )

    def _sum_step(start: int, size: int, running_sum: Array) -> Array:
        chunk = lax.dynamic_slice_in_dim(logits, start, size, axis=-1).astype(jnp.float32)
        return running_sum + jnp.sum(jnp.exp(chunk - logit_max[..., None]), axis=-1)

    exp_sum = _run_chunked_loop(vocab_size, chunk_size, jnp.zeros_like(logit_max), _sum_step, checkpoint_step=True)

    log_exp_sum = jnp.log(exp_sum)
    log_z = log_exp_sum + logit_max
    target_logits = jnp.take_along_axis(logits, targets[..., None], axis=-1).astype(jnp.float32)
    token_log_probs = jnp.squeeze(target_logits, axis=-1) - log_z

    if not return_entropy:
        return token_log_probs, None

    def _entropy_step(start: int, size: int, running_entropy: Array) -> Array:
        chunk = lax.dynamic_slice_in_dim(logits, start, size, axis=-1).astype(jnp.float32)
        log_p = (chunk - logit_max[..., None]) - log_exp_sum[..., None]
        probs = jnp.exp(log_p)
        return running_entropy - jnp.sum(probs * jnp.where(probs > 0, log_p, 0.0), axis=-1)

    entropies = _run_chunked_loop(vocab_size, chunk_size, jnp.zeros_like(log_z), _entropy_step, checkpoint_step=True)
    return token_log_probs, entropies


def sum_logits_vocab_chunked(
    logits: Array,
    *,
    chunk_size: int | None,
) -> Array:
    """Sum logits along the vocabulary axis in float32 without materializing a full float32 copy."""
    vocab_size = logits.shape[-1]
    if chunk_size is None or chunk_size <= 0 or chunk_size >= vocab_size:
        return jnp.sum(logits, axis=-1, dtype=jnp.float32)

    def _sum_chunk(start: int, size: int, running_sum: Array) -> Array:
        chunk = lax.dynamic_slice_in_dim(logits, start, size, axis=-1)
        return running_sum + jnp.sum(chunk, axis=-1, dtype=jnp.float32)

    return _run_chunked_loop(
        vocab_size,
        int(chunk_size),
        jnp.zeros(logits.shape[:-1], dtype=jnp.float32),
        _sum_chunk,
        checkpoint_step=True,
    )


def compute_sequence_scores_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    labels: Array,
    loss_mask: Array,
    *,
    token_chunk_size: int,
    vocab_chunk_size: int | None,
    return_correct_counts: bool = False,
    vocab_shard_stage: int | None = None,
) -> tuple[Array, Array, Array] | tuple[Array, Array, Array, Array]:
    """Project hidden states chunk-by-chunk and accumulate masked per-sequence scores.

    Args:
        model: Model exposing ``compute_lm_logits`` (directly or via ``.model``).
        hidden_states: Backbone hidden states ``[batch, seq_len, hidden_dim]``.
        labels: Target token ids ``[batch, seq_len]``.
        loss_mask: Boolean or 0/1 mask ``[batch, seq_len]``.
        token_chunk_size: Sequence-axis projection chunk size.
        vocab_chunk_size: Inner vocabulary chunk size.
        return_correct_counts: When True, include per-sequence argmax match counts as 4th element.
        vocab_shard_stage: Optional MPMD shard stage hint for ``make_lm_head_fn``.

    Returns:
        3-tuple ``(logp_sums, logit_sums, token_counts)`` or 4-tuple adding ``correct_counts``.
    """
    project_chunk = _make_lm_head_projector(model, vocab_shard_stage)
    batch_size, seq_len = labels.shape
    token_chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))

    def _chunk_contributions(chunk_hidden_states: Array, chunk_labels: Array, chunk_loss_mask: Array):
        chunk_logits = project_chunk(chunk_hidden_states)
        chunk_logps, _ = compute_token_logps_and_entropies_chunked(
            chunk_logits,
            chunk_labels,
            return_entropy=False,
            chunk_size=vocab_chunk_size,
        )
        mask_bool = chunk_loss_mask.astype(bool)
        logit_sums = sum_logits_vocab_chunked(chunk_logits, chunk_size=vocab_chunk_size)
        values = (
            jnp.sum(jnp.where(mask_bool, chunk_logps, 0.0), axis=-1),
            jnp.sum(jnp.where(mask_bool, logit_sums, 0.0), axis=-1),
            jnp.sum(mask_bool.astype(jnp.float32), axis=-1),
        )
        if not return_correct_counts:
            return values
        preds = jnp.argmax(chunk_logits, axis=-1).astype(chunk_labels.dtype)
        correct = jnp.sum(jnp.where(mask_bool, (preds == chunk_labels).astype(jnp.float32), 0.0), axis=-1)
        return (*values, correct)

    _chunk_contributions = jax.checkpoint(_chunk_contributions, prevent_cse=False)

    num_acc = 4 if return_correct_counts else 3
    init_carry = tuple(jnp.zeros((batch_size,), dtype=jnp.float32) for _ in range(num_acc))

    def _accumulate_chunk(start: int, size: int, current):
        contribs = _chunk_contributions(
            lax.dynamic_slice_in_dim(hidden_states, start, size, axis=1),
            lax.dynamic_slice_in_dim(labels, start, size, axis=1),
            lax.dynamic_slice_in_dim(loss_mask, start, size, axis=1),
        )
        return tuple(acc + delta for acc, delta in zip(current, contribs, strict=True))

    return _run_chunked_loop(seq_len, token_chunk_size, init_carry, _accumulate_chunk)


def compute_per_token_logps_and_entropies_from_hidden_states(
    model: tp.Any,
    hidden_states: Array,
    targets: Array,
    *,
    token_chunk_size: int,
    vocab_chunk_size: int | None,
    return_entropy: bool,
    vocab_shard_stage: int | None = None,
    temperature: float = 1.0,
) -> tuple[Array, Array | None]:
    """Project hidden states chunk-by-chunk and return per-token log-probs and optional entropies.

    Args:
        model: Model exposing ``compute_lm_logits`` (directly or via ``.model``).
        hidden_states: Backbone hidden states ``[batch, seq_len, hidden_dim]``.
        targets: Target token ids ``[batch, seq_len]``.
        token_chunk_size: Sequence-axis projection chunk size.
        vocab_chunk_size: Inner vocabulary chunk size.
        return_entropy: Whether to also compute per-token Shannon entropies.
        vocab_shard_stage: Optional MPMD shard stage hint for ``make_lm_head_fn``.
        temperature: Positive temperature divisor applied to logits before log-softmax.

    Returns:
        Tuple ``(token_logps, entropies)`` of shape ``[batch, seq_len]`` (or ``None`` for entropies).
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"`temperature` must be strictly positive; got {temperature}.")

    project_chunk = _make_lm_head_projector(model, vocab_shard_stage)
    batch_size, seq_len = targets.shape
    if seq_len == 0:
        empty = jnp.zeros((batch_size, 0), dtype=jnp.float32)
        return empty, empty if return_entropy else None
    token_chunk_size = max(1, min(int(token_chunk_size), int(seq_len)))

    inv_temp = jnp.asarray(1.0 / float(temperature), dtype=jnp.float32) if float(temperature) != 1.0 else None

    def _chunk_contributions(chunk_hidden_states: Array, chunk_targets: Array) -> tuple[Array, Array | None]:
        chunk_logits = project_chunk(chunk_hidden_states)
        if inv_temp is not None:
            chunk_logits = chunk_logits.astype(jnp.float32) * inv_temp
        return compute_token_logps_and_entropies_chunked(
            chunk_logits,
            chunk_targets,
            return_entropy=return_entropy,
            chunk_size=vocab_chunk_size,
        )

    _chunk_contributions = jax.checkpoint(_chunk_contributions, prevent_cse=False)

    init_carry = (
        jnp.zeros((batch_size, seq_len), dtype=jnp.float32),
        jnp.zeros((batch_size, seq_len), dtype=jnp.float32),
    )

    def _accumulate_chunk(start: int, size: int, current: tuple[Array, Array]) -> tuple[Array, Array]:
        chunk_logps, chunk_entropies = _chunk_contributions(
            lax.dynamic_slice_in_dim(hidden_states, start, size, axis=1),
            lax.dynamic_slice_in_dim(targets, start, size, axis=1),
        )
        next_logps = lax.dynamic_update_slice(current[0], chunk_logps, (0, start))
        if not return_entropy:
            return next_logps, current[1]
        return next_logps, lax.dynamic_update_slice(current[1], chunk_entropies, (0, start))

    carry = _run_chunked_loop(seq_len, token_chunk_size, init_carry, _accumulate_chunk)
    return carry[0], carry[1] if return_entropy else None
