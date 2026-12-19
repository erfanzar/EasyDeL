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

"""Internal functions for PPO and VAPO training."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._policy_gradient_base import (
    extract_last_hidden_state,
    run_scoring_forward,
    score_completion_logps_and_entropies,
)
from .._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO
from ..training_utils import (
    make_assertions_and_get_sizes,
    minibatch_call,
    update_metrics,
    update_state_respectfully,
)

VALUE_HEAD_MODULE_NAME = "value_head"


def _masked_mean(x: jax.Array, mask: jax.Array) -> jax.Array:
    """Compute the mean of ``x`` over masked elements (returning 0 on empty mask)."""
    return jnp.sum(x * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def _token_normalizer(
    local_mask: jax.Array,
    global_count: jax.Array | None,
    *,
    token_level_loss: bool,
    gradient_accumulation_steps: int,
) -> jax.Array:
    """Return local or global (accumulation-adjusted) float32 token denominator."""
    if token_level_loss and global_count is not None:
        return jnp.maximum(jnp.asarray(global_count, dtype=jnp.float32), 1.0) / max(int(gradient_accumulation_steps), 1)
    return jnp.maximum(jnp.sum(local_mask.astype(jnp.float32)), 1.0)


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    mask: jax.Array,
    *,
    gamma: float,
    lam: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Generalised Advantage Estimation over right-padded completions."""
    rewards, values, mask = rewards.astype(jnp.float32), values.astype(jnp.float32), mask.astype(jnp.float32)
    batch_size = rewards.shape[0]
    gamma = float(gamma)
    trace_decay: float | jax.Array = (
        gamma * float(lam)
        if isinstance(lam, int | float)
        else gamma * jnp.broadcast_to(jnp.asarray(lam, dtype=jnp.float32), (batch_size,))
    )
    zeros = jnp.zeros((batch_size, 1), dtype=jnp.float32)
    values_next = jnp.concatenate([values[:, 1:], zeros], axis=1)
    mask_next = jnp.concatenate([mask[:, 1:], zeros], axis=1)

    def scan_fn(adv_next, inputs):
        r_t, v_t, v_next_t, m_t, m_next_t = inputs
        adv_t = (r_t + gamma * v_next_t * m_next_t - v_t + trace_decay * adv_next * m_next_t) * m_t
        return adv_t, adv_t

    inputs = (rewards[:, ::-1].T, values[:, ::-1].T, values_next[:, ::-1].T, mask[:, ::-1].T, mask_next[:, ::-1].T)
    _, adv_rev = jax.lax.scan(scan_fn, jnp.zeros((batch_size,), dtype=jnp.float32), inputs)
    advantages = adv_rev.T[:, ::-1]
    return advantages, advantages + values


def length_adaptive_gae_lambda(lengths: jax.Array, *, alpha: float) -> jax.Array:
    """VAPO length-adaptive policy lambda ``clip(1 - 1 / (alpha * l), 0, 1)``."""
    if alpha <= 0:
        raise ValueError(f"`alpha` must be positive, got {alpha}.")
    lengths = jnp.asarray(lengths, dtype=jnp.float32)
    scheduled = 1.0 - 1.0 / (float(alpha) * jnp.maximum(lengths, 1.0))
    return jnp.where(lengths > 0, jnp.clip(scheduled, 0.0, 1.0), 0.0)


def clipped_policy_loss(
    new_logps: jax.Array,
    old_logps: jax.Array,
    advantages: jax.Array,
    *,
    cliprange: float,
    cliprange_high: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-token PPO clipped surrogate with optional decoupled upper clip."""
    upper = cliprange if cliprange_high is None else cliprange_high
    ratio = jnp.exp(jnp.clip((new_logps - old_logps).astype(jnp.float32), _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO))
    low, high = 1.0 - cliprange, 1.0 + upper
    use_clipped = ((advantages > 0.0) & (ratio > high)) | ((advantages < 0.0) & (ratio < low))
    unclipped = -advantages * jnp.where(~use_clipped, ratio, 1.0)
    clipped_branch = -advantages * jnp.where(advantages > 0.0, high, low)
    return jnp.where(use_clipped, clipped_branch, unclipped), ratio, use_clipped.astype(jnp.float32)


def compute_per_token_logps(logits: jax.Array, input_ids: jax.Array, prompt_length: int) -> jax.Array:
    """Slice and gather per-token log-probabilities for completion positions."""
    log_probs = jax.nn.log_softmax(logits[:, prompt_length:, :], axis=-1)
    target_ids = input_ids[:, prompt_length:]
    return jnp.squeeze(jnp.take_along_axis(log_probs, jnp.expand_dims(target_ids, axis=-1), axis=-1), axis=-1)


def get_per_token_logps_values_entropies(
    model,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    prompt_length: int,
    logprob_vocab_chunk_size: int | None = None,
    detach_value_hidden: bool | jax.Array = False,
):
    """Compute per-token log-probabilities, value-head predictions, and entropies for PPO."""
    outputs, targets, lmhead_chunksize = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length, allow_headless=True, need_hidden_states=True
    )
    hidden_states = extract_last_hidden_state(outputs, context="value head outputs")
    token_log_probs, entropies, _ = score_completion_logps_and_entropies(
        model,
        outputs,
        lmhead_chunksize,
        targets,
        start_idx=prompt_length - 1,
        vocab_chunk_size=logprob_vocab_chunk_size,
        return_entropy=True,
        context="PPO scoring",
    )
    value_hidden = (
        jnp.where(detach_value_hidden, jax.lax.stop_gradient(hidden_states), hidden_states)
        if detach_value_hidden is not False
        else hidden_states
    )
    values = model.value_head(value_hidden).squeeze(-1)[:, prompt_length - 1 : -1]
    return token_log_probs, values, entropies


def _is_value_head_path(path: tuple[tp.Any, ...]) -> bool:
    return VALUE_HEAD_MODULE_NAME in jax.tree_util.keystr(path)


def freeze_policy_during_value_pretrain(
    old_state: EasyDeLState,
    new_state: EasyDeLState,
    in_value_pretrain: jax.Array,
) -> EasyDeLState:
    """Keep non-value-head parameters and their optimizer moments frozen while ``in_value_pretrain``."""
    graphstate = jax.tree_util.tree_map_with_path(
        lambda path, old, new: new if _is_value_head_path(path) else jnp.where(in_value_pretrain, old, new),
        old_state.graphstate,
        new_state.graphstate,
    )
    policy_paths = {
        tuple(path)
        for path, _ in jax.tree_util.tree_leaves_with_path(old_state.graphstate)
        if not _is_value_head_path(path)
    }

    def select_opt(path, old, new):
        p = tuple(path)
        if not any(p[len(p) - n :] in policy_paths for n in range(1, len(p) + 1)):
            return new
        return jnp.where(in_value_pretrain, old, new)

    opt_state = new_state.opt_state
    if opt_state is not None and old_state.opt_state is not None:
        opt_state = jax.tree_util.tree_map_with_path(select_opt, old_state.opt_state, opt_state)
    return new_state.replace(graphstate=graphstate, opt_state=opt_state)


def ppo_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    prompt_length: int,
    cliprange: float,
    vf_coef: float,
    cliprange_value: float,
    entropy_coef: float,
    logprob_vocab_chunk_size: int | None,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    cliprange_high: float | None = None,
    token_level_loss: bool = False,
    positive_nll_coef: float = 0.0,
    value_pretrain_steps: int = 0,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one PPO/VAPO training or evaluation step."""
    normalizer_ga = int(gradient_accumulation_steps) if is_training else 1
    scope_root = "easydel/trainer/ppo/" + ("train_step" if is_training else "eval_step")
    effective_ga = max(int(gradient_accumulation_steps), 1) if is_training else 1
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=effective_ga, batch_partition_spec=partition_spec
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)

    def loss_fn(tree, minibatch):
        with jax.named_scope(scope_root + "/loss_fn"):
            if is_training and straight_through_emulator is not None:
                tree = straight_through_emulator(tree)
            module = state.merge(tree)

            completion_mask = minibatch["completion_mask"].astype(jnp.float32)
            mask_bool = completion_mask > 0.0
            old_logps = jax.lax.stop_gradient(minibatch["old_logps"].astype(jnp.float32))
            old_values = jax.lax.stop_gradient(jnp.where(mask_bool, minibatch["old_values"].astype(jnp.float32), 0.0))
            advantages = jax.lax.stop_gradient(jnp.where(mask_bool, minibatch["advantages"].astype(jnp.float32), 0.0))
            returns = jax.lax.stop_gradient(jnp.where(mask_bool, minibatch["returns"].astype(jnp.float32), 0.0))
            in_value_pretrain = jnp.asarray(state.step) < value_pretrain_steps if value_pretrain_steps > 0 else None

            new_logps, new_values, entropies = get_per_token_logps_values_entropies(
                module,
                minibatch["input_ids"],
                minibatch["attention_mask"],
                prompt_length,
                logprob_vocab_chunk_size,
                detach_value_hidden=False if in_value_pretrain is None else in_value_pretrain,
            )

            safe_new_logps = jnp.where(mask_bool, new_logps.astype(jnp.float32), 0.0)
            safe_old_logps = jnp.where(mask_bool, old_logps, 0.0)
            safe_log_ratio = safe_new_logps - safe_old_logps
            per_token_pg, ratio, pg_clipped = clipped_policy_loss(
                safe_new_logps, safe_old_logps, advantages, cliprange=cliprange, cliprange_high=cliprange_high
            )
            pg_denom = _token_normalizer(
                completion_mask,
                minibatch.get("num_items_in_batch"),
                token_level_loss=token_level_loss,
                gradient_accumulation_steps=normalizer_ga,
            )
            pg_loss = jnp.sum(jnp.where(mask_bool, per_token_pg, 0.0)) / pg_denom

            safe_new_vals = jnp.where(mask_bool, new_values.astype(jnp.float32), 0.0)
            vals_clipped = old_values + jnp.clip(safe_new_vals - old_values, -cliprange_value, cliprange_value)
            vf_losses1, vf_losses2 = jnp.square(safe_new_vals - returns), jnp.square(vals_clipped - returns)
            vf_loss = 0.5 * _masked_mean(jnp.maximum(vf_losses1, vf_losses2), completion_mask)

            entropy = _masked_mean(jnp.where(mask_bool, entropies.astype(jnp.float32), 0.0), completion_mask)
            loss = pg_loss + vf_coef * vf_loss - entropy_coef * entropy
            positive_nll = jnp.zeros((), dtype=jnp.float32)
            if positive_nll_coef > 0.0:
                pos_toks = completion_mask * minibatch["positive_mask"].astype(jnp.float32)[:, None]
                nll_denom = _token_normalizer(
                    pos_toks,
                    minibatch.get("num_positive_tokens"),
                    token_level_loss=token_level_loss,
                    gradient_accumulation_steps=normalizer_ga,
                )
                positive_nll = -jnp.sum(safe_new_logps * pos_toks) / nll_denom
                loss = loss + positive_nll_coef * positive_nll
            if in_value_pretrain is not None:
                loss = jnp.where(in_value_pretrain, vf_coef * vf_loss, loss)

            other_metrics: dict[str, jax.Array] = {
                "policy_loss": pg_loss,
                "value_loss": vf_loss,
                "mean_entropy": entropy,
                "approx_kl": 0.5 * _masked_mean(jnp.square(safe_log_ratio), completion_mask),
                "pg_clipfrac": _masked_mean(pg_clipped, completion_mask),
                "vf_clipfrac": _masked_mean((vf_losses2 > vf_losses1).astype(jnp.float32), completion_mask),
                "ratio_mean": _masked_mean(jnp.where(mask_bool, ratio, 0.0), completion_mask),
                "advantages_mean": _masked_mean(advantages, completion_mask),
                "returns_mean": _masked_mean(returns, completion_mask),
            }
            if positive_nll_coef > 0.0:
                other_metrics["positive_nll"] = positive_nll
            if in_value_pretrain is not None:
                other_metrics["value_pretrain_active"] = in_value_pretrain.astype(jnp.float32)
            return loss, LossMetrics(loss=loss, accuracy=1, other_metrics=other_metrics)

    if is_training:
        gradients, metrics = minibatch_call(
            state=state,
            batch=batch,
            minibatch_size=minibatch_size,
            grad_fn=jax.value_and_grad(loss_fn, has_aux=True),
        )
        pre_update_state = state
        state = update_state_respectfully(
            state=state,
            gradients=gradients,
            loss_config=loss_config,
            metrics=update_metrics(
                metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients
            ),
        )
        if value_pretrain_steps > 0:
            state = freeze_policy_during_value_pretrain(
                pre_update_state, state, jnp.asarray(pre_update_state.step) < value_pretrain_steps
            )
        return state, metrics

    _, metrics = loss_fn(state.graphstate, batch)
    return metrics
