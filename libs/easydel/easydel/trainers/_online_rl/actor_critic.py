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

"""Compiled actor/critic steps and shared full-sequence scoring helpers."""

from __future__ import annotations

import collections.abc
import copy
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
import spectrax as spx
from eformer.optimizers import OptimizerFactory, SchedulerConfig
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.etils import EasyDeLSchedulers
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._policy_gradient_base import (
    extract_last_hidden_state,
    run_scoring_forward,
    score_completion_logps_and_entropies,
)
from .._shared.policy_losses import _MAX_SAFE_LOG_RATIO, _MIN_SAFE_LOG_RATIO, clipped_ppo_policy_loss, sao_policy_loss
from ..training_utils import (
    ScheduledLossAdapter,
    make_assertions_and_get_sizes,
    make_scheduled_state_shell,
    minibatch_call,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    sync_module_schedule_config,
    update_metrics,
    update_state_respectfully,
)
from .math import global_token_mean

if tp.TYPE_CHECKING:
    from .config import OnlineActorCriticConfig


def build_critic_trainable_selector(mode: str) -> spx.Selector:
    """Build the default structural selector for a separately trained critic."""
    parameters = spx.select().variables("parameters")
    if mode == "all":
        return parameters
    if mode == "full_except_attention":
        return parameters.where_variable(lambda _v, path: "attention" not in path.lower() and "attn" not in path.lower())
    raise ValueError(f"Unsupported critic trainable mode: {mode!r}.")


def build_critic_optimizer(
    arguments: OnlineActorCriticConfig, steps: int | None
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Create the critic optimizer and scheduler without mutating actor arguments."""
    kw = copy.deepcopy(arguments.optimizer_kwargs)
    kw["steps"] = max(int(steps or kw["steps"] or 2**63 - 1), int(arguments.critic_warmup_steps) + 1)
    kw["learning_rate"] = float(arguments.critic_learning_rate)
    kw["learning_rate_end"] = arguments.critic_learning_rate_end
    kw["warmup_steps"] = int(arguments.critic_warmup_steps)
    if arguments.critic_optimizer is not None:
        kw["optimizer"] = arguments.critic_optimizer
    if arguments.critic_scheduler is not None:
        kw["scheduler"] = arguments.critic_scheduler

    sched_type = kw.pop("scheduler", None)
    if sched_type in ("none", EasyDeLSchedulers.NONE):
        sched_type = None
    scheduler_config = SchedulerConfig(
        scheduler_type=sched_type,
        steps=kw.pop("steps"),
        learning_rate=kw.pop("learning_rate"),
        learning_rate_end=kw.pop("learning_rate_end"),
        warmup_steps=kw.pop("warmup_steps"),
        exponent=kw.pop("exponent", 1),
    )
    kw.pop("gradient_accumulation_steps", None)
    return OptimizerFactory.create(
        optimizer_type=kw.pop("optimizer"),
        scheduler_config=scheduler_config,
        clip_grad=kw.pop("clip_grad"),
        weight_decay=kw.pop("weight_decay"),
        custom_scheduler=None,
        **kw,
    )


def score_actor_tokens(
    model,
    input_ids: jax.Array,
    attention_mask: jax.Array,
    *,
    logprob_vocab_chunk_size: int | None,
    return_entropy: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Score every causal target position ``input_ids[:, 1:]`` in a full trajectory row."""
    outputs, targets, lmhead_chunksize = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length=1, allow_headless=True, need_hidden_states=False
    )
    logps, entropies, _ = score_completion_logps_and_entropies(
        model,
        outputs,
        lmhead_chunksize,
        targets,
        start_idx=0,
        vocab_chunk_size=logprob_vocab_chunk_size,
        return_entropy=return_entropy,
        context="online-RL scoring",
    )
    return logps, entropies


def score_critic_values(model, input_ids: jax.Array, attention_mask: jax.Array) -> jax.Array:
    """Predict critic values aligned with every causal target position ``input_ids[:, 1:]``."""
    outputs, _, _ = run_scoring_forward(
        model, input_ids, attention_mask, prompt_length=1, allow_headless=True, need_hidden_states=True
    )
    hidden_states = extract_last_hidden_state(outputs, context="critic model")
    value_head = getattr(model, "value_head", None)
    if value_head is None:
        raise ValueError("Critic model must expose a `value_head`.")
    return value_head(hidden_states[:, :-1, :]).squeeze(-1).astype(jnp.float32)


def _token_normalizer(
    minibatch: collections.abc.Mapping[str, jax.Array],
    local_count: jax.Array,
    gradient_accumulation_steps: int,
    use_global_normalizer: bool,
) -> jax.Array:
    """Return an accumulation-correct token denominator."""
    global_count = minibatch.get("num_items_in_batch") if use_global_normalizer else None
    if global_count is None:
        return jnp.maximum(local_count, 1.0)
    return jnp.maximum(global_count.astype(jnp.float32), 1.0) / max(int(gradient_accumulation_steps), 1)


def _run_online_rl_step(
    *,
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    scope_root: str,
    loss_fn: tp.Callable,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    is_training: bool,
    loss_config: LossConfig | None,
    learning_rate_fn: optax.Schedule | None,
    action_tokens_key: str,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Shared train/eval step driver for online actor and critic updates."""
    effective_ga = max(int(gradient_accumulation_steps), 1) if is_training else 1
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=effective_ga, batch_partition_spec=partition_spec
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)
    if not is_training:
        _, metrics = loss_fn(state.graphstate, batch, effective_ga)
        return metrics
    gradients, metrics = minibatch_call(
        state=state,
        batch=batch,
        minibatch_size=minibatch_size,
        grad_fn=jax.value_and_grad(lambda t, mb: loss_fn(t, mb, effective_ga), has_aux=True),
    )
    if metrics.other_metrics is not None and metrics.weight_sum is not None:
        metrics = metrics.replace(other_metrics={**metrics.other_metrics, action_tokens_key: metrics.weight_sum})
    state = update_state_respectfully(
        state=state,
        gradients=gradients,
        loss_config=loss_config,
        metrics=update_metrics(metrics=metrics, learning_rate_fn=learning_rate_fn, step=state.step, gradients=gradients),
    )
    return state, metrics


def actor_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    algorithm: tp.Literal["sao", "ppo"],
    dis_epsilon_low: float,
    dis_epsilon_high: float,
    cliprange: float,
    entropy_coef: float,
    logprob_vocab_chunk_size: int | None,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    use_global_normalizer: bool = True,
    is_training: bool = True,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one policy-only SAO or clipped-PPO actor update."""

    def loss_fn(tree, minibatch, effective_ga):
        if is_training and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        module = state.merge(tree)
        action_mask = minibatch["action_mask"].astype(jnp.float32)
        mask_bool = action_mask > 0.0
        behavior_logps = jax.lax.stop_gradient(minibatch["behavior_logps"].astype(jnp.float32))
        advantages = jax.lax.stop_gradient(minibatch["advantages"].astype(jnp.float32))
        current_logps, entropies = score_actor_tokens(
            module,
            minibatch["input_ids"],
            minibatch["attention_mask"],
            logprob_vocab_chunk_size=logprob_vocab_chunk_size,
            return_entropy=entropy_coef > 0,
        )
        safe_log_ratio = jnp.where(mask_bool, (current_logps - behavior_logps).astype(jnp.float32), 0.0)
        ratio = jnp.where(mask_bool, jnp.exp(jnp.clip(safe_log_ratio, _MIN_SAFE_LOG_RATIO, _MAX_SAFE_LOG_RATIO)), 0.0)
        local_count = jnp.sum(action_mask)
        normalizer = _token_normalizer(minibatch, local_count, effective_ga, use_global_normalizer)
        if algorithm == "sao":
            policy_loss, keep = sao_policy_loss(
                current_logps,
                behavior_logps,
                advantages,
                action_mask,
                epsilon_low=dis_epsilon_low,
                epsilon_high=dis_epsilon_high,
                normalizer=normalizer,
                return_keep_mask=True,
            )
            clip_fraction = global_token_mean(1.0 - keep, action_mask)
        elif algorithm == "ppo":
            policy_loss, clip_fraction = clipped_ppo_policy_loss(
                current_logps,
                behavior_logps,
                advantages,
                action_mask,
                cliprange=cliprange,
                normalizer=normalizer,
                return_clip_fraction=True,
            )
            keep = action_mask
        else:
            raise ValueError(f"Unknown online actor algorithm: {algorithm!r}.")

        entropy = (
            jnp.asarray(0.0, dtype=jnp.float32)
            if entropies is None
            else jnp.sum(jnp.where(mask_bool, entropies.astype(jnp.float32), 0.0)) / normalizer
        )
        loss = policy_loss - entropy_coef * entropy
        return loss, LossMetrics(
            loss=loss,
            accuracy=jnp.asarray(1.0, dtype=jnp.float32),
            weight_sum=local_count,
            other_metrics={
                "actor/policy_loss": policy_loss,
                "actor/entropy": entropy,
                "actor/approx_kl": 0.5 * global_token_mean(jnp.square(safe_log_ratio), action_mask),
                "actor/clip_fraction": clip_fraction,
                "actor/ratio_mean": global_token_mean(ratio, action_mask),
                "actor/advantage_mean": global_token_mean(jnp.where(mask_bool, advantages, 0.0), action_mask),
                "actor/action_tokens": local_count,
                "actor/dis_keep_fraction": global_token_mean(keep, action_mask),
            },
        )

    return _run_online_rl_step(
        state=state,
        batch=batch,
        scope_root=f"easydel/trainer/{algorithm}/actor/" + ("train_step" if is_training else "eval_step"),
        loss_fn=loss_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        is_training=is_training,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        action_tokens_key="actor/action_tokens",
    )


def critic_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    cliprange_value: float,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    use_global_normalizer: bool = True,
    is_training: bool = True,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one independently optimized critic regression update."""

    def loss_fn(tree, minibatch, effective_ga):
        module = state.merge(tree)
        action_mask = minibatch["action_mask"].astype(jnp.float32)
        mask_bool = action_mask > 0.0
        old_values = jax.lax.stop_gradient(jnp.where(mask_bool, minibatch["old_values"].astype(jnp.float32), 0.0))
        returns = jax.lax.stop_gradient(jnp.where(mask_bool, minibatch["critic_returns"].astype(jnp.float32), 0.0))
        values = jnp.where(
            mask_bool, score_critic_values(module, minibatch["input_ids"], minibatch["attention_mask"]), 0.0
        )
        clipped_values = old_values + jnp.clip(values - old_values, -cliprange_value, cliprange_value)
        losses, clipped_losses = jnp.square(values - returns), jnp.square(clipped_values - returns)
        local_count = jnp.sum(action_mask)
        normalizer = _token_normalizer(minibatch, local_count, effective_ga, use_global_normalizer)
        value_loss = jnp.sum(0.5 * jnp.maximum(losses, clipped_losses) * action_mask) / normalizer
        return_mean = global_token_mean(returns, action_mask)
        return_var = global_token_mean(jnp.square(returns - return_mean), action_mask)
        residual_var = global_token_mean(jnp.square(returns - values), action_mask)
        return value_loss, LossMetrics(
            loss=value_loss,
            accuracy=jnp.asarray(1.0, dtype=jnp.float32),
            weight_sum=local_count,
            other_metrics={
                "critic/value_loss": value_loss,
                "critic/value_mean": global_token_mean(values, action_mask),
                "critic/return_mean": return_mean,
                "critic/explained_variance": 1.0 - residual_var / jnp.maximum(return_var, 1e-8),
                "critic/clip_fraction": global_token_mean((clipped_losses > losses).astype(jnp.float32), action_mask),
                "critic/action_tokens": local_count,
            },
        )

    return _run_online_rl_step(
        state=state,
        batch=batch,
        scope_root="easydel/trainer/online_rl/critic/" + ("train_step" if is_training else "eval_step"),
        loss_fn=loss_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        is_training=is_training,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        action_tokens_key="critic/action_tokens",
    )


_SCHEDULED_GLOBAL_TOKEN_SCALE_KEY = "__easydel_online_rl_global_token_scale__"


def _prepare_online_rl_scheduled_batch(call) -> dict[str, tp.Any]:
    batch = dict(call.batch)
    batch.pop(_SCHEDULED_GLOBAL_TOKEN_SCALE_KEY, None)
    if call.get("use_global_normalizer", True) and batch.get("num_items_in_batch") is not None:
        local_total = jnp.sum(batch["action_mask"].astype(jnp.float32))
        batch[_SCHEDULED_GLOBAL_TOKEN_SCALE_KEY] = local_total / jnp.maximum(
            jnp.asarray(batch["num_items_in_batch"], dtype=jnp.float32), 1.0
        )
    return batch


def _make_online_rl_scheduled_weight(call):
    if not call.get("use_global_normalizer", True):
        return None
    return lambda _tree, batch: jnp.sum(batch["action_mask"].astype(jnp.float32))


def _build_online_rl_scheduled_loss(call, eval_fn: tp.Callable, *, ste: tp.Callable | None = None):
    use_global = call.get("use_global_normalizer")
    schedule = getattr(call, "schedule", None)
    if schedule is not None:
        sync_module_schedule_config(call.state.model, schedule)
    state_shell = make_scheduled_state_shell(call)

    def scheduled_loss(tree, batch):
        if ste is not None:
            tree = ste(tree)
        scale = batch.get(_SCHEDULED_GLOBAL_TOKEN_SCALE_KEY)
        eval_batch = {k: v for k, v in batch.items() if k != _SCHEDULED_GLOBAL_TOKEN_SCALE_KEY}
        loss = tp.cast(LossMetrics, eval_fn(state_shell.replace(graphstate=tree), eval_batch)).loss
        return loss * scale if (use_global and scale is not None) else loss

    return scheduled_loss


def _actor_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=(
            "algorithm",
            "dis_epsilon_low",
            "dis_epsilon_high",
            "cliprange",
            "entropy_coef",
            "logprob_vocab_chunk_size",
            "partition_spec",
            "use_global_normalizer",
        ),
        object_fields=("loss_config", "learning_rate_fn", "straight_through_emulator"),
    )


def _make_actor_scheduled_loss(call):
    args = tuple(
        call.get(k)
        for k in (
            "algorithm",
            "dis_epsilon_low",
            "dis_epsilon_high",
            "cliprange",
            "entropy_coef",
            "logprob_vocab_chunk_size",
        )
    )
    kw = {k: call.get(k) for k in ("loss_config", "learning_rate_fn", "partition_spec")}
    return _build_online_rl_scheduled_loss(
        call,
        lambda st, b: actor_step(
            st,
            b,
            *args,
            **kw,
            gradient_accumulation_steps=1,
            use_global_normalizer=False,
            is_training=False,
            straight_through_emulator=None,
        ),
        ste=call.get("straight_through_emulator"),
    )


def _critic_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=("cliprange_value", "partition_spec", "use_global_normalizer"),
        object_fields=("loss_config", "learning_rate_fn"),
    )


def _make_critic_scheduled_loss(call):
    cliprange_value = call.get("cliprange_value")
    kw = {k: call.get(k) for k in ("loss_config", "learning_rate_fn", "partition_spec")}
    return _build_online_rl_scheduled_loss(
        call,
        lambda st, b: critic_step(
            st, b, cliprange_value, **kw, gradient_accumulation_steps=1, use_global_normalizer=False, is_training=False
        ),
    )


register_scheduled_loss_adapter(
    step_fn=actor_step,
    adapter=ScheduledLossAdapter(
        name="online_rl_actor",
        make_loss=_make_actor_scheduled_loss,
        make_cache_key=_actor_scheduled_loss_cache_key,
        prepare_batch=_prepare_online_rl_scheduled_batch,
        make_microbatch_weight=_make_online_rl_scheduled_weight,
    ),
)
register_scheduled_loss_adapter(
    step_fn=critic_step,
    adapter=ScheduledLossAdapter(
        name="online_rl_critic",
        make_loss=_make_critic_scheduled_loss,
        make_cache_key=_critic_scheduled_loss_cache_key,
        prepare_batch=_prepare_online_rl_scheduled_batch,
        make_microbatch_weight=_make_online_rl_scheduled_weight,
    ),
)


def recover_rewards_from_gae(
    advantages: jax.Array, values: jax.Array, mask: jax.Array, *, gamma: float, gae_lambda: float
) -> jax.Array:
    """Invert contiguous GAE to recover the original per-token rewards."""
    advantages, values, mask = advantages.astype(jnp.float32), values.astype(jnp.float32), mask.astype(jnp.float32)
    z = jnp.zeros_like(advantages[:, :1])
    next_adv, next_val, next_mask = (
        jnp.concatenate([advantages[:, 1:], z], axis=1),
        jnp.concatenate([values[:, 1:], z], axis=1),
        jnp.concatenate([mask[:, 1:], z], axis=1),
    )
    delta = advantages - float(gamma) * float(gae_lambda) * next_adv * next_mask
    return (delta + values - float(gamma) * next_val * next_mask) * mask


__all__ = (
    "actor_step",
    "build_critic_optimizer",
    "build_critic_trainable_selector",
    "critic_step",
    "recover_rewards_from_gae",
    "score_actor_tokens",
    "score_critic_values",
)
