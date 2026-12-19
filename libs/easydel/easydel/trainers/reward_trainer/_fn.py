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
"""Internal computational functions for Reward Model training."""

import collections.abc
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._shared.reward_scores import reward_scores as _reward_scores_from_logits
from .._step_engine import StepEngine, StepObjective
from ..training_utils import scheduled_loss_cache_key


def _align_sequence_pair(
    chosen: jax.Array,
    rejected: jax.Array,
    pad_value: int,
) -> tuple[jax.Array, jax.Array]:
    """Right-pad the shorter branch so chosen and rejected share sequence length."""
    chosen_len, rejected_len = chosen.shape[-1], rejected.shape[-1]
    if chosen_len == rejected_len:
        return chosen, rejected
    max_len = max(chosen_len, rejected_len)
    if chosen_len < max_len:
        chosen = jax.numpy.pad(
            chosen, [(0, 0)] * (chosen.ndim - 1) + [(0, max_len - chosen_len)], constant_values=pad_value
        )
    if rejected_len < max_len:
        rejected = jax.numpy.pad(
            rejected, [(0, 0)] * (rejected.ndim - 1) + [(0, max_len - rejected_len)], constant_values=pad_value
        )
    return chosen, rejected


def _reward_pair_loss(
    rewards_chosen: jax.Array,
    rewards_rejected: jax.Array,
    margin: jax.Array | None,
    center_rewards_coefficient: float | None,
) -> jax.Array:
    """Compute Bradley-Terry reward loss with optional margin shift and centering penalty."""
    reward_margin = rewards_chosen - rewards_rejected
    if margin is not None:
        margin_arr = jax.numpy.asarray(margin, dtype=reward_margin.dtype)
        if margin_arr.ndim > 0:
            margin_arr = margin_arr.reshape(-1)
        reward_margin = reward_margin - margin_arr
    loss = -jax.numpy.mean(jax.nn.log_sigmoid(reward_margin))
    if center_rewards_coefficient is not None:
        loss += center_rewards_coefficient * jax.numpy.mean((rewards_chosen + rewards_rejected) ** 2)
    return loss


def _compute_reward_objective(
    module,
    minibatch: collections.abc.Mapping[str, jax.Array],
    *,
    is_training: bool,
    extra_ctx: tp.Any,
    center_rewards_coefficient: float | None,
) -> tuple[jax.Array, LossMetrics]:
    del extra_ctx
    scope = f"easydel/trainer/reward/{'train_step' if is_training else 'eval_step'}/loss_fn"
    with jax.named_scope(f"{scope}/forward_chosen"):
        rewards_chosen = _reward_scores_from_logits(
            module(input_ids=minibatch["input_ids_chosen"], attention_mask=minibatch["attention_mask_chosen"]).logits
        )
    with jax.named_scope(f"{scope}/forward_rejected"):
        rewards_rejected = _reward_scores_from_logits(
            module(input_ids=minibatch["input_ids_rejected"], attention_mask=minibatch["attention_mask_rejected"]).logits
        )
    with jax.named_scope(f"{scope}/bt_loss"):
        loss = _reward_pair_loss(rewards_chosen, rewards_rejected, minibatch.get("margin"), center_rewards_coefficient)
    return loss, LossMetrics(loss=loss, chosen_rewards=rewards_chosen, rejected_rewards=rewards_rejected)


_REWARD_OBJECTIVE = StepObjective(name="reward", compute_loss=_compute_reward_objective, sharding_mode="constraint")


def training_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    center_rewards_coefficient: float | None = None,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one reward-model training step (Bradley-Terry loss + optimizer update)."""
    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        StepEngine.run_step(
            _REWARD_OBJECTIVE,
            state,
            batch,
            is_training=True,
            loss_config=loss_config,
            learning_rate_fn=learning_rate_fn,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            straight_through_emulator=straight_through_emulator,
            objective_kwargs={"center_rewards_coefficient": center_rewards_coefficient},
        ),
    )


def _reward_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build the cache key for a scheduled reward-loss specialization."""
    return scheduled_loss_cache_key(
        call,
        value_fields=("partition_spec", "center_rewards_coefficient"),
        object_fields=("straight_through_emulator",),
    )


def _make_reward_scheduled_loss(call):
    """Build a scalar reward-model loss closure for the scheduled-loss adapter."""
    center_rewards_coefficient = call.get("center_rewards_coefficient")

    def _compute(module, call_batch):
        with jax.named_scope("easydel/trainer/reward/scheduled_loss/concat_inputs"):
            pad_token_id = getattr(getattr(module, "config", None), "pad_token_id", None)
            pad_value = 0 if pad_token_id is None else int(pad_token_id)
            chosen_ids, rejected_ids = _align_sequence_pair(
                call_batch["input_ids_chosen"], call_batch["input_ids_rejected"], pad_value=pad_value
            )
            chosen_mask, rejected_mask = _align_sequence_pair(
                call_batch["attention_mask_chosen"], call_batch["attention_mask_rejected"], pad_value=0
            )
            input_ids = jax.numpy.concatenate([chosen_ids, rejected_ids], axis=0)
            attention_mask = jax.numpy.concatenate([chosen_mask, rejected_mask], axis=0)
        with jax.named_scope("easydel/trainer/reward/scheduled_loss/forward"):
            rewards = _reward_scores_from_logits(module(input_ids=input_ids, attention_mask=attention_mask).logits)
            rewards_chosen, rewards_rejected = jax.numpy.split(rewards, 2, axis=0)
        with jax.named_scope("easydel/trainer/reward/scheduled_loss/bt_loss"):
            return _reward_pair_loss(
                rewards_chosen, rewards_rejected, call_batch.get("margin"), center_rewards_coefficient
            )

    return StepEngine.build_scheduled_loss(call, name="reward", compute_fn=_compute)


StepEngine.register_scheduled_adapter(
    training_step,
    name="reward",
    make_loss=_make_reward_scheduled_loss,
    make_cache_key=_reward_scheduled_loss_cache_key,
)


def evaluation_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    center_rewards_coefficient: float | None = None,
) -> LossMetrics:
    """Run one reward-model evaluation step (forward + Bradley-Terry loss only)."""
    return tp.cast(
        LossMetrics,
        StepEngine.run_step(
            _REWARD_OBJECTIVE,
            state,
            batch,
            is_training=False,
            loss_config=loss_config,
            partition_spec=partition_spec,
            objective_kwargs={"center_rewards_coefficient": center_rewards_coefficient},
        ),
    )
