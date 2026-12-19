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
"""Odds Ratio Preference Optimization (ORPO) forward, loss, and SPMD/MPMD step functions."""

from __future__ import annotations

import collections.abc
import sys
import typing as tp

import jax
import spectrax as spx
from jax.sharding import PartitionSpec
from jaxtyping import Array
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _preference_base as _pb
from .._preference_base import make_scheduled_preference_loss, run_spmd_preference_step
from .._shared.preference_forward_helpers import nll_weight, with_nll_weights
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
)

_as_numeric_array = _pb.as_numeric_array
_log1mexp = _pb.orpo_log1mexp
_require_scoreable_labels = _pb.require_scoreable_labels
concatenated_forward = _pb.run_packed_orpo_forward
concatenated_inputs = _pb.orpo_concatenated_inputs
get_batch_logps = _pb.orpo_get_batch_logps
get_batch_mean_logit_summaries = _pb.orpo_get_batch_mean_logit_summaries
odds_ratio_loss = _pb.compute_odds_ratio_loss


def orpo_step(
    state: EasyDeLState,
    batch: dict,
    concatenated_forward: tp.Callable,
    beta: float = 0.1,
    learning_rate_fn: tp.Callable | None = None,
    mode: tp.Literal["train", "eval"] = "train",
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Execute one ORPO training or evaluation step."""
    is_train = mode == "train"
    scope_root = "easydel/trainer/orpo/" + ("train_step" if is_train else "eval_step")
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            batch_partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps if is_train else 1,
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)

    if gradient_accumulation_steps > 1 and is_train:
        batch = with_nll_weights(batch, concatenated_forward, packed_labels=True)

    def calculate_loss(tree: spx.State, call_batch: dict):
        with jax.named_scope(scope_root + "/loss_fn"):
            if is_train and straight_through_emulator is not None:
                tree = straight_through_emulator(tree)
            chosen_lp, rejected_lp, chosen_lg, rejected_lg, nll, acc = concatenated_forward(
                state.merge_to_state(tree), call_batch
            )
            losses, chosen_r, rejected_r, log_odds_ratio, log_odds_chosen = odds_ratio_loss(beta, chosen_lp, rejected_lp)
            nll = nll * nll_weight(call_batch)
            loss = nll - losses.mean()
            metrics = {
                "rewards/chosen": chosen_r.mean(),
                "rewards/rejected": rejected_r.mean(),
                "rewards/accuracies": (chosen_r > rejected_r).astype("float32").mean(),
                "rewards/margins": (chosen_r - rejected_r).mean(),
                "logps/rejected": rejected_lp.mean(),
                "logps/chosen": chosen_lp.mean(),
                "logits/rejected": rejected_lg.mean(),
                "logits/chosen": chosen_lg.mean(),
                "nll_loss": nll.mean(),
                "nll_accuracy": acc.mean(),
                "log_odds_ratio": log_odds_ratio,
                "log_odds_chosen": log_odds_chosen,
            }
            return loss, LossMetrics(loss=loss, other_metrics=metrics)

    return run_spmd_preference_step(
        state,
        batch,
        loss_fn=calculate_loss,
        is_train=is_train,
        learning_rate_fn=learning_rate_fn,
        loss_config=loss_config,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        scope_root=scope_root,
        batch_already_prepared=True,
        minibatch_size=minibatch_size,
    )


def orpo_training_step(
    state: EasyDeLState,
    batch: dict,
    concatenated_forward: tp.Callable,
    beta: float = 0.1,
    learning_rate_fn: tp.Callable | None = None,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Execute one ORPO training step (thin wrapper around :func:`orpo_step`)."""
    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        orpo_step(
            state=state,
            batch=batch,
            concatenated_forward=concatenated_forward,
            beta=beta,
            learning_rate_fn=learning_rate_fn,
            mode="train",
            loss_config=loss_config,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            straight_through_emulator=straight_through_emulator,
        ),
    )


def _prepare_orpo_scheduled_batch(call):
    return with_nll_weights(call.batch, call.get("concatenated_forward"), packed_labels=True)


def _orpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=("beta", "partition_spec"),
        object_fields=("concatenated_forward", "straight_through_emulator"),
    )


def _make_orpo_scheduled_loss(call):
    """Build scalar ORPO loss closure for the SpectraX scheduled VJP."""
    forward_fn, beta, partition_spec = call.get("concatenated_forward"), call.get("beta"), call.get("partition_spec")

    def _compute(module, call_batch, terminal_rank):
        chosen_lp, rejected_lp, _, _, nll, _ = forward_fn(module, call_batch, vocab_shard_stage=terminal_rank)
        losses, *_ = odds_ratio_loss(beta, chosen_lp, rejected_lp)
        return nll * nll_weight(call_batch) - losses.mean()

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/orpo/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=orpo_training_step,
    adapter=ScheduledLossAdapter(
        name="orpo",
        make_loss=_make_orpo_scheduled_loss,
        prepare_batch=_prepare_orpo_scheduled_batch,
        make_cache_key=_orpo_scheduled_loss_cache_key,
    ),
)

_ = (collections.abc, Array, bind_scheduled_module, constrain_scheduled_batch, _scheduled_terminal_stage_rank)
__all__ = [
    "_as_numeric_array",
    "_log1mexp",
    "_make_orpo_scheduled_loss",
    "_orpo_scheduled_loss_cache_key",
    "_prepare_orpo_scheduled_batch",
    "_require_scoreable_labels",
    "concatenated_forward",
    "concatenated_inputs",
    "get_batch_logps",
    "get_batch_mean_logit_summaries",
    "odds_ratio_loss",
    "orpo_step",
    "orpo_training_step",
]
