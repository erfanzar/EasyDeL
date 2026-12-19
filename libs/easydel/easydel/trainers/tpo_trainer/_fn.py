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
"""Triple Preference Optimization (TPO) forward, loss, and SPMD/MPMD step functions."""

from __future__ import annotations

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
from .._preference_base import (
    compute_tpo_losses,
    make_scheduled_preference_loss,
    run_pair_preference_forward,
    run_spmd_preference_step,
)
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

_require_gold = _pb.require_tpo_gold
_tpo_concatenated_inputs = _pb.tpo_concatenated_inputs


def tpo_concatenated_forward(
    model: tp.Any,
    batch: dict[str, Array],
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: str = "keep_start",
    aux_loss_enabled: bool = False,
    loss_type: str = "sigmoid",
    tpo_alpha: float = 1.0,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> dict[str, Array]:
    """Run a TPO chosen/rejected/(gold reference) forward pass."""
    return run_pair_preference_forward(
        model,
        batch,
        is_encoder_decoder=is_encoder_decoder,
        label_pad_token_id=label_pad_token_id,
        padding_value=padding_value,
        max_length=max_length,
        truncation_mode=truncation_mode,
        aux_loss_enabled=aux_loss_enabled,
        loss_type=loss_type,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        variant="tpo",
        tpo_alpha=tpo_alpha,
    )


def _tpo_loss_and_metrics(
    model_output: dict[str, Array],
    call_batch: dict[str, Array],
    *,
    beta: float,
    label_smoothing: float,
    loss_type: str,
    tpo_alpha: float,
    tpo_l_gamma: float,
    stop_grad_rewards: bool,
) -> tuple[Array, LossMetrics]:
    losses = compute_tpo_losses(
        model_output["chosen_logps"],
        model_output["rejected_logps"],
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
        tpo_l_gamma=tpo_l_gamma,
    )
    if tpo_alpha != 0:
        losses = losses + float(tpo_alpha) * model_output["reference_nll"] * nll_weight(call_batch)
    if (aux_loss := model_output.get("aux_loss")) is not None:
        losses = losses + aux_loss
    c_lp = jax.lax.stop_gradient(model_output["chosen_logps"]) if stop_grad_rewards else model_output["chosen_logps"]
    r_lp = jax.lax.stop_gradient(model_output["rejected_logps"]) if stop_grad_rewards else model_output["rejected_logps"]
    metrics = LossMetrics(loss=losses.mean(), chosen_rewards=beta * c_lp, rejected_rewards=beta * r_lp)
    return metrics.loss, metrics


def tpo_training_step(
    state: EasyDeLState,
    batch: dict[str, Array],
    learning_rate_fn: tp.Callable,
    concatenated_forward: tp.Callable,
    beta: float = 0.01,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
    tpo_alpha: float = 1.0,
    tpo_l_gamma: float = 0.5,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one TPO optimization step over a triple-preference batch."""
    _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
        batch=batch, gradient_accumulation_steps=gradient_accumulation_steps, batch_partition_spec=partition_spec
    )
    batch = with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True)
    if gradient_accumulation_steps > 1 and tpo_alpha != 0:
        _require_gold(batch)
        batch = with_nll_weights(batch, concatenated_forward, branch="reference", default_truncation_mode="keep_start")

    def calculate_loss(tree: spx.State, call_batch: dict[str, Array]) -> tuple[Array, LossMetrics]:
        if straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        return _tpo_loss_and_metrics(
            concatenated_forward(state.merge(tree=tree), call_batch),
            call_batch,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            tpo_alpha=tpo_alpha,
            tpo_l_gamma=tpo_l_gamma,
            stop_grad_rewards=True,
        )

    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=calculate_loss,
            is_train=True,
            learning_rate_fn=learning_rate_fn,
            loss_config=loss_config,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            scope_root="easydel/trainer/tpo/train_step",
            batch_already_prepared=True,
            minibatch_size=minibatch_size,
        ),
    )


def _prepare_tpo_scheduled_batch(call):
    if call.get("tpo_alpha", 1.0) == 0:
        return call.batch
    _require_gold(call.batch)
    return with_nll_weights(
        call.batch, call.get("concatenated_forward"), branch="reference", default_truncation_mode="keep_start"
    )


def _tpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=("beta", "label_smoothing", "loss_type", "tpo_alpha", "tpo_l_gamma", "partition_spec"),
        object_fields=("concatenated_forward", "straight_through_emulator"),
    )


def _make_tpo_scheduled_loss(call):
    """Build scalar TPO loss closure for the SpectraX scheduled VJP."""
    forward_fn = call.get("concatenated_forward")
    kw = dict(
        beta=call.get("beta", 0.01),
        label_smoothing=call.get("label_smoothing", 0.0),
        loss_type=call.get("loss_type", "sigmoid"),
        tpo_alpha=call.get("tpo_alpha", 1.0),
        tpo_l_gamma=call.get("tpo_l_gamma", 0.5),
        stop_grad_rewards=True,
    )
    partition_spec = call.get("partition_spec")

    def _compute(module, call_batch, terminal_rank):
        return _tpo_loss_and_metrics(forward_fn(module, call_batch, vocab_shard_stage=terminal_rank), call_batch, **kw)[
            0
        ]

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/tpo/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=tpo_training_step,
    adapter=ScheduledLossAdapter(
        name="tpo",
        make_loss=_make_tpo_scheduled_loss,
        prepare_batch=_prepare_tpo_scheduled_batch,
        make_cache_key=_tpo_scheduled_loss_cache_key,
    ),
)


def tpo_evaluation_step(
    state: EasyDeLState,
    batch: dict[str, Array],
    concatenated_forward: tp.Callable,
    beta: float = 0.01,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
    tpo_alpha: float = 1.0,
    tpo_l_gamma: float = 0.5,
    partition_spec: PartitionSpec | None = None,
) -> LossMetrics:
    """Run one TPO evaluation step (forward only)."""

    def calculate_loss(tree: spx.State, call_batch: dict[str, Array]):
        return _tpo_loss_and_metrics(
            concatenated_forward(state.merge(tree=tree), call_batch),
            call_batch,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            tpo_alpha=tpo_alpha,
            tpo_l_gamma=tpo_l_gamma,
            stop_grad_rewards=False,
        )

    return tp.cast(
        LossMetrics,
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=calculate_loss,
            is_train=False,
            partition_spec=partition_spec,
            scope_root="easydel/trainer/tpo/eval_step",
        ),
    )


_ = (bind_scheduled_module, constrain_scheduled_batch, _scheduled_terminal_stage_rank)
__all__ = [
    "_make_tpo_scheduled_loss",
    "_prepare_tpo_scheduled_batch",
    "_require_gold",
    "_tpo_concatenated_inputs",
    "_tpo_scheduled_loss_cache_key",
    "compute_tpo_losses",
    "tpo_concatenated_forward",
    "tpo_evaluation_step",
    "tpo_training_step",
]
