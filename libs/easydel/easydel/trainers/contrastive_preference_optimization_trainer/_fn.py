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
"""Contrastive Preference Optimization (CPO / SimPO / AlphaPO) forward, loss, and step functions."""

from __future__ import annotations

import sys
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_module import EasyDeLBaseModule
from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _preference_base as _pb
from .._preference_base import make_scheduled_preference_loss, run_pair_preference_forward, run_spmd_preference_step
from .._shared import concatenated_inputs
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

LOSS_TYPES = tp.Literal["sigmoid", "hinge", "ipo", "simpo"]
cpo_loss = _pb.compute_cpo_loss
_policy_nll_loss = _pb.policy_nll_loss


def concatenated_forward(
    model: EasyDeLBaseModule,
    batch: dict[str, tp.Any],
    *,
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    aux_loss_enabled: bool = False,
    vocab_shard_stage: int | None = None,
    loss_type: LOSS_TYPES = "sigmoid",
    logprob_vocab_chunk_size: int | None = None,
) -> dict[str, jax.Array]:
    """Run the policy on concatenated chosen/rejected sequences for CPO/SimPO."""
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
        variant="cpo",
    )


def _cpo_scalar_loss(
    model_outputs: dict[str, jax.Array],
    call_batch: dict[str, jax.Array],
    *,
    beta: float,
    label_smoothing: float,
    loss_type: LOSS_TYPES,
    cpo_alpha: float,
    simpo_gamma: float,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    losses, chosen_r, rejected_r = cpo_loss(
        model_outputs["chosen_logps"],
        model_outputs["rejected_logps"],
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
        simpo_gamma=simpo_gamma,
        alpha=alpha,
    )
    nll = _policy_nll_loss(model_outputs["chosen_logps_raw"], model_outputs["chosen_lengths"]) * nll_weight(call_batch)
    loss = losses.mean() + cpo_alpha * nll
    if (aux_loss := model_outputs.get("aux_loss")) is not None:
        loss = loss + aux_loss
    return loss, chosen_r, rejected_r, nll


def _cpo_loss_and_metrics(
    model_outputs: dict[str, jax.Array],
    call_batch: dict[str, jax.Array],
    *,
    beta: float,
    label_smoothing: float,
    loss_type: LOSS_TYPES,
    cpo_alpha: float,
    simpo_gamma: float,
    alpha: float,
    stop_grad_rewards: bool,
) -> tuple[jax.Array, LossMetrics]:
    loss, chosen_r, rejected_r, nll = _cpo_scalar_loss(
        model_outputs,
        call_batch,
        beta=beta,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
        cpo_alpha=cpo_alpha,
        simpo_gamma=simpo_gamma,
        alpha=alpha,
    )
    if stop_grad_rewards:
        chosen_r, rejected_r = jax.lax.stop_gradient(chosen_r), jax.lax.stop_gradient(rejected_r)
    return loss, LossMetrics(
        loss=loss,
        chosen_rewards=chosen_r,
        rejected_rewards=rejected_r,
        other_metrics={
            "policy_nll_loss": nll,
            "reward_margin": jnp.mean(chosen_r - rejected_r),
            "reward_accuracy": jnp.mean((chosen_r > rejected_r).astype(jnp.float32)),
            "mean_chosen_logits": model_outputs["mean_chosen_logits"],
            "mean_rejected_logits": model_outputs["mean_rejected_logits"],
        },
    )


def training_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    learning_rate_fn: tp.Callable[[jax.Array], jax.Array] | None,
    concatenated_forward_fn: tp.Callable[..., dict[str, jax.Array]],
    beta: float,
    label_smoothing: float,
    loss_type: LOSS_TYPES,
    cpo_alpha: float,
    simpo_gamma: float,
    alpha: float,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one CPO training step (forward, loss, backward, optimizer update)."""
    scope_root = "easydel/trainer/cpo/train_step"
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, batch_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=gradient_accumulation_steps, batch_partition_spec=partition_spec
        )
        batch = with_sharding_constraint(batch, batch_spec, mesh=state.model.mesh, ignore_mpmd=True)
    if gradient_accumulation_steps > 1 and cpo_alpha != 0:
        batch = with_nll_weights(batch, concatenated_forward_fn)

    def calculate_loss(tree: spx.State, call_batch: dict[str, jax.Array]):
        if straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        return _cpo_loss_and_metrics(
            concatenated_forward_fn(state.merge(tree=tree), call_batch),
            call_batch,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            cpo_alpha=cpo_alpha,
            simpo_gamma=simpo_gamma,
            alpha=alpha,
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
            partition_spec=batch_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            scope_root=scope_root,
            batch_already_prepared=True,
            minibatch_size=minibatch_size,
        ),
    )


def _prepare_cpo_scheduled_batch(call):
    return (
        call.batch
        if call.get("cpo_alpha", 0) == 0
        else with_nll_weights(call.batch, call.get("concatenated_forward_fn"))
    )


def _cpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=("beta", "label_smoothing", "loss_type", "cpo_alpha", "simpo_gamma", "alpha", "partition_spec"),
        object_fields=("concatenated_forward_fn", "straight_through_emulator"),
    )


def _make_cpo_scheduled_loss(call):
    """Build scalar CPO loss closure for the SpectraX scheduled VJP."""
    forward_fn = call.get("concatenated_forward_fn")
    kw = dict(
        beta=call.get("beta"),
        label_smoothing=call.get("label_smoothing"),
        loss_type=call.get("loss_type"),
        cpo_alpha=call.get("cpo_alpha"),
        simpo_gamma=call.get("simpo_gamma"),
        alpha=call.get("alpha"),
    )
    partition_spec = call.get("partition_spec")

    def _compute(module, call_batch, terminal_rank):
        return _cpo_scalar_loss(forward_fn(module, call_batch, vocab_shard_stage=terminal_rank), call_batch, **kw)[0]

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/cpo/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=training_step,
    adapter=ScheduledLossAdapter(
        name="cpo",
        make_loss=_make_cpo_scheduled_loss,
        prepare_batch=_prepare_cpo_scheduled_batch,
        make_cache_key=_cpo_scheduled_loss_cache_key,
    ),
)


def evaluation_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    concatenated_forward_fn: tp.Callable[..., dict[str, jax.Array]],
    beta: float,
    label_smoothing: float,
    loss_type: LOSS_TYPES,
    cpo_alpha: float,
    simpo_gamma: float,
    alpha: float,
    partition_spec: PartitionSpec | None = None,
) -> LossMetrics:
    """Run one CPO evaluation step (forward only)."""

    def calculate_loss(tree: spx.State, call_batch: dict[str, jax.Array]):
        return _cpo_loss_and_metrics(
            concatenated_forward_fn(state.merge(tree=tree), call_batch),
            call_batch,
            beta=beta,
            label_smoothing=label_smoothing,
            loss_type=loss_type,
            cpo_alpha=cpo_alpha,
            simpo_gamma=simpo_gamma,
            alpha=alpha,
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
            scope_root="easydel/trainer/cpo/eval_step",
        ),
    )


_ = (bind_scheduled_module, constrain_scheduled_batch, _scheduled_terminal_stage_rank)
__all__ = [
    "LOSS_TYPES",
    "_cpo_scheduled_loss_cache_key",
    "_make_cpo_scheduled_loss",
    "_policy_nll_loss",
    "_prepare_cpo_scheduled_batch",
    "concatenated_forward",
    "concatenated_inputs",
    "cpo_loss",
    "evaluation_step",
    "training_step",
]
