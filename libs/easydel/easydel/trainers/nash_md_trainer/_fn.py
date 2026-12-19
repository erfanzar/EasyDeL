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
"""Nash Mirror Descent (Nash-MD) loss and SPMD/MPMD step implementations."""

from __future__ import annotations

import sys
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._preference_base import (
    compute_nash_md_loss_from_logps,
    compute_prompt_completion_logps,
    make_scheduled_preference_loss,
    run_spmd_preference_step,
)
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    constrain_scheduled_batch,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
)


def _compute_policy_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    completion_ids: jax.Array,
    completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> jax.Array:
    """Compute per-token policy log probabilities for completion tokens."""
    return compute_prompt_completion_logps(
        module,
        prompt_ids,
        prompt_mask,
        completion_ids,
        completion_mask,
        logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )


def nash_md_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    beta: float,
    logprob_vocab_chunk_size: int | None,
    loss_config: LossConfig | None,
    learning_rate_fn,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    is_train: bool,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one Nash-MD training or evaluation step."""
    scope_root = "easydel/trainer/nash_md/" + ("train_step" if is_train else "eval_step")
    beta_arr = jnp.asarray(beta, dtype=jnp.float32)

    def loss_fn(tree: spx.State, minibatch: dict[str, jax.Array]):
        if is_train and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        policy_token_logps = _compute_policy_logps(
            state.merge(tree=tree),
            minibatch["prompt_ids"],
            minibatch["prompt_mask"],
            minibatch["completion_ids"],
            minibatch["completion_mask"],
            logprob_vocab_chunk_size,
        )
        step_beta = minibatch["beta"][0].astype(jnp.float32) if "beta" in minibatch else beta_arr
        loss, diagnostics = compute_nash_md_loss_from_logps(
            policy_token_logps,
            minibatch["ref_token_logps"],
            minibatch["completion_mask"],
            minibatch["probabilities"],
            step_beta,
            return_diagnostics=True,
        )
        return loss, LossMetrics(loss=loss, other_metrics=diagnostics)

    return run_spmd_preference_step(
        state,
        batch,
        loss_fn=loss_fn,
        is_train=is_train,
        learning_rate_fn=learning_rate_fn,
        loss_config=loss_config,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        scope_root=scope_root,
    )


def _nash_md_beta_cache_token(call) -> tp.Hashable:
    if isinstance(call.batch, tp.Mapping) and "beta" in call.batch:
        return "batch_leaf"
    beta_val = call.get("beta")
    if isinstance(beta_val, (int, float)):
        return float(beta_val)
    try:
        return float(jax.device_get(beta_val))
    except Exception:
        return id(beta_val)


def _nash_md_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    """Build cache key for Nash-MD scheduled-loss compilation."""
    base_key = scheduled_loss_cache_key(
        call,
        value_fields=("logprob_vocab_chunk_size", "partition_spec"),
        object_fields=("straight_through_emulator",),
    )
    return (*base_key, _nash_md_beta_cache_token(call))


def _make_nash_md_scheduled_loss(call):
    """Build scalar Nash-MD loss closure for the SpectraX scheduled VJP."""
    beta_fallback = jnp.asarray(call.get("beta"), dtype=jnp.float32)
    logprob_vocab_chunk_size = call.get("logprob_vocab_chunk_size")
    partition_spec = call.get("partition_spec")

    def _compute(module, batch, _terminal_rank):
        policy_token_logps = _compute_policy_logps(
            module,
            batch["prompt_ids"],
            batch["prompt_mask"],
            batch["completion_ids"],
            batch["completion_mask"],
            logprob_vocab_chunk_size,
            vocab_shard_stage=_terminal_rank,
        )
        step_beta = batch["beta"][0].astype(jnp.float32) if "beta" in batch else beta_fallback
        return compute_nash_md_loss_from_logps(
            policy_token_logps,
            jax.lax.stop_gradient(batch["ref_token_logps"]),
            batch["completion_mask"],
            batch["probabilities"],
            step_beta,
            return_diagnostics=False,
        )

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/nash_md/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=nash_md_step,
    adapter=ScheduledLossAdapter(
        name="nash_md",
        make_loss=_make_nash_md_scheduled_loss,
        make_cache_key=_nash_md_scheduled_loss_cache_key,
    ),
)

_ = (bind_scheduled_module, constrain_scheduled_batch, _scheduled_terminal_stage_rank)
__all__ = [
    "_compute_policy_logps",
    "_make_nash_md_scheduled_loss",
    "_nash_md_beta_cache_token",
    "_nash_md_scheduled_loss_cache_key",
    "nash_md_step",
]
