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
"""Exploratory Preference Optimization (XPO) loss and SPMD/MPMD step implementations."""

from __future__ import annotations

import functools
import sys
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _preference_base as _pb
from .._preference_base import (
    compute_pair_completion_logps,
    compute_prompt_completion_logps,
    compute_xpo_loss_from_logps,
    make_scheduled_preference_loss,
    run_spmd_preference_step,
)
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    cached_scheduled_auxiliary,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    sync_module_physical_stage_config,
)

_sum_logps = _pb.sum_masked_logps
_XPO_REFERENCE_PAIR_FN_CACHE: dict[int | None, tp.Callable[..., tp.Any]] = {}


def _compute_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    completion_ids: jax.Array,
    completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> jax.Array:
    """Compute per-token log probabilities for completion tokens."""
    return compute_prompt_completion_logps(
        module,
        prompt_ids,
        prompt_mask,
        completion_ids,
        completion_mask,
        logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
    )


def _compute_pair_logps(
    module: spx.Module,
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    policy_completion_ids: jax.Array,
    policy_completion_mask: jax.Array,
    ref_completion_ids: jax.Array,
    ref_completion_mask: jax.Array,
    logprob_vocab_chunk_size: int | None,
    vocab_shard_stage: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Score policy and reference completions in a single concatenated forward."""
    return compute_pair_completion_logps(
        module,
        prompt_ids,
        prompt_mask,
        policy_completion_ids,
        policy_completion_mask,
        ref_completion_ids,
        ref_completion_mask,
        logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        logps_fn=_compute_logps,
    )


def _xpo_pair_forward(module: spx.Module, batch: dict[str, tp.Any], logprob_vocab_chunk_size: int | None):
    return _compute_pair_logps(
        module,
        batch["prompt_ids"],
        batch["prompt_mask"],
        batch["policy_completion_ids"],
        batch["policy_completion_mask"],
        batch["ref_completion_ids"],
        batch["ref_completion_mask"],
        logprob_vocab_chunk_size,
    )


def _cached_xpo_reference_forward(
    mesh: spx.SpxMesh, *, logprob_vocab_chunk_size: int | None = None, microbatches: int = 1
) -> tp.Callable[..., tp.Any]:
    bound_fn = _XPO_REFERENCE_PAIR_FN_CACHE.get(logprob_vocab_chunk_size)
    if bound_fn is None:
        bound_fn = functools.partial(_xpo_pair_forward, logprob_vocab_chunk_size=logprob_vocab_chunk_size)
        _XPO_REFERENCE_PAIR_FN_CACHE[logprob_vocab_chunk_size] = bound_fn
    return cached_scheduled_auxiliary(bound_fn, mesh, microbatches=max(1, int(microbatches)), batch_argnums=1)


def _xpo_loss_from_logps(**kwargs) -> jax.Array:
    """Compute scalar XPO loss from per-token policy and reference log probabilities."""
    return tp.cast(jax.Array, compute_xpo_loss_from_logps(**kwargs, return_diagnostics=False))


def xpo_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState,
    logprob_vocab_chunk_size: int | None,
    loss_config: LossConfig | None,
    learning_rate_fn,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    is_train: bool,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one XPO training or evaluation step (DPO/IPO + exploration bonus)."""
    scope_root = "easydel/trainer/xpo/" + ("train_step" if is_train else "eval_step")
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=gradient_accumulation_steps if is_train else 1,
            batch_partition_spec=partition_spec,
        )
        batch = dict(with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True))

    with jax.named_scope(scope_root + "/reference_forward"):
        ref_module = reference_state.merge(reference_state.graphstate)
        batch["_ref_on_policy"] = jax.lax.stop_gradient(
            _compute_logps(
                ref_module,
                batch["prompt_ids"],
                batch["prompt_mask"],
                batch["policy_completion_ids"],
                batch["policy_completion_mask"],
                logprob_vocab_chunk_size,
            )
        )
        batch["_ref_on_ref"] = jax.lax.stop_gradient(
            _compute_logps(
                ref_module,
                batch["prompt_ids"],
                batch["prompt_mask"],
                batch["ref_completion_ids"],
                batch["ref_completion_mask"],
                logprob_vocab_chunk_size,
            )
        )
        del ref_module

    full_dpo_denom: jax.Array | None = None
    if is_train and gradient_accumulation_steps > 1 and batch.get("pair_valid_mask") is not None:
        total_valid = jnp.maximum(jnp.sum(batch["pair_valid_mask"].astype(jnp.float32)), jnp.float32(1.0))
        full_dpo_denom = total_valid / jnp.asarray(gradient_accumulation_steps, dtype=jnp.float32)

    def loss_fn(tree: spx.State, minibatch: dict[str, jax.Array]):
        if is_train and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        module = state.merge(tree=tree)
        pol_on_pol = _compute_logps(
            module,
            minibatch["prompt_ids"],
            minibatch["prompt_mask"],
            minibatch["policy_completion_ids"],
            minibatch["policy_completion_mask"],
            logprob_vocab_chunk_size,
        )
        pol_on_ref = _compute_logps(
            module,
            minibatch["prompt_ids"],
            minibatch["prompt_mask"],
            minibatch["ref_completion_ids"],
            minibatch["ref_completion_mask"],
            logprob_vocab_chunk_size,
        )
        total_loss, diagnostics = compute_xpo_loss_from_logps(
            policy_on_policy=pol_on_pol,
            policy_on_ref=pol_on_ref,
            ref_on_policy=jax.lax.stop_gradient(minibatch["_ref_on_policy"]),
            ref_on_ref=jax.lax.stop_gradient(minibatch["_ref_on_ref"]),
            policy_completion_mask=minibatch["policy_completion_mask"],
            ref_completion_mask=minibatch["ref_completion_mask"],
            chosen_mask=minibatch["chosen_mask"].astype(bool),
            pair_valid_mask=minibatch.get("pair_valid_mask"),
            dpo_denominator=full_dpo_denom,
            beta=minibatch["beta"][0],
            alpha=minibatch["alpha"][0],
            loss_type=minibatch["loss_type"][0],
            return_diagnostics=True,
        )
        return total_loss, LossMetrics(loss=total_loss, other_metrics=diagnostics)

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
        batch_already_prepared=True,
        minibatch_size=minibatch_size,
    )


def _prepare_xpo_scheduled_batch(call) -> dict[str, tp.Any]:
    """Augment a scheduled-loss batch with stop-gradient reference per-token logps."""
    batch = dict(call.batch)
    sched_microbatches = max(1, int(getattr(call.schedule, "microbatches", None) or 1))
    grad_accum_steps = max(1, int(call.get("gradient_accumulation_steps", 1) or 1))
    total_microbatches = sched_microbatches * grad_accum_steps
    ref_microbatches = max(
        1, int(getattr(call.schedule, "microbatches", None) or grad_accum_steps)
    )
    if batch.get("pair_valid_mask") is not None and total_microbatches > 1 and "_xpo_dpo_denom" not in batch:
        total_valid = jnp.maximum(jnp.sum(batch["pair_valid_mask"].astype(jnp.float32)), jnp.float32(1.0))
        batch["_xpo_dpo_denom"] = jnp.broadcast_to(
            total_valid / jnp.asarray(total_microbatches, dtype=jnp.float32),
            (batch["prompt_ids"].shape[0],),
        )
    if "_ref_on_policy" in batch and "_ref_on_ref" in batch:
        return batch
    reference_state = call.get("reference_state")
    if reference_state is None:
        raise RuntimeError("XPO scheduled MPMD training requires reference_state.")
    ref_module = reference_state.merge(reference_state.graphstate)
    ref_module.eval()
    with sync_module_physical_stage_config(ref_module):
        batch_for_ref = constrain_scheduled_batch(ref_module, batch, call.get("partition_spec"))
        ref_on_policy, ref_on_ref = _cached_xpo_reference_forward(
            ref_module.mesh, logprob_vocab_chunk_size=call.get("logprob_vocab_chunk_size"), microbatches=ref_microbatches
        )(ref_module, batch_for_ref)
    batch["_ref_on_policy"] = jax.lax.stop_gradient(ref_on_policy)
    batch["_ref_on_ref"] = jax.lax.stop_gradient(ref_on_ref)
    return batch


def _xpo_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call, value_fields=("logprob_vocab_chunk_size", "partition_spec"), object_fields=("straight_through_emulator",)
    )


def _make_xpo_scheduled_loss(call):
    """Build scalar XPO loss closure for the SpectraX scheduled VJP."""
    logprob_vocab_chunk_size, partition_spec = call.get("logprob_vocab_chunk_size"), call.get("partition_spec")

    def _compute(module, batch, _terminal_rank):
        pol_on_pol, pol_on_ref = _compute_pair_logps(
            module,
            batch["prompt_ids"],
            batch["prompt_mask"],
            batch["policy_completion_ids"],
            batch["policy_completion_mask"],
            batch["ref_completion_ids"],
            batch["ref_completion_mask"],
            logprob_vocab_chunk_size,
            vocab_shard_stage=_terminal_rank,
        )
        return _xpo_loss_from_logps(
            policy_on_policy=pol_on_pol,
            policy_on_ref=pol_on_ref,
            ref_on_policy=jax.lax.stop_gradient(batch["_ref_on_policy"]),
            ref_on_ref=jax.lax.stop_gradient(batch["_ref_on_ref"]),
            policy_completion_mask=batch["policy_completion_mask"],
            ref_completion_mask=batch["ref_completion_mask"],
            chosen_mask=batch["chosen_mask"].astype(bool),
            pair_valid_mask=batch.get("pair_valid_mask"),
            dpo_denominator=batch["_xpo_dpo_denom"][0] if "_xpo_dpo_denom" in batch else None,
            beta=batch["beta"][0],
            alpha=batch["alpha"][0],
            loss_type=batch["loss_type"][0],
        )

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/xpo/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=xpo_step,
    adapter=ScheduledLossAdapter(
        name="xpo",
        make_loss=_make_xpo_scheduled_loss,
        make_cache_key=_xpo_scheduled_loss_cache_key,
        prepare_batch=_prepare_xpo_scheduled_batch,
    ),
)

_ = (bind_scheduled_module, _scheduled_terminal_stage_rank)
__all__ = [
    "_cached_xpo_reference_forward",
    "_compute_logps",
    "_compute_pair_logps",
    "_make_xpo_scheduled_loss",
    "_prepare_xpo_scheduled_batch",
    "_sum_logps",
    "_xpo_loss_from_logps",
    "_xpo_pair_forward",
    "_xpo_scheduled_loss_cache_key",
    "xpo_step",
]
