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
"""Binary Classifier Optimization (BCO) forward, loss, running-moments, and step functions."""

from __future__ import annotations

import collections.abc
import math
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
from easydel.trainers._logprob_utils import sum_logits_vocab_chunked

from .. import _preference_base as _pb
from .._preference_base import compute_bco_loss, resolve_hook, run_spmd_preference_step, run_unary_preference_forward
from ..training_utils import (
    ScheduledLossAdapter,
    _scheduled_terminal_stage_rank,
    bind_scheduled_module,
    constrain_scheduled_batch,
    make_assertions_and_get_sizes,
    make_scheduled_module_binder,
    prepare_scheduled_reference_outputs,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
)

_class_weights = _pb.bco_class_weights
_reward_moments = _pb.bco_reward_moments


class RunningMoments:
    """Running mean/variance tracker for the BCO ``delta`` classifier threshold."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-24

    def update(self, values: collections.abc.Sequence[float] | jnp.ndarray | None):
        if values is None:
            return
        arr = jnp.asarray(values).reshape(-1)
        if arr.size > 0:
            self.update_from_moments(float(arr.mean()), float(arr.var()), float(arr.size))

    def update_from_moments(self, batch_mean: float, batch_var: float, batch_count: float):
        """Merge pre-aggregated batch moments into the running statistics (ignoring non-finite values)."""
        batch_mean, batch_var, batch_count = float(batch_mean), float(batch_var), float(batch_count)
        if not (
            math.isfinite(batch_mean) and math.isfinite(batch_var) and math.isfinite(batch_count) and batch_count > 0.0
        ):
            return
        batch_var = max(batch_var, 0.0)
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        new_var = (
            self.var * self.count + delta * delta * self.count * batch_count / tot_count + batch_var * batch_count
        ) / tot_count
        if math.isfinite(new_mean) and math.isfinite(new_var) and math.isfinite(tot_count):
            self.mean, self.var, self.count = new_mean, new_var, tot_count

    def as_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_dict(self, data: dict[str, float]):
        mean, var, count = float(data.get("mean", 0.0)), float(data.get("var", 1.0)), float(data.get("count", 1e-24))
        self.mean = mean if math.isfinite(mean) else 0.0
        self.var = max(var, 0.0) if math.isfinite(var) else 1.0
        self.count = count if (math.isfinite(count) and count > 0.0) else 1e-24


def concatenated_forward(
    model: EasyDeLBaseModule,
    batch: dict[str, jax.Array],
    *,
    is_encoder_decoder: bool,
    label_pad_token_id: int,
    padding_value: int,
    max_length: int | None = None,
    truncation_mode: tp.Literal["keep_end", "keep_start"] = "keep_end",
    aux_loss_enabled: bool = False,
    logprob_vocab_chunk_size: int | None = None,
    vocab_shard_stage: int | None = None,
) -> dict[str, jax.Array]:
    """Run a single-stream BCO/KTO forward and accumulate completion logps + mean logits."""
    return run_unary_preference_forward(
        model,
        batch,
        is_encoder_decoder=is_encoder_decoder,
        label_pad_token_id=label_pad_token_id,
        padding_value=padding_value,
        max_length=max_length,
        truncation_mode=truncation_mode,
        aux_loss_enabled=aux_loss_enabled,
        logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        vocab_shard_stage=vocab_shard_stage,
        sum_logits_fn=sum_logits_vocab_chunked,
    )


def _extract_running_delta(batch: dict[str, jax.Array]) -> jax.Array:
    delta = batch.get("running_mean")
    return jnp.array(0.0, dtype=jnp.float32) if delta is None else jnp.asarray(delta).reshape(())


def _evaluate_bco_outputs(
    policy_outputs: dict[str, jax.Array],
    call_batch: dict[str, jax.Array],
    ref_logps: jax.Array,
    *,
    beta: float,
    running_delta: jax.Array,
    include_aux: bool,
    use_class_weights: bool,
):
    completion_logps = policy_outputs["completion_logps"]
    labels = call_batch["label"].astype(bool)
    chosen_mask, rejected_mask = labels, jnp.logical_not(labels)
    udm = call_batch.get("udm_weights")
    rejected_weights = jnp.where(rejected_mask, udm.astype(completion_logps.dtype), 0.0) if udm is not None else None
    losses, cr, rr, cl, rl, cv, rv = compute_bco_loss(
        completion_logps,
        ref_logps,
        chosen_mask,
        rejected_mask,
        beta=beta,
        delta=running_delta,
        udm_weights=rejected_weights,
        class_weights=call_batch.get("_class_weight") if use_class_weights else None,
    )
    if include_aux and (aux_loss := policy_outputs.get("aux_loss")) is not None:
        losses = losses + aux_loss
    return losses, completion_logps, chosen_mask, rejected_mask, cr, rr, cl, rl, cv, rv


def _bco_metrics(eval_tuple, policy_outputs, running_delta, *, include_moments: bool) -> LossMetrics:
    losses, completion_logps, chosen_mask, rejected_mask, cr, rr, cl, rl, cv, rv = eval_tuple
    chosen_safe, rejected_safe = jnp.maximum(cv.sum(), 1.0), jnp.maximum(rv.sum(), 1.0)
    other = {
        "delta": running_delta,
        "logps/chosen": (completion_logps * chosen_mask.astype(completion_logps.dtype)).sum() / chosen_safe,
        "logps/rejected": (completion_logps * rejected_mask.astype(completion_logps.dtype)).sum() / rejected_safe,
        "logits/mean": policy_outputs["mean_completion_logits"],
        "count/chosen": cv.sum(),
        "count/rejected": rv.sum(),
        "loss/chosen": cl.sum() / chosen_safe,
        "loss/rejected": rl.sum() / rejected_safe,
    }
    if include_moments:
        other.update(_reward_moments(cr, rr, cv, rv, rows=cv.shape[0]))
    return LossMetrics(
        loss=losses,
        chosen_rewards=cr.sum() / chosen_safe,
        rejected_rewards=rr.sum() / rejected_safe,
        other_metrics=other,
    )


def training_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState | None,
    learning_rate_fn: tp.Callable | None,
    concatenated_forward_fn: tp.Callable[..., dict[str, jax.Array]],
    beta: float,
    loss_config: LossConfig | None,
    partition_spec: PartitionSpec | None,
    gradient_accumulation_steps: int,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one BCO training step (forward, loss, backward, optimizer update)."""
    running_delta = _extract_running_delta(batch)
    step_batch = {k: v for k, v in batch.items() if k != "running_mean"}
    if gradient_accumulation_steps > 1:
        step_batch["_class_weight"] = _class_weights(step_batch["label"])

    scope_root = "easydel/trainer/bco/train_step"
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, batch_spec = make_assertions_and_get_sizes(
            batch=step_batch,
            gradient_accumulation_steps=gradient_accumulation_steps,
            batch_partition_spec=partition_spec,
        )
        step_batch = with_sharding_constraint(step_batch, batch_spec, mesh=state.model.mesh, ignore_mpmd=True)

    def calculate_loss(tree: jax.ArrayTree, call_batch: dict[str, jax.Array]):
        if straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        model = state.merge(tree=tree)
        policy_out = concatenated_forward_fn(model, call_batch)
        ref_logps = (
            call_batch["reference_logps"]
            if "reference_logps" in call_batch
            else jax.lax.stop_gradient(
                concatenated_forward_fn(model if reference_state is None else reference_state.model, call_batch)[
                    "completion_logps"
                ]
            )
        )
        res = _evaluate_bco_outputs(
            policy_out,
            call_batch,
            ref_logps,
            beta=beta,
            running_delta=running_delta,
            include_aux=True,
            use_class_weights=True,
        )
        metrics = _bco_metrics(res, policy_out, running_delta, include_moments=True)
        return metrics.loss, metrics

    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        run_spmd_preference_step(
            state,
            step_batch,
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


def _prepare_bco_scheduled_batch(call) -> dict[str, tp.Any]:
    batch = _prepare_bco_reference_batch(call)
    return {**batch, "_class_weight": _class_weights(batch["label"])}


def _prepare_bco_reference_batch(call) -> dict[str, tp.Any]:
    batch = dict(call.batch)
    if "reference_logps" in batch:
        return batch
    return prepare_scheduled_reference_outputs(
        call,
        reference_state_field="reference_state",
        forward_field="concatenated_forward_fn",
        output_to_batch={"completion_logps": "reference_logps"},
        missing_error="BCO scheduled MPMD training requires reference_state and concatenated_forward_fn.",
    )


def _bco_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return (
        *scheduled_loss_cache_key(
            call,
            value_fields=("beta", "partition_spec", "gradient_accumulation_steps"),
            object_fields=("concatenated_forward_fn", "straight_through_emulator"),
        ),
        call.batch["label"].shape[0],
    )


def _make_bco_scheduled_loss(call):
    """Build scalar BCO loss + reward-moments auxiliary closure for SpectraX scheduled VJP."""
    mod = sys.modules[__name__]
    forward_fn, beta, partition_spec = call.get("concatenated_forward_fn"), call.get("beta"), call.get("partition_spec")
    binder_fn = resolve_hook(mod, "bind_scheduled_module", bind_scheduled_module)
    constrain_fn = resolve_hook(mod, "constrain_scheduled_batch", constrain_scheduled_batch)
    terminal_fn = resolve_hook(mod, "_scheduled_terminal_stage_rank", _scheduled_terminal_stage_rank)
    bind_module = make_scheduled_module_binder(call, binder_fn=binder_fn)
    schedule = call.schedule
    moment_count = call.batch["label"].shape[0] / max(int(call.get("gradient_accumulation_steps", 1)), 1)

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        with jax.named_scope("easydel/trainer/bco/scheduled_loss"):
            running_delta = _extract_running_delta(batch)
            module = bind_module(tree)
            call_batch = constrain_fn(module, {k: v for k, v in batch.items() if k != "running_mean"}, partition_spec)
            policy_out = forward_fn(module, call_batch, vocab_shard_stage=terminal_fn(module, schedule))
            if (ref_logps := call_batch.get("reference_logps")) is None:
                raise RuntimeError("BCO scheduled MPMD loss requires precomputed reference_logps in the batch.")
            loss, _, chosen_m, rejected_m, chosen_r, rejected_r, *_ = _evaluate_bco_outputs(
                policy_out,
                call_batch,
                jax.lax.stop_gradient(ref_logps),
                beta=beta,
                running_delta=running_delta,
                include_aux=True,
                use_class_weights=True,
            )
            return loss, _reward_moments(chosen_r, rejected_r, chosen_m, rejected_m, rows=moment_count)

    return scheduled_loss


register_scheduled_loss_adapter(
    step_fn=training_step,
    adapter=ScheduledLossAdapter(
        name="bco",
        make_loss=_make_bco_scheduled_loss,
        make_cache_key=_bco_scheduled_loss_cache_key,
        prepare_batch=_prepare_bco_scheduled_batch,
        has_aux=True,
    ),
)


def evaluation_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState | None,
    concatenated_forward_fn: tp.Callable[..., dict[str, jax.Array]],
    beta: float,
) -> LossMetrics:
    """Run one BCO evaluation step (forward only)."""
    running_delta = _extract_running_delta(batch)
    policy_out = concatenated_forward_fn(state.model, batch)
    ref_logps = (
        batch["reference_logps"]
        if "reference_logps" in batch
        else concatenated_forward_fn(state.model if reference_state is None else reference_state.model, batch)[
            "completion_logps"
        ]
    )
    res = _evaluate_bco_outputs(
        policy_out, batch, ref_logps, beta=beta, running_delta=running_delta, include_aux=False, use_class_weights=False
    )
    return _bco_metrics(res, policy_out, running_delta, include_moments=False)


__all__ = ["RunningMoments", "compute_bco_loss", "concatenated_forward", "evaluation_step", "training_step"]
