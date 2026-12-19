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
"""Kahneman-Tversky Optimization (KTO) loss and SPMD/MPMD step implementations."""

from __future__ import annotations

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
    KTO_LOSS_TYPES,
    call_forward_with_stage,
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
    prepare_scheduled_reference_outputs,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    stop_gradient_tree,
    sync_module_physical_stage_config,
)

_build_kl_batch = _pb.build_kto_kl_batch
kto_objective = _pb.compute_kto_objective


def _evaluate_kto_outputs(
    policy_out: dict[str, jax.Array],
    call_batch: dict[str, jax.Array],
    reference_logps: jax.Array,
    *,
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
    loss_type: str,
    aux_loss_coef: float,
    policy_kl_logps: jax.Array | None = None,
    reference_kl_logps: jax.Array | None = None,
    kl: jax.Array | None = None,
) -> tuple[jax.Array, LossMetrics]:
    loss, chosen_r, rejected_r, resolved_kl = kto_objective(
        policy_out["completion_logps"],
        reference_logps,
        call_batch["label"],
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
        loss_type=loss_type,
        policy_kl_logps=policy_kl_logps,
        reference_kl_logps=reference_kl_logps,
        kl=kl,
    )
    if aux_loss_coef > 0.0 and (aux_loss := policy_out.get("aux_loss")) is not None:
        loss = loss + aux_loss_coef * aux_loss
    labels_bool = call_batch["label"].astype(bool)
    metrics = LossMetrics(
        loss=loss,
        chosen_rewards=chosen_r.sum() / jnp.maximum(labels_bool.astype(chosen_r.dtype).sum(), 1.0),
        rejected_rewards=rejected_r.sum() / jnp.maximum((~labels_bool).astype(rejected_r.dtype).sum(), 1.0),
        other_metrics={"kl": resolved_kl},
    )
    return loss, metrics


def training_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState,
    learning_rate_fn: tp.Callable[[jax.Array], jax.Array],
    forward_fn: tp.Callable[[EasyDeLState | EasyDeLState.model, dict[str, jax.Array]], dict[str, jax.Array]],
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
    loss_type: str,
    calculate_kl: bool,
    aux_loss_coef: float,
    loss_config: LossConfig | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    is_encoder_decoder: bool = False,
    label_pad_token_id: int = -100,
    padding_value: int = 0,
    truncation_mode: str = "keep_end",
) -> tuple[EasyDeLState, LossMetrics]:
    """Run one KTO training step (forward, loss, backward, optimizer update)."""
    scope_root = "easydel/trainer/kto/train_step"
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch, gradient_accumulation_steps=gradient_accumulation_steps, batch_partition_spec=partition_spec
        )
        batch = dict(with_sharding_constraint(batch, partition_spec, mesh=state.model.mesh, ignore_mpmd=True))

    with jax.named_scope(scope_root + "/reference_forward"):
        if "reference_logps" not in batch:
            batch["reference_logps"] = jax.lax.stop_gradient(
                forward_fn(reference_state.model, batch)["completion_logps"]
            )

        full_kl: jax.Array | None = None
        if calculate_kl:
            kl_kw = dict(
                is_encoder_decoder=is_encoder_decoder,
                label_pad_token_id=label_pad_token_id,
                padding_value=padding_value,
                truncation_mode=truncation_mode,
            )
            kl_batch = None
            ref_kl = batch.get("_reference_kl_logps")
            if ref_kl is None:
                kl_batch = _build_kl_batch(batch, **kl_kw)
                ref_kl = forward_fn(reference_state.model, kl_batch)["completion_logps"]
            pol_kl = batch.get("_policy_kl_logps")
            if pol_kl is None:
                pol_kl = batch.get("policy_KL_logps")
                if pol_kl is None:
                    kl_batch = _build_kl_batch(batch, **kl_kw) if kl_batch is None else kl_batch
                    pol_kl = forward_fn(state.model, kl_batch)["completion_logps"]
            full_kl = jax.lax.stop_gradient(
                jnp.maximum(jnp.mean(jax.lax.stop_gradient(pol_kl) - jax.lax.stop_gradient(ref_kl)), 0.0)
            )

    def _loss_fn(tree: spx.State, minibatch: dict[str, jax.Array]):
        if straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        return _evaluate_kto_outputs(
            forward_fn(state.merge(tree=tree), minibatch),
            minibatch,
            jax.lax.stop_gradient(minibatch["reference_logps"]),
            beta=beta,
            desirable_weight=desirable_weight,
            undesirable_weight=undesirable_weight,
            loss_type=loss_type,
            aux_loss_coef=aux_loss_coef,
            kl=full_kl,
        )

    return tp.cast(
        tuple[EasyDeLState, LossMetrics],
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=_loss_fn,
            is_train=True,
            learning_rate_fn=learning_rate_fn,
            loss_config=loss_config,
            partition_spec=partition_spec,
            gradient_accumulation_steps=gradient_accumulation_steps,
            scope_root=scope_root,
            batch_already_prepared=True,
            minibatch_size=minibatch_size,
        ),
    )


def _prepare_kto_scheduled_batch(call) -> dict[str, tp.Any]:
    """Inject precomputed reference (and mismatched KL) log-probabilities into ``call.batch``."""
    batch = dict(call.batch)
    if "reference_logps" not in batch:
        batch = prepare_scheduled_reference_outputs(
            call,
            reference_state_field="reference_state",
            forward_field="forward_fn",
            output_to_batch={"completion_logps": "reference_logps"},
            missing_error="KTO scheduled MPMD training requires reference_state and forward_fn.",
        )
    if not bool(call.get("calculate_kl", False)):
        return batch
    if "_policy_kl_logps" in batch and "_reference_kl_logps" not in batch and "reference_KL_logps" in batch:
        batch["_reference_kl_logps"] = batch["reference_KL_logps"]
    if "_reference_kl_logps" not in batch or "_policy_kl_logps" not in batch:
        reference_state, forward_fn = call.get("reference_state"), call.get("forward_fn")
        if reference_state is None or forward_fn is None:
            raise RuntimeError("KTO scheduled MPMD KL requires reference_state and forward_fn.")
        kl_batch = _build_kl_batch(
            batch,
            is_encoder_decoder=bool(call.get("is_encoder_decoder", False)),
            label_pad_token_id=int(call.get("label_pad_token_id", -100)),
            padding_value=int(call.get("padding_value", 0)),
            truncation_mode=str(call.get("truncation_mode", "keep_end")),
        )
        partition_spec, microbatches = call.get("partition_spec"), getattr(call.schedule, "microbatches", 1)
        for key, model, set_eval in (
            ("_reference_kl_logps", reference_state.model, True),
            ("_policy_kl_logps", call.state.model, False),
        ):
            if key not in batch:
                if set_eval:
                    model.eval()
                with sync_module_physical_stage_config(model):
                    constrained = constrain_scheduled_batch(model, kl_batch, partition_spec)
                    aux_fwd = cached_scheduled_auxiliary(
                        forward_fn, model.mesh, microbatches=microbatches, batch_argnums=1
                    )
                    batch[key] = stop_gradient_tree(aux_fwd(model, constrained))["completion_logps"]
    if isinstance(batch["_policy_kl_logps"], jax.Array) and isinstance(batch["_reference_kl_logps"], jax.Array):
        batch["_kl"] = jax.lax.stop_gradient(
            jnp.maximum(jnp.mean(batch["_policy_kl_logps"] - batch["_reference_kl_logps"]), 0.0)
        )
    return batch


def _kto_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=(
            "beta",
            "desirable_weight",
            "undesirable_weight",
            "loss_type",
            "calculate_kl",
            "aux_loss_coef",
            "partition_spec",
        ),
        object_fields=("forward_fn", "straight_through_emulator"),
    )


def _make_kto_scheduled_loss(call):
    """Build scalar KTO loss closure for the SpectraX scheduled VJP."""
    forward_fn, beta = call.get("forward_fn"), call.get("beta")
    desirable_w, undesirable_w = call.get("desirable_weight"), call.get("undesirable_weight")
    loss_type, calculate_kl = call.get("loss_type"), bool(call.get("calculate_kl", False))
    aux_loss_coef, partition_spec = float(call.get("aux_loss_coef", 0.0)), call.get("partition_spec")

    def _compute(module, call_batch, terminal_rank):
        policy_out = (
            call_forward_with_stage(forward_fn, module, call_batch, terminal_rank)
            if terminal_rank is not None
            else forward_fn(module, call_batch)
        )
        kl_override = pol_kl = ref_kl = None
        if calculate_kl:
            if (kl_val := call_batch.get("_kl")) is not None:
                kl_override = jax.lax.stop_gradient(kl_val)
            else:
                pol_kl = jax.lax.stop_gradient(call_batch["_policy_kl_logps"])
                ref_kl = jax.lax.stop_gradient(call_batch["_reference_kl_logps"])
        loss, _ = _evaluate_kto_outputs(
            policy_out,
            call_batch,
            jax.lax.stop_gradient(call_batch["reference_logps"]),
            beta=beta,
            desirable_weight=desirable_w,
            undesirable_weight=undesirable_w,
            loss_type=loss_type,
            aux_loss_coef=aux_loss_coef,
            policy_kl_logps=pol_kl,
            reference_kl_logps=ref_kl,
            kl=kl_override,
        )
        return loss

    return make_scheduled_preference_loss(
        call,
        scope_root="easydel/trainer/kto/scheduled_loss",
        partition_spec=partition_spec,
        compute_loss_fn=_compute,
        module=sys.modules[__name__],
    )


register_scheduled_loss_adapter(
    step_fn=training_step,
    adapter=ScheduledLossAdapter(
        name="kto",
        make_loss=_make_kto_scheduled_loss,
        make_cache_key=_kto_scheduled_loss_cache_key,
        prepare_batch=_prepare_kto_scheduled_batch,
    ),
)


def evaluation_step(
    state: EasyDeLState,
    batch: dict[str, jax.Array],
    reference_state: EasyDeLState,
    forward_fn: tp.Callable[[EasyDeLState | EasyDeLState.model, dict[str, jax.Array]], dict[str, jax.Array]],
    beta: float,
    desirable_weight: float,
    undesirable_weight: float,
    loss_type: str,
    calculate_kl: bool,
    aux_loss_coef: float,
    partition_spec: PartitionSpec | None = None,
    is_encoder_decoder: bool = False,
    label_pad_token_id: int = -100,
    padding_value: int = 0,
    truncation_mode: str = "keep_end",
) -> LossMetrics:
    """Run one KTO evaluation step (forward only)."""

    def _eval_loss(_tree: spx.State, call_batch: dict[str, jax.Array]):
        policy_out = forward_fn(state.model, call_batch)
        ref_logps = (
            call_batch["reference_logps"]
            if "reference_logps" in call_batch
            else forward_fn(reference_state.model, call_batch)["completion_logps"]
        )
        pol_kl = ref_kl = None
        if calculate_kl:
            kl_batch = _build_kl_batch(
                call_batch,
                is_encoder_decoder=is_encoder_decoder,
                label_pad_token_id=label_pad_token_id,
                padding_value=padding_value,
                truncation_mode=truncation_mode,
            )
            pol_kl = forward_fn(state.model, kl_batch)["completion_logps"]
            ref_kl = forward_fn(reference_state.model, kl_batch)["completion_logps"]
        return _evaluate_kto_outputs(
            policy_out,
            call_batch,
            ref_logps,
            beta=beta,
            desirable_weight=desirable_weight,
            undesirable_weight=undesirable_weight,
            loss_type=loss_type,
            aux_loss_coef=aux_loss_coef,
            policy_kl_logps=pol_kl,
            reference_kl_logps=ref_kl,
        )

    return tp.cast(
        LossMetrics,
        run_spmd_preference_step(
            state,
            batch,
            loss_fn=_eval_loss,
            is_train=False,
            partition_spec=partition_spec,
            scope_root="easydel/trainer/kto/eval_step",
        ),
    )


_ = (bind_scheduled_module, _scheduled_terminal_stage_rank)
__all__ = [
    "KTO_LOSS_TYPES",
    "_build_kl_batch",
    "_kto_scheduled_loss_cache_key",
    "_make_kto_scheduled_loss",
    "_prepare_kto_scheduled_batch",
    "evaluation_step",
    "kto_objective",
    "training_step",
]
