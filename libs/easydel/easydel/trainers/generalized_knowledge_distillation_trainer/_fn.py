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
"""Loss and step implementations for the GKD trainer."""

from __future__ import annotations

import collections.abc
import typing as tp

import jax
import spectrax as spx
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._distillation_base import (
    compute_distillation_token_mass,
    compute_z_loss,
    fused_kl_vocab_parallel,
    prepare_distillation_call_kwargs,
    resolve_kl_direction,
    run_frozen_teacher_forward,
    run_spmd_distillation_step,
)
from ..training_utils import (
    ScheduledLossAdapter,
    bind_scheduled_module,
    constrain_batch_sharding,
    make_scheduled_module_binder,
    minibatch_call,
    register_scheduled_loss_adapter,
    scheduled_loss_cache_key,
    sync_module_schedule_config,
    update_metrics,
    update_state_respectfully,
)


def _ejkernel_gjsd_loss(
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    *,
    labels: jax.Array | None,
    mask: jax.Array | None,
    beta: float,
    temperature: float,
    backend: str,
) -> jax.Array:
    """Generalized JSD via the ejkernel fused KL kernel (without Hinton ``T**2`` scaling)."""
    weights = mask.astype(jnp.float32) if mask is not None else None
    if labels is not None:
        valid = (labels != -100).astype(jnp.float32)
        weights = valid if weights is None else weights * valid
    loss = fused_kl_vocab_parallel(
        student_logits,
        teacher_logits,
        weights,
        direction=resolve_kl_direction(beta),
        temperature=temperature,
        beta=float(beta),
        platform=(None if backend == "auto" else backend),
    ).loss.astype(jnp.float32)
    return (loss / jnp.asarray(temperature**2, dtype=jnp.float32) if temperature != 1.0 else loss).astype(jnp.float32)


def generalized_jsd_loss(
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    *,
    labels: jax.Array | None = None,
    mask: jax.Array | None = None,
    beta: float = 0.5,
    temperature: float = 1.0,
) -> jax.Array:
    """Compute the generalized Jensen-Shannon divergence used by GKD."""
    return _ejkernel_gjsd_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        mask=mask,
        beta=beta,
        temperature=temperature,
        backend="xla",
    )


def _gkd_resolve_mask(batch: collections.abc.Mapping[str, tp.Any]) -> jax.Array | None:
    """Resolve the GKD token mask: ``completion_mask`` > ``assistant_masks`` > ``attention_mask``."""
    attn = batch.get("attention_mask")
    for key in ("completion_mask", "assistant_masks"):
        if (primary := batch.get(key)) is not None:
            mask = primary.astype(jnp.float32)
            return mask if attn is None else mask * attn.astype(jnp.float32)
    return None if attn is None else attn.astype(jnp.float32)


def _gkd_token_mass_from_batch(batch: collections.abc.Mapping[str, tp.Any], *, shift_tokens: bool) -> jax.Array:
    return compute_distillation_token_mass(batch, shift_tokens=shift_tokens, use_assistant_masks=True)


def _gkd_z_loss(
    student_logits: jax.Array, *, mask: jax.Array | None, labels: jax.Array | None, z_loss_coef: float
) -> jax.Array:
    return compute_z_loss(student_logits, mask=mask, labels=labels, z_loss_coef=z_loss_coef)


def _gkd_forward_outputs(model, batch: collections.abc.Mapping[str, jax.Array]) -> tuple[jax.Array, jax.Array | None]:
    """Run ``model`` on ``batch`` and return ``(logits, aux_loss)`` for GKD."""
    outputs = model(**prepare_distillation_call_kwargs(model, batch))
    if (logits := getattr(outputs, "logits", None)) is None:
        raise TypeError(f"{type(model).__name__} did not return logits for GKD.")
    return logits, getattr(outputs, "aux_loss", None)


def _gkd_forward_logits(model, batch: collections.abc.Mapping[str, jax.Array]) -> jax.Array:
    return _gkd_forward_outputs(model, batch)[0]


def _gkd_evaluate_loss(
    student_logits: jax.Array,
    teacher_logits: jax.Array,
    call_batch: collections.abc.Mapping[str, tp.Any],
    aux_loss: jax.Array | None,
    *,
    beta: float,
    temperature: float,
    shift_tokens: bool,
    z_loss_coef: float,
) -> tuple[jax.Array, jax.Array | None, dict[str, jax.Array]]:
    labels, mask = call_batch.get("labels"), _gkd_resolve_mask(call_batch)
    if shift_tokens:
        student_logits, teacher_logits = student_logits[:, :-1], teacher_logits[:, :-1]
        labels = None if labels is None else labels[:, 1:]
        mask = None if mask is None else mask[:, 1:]
    total_loss = generalized_jsd_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        mask=mask,
        beta=beta,
        temperature=temperature,
    ).astype(jnp.float32)
    other: dict[str, jax.Array] = {"gkd_jsd_loss": total_loss}
    z_value = None
    if z_loss_coef:
        z_value = _gkd_z_loss(student_logits, mask=mask, labels=labels, z_loss_coef=z_loss_coef)
        total_loss = total_loss + z_value
        other["z_loss"] = z_value
    if aux_loss is not None:
        aux_f32 = aux_loss.astype(jnp.float32)
        total_loss = total_loss + aux_f32
        other["aux_loss"] = aux_f32
    return total_loss, z_value, other


def gkd_step(
    student_state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    teacher_state: EasyDeLState,
    loss_config: LossConfig | None = None,
    learning_rate_fn=None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    beta: float = 0.5,
    temperature: float = 1.0,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one GKD training or evaluation step."""
    shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True
    z_loss_coef = float(getattr(loss_config, "z_loss", 0.0) or 0.0) if loss_config is not None else 0.0
    scope_root = "easydel/trainer/gkd/" + ("train_step" if is_training else "eval_step")

    def loss_fn(tree, minibatch):
        with jax.named_scope(scope_root + "/loss_fn"):
            if is_training and straight_through_emulator is not None:
                tree = straight_through_emulator(tree)
            module = student_state.merge(tree)
            teacher_logits = run_frozen_teacher_forward(teacher_state, minibatch, use_chunked=False)["logits"]
            student_outputs = module(**prepare_distillation_call_kwargs(module, minibatch))
            total_loss, z_value, other = _gkd_evaluate_loss(
                student_outputs.logits,
                teacher_logits,
                minibatch,
                getattr(student_outputs, "aux_loss", None),
                beta=beta,
                temperature=temperature,
                shift_tokens=shift_tokens,
                z_loss_coef=z_loss_coef,
            )
            return total_loss, LossMetrics(loss=total_loss, z_loss=z_value, other_metrics=other)

    return run_spmd_distillation_step(
        student_state,
        batch,
        loss_fn=loss_fn,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        is_training=is_training,
        scope_root=scope_root,
        microbatch_weight_fn=lambda _t, mb: _gkd_token_mass_from_batch(mb, shift_tokens=shift_tokens),
        constrain_fn=with_sharding_constraint,
        minibatch_call_fn=minibatch_call,
        update_metrics_fn=update_metrics,
        update_state_fn=update_state_respectfully,
    )


def _prepare_gkd_scheduled_batch(call) -> dict[str, tp.Any]:
    return dict(call.batch)


def _gkd_scheduled_loss_cache_key(call) -> tuple[tp.Any, ...]:
    return scheduled_loss_cache_key(
        call,
        value_fields=("beta", "temperature", "partition_spec", "loss_config"),
        object_fields=("straight_through_emulator", "teacher_state"),
    )


def _make_gkd_microbatch_weight(call):
    lc = call.get("loss_config")
    shift_tokens = bool(getattr(lc, "shift_tokens", True)) if lc is not None else True
    return lambda _tree, batch: _gkd_token_mass_from_batch(batch, shift_tokens=shift_tokens)


def _make_gkd_scheduled_loss(call):
    """Build a zero-leak SpectraX-scheduled GKD scalar-loss closure."""
    beta, temperature = call.get("beta", 0.5), call.get("temperature", 1.0)
    partition_spec, teacher_state, lc = call.get("partition_spec"), call.get("teacher_state"), call.get("loss_config")
    shift_tokens = bool(getattr(lc, "shift_tokens", True)) if lc is not None else True
    z_loss_coef = float(getattr(lc, "z_loss", 0.0) or 0.0) if lc is not None else 0.0
    bind_module = make_scheduled_module_binder(call, binder_fn=bind_scheduled_module)
    schedule = call.schedule

    def scheduled_loss(tree: spx.State, batch: dict[str, tp.Any]):
        with jax.named_scope("easydel/trainer/gkd/scheduled_loss"):
            module = bind_module(tree)
            model_batch = dict(batch)
            precomputed_teacher_logits = model_batch.pop("teacher_logits", None)
            call_batch = dict(
                constrain_batch_sharding(
                    model_batch, partition_spec, mesh=getattr(module, "mesh", None), ignore_mpmd=True
                )
            )
            student_logits, aux_loss = _gkd_forward_outputs(module, call_batch)
            if precomputed_teacher_logits is not None:
                teacher_logits = jax.lax.stop_gradient(jnp.asarray(precomputed_teacher_logits))
            else:
                if teacher_state is None:
                    raise RuntimeError("GKD scheduled MPMD training requires teacher_state or teacher_logits.")
                teacher_module = (
                    teacher_state.merge(jax.lax.stop_gradient(teacher_state.graphstate))
                    if (hasattr(teacher_state, "merge") and hasattr(teacher_state, "graphstate"))
                    else teacher_state.model
                )
                sync_module_schedule_config(teacher_module, schedule)
                teacher_logits = jax.lax.stop_gradient(_gkd_forward_logits(teacher_module, call_batch))
            return _gkd_evaluate_loss(
                student_logits,
                teacher_logits,
                call_batch,
                aux_loss,
                beta=beta,
                temperature=temperature,
                shift_tokens=shift_tokens,
                z_loss_coef=z_loss_coef,
            )[0]

    return scheduled_loss


register_scheduled_loss_adapter(
    step_fn=gkd_step,
    adapter=ScheduledLossAdapter(
        name="gkd",
        make_loss=_make_gkd_scheduled_loss,
        make_cache_key=_gkd_scheduled_loss_cache_key,
        prepare_batch=_prepare_gkd_scheduled_batch,
        make_microbatch_weight=_make_gkd_microbatch_weight,
    ),
)
