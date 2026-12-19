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

"""Internal functions for sparse (gray-box) knowledge distillation."""

import collections.abc
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from jaxtyping import Array

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._distillation_base import (
    compute_distillation_token_mass,
    compute_z_loss,
    prepare_distillation_call_kwargs,
    run_spmd_distillation_step,
)


def partial_kl_distillation_loss(
    student_logits: Array,
    teacher_top_k_indices: Array,
    teacher_top_k_logprobs: Array,
    attention_mask: Array | None = None,
    loss_mask: Array | None = None,
    labels: Array | None = None,
    use_hard_labels: bool = False,
    temperature: float = 4.0,
    alpha: float = 0.9,
    shift_tokens: bool = True,
) -> tuple[Array, dict[str, Array]]:
    """Compute partial KL distillation loss from sparse teacher top-k logprobs."""
    alpha_s = jnp.asarray(alpha, dtype=jnp.float32)
    temp_sq = jnp.asarray(temperature * temperature, dtype=jnp.float32)

    student_log_probs = jax.nn.log_softmax(student_logits.astype(jnp.float32) / temperature, axis=-1)
    student_logprobs_at_k = jnp.take_along_axis(student_log_probs, teacher_top_k_indices, axis=-1)

    teacher_scaled_logprobs = jax.lax.stop_gradient(teacher_top_k_logprobs.astype(jnp.float32) / temperature)
    teacher_log_probs_at_k = jax.nn.log_softmax(teacher_scaled_logprobs, axis=-1)
    teacher_probs_at_k = jnp.exp(teacher_log_probs_at_k)

    per_k_kl = jnp.where(
        teacher_probs_at_k > 0.0,
        teacher_probs_at_k * (teacher_log_probs_at_k - student_logprobs_at_k),
        0.0,
    )
    per_token_partial_kl = jnp.sum(per_k_kl, axis=-1)

    mask = (
        loss_mask.astype(jnp.float32)
        if loss_mask is not None
        else (attention_mask.astype(jnp.float32) if attention_mask is not None else None)
    )
    if shift_tokens:
        if mask is None:
            mask = jnp.ones(student_logits.shape[:-1], dtype=jnp.float32)
        mask = jnp.concatenate([mask[:, 1:], jnp.zeros_like(mask[:, :1])], axis=1)
        if labels is not None:
            labels = jnp.concatenate([labels[:, 1:], jnp.full_like(labels[:, :1], -100)], axis=1)
    if labels is not None:
        valid_label_mask = (labels != -100).astype(jnp.float32)
        mask = valid_label_mask if mask is None else mask * valid_label_mask

    if mask is not None:
        normalizer = jnp.maximum(jnp.sum(mask), jnp.array(1.0, dtype=jnp.float32))
        kl_loss = jnp.sum(per_token_partial_kl * mask) / normalizer * temp_sq
    else:
        normalizer = jnp.array(1.0, dtype=jnp.float32)
        kl_loss = jnp.mean(per_token_partial_kl) * temp_sq

    ce_loss = jnp.array(0.0, dtype=jnp.float32)
    if use_hard_labels and labels is not None:
        safe_labels = jnp.where(labels == -100, 0, labels)
        per_token_ce = optax.softmax_cross_entropy_with_integer_labels(student_logits.astype(jnp.float32), safe_labels)
        ce_loss = jnp.sum(per_token_ce * mask) / normalizer if mask is not None else jnp.mean(per_token_ce)
        total_loss = alpha_s * kl_loss + (jnp.array(1.0, dtype=jnp.float32) - alpha_s) * ce_loss
    else:
        total_loss = kl_loss

    return total_loss, {
        "kl_loss": jnp.asarray(kl_loss, dtype=jnp.float32),
        "ce_loss": jnp.asarray(ce_loss, dtype=jnp.float32),
    }


def sparse_distillation_step(
    state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    temperature: float = 4.0,
    alpha: float = 0.9,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Training/evaluation step for sparse (gray-box) distillation."""
    scope_root = "easydel/trainer/sparse_distillation/" + ("train_step" if is_training else "eval_step")
    shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True
    z_loss_coef = float(getattr(loss_config, "z_loss", 0.0) or 0.0) if loss_config is not None else 0.0

    def loss_fn(tree, minibatch):
        with jax.named_scope(scope_root + "/loss_fn"):
            if is_training and straight_through_emulator is not None:
                with jax.named_scope(scope_root + "/loss_fn/straight_through_emulator"):
                    tree = straight_through_emulator(tree)
            with jax.named_scope(scope_root + "/loss_fn/merge_state"):
                module = state.merge(tree)

            input_ids = minibatch["input_ids"]
            attention_mask = minibatch["attention_mask"]
            completion_mask = minibatch.get("completion_mask")
            labels = minibatch.get("labels")

            call_kwargs = prepare_distillation_call_kwargs(
                module, {"input_ids": input_ids, "attention_mask": attention_mask}
            )
            with jax.named_scope(scope_root + "/loss_fn/student_forward"):
                student_outputs = module(**call_kwargs)

            with jax.named_scope(scope_root + "/loss_fn/partial_kl_loss"):
                total_loss, loss_components = partial_kl_distillation_loss(
                    student_logits=student_outputs.logits,
                    teacher_top_k_indices=minibatch["teacher_top_k_indices"],
                    teacher_top_k_logprobs=minibatch["teacher_top_k_logprobs"],
                    attention_mask=attention_mask,
                    loss_mask=completion_mask,
                    labels=labels,
                    use_hard_labels=(labels is not None),
                    temperature=temperature,
                    alpha=alpha,
                    shift_tokens=shift_tokens,
                )

            if z_loss_coef > 0.0:
                z_value = compute_z_loss(
                    student_outputs.logits,
                    mask=completion_mask,
                    attention_mask=attention_mask,
                    labels=labels,
                    z_loss_coef=z_loss_coef,
                    shift_tokens=shift_tokens,
                    shift_logits=False,
                )
                total_loss = total_loss + z_value
                loss_components["z_loss"] = z_value

            aux_loss = getattr(student_outputs, "aux_loss", None)
            if aux_loss is not None:
                aux_loss = aux_loss.astype(jnp.float32)
                total_loss = total_loss + aux_loss
                loss_components["aux_loss"] = aux_loss

            return total_loss, LossMetrics(
                loss=total_loss,
                z_loss=loss_components.get("z_loss"),
                other_metrics={key: jnp.asarray(value) for key, value in loss_components.items()},
            )

    return run_spmd_distillation_step(
        state,
        batch,
        loss_fn=loss_fn,
        loss_config=loss_config,
        learning_rate_fn=learning_rate_fn,
        partition_spec=partition_spec,
        gradient_accumulation_steps=gradient_accumulation_steps,
        is_training=is_training,
        scope_root=scope_root,
        microbatch_weight_fn=lambda _t, mb: compute_distillation_token_mass(mb, shift_tokens=shift_tokens),
    )
