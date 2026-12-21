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

"""Internal step function for on-policy knowledge distillation."""

import collections.abc
import typing as tp

import jax
import optax  # pyright: ignore[reportMissingTypeStubs]
from jax import numpy as jnp
from jax.sharding import PartitionSpec
from spectrax import with_sharding_constraint

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .. import _distillation_base as _db
from .._distillation_base import (
    build_distillation_projections,
    prepare_distillation_call_kwargs,
    run_frozen_teacher_forward,
    run_spmd_distillation_step,
    streamed_distillation_loss,
    trust_region_distillation_loss,
)
from ..distillation_trainer._fn import chunked_distillation_loss, distillation_loss
from ..training_utils import make_assertions_and_get_sizes

_resolve_vocab_parallel_mesh = _db.resolve_vocab_parallel_mesh
_vocab_parallel_partition_manager = _db.vocab_parallel_partition_manager
_TRUST_REGION_UNIFORM_KEY = "_trust_region_acceptance_uniform"


def on_policy_distillation_step(
    student_state: EasyDeLState,
    batch: collections.abc.Mapping[str, jax.Array],
    teacher_state: EasyDeLState,
    loss_config: LossConfig | None = None,
    learning_rate_fn: optax.Schedule = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    temperature: float = 4.0,
    alpha: float = 0.9,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
    logits_chunk_size: int | None = None,
    beta: float | None = None,
    cakld_gamma: float | None = None,
    loss_top_k: int = 0,
    loss_add_tail: bool = False,
    distillation_mode: str = "divergence",
    trust_region_top_k: int = 64,
    trust_region_seed: int = 0,
    sampling_temperature: float | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run one on-policy distillation training or evaluation step."""
    scope_root = "easydel/trainer/on_policy_distillation/" + ("train_step" if is_training else "eval_step")
    with jax.named_scope(scope_root + "/prepare_batch"):
        _, minibatch_size, partition_spec = make_assertions_and_get_sizes(
            batch=batch,
            gradient_accumulation_steps=gradient_accumulation_steps if is_training else 1,
            batch_partition_spec=partition_spec,
        )
        batch = with_sharding_constraint(batch, partition_spec, mesh=student_state.model.mesh, ignore_mpmd=True)

    if distillation_mode not in ("divergence", "trust_region"):
        raise ValueError(f"`distillation_mode` must be 'divergence' or 'trust_region'; got {distillation_mode!r}.")
    use_trust_region = distillation_mode == "trust_region"
    if use_trust_region:
        if sampling_temperature is None or not float(sampling_temperature) > 0.0:
            raise ValueError(
                f"trust-region distillation needs positive `sampling_temperature`; got {sampling_temperature!r}."
            )
        key = jax.random.fold_in(jax.random.PRNGKey(int(trust_region_seed)), jnp.asarray(student_state.step, jnp.uint32))
        batch = {
            **batch,
            _TRUST_REGION_UNIFORM_KEY: with_sharding_constraint(
                jax.random.uniform(key, batch["input_ids"].shape[:2], jnp.float32),
                partition_spec,
                mesh=student_state.model.mesh,
                ignore_mpmd=True,
            ),
        }

    use_adv = beta is not None or cakld_gamma is not None or loss_top_k > 0 or loss_add_tail
    chunking = logits_chunk_size is not None and logits_chunk_size > 0
    use_chunked = chunking and not use_adv and not use_trust_region
    use_streamed = use_trust_region or (chunking and use_adv)
    use_hidden = use_chunked or use_streamed
    shift_tokens = bool(getattr(loss_config, "shift_tokens", True)) if loss_config is not None else True

    def loss_token_mass(_tree, minibatch):
        mask = minibatch.get("completion_mask")
        mask = minibatch["attention_mask"] if mask is None else mask
        return jnp.sum(mask[:, 1:] if shift_tokens else mask, dtype=jnp.float32)

    def loss_fn(tree, minibatch):
        if is_training and straight_through_emulator is not None:
            tree = straight_through_emulator(tree)
        module = student_state.merge(tree)
        input_ids, attention_mask, completion_mask = (
            minibatch["input_ids"],
            minibatch["attention_mask"],
            minibatch.get("completion_mask"),
        )
        fwd_batch = {"input_ids": input_ids, "attention_mask": attention_mask}
        teacher_out = run_frozen_teacher_forward(teacher_state, fwd_batch, use_chunked=use_hidden)
        student_out = module(
            **prepare_distillation_call_kwargs(module, fwd_batch, apply_lm_head=(False if use_hidden else None))
        )

        if use_streamed:
            s_proj, t_proj, seq_chunk = build_distillation_projections(
                module,
                teacher_state.model,
                int(logits_chunk_size) if chunking else None,
                prefer_sequence_chunks=_resolve_vocab_parallel_mesh(_vocab_parallel_partition_manager(module))
                is not None,
            )
            if use_trust_region:
                uniform = (
                    minibatch[_TRUST_REGION_UNIFORM_KEY][:, 1:] if shift_tokens else minibatch[_TRUST_REGION_UNIFORM_KEY]
                )
                total_loss, components = trust_region_distillation_loss(
                    student_out.last_hidden_state,
                    teacher_out["hidden_for_kl"],
                    s_proj,
                    t_proj,
                    input_ids,
                    attention_mask,
                    completion_mask,
                    temperature=float(sampling_temperature),
                    alpha=float(alpha),
                    top_k=int(trust_region_top_k),
                    acceptance_uniform=uniform,
                    shift_tokens=shift_tokens,
                    sequence_chunk_size=seq_chunk,
                )
            else:
                total_loss, components = streamed_distillation_loss(
                    student_out.last_hidden_state,
                    teacher_out["hidden_for_kl"],
                    s_proj,
                    t_proj,
                    attention_mask,
                    completion_mask,
                    temperature=temperature,
                    alpha=alpha,
                    beta=beta,
                    cakld_gamma=cakld_gamma,
                    loss_top_k=loss_top_k,
                    loss_add_tail=loss_add_tail,
                    shift_tokens=shift_tokens,
                    sequence_chunk_size=seq_chunk,
                )
        elif use_chunked:
            total_loss, components = chunked_distillation_loss(
                student_out.last_hidden_state,
                teacher_out["hidden_for_kl"],
                module.make_lm_head_fn(),
                teacher_state.model.make_lm_head_fn(),
                attention_mask,
                completion_mask,
                labels=None,
                use_hard_labels=False,
                temperature=temperature,
                alpha=alpha,
                chunk_size=int(logits_chunk_size),
                shift_tokens=shift_tokens,
            )
        else:
            total_loss, components = distillation_loss(
                student_out.logits,
                teacher_out["logits"],
                attention_mask,
                completion_mask,
                labels=None,
                use_hard_labels=False,
                temperature=temperature,
                alpha=alpha,
                beta=beta,
                cakld_gamma=cakld_gamma,
                loss_top_k=loss_top_k,
                loss_add_tail=loss_add_tail,
                shift_tokens=shift_tokens,
                partition_manager=_vocab_parallel_partition_manager(module),
            )
        return total_loss, LossMetrics(loss=total_loss, other_metrics={k: jnp.asarray(v) for k, v in components.items()})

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
        microbatch_weight_fn=loss_token_mass,
        pre_constrained=True,
        minibatch_size_override=minibatch_size,
    )
