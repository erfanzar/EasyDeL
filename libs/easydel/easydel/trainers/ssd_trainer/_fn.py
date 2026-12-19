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
"""SSD eSurge self-distillation step function."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossConfig, LossMetrics

from .._distillation_base import run_spmd_distillation_step
from ..group_relative_policy_optimization._fn import get_per_token_logps


def ssd_step(
    state: EasyDeLState,
    batch: tp.Mapping[str, jax.Array],
    loss_config: LossConfig | None = None,
    learning_rate_fn: tp.Callable[[jax.Array], jax.Array] | None = None,
    partition_spec: PartitionSpec | None = None,
    gradient_accumulation_steps: int = 1,
    is_training: bool = True,
    logprob_vocab_chunk_size: int | None = None,
    straight_through_emulator: tp.Callable[[tp.Any], tp.Any] | None = None,
) -> tuple[EasyDeLState, LossMetrics] | LossMetrics:
    """Run an SSD cross-entropy step on eSurge-generated completions."""
    scope_root = "easydel/trainer/ssd/" + ("train_step" if is_training else "eval_step")

    def loss_fn(tree, minibatch):
        if is_training and straight_through_emulator is not None:
            with jax.named_scope(scope_root + "/loss_fn/straight_through_emulator"):
                tree = straight_through_emulator(tree)
        with jax.named_scope(scope_root + "/loss_fn/merge_state"):
            module = state.merge(tree)

        prompt_ids, prompt_mask = minibatch["prompt_ids"], minibatch["prompt_mask"]
        completion_ids, completion_mask = minibatch["completion_ids"], minibatch["completion_mask"]
        per_token_logps = get_per_token_logps(
            module,
            jnp.concatenate([prompt_ids, completion_ids], axis=1),
            jnp.concatenate([prompt_mask, completion_mask], axis=1),
            prompt_ids.shape[-1],
            logprob_vocab_chunk_size=logprob_vocab_chunk_size,
        )
        mask_f32 = completion_mask.astype(jnp.float32)
        token_count = jnp.sum(mask_f32)
        loss = -jnp.sum(per_token_logps.astype(jnp.float32) * mask_f32) / jnp.maximum(token_count, 1.0)
        return loss, LossMetrics(
            loss=loss,
            accuracy=1,
            other_metrics={"ssd/cross_entropy_loss": loss, "ssd/active_token_count": token_count},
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
        microbatch_weight_fn=lambda _t, mb: jnp.sum(mb["completion_mask"].astype(jnp.float32)),
    )
