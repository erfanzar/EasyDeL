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
"""GRPO replay-buffer trainer extension."""

from __future__ import annotations

import typing as tp

import jax
import numpy as np
from jax import numpy as jnp

from easydel.infra.sharding import replicated_named_sharding
from easydel.utils import Registry

from ..group_relative_policy_optimization import GRPOTrainer
from .replay_buffer import _ReplayBuffer


@Registry.register("trainer", ["grpo_with_replay_buffer", "grpo_replay_buffer"])
class GRPOWithReplayBufferTrainer(GRPOTrainer):
    """GRPO trainer variant that replaces flat rollout groups from replay.

    Groups with non-zero advantage variance are stored in a host-side
    score-prioritized buffer. Later groups with flat advantages can be replaced
    with sampled buffered groups of compatible tensor shape.
    """

    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        """Initialize GRPO and attach a bounded host replay buffer.

        The constructor accepts the same positional/keyword contract as
        ``GRPOTrainer``. ``arguments`` is inspected before delegation only to
        recover ``replay_buffer_size`` and ``seed``; model setup, reward setup,
        tokenizer handling, and eSurge generation remain owned by the base GRPO
        trainer. After base initialization, ``self.replay_buffer`` holds
        score-prioritized rollout groups and is inert when capacity is zero.
        """
        arguments = kwargs.get("arguments")
        if arguments is None and args:
            arguments = args[0]
        super().__init__(*args, **kwargs)
        replay_buffer_size = int(getattr(arguments, "replay_buffer_size", 0) or 0)
        raw_seed = getattr(arguments, "seed", None)
        # Deterministic fallback avoids multi-host replay divergence when seed is unset.
        replay_seed = 0 if raw_seed is None else int(raw_seed)
        self.replay_buffer = _ReplayBuffer(replay_buffer_size, seed=replay_seed)

    def _should_compute_old_per_token_logps(
        self,
        *,
        is_train: bool,
        needs_dppo: bool,
        needs_esurge_correction: bool,
        needs_off_policy_mask: bool,
    ) -> bool:
        """Always snapshot behavior log-probs when the replay buffer is active.

        Replayed groups can be trained on many steps after generation even when
        ``num_iterations == 1``; carrying ``old_per_token_logps`` ensures
        PPO/GRPO clipping stays active on off-policy replayed groups.
        """
        replay_buffer = getattr(self, "replay_buffer", None)
        if is_train and replay_buffer is not None and replay_buffer.max_size > 0:
            return True
        return super()._should_compute_old_per_token_logps(
            is_train=is_train,
            needs_dppo=needs_dppo,
            needs_esurge_correction=needs_esurge_correction,
            needs_off_policy_mask=needs_off_policy_mask,
        )

    @staticmethod
    def _to_host_array(value: tp.Any) -> tp.Any:
        """Move accelerator arrays onto host memory so the replay buffer does not pin HBM."""
        if isinstance(value, jax.Array):
            return np.asarray(jax.device_get(value)).copy()
        if isinstance(value, np.ndarray):
            return value.copy()
        return value

    @staticmethod
    def _to_batch_array(value: tp.Any, template: tp.Any) -> tp.Any:
        """Convert a host-buffered replay tensor back to match the active batch array type."""
        if isinstance(template, jax.Array) and not isinstance(value, jax.Array):
            host = np.asarray(value)
            sharding = getattr(template, "sharding", None)
            mesh = getattr(sharding, "mesh", None)
            if mesh is not None and not getattr(mesh, "empty", False):
                target = replicated_named_sharding(mesh)
                return jax.make_array_from_callback(host.shape, target, lambda index: host[index])
            return jnp.asarray(host)
        return value

    @staticmethod
    def _pad_sequence_axis(array: jax.Array, target_length: int, *, value: float | int, left: bool) -> jax.Array:
        """Pad or truncate axis 1 to ``target_length`` for replayed tensors.

        Prompt tensors are left-padded to preserve suffix-aligned prompts, while
        completion tensors are right-padded to preserve generated token order.
        When a replayed tensor is longer than the active batch shape, the same
        side convention is used for truncation.
        """
        current_length = int(array.shape[1])
        if current_length == target_length:
            return array
        if current_length > target_length:
            return array[:, current_length - target_length :] if left else array[:, :target_length]
        delta = target_length - current_length
        pad_width = [(0, 0), (delta, 0) if left else (0, delta), *[(0, 0)] * (array.ndim - 2)]
        return jnp.pad(array, tuple(pad_width), constant_values=value)

    def _replay_known_batch_keys(self) -> set[str]:
        """Return model-batch keys known to be safe for replay substitution.

        Replay replacement only runs when every key in the current model batch
        is listed here. That prevents silently dropping or incorrectly slicing
        future side tensors introduced by other GRPO extensions.
        """
        return {
            "advantages",
            "behavior_parity_gate",
            "behavior_per_token_logps",
            "completion_ids",
            "completion_mask",
            "completion_attention_mask",
            "difficulty_weights",
            "importance_sampling_ratio",
            "num_items_in_batch",
            "old_per_token_logps",
            "prompt_ids",
            "prompt_mask",
            "ref_per_token_logps",
            "sampling_per_token_logps",
        }

    def _apply_replay_buffer(
        self,
        model_batch: dict[str, jax.Array],
    ) -> tuple[dict[str, jax.Array], dict[str, float | int]]:
        """Store useful rollout groups and replace flat groups from replay.

        The method keeps replay strictly local to known GRPO tensors. If a batch
        carries additional keys, it skips replacement rather than guessing how
        those side tensors should be sliced or padded.
        """
        replay_buffer = getattr(self, "replay_buffer", None)
        if replay_buffer is None or replay_buffer.max_size <= 0:
            return model_batch, {"replay_buffer_size": 0, "replay_groups_added": 0, "replay_groups_replaced": 0}

        unsupported_keys = set(model_batch) - self._replay_known_batch_keys()
        if unsupported_keys:
            return model_batch, {
                "replay_buffer_size": len(replay_buffer),
                "replay_groups_added": 0,
                "replay_groups_replaced": 0,
                "replay_skipped_unsupported_keys": 1,
            }

        prompt_ids = model_batch["prompt_ids"]
        completion_ids = model_batch["completion_ids"]
        num_groups = int(prompt_ids.shape[0])
        num_generations = int(getattr(self.arguments, "num_generations", 0) or getattr(self, "num_generations", 0) or 0)
        if num_groups <= 0 or num_generations <= 0 or int(completion_ids.shape[0]) != num_groups * num_generations:
            return model_batch, {
                "replay_buffer_size": len(replay_buffer),
                "replay_groups_added": 0,
                "replay_groups_replaced": 0,
                "replay_skipped_shape_mismatch": 1,
            }

        # Batches without ``completion_attention_mask`` fall back to the policy-loss mask for
        # attention. GRPO's separate observation-aware mask is kept in storage and replacement
        # so replay never hides tool observations.
        model_batch = dict(model_batch)
        model_batch.setdefault("completion_attention_mask", model_batch["completion_mask"])
        advantages = model_batch["advantages"]
        host_adv = np.asarray(jax.device_get(advantages), dtype=np.float32)
        host_mask = np.asarray(jax.device_get(model_batch["completion_mask"]))
        active_rows = np.any(host_mask > 0, axis=-1)
        active_groups = active_rows.reshape(num_groups, num_generations)
        group_has_active = np.any(active_groups, axis=1)
        adv_groups_np = host_adv.reshape(num_groups, num_generations, *host_adv.shape[1:])
        live_adv_groups_np = np.where(
            active_groups.reshape((num_groups, num_generations) + (1,) * (adv_groups_np.ndim - 2)),
            adv_groups_np,
            0.0,
        )
        live_magnitude = np.max(np.abs(live_adv_groups_np).reshape(num_groups, -1), axis=1)
        live_finite = np.all(np.isfinite(live_adv_groups_np).reshape(num_groups, -1), axis=1)
        has_variance = (live_magnitude > 1e-8) & group_has_active & live_finite

        # Collect informative groups from the current batch first, then sample replacements
        # from *prior* replay entries before inserting current groups so flat slots are never
        # filled with duplicates of another group already present in the same batch.
        new_replay_entries: list[tuple[float, dict[str, np.ndarray]]] = []
        for group_index, keep_group in enumerate(has_variance):
            if not keep_group:
                continue
            start = group_index * num_generations
            end = start + num_generations
            group_live_adv = live_adv_groups_np[group_index]
            score = float(np.sum(np.abs(group_live_adv)) * (np.std(group_live_adv.astype(np.float32)) + 1e-8))
            if not np.isfinite(score) or score <= 0.0:
                continue
            replay_group = {
                "advantages": self._to_host_array(advantages[start:end]),
                "completion_ids": self._to_host_array(model_batch["completion_ids"][start:end]),
                "completion_mask": self._to_host_array(model_batch["completion_mask"][start:end]),
                "completion_attention_mask": self._to_host_array(model_batch["completion_attention_mask"][start:end]),
                "prompt_ids": self._to_host_array(model_batch["prompt_ids"][group_index : group_index + 1]),
                "prompt_mask": self._to_host_array(model_batch["prompt_mask"][group_index : group_index + 1]),
            }
            for key in (
                "behavior_per_token_logps",
                "difficulty_weights",
                "importance_sampling_ratio",
                "old_per_token_logps",
                "ref_per_token_logps",
                "sampling_per_token_logps",
            ):
                if key in model_batch and model_batch[key] is not None:
                    replay_group[key] = self._to_host_array(model_batch[key][start:end])
            new_replay_entries.append((score, replay_group))

        replace_group_indices = [int(index) for index, keep_group in enumerate(has_variance) if not keep_group]
        sampled_groups = replay_buffer.sample(len(replace_group_indices))

        # Now insert current batch's informative groups into the buffer for future steps.
        added = 0
        for score, replay_group in new_replay_entries:
            replay_buffer.add(score, replay_group)
            added += 1

        required_side_keys = tuple(
            key
            for key in (
                "behavior_per_token_logps",
                "importance_sampling_ratio",
                "old_per_token_logps",
                "ref_per_token_logps",
                "sampling_per_token_logps",
            )
            if model_batch.get(key) is not None
        )
        compatible_pairs = [
            (group_index, sampled_group)
            for group_index, sampled_group in zip(replace_group_indices, sampled_groups, strict=False)
            if all(key in sampled_group for key in required_side_keys)
        ]
        if not compatible_pairs:
            return model_batch, {
                "replay_buffer_size": len(replay_buffer),
                "replay_groups_added": added,
                "replay_groups_replaced": 0,
            }
        compatible_groups = [group for _, group in compatible_pairs]

        updated_batch = dict(model_batch)
        # Missing weights mean one, including when a discarded group is replaced.
        if updated_batch.get("difficulty_weights") is None and any(
            "difficulty_weights" in g for g in compatible_groups
        ):
            updated_batch["difficulty_weights"] = self._to_batch_array(
                np.ones((model_batch["completion_ids"].shape[0],), dtype=np.float32),
                model_batch["completion_ids"],
            )
        pad_token_id = int(getattr(self, "_pad_token_id", 0) or 0)
        target_prompt_len = max(
            int(updated_batch["prompt_ids"].shape[1]),
            *(int(group["prompt_ids"].shape[1]) for group in compatible_groups),
        )
        target_completion_len = max(
            int(updated_batch["completion_ids"].shape[1]),
            *(int(group["completion_ids"].shape[1]) for group in compatible_groups),
        )
        updated_batch["prompt_ids"] = self._pad_sequence_axis(
            updated_batch["prompt_ids"], target_prompt_len, value=pad_token_id, left=True
        )
        updated_batch["prompt_mask"] = self._pad_sequence_axis(
            updated_batch["prompt_mask"], target_prompt_len, value=0, left=True
        )
        # Sequence corrections are [batch, 1] broadcast weights, not token
        # sequences. Keep their singleton axis for both live and replayed rows.
        # Use the configured granularity rather than shape alone: a one-token
        # rollout can also carry a [batch, 1] token-level correction.
        sequence_correction = getattr(self.arguments, "esurge_importance_sampling_mode", "token_truncate").startswith(
            "sequence_"
        )
        for key, value in list(updated_batch.items()):
            if key == "importance_sampling_ratio" and sequence_correction:
                continue
            if value is not None and key in {
                "behavior_per_token_logps",
                "completion_ids",
                "completion_mask",
                "completion_attention_mask",
                "importance_sampling_ratio",
                "old_per_token_logps",
                "ref_per_token_logps",
                "sampling_per_token_logps",
            }:
                if key == "completion_ids":
                    pad_value: float | int = pad_token_id
                elif key == "importance_sampling_ratio":
                    pad_value = 1.0
                else:
                    pad_value = 0
                updated_batch[key] = self._pad_sequence_axis(value, target_completion_len, value=pad_value, left=False)

        replaced = 0
        for group_index, sampled_group in compatible_pairs:
            start = group_index * num_generations
            end = start + num_generations
            sampled_prompt_ids = self._pad_sequence_axis(
                self._to_batch_array(sampled_group["prompt_ids"], updated_batch["prompt_ids"]),
                target_prompt_len,
                value=pad_token_id,
                left=True,
            )
            sampled_prompt_mask = self._pad_sequence_axis(
                self._to_batch_array(sampled_group["prompt_mask"], updated_batch["prompt_mask"]),
                target_prompt_len,
                value=0,
                left=True,
            )
            sampled_completion_ids = self._pad_sequence_axis(
                self._to_batch_array(sampled_group["completion_ids"], updated_batch["completion_ids"]),
                target_completion_len,
                value=pad_token_id,
                left=False,
            )
            sampled_completion_mask = self._pad_sequence_axis(
                self._to_batch_array(sampled_group["completion_mask"], updated_batch["completion_mask"]),
                target_completion_len,
                value=0,
                left=False,
            )
            sampled_attention_mask = self._pad_sequence_axis(
                self._to_batch_array(
                    sampled_group.get("completion_attention_mask", sampled_group["completion_mask"]),
                    updated_batch["completion_attention_mask"],
                ),
                target_completion_len,
                value=0,
                left=False,
            )
            updated_batch["prompt_ids"] = (
                updated_batch["prompt_ids"].at[group_index : group_index + 1].set(sampled_prompt_ids)
            )
            updated_batch["prompt_mask"] = (
                updated_batch["prompt_mask"].at[group_index : group_index + 1].set(sampled_prompt_mask)
            )
            updated_batch["completion_ids"] = updated_batch["completion_ids"].at[start:end].set(sampled_completion_ids)
            updated_batch["completion_mask"] = (
                updated_batch["completion_mask"].at[start:end].set(sampled_completion_mask)
            )
            updated_batch["completion_attention_mask"] = (
                updated_batch["completion_attention_mask"].at[start:end].set(sampled_attention_mask)
            )
            sampled_advantages = self._to_batch_array(sampled_group["advantages"], updated_batch["advantages"])
            updated_batch["advantages"] = (
                updated_batch["advantages"]
                .at[start:end]
                .set(sampled_advantages.reshape(updated_batch["advantages"][start:end].shape))
            )
            for key in (
                "behavior_per_token_logps",
                "difficulty_weights",
                "importance_sampling_ratio",
                "old_per_token_logps",
                "ref_per_token_logps",
                "sampling_per_token_logps",
            ):
                if key == "difficulty_weights" and key not in sampled_group and updated_batch.get(key) is not None:
                    updated_batch[key] = updated_batch[key].at[start:end].set(1.0)
                if updated_batch.get(key) is None or key not in sampled_group:
                    continue
                sampled_value = self._to_batch_array(sampled_group[key], updated_batch[key])
                if key in {
                    "behavior_per_token_logps",
                    "importance_sampling_ratio",
                    "old_per_token_logps",
                    "ref_per_token_logps",
                    "sampling_per_token_logps",
                }:
                    if key != "importance_sampling_ratio" or not sequence_correction:
                        sampled_pad_value = 1.0 if key == "importance_sampling_ratio" else 0.0
                        sampled_value = self._pad_sequence_axis(
                            sampled_value, target_completion_len, value=sampled_pad_value, left=False
                        )
                updated_batch[key] = (
                    updated_batch[key].at[start:end].set(sampled_value.reshape(updated_batch[key][start:end].shape))
                )
            replaced += 1

        updated_batch["num_items_in_batch"] = jnp.sum(updated_batch["completion_mask"])
        return updated_batch, {
            "replay_buffer_size": len(replay_buffer),
            "replay_groups_added": added,
            "replay_groups_replaced": replaced,
        }

    def _store_buffered_grpo_batch(
        self,
        model_batch: dict[str, jax.Array],
        metrics: dict[str, float | int | str],
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        """Apply replay-buffer substitution before normal GRPO batch buffering.

        When executing on an async background rollout worker, replay admission
        is deferred to :meth:`_on_async_rollout_admitted` on the learner thread
        so stale-dropped rollouts never pollute ``self.replay_buffer``.
        """
        if bool(getattr(self, "_is_async_rollout_worker_thread", False)):
            return super()._store_buffered_grpo_batch(model_batch, metrics)
        model_batch, replay_metrics = self._apply_replay_buffer(model_batch)
        if replay_metrics["replay_groups_replaced"]:
            model_batch = self._refresh_cached_reference(model_batch)
        merged_metrics = {**metrics, **replay_metrics}
        return super()._store_buffered_grpo_batch(model_batch, merged_metrics)

    def _on_async_rollout_admitted(self, rollout):
        """Apply replay admission and substitution on the learner thread after staleness admission."""
        steps_per_generation = max(1, int(getattr(self, "steps_per_generation", 1) or 1))
        num_iterations = max(1, int(getattr(self, "num_iterations", 1) or 1))
        minibatches = list(getattr(rollout, "minibatches", (rollout.batch,)))
        distinct_count = min(steps_per_generation, len(minibatches))
        updated_chunks: list[dict[str, jax.Array]] = []
        total_added = 0
        total_replaced = 0
        last_replay_metrics: dict[str, float | int] = {}
        for chunk in minibatches[:distinct_count]:
            updated_chunk, replay_metrics = self._apply_replay_buffer(dict(chunk))
            if replay_metrics.get("replay_groups_replaced"):
                updated_chunk = self._refresh_cached_reference(updated_chunk)
            updated_chunks.append(updated_chunk)
            total_added += int(replay_metrics.get("replay_groups_added", 0))
            total_replaced += int(replay_metrics.get("replay_groups_replaced", 0))
            last_replay_metrics = replay_metrics
        rebuilt_schedule = (
            tuple(dict(chunk) for _ in range(num_iterations) for chunk in updated_chunks)
            if len(minibatches) > 1
            else tuple(updated_chunks)
        )
        merged_infos = dict(rollout.informations)
        merged_infos.update(last_replay_metrics)
        merged_infos["replay_groups_added"] = total_added
        merged_infos["replay_groups_replaced"] = total_replaced
        return type(rollout)(
            batch=rebuilt_schedule[0],
            informations=merged_infos,
            produced_at_step=rollout.produced_at_step,
            preprocessing_time=rollout.preprocessing_time,
            minibatches=rebuilt_schedule,
        )
