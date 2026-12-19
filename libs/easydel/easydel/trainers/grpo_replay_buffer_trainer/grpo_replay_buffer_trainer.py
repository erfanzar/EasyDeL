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

_OPTIONAL_REPLAY_KEYS = (
    "behavior_per_token_logps",
    "difficulty_weights",
    "importance_sampling_ratio",
    "old_per_token_logps",
    "ref_per_token_logps",
    "sampling_per_token_logps",
)
_COMPLETION_SEQ_KEYS = frozenset(
    {
        "behavior_per_token_logps",
        "completion_ids",
        "completion_mask",
        "completion_attention_mask",
        "importance_sampling_ratio",
        "old_per_token_logps",
        "ref_per_token_logps",
        "sampling_per_token_logps",
    }
)


@Registry.register("trainer", ["grpo_with_replay_buffer", "grpo_replay_buffer"])
class GRPOWithReplayBufferTrainer(GRPOTrainer):
    """GRPO trainer variant that stores non-flat rollout groups and replaces flat groups from replay."""

    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        arguments = kwargs.get("arguments", args[0] if args else None)
        super().__init__(*args, **kwargs)
        buf_size = int(getattr(arguments, "replay_buffer_size", 0) or 0)
        raw_seed = getattr(arguments, "seed", None)
        self.replay_buffer = _ReplayBuffer(buf_size, seed=0 if raw_seed is None else int(raw_seed))

    def _should_compute_old_per_token_logps(
        self,
        *,
        is_train: bool,
        needs_dppo: bool,
        needs_esurge_correction: bool,
        needs_off_policy_mask: bool,
    ) -> bool:
        buf = getattr(self, "replay_buffer", None)
        if is_train and buf is not None and buf.max_size > 0:
            return True
        return super()._should_compute_old_per_token_logps(
            is_train=is_train,
            needs_dppo=needs_dppo,
            needs_esurge_correction=needs_esurge_correction,
            needs_off_policy_mask=needs_off_policy_mask,
        )

    @staticmethod
    def _to_host_array(value: tp.Any) -> tp.Any:
        if isinstance(value, jax.Array):
            return np.asarray(jax.device_get(value)).copy()
        return value.copy() if isinstance(value, np.ndarray) else value

    @staticmethod
    def _to_batch_array(value: tp.Any, template: tp.Any) -> tp.Any:
        if isinstance(template, jax.Array) and not isinstance(value, jax.Array):
            host = np.asarray(value)
            mesh = getattr(getattr(template, "sharding", None), "mesh", None)
            if mesh is not None and not getattr(mesh, "empty", False):
                return jax.make_array_from_callback(host.shape, replicated_named_sharding(mesh), lambda idx: host[idx])
            return jnp.asarray(host)
        return value

    @staticmethod
    def _pad_sequence_axis(array: jax.Array, target_length: int, *, value: float | int, left: bool) -> jax.Array:
        cur = int(array.shape[1])
        if cur == target_length:
            return array
        if cur > target_length:
            return array[:, cur - target_length :] if left else array[:, :target_length]
        delta = target_length - cur
        return jnp.pad(
            array, ((0, 0), (delta, 0) if left else (0, delta), *[(0, 0)] * (array.ndim - 2)), constant_values=value
        )

    def _replay_known_batch_keys(self) -> set[str]:
        return {
            "advantages",
            "behavior_parity_gate",
            "difficulty_weights",
            "num_items_in_batch",
            "prompt_ids",
            "prompt_mask",
            *_COMPLETION_SEQ_KEYS,
        }

    def _apply_replay_buffer(
        self, model_batch: dict[str, jax.Array]
    ) -> tuple[dict[str, jax.Array], dict[str, float | int]]:
        buf = getattr(self, "replay_buffer", None)
        if buf is None or buf.max_size <= 0:
            return model_batch, {"replay_buffer_size": 0, "replay_groups_added": 0, "replay_groups_replaced": 0}
        if set(model_batch) - self._replay_known_batch_keys():
            return model_batch, {
                "replay_buffer_size": len(buf),
                "replay_groups_added": 0,
                "replay_groups_replaced": 0,
                "replay_skipped_unsupported_keys": 1,
            }

        num_groups = int(model_batch["prompt_ids"].shape[0])
        num_gens = int(getattr(self.arguments, "num_generations", 0) or getattr(self, "num_generations", 0) or 0)
        if num_groups <= 0 or num_gens <= 0 or int(model_batch["completion_ids"].shape[0]) != num_groups * num_gens:
            return model_batch, {
                "replay_buffer_size": len(buf),
                "replay_groups_added": 0,
                "replay_groups_replaced": 0,
                "replay_skipped_shape_mismatch": 1,
            }

        model_batch = dict(model_batch)
        model_batch.setdefault("completion_attention_mask", model_batch["completion_mask"])
        adv = model_batch["advantages"]
        adv_groups = adv.reshape(num_groups, num_gens, *adv.shape[1:])
        has_var = np.asarray(
            jax.device_get(jnp.max(jnp.abs(adv_groups).reshape(num_groups, -1), axis=1) > 1e-8), dtype=bool
        )
        added = 0
        for g_idx, keep in enumerate(has_var):
            if not keep:
                continue
            s, e = g_idx * num_gens, (g_idx + 1) * num_gens
            g_adv = adv_groups[g_idx]
            score = float(jax.device_get(jnp.sum(jnp.abs(g_adv)) * (jnp.std(g_adv.astype(jnp.float32)) + 1e-8)))
            entry = {
                "advantages": self._to_host_array(g_adv),
                "prompt_ids": self._to_host_array(model_batch["prompt_ids"][g_idx : g_idx + 1]),
                "prompt_mask": self._to_host_array(model_batch["prompt_mask"][g_idx : g_idx + 1]),
                "completion_ids": self._to_host_array(model_batch["completion_ids"][s:e]),
                "completion_mask": self._to_host_array(model_batch["completion_mask"][s:e]),
                "completion_attention_mask": self._to_host_array(model_batch["completion_attention_mask"][s:e]),
            }
            for k in _OPTIONAL_REPLAY_KEYS:
                if model_batch.get(k) is not None:
                    entry[k] = self._to_host_array(model_batch[k][s:e])
            buf.add(score, entry)
            added += 1

        replace_idxs = [int(i) for i, keep in enumerate(has_var) if not keep]
        sampled = buf.sample(len(replace_idxs))
        if not sampled:
            return model_batch, {
                "replay_buffer_size": len(buf),
                "replay_groups_added": added,
                "replay_groups_replaced": 0,
            }

        updated = dict(model_batch)
        if updated.get("difficulty_weights") is None and any("difficulty_weights" in g for g in sampled):
            updated["difficulty_weights"] = self._to_batch_array(
                np.ones((model_batch["completion_ids"].shape[0],), dtype=np.float32), model_batch["completion_ids"]
            )
        pad_id = int(getattr(self, "_pad_token_id", 0) or 0)
        tgt_p = max(int(updated["prompt_ids"].shape[1]), *(int(g["prompt_ids"].shape[1]) for g in sampled))
        tgt_c = max(int(updated["completion_ids"].shape[1]), *(int(g["completion_ids"].shape[1]) for g in sampled))
        seq_corr = getattr(self.arguments, "esurge_importance_sampling_mode", "token_truncate").startswith("sequence_")

        def _pad_val(key: str) -> float | int:
            return (
                pad_id if key in {"prompt_ids", "completion_ids"} else (1.0 if key == "importance_sampling_ratio" else 0)
            )

        for k in ("prompt_ids", "prompt_mask"):
            updated[k] = self._pad_sequence_axis(updated[k], tgt_p, value=_pad_val(k), left=True)
        for k, v in list(updated.items()):
            if v is not None and k in _COMPLETION_SEQ_KEYS and not (k == "importance_sampling_ratio" and seq_corr):
                updated[k] = self._pad_sequence_axis(v, tgt_c, value=_pad_val(k), left=False)

        replaced = 0
        for g_idx, sg in zip(replace_idxs, sampled, strict=False):
            s, e = g_idx * num_gens, (g_idx + 1) * num_gens
            for k in ("prompt_ids", "prompt_mask"):
                arr = self._pad_sequence_axis(
                    self._to_batch_array(sg[k], updated[k]), tgt_p, value=_pad_val(k), left=True
                )
                updated[k] = updated[k].at[g_idx : g_idx + 1].set(arr)
            for k in ("completion_ids", "completion_mask", "completion_attention_mask"):
                src = sg.get(k, sg["completion_mask"]) if k == "completion_attention_mask" else sg[k]
                arr = self._pad_sequence_axis(
                    self._to_batch_array(src, updated[k]), tgt_c, value=_pad_val(k), left=False
                )
                updated[k] = updated[k].at[s:e].set(arr)
            s_adv = self._to_batch_array(sg["advantages"], updated["advantages"])
            updated["advantages"] = updated["advantages"].at[s:e].set(s_adv.reshape(updated["advantages"][s:e].shape))
            for k in _OPTIONAL_REPLAY_KEYS:
                if k == "difficulty_weights" and k not in sg and updated.get(k) is not None:
                    updated[k] = updated[k].at[s:e].set(1.0)
                if updated.get(k) is None or k not in sg:
                    continue
                sv = self._to_batch_array(sg[k], updated[k])
                if k in _COMPLETION_SEQ_KEYS and not (k == "importance_sampling_ratio" and seq_corr):
                    sv = self._pad_sequence_axis(sv, tgt_c, value=_pad_val(k), left=False)
                updated[k] = updated[k].at[s:e].set(sv.reshape(updated[k][s:e].shape))
            replaced += 1

        updated["num_items_in_batch"] = jnp.sum(updated["completion_mask"])
        return updated, {
            "replay_buffer_size": len(buf),
            "replay_groups_added": added,
            "replay_groups_replaced": replaced,
        }

    def _store_buffered_grpo_batch(
        self, model_batch: dict[str, jax.Array], metrics: dict[str, float | int | str]
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        model_batch, replay_metrics = self._apply_replay_buffer(model_batch)
        if replay_metrics["replay_groups_replaced"]:
            model_batch = self._refresh_cached_reference(model_batch)
        return super()._store_buffered_grpo_batch(model_batch, {**metrics, **replay_metrics})
