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
"""PAPO objective shaping for GRPO rollouts."""

from __future__ import annotations

import typing as tp

import jax
from jax import numpy as jnp

from easydel.infra.base_state import EasyDeLState
from easydel.utils import Registry

from ..group_relative_policy_optimization import GRPOTrainer
from ..metrics import _host_mean_float, _host_scalar_float
from .papo_config import PAPOConfig


@Registry.register("trainer", "papo")
class PAPOTrainer(GRPOTrainer):
    """PAPO trainer applying token-level objective masking and perception/DER reward shaping over GRPO."""

    arguments: PAPOConfig
    _required_config = PAPOConfig
    _papo_reward_keys = (
        ("papo_perception_reward", "perception_reward", "perception_rewards"),
        ("papo_der_reward1", "der_reward1", "der_rewards1"),
        ("papo_der_reward2", "der_reward2", "der_rewards2"),
    )

    def _papo_weights(self) -> tuple[tuple[str, float], ...]:
        return (
            ("perception", self.arguments.perception_loss_weight),
            ("der1", self.arguments.der_loss_weight1),
            ("der2", self.arguments.der_loss_weight2),
        )

    def _extract_papo_reward_columns(self, batch: tp.Mapping[str, object]) -> dict[str, object]:
        cols: dict[str, object] = {}
        for name, aliases in zip(("perception", "der1", "der2"), self._papo_reward_keys, strict=True):
            for key in aliases:
                if key in batch:
                    cols[name] = batch[key]
                    break
        return cols

    def _papo_objective_mask(self, completion_mask: jax.Array, *, step: int | None = None) -> jax.Array:
        ratio = float(self.arguments.mask_ratio)
        if ratio <= 0.0:
            return completion_mask
        if ratio >= 1.0:
            return jnp.zeros_like(completion_mask)
        pos = jnp.arange(completion_mask.shape[1], dtype=jnp.int32)[None, :]
        active_len = jnp.maximum(jnp.sum(completion_mask, axis=1, keepdims=True), 1)
        mtype = self.arguments.mask_type
        if mtype == "prefix":
            keep = pos >= jnp.floor(active_len * ratio).astype(jnp.int32)
        elif mtype == "suffix":
            keep = pos < jnp.ceil(active_len * (1.0 - ratio)).astype(jnp.int32)
        elif mtype == "alternate":
            pf = pos.astype(jnp.float32)
            keep = ~(jnp.floor((pf + 1.0) * ratio) > jnp.floor(pf * ratio))
        else:
            if step is None:
                step = int(getattr(self, "_papo_mask_step", 0))
                self._papo_mask_step = step + 1
            key = jax.random.fold_in(jax.random.PRNGKey(int(getattr(self.arguments, "seed", 0) or 0)), int(step))
            keep = jax.random.uniform(key, shape=completion_mask.shape, dtype=jnp.float32) >= ratio
        return completion_mask * keep.astype(completion_mask.dtype)

    def _has_independent_advantages(self) -> bool:
        pending = getattr(self, "_papo_pending_shaping", None)
        return pending is not None and any(k in pending[0] and w != 0 for k, w in self._papo_weights())

    def _apply_papo_reward_columns(
        self, model_batch: dict[str, jax.Array], reward_columns: dict[str, object], local_prompt_count: int
    ) -> tuple[dict[str, jax.Array], dict[str, float | int]]:
        if not reward_columns:
            return model_batch, {"papo/reward_columns": 0}
        n_p, n_c = int(model_batch["prompt_ids"].shape[0]), int(model_batch["completion_ids"].shape[0])
        gen_factor = max(n_c // max(n_p, 1), 1)
        delta = jnp.zeros((n_c,), dtype=jnp.float32)
        metrics: dict[str, float | int] = {"papo/reward_columns": 0}
        for name, weight in self._papo_weights():
            if (val := reward_columns.get(name)) is None or weight == 0.0:
                continue
            r = jnp.asarray(val, dtype=jnp.float32).reshape(-1)
            if local_prompt_count != n_p and r.shape[0] in (local_prompt_count, local_prompt_count * gen_factor):
                r = self._all_gather(r)
            if r.shape[0] == n_p:
                r = r.repeat(gen_factor, axis=0)
            if r.shape[0] != n_c:
                metrics[f"papo/{name}_reward_skipped_shape_mismatch"] = 1
                continue
            delta = delta + float(weight) * r
            metrics[f"papo/{name}_reward_mean"] = _host_mean_float(r)
            metrics["papo/reward_columns"] += 1
        if metrics["papo/reward_columns"] == 0:
            return model_batch, metrics
        adv = model_batch["advantages"]
        return {**model_batch, "advantages": adv + delta.reshape(adv.shape)}, metrics

    def _apply_papo_objective_shaping(
        self, model_batch: dict[str, jax.Array], reward_columns: dict[str, object], local_prompt_count: int
    ) -> tuple[dict[str, jax.Array], dict[str, float | int]]:
        orig_mask = model_batch["completion_mask"]
        shaped = self._papo_objective_mask(orig_mask)
        model_batch = {
            **model_batch,
            "completion_mask": shaped,
            "completion_attention_mask": model_batch.get("completion_attention_mask", orig_mask),
            "num_items_in_batch": jnp.sum(shaped),
        }
        model_batch, r_metrics = self._apply_papo_reward_columns(model_batch, reward_columns, local_prompt_count)
        return model_batch, {
            "papo/mask_ratio": float(self.arguments.mask_ratio),
            "papo/kept_token_fraction": _host_scalar_float(jnp.sum(shaped) / jnp.maximum(jnp.sum(orig_mask), 1)),
            **r_metrics,
        }

    def _store_buffered_grpo_batch(
        self, model_batch: dict[str, jax.Array], metrics: dict[str, float | int | str]
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        if (pending := getattr(self, "_papo_pending_shaping", None)) is not None:
            self._papo_pending_shaping = None
            self._papo_shaped_in_store = True
            model_batch, papo_m = self._apply_papo_objective_shaping(model_batch, *pending)
            metrics = {**metrics, **papo_m}
        return super()._store_buffered_grpo_batch(model_batch, metrics)

    def _preprocess_batch_input(
        self, state: EasyDeLState, batch: dict[str, jax.Array], is_train: bool
    ) -> tuple[dict[str, jax.Array], dict[str, float | int | str]]:
        if is_train and getattr(self, "_buffered_grpo_remaining", 0) > 0:
            return super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        batch = self._apply_user_data_collator(batch)
        reward_cols = self._extract_papo_reward_columns(batch)
        local_p = int(batch["input_ids"].shape[0])
        self._papo_pending_shaping = (reward_cols, local_p)
        self._papo_shaped_in_store = False
        try:
            model_batch, metrics = super()._preprocess_batch_input(state=state, batch=batch, is_train=is_train)
        finally:
            self._papo_pending_shaping = None
        if not self._papo_shaped_in_store:
            model_batch, papo_m = self._apply_papo_objective_shaping(model_batch, reward_cols, local_p)
            metrics = {**metrics, **papo_m}
            if is_train and getattr(self, "_buffered_grpo_remaining", 0) > 0:
                self._buffered_grpo_batch = (dict(model_batch), dict(metrics))
                if isinstance(getattr(self, "_buffered_grpo_queue", None), list) and self._buffered_grpo_queue:
                    self._buffered_grpo_queue = [
                        (dict(model_batch), dict(metrics)) for _ in range(int(self._buffered_grpo_remaining))
                    ]
        return model_batch, metrics
