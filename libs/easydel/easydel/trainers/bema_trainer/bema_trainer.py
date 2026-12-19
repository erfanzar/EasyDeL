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
"""BEMA DPO trainer with resumable reference-model smoothing."""

from __future__ import annotations

import json
import typing as tp
from dataclasses import fields

import jax
import jax.numpy as jnp
import spectrax as spx
from eformer.paths import ePath
from spectrax.serialization import AsyncCheckpointManager

from easydel.infra.base_state import EasyDeLState
from easydel.infra.loss_utils import LossMetrics
from easydel.utils import Registry

from ..direct_preference_optimization_trainer import DPOConfig, DPOTrainer
from .bema_config import BEMACallback

Registry.register("trainer-arguments", "bema_dpo")(DPOConfig)


@Registry.register("trainer", "bema_dpo")
class BEMADPOTrainer(DPOTrainer):
    """DPO trainer with native JAX BEMA reference-state updates."""

    def __init__(self, *args: tp.Any, bema_callback: BEMACallback | None = None, **kwargs: tp.Any) -> None:
        self.bema_callback = bema_callback or BEMACallback(update_ref_model=True)
        self._last_bema_ref_update_step: int | None = None
        self._bema_checkpoint_manager: AsyncCheckpointManager | None = None
        super().__init__(*args, **kwargs)

    def _get_bema_checkpoint_manager(self) -> AsyncCheckpointManager:
        manager = getattr(self, "_bema_checkpoint_manager", None)
        if manager is None:
            manager = AsyncCheckpointManager()
            self._bema_checkpoint_manager = manager
        return manager

    def _preprocess_batch_input(
        self,
        state: EasyDeLState,
        batch: dict[str, tp.Any],
        is_train: bool,
    ) -> tuple[dict[str, tp.Any], dict[str, float | int | str]]:
        batch, infos = super()._preprocess_batch_input(state, batch, is_train)
        if getattr(self.bema_callback, "update_ref_model", False) and self.reference_state is not None:
            batch = dict(batch)
            for name in (
                "ref_chosen_logps",
                "ref_rejected_logps",
                "reference_chosen_log_probs",
                "reference_rejected_log_probs",
            ):
                batch.pop(name, None)
        return batch, infos

    def _save_state(self, state: EasyDeLState, save_directory: str | None = None, *args, **kwargs) -> str:
        """Save policy, reference, and all BEMA smoothing histories as one resumable checkpoint."""
        if save_directory is None:
            save_directory = self.arguments._get_save_directory_milestone(
                step=self._get_current_step(state), create=False
            )
        auxiliary_path = ePath(str(save_directory)) / "bema"
        manifest_path = auxiliary_path / "manifest.json"
        callback = self.bema_callback
        histories = {name: getattr(callback, f"_{name}_graphstate") for name in ("theta0", "ema", "bema")}
        manifest = {
            "format": "easydel-bema-v1",
            "complete": False,
            "histories": [name for name, tree in histories.items() if tree is not None],
            "has_reference": self.reference_state is not None,
            "callback": {f.name: getattr(callback, f.name) for f in fields(callback) if f.init},
        }
        write_manifest = jax.process_index() == 0
        auxiliary_path.mkdir(parents=True, exist_ok=True)
        if write_manifest:
            manifest_path.write_text(json.dumps(manifest))

        directory = super()._save_state(state, save_directory, *args, **kwargs)
        manager = self._get_bema_checkpoint_manager()
        for name, graphstate in histories.items():
            if graphstate is not None:
                manager.save_pytree(graphstate.raw(), path=str(auxiliary_path), prefix=name, write_index=True)
        if self.reference_state is not None:
            manager.save_pytree(
                self.reference_state.graphstate.raw(), path=str(auxiliary_path), prefix="reference", write_index=True
            )
            manager.save_pytree(
                self.reference_state.graphother.raw(),
                path=str(auxiliary_path),
                prefix="reference_other",
                write_index=True,
            )

        if jax.process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("bema.checkpoint.complete")
        if write_manifest:
            manifest["complete"] = True
            manifest_path.write_text(json.dumps(manifest))
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("bema.checkpoint.committed")
        return directory

    def _load_auxiliary_states(self, checkpoint_path: str) -> None:
        """Restore BEMA histories and reference state from a checkpoint."""
        super()._load_auxiliary_states(checkpoint_path)
        auxiliary_path = ePath(checkpoint_path) / "bema"
        manifest_path = auxiliary_path / "manifest.json"
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("format") != "easydel-bema-v1" or manifest.get("complete") is not True:
            raise ValueError(f"BEMA checkpoint {checkpoint_path} is incomplete or has an invalid manifest.")
        if not manifest.get("has_reference"):
            if manifest.get("histories"):
                raise ValueError("BEMA histories cannot be restored without a reference-state template.")
            return
        if self.reference_state is None:
            raise ValueError("BEMA checkpoint requires a configured reference model.")

        template_state = self.reference_state
        model = template_state.model
        manager = self._get_bema_checkpoint_manager()

        def load_graphstate(prefix, template):
            raw, _ = manager.load_pytree(
                mesh=model.mesh,
                path=str(auxiliary_path),
                prefix=prefix,
                template=jax.eval_shape(template.raw),
                sharding_rules=model.resolve_shardings_regex(),
            )
            restored = spx.State(raw)
            if set(restored.paths()) != set(template.paths()):
                raise ValueError(f"BEMA {prefix} checkpoint paths do not match the reference template.")
            return restored

        histories = manifest.get("histories", [])
        if histories not in ([], ["theta0", "ema", "bema"]):
            raise ValueError("BEMA checkpoint must contain all three smoothing histories or none.")
        callback = BEMACallback(**manifest["callback"])
        for name in histories:
            setattr(callback, f"_{name}_graphstate", load_graphstate(name, template_state.graphstate))
        self.bema_callback = callback
        self.reference_state = template_state.replace(
            graphstate=load_graphstate("reference", template_state.graphstate),
            graphother=load_graphstate("reference_other", template_state.graphother),
        )

    def on_step_end(
        self,
        state: EasyDeLState,
        metrics: LossMetrics,
        step: int,
    ) -> tuple[EasyDeLState, LossMetrics]:
        state, metrics = super().on_step_end(state, metrics, step)
        if self.reference_state is not None:
            prev_ref = self.reference_state
            self.reference_state = self.bema_callback.update_reference_state(
                state, self.reference_state, max(int(step) - 1, 0)
            )
            if self.reference_state is not prev_ref:
                other = dict(metrics.other_metrics or {})
                other["bema/ref_model_updated"] = jnp.asarray(1)
                metrics = metrics.replace(other_metrics=other)
                self._last_bema_ref_update_step = step
        return state, metrics

    def log_metrics(
        self,
        metrics: tp.Any,
        pbar: tp.Any,
        step: int,
        mode: str = "train",
        *args: tp.Any,
        **kwargs: tp.Any,
    ):
        if mode == "train" and getattr(self, "_last_bema_ref_update_step", None) == step and isinstance(metrics, dict):
            if "train/bema/ref_model_updated" not in metrics and "bema/ref_model_updated" not in metrics:
                metrics = {**metrics, "train/bema/ref_model_updated": 1}
            self._last_bema_ref_update_step = None
        return super().log_metrics(metrics, pbar, step, mode, *args, **kwargs)
