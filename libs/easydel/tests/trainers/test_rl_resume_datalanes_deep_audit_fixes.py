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

"""TPU regression tests for Iteration 8 deep-audit fixes: resume, multi-host checkpoint/reclaim, data lanes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from easydel.infra.base_state import EasyDeLState
from easydel.trainers._services import checkpoint as ckpt_service
from easydel.trainers._services import data as data_service
from easydel.trainers.data_lanes import resolve_lane_batch_size
from easydel.trainers.generalized_knowledge_distillation_trainer import GKDTrainer
from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from easydel.trainers.online_dpo_trainer import OnlineDPOTrainer
from easydel.trainers.proximal_policy_optimization_trainer.ppo_config import PPOConfig
from easydel.trainers.proximal_policy_optimization_trainer.ppo_trainer import PPOTrainer
from easydel.trainers.self_distillation_policy_optimization import SDPOTrainer
from easydel.trainers.supervised_fine_tuning_trainer import SFTTrainer
from easydel.trainers.trainer.trainer import Trainer
from easydel.utils import eyvan_helpers as eh
from jax import numpy as jnp
from jax.sharding import Mesh, PartitionSpec

# ---------------------------------------------------------------------------
# 1. _services/checkpoint.py: multi-host step_start_point & Eyvan reclaim
# ---------------------------------------------------------------------------


def test_step_start_point_places_non_addressable_sharding_via_callback(monkeypatch):
    class _RemoteSharding(jax.sharding.Sharding):
        @property
        def is_fully_addressable(self):
            return False

        @property
        def device_set(self):
            return frozenset()

        @property
        def memory_kind(self):
            return None

        def with_memory_kind(self, kind):
            return self

        def devices_indices_map(self, global_shape):
            return {}

        def shard_shape(self, global_shape):
            return global_shape

        def is_equivalent_to(self, other, ndim):
            return self is other

    remote_sharding = _RemoteSharding()
    callbacks_seen = []

    monkeypatch.setattr(
        jax,
        "device_put",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("device_put must not be called for non-addressable sharding")),
    )
    monkeypatch.setattr(
        jax,
        "make_array_from_callback",
        lambda shape, sharding, cb: (callbacks_seen.append((shape, sharding)), jnp.asarray(cb(())))[1],
    )

    step_arr = jnp.asarray(0, dtype=jnp.int32)
    out = ckpt_service._place_array_on_sharding(step_arr + 7, remote_sharding)
    assert len(callbacks_seen) == 1
    assert callbacks_seen[0] == ((), remote_sharding)
    assert int(jax.device_get(out)) == 7


def test_eyvan_reclaim_multihost_uses_authoritative_broadcast_over_local_fallback(monkeypatch):
    from jax.experimental import multihost_utils

    # Rank 1 has a signal-only local fallback notice (checkpoint_uri=None) while Rank 0 (source)
    # read the full notice with checkpoint_uri="gs://bucket-example/reclaim".
    source_notice = eh.PreemptionNotice(
        reason="owner_reclaim",
        requested_by="scheduler",
        grace_seconds=600,
        policy="requeue",
        checkpoint_uri="gs://example-bucket/reclaim-ckpt",
        workload_id="wl-1",
    )
    local_fallback = eh.PreemptionNotice(
        reason="signal",
        requested_by=None,
        grace_seconds=0,
        policy=None,
        checkpoint_uri=None,
        workload_id=None,
    )
    source_bytes = json.dumps(eh._serialize_preemption_notice(source_notice), sort_keys=True).encode("utf-8")

    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    monkeypatch.setattr(multihost_utils, "process_allgather", lambda arr: np.asarray([1, 1], dtype=np.int32))

    def _fake_broadcast(arr, is_source=None):
        assert is_source is False
        if arr.ndim == 0:
            return np.asarray(len(source_bytes), dtype=np.int64)
        return np.frombuffer(source_bytes, dtype=np.uint8)

    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", _fake_broadcast)

    trainer = object.__new__(Trainer)
    trainer._eyvan_reclaim_multihost_sync_available = None
    synced = ckpt_service.coordinate_eyvan_reclaim_notice_multihost(trainer, step=5, local_notice=local_fallback)
    assert isinstance(synced, eh.PreemptionNotice)
    assert synced.checkpoint_uri == "gs://example-bucket/reclaim-ckpt"
    assert synced.reason == "owner_reclaim"

    # Uncoordinated host-local signal on multi-host with NO Eyvan env vars must return None (no deadlock).
    monkeypatch.delenv("EYVAN_RECLAIM_NOTICE_PATH", raising=False)
    monkeypatch.delenv("EYVAN_WORKLOAD_ID", raising=False)
    monkeypatch.setattr(eh, "preemption_notice", lambda: local_fallback)
    trainer._can_use_multihost_collectives = lambda: True
    assert ckpt_service.should_save_eyvan_reclaim_checkpoint(trainer, step=5) is None


# ---------------------------------------------------------------------------
# 2. RL multi-step rollout reuse: resolve_step_count & resume fast-forward
# ---------------------------------------------------------------------------


def test_resolve_step_count_and_resume_fast_forward_account_for_rl_reuse():
    # GRPO with 8 examples, batch_size=2 => 4 raw batches/epoch. With num_iterations=4 => 16 optimizer steps/epoch!
    grpo = object.__new__(GRPOTrainer)
    grpo.arguments = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        num_iterations=4,
        num_train_epochs=1,
        max_training_steps=16,
    )
    grpo.num_iterations = 4
    assert grpo._optimizer_steps_per_batch() == 4

    dataset_8 = [{"id": i} for i in range(8)]
    resolved = data_service.resolve_step_count(
        grpo,
        dataset_8,
        source=None,
        is_train=True,
        drop_remainder=True,
    )
    assert resolved.steps == 16
    assert resolved.auto_clamped is False

    # PPO with num_ppo_epochs=3 => 12 optimizer steps/epoch for 4 raw batches.
    ppo = object.__new__(PPOTrainer)
    ppo.arguments = PPOConfig(total_batch_size=2, num_ppo_epochs=3, num_train_epochs=1, max_training_steps=12)
    assert ppo._optimizer_steps_per_batch() == 3
    resolved_ppo = data_service.resolve_step_count(
        ppo,
        dataset_8,
        source=None,
        is_train=True,
        drop_remainder=True,
    )
    assert resolved_ppo.steps == 12
    assert resolved_ppo.auto_clamped is False

    # Verify resume fast-forward skips initial_step // steps_per_batch (not initial_step) raw batches!
    skipped_counts = []

    class _LoopStub(GRPOTrainer):
        pass

    tr = object.__new__(_LoopStub)
    tr.arguments = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        num_iterations=4,
        num_train_epochs=1,
        max_training_steps=16,
        dataloader_fast_forward_on_resume=True,
    )
    tr.num_iterations = 4
    tr.max_training_steps = 16
    tr.dataloader_train = [{"id": i} for i in range(10)]
    tr._runtime_trace = lambda *a, **k: None
    tr._get_resume_epoch = lambda step: 0
    tr._get_epoch_step_bounds = lambda ep: (0, 0)  # exit immediately after fast-forward check
    tr._close_iterator = lambda it: None
    tr._prepare_training_output = lambda **kw: None
    tr._model = SimpleNamespace(mesh=Mesh(np.array(jax.devices()[:1]), ("dp",)))

    def _fake_ff(it, dl, count):
        skipped_counts.append(count)
        return it

    tr._fast_forward_batches = _fake_ff
    tr.create_progress_bar = lambda **kw: SimpleNamespace(update=lambda n: None, close=lambda: None)
    tr._run_training_loop(
        state=SimpleNamespace(step=jnp.int32(8)),
        metrics_tracker=SimpleNamespace(),
        step_metrics=SimpleNamespace(),
    )
    # 8 optimizer steps with num_iterations=4 consumed 8 // 4 = 2 raw batches!
    assert skipped_counts == [2]


# ---------------------------------------------------------------------------
# 3. GRPO / SDPO sync_ref_model ref_state save & restore on resume
# ---------------------------------------------------------------------------


def test_grpo_saves_and_restores_ref_state_when_sync_ref_model_enabled(monkeypatch, tmp_path: Path):
    saved_calls = []

    class _FakeRefState:
        def __init__(self, tag: str):
            self.tag = tag
            self.model = SimpleNamespace(
                dtype=jnp.float32,
                param_dtype=jnp.float32,
                precision=None,
                config=SimpleNamespace(
                    partition_axis=None,
                    sharding_axis_names=("dp",),
                    sharding_axis_dims=(1,),
                    sharding_dcn_axis_dims=None,
                ),
                model_task=None,
            )

        def save_state(self, *, save_directory, float_dtype, save_optimizer, merge_lora_before_save):
            saved_calls.append((str(save_directory), save_optimizer, merge_lora_before_save))
            Path(str(save_directory)).mkdir(parents=True, exist_ok=True)
            (Path(str(save_directory)) / "marker.txt").write_text(self.tag)

    grpo = object.__new__(GRPOTrainer)
    grpo.arguments = GRPOConfig(sync_ref_model=True, beta=0.1, disable_dropout=False)
    grpo.ref_state = _FakeRefState("ema-step-10")

    monkeypatch.setattr(Trainer, "_save_state", lambda self, state, save_directory=None, *a, **kw: str(save_directory))

    ckpt_dir = tmp_path / "run-10"
    ckpt_dir.mkdir()
    out_dir = grpo._save_state(SimpleNamespace(step=jnp.int32(10)), save_directory=str(ckpt_dir))
    assert out_dir == str(ckpt_dir)
    assert len(saved_calls) == 1
    assert saved_calls[0] == (str(ckpt_dir / "ref_state"), False, False)
    assert (ckpt_dir / "ref_state" / "marker.txt").read_text() == "ema-step-10"

    # Now restore into a fresh trainer (even with ref_state=None initially, like SDPO beta=0 EMA!).
    restored_marker = _FakeRefState("restored-ema-step-10")
    monkeypatch.setattr(EasyDeLState, "load_state", classmethod(lambda cls, **kw: restored_marker))
    monkeypatch.setattr(
        "easydel.trainers.group_relative_policy_optimization.grpo_trainer.drop_optimizer_state",
        lambda st: st,
    )

    grpo_resumed = object.__new__(GRPOTrainer)
    grpo_resumed.arguments = GRPOConfig(sync_ref_model=True, beta=0.0, disable_dropout=False)
    grpo_resumed.ref_state = None
    _m = restored_marker.model
    grpo_resumed._resume_model_meta = {
        "dtype": _m.dtype,
        "param_dtype": _m.param_dtype,
        "precision": _m.precision,
        "partition_axis": _m.config.partition_axis,
        "sharding_axis_names": _m.config.sharding_axis_names,
        "sharding_axis_dims": _m.config.sharding_axis_dims,
        "sharding_dcn_axis_dims": _m.config.sharding_dcn_axis_dims,
        "model_task": _m.model_task,
    }
    grpo_resumed._load_auxiliary_states(str(ckpt_dir))
    assert grpo_resumed.ref_state is restored_marker

    # Legacy checkpoint without ref_state/ must warn gracefully without raising.
    legacy_dir = tmp_path / "legacy-10"
    legacy_dir.mkdir()
    grpo_legacy = object.__new__(GRPOTrainer)
    grpo_legacy.arguments = GRPOConfig(sync_ref_model=True, beta=0.1, disable_dropout=False)
    sentinel_ref = _FakeRefState("fresh")
    grpo_legacy.ref_state = sentinel_ref
    grpo_legacy._load_auxiliary_states(str(legacy_dir))
    assert grpo_legacy.ref_state is sentinel_ref


# ---------------------------------------------------------------------------
# 4. data_lane_local_batch=True guard on rollout/expansion RL trainers
# ---------------------------------------------------------------------------


def test_data_lane_local_batch_disabled_on_rollout_trainers_and_enabled_on_sft():
    assert SFTTrainer.supports_local_data_lane_batch is True
    assert Trainer.supports_local_data_lane_batch is True
    for cls in (GRPOTrainer, SDPOTrainer, PPOTrainer, OnlineDPOTrainer, GKDTrainer):
        assert cls.supports_local_data_lane_batch is False, cls.__name__

    grpo = object.__new__(GRPOTrainer)
    grpo.arguments = SimpleNamespace(
        total_batch_size=8,
        data_lane_local_batch=True,
        step_partition_spec=PartitionSpec("dp"),
        grain_shard_index=None,
        grain_shard_count=None,
        gradient_accumulation_steps=1,
        gradient_accumulation_mode="scan",
    )
    grpo.mesh = Mesh(np.array(jax.devices()[:1]), ("dp",))
    batch_size, local_active = resolve_lane_batch_size(grpo)
    assert batch_size == 8
    assert local_active is False
