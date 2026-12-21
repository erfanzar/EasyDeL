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

"""Iteration 9 adversarial full-diff & sibling trainer regression tests (TPU-verified)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import spectrax as spx
from easydel.infra.elarge.types import get_training_arguments_class, normalize_trainer_config
from easydel.infra.loss_utils import LossMetrics
from easydel.trainers._online_rl.trainer import OnlineActorCriticTrainer
from easydel.trainers._services import checkpoint as ckpt_service
from easydel.trainers._services import data as data_service
from easydel.trainers._services import telemetry as telemetry_service
from easydel.trainers._shared.preference_forward_helpers import preference_rewards
from easydel.trainers._shared.rollout_consistency import match_array_sharding
from easydel.trainers._shared.sequence_bucketing import (
    _labels_tail_is_ignored,
    _mask_tail_is_zero,
    _rightmost_active_length,
)
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import (
    AgentFlowEpisode,
    AgentFlowTrainer,
    AgentFlowTurn,
)
from easydel.trainers.async_rollout_mixin import AsyncRolloutMixin
from easydel.trainers.binary_classifier_optimization_trainer.bco_trainer import BCOTrainer
from easydel.trainers.direct_preference_optimization_trainer.dpo_trainer import DPOTrainer
from easydel.trainers.distillation_trainer import _fn as distill_fn
from easydel.trainers.distillation_trainer.distillation_trainer import DistillationTrainer
from easydel.trainers.group_relative_policy_optimization import _fn as grpo_fn
from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import (
    GRPOTrainer,
    _align_dynamic_sampling_batches,
    _ScoredRollout,
)
from easydel.trainers.papo_trainer.papo_trainer import PAPOTrainer
from easydel.trainers.prompt_transforms import RewardPreprocessTransform
from easydel.trainers.proximal_policy_optimization_trainer._fn import ppo_step
from easydel.trainers.rlvr_trainer.rlvr_trainer import RLVRTrainer
from easydel.trainers.supervised_fine_tuning_trainer.sft_trainer import SFTTrainer
from easydel.trainers.trainer.trainer import Trainer
from easydel.trainers.training_utils import ScheduledStepCall, compile_trainer_step
from easydel.trainers.utils import _collate_preference
from easydel.trainers.xpo_trainer._fn import xpo_step
from jax.sharding import Mesh, NamedSharding, PartitionSpec

# ---------------------------------------------------------------------------
# Minimal Tiny Model & State Fixtures for Real TPU Numerics
# ---------------------------------------------------------------------------


class _TinyLM(spx.Module):
    def __init__(self, vocab_size: int = 12, hidden_size: int = 8, *, emit_loop_aux: bool = False, seed: int = 0):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.emit_loop_aux = emit_loop_aux
        self.emb = spx.Parameter(
            jax.random.normal(jax.random.PRNGKey(seed), (vocab_size, hidden_size), dtype=jnp.float32) * 0.2
        )
        self.head = spx.Parameter(
            jax.random.normal(jax.random.PRNGKey(seed + 1), (hidden_size, vocab_size), dtype=jnp.float32) * 0.2
        )
        self.v_head = spx.Parameter(
            jax.random.normal(jax.random.PRNGKey(seed + 2), (hidden_size, 1), dtype=jnp.float32) * 0.2
        )
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            lmhead_chunksize=None,
            get_text_config=lambda: SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size),
        )
        self.mesh = None

    def compute_lm_logits(self, h):
        return h @ self.head.value

    def value_head(self, h):
        return h @ self.v_head.value

    def make_lm_head_fn(self):
        head = self.head.value

        def _lm_head(h):
            return h @ head

        return _lm_head

    def __call__(
        self,
        input_ids=None,
        attention_mask=None,
        apply_lm_head=True,
        output_hidden_states=False,
        output_attentions=False,
        **kwargs,
    ):
        from easydel.infra.mixins.looping import get_capture_loop_aux_states

        h = self.emb.value[input_ids]
        logits = None if apply_lm_head is False else (h @ self.head.value)
        values = (h @ self.v_head.value).squeeze(-1)
        aux_states = None
        if self.emit_loop_aux and bool(get_capture_loop_aux_states()):
            aux_states = (h * 0.7,)
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=h,
            values=values,
            loop_aux_hidden_states=aux_states,
            hidden_states=(h,) if output_hidden_states else None,
            attentions=None,
            aux_loss=None,
        )


class _TinyState:
    def __init__(self, module: _TinyLM, lr: float = 1e-2):
        self.graphdef, full_state = spx.export(module)
        self.graphstate = full_state
        self.graphother = spx.State({})
        self.model = module
        self.tx = optax.sgd(lr)
        self.opt_state = self.tx.init(self.graphstate)
        self.step = jnp.asarray(0, dtype=jnp.int32)
        self.loss_scale = None

    def merge(self, tree=None):
        gs = self.graphstate if tree is None else tree
        return spx.bind(self.graphdef, gs.merge(self.graphother, copy=False))

    def apply_gradients(self, *, grads):
        updates, new_opt = self.tx.update(grads, self.opt_state, self.graphstate)
        new_gs = optax.apply_updates(self.graphstate, updates)
        out = _TinyState.__new__(_TinyState)
        out.graphdef = self.graphdef
        out.graphstate = new_gs
        out.graphother = self.graphother
        out.model = self.model
        out.tx = self.tx
        out.opt_state = new_opt
        out.step = self.step + 1
        out.loss_scale = self.loss_scale
        return out


# ---------------------------------------------------------------------------
# 1. Core Sharding, _make_attn_mask, Telemetry, Sequence Bucketing, Eyvan
# ---------------------------------------------------------------------------


def test_match_array_sharding_handles_prng_keys_and_regular_arrays():
    ref = jnp.ones((2, 4), dtype=jnp.float32)
    out = match_array_sharding(ref, [1.0, 2.0], dtype=jnp.float32)
    assert out.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(jax.device_get(out)), [1.0, 2.0])

    typed_key = jax.random.key(7)
    out_key = match_array_sharding(ref, typed_key)
    assert jax.random.key_data(out_key).shape == jax.random.key_data(typed_key).shape
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(jax.random.key_data(out_key))),
        np.asarray(jax.device_get(jax.random.key_data(typed_key))),
    )


def test_base_trainer_make_attn_mask_aligns_inputs_and_handles_empty_seq(monkeypatch):
    calls: list[tuple[int, ...]] = []
    orig = match_array_sharding

    def _spy(ref, value, *, dtype=None):
        arr = orig(ref, value, dtype=dtype)
        calls.append(tuple(arr.shape))
        return arr

    monkeypatch.setattr("easydel.trainers._shared.rollout_consistency.match_array_sharding", _spy)

    tr = object.__new__(Trainer)
    tr._eos_token_id = [2, 9]
    comp = jnp.asarray([[5, 2, 7, 8], [4, 6, 9, 1], [3, 4, 5, 6]], dtype=jnp.int32)
    mask = tr._make_attn_mask(comp)
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(mask)),
        np.asarray([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int32),
    )
    # eos_ids, positions, default_len all went through match_array_sharding.
    assert len(calls) == 3

    empty = jnp.zeros((2, 0), dtype=jnp.int32)
    empty_mask = tr._make_attn_mask(empty)
    assert empty_mask.shape == (2, 0)


def test_telemetry_host_materialize_and_wandb_to_host_replicated_and_sharded(monkeypatch):
    # 1) _host_materialize_collective on stage-local sharded leaf (1 < len(owner_procs) < proc_count):
    #    must assemble cleanly in lockstep WITHOUT calling jax.device_get on a non-addressable leaf.
    from jax.experimental import multihost_utils

    class _FakeDevice:
        def __init__(self, pid):
            self.process_index = pid

    class _FakeShard:
        def __init__(self, idx, data):
            self.index = idx
            self.data = data

    class _FakeArray(jax.Array):
        pass

    # Exercise _host_materialize_collective via real jax.Array subclass wrapper check:
    # use real jax.Array with monkeypatched jax.process_count / process_index & multihost_utils.
    real_arr = jnp.asarray([[10.0, 20.0], [30.0, 40.0]], dtype=jnp.float32)

    class _MockGlobalLeaf:
        pass

    orig_isinstance = isinstance

    # Test with real jax.Array on single-host and simulated 4-host stage-local replicated path.
    monkeypatch.setattr(telemetry_service.jax, "process_count", lambda: 4)
    monkeypatch.setattr(telemetry_service.jax, "process_index", lambda: 0)

    # Check _host_materialize_collective with a leaf whose sharding has 2 owner procs (0, 1) and
    # is_fully_replicated=True on the array (while sharding does NOT have is_fully_replicated!).
    class _StubSharding:
        device_set = (_FakeDevice(0), _FakeDevice(1))

    # Build a thin proxy that passes isinstance(x, jax.Array) check by monkeypatching telemetry_service.jax.Array
    class _ArrayProxy:
        shape = (2, 2)
        dtype = np.float32
        sharding = _StubSharding()
        is_fully_replicated = True
        is_fully_addressable = False
        addressable_shards = (_FakeShard((slice(0, 2), slice(0, 2)), np.asarray([[1.0, 2.0], [3.0, 4.0]], np.float32)),)

    broadcast_calls = []

    def _fake_bcast(arr, is_source=None):
        broadcast_calls.append(is_source)
        return arr

    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", _fake_bcast)
    monkeypatch.setattr(
        telemetry_service.jax,
        "device_get",
        lambda x: (_ for _ in ()).throw(AssertionError("device_get must not be called on non-addressable leaf!")),
    )

    # Temporarily patch isinstance target via duck-typed test through _ArrayProxy subclassing nothing:
    # Instead verify real jax.Array behavior + proxy via monkeypatching telemetry_service.jax.Array.
    monkeypatch.setattr(telemetry_service.jax, "Array", (jax.Array, _ArrayProxy))
    out = telemetry_service._host_materialize_collective({"a": _ArrayProxy()})
    np.testing.assert_allclose(out["a"], np.asarray([[1.0, 2.0], [3.0, 4.0]], np.float32))
    assert broadcast_calls == [True]

    # Now test stage-local SHARDED leaf (1 < len(owner_procs) < proc_count, is_fully_replicated=False):
    class _ShardedProxy:
        shape = (2, 2)
        dtype = np.float32
        sharding = _StubSharding()
        is_fully_replicated = False
        is_fully_addressable = False
        addressable_shards = (
            _FakeShard((slice(0, 1), slice(0, 2)), np.asarray([[5.0, 6.0]], np.float32)),
            # Duplicate shard index (simulating TP replication across 2 local chips) must be deduplicated!
            _FakeShard((slice(0, 1), slice(0, 2)), np.asarray([[5.0, 6.0]], np.float32)),
        )

    broadcast_calls.clear()
    monkeypatch.setattr(telemetry_service.jax, "Array", (jax.Array, _ShardedProxy))
    out_sharded = telemetry_service._host_materialize_collective(_ShardedProxy())
    # Owner proc 0 contributes row 0; owner proc 1's broadcast is zeros in mock -> row 0 == [5, 6].
    np.testing.assert_allclose(out_sharded[0], np.asarray([5.0, 6.0], np.float32))
    # 2 owner procs * 2 broadcasts (chunk + mask) = 4 lockstep broadcasts, zero device_get crashes.
    assert len(broadcast_calls) == 4
    del real_arr, _MockGlobalLeaf, orig_isinstance


def test_sequence_bucketing_respects_sp_column_shard_offsets(monkeypatch):
    class _FakeShard:
        def __init__(self, idx, data):
            self.index = idx
            self.data = data

    class _SPMaskProxy:
        shape = (2, 8)
        dtype = np.int32
        is_fully_addressable = False
        # Sequence-parallel shard owning global columns [4:8], with active token at global col 6 (length 7).
        addressable_shards = (
            _FakeShard(
                (slice(0, 2), slice(4, 8)),
                np.asarray([[1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.int32),
            ),
            # Replicated copy of the same shard index.
            _FakeShard(
                (slice(0, 2), slice(4, 8)),
                np.asarray([[1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.int32),
            ),
        )

    class _SPLabelsProxy:
        shape = (2, 8)
        dtype = np.int32
        is_fully_addressable = False
        # Non-ignored label token 42 at global col 6!
        addressable_shards = (
            _FakeShard(
                (slice(0, 2), slice(4, 8)),
                np.asarray([[-100, -100, 42, -100], [-100, -100, -100, -100]], dtype=np.int32),
            ),
        )

    import easydel.trainers._shared.sequence_bucketing as sb_mod

    monkeypatch.setattr(sb_mod.jax, "Array", (jax.Array, _SPMaskProxy, _SPLabelsProxy))

    assert _rightmost_active_length(_SPMaskProxy()) == 7
    assert _mask_tail_is_zero(_SPMaskProxy(), cutoff=6) is False
    assert _mask_tail_is_zero(_SPMaskProxy(), cutoff=7) is True
    assert _labels_tail_is_ignored(_SPLabelsProxy(), cutoff=6, pad_token_id=0) is False
    assert _labels_tail_is_ignored(_SPLabelsProxy(), cutoff=7, pad_token_id=0) is True


def test_eyvan_multihost_reclaim_suppresses_uncoordinated_local_fallback(monkeypatch):
    from easydel.utils import eyvan_helpers as eh

    fake_notice = eh.PreemptionNotice(
        reason="owner_reclaim",
        requested_by="alice",
        grace_seconds=300,
        policy="requeue",
        checkpoint_uri=None,
        workload_id="wl-1",
    )
    monkeypatch.setattr(eh, "preemption_notice", lambda: fake_notice)
    monkeypatch.setattr(ckpt_service.jax, "process_count", lambda: 4)
    monkeypatch.setenv("EYVAN_WORKLOAD_ID", "wl-1")

    tr = SimpleNamespace(
        _can_use_multihost_collectives=lambda: False,
        _eyvan_reclaim_multihost_sync_available=None,
    )
    # Multi-host collectives unavailable -> must suppress uncoordinated local notice (prevent deadlock).
    assert ckpt_service.should_save_eyvan_reclaim_checkpoint(tr, step=10) is None


# ---------------------------------------------------------------------------
# 2. GRPO IS Alignment, MPMD Parity Gate, DPPO+RLTT, AsyncRollout, PAPO, RLVR
# ---------------------------------------------------------------------------


def test_grpo_align_dynamic_sampling_batches_preserves_sequence_and_token_is_ratios():
    # Sequence-level IS [B*G, 1] when t_comp_w=1 vs c_comp_w=5 must NOT be zero-padded to width 5.
    target = {
        "prompt_ids": jnp.ones((2, 3), dtype=jnp.int32),
        "prompt_mask": jnp.ones((2, 3), dtype=jnp.int32),
        "completion_ids": jnp.ones((4, 1), dtype=jnp.int32),
        "completion_mask": jnp.ones((4, 1), dtype=jnp.int32),
        "importance_sampling_ratio": jnp.full((4, 1), 1.5, dtype=jnp.float32),
    }
    cand = {
        "prompt_ids": jnp.ones((2, 3), dtype=jnp.int32),
        "prompt_mask": jnp.ones((2, 3), dtype=jnp.int32),
        "completion_ids": jnp.ones((4, 5), dtype=jnp.int32),
        "completion_mask": jnp.ones((4, 5), dtype=jnp.int32),
        "importance_sampling_ratio": jnp.full((4, 1), 0.8, dtype=jnp.float32),
    }
    t_out, c_out = _align_dynamic_sampling_batches(
        target, cand, pad_token_id=0, align_prompts=True, sequence_importance_sampling=True
    )
    assert t_out["importance_sampling_ratio"].shape == (4, 1)
    assert c_out["importance_sampling_ratio"].shape == (4, 1)
    np.testing.assert_allclose(np.asarray(jax.device_get(t_out["importance_sampling_ratio"])), 1.5)

    # Token-level IS [B*G, 2] vs [B*G, 5] must pad right with 1.0 (NOT 0.0).
    target_tok = {
        **target,
        "completion_ids": jnp.ones((4, 2), dtype=jnp.int32),
        "completion_mask": jnp.ones((4, 2), dtype=jnp.int32),
        "importance_sampling_ratio": jnp.full((4, 2), 1.25, dtype=jnp.float32),
    }
    cand_tok = {
        **cand,
        "importance_sampling_ratio": jnp.full((4, 5), 0.9, dtype=jnp.float32),
    }
    t_tok_out, _ = _align_dynamic_sampling_batches(
        target_tok, cand_tok, pad_token_id=0, align_prompts=False, sequence_importance_sampling=False
    )
    assert t_tok_out["importance_sampling_ratio"].shape == (4, 5)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(t_tok_out["importance_sampling_ratio"][0])),
        [1.25, 1.25, 1.0, 1.0, 1.0],
    )


def test_grpo_mpmd_scheduled_parity_gate_fails_closed_on_nonfinite_tokens():
    batch = {
        "completion_mask": jnp.ones((2, 4), dtype=jnp.int32),
        "behavior_parity_gate": jnp.asarray(1, dtype=jnp.int32),
        "behavior_per_token_logps": jnp.zeros((2, 4), dtype=jnp.float32),
    }
    metrics = LossMetrics(
        loss=jnp.float32(0.5),
        other_metrics={
            "off_policy/accepted_fraction": jnp.float32(1.0),
            "off_policy/behavior_k3": jnp.float32(0.0),
            "off_policy/tail_fraction": jnp.float32(0.0),
            "off_policy/nonfinite_tokens": jnp.float32(3.0),
        },
    )
    sums = grpo_fn._grpo_scheduled_gate_sums(
        batch, metrics, max_loss_completion_tokens=None, loss=jnp.float32(0.5), microbatch_weight=jnp.float32(8.0)
    )
    call = SimpleNamespace(
        batch=batch,
        get=lambda k, default=None: {
            "off_policy_min_acceptance": 0.5,
            "startup_behavior_k3_max": 0.1,
            "startup_behavior_tail_fraction_max": 0.05,
        }.get(k, default),
    )
    finalized = grpo_fn._grpo_scheduled_finalize_aux(call, sums)
    assert float(jax.device_get(finalized["off_policy/nonfinite_tokens"])) > 0.0
    assert float(jax.device_get(finalized["off_policy/step_skipped"])) == 1.0
    assert float(jax.device_get(finalized[grpo_fn.SCHEDULED_UPDATE_GATE_KEY])) == 0.0


def test_dppo_topk_with_rltt_aux_weight_computes_nonzero_aux_loss():
    model = _TinyLM(vocab_size=10, hidden_size=8, emit_loop_aux=True)
    state = _TinyState(model, lr=1e-2)
    prompt_ids = jnp.asarray([[1, 2, 3], [4, 5, 6]], dtype=jnp.int32)
    prompt_mask = jnp.ones_like(prompt_ids)
    comp_ids = jnp.asarray([[2, 3, 4], [5, 6, 7], [3, 4, 5], [6, 7, 8]], dtype=jnp.int32)
    comp_mask = jnp.ones_like(comp_ids)
    # Build top-k support indices [B*G, C, k=3] and sampling top-k logps.
    topk_idx = jnp.broadcast_to(jnp.asarray([[[0, 1, 2]]], dtype=jnp.int32), (4, 3, 3))
    topk_logps = jnp.full((4, 3, 3), -2.3, dtype=jnp.float32)
    batch = {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": comp_ids,
        "completion_mask": comp_mask,
        "advantages": jnp.asarray([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32),
        "ref_per_token_logps": jnp.full((4, 3), -2.3, dtype=jnp.float32),
        "sampling_topk_indices": topk_idx,
        "sampling_topk_logps": topk_logps,
    }
    common = dict(
        num_generations=2,
        beta=0.0,
        loss_config=None,
        learning_rate_fn=lambda _: 1e-2,
        partition_spec=PartitionSpec(),
        gradient_accumulation_steps=1,
        is_training=False,
        loss_type="dppo",
        dppo_divergence_type="topk_kl",
    )
    m_no_rltt = grpo_fn.grpo_step(state, batch, loop_rltt_aux_weight=0.0, **common)
    m_rltt = grpo_fn.grpo_step(state, batch, loop_rltt_aux_weight=0.25, **common)
    rltt_aux = float(jax.device_get(m_rltt.other_metrics["rltt/aux_loss"]))
    assert np.isfinite(rltt_aux) and rltt_aux != 0.0
    assert not np.isclose(
        float(jax.device_get(m_no_rltt.loss)),
        float(jax.device_get(m_rltt.loss)),
        atol=1e-6,
    )


def test_async_rollout_fetch_extra_fresh_batch_uses_linear_fetches_and_active_bucket():
    fetched_from: list[str] = []

    from contextlib import nullcontext

    from easydel.infra.errors import EasyDeLBreakRequest

    worker_checked = {"ok": False}

    class _DummyAsyncTrainer(AsyncRolloutMixin):
        def __init__(self):
            self.arguments = SimpleNamespace(
                max_inflight_tasks=1,
                queue_maxsize=0,
                weight_sync_steps=1,
                max_staleness=4,
                request_timeout=10.0,
                heartbeat_stale_after_s=10.0,
                rollout_timeout_seconds=10.0,
                first_rollout_timeout=10.0,
                steps_per_generation=3,
                num_iterations=1,
                use_wandb=False,
                log_steps=1,
                save_steps=None,
                save_total_limit=None,
                step_start_point=0,
                performance_mode=True,
                training_time_seconds=None,
                progress_bar_type="none",
                log_grad_norms=False,
                max_training_steps=1,
                evaluation_steps=None,
                benchmark_interval=None,
                use_eyvan_track=False,
            )
            self.data_collator = lambda x: x
            self.steps_per_generation = 3
            self.num_iterations = 1
            self.max_training_steps = 1
            self._buckets = [SimpleNamespace(name="b0"), SimpleNamespace(name="b1")]
            self._bucket_rule = SimpleNamespace(select=lambda step: 0 if step == 0 else 1)
            self._bucket_loaders = ["loader_b0", "loader_b1"]
            self._bucket_collators = [lambda x: x, lambda x: x]
            self._bucket_iters = {0: iter(range(100)), 1: iter(range(100))}
            self._bucket_for_step = 0
            self._has_buckets = True
            self.metrics_history = []
            self.train_tracker = SimpleNamespace(
                record=lambda *a, **kw: None,
                trace_compilation=lambda: nullcontext(),
            )
            self._train_shared_fn_extra_args = ()
            self._train_shared_fn_static_args = ()

        def _get_next_batch(self, data_iter, dataloader):
            fetched_from.append(str(dataloader))
            return {"row": next(data_iter)}, data_iter

        def _fetch_fresh_raw_batch(self, data_iter, dataloader):
            raise AssertionError("_fetch_fresh_raw_batch must NOT be called inside async fetch_extra_fresh_batch")

        def _concat_raw_prompt_batches(self, chunks):
            return {"rows": [c["row"] for c in chunks]}

        def _sync_rollout_snapshot(self, prev, state, step, **kw):
            snap = SimpleNamespace(state=state, policy_step=step, nbytes=0, release=lambda: None)
            return snap, 0.0

        def _preprocess_async_rollout(self, *, state, batch, produced_at_step):
            # Inside the worker thread, trigger DAPO fresh-prompt fetch!
            fetched_from.clear()
            extra = self._dynamic_sampling_fetch_batch_fn()
            assert len(extra["rows"]) == 3  # Linear steps_per_generation=3, NOT 3*3=9!
            assert fetched_from == ["loader_b0", "loader_b0", "loader_b0"]  # Bound to active bucket 0!
            worker_checked["ok"] = True
            from easydel.trainers.async_rollout_mixin import AsyncRolloutResult

            return AsyncRolloutResult(
                batch=batch, informations={}, produced_at_step=produced_at_step, preprocessing_time=0.0
            )

        def _execute_preprocessed_train_step(self, *, state, batch, informations):
            next_state = SimpleNamespace(
                step=state.step + 1,
                graphstate=state.graphstate,
                esurge_cache_scope_key=state.esurge_cache_scope_key,
            )
            return next_state, LossMetrics(loss=jnp.float32(0.1), other_metrics={}), EasyDeLBreakRequest("done")

        def on_step_start(self, state, step):
            return state

        def on_step_end(self, state, metrics, step):
            return state, metrics

        def _should_save_eyvan_reclaim_checkpoint(self, step):
            return None

    from easydel.trainers.metrics import MetricsTracker, StepMetrics

    tr = _DummyAsyncTrainer()
    init_state = SimpleNamespace(
        step=jnp.asarray(0, dtype=jnp.int32),
        graphstate={},
        esurge_cache_scope_key="test-scope",
    )
    pbar = SimpleNamespace(update=lambda *a, **kw: None, set_postfix=lambda *a, **kw: None)
    tr._train_epoch_async(
        state=init_state,
        train_dataset=["loader_b0"],
        train_iter=iter(range(10)),
        metrics_tracker=MetricsTracker(),
        step_metrics=StepMetrics(tr.arguments),
        pbar=pbar,
        epoch=0,
        epoch_start_step=0,
        epoch_end_step=1,
    )
    assert worker_checked["ok"] is True


def test_papo_reward_columns_zero_discarded_rows_and_consume_dynamic_delta():
    tr = object.__new__(PAPOTrainer)
    tr.arguments = SimpleNamespace(
        perception_loss_weight=0.5,
        der_loss_weight1=0.0,
        der_loss_weight2=0.0,
    )
    batch = {
        "prompt_ids": jnp.ones((2, 3), dtype=jnp.int32),
        "completion_ids": jnp.ones((4, 3), dtype=jnp.int32),
        # Group 1 (rows 2, 3) is discarded (all-zero completion_mask).
        "completion_mask": jnp.asarray([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=jnp.int32),
        "advantages": jnp.asarray([1.0, -1.0, 0.0, 0.0], dtype=jnp.float32),
        "_papo_reward_delta": jnp.asarray([2.0, 2.0, 10.0, 10.0], dtype=jnp.float32),
    }
    out, _ = tr._apply_papo_reward_columns(batch, {"perception": [4.0, 20.0]}, local_prompt_count=2)
    assert "_papo_reward_delta" not in out
    # Active rows receive precomputed delta (+2.0), discarded rows receive 0.0!
    np.testing.assert_allclose(np.asarray(jax.device_get(out["advantages"])), [3.0, 1.0, 0.0, 0.0])


def test_rlvr_trainer_exposes_tools_and_environment_factory():
    sig = inspect.signature(RLVRTrainer.__init__)
    assert "tools" in sig.parameters
    assert "environment_factory" in sig.parameters


# ---------------------------------------------------------------------------
# 3. PPO Runtime Prompt Length, AgentFlow, XPO GA Invariance, OnlineActorCritic
# ---------------------------------------------------------------------------


def test_ppo_step_uses_runtime_prompt_length_for_bucketed_batches():
    model = _TinyLM(vocab_size=12, hidden_size=8)
    state = _TinyState(model, lr=1e-2)
    # Static prompt_length=16, but actual bucketed batch has prompt_len=6, comp_len=4 (total=10).
    batch = {
        "input_ids": jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]], dtype=jnp.int32),
        "attention_mask": jnp.ones((2, 10), dtype=jnp.int32),
        "completion_mask": jnp.ones((2, 4), dtype=jnp.int32),
        "old_logps": jnp.full((2, 4), -2.4, dtype=jnp.float32),
        "old_values": jnp.zeros((2, 4), dtype=jnp.float32),
        "advantages": jnp.asarray([[1.0, 0.5, -0.5, -1.0], [-1.0, -0.5, 0.5, 1.0]], dtype=jnp.float32),
        "returns": jnp.ones((2, 4), dtype=jnp.float32),
    }
    new_state, metrics = ppo_step(
        state=state,
        batch=batch,
        prompt_length=16,
        logprob_vocab_chunk_size=None,
        cliprange=0.2,
        vf_coef=0.1,
        cliprange_value=0.2,
        entropy_coef=0.0,
        loss_config=None,
        learning_rate_fn=lambda _: 1e-2,
        partition_spec=PartitionSpec(),
        gradient_accumulation_steps=1,
        is_training=True,
    )
    assert np.isfinite(float(jax.device_get(metrics.loss)))
    assert int(jax.device_get(new_state.step)) == 1


def test_agent_flow_terminal_reward_mode_and_split_adv_vs_loss_validity():
    tr = object.__new__(AgentFlowTrainer)
    tr.arguments = SimpleNamespace(
        max_prompt_length=4,
        max_completion_length=6,
        mask_truncated_completions=False,
        exclude_truncated_from_advantage=True,
        reward_mode="terminal",
        context_mode="append",
        token_efficiency_weight=0.0,
        token_efficiency_overlong_weight=0.0,
        token_efficiency_pass_threshold=0.5,
        token_efficiency_soft_budget=None,
        group_size=2,
        advantage_estimator="group_mean",
        scale_rewards="none",
        kl_coef=0.0,
        gamma=1.0,
        lam=0.95,
    )
    tr.trainer = SimpleNamespace(
        arguments=SimpleNamespace(
            loss_type="grpo",
            steps_per_generation=1,
            mask_truncated_completions=False,
            exclude_truncated_from_advantage=True,
        ),
        processing_class=SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: "decoded"),
        _all_gather=lambda x: jnp.asarray(x),
        _eos_token_id=[2],
        steps_per_generation=1,
    )
    tr._resolve_pad_token_id = lambda: 0
    tr._resolve_widths = lambda: (4, 6)
    tr._is_ppo_or_vapo = lambda: False
    tr._is_online_actor_critic = lambda: False
    tr._is_distillation_or_preference_family = lambda: False
    tr._gather_array = lambda x: jnp.asarray(x)
    tr._gather_batch = lambda b: b
    tr._compute_advantages = lambda rewards, valid, gs: np.where(
        valid > 0, rewards - np.mean(rewards[valid > 0]), 0.0
    ).astype(np.float32)

    # Episode 0: finished cleanly with reward 1.0; Episode 1: truncated with reward 0.0.
    ep0 = AgentFlowEpisode(
        prompt_index=0,
        group_id=0,
        prompt_token_ids=[1, 2],
        completion_token_ids=[3, 4, 2],
        action_mask=[1, 1, 1],
        step_rewards=[0.2, 0.8],
        episode_reward=1.0,
        turns=(
            AgentFlowTurn(
                turn_index=0,
                prompt_text="q",
                action_text="a",
                action_token_ids=[3, 4, 2],
                observation_text="",
                observation_token_ids=[],
                reward=1.0,
                terminated=True,
                truncated=False,
            ),
        ),
    )
    ep1 = AgentFlowEpisode(
        prompt_index=0,
        group_id=0,
        prompt_token_ids=[1, 2],
        completion_token_ids=[5, 6, 7],
        action_mask=[1, 1, 1],
        step_rewards=[0.0, 0.0],
        episode_reward=0.0,
        turns=(
            AgentFlowTurn(
                turn_index=0,
                prompt_text="q",
                action_text="b",
                action_token_ids=[5, 6, 7],
                observation_text="",
                observation_token_ids=[],
                reward=0.0,
                terminated=False,
                truncated=True,
            ),
        ),
    )
    out, metrics = tr._adapt_episodes_to_trainer([ep0, ep1], group_size=2, state=None, is_train=True)
    # mask_truncated_completions=False => difficulty_weights stays 1.0 for BOTH episodes (KL preserved).
    np.testing.assert_allclose(np.asarray(jax.device_get(out["difficulty_weights"])), [1.0, 1.0])
    # pass_rate is over BOTH scorable episodes (1/2 = 0.5), NOT artificially 1.0!
    assert np.isclose(metrics["agent_flow/pass_rate"], 0.5)


def test_xpo_step_ga_invariance_with_uneven_tied_pairs():
    model = _TinyLM(vocab_size=12, hidden_size=8)
    state = _TinyState(model, lr=1e-2)
    ref_state = _TinyState(model, lr=1e-2)
    batch = {
        "prompt_ids": jnp.asarray([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]], dtype=jnp.int32),
        "prompt_mask": jnp.ones((4, 3), dtype=jnp.int32),
        "policy_completion_ids": jnp.asarray([[4, 5], [5, 6], [6, 7], [7, 8]], dtype=jnp.int32),
        "policy_completion_mask": jnp.ones((4, 2), dtype=jnp.int32),
        "ref_completion_ids": jnp.asarray([[5, 4], [6, 5], [7, 6], [8, 7]], dtype=jnp.int32),
        "ref_completion_mask": jnp.ones((4, 2), dtype=jnp.int32),
        "chosen_mask": jnp.asarray([True, False, True, False]),
        # Uneven ties: MB0 has 1 valid pair, MB1 has 0 valid pairs!
        "pair_valid_mask": jnp.asarray([True, False, False, False]),
        "beta": jnp.full((4,), 0.1, dtype=jnp.float32),
        "alpha": jnp.full((4,), 0.05, dtype=jnp.float32),
        "loss_type": jnp.zeros((4,), dtype=jnp.int32),
    }
    common = dict(
        reference_state=ref_state,
        logprob_vocab_chunk_size=None,
        loss_config=None,
        learning_rate_fn=lambda _: 1e-2,
        partition_spec=PartitionSpec(),
        is_train=True,
    )
    st_ga1, m_ga1 = xpo_step(state, batch, gradient_accumulation_steps=1, **common)
    st_ga2, m_ga2 = xpo_step(state, batch, gradient_accumulation_steps=2, **common)
    np.testing.assert_allclose(float(jax.device_get(m_ga1.loss)), float(jax.device_get(m_ga2.loss)), atol=1e-5)
    for l1, l2 in zip(
        jax.tree_util.tree_leaves(st_ga1.graphstate), jax.tree_util.tree_leaves(st_ga2.graphstate), strict=True
    ):
        np.testing.assert_allclose(np.asarray(jax.device_get(l1)), np.asarray(jax.device_get(l2)), atol=1e-5)


def test_online_actor_critic_zero_action_batch_succeeds_under_engine_logprobs():
    tr = object.__new__(OnlineActorCriticTrainer)
    tr.arguments = SimpleNamespace(
        rollout_logprob_source="engine",
        kl_coef=0.0,
        whiten_rewards=False,
        eyvan_tracking_enabled=False,
    )
    tr._model = SimpleNamespace(mesh=None)
    tr._prepare_target_batch = lambda b: b
    provider_batch = {
        "input_ids": np.asarray([[1, 2, 3, 4]], dtype=np.int32),
        "attention_mask": np.asarray([[1, 1, 1, 1]], dtype=np.int32),
        "action_mask": np.asarray([[0, 0, 0]], dtype=np.float32),
        "behavior_logps": np.full((1, 3), np.nan, dtype=np.float32),
        "rewards": np.zeros((1, 3), dtype=np.float32),
    }
    out = tr._normalize_provider_batch(provider_batch, scoring_state=None, is_train=True)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out["behavior_logps"])), np.zeros((1, 3), dtype=np.float32))


def test_preference_rewards_aligns_mixed_rows_and_weights():
    rows = [jnp.asarray([1.0, 2.0], dtype=jnp.float32), jnp.asarray([3.0, np.nan], dtype=jnp.float32)]
    weights = jnp.asarray([0.5, 2.0], dtype=jnp.float32)
    out = preference_rewards(rows, weights)
    np.testing.assert_allclose(np.asarray(jax.device_get(out)), [6.5, 1.0])


# ---------------------------------------------------------------------------
# 4. MPMD Eval Fallback, Distillation, Collator/Transform, BCO, DPO, SFT, eLarge
# ---------------------------------------------------------------------------


def test_compile_trainer_step_mpmd_eval_dispatches_forward_only(monkeypatch):
    import easydel.trainers.training_utils as tu

    called = {"regular": 0}

    def _fake_spx_jit(fn, **kw):
        def _wrapped(*args, **kwargs):
            called["regular"] += 1
            return fn(*args, **kwargs)

        return _wrapped

    import easydel.trainers.batch_placement as bp

    monkeypatch.setattr(tu.spx, "jit", _fake_spx_jit)
    monkeypatch.setattr(bp, "wrap_batch_placed", lambda fn, spec, mesh: fn)

    fake_mpmd_mesh = SimpleNamespace(is_mpmd=True)
    fake_schedule = SimpleNamespace(microbatches=2)
    compiled = compile_trainer_step(
        distill_fn.distillation_step,
        mesh=fake_mpmd_mesh,
        schedule=fake_schedule,
    )
    model = _TinyLM(vocab_size=10, hidden_size=8)
    s_state = _TinyState(model)
    t_state = _TinyState(model)
    batch = {
        "input_ids": jnp.asarray([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=jnp.int32),
        "attention_mask": jnp.ones((2, 4), dtype=jnp.int32),
    }
    eval_out = compiled(
        s_state,
        batch,
        t_state,
        is_training=False,
        partition_spec=PartitionSpec(),
    )
    assert isinstance(eval_out, LossMetrics)
    assert called["regular"] == 1
    assert int(jax.device_get(s_state.step)) == 0


def test_distillation_scheduled_loss_group_weights_cached_teacher_and_local_lane():
    s_model = _TinyLM(vocab_size=10, hidden_size=8, seed=0)
    t_model = _TinyLM(vocab_size=10, hidden_size=8, seed=7)
    s_state = _TinyState(s_model)
    t_state = _TinyState(t_model)
    batch_base = {
        "input_ids": jnp.asarray([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=jnp.int32),
        "attention_mask": jnp.ones((2, 4), dtype=jnp.int32),
    }
    call = ScheduledStepCall(
        step_fn=distill_fn.distillation_step,
        state=s_state,
        batch=batch_base,
        args=(),
        kwargs={},
        bound_arguments={"teacher_state": t_state, "partition_spec": PartitionSpec(), "temperature": 2.0, "alpha": 1.0},
        schedule=None,
    )
    loss_fn = distill_fn._make_distillation_scheduled_loss(call)
    l_uniform = float(jax.device_get(loss_fn(s_state.graphstate, batch_base)))
    batch_weighted = {
        **batch_base,
        distill_fn.LOSS_TOKEN_WEIGHTS_KEY: jnp.asarray([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=jnp.float32),
    }
    l_weighted = float(jax.device_get(loss_fn(s_state.graphstate, batch_weighted)))
    assert np.isfinite(l_uniform) and np.isfinite(l_weighted)
    assert not np.isclose(l_uniform, l_weighted, atol=1e-6)

    # Cached teacher scheduled loss (teacher_state=None, teacher_from_cache=True):
    cached_call = ScheduledStepCall(
        step_fn=distill_fn.distillation_step,
        state=s_state,
        batch=batch_base,
        args=(),
        kwargs={},
        bound_arguments={
            "teacher_state": None,
            "partition_spec": PartitionSpec(),
            "temperature": 1.0,
            "alpha": 1.0,
            "logits_chunk_size": 2,
            "teacher_from_cache": True,
            "teacher_cache_topk": 2,
            "teacher_cache_add_tail": False,
        },
        schedule=None,
    )
    cached_loss_fn = distill_fn._make_distillation_scheduled_loss(cached_call)
    cached_batch = {
        **batch_base,
        "teacher_topk_idx": jnp.broadcast_to(jnp.asarray([[[1, 2]]], dtype=jnp.int32), (2, 4, 2)),
        "teacher_topk_logp": jnp.full((2, 4, 2), -0.693147, dtype=jnp.float32),
    }
    l_cached = float(jax.device_get(cached_loss_fn(s_state.graphstate, cached_batch)))
    assert np.isfinite(l_cached)

    # DistillationTrainer.supports_local_data_lane_batch toggles off when loss_group_weights is configured.
    dt = object.__new__(DistillationTrainer)
    dt.arguments = SimpleNamespace(loss_group_weights=None)
    assert dt.supports_local_data_lane_batch is True
    dt.arguments = SimpleNamespace(loss_group_weights=[0.3, 0.7])
    assert dt.supports_local_data_lane_batch is False


def test_collate_preference_preserves_loss_masks_and_reward_transform_preserves_margin():
    features = [
        {
            "prompt_input_ids": [10, 11],
            "prompt_attention_mask": [1, 1],
            "chosen_input_ids": [10, 11, 20, 21, 22],
            "chosen_attention_mask": [1, 1, 1, 1, 1],
            "chosen_loss_mask": [0, 0, 1, 0, 1],
            "rejected_input_ids": [10, 11, 30, 31],
            "rejected_attention_mask": [1, 1, 1, 1],
            "rejected_loss_mask": [0, 0, 1, 1],
        }
    ]
    collated = _collate_preference(
        features,
        batched=True,
        max_prompt_length=2,
        max_completion_length=4,
        pad_token_id=0,
        label_pad_token_id=-100,
        is_encoder_decoder=False,
        pad_to_multiple_of=None,
    )
    assert "chosen_loss_mask" in collated and "rejected_loss_mask" in collated
    np.testing.assert_array_equal(np.asarray(jax.device_get(collated["chosen_loss_mask"][0])), [1, 0, 1, 0])
    np.testing.assert_array_equal(np.asarray(jax.device_get(collated["rejected_loss_mask"][0])), [1, 1, 0, 0])

    class _FakeTok:
        def __call__(self, text, **kw):
            ids = [1, 2, 3, 4]
            return {"input_ids": ids, "attention_mask": [1, 1, 1, 1]}

    tx = RewardPreprocessTransform(tokenizer=_FakeTok(), max_length=4)
    out = tx({"prompt": "q", "chosen": "good", "rejected": "bad", "margin": 1.75})
    assert out["margin"] == 1.75


def test_bco_udm_clf_weights_checkpoint_roundtrip(tmp_path: Path):
    tr = object.__new__(BCOTrainer)
    tr.running = SimpleNamespace(as_dict=lambda: {"mean": 0.5, "var": 1.0, "count": 4.0}, load_dict=lambda d: None)
    tr._class_moments = {}
    tr.clf_weights = (np.asarray([0.25, -0.75, 1.5], dtype=np.float32), -0.2)

    # Test save/load JSON directly through BCOTrainer methods by stubbing Trainer._save_state.
    ckpt_dir = tmp_path / "bco_ckpt"
    ckpt_dir.mkdir()

    # Save via Trainer._save_state monkeypatch:
    from easydel.trainers.trainer.trainer import Trainer

    orig_save = Trainer._save_state
    try:
        Trainer._save_state = lambda self, state, save_directory=None, *a, **kw: str(ckpt_dir)
        tr._save_state(state=None, save_directory=str(ckpt_dir))
    finally:
        Trainer._save_state = orig_save

    saved_json = json.loads((ckpt_dir / "bco_running_moments.json").read_text())
    assert "clf_weights" in saved_json

    tr2 = object.__new__(BCOTrainer)
    tr2.running = SimpleNamespace(load_dict=lambda d: None)
    tr2._class_moments = {}
    tr2.clf_weights = None
    tr2._load_auxiliary_states(str(ckpt_dir))
    assert tr2.clf_weights is not None
    np.testing.assert_allclose(tr2.clf_weights[0], [0.25, -0.75, 1.5])
    assert np.isclose(tr2.clf_weights[1], -0.2)


def test_dpo_sync_ref_model_save_and_restore(tmp_path: Path, monkeypatch):
    from easydel.infra.base_state import EasyDeLState
    from easydel.trainers.trainer.trainer import Trainer

    ckpt_dir = tmp_path / "dpo_ckpt"
    ckpt_dir.mkdir()
    saved_ref_dirs: list[str] = []

    class _FakeRefState:
        model = SimpleNamespace(
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            precision=None,
            model_task="causal-lm",
            config=SimpleNamespace(
                partition_axis=None,
                sharding_axis_names=("dp",),
                sharding_axis_dims=(1,),
                sharding_dcn_axis_dims=None,
            ),
        )

        def save_state(self, *, save_directory, **kw):
            Path(str(save_directory)).mkdir(parents=True, exist_ok=True)
            saved_ref_dirs.append(str(save_directory))

    tr = object.__new__(DPOTrainer)
    tr.arguments = SimpleNamespace(sync_ref_model=True, disable_dropout=False)
    tr.reference_state = _FakeRefState()
    monkeypatch.setattr(Trainer, "_save_state", lambda self, state, save_directory=None, *a, **kw: str(ckpt_dir))
    tr._save_state(state=None, save_directory=str(ckpt_dir))
    assert len(saved_ref_dirs) == 1 and saved_ref_dirs[0].endswith("reference_state")

    restored_sentinel = SimpleNamespace(opt_state=None, tx=None, replace=lambda **kw: restored_sentinel)
    monkeypatch.setattr(EasyDeLState, "load_state", classmethod(lambda cls, **kw: restored_sentinel))
    tr._load_auxiliary_states(str(ckpt_dir))
    assert tr.reference_state is restored_sentinel


def test_sft_sets_unpacked_train_source_and_configure_buckets_respects_packing(monkeypatch):
    packed_calls: list[int] = []
    tr = object.__new__(SFTTrainer)
    tr.arguments = SimpleNamespace(
        packing=True,
        sequence_packing=False,
        padding_free=False,
        eval_packing=False,
        max_length=512,
        dataset_kwargs={},
        disable_dropout=False,
    )
    tr._train_source = "raw_train_src"
    tr._eval_source = None
    tr._dataset_preprocess_workers = lambda: 1
    tr._get_preprocess_transform = lambda is_eval=False: None
    tr._apply_sequence_packing_to_sources = lambda train_enabled=True, eval_enabled=False: setattr(
        tr, "_train_source", "packed_512_src"
    )
    tr._apply_preprocess_transforms()
    assert tr._unpacked_train_source == "raw_train_src"
    assert tr._train_source == "packed_512_src"

    # Now verify _services/data.py:configure_buckets re-packs from _unpacked_train_source for a 1024 bucket.
    monkeypatch.setattr(data_service, "resolve_bucket_config", lambda cfg, b: cfg)
    tr._has_buckets = True
    tr._resumed_from_checkpoint = False
    tr._buckets = [SimpleNamespace(name="b1024", max_length=1024, attn_mechanism=None)]
    tr._bucket_rule = SimpleNamespace(select=lambda step: 0)
    tr._bucket_sources = []
    tr._bucket_graphdefs = {}
    tr._bucket_loaders = {}
    tr._bucket_collators = {}
    tr._bucket_iters = {}
    from contextlib import nullcontext

    tr.timer = type(
        "_Timer", (), {"__call__": lambda self, *a, **kw: nullcontext(), "log": lambda self, *a, **kw: None}
    )()
    tr._runtime_trace = lambda *a, **kw: None
    tr._close_iterator = lambda it: None
    tr._resolve_trainable_selector = lambda m: "parameters"

    class _ModStub:
        config = SimpleNamespace(to_dict=lambda: {})

        def split_module(self, **kw):
            return "gdef", {"w": 1}, {}

    tr.model_state = SimpleNamespace(model=_ModStub(), graphstate={"w": 1})
    tr._build_variant_module = lambda **kw: _ModStub()
    tr._pack_token_source = lambda src, seq_length: packed_calls.append(seq_length) or f"packed_{seq_length}"
    tr._build_bucket_loader = lambda bucket, source: ([source], None)
    data_service.configure_buckets(tr)
    assert packed_calls == [1024]


def test_elarge_normalize_trainer_config_derives_max_length_cleanly_for_rl_trainers():
    cases = [
        ("ppo", {"max_prompt_length": 512, "max_completion_length": 1024}, 512, 1024, 1536),
        ("ppo", {"max_prompt_length": 1024, "max_completion_length": 2048}, 1024, 2048, 3072),
        ("ppo", {"max_prompt_length": 512, "response_length": 1024}, 512, 1024, 1536),
        ("sao", {"max_prompt_length": 1024, "max_completion_length": 2048}, 1024, 2048, 3072),
        ("vapo", {"max_prompt_length": 1024, "max_completion_length": 2048}, 1024, 2048, 3072),
        ("compaction_rl", {"max_prompt_length": 2048, "max_completion_length": 4096}, 2048, 4096, 6144),
        ("grpo", {"max_prompt_length": 2048, "max_completion_length": 4096}, 2048, 4096, 6144),
        ("grpo", {}, 512, 256, 768),
        ("rlvr", {}, 1024, 2048, 3072),
    ]
    from easydel.infra.elarge.types import ELARGE_ONLY_TRAINER_KEYS

    skipped = {"trainer_type", *ELARGE_ONLY_TRAINER_KEYS}
    for trainer_type, extra, exp_prompt, exp_comp, exp_max in cases:
        cfg = normalize_trainer_config({"trainer_type": trainer_type, **extra})
        assert cfg["max_length"] is None, f"{trainer_type} unexpectedly injected max_length={cfg['max_length']}"
        args_cls = get_training_arguments_class(trainer_type)
        payload = {k: v for k, v in cfg.items() if k not in skipped}
        args = args_cls(**payload)
        assert args.max_prompt_length == exp_prompt, f"{trainer_type}: {args.max_prompt_length} != {exp_prompt}"
        assert args.max_completion_length == exp_comp, f"{trainer_type}: {args.max_completion_length} != {exp_comp}"
        assert args.max_length == exp_max, f"{trainer_type}: {args.max_length} != {exp_max}"


# ---------------------------------------------------------------------------
# Iteration 10 final-review regression tests
# ---------------------------------------------------------------------------


def test_sdpo_apply_completion_loss_token_skip_eager_and_jit():
    from easydel.trainers.self_distillation_policy_optimization._fn import _apply_completion_loss_token_skip

    devs = jax.devices()
    mesh = Mesh(np.array(devs[: min(2, len(devs))]), ("dp",))
    replicated = NamedSharding(mesh, PartitionSpec())
    mask = jax.device_put(jnp.ones((2, 6), dtype=jnp.float32), replicated)

    eager_out = _apply_completion_loss_token_skip(mask, 2)
    jit_out = jax.jit(lambda m: _apply_completion_loss_token_skip(m, 2))(mask)

    expected = np.array([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(eager_out), expected, atol=1e-6)
    np.testing.assert_allclose(np.asarray(jit_out), expected, atol=1e-6)


def test_xpo_scheduled_batch_dpo_denom_uses_total_microbatches_product():
    from easydel.trainers.xpo_trainer._fn import _prepare_xpo_scheduled_batch

    base_batch = {
        "prompt_ids": jnp.ones((6, 4), dtype=jnp.int32),
        "pair_valid_mask": jnp.asarray([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float32),
        "_ref_on_policy": jnp.zeros((6, 3), dtype=jnp.float32),
        "_ref_on_ref": jnp.zeros((6, 3), dtype=jnp.float32),
    }

    class _FakeCall:
        def __init__(self, sched_mb: int, grad_accum: int):
            self.batch = dict(base_batch)
            self.schedule = SimpleNamespace(microbatches=sched_mb)
            self._ga = grad_accum

        def get(self, key: str, default=None):
            if key == "gradient_accumulation_steps":
                return self._ga
            return default

    # Case 1: M=1, G=2 -> total_microbatches=2, denom must be 3.0 / 2.0 = 1.5 (must NOT be omitted!).
    out_m1_g2 = _prepare_xpo_scheduled_batch(_FakeCall(sched_mb=1, grad_accum=2))
    assert "_xpo_dpo_denom" in out_m1_g2
    np.testing.assert_allclose(np.asarray(out_m1_g2["_xpo_dpo_denom"]), np.full((6,), 1.5, dtype=np.float32), atol=1e-6)

    # Case 2: M=2, G=3 -> total_microbatches=6, denom must be 3.0 / 6.0 = 0.5 (NOT 3.0 / 2.0!).
    out_m2_g3 = _prepare_xpo_scheduled_batch(_FakeCall(sched_mb=2, grad_accum=3))
    assert "_xpo_dpo_denom" in out_m2_g3
    np.testing.assert_allclose(np.asarray(out_m2_g3["_xpo_dpo_denom"]), np.full((6,), 0.5, dtype=np.float32), atol=1e-6)


def test_grpo_dynamic_sampling_rejected_fresh_candidate_preserves_model_batch_widths():
    grpo = object.__new__(GRPOTrainer)
    grpo.arguments = GRPOConfig(
        dynamic_sampling=True,
        dynamic_sampling_max_attempts=3,
        dynamic_sampling_resample_mode="fresh_prompts",
        num_generations=2,
        scale_rewards="group",
        mask_truncated_completions=False,
        max_prompt_length=8,
        max_completion_length=8,
        disable_dropout=False,
    )
    grpo.reward_weights = jnp.asarray([1.0], dtype=jnp.float32)
    grpo.reward_func_names = ["r0"]
    grpo.reward_funcs = [lambda **kw: [0.0]]
    grpo.scale_rewards = "group"
    grpo.multi_objective_aggregation = "sum_then_normalize"
    grpo._group_reduction = "mean"
    grpo._pad_token_id = 0
    grpo.processing_class = SimpleNamespace(pad_token_id=0)

    def _make_rollout(prompt_w: int, pos_w: int, rewards: list[float]):
        mb = {
            "prompt_ids": jnp.ones((2, prompt_w), dtype=jnp.int32),
            "prompt_mask": jnp.ones((2, prompt_w), dtype=jnp.int32),
            "position_ids": jnp.arange(pos_w, dtype=jnp.int32)[None, :].repeat(2, axis=0),
            "completion_ids": jnp.ones((4, 3), dtype=jnp.int32),
            "completion_mask": jnp.ones((4, 3), dtype=jnp.int32),
        }
        return _ScoredRollout(
            model_batch=mb,
            metrics={"generation_time": 0.0},
            rewards_per_func=jnp.asarray(rewards, dtype=jnp.float32)[:, None],
            reward_weights=grpo.reward_weights,
        )

    # Initial batch has zero-variance group 0 ([1, 1]) and valid group 1 ([0, 1]), prompt width = 4.
    initial = _make_rollout(prompt_w=4, pos_w=4, rewards=[1.0, 1.0, 0.0, 1.0])
    # Fresh candidate has wider prompt_ids (width=6) AND incompatible position_ids (width=6 vs 4) -> rejected.
    bad_cand = _make_rollout(prompt_w=6, pos_w=6, rewards=[0.0, 1.0, 0.0, 1.0])

    calls = {"n": 0}

    def _fake_generate(state, batch, is_train):
        calls["n"] += 1
        return bad_cand

    grpo._generate_and_score_batch = _fake_generate
    grpo._dynamic_sampling_fetch_batch_fn = lambda: {"input_ids": jnp.ones((2, 6), dtype=jnp.int32)}

    out = grpo._apply_dynamic_sampling(
        state=SimpleNamespace(step=jnp.int32(0)),
        batch={"input_ids": jnp.ones((2, 4), dtype=jnp.int32)},
        scored=initial,
    )
    assert calls["n"] == 2
    assert out.metrics["dynamic_sampling/attempts"] == 3
    # Widths must NOT have been mutated to 6 when candidate was rejected.
    assert out.model_batch["prompt_ids"].shape == (2, 4)
    assert out.model_batch["prompt_mask"].shape == (2, 4)
    assert out.model_batch["position_ids"].shape == (2, 4)


def test_agent_flow_ppo_adapt_runs_cleanly_on_multidevice_replicated_sharding():
    devs = jax.devices()
    mesh = Mesh(np.array(devs[: min(2, len(devs))]), ("dp",))
    replicated = NamedSharding(mesh, PartitionSpec())

    def _compute_adv_ret(rewards, values, mask):
        return rewards - values, rewards, {}

    inner_trainer = SimpleNamespace(
        arguments=SimpleNamespace(
            gamma=1.0,
            lam=1.0,
            kl_coef=0.0,
            positive_reward_threshold=0.5,
            whiten_rewards=False,
            whiten_advantages=False,
        ),
        _all_gather=lambda x: jax.device_put(jnp.asarray(x), replicated),
        _compute_advantages_and_returns=_compute_adv_ret,
    )

    af = object.__new__(AgentFlowTrainer)
    af.trainer = inner_trainer
    af.arguments = SimpleNamespace(
        max_prompt_length=4,
        max_completion_length=4,
        mask_truncated_completions=False,
        exclude_truncated_from_advantage=False,
        reward_mode="terminal",
        context_mode="append",
        token_efficiency_weight=0.0,
        token_efficiency_overlong_weight=0.0,
        token_efficiency_pass_threshold=0.5,
        token_efficiency_soft_budget=None,
        group_size=2,
        advantage_estimator="group_mean",
        scale_rewards="none",
        kl_coef=0.0,
        gamma=1.0,
        lam=1.0,
    )
    af.processing_class = SimpleNamespace(pad_token_id=0)
    af._resolve_pad_token_id = lambda: 0
    af._resolve_widths = lambda: (4, 4)
    af._is_online_dpo = lambda: False
    af._is_ppo_family = lambda: True
    af._is_distillation_or_preference_family = lambda: False
    af._warned_dropped_compaction_segments = True
    af._compute_advantages = lambda rewards, valid, gs: np.where(
        valid > 0, rewards - np.mean(rewards[valid > 0]), 0.0
    ).astype(np.float32)

    ep0 = AgentFlowEpisode(
        prompt_index=0,
        group_id=0,
        prompt_token_ids=[1, 2],
        completion_token_ids=[10, 11, 99, 12],
        action_mask=[1, 1, 0, 1],
        step_rewards=[0.0, 1.0],
        episode_reward=1.0,
        logprobs=[-0.5, -0.5, 0.0, -0.5],
        turns=(
            AgentFlowTurn(
                turn_index=0,
                prompt_text="p",
                action_text="a",
                action_token_ids=[10, 11],
                observation_text="o",
                observation_token_ids=[99],
                reward=0.0,
                terminated=False,
                truncated=False,
            ),
            AgentFlowTurn(
                turn_index=1,
                prompt_text="p",
                action_text="b",
                action_token_ids=[12],
                observation_text="",
                observation_token_ids=[],
                reward=1.0,
                terminated=True,
                truncated=False,
            ),
        ),
    )
    ep1 = AgentFlowEpisode(
        prompt_index=0,
        group_id=0,
        prompt_token_ids=[1, 2],
        completion_token_ids=[20, 21],
        action_mask=[1, 1],
        step_rewards=[0.0],
        episode_reward=0.0,
        logprobs=[-0.4, -0.4],
        turns=(
            AgentFlowTurn(
                turn_index=0,
                prompt_text="p",
                action_text="c",
                action_token_ids=[20, 21],
                observation_text="",
                observation_token_ids=[],
                reward=0.0,
                terminated=True,
                truncated=False,
            ),
        ),
    )

    batch, _metrics = af._adapt_episodes_to_trainer([ep0, ep1], group_size=2, state=None, is_train=True)
    assert batch["positive_mask"].shape == (2,)
    np.testing.assert_allclose(np.asarray(batch["positive_mask"]), np.array([1.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(float(batch["num_positive_tokens"]), 3.0, atol=1e-6)
    # Observation gap token at index 2 of ep0 must have 0 advantage/return; active token at index 3 gets reward 1.0.
    np.testing.assert_allclose(np.asarray(batch["returns"][0]), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(np.asarray(batch["advantages"][0]), np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))

