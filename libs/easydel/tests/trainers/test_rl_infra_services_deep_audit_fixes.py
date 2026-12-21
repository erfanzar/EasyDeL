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

"""TPU regression tests for Iteration 7 deep-audit fixes across _shared, _services, loop, MPMD & async infra."""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.infra.errors import EasyDeLBreakRequest, EasyDeLTimerError
from easydel.trainers._services import generation as gen_service
from easydel.trainers._services import telemetry as telemetry_service
from easydel.trainers._shared import continuous_rollout, esurge_generation, sequence_bucketing
from easydel.trainers._shared.environment import _default_tool_call_parser, _make_regex_parser
from easydel.trainers._shared.off_policy import (
    behavior_parity_ok,
    behavior_policy_terms,
    check_startup_behavior_parity,
    summarize_behavior_sums,
)
from easydel.trainers.async_rollout_mixin import AsyncRolloutMixin, AsyncRolloutResult
from easydel.trainers.batch_placement import place_batch
from easydel.trainers.batch_prefetcher import TrainBatchPrefetcher
from easydel.trainers.group_relative_policy_optimization.grpo_config import GRPOConfig
from easydel.trainers.group_relative_policy_optimization.grpo_trainer import GRPOTrainer
from easydel.trainers.metrics import LossMetrics
from easydel.trainers.trainer.trainer import Trainer
from easydel.trainers.training_utils import (
    ScheduledLossAdapter,
    _compile_scheduled_training_step,
    _run_scheduled_value_and_grad,
)
from jax import numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

# ---------------------------------------------------------------------------
# 1. sequence_bucketing.py
# ---------------------------------------------------------------------------


def test_sequence_bucketing_sdpo_teacher_alignment_and_active_tail_guard():
    # P = 4, C = 12, P_t = 6 => teacher width = 18. Only first 3 completion tokens active.
    batch = {
        "prompt_ids": jnp.ones((2, 4), dtype=jnp.int32),
        "prompt_mask": jnp.ones((2, 4), dtype=jnp.int32),
        "completion_ids": jnp.ones((2, 12), dtype=jnp.int32),
        "completion_mask": jnp.concatenate([jnp.ones((2, 3), dtype=jnp.int32), jnp.zeros((2, 9), dtype=jnp.int32)], 1),
        "teacher_ids": jnp.arange(36, dtype=jnp.int32).reshape(2, 18),
        "teacher_mask": jnp.concatenate([jnp.ones((2, 9), dtype=jnp.int32), jnp.zeros((2, 9), dtype=jnp.int32)], 1),
    }
    bucketed, eff_w = sequence_bucketing.bucket_right_padded_batch(
        batch, sequence_length_buckets=(8, 12, 16), sync_multihost=False
    )
    assert eff_w == 8
    assert bucketed["completion_ids"].shape == (2, 4)
    # teacher_prompt_length invariant: 18 - 12 == 6 == 10 - 4
    assert bucketed["teacher_ids"].shape == (2, 10)
    assert bucketed["teacher_mask"].shape == (2, 10)
    assert int(bucketed["teacher_ids"].shape[1]) - int(bucketed["completion_ids"].shape[1]) == 6

    # If teacher_mask has active tokens further out (up to index 15 => 10 completion tokens),
    # bucketing must not clip active teacher tokens.
    batch_long_teacher = dict(batch)
    batch_long_teacher["teacher_mask"] = jnp.concatenate(
        [jnp.ones((2, 16), dtype=jnp.int32), jnp.zeros((2, 2), dtype=jnp.int32)], 1
    )
    bucketed2, eff_w2 = sequence_bucketing.bucket_right_padded_batch(
        batch_long_teacher, sequence_length_buckets=(8, 12, 16), sync_multihost=False
    )
    assert eff_w2 is None
    assert bucketed2["teacher_ids"].shape == (2, 18)


def test_sequence_bucketing_nash_md_gkd_cached_distill_online_rl_and_mrope():
    # Nash-MD ref_token_logps trimmed in Layout 1
    nash_batch = {
        "prompt_ids": jnp.ones((2, 4), dtype=jnp.int32),
        "completion_ids": jnp.ones((2, 12), dtype=jnp.int32),
        "completion_mask": jnp.concatenate([jnp.ones((2, 2), dtype=jnp.int32), jnp.zeros((2, 10), dtype=jnp.int32)], 1),
        "ref_token_logps": jnp.zeros((2, 12), dtype=jnp.float32),
    }
    nb, nw = sequence_bucketing.bucket_right_padded_batch(
        nash_batch, sequence_length_buckets=(8, 16), sync_multihost=False
    )
    assert nw == 8
    assert nb["ref_token_logps"].shape == (2, 4)

    # GKD assistant_masks + Cached Distillation keys + rank-3 mRoPE position_ids (with B == S edge case!)
    # Use B=16, S=16 so old bug would have sliced batch axis on mRoPE (3, 16, 16)!
    b, s = 16, 16
    attn = jnp.concatenate([jnp.ones((b, 6), dtype=jnp.int32), jnp.zeros((b, s - 6), dtype=jnp.int32)], 1)
    assistant = jnp.concatenate([jnp.ones((b, 7), dtype=jnp.int32), jnp.zeros((b, s - 7), dtype=jnp.int32)], 1)
    causal_batch = {
        "input_ids": jnp.ones((b, s), dtype=jnp.int32),
        "attention_mask": attn,
        "assistant_masks": assistant,
        "teacher_topk_idx": jnp.zeros((b, s, 4), dtype=jnp.int32),
        "teacher_topk_logp": jnp.zeros((b, s, 4), dtype=jnp.float32),
        "teacher_tail_logp": jnp.zeros((b, s), dtype=jnp.float32),
        "loss_group_ids": jnp.zeros((b, s), dtype=jnp.int32),
        "loss_token_weights": jnp.ones((b, s), dtype=jnp.float32),
        "position_ids": jnp.zeros((3, b, s), dtype=jnp.int32),
        # Broadcast (B, 1) advantage must NOT trigger PPO layout misdetection
        "advantages": jnp.ones((b, 1), dtype=jnp.float32),
    }
    cb, cw = sequence_bucketing.bucket_right_padded_batch(
        causal_batch, sequence_length_buckets=(4, 8, 16), sync_multihost=False
    )
    assert cw == 8  # driven by assistant_masks rightmost=7 -> bucket 8
    assert cb["input_ids"].shape == (b, 8)
    assert cb["assistant_masks"].shape == (b, 8)
    assert cb["teacher_topk_idx"].shape == (b, 8, 4)
    assert cb["teacher_topk_logp"].shape == (b, 8, 4)
    assert cb["teacher_tail_logp"].shape == (b, 8)
    assert cb["loss_group_ids"].shape == (b, 8)
    assert cb["loss_token_weights"].shape == (b, 8)
    assert cb["position_ids"].shape == (3, b, 8)  # batch axis b=16 preserved, seq axis sliced to 8!
    assert cb["advantages"].shape == (b, 1)

    # OnlineActorCritic Layout 3: action_end_mask / transition_mask / target_* at width L - 1
    oac_batch = {
        "input_ids": jnp.ones((2, 16), dtype=jnp.int32),
        "attention_mask": jnp.concatenate([jnp.ones((2, 6), dtype=jnp.int32), jnp.zeros((2, 10), dtype=jnp.int32)], 1),
        "action_mask": jnp.concatenate([jnp.ones((2, 5), dtype=jnp.int32), jnp.zeros((2, 10), dtype=jnp.int32)], 1),
        "action_end_mask": jnp.zeros((2, 15), dtype=jnp.int32),
        "transition_mask": jnp.zeros((2, 15), dtype=jnp.int32),
        "target_attention_mask": jnp.zeros((2, 15), dtype=jnp.int32),
        "target_action_mask": jnp.zeros((2, 15), dtype=jnp.int32),
        "target_transition_mask": jnp.zeros((2, 15), dtype=jnp.int32),
        "old_values": jnp.zeros((2, 15), dtype=jnp.float32),
    }
    ob, ow = sequence_bucketing.bucket_right_padded_batch(
        oac_batch, sequence_length_buckets=(8, 16), sync_multihost=False
    )
    assert ow == 8
    assert ob["input_ids"].shape == (2, 8)
    for key in (
        "action_mask",
        "action_end_mask",
        "transition_mask",
        "target_attention_mask",
        "target_action_mask",
        "target_transition_mask",
        "old_values",
    ):
        assert ob[key].shape == (2, 7), key


def test_sequence_bucketing_syncs_labels_tail_veto_across_hosts(monkeypatch):
    # Simulate another host having an unignored label in the trimmed tail (sync returns 1).
    calls = []

    def _fake_sync(val: int) -> int:
        calls.append(val)
        # First call is max_obs=4 -> return 4; second call is tail veto (0 locally, 1 remotely -> return 1).
        return 4 if len(calls) == 1 else 1

    monkeypatch.setattr(sequence_bucketing, "sync_max_int_across_hosts", _fake_sync)
    batch = {
        "input_ids": jnp.ones((2, 16), dtype=jnp.int32),
        "attention_mask": jnp.concatenate([jnp.ones((2, 4), dtype=jnp.int32), jnp.zeros((2, 12), dtype=jnp.int32)], 1),
        "labels": jnp.concatenate([jnp.ones((2, 4), dtype=jnp.int32), jnp.full((2, 12), -100, dtype=jnp.int32)], 1),
    }
    out, eff = sequence_bucketing.bucket_right_padded_batch(
        batch, sequence_length_buckets=(8, 16), sync_multihost=True
    )
    assert eff is None
    assert out["input_ids"].shape == (2, 16)
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 2. off_policy.py + grpo_step fail-closed on NaN/Inf
# ---------------------------------------------------------------------------


def test_off_policy_startup_parity_fails_closed_on_nan_and_does_not_dilute():
    # 90% NaN + 10% severe drift (lr = 0.8 => k3 = exp(0.8)-1-0.8 = 0.4255)
    learner = jnp.zeros((1, 10), dtype=jnp.float32)
    behavior = jnp.asarray([[jnp.nan] * 9 + [-0.8]], dtype=jnp.float32)
    mask = jnp.ones((1, 10), dtype=jnp.float32)

    terms = behavior_policy_terms(learner, behavior, mask)
    summary = summarize_behavior_sums(terms.sums)
    expected_k3 = float(np.expm1(0.8) - 0.8)
    np.testing.assert_allclose(float(summary["off_policy/behavior_k3"]), expected_k3, rtol=1e-4)
    assert float(summary["off_policy/nonfinite_tokens"]) == 9.0
    assert not bool(
        behavior_parity_ok(
            summary["off_policy/behavior_k3"],
            summary["off_policy/tail_fraction"],
            k3_max=10.0,
            tail_fraction_max=1.0,
            nonfinite_tokens=summary["off_policy/nonfinite_tokens"],
        )
    )
    with pytest.raises(RuntimeError, match="nonfinite tokens"):
        check_startup_behavior_parity(summary, k3_max=10.0, tail_fraction_max=1.0)

    # All-NaN case: previously k3=0.0, tail_fraction=0.0 silently PASSED!
    all_nan_behavior = jnp.full((1, 4), jnp.nan, dtype=jnp.float32)
    terms_nan = behavior_policy_terms(jnp.zeros((1, 4), dtype=jnp.float32), all_nan_behavior, jnp.ones((1, 4)))
    summary_nan = summarize_behavior_sums(terms_nan.sums)
    assert not bool(
        behavior_parity_ok(
            summary_nan["off_policy/behavior_k3"],
            summary_nan["off_policy/tail_fraction"],
            k3_max=0.05,
            tail_fraction_max=0.05,
            nonfinite_tokens=summary_nan["off_policy/nonfinite_tokens"],
        )
    )
    with pytest.raises(RuntimeError, match="nonfinite tokens"):
        check_startup_behavior_parity(summary_nan, k3_max=0.05, tail_fraction_max=0.05)


# ---------------------------------------------------------------------------
# 3. continuous_rollout.py, esurge_generation.py, environment.py
# ---------------------------------------------------------------------------


def test_continuous_rollout_serialization_preserves_chat_and_none_prompts_and_aborted_logprobs():
    chat_msgs = [{"role": "user", "content": "Solve 2+2."}]
    outputs = [
        RequestOutput(
            request_id="r-chat",
            prompt=chat_msgs,  # type: ignore[arg-type]
            prompt_token_ids=[1, 2],
            finished=True,
            outputs=[CompletionOutput(index=0, text="4", token_ids=[3], logprobs=None, finish_reason="stop")],
        ),
        RequestOutput(
            request_id="r-none",
            prompt=None,  # type: ignore[arg-type]
            prompt_token_ids=[4],
            finished=True,
            outputs=[CompletionOutput(index=0, text="x", token_ids=[5], logprobs=None, finish_reason="stop")],
        ),
    ]
    restored = continuous_rollout.deserialize_request_outputs(continuous_rollout.serialize_request_outputs(outputs))
    assert restored[0].prompt == chat_msgs
    assert restored[1].prompt is None

    # Aborted output when sampling_params.logprobs is None must emit logprobs=None so outputs_to_arrays won't crash.
    class _FakeESurge:
        def generate(self, **kwargs):
            return [
                RequestOutput(
                    request_id="ok",
                    prompt="p1",
                    prompt_token_ids=[10],
                    finished=True,
                    outputs=[CompletionOutput(index=0, text="hi", token_ids=[11], logprobs=None, finish_reason="stop")],
                )
            ]

    sp = SimpleNamespace(n=1, logprobs=None, max_tokens=4)
    session = continuous_rollout.ContinuousRolloutSession(_FakeESurge(), sp)
    ok_out = session.generate_request_output("p1", prompt_token_ids=[10], sampling_params=sp)
    session.stop_event.set()
    aborted_out = session.generate_request_output("p2", prompt_token_ids=[12], sampling_params=sp)
    assert aborted_out.outputs[0].logprobs is None

    packed = esurge_generation.outputs_to_arrays(
        [ok_out, aborted_out],
        input_ids=None,
        attention_mask=None,
        return_prompts=["p1", "p2"],
        pad_token_id=0,
        max_seq_len=4,
        max_new_tokens=4,
    )
    assert packed.sampling_per_token_logps is None
    assert packed.finish_reason_records == ["stop", "abort"]


def test_continuous_rollout_drain_and_worker_error_cutoff():
    aborted: list[str] = []

    class _SlowESurge:
        num_running_requests = 0
        num_pending_requests = 0

        def abort_request(self, rid: str):
            aborted.append(rid)

        def generate(self, **kwargs):
            raise ValueError("boom")

    sp = SimpleNamespace(n=1, logprobs=None, max_tokens=4)
    session = continuous_rollout.ContinuousRolloutSession(_SlowESurge(), sp)
    session.active_req_ids.add("stray-1")
    session.drain_and_close(drain_timeout_s=0.05)
    assert session.stop_event.is_set()
    assert "stray-1" in aborted

    session2 = continuous_rollout.ContinuousRolloutSession(_SlowESurge(), sp)
    with pytest.raises(RuntimeError, match="boom"):
        continuous_rollout.run_continuous_prompt_rollout(
            session2, prompts=["a", "b"], sampling_params=sp, max_workers=2
        )
    assert session2.stop_event.is_set()


def test_esurge_generation_suffix_prompt_truncation_finish_reason_and_cache_sizing():
    # Overlong text prompt keeps trailing suffix [-max_seq_len:] and truncated completion flips finish_reason -> "length".
    req = RequestOutput(
        request_id="r1",
        prompt="long",
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        finished=True,
        outputs=[
            CompletionOutput(
                index=0,
                text="abcde",
                token_ids=[10, 11, 12, 13, 14],
                logprobs=None,
                finish_reason="stop",
            )
        ],
    )
    toks, _, fr = esurge_generation.extract_completion_tokens_and_logps(req, max_new_tokens=3)
    assert toks == [10, 11, 12]
    assert fr == "length"

    packed = esurge_generation.outputs_to_arrays(
        [req],
        input_ids=None,
        attention_mask=None,
        return_prompts=["long"],
        pad_token_id=0,
        max_seq_len=4,
        max_new_tokens=3,
    )
    np.testing.assert_array_equal(np.asarray(packed.prompt_ids)[0], [3, 4, 5, 6])
    np.testing.assert_array_equal(np.asarray(packed.completion_ids)[0], [10, 11, 12])
    assert packed.finish_reason_records == ["length"]

    # Auto max_cache_tokens covers max_model_len when prompt_len + max_new_tokens > max_length.
    args = SimpleNamespace(
        max_length=128,
        max_prompt_length=None,
        max_completion_length=None,
        generation_max_new_tokens=512,
        total_batch_size=2,
        esurge_hbm_utilization=None,
        esurge_max_num_seqs=2,
        esurge_min_input_pad=None,
        esurge_page_size=128,
        esurge_max_cache_tokens=None,
        esurge_max_num_batched_tokens=None,
        esurge_enable_prefix_caching=None,
        esurge_data_parallelism_axis=None,
        esurge_max_num_seq_buckets=None,
    )
    kw = esurge_generation.engine_kwargs(args, prompt_len=256, max_new_tokens=512)
    assert kw["max_cache_tokens"] >= kw["max_model_len"] * 2


def test_tool_call_parsers_coerce_stringified_and_null_arguments():
    action_str_args = '<tool_call>{"name": "calc", "arguments": "{\\"a\\": 1, \\"b\\": 2}"}</tool_call>'
    action_null_args = '<tool_call>{"name": "ping", "arguments": null}</tool_call>'
    regex_parser = _make_regex_parser(r"<tool_call>\s*(.*?)\s*</tool_call>")

    for parser in (_default_tool_call_parser, regex_parser):
        parsed = parser(action_str_args)
        assert len(parsed) == 1
        assert parsed[0][0] == "calc"
        assert json.loads(parsed[0][1]) == {"a": 1, "b": 2}

        parsed_null = parser(action_null_args)
        assert parsed_null == [("ping", "{}")]


# ---------------------------------------------------------------------------
# 4. batch_placement.py, batch_prefetcher.py, trainer.py & async_rollout_mixin.py
# ---------------------------------------------------------------------------


def test_place_batch_promotes_local_jax_array_without_device_put_when_target_non_addressable(monkeypatch):
    devices = jax.devices()
    mesh = Mesh(np.array(devices[:1]), ("dp",))
    local_arr = jnp.asarray([[1, 2], [3, 4]], dtype=jnp.int32)

    class _FakeRemoteSharding:
        is_fully_addressable = False
        device_set = frozenset({"remote-0", "remote-1"})
        spec = PartitionSpec()

        def is_equivalent_to(self, other, ndim):
            return False

    fake_target = _FakeRemoteSharding()
    callback_called = []

    monkeypatch.setattr(
        "easydel.trainers.batch_placement.batch_leaf_sharding",
        lambda shape, spec, m, key=None: fake_target,
    )
    monkeypatch.setattr(
        jax,
        "device_put",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("device_put must not be called for remote target")),
    )
    monkeypatch.setattr(
        jax,
        "make_array_from_callback",
        lambda shape, sharding, cb: (callback_called.append((shape, sharding)), cb((slice(None), slice(None))))[1],
    )

    placed = place_batch({"input_ids": local_arr}, PartitionSpec(), mesh)
    assert len(callback_called) == 1
    assert callback_called[0] == ((2, 2), fake_target)
    np.testing.assert_array_equal(placed["input_ids"], [[1, 2], [3, 4]])


def test_replay_iterator_close_and_fetch_unbuffered_cursor_update():
    closed = []

    class _ClosableIter(Iterator):
        def __init__(self):
            self.n = 0

        def __next__(self):
            self.n += 1
            return {"x": self.n}

        def close(self):
            closed.append("tail")

    tail = _ClosableIter()
    prefetcher = TrainBatchPrefetcher(
        fetch_fn=lambda it, dl: (next(it), it),
        data_iter=tail,
        dataloader=None,
        data_collator=lambda b: b,
        worker_count=1,
        buffer_size=1,
    )
    replay = prefetcher.data_iter
    prefetcher.close()
    replay.close()
    assert closed == ["tail"]

    # Cursor-style (non-Iterator) fetch_fn with fetch_unbuffered updates data_iter cursor.
    cursor_prefetcher = TrainBatchPrefetcher(
        fetch_fn=lambda idx, dl: ({"x": idx}, idx + 1),
        data_iter=0,
        dataloader=None,
        data_collator=lambda b: b,
        worker_count=1,
        buffer_size=1,
    )
    try:
        extra = cursor_prefetcher.fetch_unbuffered()
        assert "x" in extra
        cursor_val = cursor_prefetcher._last_delivered_iter
        assert isinstance(cursor_val, int) and cursor_val >= 1
    finally:
        cursor_prefetcher.close()


def test_trainer_step_skipped_triggers_grpo_startup_parity_fail_fast():
    grpo = object.__new__(GRPOTrainer)
    grpo.arguments = GRPOConfig(startup_behavior_k3_max=0.01, startup_behavior_tail_fraction_max=0.01)
    grpo._startup_behavior_parity_checked = False
    bad_metrics = LossMetrics(
        loss=jnp.float32(0.0),
        other_metrics={
            "off_policy/behavior_k3": jnp.float32(0.5),
            "off_policy/tail_fraction": jnp.float32(0.5),
            "off_policy/nonfinite_tokens": jnp.float32(0.0),
            "off_policy/step_skipped": jnp.float32(1.0),
        },
    )
    with pytest.raises(RuntimeError, match="parity check failed"):
        grpo.on_step_skipped(state=SimpleNamespace(step=jnp.int32(0)), metrics=bad_metrics, step=0)


def test_async_train_epoch_handles_step_skipped_breaks_and_binds_fresh_fetch():
    on_step_end_calls = []
    on_step_skipped_calls = []
    fetched_extra = []

    class _StubAsyncTrainer(AsyncRolloutMixin):
        def __init__(self):
            self.arguments = SimpleNamespace(
                max_inflight_tasks=1,
                queue_maxsize=1,
                weight_sync_steps=1,
                max_staleness=2,
                request_timeout=30.0,
                heartbeat_stale_after_s=30.0,
                max_consecutive_skipped_steps=2,
                sync_ref_model=True,
                ref_model_sync_steps=1,
                learning_rate=1e-4,
                max_length=16,
                performance_mode=False,
                merge_lora_before_save=False,
                generation_interval=None,
                benchmark_interval=None,
            )
            self.data_collator = lambda b: b
            self.max_training_steps = 10
            self.training_batch_size = 2
            self._backward_flops_per_token = 0.0
            self._extra_backward_flops_per_token = 0.0
            self.scheduler = None
            self.ref_state = SimpleNamespace(graphstate={"w": 1})
            self.train_tracker = SimpleNamespace(trace_compilation=lambda: _NullCtx())
            self._async_grpo_train_compiled_once = False
            self.model_state = None

        def _get_next_batch(self, it, dl):
            return next(it), it

        def _sync_rollout_snapshot(self, prev, state, step, **kw):
            return SimpleNamespace(state=state, policy_step=step, nbytes=0, release=lambda: None), 0.0

        def _preprocess_async_rollout(self, *, state, batch, produced_at_step):
            # Verify _dynamic_sampling_fetch_batch_fn is bound inside async loop!
            if not fetched_extra and callable(getattr(self, "_dynamic_sampling_fetch_batch_fn", None)):
                fetched_extra.append(self._dynamic_sampling_fetch_batch_fn())
            return AsyncRolloutResult(
                batch=batch, informations={}, preprocessing_time=0.0, produced_at_step=produced_at_step
            )

        def _execute_preprocessed_train_step(self, *, state, batch, informations):
            # Always skip update (step stays 0)
            metrics = LossMetrics(
                loss=jnp.float32(0.0),
                other_metrics={"off_policy/step_skipped": jnp.float32(1.0)},
            )
            return state, metrics, None

        def _maybe_start_profiler(self, step):
            pass

        def apply_training_hooks(self, metrics, **kw):
            return metrics

        def on_step_start(self, *, state, step):
            return state

        def on_step_skipped(self, *, state, metrics, step):
            on_step_skipped_calls.append(step)
            return state, metrics

        def on_step_end(self, *, state, metrics, step):
            on_step_end_calls.append(step)
            return state, metrics

        def log_metrics(self, **kw):
            pass

        def _should_save_tpu_preemption_checkpoint(self, step):
            return False

        def _should_save_eyvan_reclaim_checkpoint(self, step):
            return None

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    tr = _StubAsyncTrainer()
    state = SimpleNamespace(step=jnp.int32(0), graphstate={"w": jnp.float32(1.0)}, esurge_cache_scope_key="scope")
    it = iter([{"id": i} for i in range(20)])
    step_metrics = SimpleNamespace(start_step=lambda: None, calculate=lambda **kw: {})
    metrics_tracker = SimpleNamespace(update=lambda **kw: (0.0, 0.0))

    _, exc, _ = tr._train_epoch_async(
        state=state,
        train_dataset=None,
        train_iter=it,
        metrics_tracker=metrics_tracker,
        step_metrics=step_metrics,
        pbar=None,
        epoch=0,
        epoch_start_step=0,
        epoch_end_step=10,
    )
    assert isinstance(exc, EasyDeLBreakRequest)
    assert len(on_step_skipped_calls) == 2
    assert on_step_end_calls == []  # never corrupted ref_state / checkpoints on skipped step!
    assert len(fetched_extra) == 1  # fresh-prompt fetcher was bound!
    assert getattr(tr, "_dynamic_sampling_fetch_batch_fn", None) is None  # restored cleanly


# ---------------------------------------------------------------------------
# 5. training_utils.py (MPMD _zero_like_safe & prepare_batch batch_size)
# ---------------------------------------------------------------------------


def test_scheduled_zero_like_safe_preserves_non_device0_sharding_and_clears_nan():
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("Need >= 2 TPU cores to test non-device-0 submesh")
    sub_mesh = Mesh(np.array(devices[len(devices) // 2 :]), ("dp",))
    sub_sharding = NamedSharding(sub_mesh, PartitionSpec())
    # Array placed strictly on second half of devices (excluding device 0!) containing NaN
    nan_arr = jax.device_put(np.full((2, 2), np.nan, dtype=np.float32), sub_sharding)
    zero_loss = jax.device_put(np.array(np.nan, dtype=np.float32), sub_sharding)

    loss_acc, grad_acc, aux_acc = _run_scheduled_value_and_grad(
        value_and_grad=lambda gs, mb: (zero_loss, {"w": nan_arr}, {"m": zero_loss}),
        graphstate={"w": nan_arr},
        batch={"x": jnp.zeros((4, 2), dtype=jnp.float32)},
        batch_size=4,
        minibatch_size=2,
        microbatch_weight_fn=lambda gs, mb: 0.0,
    )
    assert float(jax.device_get(loss_acc)) == 0.0
    assert float(jax.device_get(aux_acc["m"])) == 0.0
    np.testing.assert_array_equal(np.asarray(jax.device_get(grad_acc["w"])), np.zeros((2, 2), dtype=np.float32))
    assert grad_acc["w"].sharding.device_set == sub_sharding.device_set


def test_compile_scheduled_training_step_recomputes_batch_size_after_prepare_batch(monkeypatch):
    # Pre-prepared batch has 4 prompt-aligned keys of leading dim B=2 and 3 completion keys of dim B*G=4.
    # prepare_batch expands all leaves to leading dim 4. Scheduled step must slice over batch_size=4, not 2!
    seen_slices = []

    def _dummy_step(state, batch, gradient_accumulation_steps=1, partition_spec=None):
        return state, LossMetrics(loss=jnp.float32(0.0))

    def _prepare(call):
        b = call.batch
        return {
            "prompt_ids": jnp.repeat(b["prompt_ids"], 2, axis=0),
            "completion_ids": b["completion_ids"],
        }

    adapter = ScheduledLossAdapter(
        name="test_recompute_batch_size",
        make_cache_key=lambda call: ("k",),
        make_loss=lambda call: lambda gs, mb: (jnp.float32(0.0), {}),
        prepare_batch=_prepare,
    )
    mesh = Mesh(np.array(jax.devices()[:1]), ("dp",))

    monkeypatch.setattr(
        "easydel.trainers.training_utils._ScheduledValueAndGradCompiler.get",
        lambda self, call: (lambda gs, mb: (seen_slices.append(int(mb["completion_ids"].shape[0])), jnp.float32(0.0), gs, {})[1:]),
    )
    monkeypatch.setattr(
        "easydel.trainers.training_utils._apply_stage_local_gradients",
        lambda **kw: (kw["state"], LossMetrics(loss=jnp.float32(0.0))),
    )

    step = _compile_scheduled_training_step(
        step_fn=_dummy_step,
        mesh=mesh,
        schedule="gpipe",
        batch_argnums=1,
        static_argnums=(),
        adapter=adapter,
    )
    raw_batch = {
        "prompt_ids": jnp.ones((2, 3), dtype=jnp.int32),
        "prompt_mask": jnp.ones((2, 3), dtype=jnp.int32),
        "pixel_values": jnp.ones((2, 4), dtype=jnp.float32),
        "pixel_attention_mask": jnp.ones((2, 4), dtype=jnp.int32),
        "completion_ids": jnp.ones((4, 3), dtype=jnp.int32),
        "completion_mask": jnp.ones((4, 3), dtype=jnp.int32),
        "advantages": jnp.ones((4,), dtype=jnp.float32),
    }
    state = SimpleNamespace(graphstate={"w": jnp.float32(1.0)}, step=jnp.int32(0))
    step(state, raw_batch, gradient_accumulation_steps=2, partition_spec=PartitionSpec())
    # 2 GA chunks of size 4 // 2 = 2 => total rows seen = 4 (not 2!).
    assert seen_slices == [2, 2]


# ---------------------------------------------------------------------------
# 6. base_trainer.py, _services/generation.py, _services/telemetry.py
# ---------------------------------------------------------------------------


def test_base_trainer_deterministic_generation_rng_and_multihost_timer_sync(monkeypatch):
    # Two trainers initialized via BaseTrainer._resolve_generation_seed with generation_seed=None
    # must produce identical deterministic RNG streams (and honor explicit generation_seed).
    from easydel.trainers.base_trainer import BaseTrainer

    args1 = SimpleNamespace(generation_seed=None, shuffle_seed_train=42)
    args2 = SimpleNamespace(generation_seed=None, shuffle_seed_train=42)
    assert BaseTrainer._resolve_generation_seed(args1) == 42
    assert BaseTrainer._resolve_generation_seed(SimpleNamespace(generation_seed=99, shuffle_seed_train=42)) == 99
    assert np.random.default_rng(BaseTrainer._resolve_generation_seed(args1)).integers(0, 1000, size=5).tolist() == (
        np.random.default_rng(BaseTrainer._resolve_generation_seed(args2)).integers(0, 1000, size=5).tolist()
    )

    # Multi-host timer sync: local host has NOT timed out, but rank 0 broadcast says timed out -> raises EasyDeLTimerError!
    from jax.experimental import multihost_utils

    t1 = object.__new__(Trainer)
    t1.arguments = SimpleNamespace(loss_config=None, training_time_seconds=999999.0)
    t1._training_time_start = 1e18
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", lambda arr: np.asarray(1, dtype=np.int32))
    with pytest.raises(EasyDeLTimerError):
        t1.apply_training_hooks(LossMetrics(loss=jnp.float32(1.0)), loss_value=1.0)


def test_generate_via_esurge_enables_detokenize_for_per_prompt_stop_strings():
    captured_per_prompt = []

    class _FakeTrainer:
        arguments = SimpleNamespace(
            generation_temperature=0.7,
            generation_top_p=0.95,
            generation_top_k=64,
            generation_presence_penalty=0.0,
            generation_frequency_penalty=0.0,
            generation_repetition_penalty=1.0,
            generation_max_new_tokens=8,
            max_completion_length=8,
            max_prompt_length=8,
            max_length=16,
            generation_num_return_sequences=1,
            generation_do_sample=True,
            esurge_use_tqdm=False,
            esurge_distributed_coordination="replicated",
            continuous_rollout_enabled=False,
        )
        processing_class = None
        _pad_token_id = 0
        model_state = SimpleNamespace(model=SimpleNamespace(mesh=None))

        def _normalize_esurge_prompts(self, prompts, apply_chat_template):
            return list(prompts)

        def should_detokenize_rollout(self, sp):
            return False

        def can_use_continuous_rollout(self, state):
            return False

        def supports_dynamic_sequence_buckets(self):
            return False

        def get_rollout_esurge(self, **kw):
            return SimpleNamespace(pause=lambda: None)

        def maybe_release_generation_runtime(self, results, **kw):
            return results

    class _FakeModel:
        mesh = None

        def _call_esurge_engine(self, eng, *, prompts, sampling_params, stream=False, use_tqdm=False):
            captured_per_prompt.append(sampling_params)
            return [
                RequestOutput(
                    request_id=f"r-{i}",
                    prompt=p,
                    prompt_token_ids=[1],
                    finished=True,
                    outputs=[
                        CompletionOutput(index=0, text="x", token_ids=[2], logprobs=[{2: -0.1}], finish_reason="stop")
                    ],
                )
                for i, p in enumerate(prompts)
            ]

    from easydel.inference.sampling_params import SamplingParams

    gen_service.generate_via_esurge(
        _FakeTrainer(),
        input_ids=None,
        attention_mask=None,
        prompts=["p0", "p1"],
        processor=None,
        pad_token_id=0,
        sampling_params=SamplingParams(max_tokens=8, temperature=0.7),
        state=SimpleNamespace(model=_FakeModel()),
        apply_chat_template=False,
        all_gather=False,
        release_runtime_after_generation=False,
        clear_esurge_compiled_cache_after_generation=False,
        generate_kwargs={"per_prompt_sampling_params": [{"stop": ["</ans>"]}, {"temperature": 0.5}]},
    )
    assert len(captured_per_prompt) == 2
    assert captured_per_prompt[0].detokenize is True
    assert captured_per_prompt[1].detokenize is False


def test_log_training_generations_to_wandb_avoids_jax_ops_in_rank0_branch(monkeypatch):
    logged = []

    class _FakeRun:
        def log_table(self, *a, **k):
            logged.append((a, k))

        def log_generations(self, *a, **k):
            logged.append((a, k))

    trainer = SimpleNamespace(
        arguments=SimpleNamespace(can_log_metrics=True, use_wandb=False, log_training_generations_to_wandb=False),
        processing_class=None,
        _pad_token_id=0,
        _get_active_eyvan_run=lambda: _FakeRun(),
        _wandb_stringify_generation_value=lambda v: "" if v is None else str(v),
    )
    monkeypatch.setattr(jnp, "sum", lambda *a, **k: (_ for _ in ()).throw(AssertionError("jnp.sum forbidden on rank 0")))
    monkeypatch.setattr(telemetry_service, "_emit_table_snapshot", lambda *a, **k: logged.append((a, k)))

    telemetry_service.log_training_generations_to_wandb(
        trainer,
        state=SimpleNamespace(step=jnp.int32(3)),
        prompts=["hello"],
        completions=["world"],
        completion_mask=jnp.asarray([[1, 1, 0]], dtype=jnp.int32),
        completion_lengths=None,
    )
    assert len(logged) == 1
