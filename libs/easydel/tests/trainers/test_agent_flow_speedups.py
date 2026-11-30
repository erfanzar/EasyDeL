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
"""Pure-Python unit tests for AgentFlow continuous batching, dynamic oversampling, and multi-step buffering."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.environments._base import ResetResult, StepResult
from easydel.environments.harnesses import HarnessEnvironment
from easydel.trainers._shared import esurge_generation
from easydel.trainers.agent_flow_trainer import (
    AgentFlowConfig,
    AgentFlowEpisode,
    AgentFlowTrainer,
    select_target_episode_groups,
)
from easydel.trainers.group_relative_policy_optimization import GRPOConfig, GRPOTrainer
from easydel.trainers.training_configurations import TrainingArguments

pytestmark = pytest.mark.cpu_ok


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = "<eos>"
    bos_token = "<bos>"

    def __call__(self, text: str, add_special_tokens: bool = False, **kwargs):
        return {"input_ids": [max(3, min(120, ord(c))) for c in str(text)] or [3]}

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(max(32, min(126, int(i)))) for i in ids if int(i) >= 3)


def _make_episode(
    prompt_index: int,
    group_id: int,
    reward: float,
    *,
    env_error: bool = False,
    comp_tokens: list[int] | None = None,
) -> AgentFlowEpisode:
    toks = list(comp_tokens) if comp_tokens is not None else [10, 11]
    return AgentFlowEpisode(
        prompt_index=prompt_index,
        group_id=group_id,
        prompt_token_ids=[5, 6 + prompt_index],
        completion_token_ids=toks,
        action_mask=[1] * len(toks),
        step_rewards=[reward],
        episode_reward=reward,
        turns=(),
        logprobs=[-0.5] * len(toks),
        env_error=env_error,
    )


def test_config_validation_and_roundtrip_for_speedup_and_zmq_fields():
    cfg = AgentFlowConfig(
        base_trainer_type="gspo",
        continuous_batching=True,
        dynamic_sampling_oversample_factor=2.0,
        turn_timeout_seconds=90.0,
        straggler_cutoff_ratio=0.85,
        straggler_grace_seconds=12.5,
        esurge_distributed_coordination="zmq",
        esurge_distributed_control_port=19777,
        esurge_distributed_auth_token="shared-secret",
    )
    restored = AgentFlowConfig.from_dict(cfg.to_dict())
    assert restored.continuous_batching is True
    assert restored.dynamic_sampling_oversample_factor == pytest.approx(2.0)
    assert restored.turn_timeout_seconds == pytest.approx(90.0)
    assert restored.straggler_cutoff_ratio == pytest.approx(0.85)
    assert restored.straggler_grace_seconds == pytest.approx(12.5)
    assert restored.esurge_distributed_coordination == "zmq"
    assert restored.esurge_distributed_control_port == 19777
    assert restored.esurge_distributed_auth_token == "shared-secret"

    with pytest.raises(ValueError, match="dynamic_sampling_oversample_factor"):
        AgentFlowConfig(dynamic_sampling_oversample_factor=0.5)
    with pytest.raises(ValueError, match="turn_timeout_seconds"):
        AgentFlowConfig(turn_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="straggler_cutoff_ratio"):
        AgentFlowConfig(straggler_cutoff_ratio=1.5)
    with pytest.raises(ValueError, match="straggler_grace_seconds"):
        AgentFlowConfig(straggler_grace_seconds=-1.0)
    with pytest.raises(ValueError, match="esurge_distributed_coordination"):
        TrainingArguments(esurge_distributed_coordination="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="esurge_distributed_control_port"):
        TrainingArguments(esurge_distributed_control_port=70000)


def test_esurge_generation_zmq_kwargs_and_token_logprob_extraction():
    args_a = TrainingArguments(
        model_name="qwen-test",
        esurge_distributed_coordination="zmq",
        esurge_distributed_control_port=19888,
        shuffle_seed_train=77,
    )
    args_b = TrainingArguments(
        model_name="qwen-test",
        esurge_distributed_coordination="zmq",
        esurge_distributed_control_port=19888,
        shuffle_seed_train=77,
    )
    kw_a = esurge_generation.engine_kwargs(args_a, prompt_len=64, max_new_tokens=32)
    kw_b = esurge_generation.engine_kwargs(args_b, prompt_len=64, max_new_tokens=32)
    assert kw_a["distributed"]["coordination"] == "zmq"
    assert kw_a["distributed"]["distributed_control_port"] == 19888
    assert kw_a["distributed"]["distributed_auth_token"] == kw_b["distributed"]["distributed_auth_token"]
    assert len(kw_a["distributed"]["distributed_auth_token"]) == 32

    args_explicit = TrainingArguments(
        model_name="qwen-test",
        esurge_distributed_coordination="zmq",
        esurge_distributed_auth_token="explicit-token",
    )
    kw_exp = esurge_generation.engine_kwargs(args_explicit, prompt_len=64, max_new_tokens=32)
    assert kw_exp["distributed"]["distributed_auth_token"] == "explicit-token"

    req_out = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                token_ids=[10, 20, 30, 40],
                logprobs=[
                    {10: SimpleNamespace(logprob=-0.1)},
                    {20: SimpleNamespace(logprob=-0.2)},
                    {30: SimpleNamespace(logprob=-0.3)},
                    {40: SimpleNamespace(logprob=-0.4)},
                ],
                finish_reason="stop",
            )
        ]
    )
    toks, lps, reason = esurge_generation.extract_completion_tokens_and_logps(req_out, max_new_tokens=3)
    assert toks == [10, 20, 30]
    assert lps == pytest.approx([-0.1, -0.2, -0.3])
    assert reason == "stop"

    abort_out = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[10], logprobs=None, finish_reason="abort")])
    toks2, lps2, reason2 = esurge_generation.extract_completion_tokens_and_logps(abort_out)
    assert toks2 == [10]
    assert lps2 is None
    assert reason2 == "abort"


def test_select_target_episode_groups_prioritizes_informative_and_preserves_shape():
    # Group 0: zero variance (all 1.0), finished first (order 0)
    # Group 1: informative (0.0, 1.0), finished third (order 2)
    # Group 2: informative (0.0, 1.0), finished second (order 1)
    # Group 3: incomplete (only 1 episode, env_error=True)
    episodes = [
        _make_episode(0, 0, 1.0),
        _make_episode(0, 1, 1.0),
        _make_episode(1, 2, 0.0),
        _make_episode(1, 3, 1.0),
        _make_episode(2, 4, 1.0),
        _make_episode(2, 5, 0.0),
        _make_episode(3, 6, 0.0, env_error=True),
    ]
    selected, meta = select_target_episode_groups(
        episodes,
        target_num_groups=2,
        group_size=2,
        prefer_informative=True,
        completion_order={0: 0, 2: 1, 1: 2},
    )
    assert len(selected) == 4
    assert meta["agent_flow/oversampled_groups"] == 4.0
    assert meta["agent_flow/selected_informative_groups"] == 2.0
    # Group 2 finished before Group 1, so Group 2 becomes new prompt_index=0 and Group 1 becomes prompt_index=1.
    assert [ep.prompt_index for ep in selected] == [0, 0, 1, 1]
    assert [ep.group_id for ep in selected] == [0, 1, 2, 3]
    assert [ep.episode_reward for ep in selected] == [1.0, 0.0, 0.0, 1.0]

    # When fewer informative groups exist than target_num_groups, falls back cleanly to complete valid groups.
    selected_3, meta_3 = select_target_episode_groups(
        episodes,
        target_num_groups=3,
        group_size=2,
        prefer_informative=True,
        completion_order={0: 0, 2: 1, 1: 2},
    )
    assert len(selected_3) == 6
    assert meta_3["agent_flow/selected_informative_groups"] == 2.0
    # Group 0 fills the 3rd slot (tier 1) ahead of incomplete Group 3 (tier 2).
    assert [ep.episode_reward for ep in selected_3[4:6]] == [1.0, 1.0]


class _FakeContinuousESurge:
    """Thread-safe fake eSurge that serves concurrent generate() calls without turn barriers and supports abort()."""

    is_coordination_leader = True

    def __init__(self, *, slow_prompt_marker: int | None = None, slow_delay_s: float = 5.0):
        self.slow_prompt_marker = slow_prompt_marker
        self.slow_delay_s = slow_delay_s
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._aborted: set[str] = set()
        self.aborted_request_ids: list[str] = []
        self.max_concurrent = 0
        self._inflight = 0
        self.num_running_requests = 0
        self.num_pending_requests = 0
        self.paused = False

    def generate(self, prompts, sampling_params=None, request_id=None, use_tqdm=False, prompt_token_ids=None):
        del prompts, use_tqdm
        rid = request_id[0] if isinstance(request_id, list) else str(request_id)
        p_ids = prompt_token_ids[0] if prompt_token_ids else []
        is_slow = self.slow_prompt_marker is not None and self.slow_prompt_marker in p_ids
        ev = threading.Event()
        with self._lock:
            self._events[rid] = ev
            self._inflight += 1
            self.num_running_requests = self._inflight
            self.max_concurrent = max(self.max_concurrent, self._inflight)
            already_aborted = rid in self._aborted
        try:
            if not already_aborted:
                delay = self.slow_delay_s if is_slow else 0.01
                ev.wait(timeout=delay)
            with self._lock:
                was_aborted = rid in self._aborted
            if was_aborted:
                return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[], logprobs=[], finish_reason="abort")])]
            toks = [65, 66]  # "AB"
            lps = [{65: SimpleNamespace(logprob=-0.2)}, {66: SimpleNamespace(logprob=-0.3)}]
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=toks, logprobs=lps, finish_reason="stop")])]
        finally:
            with self._lock:
                self._events.pop(rid, None)
                self._inflight -= 1
                self.num_running_requests = self._inflight

    def abort_request(self, rid: str) -> None:
        with self._lock:
            self._aborted.add(rid)
            self.aborted_request_ids.append(rid)
            ev = self._events.get(rid)
        if ev is not None:
            ev.set()

    def pause(self) -> None:
        self.paused = True


class _MockHTTPBenchHarnessEnv(HarnessEnvironment):
    """Lightweight HarnessEnvironment subclass that posts real HTTP turns to HarnessTITOGateway."""

    def __init__(self, prompt: str, reward: float, *, turns: int = 2, closed_tracker: list[str] | None = None):
        # Skip heavy sandbox setup; keep HarnessEnvironment isinstance() contract.
        self._prompt = prompt
        self._reward = float(reward)
        self._turns = int(turns)
        self._gateway = None
        self._backend = "local"
        self._session = None
        self._last_trajectories = []
        self._closed_tracker = closed_tracker
        self._closed = False

    def reset(self, seed: int | None = None) -> ResetResult:
        del seed
        return ResetResult(self._prompt, info={"env_error": False})

    def step(self, action: str = "") -> StepResult:
        del action
        assert self._gateway is not None
        _ep_id, api_key = self._gateway.open_episode()
        messages = [{"role": "user", "content": self._prompt}]
        try:
            for turn_idx in range(self._turns):
                body = json.dumps({"model": self._gateway.model_name, "messages": messages}).encode("utf-8")
                req = urllib.request.Request(
                    f"{self._gateway.base_url_v1}/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                assistant_msg = payload["choices"][0]["message"]
                messages.append(assistant_msg)
                if turn_idx + 1 < self._turns:
                    messages.append({"role": "user", "content": f"obs-{turn_idx}"})
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
            self._gateway.finalize_episode(api_key, reward=0.0)
            return StepResult(observation=str(exc), reward=0.0, terminated=True, info={"env_error": True})

        trajs, _meta = self._gateway.finalize_episode(api_key, reward=self._reward)
        self._last_trajectories = trajs
        return StepResult(observation="done", reward=self._reward, terminated=True, info={"env_error": False})

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._closed_tracker is not None:
                self._closed_tracker.append(self._prompt)


def test_continuous_batching_aborts_straggler_without_turn_barrier():
    # Prompt 0 ("FAST") is fast and informative (rewards 1.0, 0.0 across 2 turns).
    # Prompt 1 ("SLOW~") triggers a 10s sleep on turn 0 in fake eSurge (marker ord('~') == 126 -> clamped to 120, use 'Z'=90).
    fake_esurge = _FakeContinuousESurge(slow_prompt_marker=ord("Z"), slow_delay_s=10.0)
    closed_envs: list[str] = []
    reward_cursor = {"FAST": [1.0, 0.0], "ZZZ": [1.0, 0.0]}
    cursor_lock = threading.Lock()

    def _env_factory(prompt: str = "", **_kw):
        with cursor_lock:
            r = reward_cursor[prompt].pop(0)
        return _MockHTTPBenchHarnessEnv(prompt=prompt, reward=r, turns=2, closed_tracker=closed_envs)

    inner_args = GRPOConfig(
        total_batch_size=1,
        num_generations=2,
        max_prompt_length=64,
        max_completion_length=64,
        dynamic_sampling=True,
    )
    stub_inner = SimpleNamespace(
        arguments=inner_args,
        processing_class=_TinyTokenizer(),
        _preprocess_batch_input=lambda s, b, is_train: (b, {}),
        release_generation_runtime=lambda state=None: None,
    )
    af_cfg = AgentFlowConfig(
        base_trainer_type="grpo",
        environment="harness",
        max_workers=4,
        group_size=2,
        max_prompt_length=64,
        max_completion_length=64,
        per_turn_max_tokens=16,
        continuous_batching=True,
        dynamic_sampling_oversample_factor=2.0,
    )
    af = AgentFlowTrainer(arguments=af_cfg, trainer=stub_inner, environment_factory=_env_factory)
    state = SimpleNamespace(model=SimpleNamespace(get_esurge=lambda **_kw: fake_esurge))

    t0 = time.monotonic()
    selected, meta = af._collect_harness_episodes_continuous_esurge(
        state,
        jobs=[
            (0, 0, {"prompt": "FAST"}),
            (0, 1, {"prompt": "FAST"}),
            (1, 2, {"prompt": "ZZZ"}),
            (1, 3, {"prompt": "ZZZ"}),
        ],
        workers=4,
        target_num_groups=1,
        group_size=2,
        prefer_informative=True,
    )
    elapsed = time.monotonic() - t0

    # Must finish almost immediately (< 3s), NOT wait 10s for the ZZZ straggler!
    assert elapsed < 3.0, f"Continuous batching waited for straggler ({elapsed:.2f}s)"
    assert len(selected) == 2
    assert sorted(ep.episode_reward for ep in selected) == [0.0, 1.0]
    assert all(not ep.env_error for ep in selected)
    assert all(len(ep.turns) == 2 for ep in selected)
    assert meta["agent_flow/selected_informative_groups"] == 1.0
    assert meta["agent_flow/aborted_stragglers"] >= 1.0
    assert meta["agent_flow/continuous_batching"] == 1.0
    assert len(fake_esurge.aborted_request_ids) >= 1
    assert "ZZZ" in closed_envs


def test_continuous_batching_per_turn_timeout_aborts_stalled_request():
    fake_esurge = _FakeContinuousESurge(slow_prompt_marker=ord("Z"), slow_delay_s=10.0)

    def _env_factory(prompt: str = "", **_kw):
        return _MockHTTPBenchHarnessEnv(prompt=prompt, reward=1.0, turns=1)

    inner_args = GRPOConfig(
        total_batch_size=1,
        num_generations=1,
        max_prompt_length=64,
        max_completion_length=64,
    )
    stub_inner = SimpleNamespace(
        arguments=inner_args,
        processing_class=_TinyTokenizer(),
        _preprocess_batch_input=lambda s, b, is_train: (b, {}),
        release_generation_runtime=lambda state=None: None,
    )
    af_cfg = AgentFlowConfig(
        base_trainer_type="grpo",
        environment="harness",
        max_workers=2,
        group_size=1,
        max_prompt_length=64,
        max_completion_length=64,
        per_turn_max_tokens=16,
        continuous_batching=True,
        turn_timeout_seconds=0.15,
    )
    af = AgentFlowTrainer(arguments=af_cfg, trainer=stub_inner, environment_factory=_env_factory)
    state = SimpleNamespace(model=SimpleNamespace(get_esurge=lambda **_kw: fake_esurge))

    t0 = time.monotonic()
    episodes, meta = af._collect_harness_episodes_continuous_esurge(
        state,
        jobs=[(0, 0, {"prompt": "ZZZ"})],
        workers=1,
        target_num_groups=1,
        group_size=1,
        prefer_informative=False,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    assert len(episodes) == 1
    assert episodes[0].env_error is True
    assert meta["agent_flow/aborted_turns"] == 1.0
    assert len(fake_esurge.aborted_request_ids) == 1


def test_agent_flow_steps_per_generation_buffering_and_chunked_logps_and_oversample_hook():
    """Verify GRPO multi-step buffering, chunked compute_state_logps, and lockstep oversample batch hook."""
    grpo_args = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        steps_per_generation=2,
        num_iterations=2,
        max_prompt_length=16,
        max_completion_length=16,
        esurge_importance_sampling_correction=True,
        ref_logps_chunk_size=4,
    )

    class _MockGRPOInner:
        def __init__(self):
            self.arguments = grpo_args
            self.processing_class = _TinyTokenizer()
            self.steps_per_generation = 2
            self.num_iterations = 2
            self.padding_value = 0
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_fetch_cycle_pos = 0
            self._grpo_cached_raw_batch = None
            self.dataloader_train = object()
            self.state_logps_chunk_shapes: list[tuple[int, int]] = []
            self.base_pulls = 0

        _generation_reuse_span = GRPOTrainer._generation_reuse_span
        _concat_raw_prompt_batches = GRPOTrainer._concat_raw_prompt_batches
        _slice_model_batch_chunks = staticmethod(GRPOTrainer._slice_model_batch_chunks)
        _take_buffered_grpo_batch = GRPOTrainer._take_buffered_grpo_batch
        _store_buffered_grpo_batch = GRPOTrainer._store_buffered_grpo_batch

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

        def _get_next_batch(self, data_iter, dataloader):
            # Emulate GRPOTrainer._get_next_batch pulling steps_per_generation chunks on fresh cycles.
            reuse_span = self._generation_reuse_span()
            if self._grpo_fetch_cycle_pos > 0 and self._grpo_cached_raw_batch is not None:
                self._grpo_fetch_cycle_pos = (self._grpo_fetch_cycle_pos + 1) % reuse_span
                return self._grpo_cached_raw_batch, data_iter
            chunks = [next(data_iter) for _ in range(self.steps_per_generation)]
            self.base_pulls += len(chunks)
            combined = self._concat_raw_prompt_batches(chunks)
            self._grpo_cached_raw_batch = chunks[0]
            self._grpo_fetch_cycle_pos = 1 % reuse_span
            return combined, data_iter

        def compute_state_logps(self, state, ids, mask, model_kwargs, *, prompt_length, logprob_vocab_chunk_size):
            del state, mask, model_kwargs, logprob_vocab_chunk_size
            self.state_logps_chunk_shapes.append(tuple(int(d) for d in ids.shape))
            return np.full((int(ids.shape[0]), int(ids.shape[1]) - int(prompt_length)), -0.5, dtype=np.float32)

        def _esurge_importance_sampling_ratio(self, policy_logps, sampling_logps, completion_mask):
            del policy_logps, sampling_logps
            return np.ones_like(np.asarray(completion_mask, dtype=np.float32))

        def release_generation_runtime(self, state=None):
            del state

    inner = _MockGRPOInner()

    # Patch BaseTrainer._get_next_batch for the oversample hook's extra chunk pulls.
    from easydel.trainers.base_trainer import BaseTrainer

    orig_base_get_next = BaseTrainer._get_next_batch
    BaseTrainer._get_next_batch = staticmethod(lambda _self, it, _dl: (next(it), it))  # type: ignore[assignment]
    try:
        rollout_calls = 0

        class _StepEnv:
            def __init__(self, prompt: str = "", reward: float = 0.0, **_kw):
                self._prompt = prompt
                self._reward = float(reward)

            def reset(self):
                return ResetResult(self._prompt, info={})

            def step(self, action: str):
                del action
                return StepResult(observation="done", reward=self._reward, terminated=True, info={})

            def close(self):
                pass

        def _gen_turn(_state, _p_ids, _p_txt, _turn_idx):
            nonlocal rollout_calls
            rollout_calls += 1
            return [65, 66], "AB", [-0.5, -0.5]

        af_cfg = AgentFlowConfig(
            base_trainer_type="grpo",
            group_size=2,
            max_prompt_length=16,
            max_completion_length=16,
            max_workers=1,
            dynamic_sampling_oversample_factor=1.5,
        )
        # Use varying rewards across rollouts so groups are informative.
        rew_idx = [0]

        def _env_factory(prompt: str = "", **_kw):
            r = 1.0 if (rew_idx[0] % 2 == 0) else 0.0
            rew_idx[0] += 1
            return _StepEnv(prompt=prompt, reward=r)

        af = AgentFlowTrainer(
            arguments=af_cfg,
            trainer=inner,
            environment_factory=_env_factory,
            generate_turn_fn=_gen_turn,
        )
        # Keep everything pure-NumPy so this orchestration test never invokes XLA compile on CPU.
        af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]

        # Build a stream of raw prompt batches (2 prompts per batch).
        # Fresh cycle needs steps_per_generation=2 base chunks (=4 target groups), oversampled x1.5 -> 6 groups!
        raw_batches = [{"prompts": [f"p{i * 2}", f"p{i * 2 + 1}"]} for i in range(10)]
        data_iter = iter(raw_batches)
        dummy_state = SimpleNamespace(step=0)

        # Step 1: fresh cycle pulls 2 base chunks (4 groups) + 1 extra chunk (2 groups) = 6 groups, target=4.
        raw_1, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
        assert raw_1["_agent_flow_target_num_groups"] == 4
        assert len(raw_1["tasks"]) == 6
        batch_1, metrics_1 = inner._preprocess_batch_input(dummy_state, raw_1, True)
        assert int(batch_1["prompt_ids"].shape[0]) == 4  # total_batch_size(2) * group_size(2)
        assert metrics_1["generation_reused"] == 0
        assert metrics_1["generation_reuse_remaining"] == 3
        # compute_state_logps was chunked to step_rows=4 (2 calls of (4, 32), NEVER (8, 32))!
        assert inner.state_logps_chunk_shapes == [(4, 32), (4, 32)]
        rollouts_after_step1 = rollout_calls
        assert rollouts_after_step1 == 12  # 6 oversampled groups * group_size 2

        # Steps 2, 3, 4: served purely from buffer, NO new data pulls, NO new rollouts!
        seen_prompts = [tuple(np.asarray(batch_1["prompt_ids"]).tolist()[0])]
        for expected_rem in (2, 1, 0):
            raw_k, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
            assert "_agent_flow_target_num_groups" not in raw_k
            batch_k, metrics_k = inner._preprocess_batch_input(dummy_state, raw_k, True)
            assert int(batch_k["prompt_ids"].shape[0]) == 4
            assert metrics_k["generation_reused"] == 1
            assert metrics_k["generation_reuse_remaining"] == expected_rem
            assert rollout_calls == rollouts_after_step1
            seen_prompts.append(tuple(np.asarray(batch_k["prompt_ids"]).tolist()[0]))

        # Two distinct minibatches cycled num_iterations=2 times: [mb0, mb1, mb0, mb1].
        assert seen_prompts[0] != seen_prompts[1]
        assert seen_prompts[0] == seen_prompts[2]
        assert seen_prompts[1] == seen_prompts[3]

        # Step 5: buffer drained & cycle_pos wrapped to 0 -> triggers next fresh oversampled wave!
        raw_5, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
        assert raw_5["_agent_flow_target_num_groups"] == 4
        assert len(raw_5["tasks"]) == 6

        # Also verify raw uncollated list[dict] batches (as emitted by ShardedDataSource / StepBatchPrefetcher
        # before collation) and prefetch lookahead when cycle_pos == 0 while _buffered_grpo_remaining > 0.
        inner._grpo_fetch_cycle_pos = 0
        inner._buffered_grpo_remaining = 1
        list_batches = [
            [
                {"prompt": f"list-p{i * 2}", "verify_script": "true"},
                {"prompt": f"list-p{i * 2 + 1}", "verify_script": "true"},
            ]
            for i in range(6)
        ]
        list_iter = iter(list_batches)
        raw_list_wave, list_iter = inner._get_next_batch(list_iter, inner.dataloader_train)
        assert raw_list_wave["_agent_flow_target_num_groups"] == 4
        assert len(raw_list_wave["tasks"]) == 6
        assert [t["prompt"] for t in raw_list_wave["tasks"]] == [f"list-p{i}" for i in range(6)]
        assert all(t["verify_script"] == "true" for t in raw_list_wave["tasks"])
    finally:
        BaseTrainer._get_next_batch = orig_base_get_next  # type: ignore[method-assign]


class _MockDirectStepEnv:
    """Minimal multi-turn direct-step AgenticEnvironment (like StatefulPythonEnvironment) for mixed waves."""

    uses_tito_gateway = False

    def __init__(self, prompt: str, reward: float, turns: int = 2, closed_tracker: list[str] | None = None):
        self._prompt = prompt
        self._reward = reward
        self._turns = turns
        self._step = 0
        self._closed_tracker = closed_tracker

    def reset(self) -> ResetResult:
        self._step = 0
        return ResetResult(observation=self._prompt, info={})

    def step(self, action: str) -> StepResult:
        self._step += 1
        done = self._step >= self._turns
        return StepResult(
            observation="" if done else f"obs-{self._step}",
            reward=self._reward if done else 0.0,
            terminated=done,
            truncated=False,
            info={"action_len": len(action)},
        )

    def close(self) -> None:
        if self._closed_tracker is not None:
            self._closed_tracker.append(self._prompt)


def test_continuous_batching_and_lockstep_heterogeneous_harness_and_step_envs():
    """Verify a single wave mixing gateway HarnessEnvironment and direct-step envs runs cleanly in both modes."""
    fake_esurge = _FakeContinuousESurge()
    closed_envs: list[str] = []

    def _mixed_factory(prompt: str = "", kind: str = "harness", reward: float = 1.0, **_kw):
        if kind == "harness":
            return _MockHTTPBenchHarnessEnv(prompt=prompt, reward=reward, turns=2, closed_tracker=closed_envs)
        return _MockDirectStepEnv(prompt=prompt, reward=reward, turns=2, closed_tracker=closed_envs)

    _mixed_factory.uses_tito_gateway = True

    inner_args = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        max_prompt_length=64,
        max_completion_length=64,
    )
    stub_inner = SimpleNamespace(
        arguments=inner_args,
        processing_class=_TinyTokenizer(),
        _preprocess_batch_input=lambda s, b, is_train: (b, {}),
        release_generation_runtime=lambda state=None: None,
    )
    af_cfg = AgentFlowConfig(
        base_trainer_type="grpo",
        environment="auto",
        max_turns=3,
        max_workers=4,
        group_size=2,
        max_prompt_length=64,
        max_completion_length=64,
        per_turn_max_tokens=16,
        continuous_batching=True,
    )
    af = AgentFlowTrainer(arguments=af_cfg, trainer=stub_inner, environment_factory=_mixed_factory)
    assert af._is_harness_rollout_mode() is True
    state = SimpleNamespace(model=SimpleNamespace(get_esurge=lambda **_kw: fake_esurge))

    jobs = [
        (0, 0, {"prompt": "GW0", "kind": "harness", "reward": 1.0}),
        (0, 1, {"prompt": "GW1", "kind": "harness", "reward": 0.0}),
        (1, 2, {"prompt": "STEP0", "kind": "step", "reward": 1.0}),
        (1, 3, {"prompt": "STEP1", "kind": "step", "reward": 0.25}),
    ]
    selected, meta = af._collect_harness_episodes_continuous_esurge(
        state,
        jobs=jobs,
        workers=4,
        target_num_groups=2,
        group_size=2,
        prefer_informative=False,
    )
    assert len(selected) == 4
    assert all(not ep.env_error for ep in selected)
    assert [ep.episode_reward for ep in selected] == [1.0, 0.0, 1.0, 0.25]
    assert all(len(ep.turns) == 2 for ep in selected)
    assert all(any(m == 1 for m in ep.action_mask) for ep in selected)
    assert all(ep.logprobs is not None and len(ep.logprobs) == len(ep.completion_token_ids) for ep in selected)
    assert meta["agent_flow/continuous_batching"] == 1.0
    assert set(closed_envs) == {"GW0", "GW1", "STEP0", "STEP1"}

    # Also verify heterogeneous lockstep host0 collection preserves order and rewards.
    closed_envs.clear()
    lockstep_eps = af._collect_episodes_lockstep_host0(
        jobs=jobs,
        workers=4,
        gen_cb=lambda p_ids, _p_txt, _t_idx: ([65, 66], "AB", [-0.1, -0.2]),
    )
    assert len(lockstep_eps) == 4
    assert all(not ep.env_error for ep in lockstep_eps)
    assert [ep.episode_reward for ep in lockstep_eps] == [1.0, 0.0, 1.0, 0.25]
    assert set(closed_envs) == {"GW0", "GW1", "STEP0", "STEP1"}
