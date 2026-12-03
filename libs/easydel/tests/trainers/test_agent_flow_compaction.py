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
"""Pure-Python unit tests for AgentFlow multi-segment compaction training, GRPO slicing, and KL ref bypass."""

from __future__ import annotations

import json
import typing as tp
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.environments._base import ResetResult, StepResult
from easydel.trainers.agent_flow_trainer import (
    AgentFlowCompactedSegment,
    AgentFlowConfig,
    AgentFlowEpisode,
    AgentFlowTrainer,
    AgentFlowTurn,
)
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import _deserialize_episodes, _serialize_episodes
from easydel.trainers.group_relative_policy_optimization import GRPOConfig, GRPOTrainer

pytestmark = pytest.mark.cpu_ok


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = "<eos>"
    bos_token = "<bos>"

    def __call__(self, text: str, add_special_tokens: bool = False, **kwargs):
        del add_special_tokens, kwargs
        return {"input_ids": [max(3, min(120, ord(c))) for c in str(text)] or [3]}

    def decode(self, ids, skip_special_tokens: bool = True):
        del skip_special_tokens
        return "".join(chr(max(32, min(126, int(i)))) for i in ids if int(i) >= 3)


def _make_episode(
    prompt_index: int,
    group_id: int,
    reward: float,
    *,
    prompt_ids: list[int] | None = None,
    comp_ids: list[int] | None = None,
    action_mask: list[int] | None = None,
    logprobs: list[float] | None = None,
    prior_segments: tuple[AgentFlowCompactedSegment, ...] = (),
) -> AgentFlowEpisode:
    p_ids = prompt_ids if prompt_ids is not None else [10 + prompt_index, 20 + group_id]
    c_ids = comp_ids if comp_ids is not None else [65, 66]
    a_mask = action_mask if action_mask is not None else [1] * len(c_ids)
    lps = logprobs if logprobs is not None else [-0.5] * len(c_ids)
    return AgentFlowEpisode(
        prompt_index=prompt_index,
        group_id=group_id,
        prompt_token_ids=p_ids,
        completion_token_ids=c_ids,
        action_mask=a_mask,
        step_rewards=[reward],
        episode_reward=reward,
        turns=(
            AgentFlowTurn(
                turn_index=0,
                prompt_text="p",
                action_text="AB",
                action_token_ids=c_ids,
                observation_text="",
                observation_token_ids=[],
                reward=reward,
                terminated=True,
                truncated=False,
                logprobs=lps,
            ),
        ),
        logprobs=lps,
        env_error=False,
        prior_segments=prior_segments,
    )


def test_agent_flow_config_allow_harness_compaction_json_roundtrip():
    cfg_default = AgentFlowConfig()
    assert cfg_default.allow_harness_compaction is True

    cfg_off = AgentFlowConfig(allow_harness_compaction=False)
    raw = json.loads(cfg_off.to_json_string())
    assert raw["allow_harness_compaction"] is False
    restored = AgentFlowConfig.from_dict(raw)
    assert restored.allow_harness_compaction is False


def test_serialize_and_deserialize_episodes_with_prior_segments_and_backwards_compat():
    seg = AgentFlowCompactedSegment(
        prompt_token_ids=[10, 11, 12],
        completion_token_ids=[65, 66, 67],
        action_mask=[1, 1, 0],
        logprobs=[-0.2, -0.3, 0.0],
        prompt_clipped=True,
        segment_index=0,
    )
    ep = _make_episode(0, 0, 1.0, prior_segments=(seg,))
    raw = _serialize_episodes([ep])
    decoded = _deserialize_episodes(raw)
    assert len(decoded) == 1
    assert decoded[0].prior_segments == (seg,)

    # Backwards compatibility: payload without "prior_segments" key deserializes cleanly.
    legacy = json.loads(raw.decode("utf-8"))
    del legacy[0]["prior_segments"]
    decoded_legacy = _deserialize_episodes(json.dumps(legacy).encode("utf-8"))
    assert decoded_legacy[0].prior_segments == ()


def test_run_single_harness_episode_preserves_all_compacted_segments_and_chronological_turns():
    class _FakeCompactedHarnessEnv:
        def __init__(self):
            self.last_trajectories = [
                # Segment 0 (pre-compaction): 4 prompt tokens (clipped to 3) + 2 act + 1 obs + 1 act
                SimpleNamespace(
                    input_ids=[1, 2, 3, 4, 65, 66, 97, 67],
                    action_mask=[False, False, False, False, True, True, False, True],
                    behavior_logps=[0.0, 0.0, 0.0, 0.0, -0.1, -0.2, 0.0, -0.3],
                ),
                # Segment 1 (post-compaction): 2 summary prompt tokens + 2 act
                SimpleNamespace(
                    input_ids=[8, 9, 68, 69],
                    action_mask=[False, False, True, True],
                    behavior_logps=[0.0, 0.0, -0.4, -0.5],
                ),
            ]

        def reset(self):
            return ResetResult(observation="start", info={})

        def step(self, action: str):
            del action
            return StepResult(observation="done", reward=1.0, terminated=True, truncated=False, info={})

    inner = SimpleNamespace(
        arguments=GRPOConfig(max_prompt_length=3, max_completion_length=16),
        processing_class=_TinyTokenizer(),
        padding_value=0,
        _preprocess_batch_input=lambda s, b, t: (b, {}),
    )
    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", max_prompt_length=3, max_completion_length=16),
        trainer=inner,
        environment_factory=lambda **kw: _FakeCompactedHarnessEnv(),
    )
    ep = af._run_single_harness_episode(_FakeCompactedHarnessEnv(), p_idx=0, grp_id=0, task={"prompt": "hi"}, idx=0)

    assert ep.env_error is False
    assert ep.episode_reward == 1.0
    # Final segment is primary episode trajectory.
    assert ep.prompt_token_ids == [8, 9]
    assert ep.completion_token_ids == [68, 69]
    assert ep.action_mask == [1, 1]
    assert ep.logprobs == [-0.4, -0.5]
    # Earlier segment is preserved (NEVER dropped!) with prompt_w=3 clipping applied.
    assert len(ep.prior_segments) == 1
    seg0 = ep.prior_segments[0]
    assert seg0.segment_index == 0
    assert seg0.prompt_clipped is True
    assert seg0.prompt_token_ids == [2, 3, 4]
    assert seg0.completion_token_ids == [65, 66, 97, 67]
    assert seg0.action_mask == [1, 1, 0, 1]
    assert seg0.logprobs == [-0.1, -0.2, 0.0, -0.3]
    # Turns span seg0 (2 turns) + seg1 (1 turn) chronologically with continuous turn_index and terminal reward.
    assert [t.turn_index for t in ep.turns] == [0, 1, 2]
    assert [t.action_text for t in ep.turns] == ["AB", "C", "DE"]
    assert [t.reward for t in ep.turns] == [0.0, 0.0, 1.0]
    assert [t.terminated for t in ep.turns] == [False, False, True]


@pytest.mark.parametrize(
    ("steps_per_generation", "num_iterations"),
    [
        (2, 2),
        (1, 1),
    ],
)
def test_compaction_static_shape_expansion_padding_chunked_logps_and_grpo_buffer_slicing(
    steps_per_generation: int,
    num_iterations: int,
):
    grpo_args = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        steps_per_generation=steps_per_generation,
        num_iterations=num_iterations,
        max_prompt_length=8,
        max_completion_length=16,
        beta=0.05,
        esurge_importance_sampling_correction=True,
    )

    class _MockGRPO:
        def __init__(self):
            self.arguments = grpo_args
            self.processing_class = _TinyTokenizer()
            self.steps_per_generation = steps_per_generation
            self.num_iterations = num_iterations
            self.padding_value = 0
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_fetch_cycle_pos = 0
            self._grpo_active_reuse_span = 0
            self._pending_grpo_step_rows = None
            self._grpo_cached_raw_batch = None
            self.dataloader_train = object()
            self.ref_state = SimpleNamespace(graphstate="ref_gs", graphother="ref_go")
            self.state_logp_shapes: list[tuple[int, int]] = []
            self.ref_logp_shapes: list[tuple[int, int]] = []
            self.base_pulls = 0

        _generation_reuse_span = GRPOTrainer._generation_reuse_span
        _concat_raw_prompt_batches = GRPOTrainer._concat_raw_prompt_batches
        _slice_model_batch_chunks = staticmethod(GRPOTrainer._slice_model_batch_chunks)
        _take_buffered_grpo_batch = GRPOTrainer._take_buffered_grpo_batch
        _store_buffered_grpo_batch = GRPOTrainer._store_buffered_grpo_batch

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

        def _get_next_batch(self, data_iter, dataloader):
            # Mirror GRPOTrainer._get_next_batch cycle/active_span handling.
            reuse_span = self._generation_reuse_span()
            active_span = max(reuse_span, int(getattr(self, "_grpo_active_reuse_span", 0) or 0))
            cycle_pos = int(getattr(self, "_grpo_fetch_cycle_pos", 0))
            cached_raw = getattr(self, "_grpo_cached_raw_batch", None)
            if active_span > 1 and cycle_pos > 0 and cached_raw is not None:
                next_pos = (cycle_pos + 1) % active_span
                self._grpo_fetch_cycle_pos = next_pos
                if next_pos == 0:
                    self._grpo_active_reuse_span = reuse_span
                return cached_raw, data_iter
            self._grpo_active_reuse_span = reuse_span
            if reuse_span <= 1:
                batch = next(data_iter)
                self.base_pulls += 1
                self._grpo_cached_raw_batch = batch
                self._grpo_fetch_cycle_pos = 0
                return batch, data_iter
            chunks = [next(data_iter) for _ in range(self.steps_per_generation)]
            self.base_pulls += len(chunks)
            combined = self._concat_raw_prompt_batches(chunks)
            self._grpo_cached_raw_batch = chunks[0]
            self._grpo_fetch_cycle_pos = 1 % reuse_span
            return combined, data_iter

        def compute_state_logps(self, state, ids, mask, model_kwargs, *, prompt_length, logprob_vocab_chunk_size):
            del state, mask, model_kwargs, logprob_vocab_chunk_size
            self.state_logp_shapes.append(tuple(int(d) for d in ids.shape))
            return np.full((int(ids.shape[0]), int(ids.shape[1]) - int(prompt_length)), -0.4, dtype=np.float32)

        def compute_refmodel_logps(self, gs, go, ids, mask, model_kwargs):
            del gs, go, mask, model_kwargs
            self.ref_logp_shapes.append(tuple(int(d) for d in ids.shape))
            return np.full((int(ids.shape[0]), int(ids.shape[1]) - 8), -0.6, dtype=np.float32)

        def _esurge_importance_sampling_ratio(self, policy_logps, sampling_logps, completion_mask):
            del policy_logps, sampling_logps
            return np.ones_like(np.asarray(completion_mask, dtype=np.float32))

    inner = _MockGRPO()
    af_cfg = AgentFlowConfig(
        base_trainer_type="grpo",
        group_size=2,
        max_prompt_length=8,
        max_completion_length=16,
        dynamic_sequence_buckets=True,
        sequence_length_buckets=(12, 16, 24),
    )
    af = AgentFlowTrainer(arguments=af_cfg, trainer=inner, environment_factory=lambda **kw: None)
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]

    # Build N = steps_per_generation * 4 episodes; episode 0 compacted once (longer than primary!),
    # episode 2 compacted once -> E = 2 prior segments -> padded to exact multiple of fixed_step_rows=4!
    n_prompts = 2 * steps_per_generation
    episodes: list[AgentFlowEpisode] = []
    for p in range(n_prompts):
        for g in range(2):
            gid = p * 2 + g
            priors: tuple[AgentFlowCompactedSegment, ...] = ()
            if gid == 0:
                # 10 completion tokens (longer than primary's 2) -> forces bucket >= 18 total -> bucket 24 (comp=16)!
                priors = (
                    AgentFlowCompactedSegment(
                        prompt_token_ids=[30, 31],
                        completion_token_ids=[65] * 10,
                        action_mask=[1] * 10,
                        logprobs=[-0.5] * 10,
                        segment_index=0,
                    ),
                )
            elif gid == 2:
                priors = (
                    AgentFlowCompactedSegment(
                        prompt_token_ids=[40, 41],
                        completion_token_ids=[66, 67, 68],
                        action_mask=[1, 1, 1],
                        logprobs=[-0.5, -0.5, -0.5],
                        segment_index=0,
                    ),
                )
            episodes.append(_make_episode(p, gid, 1.0 if g == 0 else 0.0, prior_segments=priors))

    dummy_state = SimpleNamespace(step=0, graphstate="pol_gs", graphother="pol_go")
    full_batch, metrics = af._adapt_episodes_to_trainer(episodes, group_size=2, state=dummy_state, is_train=True)

    fixed_step_rows = 4
    expected_num_chunks = steps_per_generation + 1  # N + 2 padded up to next multiple of 4
    expected_total_rows = expected_num_chunks * fixed_step_rows
    assert int(full_batch["prompt_ids"].shape[0]) == expected_total_rows
    assert int(full_batch["completion_ids"].shape[0]) == expected_total_rows
    # Dynamic bucket accounted for prior segment length (10) -> comp_width == 16 (not 4)!
    assert int(full_batch["completion_ids"].shape[1]) == 16
    assert metrics["agent_flow/compacted_episodes"] == 2.0
    assert metrics["agent_flow/compaction_segments"] == 2.0
    assert metrics["agent_flow/total_training_segments"] == float(len(episodes) + 2)

    # Prior segments inherited exact episode-level advantages of parents (ep 0 and ep 2).
    adv = np.asarray(full_batch["advantages"])
    assert np.isclose(adv[len(episodes)], adv[0])
    assert np.isclose(adv[len(episodes) + 1], adv[2])

    # Filler rows (tail 2 rows) are zero-masked with 1 active prompt token so attention softmax stays valid.
    cmask = np.asarray(full_batch["completion_mask"])
    cattn = np.asarray(full_batch["completion_attention_mask"])
    pmask = np.asarray(full_batch["prompt_mask"])
    dweights = np.asarray(full_batch["difficulty_weights"])
    erew = np.asarray(full_batch["environment_rewards"])
    for pad_idx in range(len(episodes) + 2, expected_total_rows):
        assert int(np.sum(cmask[pad_idx])) == 0
        assert int(np.sum(cattn[pad_idx])) == 0
        assert float(adv[pad_idx]) == 0.0
        assert float(dweights[pad_idx]) == 0.0
        assert float(erew[pad_idx]) == 0.0
        assert int(np.sum(pmask[pad_idx])) == 1

    # Both compute_state_logps and compute_refmodel_logps ALWAYS ran with static chunk shape (4, 24)!
    assert inner.state_logp_shapes == [(4, 24)] * expected_num_chunks
    assert inner.ref_logp_shapes == [(4, 24)] * expected_num_chunks

    # Now drive _get_next_batch + _store_buffered_grpo_batch + _take_buffered_grpo_batch across the full expanded cycle!
    raw_batches = [{"prompts": [f"p{i * 2}", f"p{i * 2 + 1}"]} for i in range(10)]
    data_iter = iter(raw_batches)
    _, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
    pulls_after_wave1 = inner.base_pulls
    assert pulls_after_wave1 == steps_per_generation

    first_mb, first_metrics = inner._store_buffered_grpo_batch(full_batch, metrics)
    expected_span = expected_num_chunks * num_iterations
    assert int(first_mb["prompt_ids"].shape[0]) == fixed_step_rows
    assert first_metrics["generation_reuse_span"] == expected_span
    assert first_metrics["generation_reuse_remaining"] == expected_span - 1

    for step_idx in range(1, expected_span):
        _, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
        assert inner.base_pulls == pulls_after_wave1  # ZERO extra dataloader pulls while draining compacted chunks!
        taken = inner._take_buffered_grpo_batch()
        assert taken is not None
        mb, mb_metrics = taken
        assert int(mb["prompt_ids"].shape[0]) == fixed_step_rows
        assert mb_metrics["generation_reused"] == 1
        assert mb_metrics["generation_reuse_remaining"] == expected_span - 1 - step_idx

    assert inner._take_buffered_grpo_batch() is None
    # Next step cleanly triggers wave 2!
    _, data_iter = inner._get_next_batch(data_iter, inner.dataloader_train)
    assert inner.base_pulls == pulls_after_wave1 + steps_per_generation

    # During eval (is_train=False), do NOT expand batch row count beyond N episodes.
    eval_batch, eval_metrics = af._adapt_episodes_to_trainer(episodes, group_size=2, state=dummy_state, is_train=False)
    assert int(eval_batch["prompt_ids"].shape[0]) == len(episodes)
    assert eval_metrics["agent_flow/compacted_episodes"] == 2.0


def test_agent_flow_ref_bypass_loop_core_uses_policy_state_for_grpo_and_ppo():
    # 1. GRPO/GSPO path: ref_state is None when _uses_ref_bypass_loop_core() is True -> MUST call compute_refmodel_logps(state)!
    grpo_ref_calls: list[tuple[tp.Any, tp.Any]] = []

    class _MockBypassGRPO:
        arguments = GRPOConfig(max_prompt_length=4, max_completion_length=4, beta=0.1)
        processing_class = _TinyTokenizer()
        padding_value = 0
        ref_state = None

        def _uses_ref_bypass_loop_core(self) -> bool:
            return True

        def compute_refmodel_logps(self, gs, go, ids, mask, model_kwargs):
            del mask, model_kwargs
            grpo_ref_calls.append((gs, go))
            return np.full((int(ids.shape[0]), 4), -1.25, dtype=np.float32)

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

    af_grpo = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", group_size=2, max_prompt_length=4, max_completion_length=4),
        trainer=_MockBypassGRPO(),
        environment_factory=lambda **kw: None,
    )
    af_grpo._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]
    eps = [_make_episode(0, 0, 1.0), _make_episode(0, 1, 0.0)]
    state = SimpleNamespace(step=1, graphstate="active_gs", graphother="active_go")
    batch, _ = af_grpo._adapt_episodes_to_trainer(eps, group_size=2, state=state, is_train=True)
    assert grpo_ref_calls == [("active_gs", "active_go")]
    # Must NOT have fallen back to lp_arr (-0.5)!
    assert np.allclose(np.asarray(batch["ref_per_token_logps"]), -1.25)

    # 2. PPO path: ref_state is None when _uses_ref_bypass_loop_core() is True -> MUST call compute_refmodel_logps(state)!
    from easydel.trainers.proximal_policy_optimization_trainer import PPOTrainer

    ppo_ref_calls: list[tuple[tp.Any, tp.Any]] = []

    class _MockBypassPPO(PPOTrainer):
        def __init__(self):
            self.arguments = SimpleNamespace(
                max_prompt_length=4,
                max_completion_length=4,
                kl_coef=0.1,
                lam=0.95,
                gamma=1.0,
                positive_reward_threshold=0.0,
                loss_type="ppo",
            )
            self.processing_class = _TinyTokenizer()
            self.padding_value = 0
            self.ref_state = None

        def _uses_ref_bypass_loop_core(self) -> bool:
            return True

        def compute_refmodel_logps(self, gs, go, ids, mask):
            del mask
            ppo_ref_calls.append((gs, go))
            return np.full((int(ids.shape[0]), 4), -2.0, dtype=np.float32)

        def _compute_advantages_and_returns(self, rewards, values, mask):
            del values, mask
            arr = np.asarray(rewards, dtype=np.float32)
            return arr, arr, {}

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

    af_ppo = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="ppo", group_size=2, max_prompt_length=4, max_completion_length=4),
        trainer=_MockBypassPPO(),
        environment_factory=lambda **kw: None,
    )
    af_ppo._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]
    af_ppo._adapt_episodes_to_trainer(eps, group_size=2, state=state, is_train=True)
    assert ppo_ref_calls == [("active_gs", "active_go")]


def test_agent_flow_token_efficiency_config_validation_and_multi_segment_shaping():
    cfg = AgentFlowConfig(
        token_efficiency_weight=0.20,
        token_efficiency_pass_threshold=0.5,
        token_efficiency_soft_budget=12,
        token_efficiency_overlong_weight=0.05,
    )
    restored = AgentFlowConfig.from_dict(json.loads(cfg.to_json_string()))
    assert restored.token_efficiency_weight == pytest.approx(0.20)
    assert restored.token_efficiency_pass_threshold == pytest.approx(0.5)
    assert restored.token_efficiency_soft_budget == 12
    assert restored.token_efficiency_overlong_weight == pytest.approx(0.05)

    with pytest.raises(ValueError, match="token_efficiency_weight"):
        AgentFlowConfig(token_efficiency_weight=-0.1)
    with pytest.raises(ValueError, match="token_efficiency_soft_budget"):
        AgentFlowConfig(token_efficiency_soft_budget=0)
    with pytest.raises(ValueError, match="token_efficiency_overlong_weight"):
        AgentFlowConfig(token_efficiency_overlong_weight=-0.01)

    inner = SimpleNamespace(
        arguments=GRPOConfig(total_batch_size=2, num_generations=3, max_prompt_length=4, max_completion_length=32),
        processing_class=_TinyTokenizer(),
        padding_value=0,
        _preprocess_batch_input=lambda s, b, t: (b, {}),
    )
    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(
            base_trainer_type="grpo",
            group_size=3,
            max_prompt_length=4,
            max_completion_length=32,
            token_efficiency_weight=0.20,
            token_efficiency_pass_threshold=0.5,
            token_efficiency_soft_budget=10,
            token_efficiency_overlong_weight=0.05,
        ),
        trainer=inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]

    # Group 0 (3 rollouts):
    # - ep0: correct (1.0), 4 action tokens (shortest correct -> zero penalty, highest advantage)
    # - ep1: correct (1.0), 2 primary + 14 prior_segment action tokens = 16 total action tokens (longest + over soft budget 10!)
    # - ep2: incorrect (0.0), 2 action tokens (untouched, strictly lowest advantage)
    # Group 1 (3 rollouts, hard problem solved by only 1/3):
    # - ep3: correct (1.0), 8 action tokens (only correct in group, under soft budget -> ZERO penalty!)
    # - ep4, ep5: incorrect (0.0), 4 action tokens
    prior_big = AgentFlowCompactedSegment(
        prompt_token_ids=[1, 2],
        completion_token_ids=[65] * 14,
        action_mask=[1] * 14,
        logprobs=[-0.5] * 14,
        segment_index=0,
    )
    episodes = [
        _make_episode(0, 0, 1.0, comp_ids=[65] * 4),
        _make_episode(0, 1, 1.0, comp_ids=[66] * 2, prior_segments=(prior_big,)),
        _make_episode(0, 2, 0.0, comp_ids=[67] * 2),
        _make_episode(1, 3, 1.0, comp_ids=[68] * 8),
        _make_episode(1, 4, 0.0, comp_ids=[69] * 4),
        _make_episode(1, 5, 0.0, comp_ids=[70] * 4),
    ]

    batch, metrics = af._adapt_episodes_to_trainer(episodes, group_size=3, state=SimpleNamespace(step=0), is_train=True)
    shaped_rewards = np.asarray(batch["environment_rewards"], dtype=np.float32)
    adv = np.asarray(batch["advantages"], dtype=np.float32)

    # Group 0: concise correct (ep0) > verbose compacted correct (ep1) > incorrect (ep2).
    assert shaped_rewards[0] == pytest.approx(1.0)
    assert 0.0 < shaped_rewards[1] < shaped_rewards[0]
    assert shaped_rewards[2] == pytest.approx(0.0)
    assert adv[0] > adv[1] > adv[2]
    # Compacted prior segment (row 6) inherits ep1's exact shaped advantage!
    assert np.isclose(adv[6], adv[1])

    # Group 1 (hard problem, 1/3 correct under soft budget): full 1.0 preserved!
    assert shaped_rewards[3] == pytest.approx(1.0)
    assert shaped_rewards[4] == pytest.approx(0.0)
    assert shaped_rewards[5] == pytest.approx(0.0)

    # Metrics: 3 correct episodes with action tokens [4, 16, 8] -> mean = 28/3, only Group 0 shaped!
    assert metrics["agent_flow/mean_correct_action_tokens"] == pytest.approx(28.0 / 3.0)
    assert metrics["agent_flow/efficiency_shaped_groups"] == 1.0
    assert metrics["agent_flow/mean_efficiency_penalty"] > 0.0
    # Unshaped outcome pass_rate & mean_reward stay honest!
    assert metrics["agent_flow/mean_reward"] == pytest.approx(0.5)
    assert metrics["agent_flow/pass_rate"] == pytest.approx(0.5)


def test_compaction_multi_chunk_reuse_span_one_without_behavior_logps_computes_old_logps():
    """When steps_per_generation=1, num_iterations=1, and logprobs=None, compaction expansion (>1 chunk) must compute old_per_token_logps."""
    grpo_args = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        steps_per_generation=1,
        num_iterations=1,
        max_prompt_length=4,
        max_completion_length=8,
        esurge_importance_sampling_correction=False,
    )

    class _MockSingleStepGRPO:
        def __init__(self):
            self.arguments = grpo_args
            self.processing_class = _TinyTokenizer()
            self.steps_per_generation = 1
            self.num_iterations = 1
            self.padding_value = 0
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_fetch_cycle_pos = 0
            self._grpo_active_reuse_span = 0
            self._pending_grpo_step_rows = None
            self._grpo_cached_raw_batch = None
            self.state_logp_shapes: list[tuple[int, int]] = []

        _generation_reuse_span = GRPOTrainer._generation_reuse_span
        _slice_model_batch_chunks = staticmethod(GRPOTrainer._slice_model_batch_chunks)
        _take_buffered_grpo_batch = GRPOTrainer._take_buffered_grpo_batch
        _store_buffered_grpo_batch = GRPOTrainer._store_buffered_grpo_batch

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

        def compute_state_logps(self, state, ids, mask, model_kwargs, *, prompt_length, logprob_vocab_chunk_size):
            del state, mask, model_kwargs, logprob_vocab_chunk_size
            self.state_logp_shapes.append(tuple(int(d) for d in ids.shape))
            return np.full((int(ids.shape[0]), int(ids.shape[1]) - int(prompt_length)), -0.75, dtype=np.float32)

    inner = _MockSingleStepGRPO()
    assert inner._generation_reuse_span() == 1
    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", group_size=2, max_prompt_length=4, max_completion_length=8),
        trainer=inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]

    prior = AgentFlowCompactedSegment(
        prompt_token_ids=[1, 2],
        completion_token_ids=[65, 66],
        action_mask=[1, 1],
        logprobs=None,
        segment_index=0,
    )
    episodes = [
        AgentFlowEpisode(
            prompt_index=i // 2,
            group_id=i,
            prompt_token_ids=[10 + i, 11],
            completion_token_ids=[65, 66],
            action_mask=[1, 1],
            step_rewards=[float(i % 2)],
            episode_reward=float(i % 2),
            turns=(),
            logprobs=None,
            prior_segments=(prior,) if i == 0 else (),
        )
        for i in range(4)
    ]

    full_batch, metrics = af._adapt_episodes_to_trainer(
        episodes, group_size=2, state=SimpleNamespace(step=0), is_train=True
    )
    # 4 episodes + 1 prior segment -> padded to 8 rows (2 chunks of 4) with reuse_span == 1!
    assert int(full_batch["prompt_ids"].shape[0]) == 8
    assert inner.state_logp_shapes == [(4, 12), (4, 12)]
    assert "old_per_token_logps" in full_batch
    assert np.allclose(np.asarray(full_batch["old_per_token_logps"]), -0.75)

    mb0, _ = inner._store_buffered_grpo_batch(full_batch, metrics)
    mb1_pair = inner._take_buffered_grpo_batch()
    assert mb1_pair is not None
    mb1, _ = mb1_pair
    assert mb0["old_per_token_logps"].shape == (4, 8)
    assert mb1["old_per_token_logps"].shape == (4, 8)
