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
"""Deep-audit regression tests for AgentFlow, AgenticMoshPit, and NeMoGym trainers."""

from __future__ import annotations

from types import SimpleNamespace

import easydel as ed
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from easydel.environments._base import ResetResult, StepResult
from easydel.trainers.agent_flow_trainer import (
    AgentFlowCompactedSegment,
    AgentFlowConfig,
    AgentFlowEpisode,
    AgentFlowTrainer,
    AgentFlowTurn,
    select_target_episode_groups,
)
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import _deserialize_episodes, _serialize_episodes
from easydel.trainers.agentic_moshpit.agentic_moshpit_config import AgenticMoshPitConfig
from easydel.trainers.agentic_moshpit.agentic_moshpit_trainer import AgenticMoshPitTrainer
from easydel.trainers.agentic_moshpit.env_manager import RolloutManager
from easydel.trainers.agentic_moshpit.utils import compute_advantages_episode, compute_advantages_step
from easydel.trainers.group_relative_policy_optimization import GRPOConfig, GRPOTrainer
from easydel.trainers.group_relative_policy_optimization._fn import _resolve_grpo_loss_denominator
from easydel.trainers.proximal_policy_optimization_trainer import PPOConfig, PPOTrainer


class _MiniTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    eos_token = "<eos>"
    bos_token = "<bos>"

    def __call__(self, text: str, add_special_tokens: bool = False, **kwargs):
        del add_special_tokens, kwargs
        return {"input_ids": self.encode(text)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text == "<eos>":
            return [2]
        out: list[int] = []
        s = str(text)
        i = 0
        while i < len(s):
            if s.startswith("<eos>", i):
                out.append(2)
                i += 5
            else:
                out.append(max(3, min(120, ord(s[i]))))
                i += 1
        return out or [3]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for idx in ids:
            v = int(idx)
            if v == 2:
                if not skip_special_tokens:
                    out.append("<eos>")
            elif v >= 3:
                out.append(chr(max(32, min(126, v))))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kwargs):
        del tokenize, kwargs
        rendered = "".join(f"<{m['role']}>{m['content']}<eos>" for m in messages)
        return rendered + ("<assistant>" if add_generation_prompt else "")


def _make_af_episode(
    prompt_index: int,
    group_id: int,
    reward: float,
    *,
    comp_ids: list[int] | None = None,
    action_mask: list[int] | None = None,
    step_rewards: list[float] | None = None,
    turns: tuple[AgentFlowTurn, ...] | None = None,
    logprobs: list[float] | None = None,
    truncated: bool = False,
    prompt_clipped: bool = False,
    prior_segments: tuple[AgentFlowCompactedSegment, ...] = (),
) -> AgentFlowEpisode:
    c_ids = comp_ids if comp_ids is not None else [65, 66]
    a_mask = action_mask if action_mask is not None else [1] * len(c_ids)
    lps = logprobs if logprobs is not None else [-0.5] * len(c_ids)
    if turns is None:
        turns = (
            AgentFlowTurn(
                turn_index=0,
                prompt_text="p",
                action_text="ab",
                action_token_ids=list(c_ids),
                observation_text="",
                observation_token_ids=[],
                reward=reward,
                terminated=not truncated,
                truncated=truncated,
                logprobs=list(lps),
            ),
        )
    return AgentFlowEpisode(
        prompt_index=prompt_index,
        group_id=group_id,
        prompt_token_ids=[10 + prompt_index, 11],
        completion_token_ids=list(c_ids),
        action_mask=list(a_mask),
        step_rewards=step_rewards if step_rewards is not None else [reward],
        episode_reward=reward,
        turns=turns,
        logprobs=list(lps),
        prompt_clipped=prompt_clipped,
        prior_segments=prior_segments,
    )


# ---------------------------------------------------------------------------
# AgentFlow deep-audit regressions (7 bugs)
# ---------------------------------------------------------------------------


def test_agent_flow_oversampling_preserves_original_task_id_for_difficulty_tracker():
    """Oversampled group selection must record feedback under the original task_id, not reindexed 0..K-1."""
    # Prompt 0 is uninformative [1, 1]; Prompt 1 is informative [0, 1]; Prompt 2 is uninformative [0, 0].
    episodes = [
        _make_af_episode(0, 0, 1.0),
        _make_af_episode(0, 1, 1.0),
        _make_af_episode(1, 2, 0.0),
        _make_af_episode(1, 3, 1.0),
        _make_af_episode(2, 4, 0.0),
        _make_af_episode(2, 5, 0.0),
    ]
    selected, _ = select_target_episode_groups(
        episodes,
        target_num_groups=1,
        group_size=2,
        prefer_informative=True,
    )
    assert all(ep.prompt_index == 0 for ep in selected)
    assert all(ep.source_prompt_index == 1 for ep in selected)

    # Roundtrip through multi-host serialization preserves source_prompt_index.
    restored = _deserialize_episodes(_serialize_episodes(selected))
    assert all(ep.source_prompt_index == 1 for ep in restored)

    recorded: list[tuple[str, list[float | None]]] = []

    class _Tracker:
        def record(self, task_id: str, values: list[float | None]) -> None:
            recorded.append((task_id, list(values)))

        def summary(self) -> dict[str, float]:
            return {"tracked": float(len(recorded))}

    stub = object.__new__(AgentFlowTrainer)
    stub._difficulty_tracker = _Tracker()
    tasks = [{"task_id": "t0"}, {"task_id": "t1"}, {"task_id": "t2"}]
    stub._record_difficulty_feedback(tasks, restored)
    assert recorded == [("t1", [0.0, 1.0])]


def test_agent_flow_does_not_overwrite_learner_old_logps_with_sampler_logps():
    """Both PPO and GRPO paths must use learner-scored old_logps when scoring is available."""
    # 1) PPO path: scored_logps (-0.25) must NOT be overwritten by sampler lp_arr (-0.9).
    ppo_inner = object.__new__(PPOTrainer)
    ppo_inner.arguments = PPOConfig(
        max_prompt_length=4,
        max_completion_length=4,
        kl_coef=0.0,
        whiten_rewards=False,
        whiten_advantages=False,
    )
    ppo_inner.processing_class = _MiniTokenizer()
    ppo_inner.padding_value = 0
    ppo_inner._preprocess_batch_input = lambda s, b, t: (b, {})
    ppo_inner._score_rollout_policy_and_values = lambda st, ids, mask: (
        jnp.full((ids.shape[0], 4), -0.25, dtype=jnp.float32),
        jnp.zeros((ids.shape[0], 4), dtype=jnp.float32),
    )
    ppo_inner._compute_advantages_and_returns = PPOTrainer._compute_advantages_and_returns.__get__(
        ppo_inner, PPOTrainer
    )

    af_ppo = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="ppo", group_size=1, max_prompt_length=4, max_completion_length=4),
        trainer=ppo_inner,
        environment_factory=lambda **kw: None,
    )
    af_ppo._gather_array = lambda arr: jnp.asarray(arr)  # type: ignore[method-assign]
    ep = _make_af_episode(0, 0, 1.0, comp_ids=[65, 66], logprobs=[-0.9, -0.9])
    ppo_batch, _ = af_ppo._adapt_episodes_to_trainer([ep], group_size=1, state=SimpleNamespace(step=0), is_train=True)
    np.testing.assert_allclose(np.asarray(ppo_batch["old_logps"]), -0.25, atol=1e-6)
    np.testing.assert_allclose(np.asarray(ppo_batch["sampling_per_token_logps"])[0, :2], -0.9, atol=1e-6)

    # 2) GRPO path with reuse_span > 1 and compute_state_logps must compute learner old_per_token_logps
    # even when sampler logprobs are present, and on-policy reuse_span==1 must not inject sampler logps as old_logps.
    state_calls: list[int] = []
    grpo_inner = object.__new__(GRPOTrainer)
    grpo_inner.arguments = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        num_iterations=2,
        max_prompt_length=4,
        max_completion_length=4,
        beta=0.0,
    )
    grpo_inner.processing_class = _MiniTokenizer()
    grpo_inner.padding_value = 0
    grpo_inner.num_iterations = 2
    grpo_inner.steps_per_generation = 1
    grpo_inner._preprocess_batch_input = lambda s, b, t: (b, {})
    grpo_inner.compute_state_logps = lambda st, ids, mask, kw, *, prompt_length, logprob_vocab_chunk_size: (
        state_calls.append(int(ids.shape[0])),
        jnp.full((ids.shape[0], int(ids.shape[1]) - int(prompt_length)), -0.35, dtype=jnp.float32),
    )[1]

    af_grpo = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", group_size=2, max_prompt_length=4, max_completion_length=4),
        trainer=grpo_inner,
        environment_factory=lambda **kw: None,
    )
    af_grpo._gather_array = lambda arr: jnp.asarray(arr)  # type: ignore[method-assign]
    eps = [
        _make_af_episode(0, 0, 1.0, comp_ids=[65, 66], logprobs=[-0.9, -0.9]),
        _make_af_episode(0, 1, 0.0, comp_ids=[67, 68], logprobs=[-0.8, -0.8]),
    ]
    grpo_batch, _ = af_grpo._adapt_episodes_to_trainer(eps, group_size=2, state=SimpleNamespace(step=0), is_train=True)
    assert len(state_calls) == 1
    np.testing.assert_allclose(np.asarray(grpo_batch["old_per_token_logps"]), -0.35, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grpo_batch["sampling_per_token_logps"])[0, :2], -0.9, atol=1e-6)

    # Single on-policy step (num_iterations=1, no eSurge IS) with compute_state_logps must omit old_per_token_logps
    # so grpo_step uses exact learner stop_gradient(per_token_logps) rather than sampler logprobs.
    grpo_inner.num_iterations = 1
    grpo_inner.arguments.num_iterations = 1
    grpo_inner.arguments.esurge_importance_sampling_correction = False
    state_calls.clear()
    on_policy_batch, _ = af_grpo._adapt_episodes_to_trainer(
        eps, group_size=2, state=SimpleNamespace(step=1), is_train=True
    )
    assert state_calls == []
    assert "old_per_token_logps" not in on_policy_batch
    assert "sampling_per_token_logps" in on_policy_batch


def test_agent_flow_compaction_sparse_tail_chunk_uniform_denominator():
    """Compaction tail chunk with zero-masked filler rows gets uniform wave-average loss denominator."""
    grpo_args = GRPOConfig(
        total_batch_size=2,
        num_generations=2,
        max_prompt_length=4,
        max_completion_length=8,
        beta=0.0,
        loss_type="dapo",
    )
    inner = object.__new__(GRPOTrainer)
    inner.arguments = grpo_args
    inner.processing_class = _MiniTokenizer()
    inner.padding_value = 0
    inner.steps_per_generation = 1
    inner.num_iterations = 1
    inner._preprocess_batch_input = lambda s, b, t: (b, {})

    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", group_size=2, max_prompt_length=4, max_completion_length=8),
        trainer=inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: jnp.asarray(arr)  # type: ignore[method-assign]

    # 4 primary episodes * 4 action tokens = 16 tokens + 1 prior segment * 4 tokens = 20 tokens across 2 chunks -> 10.0/chunk.
    prior = AgentFlowCompactedSegment(
        prompt_token_ids=[1, 2],
        completion_token_ids=[65, 66, 67, 68],
        action_mask=[1, 1, 1, 1],
        logprobs=[-0.5] * 4,
        segment_index=0,
    )
    eps = [
        _make_af_episode(0, 0, 1.0, comp_ids=[65] * 4, prior_segments=(prior,)),
        _make_af_episode(0, 1, 0.0, comp_ids=[66] * 4),
        _make_af_episode(1, 2, 1.0, comp_ids=[67] * 4),
        _make_af_episode(1, 3, 0.0, comp_ids=[68] * 4),
    ]
    full_batch, _ = af._adapt_episodes_to_trainer(eps, group_size=2, state=SimpleNamespace(step=0), is_train=True)
    chunks = GRPOTrainer._slice_model_batch_chunks(full_batch, 2)
    assert len(chunks) == 2

    # Both dense chunk (16 tokens) and sparse tail chunk (4 tokens + 3 fillers) resolve to exact denominator 10.0.
    for chunk in chunks:
        den = _resolve_grpo_loss_denominator(
            loss_type="dapo",
            completion_mask=chunk["completion_mask"],
            difficulty_weights=chunk["difficulty_weights"][:, None],
            has_difficulty_weights=True,
            weighted_denominator=lambda d: jnp.maximum(d, 1.0),
            normalizer=jnp.maximum(jnp.sum(chunk["completion_mask"]), 1.0),
            loss_denominator_override=chunk["loss_denominator_override"],
        )
        assert float(jax.device_get(den)) == pytest.approx(10.0)


def test_agent_flow_ppo_multi_turn_places_step_rewards_on_each_turn():
    """Multi-turn PPO/VAPO places each turn's reward on that turn's final token instead of double-discounting."""
    ppo_inner = object.__new__(PPOTrainer)
    ppo_inner.arguments = PPOConfig(
        max_prompt_length=4,
        max_completion_length=8,
        kl_coef=0.0,
        gamma=0.5,
        lam=1.0,
        whiten_rewards=False,
        whiten_advantages=False,
    )
    ppo_inner.processing_class = _MiniTokenizer()
    ppo_inner.padding_value = 0
    ppo_inner._preprocess_batch_input = lambda s, b, t: (b, {})
    ppo_inner._score_rollout_policy_and_values = lambda st, ids, mask: (
        jnp.zeros((ids.shape[0], 8), dtype=jnp.float32),
        jnp.zeros((ids.shape[0], 8), dtype=jnp.float32),
    )
    ppo_inner._compute_advantages_and_returns = PPOTrainer._compute_advantages_and_returns.__get__(
        ppo_inner, PPOTrainer
    )

    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(
            base_trainer_type="ppo",
            reward_mode="discounted_sum",
            gamma=0.5,
            group_size=1,
            max_prompt_length=4,
            max_completion_length=8,
        ),
        trainer=ppo_inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: jnp.asarray(arr)  # type: ignore[method-assign]

    # Turn 0: 2 action tokens (pos 0,1) reward=1.0; obs: 1 token (pos 2); Turn 1: 2 action tokens (pos 3,4) reward=2.0.
    turns = (
        AgentFlowTurn(0, "p", "ab", [65, 66], "o", [70], reward=1.0, terminated=False, truncated=False, logprobs=[-0.1, -0.1]),
        AgentFlowTurn(1, "p2", "cd", [67, 68], "", [], reward=2.0, terminated=True, truncated=False, logprobs=[-0.1, -0.1]),
    )
    ep = _make_af_episode(
        0,
        0,
        reward=2.0,  # pre-aggregated discounted_sum = 1.0 + 0.5 * 2.0 = 2.0
        comp_ids=[65, 66, 70, 67, 68],
        action_mask=[1, 1, 0, 1, 1],
        step_rewards=[1.0, 2.0],
        turns=turns,
        logprobs=[-0.1, -0.1, 0.0, -0.1, -0.1],
    )
    batch, _ = af._adapt_episodes_to_trainer([ep], group_size=1, state=SimpleNamespace(step=0), is_train=True)
    returns = np.asarray(jax.device_get(batch["returns"]))[0]
    # Packed active tokens [t0_0, t0_1, t1_0, t1_1] have rewards [0, 1.0, 0, 2.0].
    # With gamma=0.5, lam=1.0, values=0:
    # R[3] = 2.0, R[2] = 1.0, R[1] = 1.0 + 0.5 * 1.0 = 1.5, R[0] = 0.75.
    np.testing.assert_allclose(returns[:5], [0.75, 1.5, 0.0, 1.0, 2.0], atol=1e-5)


def test_agent_flow_mask_truncated_completions_and_left_pad_batched_turns():
    """mask_truncated_completions masks truncated episodes and excludes them from advantages & selection; batch rollout left-pads."""
    # 1) Truncation masking & informative-group exclusion.
    grpo_inner = object.__new__(GRPOTrainer)
    grpo_inner.arguments = GRPOConfig(
        total_batch_size=1,
        num_generations=3,
        max_prompt_length=4,
        max_completion_length=4,
        beta=0.0,
        mask_truncated_completions=True,
    )
    grpo_inner.processing_class = _MiniTokenizer()
    grpo_inner.padding_value = 0
    grpo_inner._preprocess_batch_input = lambda s, b, t: (b, {})

    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(base_trainer_type="grpo", group_size=3, max_prompt_length=4, max_completion_length=4),
        trainer=grpo_inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: jnp.asarray(arr)  # type: ignore[method-assign]

    # Group 0: pass (1.0), completed wrong (0.0), truncated (0.0).
    # Group 1 (for selection): pass (1.0) vs truncated-only (0.0) -> NOT informative when exclude_truncated=True!
    eps_g0 = [
        _make_af_episode(0, 0, 1.0, comp_ids=[65, 66], truncated=False),
        _make_af_episode(0, 1, 0.0, comp_ids=[67, 68], truncated=False),
        _make_af_episode(0, 2, 0.0, comp_ids=[69, 70], truncated=True),
    ]
    batch, _ = af._adapt_episodes_to_trainer(eps_g0, group_size=3, state=SimpleNamespace(step=0), is_train=True)
    cmask = np.asarray(jax.device_get(batch["completion_mask"]))
    adv = np.asarray(jax.device_get(batch["advantages"]))
    np.testing.assert_array_equal(cmask[2], 0)
    assert float(adv[2]) == 0.0
    # Valid completed rows [1.0, 0.0] have symmetric +/- advantages (not shifted by the truncated row!).
    assert np.isclose(adv[0], -adv[1], atol=1e-5) and adv[0] > 0.0

    # Selection prefers true completed mixed group (prompt 1) over pass-vs-truncated group (prompt 0).
    pool = [
        _make_af_episode(0, 0, 1.0, truncated=False),
        _make_af_episode(0, 1, 0.0, truncated=True),
        _make_af_episode(1, 2, 1.0, truncated=False),
        _make_af_episode(1, 3, 0.0, truncated=False),
    ]
    selected, _ = select_target_episode_groups(
        pool,
        target_num_groups=1,
        group_size=2,
        prefer_informative=True,
        exclude_truncated=True,
        max_comp_width=4,
    )
    assert all(ep.source_prompt_index == 1 for ep in selected)

    # 2) Left-padding in _default_generate_turns_batch for variable-length prompts.
    seen_inputs: list[tuple[np.ndarray, np.ndarray]] = []

    def _fake_rollout(*, input_ids, attention_mask, **kwargs):
        del kwargs
        seen_inputs.append((np.asarray(jax.device_get(input_ids)), np.asarray(jax.device_get(attention_mask))))
        return SimpleNamespace(
            completion_ids=jnp.asarray([[65, 0], [66, 67]], dtype=jnp.int32),
            completion_mask=jnp.asarray([[1, 0], [1, 1]], dtype=jnp.int32),
            sampling_per_token_logps=jnp.asarray([[-0.2, 0.0], [-0.3, -0.4]], dtype=jnp.float32),
        )

    grpo_inner.rollout = _fake_rollout
    af._default_generate_turns_batch(
        SimpleNamespace(step=0),
        prompts_ids=[[10, 11], [20, 21, 22, 23]],
        prompts_text=["ab", "cdef"],
        turn_index=1,
    )
    ids_sent, mask_sent = seen_inputs[0]
    np.testing.assert_array_equal(ids_sent[0], [0, 0, 10, 11])
    np.testing.assert_array_equal(mask_sent[0], [0, 0, 1, 1])
    np.testing.assert_array_equal(ids_sent[1], [20, 21, 22, 23])
    np.testing.assert_array_equal(mask_sent[1], [1, 1, 1, 1])


# ---------------------------------------------------------------------------
# AgenticMoshPit deep-audit regressions (7 bugs)
# ---------------------------------------------------------------------------


def test_agentic_moshpit_config_rejects_dynamic_sampling():
    with pytest.raises(ValueError, match="dynamic_sampling"):
        AgenticMoshPitConfig(dynamic_sampling=True)


def test_agentic_moshpit_rollout_manager_unscorable_truncation_prompt_clip_and_dedup():
    """RolloutManager preserves unscorable NaN, step_result.truncated, turn-0 prompt clipping, and exact token dedup."""
    tok = _MiniTokenizer()
    mgr = RolloutManager(tokenizer=tok, max_steps=3, max_seq_length=64, max_prompt_length=12)

    # 1) _dedup_transition_text must NOT strip <eos> when exact token_ids did NOT end with [2].
    assert (
        mgr._dedup_transition_text(
            "<eos><user>obs",
            assistant_text="hello<eos>",
            token_ids=np.asarray([104, 105], dtype=np.int64),
        )
        == "<eos><user>obs"
    )
    assert (
        mgr._dedup_transition_text(
            "<eos><user>obs",
            assistant_text="hello",
            token_ids=np.asarray([104, 2], dtype=np.int64),
        )
        == "<user>obs"
    )

    # 2) Initial prompt clipping + unscorable env_error + step_result.truncated preservation.
    class _Env:
        def __init__(self, mode: str):
            self.mode = mode
            self.step_count = 0

        def reset(self, seed=None):
            del seed
            if self.mode == "reset_err":
                return ResetResult(observation="long prompt text beyond twelve chars", info={"env_error": True})
            return ResetResult(observation="long prompt text beyond twelve chars", info={})

        def step(self, action: str):
            del action
            self.step_count += 1
            if self.mode == "step_trunc":
                return StepResult(observation="", reward=0.5, terminated=False, truncated=True, info={})
            if self.mode == "step_err":
                return StepResult(observation="", reward=0.0, terminated=True, truncated=False, info={"discard": True})
            return StepResult(observation="", reward=1.0, terminated=True, truncated=False, info={})

        def close(self):
            pass

    modes = iter(["ok", "step_trunc", "step_err", "reset_err"])
    seen_prompt_id_lens: list[int] = []

    def _gen(prompts, *, num_return_sequences=1, prompt_token_ids=None):
        del num_return_sequences
        if prompt_token_ids is not None:
            seen_prompt_id_lens.extend(len(row) for row in prompt_token_ids)
        _gen.last_generation_metadata = [{"text": "hi", "raw_text": "hi"} for _ in prompts]
        _gen.last_generation_tokens = [
            {"token_ids": np.asarray([104, 105], dtype=np.int64), "sampling_logps": np.asarray([-0.1, -0.2], dtype=np.float32)}
            for _ in prompts
        ]
        return ["hi" for _ in prompts]

    _gen._accepts_prompt_token_ids = True

    trajs = mgr.run_grouped_episodes(
        env_factory=lambda: _Env(next(modes)),
        generate_fn=_gen,
        group_size=4,
        base_seed=0,
        num_groups=1,
    )
    assert len(trajs) == 4
    # Initial prompt clipped to max_prompt_length=12 before turn 0!
    assert seen_prompt_id_lens == [12, 12, 12]
    assert trajs[0].episode_reward == pytest.approx(1.0)
    assert trajs[1].info.get("truncated") is True
    assert trajs[1].episode_reward == pytest.approx(0.5)
    assert trajs[2].info.get("unscorable") is True and np.isnan(trajs[2].episode_reward)
    assert trajs[3].info.get("unscorable") is True and np.isnan(trajs[3].episode_reward)

    # 3) collate_trajectories marks overlength right-clipped completion as truncated.
    collated = mgr.collate_trajectories([trajs[0]], max_prompt_length=12, max_completion_length=1)
    assert trajs[0].info.get("truncated") is True
    assert collated["completion_ids"].shape == (1, 1)


def test_agentic_moshpit_extract_rollout_token_entries_strips_trailing_pad_and_step_adv_single_survivor():
    """_extract_rollout_token_entries strips trailing PAD when comp_mask is None; single-survivor turn keeps contrast."""
    results = SimpleNamespace(
        completion_ids=jnp.asarray([[10, 11, 0, 0], [12, 0, 13, 0]], dtype=jnp.int32),
        completion_mask=None,
        sampling_per_token_logps=jnp.asarray([[-0.1, -0.2, 0.0, 0.0], [-0.3, -0.4, -0.5, 0.0]], dtype=jnp.float32),
    )
    entries = AgenticMoshPitTrainer._extract_rollout_token_entries(results, target_len=2, pad_token_id=0)
    np.testing.assert_array_equal(entries[0]["token_ids"], [10, 11])
    np.testing.assert_allclose(entries[0]["sampling_logps"], [-0.1, -0.2])
    np.testing.assert_array_equal(entries[1]["token_ids"], [12, 0, 13])
    np.testing.assert_allclose(entries[1]["sampling_logps"], [-0.3, -0.4, -0.5])

    # Single survivor at turn 1: traj 0 fails at turn 0 [0.0], traj 1 succeeds at turn 1 [0.0, 1.0].
    # Turn 1 must receive POSITIVE advantage (not 0.0)!
    step_rewards = [np.array([0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)]
    resp_mask = np.array([[1, 1, 0, 0, 0], [1, 1, 0, 1, 1]], dtype=np.int32)
    turn_ids = np.array([[0, 0, -1, -1, -1], [0, 0, -1, 1, 1]], dtype=np.int32)
    adv = compute_advantages_step(
        step_rewards, group_size=2, gamma=0.95, response_masks=resp_mask, turn_ids=turn_ids, scale_rewards="group"
    )
    assert adv[1, 3] > 0.5 and adv[1, 4] > 0.5
    assert adv[0, 0] < -0.5

    # Episode advantages exclude singleton-valid groups from batch_advantage whitening stats.
    ep_adv, _ = compute_advantages_episode(
        jnp.asarray([1.0, 3.0, np.nan, 5.0, np.nan, np.nan], dtype=jnp.float32),
        group_size=3,
        scale_rewards="batch_advantage",
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(ep_adv)), [-1.0 / 1.0001, 1.0 / 1.0001, 0.0, 0.0, 0.0, 0.0], atol=1e-5)


# ---------------------------------------------------------------------------
# NeMoGym deep-audit regression (1 bug)
# ---------------------------------------------------------------------------


def test_nemo_gym_unscorable_reset_and_step_emit_nan_for_grpo_discard():
    """NeMoGym captures reset() and step() unscorable flags (env_error/discard) and emits NaN instead of 0.0."""
    step_calls: list[str] = []

    class _Env:
        def __init__(self, mode: str):
            self.mode = mode

        def reset(self, metadata=None, agent_ref=None):
            del metadata, agent_ref
            if self.mode == "reset_err":
                return ResetResult(observation="broken", info={"env_error": True})
            return ResetResult(observation="ok", info={})

        def step(self, action: str):
            step_calls.append(f"{self.mode}:{action}")
            if self.mode == "step_discard":
                return {"observation": "x", "reward": 0.0, "terminated": True, "info": {"discard": True}}
            if self.mode == "tuple_err":
                return ("x", 0.0, True, False, {"env_error": True})
            return {"observation": "ok", "reward": 1.5, "terminated": True, "info": {}}

        def close(self):
            pass

    trainer = object.__new__(ed.NeMoGymTrainer)
    trainer.arguments = ed.NeMoGymConfig(environment_reward_weight=2.0)
    trainer.environment_factory = lambda metadata, agent_ref, request_timeout: _Env(metadata["mode"])
    trainer._nemo_active_metadata = [
        {"mode": "ok"},
        {"mode": "reset_err"},
        {"mode": "step_discard"},
        {"mode": "tuple_err"},
    ]
    trainer._nemo_active_agent_refs = [None] * 4

    feedback = trainer._run_environment_feedback(action_texts=["a0", "a1", "a2", "a3"], tool_calls=[None] * 4)
    rewards = feedback["environment_rewards"]
    assert rewards[0] == pytest.approx(3.0)
    assert np.isnan(rewards[1])
    assert np.isnan(rewards[2])
    assert np.isnan(rewards[3])
    # Unscorable reset must skip env.step completely!
    assert "reset_err:a1" not in step_calls
