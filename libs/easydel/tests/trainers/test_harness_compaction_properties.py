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
"""Hypothesis property-based tests for HarnessTITOGateway, Anthropic overflow formatting, and AgentFlow compaction."""

from __future__ import annotations

import json
import typing as tp
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.environments.harnesses import GatewayTurnOutput, HarnessTITOGateway
from easydel.inference.esurge.server.anthropic_endpoints import _format_anthropic_context_overflow_message
from easydel.trainers.agent_flow_trainer import (
    AgentFlowCompactedSegment,
    AgentFlowConfig,
    AgentFlowEpisode,
    AgentFlowTrainer,
    AgentFlowTurn,
)
from easydel.trainers.group_relative_policy_optimization import GRPOConfig, GRPOTrainer
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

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


def _http_post_json(
    url: str,
    payload: dict[str, tp.Any],
    *,
    headers: dict[str, str],
) -> tuple[int, dict[str, tp.Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _word_encode(messages: list[dict[str, tp.Any]], tools: list[dict[str, tp.Any]] | None) -> list[int]:
    del tools
    out: list[int] = []
    for msg in messages:
        for word in str(msg.get("content") or "").split():
            out.append((sum(ord(ch) for ch in word) % 700) + 10)
    return out or [10]


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    protocol=st.sampled_from(["openai_chat", "anthropic_messages"]),
    max_context_tokens=st.integers(min_value=8, max_value=24),
    turn_plan=st.lists(
        st.tuples(
            st.sampled_from(["continue", "compact"]),
            st.integers(min_value=1, max_value=10),
            st.integers(min_value=1, max_value=4),
        ),
        min_size=2,
        max_size=6,
    ),
)
def test_property_gateway_tito_usage_overflow_atomicity_and_segment_alignment(
    protocol: str,
    max_context_tokens: int,
    turn_plan: list[tuple[str, int, int]],
):
    """Randomized multi-turn + compaction schedules must preserve exact usage, atomic 400s, and TITO invariants."""
    next_act_len = [1]
    step_counter = [0]

    def _gen(ctx: list[int], _msgs: list[dict[str, tp.Any]], _tools: tp.Any) -> GatewayTurnOutput:
        assert len(ctx) < max_context_tokens
        step_counter[0] += 1
        k = next_act_len[0]
        toks = [100 + step_counter[0] * 10 + i for i in range(k)]
        lps = [-0.1 * (i + 1) for i in range(k)]
        return GatewayTurnOutput(token_ids=toks, text=f"act{step_counter[0]}", logprobs=lps)

    gw = HarnessTITOGateway(
        generate_fn=_gen,
        encode_messages_fn=_word_encode,
        model_name="prop-policy",
        max_context_tokens=max_context_tokens,
    ).start()
    try:
        _, api_key = gw.open_episode()
        ep = gw._lookup_episode(api_key)
        assert ep is not None
        headers = {"Authorization": f"Bearer {api_key}"} if protocol == "openai_chat" else {"x-api-key": api_key}
        endpoint = "/v1/chat/completions" if protocol == "openai_chat" else "/v1/messages"

        history: list[dict[str, str]] = []
        expected_segments: list[tuple[list[int], list[bool], list[float]]] = []
        active_tokens: list[int] = []
        active_mask: list[bool] = []
        active_lps: list[float] = []
        has_active = False

        for idx, (mode, user_words, act_len) in enumerate(turn_plan):
            next_act_len[0] = act_len
            user_text = " ".join(f"u{idx}_{j}" for j in range(user_words))
            is_cont = has_active and mode == "continue"
            candidate_msgs = (
                [*history, {"role": "user", "content": user_text}]
                if is_cont
                else [{"role": "user", "content": user_text}]
            )
            if is_cont:
                delta_toks = _word_encode([{"role": "user", "content": user_text}], None)
                expected_prompt_len = len(active_tokens) + len(delta_toks)
            else:
                fresh_toks = _word_encode(candidate_msgs, None)
                expected_prompt_len = len(fresh_toks)

            payload: dict[str, tp.Any] = {"model": "prop-policy", "messages": candidate_msgs}
            if protocol == "anthropic_messages":
                payload["max_tokens"] = 16

            # Snapshots prior to POST to verify atomic non-mutation on overflow.
            pre_active = list(ep.active_streams["root"].token_ids) if "root" in ep.active_streams else None
            pre_sealed = len(ep.sealed_segments)
            pre_calls = step_counter[0]

            status, body = _http_post_json(f"{gw.base_url}{endpoint}", payload, headers=headers)

            if expected_prompt_len >= max_context_tokens:
                assert status == 400
                assert step_counter[0] == pre_calls
                post_active = list(ep.active_streams["root"].token_ids) if "root" in ep.active_streams else None
                assert post_active == pre_active
                assert len(ep.sealed_segments) == pre_sealed
                if protocol == "anthropic_messages":
                    assert body["type"] == "error"
                    assert body["error"]["type"] == "invalid_request_error"
                    assert body["error"]["message"] == (
                        f"prompt is too long: {expected_prompt_len} tokens > {max_context_tokens} maximum"
                    )
                else:
                    assert body["error"]["type"] == "invalid_request_error"
                    assert body["error"]["code"] == "context_length_exceeded"
                    assert str(expected_prompt_len) in body["error"]["message"]
                    assert str(max_context_tokens) in body["error"]["message"]
                continue

            assert status == 200
            assert step_counter[0] == pre_calls + 1
            if protocol == "anthropic_messages":
                assert body["usage"] == {"input_tokens": expected_prompt_len, "output_tokens": act_len}
            else:
                assert body["usage"] == {
                    "prompt_tokens": expected_prompt_len,
                    "completion_tokens": act_len,
                    "total_tokens": expected_prompt_len + act_len,
                }

            act_toks = [100 + step_counter[0] * 10 + i for i in range(act_len)]
            act_lps = [-0.1 * (i + 1) for i in range(act_len)]
            if is_cont:
                active_tokens.extend(delta_toks)
                active_mask.extend([False] * len(delta_toks))
                active_lps.extend([0.0] * len(delta_toks))
            else:
                if has_active:
                    expected_segments.append((list(active_tokens), list(active_mask), list(active_lps)))
                active_tokens = list(fresh_toks)
                active_mask = [False] * len(fresh_toks)
                active_lps = [0.0] * len(fresh_toks)
                has_active = True

            active_tokens.extend(act_toks)
            active_mask.extend([True] * act_len)
            active_lps.extend(act_lps)
            history = [*candidate_msgs, {"role": "assistant", "content": f"act{step_counter[0]}"}]

        if has_active:
            expected_segments.append((list(active_tokens), list(active_mask), list(active_lps)))

        trajs, _ = gw.finalize_episode(api_key, reward=1.0)
        assert len(trajs) == len(expected_segments)
        for traj, (exp_toks, exp_mask, exp_lps) in zip(trajs, expected_segments, strict=True):
            assert list(traj.input_ids) == exp_toks
            assert [bool(m) for m in traj.action_mask] == exp_mask
            assert traj.behavior_logps is not None
            assert np.allclose(np.asarray(traj.behavior_logps, dtype=np.float32), np.asarray(exp_lps, dtype=np.float32))
    finally:
        gw.close()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    group_size=st.integers(min_value=2, max_value=3),
    steps_per_generation=st.integers(min_value=1, max_value=3),
    data=st.data(),
)
def test_property_agent_flow_compaction_expansion_static_shape_and_advantage_inheritance(
    batch_size: int,
    group_size: int,
    steps_per_generation: int,
    data: st.DataObject,
):
    """Randomized multi-segment compaction waves must always produce static step_rows multiples & exact advantages."""
    num_prompts = batch_size * steps_per_generation
    num_episodes = num_prompts * group_size
    fixed_step_rows = batch_size * group_size

    seg_counts = data.draw(st.lists(st.integers(min_value=0, max_value=3), min_size=num_episodes, max_size=num_episodes))
    rewards = data.draw(
        st.lists(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            min_size=num_episodes,
            max_size=num_episodes,
        )
    )

    episodes: list[AgentFlowEpisode] = []
    max_comp_len_expected = 0
    for ep_idx in range(num_episodes):
        p_idx = ep_idx // group_size
        primary_comp_len = data.draw(st.integers(min_value=1, max_value=6))
        max_comp_len_expected = max(max_comp_len_expected, primary_comp_len)
        priors: list[AgentFlowCompactedSegment] = []
        for s_idx in range(seg_counts[ep_idx]):
            seg_comp_len = data.draw(st.integers(min_value=1, max_value=10))
            max_comp_len_expected = max(max_comp_len_expected, seg_comp_len)
            priors.append(
                AgentFlowCompactedSegment(
                    prompt_token_ids=[10 + p_idx, 20 + s_idx],
                    completion_token_ids=[65 + (k % 20) for k in range(seg_comp_len)],
                    action_mask=[1] * seg_comp_len,
                    logprobs=[-0.5] * seg_comp_len,
                    segment_index=s_idx,
                )
            )
        c_ids = [70 + (k % 20) for k in range(primary_comp_len)]
        episodes.append(
            AgentFlowEpisode(
                prompt_index=p_idx,
                group_id=ep_idx,
                prompt_token_ids=[30 + p_idx, 40 + (ep_idx % group_size)],
                completion_token_ids=c_ids,
                action_mask=[1] * primary_comp_len,
                step_rewards=[rewards[ep_idx]],
                episode_reward=rewards[ep_idx],
                turns=(
                    AgentFlowTurn(
                        turn_index=0,
                        prompt_text="p",
                        action_text="a",
                        action_token_ids=c_ids,
                        observation_text="",
                        observation_token_ids=[],
                        reward=rewards[ep_idx],
                        terminated=True,
                        truncated=False,
                        logprobs=[-0.5] * primary_comp_len,
                    ),
                ),
                logprobs=[-0.5] * primary_comp_len,
                env_error=False,
                prior_segments=tuple(priors),
            )
        )

    grpo_args = GRPOConfig(
        total_batch_size=batch_size,
        num_generations=group_size,
        steps_per_generation=steps_per_generation,
        num_iterations=1,
        max_prompt_length=4,
        max_completion_length=12,
    )

    class _MockInner:
        def __init__(self):
            self.arguments = grpo_args
            self.processing_class = _TinyTokenizer()
            self.steps_per_generation = steps_per_generation
            self.num_iterations = 1
            self.padding_value = 0
            self._buffered_grpo_batch = None
            self._buffered_grpo_queue = []
            self._buffered_grpo_remaining = 0
            self._grpo_fetch_cycle_pos = 0
            self._grpo_active_reuse_span = 0
            self._pending_grpo_step_rows = None
            self._grpo_cached_raw_batch = None

        _generation_reuse_span = GRPOTrainer._generation_reuse_span
        _slice_model_batch_chunks = staticmethod(GRPOTrainer._slice_model_batch_chunks)
        _take_buffered_grpo_batch = GRPOTrainer._take_buffered_grpo_batch
        _store_buffered_grpo_batch = GRPOTrainer._store_buffered_grpo_batch

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

    inner = _MockInner()
    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(
            base_trainer_type="grpo",
            group_size=group_size,
            max_prompt_length=4,
            max_completion_length=12,
            dynamic_sequence_buckets=True,
            sequence_length_buckets=(8, 12, 16),
        ),
        trainer=inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]

    full_batch, metrics = af._adapt_episodes_to_trainer(
        episodes, group_size=group_size, state=SimpleNamespace(step=0), is_train=True
    )

    total_prior = sum(seg_counts)
    total_active = num_episodes + total_prior
    total_rows = int(full_batch["prompt_ids"].shape[0])

    # Static-shape & FSDP-alignment invariant.
    assert total_rows % fixed_step_rows == 0
    assert total_rows >= total_active
    assert total_rows - total_active < fixed_step_rows
    # Dynamic bucket width covers longest completion across BOTH primary and prior segments.
    assert int(full_batch["completion_ids"].shape[1]) >= max_comp_len_expected
    assert metrics["agent_flow/max_completion_tokens"] == float(max_comp_len_expected)
    assert metrics["agent_flow/compacted_episodes"] == float(sum(1 for c in seg_counts if c > 0))
    assert metrics["agent_flow/compaction_segments"] == float(total_prior)
    assert metrics["agent_flow/total_training_segments"] == float(total_active)

    # Prior-segment advantage inheritance & filler-row zero-mask invariants.
    adv = np.asarray(full_batch["advantages"])
    cmask = np.asarray(full_batch["completion_mask"])
    cattn = np.asarray(full_batch["completion_attention_mask"])
    dweights = np.asarray(full_batch["difficulty_weights"])
    erew = np.asarray(full_batch["environment_rewards"])
    cursor = num_episodes
    for ep_idx, count in enumerate(seg_counts):
        for _ in range(count):
            assert np.isclose(adv[cursor], adv[ep_idx])
            cursor += 1
    assert cursor == total_active
    for pad_idx in range(total_active, total_rows):
        assert int(np.sum(cmask[pad_idx])) == 0
        assert int(np.sum(cattn[pad_idx])) == 0
        assert float(adv[pad_idx]) == 0.0
        assert float(dweights[pad_idx]) == 0.0
        assert float(erew[pad_idx]) == 0.0

    # Every minibatch emitted by _store_buffered_grpo_batch / _take_buffered_grpo_batch has EXACTLY fixed_step_rows!
    first_mb, _ = inner._store_buffered_grpo_batch(full_batch, metrics)
    assert int(first_mb["prompt_ids"].shape[0]) == fixed_step_rows
    num_chunks = total_rows // fixed_step_rows
    for _ in range(num_chunks - 1):
        nxt = inner._take_buffered_grpo_batch()
        assert nxt is not None
        assert int(nxt[0]["prompt_ids"].shape[0]) == fixed_step_rows
    assert inner._take_buffered_grpo_batch() is None


@settings(max_examples=80, deadline=None)
@given(
    max_model_len=st.integers(min_value=16, max_value=524288),
    extra_tokens=st.integers(min_value=0, max_value=65536),
    template_kind=st.sampled_from(["no_room", "budget", "image_expanded"]),
)
def test_property_anthropic_overflow_formatter_always_emits_compaction_trigger(
    max_model_len: int,
    extra_tokens: int,
    template_kind: str,
):
    """Any admission context-overflow message must format into Anthropic's exact auto-compaction trigger string."""
    prompt_len = max_model_len + extra_tokens
    if template_kind == "no_room":
        raw = (
            f"Prompt leaves no room for a new token: prompt_len={prompt_len}, max_model_len={max_model_len}, reserve=0."
        )
    elif template_kind == "budget":
        raw = f"Prompt too long: length={prompt_len} > budget={max_model_len} (model_max={max_model_len}, reserve=0)."
    else:
        raw = f"Request req-x: image-expanded prompt has {prompt_len} tokens, which does not fit max_model_len={max_model_len}."

    formatted = _format_anthropic_context_overflow_message(raw)
    assert formatted == f"prompt is too long: {prompt_len} tokens > {max_model_len} maximum"


@settings(max_examples=30, deadline=None)
@given(
    num_episodes=st.integers(min_value=2, max_value=6),
    prompt_w=st.integers(min_value=2, max_value=8),
    comp_w=st.integers(min_value=2, max_value=8),
    lp_val=st.floats(min_value=-5.0, max_value=-0.1, allow_nan=False, allow_infinity=False),
    ref_delta=st.floats(min_value=0.25, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_property_ref_bypass_loop_core_never_silently_copies_sampling_logps(
    num_episodes: int,
    prompt_w: int,
    comp_w: int,
    lp_val: float,
    ref_delta: float,
):
    """When _uses_ref_bypass_loop_core() is True and ref_state is None, compute_refmodel_logps MUST run on active state."""
    ref_val = lp_val - ref_delta
    ref_calls: list[tuple[tp.Any, tp.Any, tuple[int, int]]] = []

    class _MockBypassGRPO:
        arguments = GRPOConfig(max_prompt_length=prompt_w, max_completion_length=comp_w, beta=0.05)
        processing_class = _TinyTokenizer()
        padding_value = 0
        ref_state = None

        def _uses_ref_bypass_loop_core(self) -> bool:
            return True

        def compute_refmodel_logps(self, gs, go, ids, mask, model_kwargs):
            del mask, model_kwargs
            ref_calls.append((gs, go, tuple(int(d) for d in ids.shape)))
            return np.full((int(ids.shape[0]), comp_w), ref_val, dtype=np.float32)

        def _preprocess_batch_input(self, state, batch, is_train):
            return batch, {}

    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(
            base_trainer_type="grpo",
            group_size=2,
            max_prompt_length=prompt_w,
            max_completion_length=comp_w,
        ),
        trainer=_MockBypassGRPO(),
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]
    eps = [
        AgentFlowEpisode(
            prompt_index=i // 2,
            group_id=i,
            prompt_token_ids=[10, 11],
            completion_token_ids=[65, 66],
            action_mask=[1, 1],
            step_rewards=[float(i % 2)],
            episode_reward=float(i % 2),
            turns=(),
            logprobs=[lp_val, lp_val],
        )
        for i in range(num_episodes)
    ]
    state = SimpleNamespace(step=1, graphstate="state_gs", graphother="state_go")
    batch, _ = af._adapt_episodes_to_trainer(eps, group_size=2, state=state, is_train=True)

    assert len(ref_calls) == 1
    assert ref_calls[0][:2] == ("state_gs", "state_go")
    assert ref_calls[0][2] == (num_episodes, prompt_w + comp_w)
    ref_out = np.asarray(batch["ref_per_token_logps"], dtype=np.float32)
    assert np.allclose(ref_out, ref_val, atol=1e-5)
    assert not np.allclose(ref_out, lp_val, atol=1e-3)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    group_size=st.integers(min_value=2, max_value=4),
    num_groups=st.integers(min_value=1, max_value=3),
    eff_weight=st.floats(min_value=0.0, max_value=0.45, allow_nan=False, allow_infinity=False),
    overlong_weight=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    soft_budget=st.one_of(st.none(), st.integers(min_value=2, max_value=12)),
    data=st.data(),
)
def test_property_agent_flow_token_efficiency_preserves_ordering_and_propagates_to_prior_segments(
    group_size: int,
    num_groups: int,
    eff_weight: float,
    overlong_weight: float,
    soft_budget: int | None,
    data: st.DataObject,
):
    """AgentFlow token-efficiency wiring must preserve strict correct>incorrect ordering and segment inheritance."""
    n = num_groups * group_size
    episodes: list[AgentFlowEpisode] = []
    base_rewards: list[float] = []
    for idx in range(n):
        rew = float(data.draw(st.sampled_from([0.0, 1.0])))
        base_rewards.append(rew)
        c_len = data.draw(st.integers(min_value=1, max_value=6))
        n_priors = data.draw(st.integers(min_value=0, max_value=2))
        priors = tuple(
            AgentFlowCompactedSegment(
                prompt_token_ids=[10, 11],
                completion_token_ids=[65] * data.draw(st.integers(min_value=1, max_value=6)),
                action_mask=[1] * 1,
                logprobs=None,
                segment_index=s_idx,
            )
            for s_idx in range(n_priors)
        )
        # Ensure action_mask matches completion length for every prior segment.
        priors = tuple(
            AgentFlowCompactedSegment(
                prompt_token_ids=seg.prompt_token_ids,
                completion_token_ids=seg.completion_token_ids,
                action_mask=[1] * len(seg.completion_token_ids),
                logprobs=[-0.5] * len(seg.completion_token_ids),
                segment_index=seg.segment_index,
            )
            for seg in priors
        )
        episodes.append(
            AgentFlowEpisode(
                prompt_index=idx // group_size,
                group_id=idx,
                prompt_token_ids=[10, 11],
                completion_token_ids=[66] * c_len,
                action_mask=[1] * c_len,
                step_rewards=[rew],
                episode_reward=rew,
                turns=(),
                logprobs=[-0.5] * c_len,
                prior_segments=priors,
            )
        )

    inner = SimpleNamespace(
        arguments=GRPOConfig(
            total_batch_size=num_groups,
            num_generations=group_size,
            max_prompt_length=4,
            max_completion_length=16,
        ),
        processing_class=_TinyTokenizer(),
        padding_value=0,
        _preprocess_batch_input=lambda s, b, t: (b, {}),
    )
    af = AgentFlowTrainer(
        arguments=AgentFlowConfig(
            base_trainer_type="grpo",
            group_size=group_size,
            max_prompt_length=4,
            max_completion_length=16,
            token_efficiency_weight=eff_weight,
            token_efficiency_pass_threshold=0.5,
            token_efficiency_soft_budget=soft_budget,
            token_efficiency_overlong_weight=overlong_weight,
        ),
        trainer=inner,
        environment_factory=lambda **kw: None,
    )
    af._gather_array = lambda arr: np.asarray(arr)  # type: ignore[method-assign]
    batch, metrics = af._adapt_episodes_to_trainer(
        episodes, group_size=group_size, state=SimpleNamespace(step=0), is_train=True
    )

    shaped_rew = np.asarray(batch["environment_rewards"], dtype=np.float32)
    adv = np.asarray(batch["advantages"], dtype=np.float32)
    assert np.all(np.isfinite(shaped_rew))
    assert np.all(np.isfinite(adv))

    # Strict outcome ordering per group: every correct rollout strictly outranks every incorrect rollout.
    for g in range(num_groups):
        lo = g * group_size
        hi = lo + group_size
        corr = [shaped_rew[i] for i in range(lo, hi) if base_rewards[i] >= 0.5]
        incorr = [shaped_rew[i] for i in range(lo, hi) if base_rewards[i] < 0.5]
        if corr and incorr:
            assert min(corr) > max(incorr)

    # Every prior segment inherits its parent episode's exact shaped reward & advantage.
    cursor = n
    for ep_idx, ep in enumerate(episodes):
        for _ in ep.prior_segments:
            assert np.isclose(shaped_rew[cursor], shaped_rew[ep_idx])
            assert np.isclose(adv[cursor], adv[ep_idx])
            cursor += 1

    assert metrics["agent_flow/mean_efficiency_penalty"] >= 0.0
    assert metrics["agent_flow/efficiency_shaped_groups"] >= 0.0
