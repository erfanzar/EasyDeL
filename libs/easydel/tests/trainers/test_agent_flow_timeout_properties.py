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

"""CPU-safe Hypothesis property tests for rollout turn timeouts, cutoff classification, and episode diagnostics."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from easydel.environments.harnesses import HarnessTITOGateway
from easydel.trainers._shared.continuous_rollout import (
    ContinuousRolloutSession,
    SessionCutoffError,
    TurnTimeoutError,
)
from easydel.trainers.agent_flow_trainer.agent_flow_trainer import (
    AgentFlowEpisode,
    _deserialize_episodes,
    _format_agent_flow_transcript,
    _serialize_episodes,
)
from hypothesis import given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.cpu_ok


@settings(max_examples=40, deadline=None)
@given(
    error_reason=st.one_of(
        st.none(),
        st.sampled_from(["turn_timeout", "straggler_cutoff", "harness_timeout", "reset_error", "ValueError"]),
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=24),
    ),
    env_error=st.booleans(),
)
def test_episode_error_reason_roundtrip_and_transcript_formatting(
    error_reason: str | None,
    env_error: bool,
):
    """``AgentFlowEpisode.error_reason`` roundtrips through multi-host JSON and formats distinctly."""
    ep = AgentFlowEpisode(
        prompt_index=0,
        group_id=0,
        prompt_token_ids=[1, 2, 3],
        completion_token_ids=[],
        action_mask=[],
        step_rewards=[0.0],
        episode_reward=0.0,
        turns=(),
        logprobs=[],
        env_error=env_error,
        error_reason=error_reason if env_error else None,
    )
    restored = _deserialize_episodes(_serialize_episodes([ep]))[0]
    assert restored.env_error is ep.env_error
    assert restored.error_reason == ep.error_reason

    rendered = _format_agent_flow_transcript(restored, decode_ids=lambda _ids: "")
    if not env_error:
        assert rendered == "[empty episode]"
    elif error_reason == "turn_timeout":
        assert rendered == "[turn_timeout: aborted before first turn finished]"
        assert "[env_error:" not in rendered
    elif error_reason == "straggler_cutoff":
        assert rendered == "[straggler_cutoff: aborted before first turn finished]"
        assert "[env_error:" not in rendered
    elif error_reason:
        assert rendered == f"[env_error: {error_reason}]"
    else:
        assert rendered == "[env_error: no turns]"


def test_continuous_rollout_session_raises_turn_timeout_vs_session_cutoff():
    """Per-turn timeout raises ``TurnTimeoutError`` and increments ``timed_out_turns``; cutoff raises ``SessionCutoffError``."""
    aborted_ids: list[str] = []

    class _SlowESurge:
        def generate(self, prompts, sampling_params, use_tqdm=False, prompt_token_ids=None, request_id=None):
            del prompts, sampling_params, use_tqdm, prompt_token_ids
            rid = request_id[0] if request_id else "req"
            deadline = time.monotonic() + 2.0
            while rid not in aborted_ids and time.monotonic() < deadline:
                time.sleep(0.01)
            return []

        def abort_request(self, rid: str) -> None:
            aborted_ids.append(rid)

    session = ContinuousRolloutSession(
        esurge=_SlowESurge(),
        base_sampling_params=SimpleNamespace(max_tokens=32, n=1),
        turn_timeout_seconds=0.05,
    )
    with pytest.raises(TurnTimeoutError) as exc_info:
        session.generate_raw([1, 2, 3])
    assert exc_info.value.timeout_seconds == pytest.approx(0.05)
    assert isinstance(exc_info.value, RuntimeError)
    metrics = session.metrics("agent_flow")
    assert metrics["agent_flow/timed_out_turns"] == 1.0
    assert metrics["agent_flow/aborted_turns"] == 1.0

    # Session cutoff (stop_event already set) raises SessionCutoffError without incrementing timed_out_turns.
    session.stop_event.set()
    with pytest.raises(SessionCutoffError):
        session.generate_raw([1, 2, 3])
    assert session.metrics("agent_flow")["agent_flow/timed_out_turns"] == 1.0


def test_gateway_records_turn_timeout_and_cutoff_error_reason():
    """``HarnessTITOGateway`` tags finalized episode metadata with ``turn_timeout`` / ``straggler_cutoff``."""
    import json
    import urllib.error
    import urllib.request

    for exc_to_raise, expected_reason in [
        (TurnTimeoutError(420.0, request_id="r1"), "turn_timeout"),
        (SessionCutoffError("reached ready groups"), "straggler_cutoff"),
    ]:

        def _failing_gen(_ctx, _msgs, _tools, _exc=exc_to_raise):
            raise _exc

        gw = HarnessTITOGateway(
            generate_fn=_failing_gen,
            encode_messages_fn=lambda _m, _t: [1, 2, 3],
            model_name="test-model",
        ).start()
        try:
            _ep_id, api_key = gw.open_episode()
            req = urllib.request.Request(
                f"{gw.base_url_v1}/chat/completions",
                data=json.dumps({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(req, timeout=5.0)
            assert http_err.value.code == 500
            trajs, meta = gw.finalize_episode(api_key, reward=0.0)
            assert trajs == []
            assert meta["error_reason"] == expected_reason
        finally:
            gw.close()


def test_agent_flow_run_episode_distinguishes_turn_timeout_and_cutoff():
    """``AgentFlowTrainer._run_episode`` preserves distinct ``error_reason`` for timeouts vs straggler cutoffs."""
    from easydel.trainers.agent_flow_trainer.agent_flow_config import AgentFlowConfig
    from easydel.trainers.agent_flow_trainer.agent_flow_trainer import AgentFlowTrainer

    class _StubEnv:
        def reset(self):
            return SimpleNamespace(observation="solve x", info={})

        def step(self, action):
            return SimpleNamespace(observation="", reward=1.0, terminated=True, truncated=False, info={})

        def close(self):
            pass

    trainer = object.__new__(AgentFlowTrainer)
    trainer.arguments = AgentFlowConfig(max_turns=4, max_prompt_length=64, max_completion_length=64)
    trainer._episode_runner = None
    trainer._context_manager = None
    trainer._logged_episode_error = False
    trainer._encode_text = lambda text: [ord(c) for c in text[:8]] or [1]
    trainer._decode_ids = lambda ids: "".join(chr(max(32, min(126, i))) for i in ids)
    trainer._resolve_widths = lambda: (64, 64)
    trainer._resolve_eos_token_ids = lambda: [2]
    trainer._prepare_initial_prompt = lambda reset_res, task: (
        "solve x",
        [{"role": "user", "content": "solve x"}],
        [1, 2],
        False,
    )
    trainer._safe_close_env = lambda _e: None

    # Turn timeout
    ep_timeout = trainer._run_episode(
        state=None,
        task={"prompt": "solve x"},
        prompt_index=0,
        group_id=0,
        generate_turn_cb=lambda _ids, _txt, _t: (_ for _ in ()).throw(TurnTimeoutError(420.0)),
        env=_StubEnv(),
        close_env=True,
        stop_event=threading.Event(),
    )
    assert ep_timeout.env_error is True
    assert ep_timeout.error_reason == "turn_timeout"

    # Straggler cutoff
    stop_ev = threading.Event()
    ep_cutoff = trainer._run_episode(
        state=None,
        task={"prompt": "solve x"},
        prompt_index=0,
        group_id=1,
        generate_turn_cb=lambda _ids, _txt, _t: (_ for _ in ()).throw(SessionCutoffError("cutoff")),
        env=_StubEnv(),
        close_env=True,
        stop_event=stop_ev,
    )
    assert ep_cutoff.env_error is True
    assert ep_cutoff.error_reason == "straggler_cutoff"
