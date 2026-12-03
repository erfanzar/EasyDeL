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

"""Host-only unit tests for multi-host continuous rollout serialization and collective error handling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.trainers._shared import continuous_rollout, esurge_generation

pytestmark = pytest.mark.cpu_ok


def test_serialize_and_deserialize_request_outputs_nested_prompt_logprobs_and_weight_versions():
    outputs = [
        RequestOutput(
            request_id="req-nested",
            prompt=["Solve x + 1 = 3."],
            prompt_token_ids=[[11, 22, 33]],
            finished=True,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="2",
                    token_ids=[101, 102, 103, 104],
                    logprobs=[
                        {101: SimpleNamespace(logprob=-0.125)},  # type: ignore[dict-item]
                        {102: -0.25},
                        None,  # type: ignore[list-item]
                        SimpleNamespace(logprob=-0.5),  # type: ignore[list-item]
                    ],
                    finish_reason="stop",
                    reasoning_content="subtract 1",
                    tool_calls=[{"name": "calc", "arguments": {"expr": "3-1"}}],
                    raw_text="<think>subtract 1</think>2",
                    weight_version_segments=[(0, 2), (2, 4)],
                    oldest_kv_weight_version=1,
                )
            ],
        ),
        RequestOutput(
            request_id="req-multi-chunk",
            prompt="plain prompt",
            prompt_token_ids=[[44, 55], [66]],
            finished=True,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="ok",
                    token_ids=[201],
                    logprobs=None,
                    finish_reason="length",
                )
            ],
        ),
        SimpleNamespace(
            request_id="req-ndarray",
            prompt=["part1 ", "part2"],
            prompt_token_ids=np.array([[77, 88]], dtype=np.int32),
            finished=True,
            outputs=[],
        ),
    ]

    payload = continuous_rollout.serialize_request_outputs(outputs)
    restored = continuous_rollout.deserialize_request_outputs(payload)

    assert len(restored) == 3

    r0 = restored[0]
    assert r0.request_id == "req-nested"
    assert r0.prompt == "Solve x + 1 = 3."
    assert r0.prompt_token_ids == [11, 22, 33]
    assert r0.oldest_kv_weight_version == 1
    assert r0.oldest_weight_version == 2
    assert r0.newest_weight_version == 4

    c0 = r0.outputs[0]
    assert c0.token_ids == [101, 102, 103, 104]
    assert c0.logprobs == [{101: -0.125}, {102: -0.25}, None, -0.5]
    assert c0.reasoning_content == "subtract 1"
    assert c0.tool_calls == [{"name": "calc", "arguments": {"expr": "3-1"}}]
    assert c0.raw_text == "<think>subtract 1</think>2"
    assert c0.weight_version_segments == [(0, 2), (2, 4)]
    assert c0.oldest_kv_weight_version == 1
    assert esurge_generation.expand_weight_version_segments(c0.weight_version_segments, 4) == [2, 2, 4, 4]

    r1 = restored[1]
    assert r1.prompt == "plain prompt"
    assert r1.prompt_token_ids == [44, 55, 66]
    assert r1.outputs[0].weight_version_segments is None
    assert r1.outputs[0].oldest_kv_weight_version is None

    r2 = restored[2]
    assert r2.prompt == "part1 part2"
    assert r2.prompt_token_ids == [77, 88]
    assert r2.outputs == []


def test_run_coordinated_esurge_session_broadcasts_error_when_serialize_fn_fails(monkeypatch):
    from jax.experimental import multihost_utils

    broadcast_calls: list[np.ndarray] = []

    def _fake_broadcast(arr):
        arr_np = np.asarray(arr).copy()
        broadcast_calls.append(arr_np)
        return arr_np

    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", _fake_broadcast)
    monkeypatch.setattr(continuous_rollout.jax, "process_index", lambda: 0)

    pause_count = 0

    class _FakeESurge:
        is_coordination_leader = True

        def pause(self):
            nonlocal pause_count
            pause_count += 1

    def _failing_serialize(_res):
        raise TypeError("cannot serialize nested prompt_token_ids")

    with pytest.raises(TypeError, match="cannot serialize nested prompt_token_ids"):
        continuous_rollout.run_coordinated_esurge_session(
            _FakeESurge(),
            leader_fn=lambda: ["ok-result"],
            serialize_fn=_failing_serialize,
            deserialize_fn=lambda b: b,
            is_multihost=True,
        )

    # Leader pauses once before serialize_fn (unblocking workers), then broadcasts status=-1 + error bytes.
    assert pause_count == 1
    assert len(broadcast_calls) == 3
    assert int(broadcast_calls[0][0]) == -1
    err_bytes = broadcast_calls[2].tobytes().decode("utf-8")
    assert "TypeError: cannot serialize nested prompt_token_ids" in err_bytes


def test_run_coordinated_esurge_session_success_and_leader_error_broadcast(monkeypatch):
    from jax.experimental import multihost_utils

    broadcast_calls: list[np.ndarray] = []

    def _fake_broadcast(arr):
        arr_np = np.asarray(arr).copy()
        broadcast_calls.append(arr_np)
        return arr_np

    monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", _fake_broadcast)
    monkeypatch.setattr(continuous_rollout.jax, "process_index", lambda: 0)

    pause_count = 0

    class _FakeESurge:
        is_coordination_leader = True

        def pause(self):
            nonlocal pause_count
            pause_count += 1

    # Success path: pauses once, broadcasts status=0 and serialized payload.
    res = continuous_rollout.run_coordinated_esurge_session(
        _FakeESurge(),
        leader_fn=lambda: {"v": 7},
        serialize_fn=lambda x: b"payload-ok",
        deserialize_fn=lambda b: b,
        is_multihost=True,
    )
    assert res == {"v": 7}
    assert pause_count == 1
    assert int(broadcast_calls[0][0]) == 0
    assert broadcast_calls[2].tobytes() == b"payload-ok"

    # Leader failure path: pauses once inside except, broadcasts status=-1 and error bytes.
    broadcast_calls.clear()
    pause_count = 0

    def _failing_leader():
        raise RuntimeError("rollout failure")

    with pytest.raises(RuntimeError, match="rollout failure"):
        continuous_rollout.run_coordinated_esurge_session(
            _FakeESurge(),
            leader_fn=_failing_leader,
            serialize_fn=lambda _x: b"",
            deserialize_fn=lambda b: b,
            is_multihost=True,
        )
    assert pause_count == 1
    assert int(broadcast_calls[0][0]) == -1
    assert "RuntimeError: rollout failure" in broadcast_calls[2].tobytes().decode("utf-8")
