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

import dataclasses
from enum import Enum, StrEnum
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.inference.esurge.esurge_engine import CompletionOutput, RequestOutput
from easydel.inference.openai_api_modules import FunctionCall, ToolCall
from easydel.trainers._shared import continuous_rollout, esurge_generation
from easydel.trainers._shared.environment import ToolEnvWrapper
from easydel.trainers.base_trainer import BaseTrainer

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


class _FinishReasonEnum(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"


class _StatusCodeEnum(Enum):
    OK = 200


@dataclasses.dataclass
class _CustomToolPayload:
    name: str
    arguments: dict[str, object]
    priority: int


def test_serialize_and_deserialize_real_pydantic_tool_calls_and_enum_finish_reason():
    tc_primary = ToolCall(
        id="call_abc123",
        type="function",
        function=FunctionCall(name="python_exec", arguments='{"code": "print(2 + 2)"}'),
    )
    tc_with_extra = ToolCall.model_validate(
        {
            "id": "call_extra456",
            "type": "function",
            "function": {"name": "search_docs", "arguments": '{"query": "pgle"}'},
            "index": 1,
        }
    )

    outputs = [
        RequestOutput(
            request_id="req-pydantic-tools",
            prompt="Use python_exec to compute 2+2.",
            prompt_token_ids=[1, 2, 3],
            finished=True,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="",
                    token_ids=[10, 11, 12],
                    logprobs=[{10: -0.1}, {11: -0.2}, {12: -0.3}],
                    finish_reason=_FinishReasonEnum.TOOL_CALLS,
                    reasoning_content="Let me run python.",
                    tool_calls=[tc_primary, tc_with_extra],
                    raw_text='<think>Let me run python.</think><tool_call>{"name": "python_exec"}</tool_call>',
                )
            ],
        )
    ]

    payload = continuous_rollout.serialize_request_outputs(outputs)
    restored = continuous_rollout.deserialize_request_outputs(payload)

    assert len(restored) == 1
    comp = restored[0].outputs[0]
    assert comp.finish_reason == "tool_calls"
    assert type(comp.finish_reason) is str
    assert isinstance(comp.tool_calls, list)
    assert len(comp.tool_calls) == 2

    # OpenAI-shaped ToolCall objects roundtrip back to ToolCall instances for leader/worker parity.
    r_tc0, r_tc1 = comp.tool_calls
    assert isinstance(r_tc0, ToolCall)
    assert isinstance(r_tc1, ToolCall)
    assert r_tc0 == tc_primary
    assert r_tc0.id == "call_abc123"
    assert r_tc0.function.name == "python_exec"
    assert r_tc0.function.arguments == '{"code": "print(2 + 2)"}'
    assert r_tc1.id == "call_extra456"
    assert r_tc1.function.name == "search_docs"
    assert getattr(r_tc1, "index", None) == 1

    # Downstream trainers & environment wrappers consume restored tool calls identically to leader objects.
    dummy_wrapper = object.__new__(ToolEnvWrapper)
    assert dummy_wrapper._normalize_structured_tool_calls(comp.tool_calls) == [
        ("python_exec", '{"code": "print(2 + 2)"}'),
        ("search_docs", '{"query": "pgle"}'),
    ]
    normalized_chat = BaseTrainer._normalize_tool_call_payloads(comp.tool_calls)
    assert normalized_chat[0]["function"] == {"name": "python_exec", "arguments": {"code": "print(2 + 2)"}}
    assert normalized_chat[1]["function"] == {"name": "search_docs", "arguments": {"query": "pgle"}}


def test_serialize_and_deserialize_mixed_tool_calls_dataclasses_namespaces_and_numpy():
    tc_pydantic = ToolCall(
        id="call_mix_1",
        function=FunctionCall(name="calc", arguments='{"expr": "6*7"}'),
    )
    plain_dict_tc = {"name": "lookup", "arguments": {"key": "alpha", "step": np.int64(3)}}
    openai_dict_args_tc = {"type": "function", "function": {"name": "eval_expr", "arguments": {"x": np.float32(1.5)}}}
    dc_tc = _CustomToolPayload(name="run_sql", arguments={"limit": np.int32(5)}, priority=2)
    ns_tc = SimpleNamespace(name="ping", arguments=SimpleNamespace(host="localhost", retries=np.int16(2)))

    outputs = [
        RequestOutput(
            request_id="req-mixed",
            prompt="mixed metadata",
            prompt_token_ids=[5, 6],
            finished=True,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="done",
                    token_ids=[20, 21],
                    logprobs=[
                        {20: SimpleNamespace(logprob=np.float32(-0.5))},  # type: ignore[dict-item]
                        SimpleNamespace(logprob="non-numeric-meta"),  # type: ignore[list-item]
                    ],
                    finish_reason=_FinishReasonEnum.STOP,
                    reasoning_content=SimpleNamespace(summary="step1", code=_StatusCodeEnum.OK),  # type: ignore[arg-type]
                    tool_calls=[tc_pydantic, plain_dict_tc, openai_dict_args_tc, dc_tc, ns_tc],
                    raw_text=b"raw-bytes",  # type: ignore[arg-type]
                )
            ],
        )
    ]

    payload = continuous_rollout.serialize_request_outputs(outputs)
    restored = continuous_rollout.deserialize_request_outputs(payload)

    comp = restored[0].outputs[0]
    assert comp.finish_reason == "stop"
    assert comp.raw_text == "raw-bytes"
    assert comp.reasoning_content == {"summary": "step1", "code": 200}
    assert comp.logprobs == [{20: -0.5}, "non-numeric-meta"]

    assert isinstance(comp.tool_calls, list)
    assert len(comp.tool_calls) == 5
    assert isinstance(comp.tool_calls[0], ToolCall)
    assert comp.tool_calls[0] == tc_pydantic
    # Plain dicts, dataclasses, and namespaces stay JSON-compatible plain dicts.
    assert comp.tool_calls[1] == {"name": "lookup", "arguments": {"key": "alpha", "step": 3}}
    assert comp.tool_calls[2] == {"type": "function", "function": {"name": "eval_expr", "arguments": {"x": 1.5}}}
    assert comp.tool_calls[3] == {"name": "run_sql", "arguments": {"limit": 5}, "priority": 2}
    assert comp.tool_calls[4] == {"name": "ping", "arguments": {"host": "localhost", "retries": 2}}

    dummy_wrapper = object.__new__(ToolEnvWrapper)
    parsed = dummy_wrapper._normalize_structured_tool_calls(comp.tool_calls)
    assert [name for name, _ in parsed] == ["calc", "lookup", "eval_expr", "run_sql", "ping"]


def test_to_jsonable_handles_primitives_containers_numpy_and_cycles():
    cyclic: list[object] = []
    cyclic.append(cyclic)

    converted = continuous_rollout._to_jsonable(
        {
            "enum": _StatusCodeEnum.OK,
            "strenum": _FinishReasonEnum.STOP,
            "np_scalar": np.int64(9),
            "np_arr": np.array([1, 2], dtype=np.int32),
            "tuple_val": (1, "two"),
            "set_val": {42},
            "bytes_val": b"abc",
            "cyclic": cyclic,
        }
    )
    assert converted["enum"] == 200
    assert converted["strenum"] == "stop" and type(converted["strenum"]) is str
    assert converted["np_scalar"] == 9 and type(converted["np_scalar"]) is int
    assert converted["np_arr"] == [1, 2]
    assert converted["tuple_val"] == [1, "two"]
    assert converted["set_val"] == [42]
    assert converted["bytes_val"] == "abc"
    assert isinstance(converted["cyclic"], list) and isinstance(converted["cyclic"][0], str)
