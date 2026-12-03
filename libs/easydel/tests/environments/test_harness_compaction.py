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
"""Pure-Python unit tests for HarnessTITOGateway compaction, token usage, count_tokens, and ContinuousRolloutSession."""

from __future__ import annotations

import json
import typing as tp
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest
from easydel.environments.harnesses import (
    ContextLengthExceededError,
    GatewayTurnOutput,
    HarnessEnvironment,
    HarnessTITOGateway,
)
from easydel.trainers._shared.continuous_rollout import ContinuousRolloutSession, is_gateway_environment

pytestmark = pytest.mark.cpu_ok


def _http_post(
    url: str,
    payload: dict[str, tp.Any],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, tp.Any] | str]:
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, (json.loads(raw) if "application/json" in ctype else raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def _parse_sse_data(raw: str) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    cur_event: str | None = None
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((cur_event, line.split(":", 1)[1].strip()))
            cur_event = None
    return events


def _word_encode(messages: list[dict[str, tp.Any]], tools: list[dict[str, tp.Any]] | None) -> list[int]:
    tokens: list[int] = []
    for msg in messages:
        content = msg.get("content") or ""
        for word in str(content).split():
            tokens.append((sum(ord(c) for c in word) % 900) + 10)
    if tools:
        tokens.extend([999] * len(tools))
    return tokens or [10]


def test_harness_environment_declares_uses_tito_gateway_for_proxies():
    assert HarnessEnvironment.uses_tito_gateway is True

    class _Proxy:
        def __init__(self, target: tp.Any):
            self._target = target

        def __getattr__(self, name: str) -> tp.Any:
            return getattr(self._target, name)

    fake_harness_inst = object.__new__(HarnessEnvironment)
    proxy = _Proxy(fake_harness_inst)
    assert is_gateway_environment(proxy) is True


def test_gateway_real_usage_tokens_json_and_sse_all_protocols():
    def _gen(ctx: list[int], _msgs: list[dict[str, tp.Any]], _tools: tp.Any) -> GatewayTurnOutput:
        return GatewayTurnOutput(token_ids=[41, 42, 43], text="ok reply", logprobs=[-0.1, -0.2, -0.3])

    gw = HarnessTITOGateway(generate_fn=_gen, encode_messages_fn=_word_encode, model_name="test-policy").start()
    try:
        # 1. OpenAI Chat JSON + SSE (default and include_usage=True)
        _, key_chat = gw.open_episode()
        headers = {"Authorization": f"Bearer {key_chat}"}
        msg_payload = {"model": "test-policy", "messages": [{"role": "user", "content": "one two three four five"}]}
        status, body = _http_post(f"{gw.base_url}/v1/chat/completions", msg_payload, headers=headers)
        assert status == 200
        assert isinstance(body, dict)
        assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}

        # Streaming without stream_options -> real usage on final finish chunk.
        status, raw_sse = _http_post(
            f"{gw.base_url}/v1/chat/completions",
            {
                "model": "test-policy",
                "stream": True,
                "messages": [{"role": "user", "content": "a b c d"}],
            },
            headers=headers,
        )
        assert status == 200
        assert isinstance(raw_sse, str)
        chunks = [json.loads(d) for _, d in _parse_sse_data(raw_sse) if d != "[DONE]"]
        assert chunks[-1]["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}

        # Streaming with stream_options.include_usage=True -> dedicated trailing usage chunk.
        status, raw_sse_inc = _http_post(
            f"{gw.base_url}/v1/chat/completions",
            {
                "model": "test-policy",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "alpha beta gamma"}],
            },
            headers=headers,
        )
        assert status == 200
        assert isinstance(raw_sse_inc, str)
        chunks_inc = [json.loads(d) for _, d in _parse_sse_data(raw_sse_inc) if d != "[DONE]"]
        assert chunks_inc[-1]["choices"] == []
        assert chunks_inc[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}

        # 2. OpenAI Responses JSON + SSE
        _, key_resp = gw.open_episode()
        resp_headers = {"Authorization": f"Bearer {key_resp}"}
        status, rbody = _http_post(
            f"{gw.base_url}/v1/responses",
            {"model": "test-policy", "input": "hello world from responses"},
            headers=resp_headers,
        )
        assert status == 200
        assert isinstance(rbody, dict)
        assert rbody["usage"] == {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}

        status, rsse = _http_post(
            f"{gw.base_url}/v1/responses",
            {"model": "test-policy", "stream": True, "input": "one two"},
            headers=resp_headers,
        )
        assert status == 200
        assert isinstance(rsse, str)
        revents = {ev: json.loads(d) for ev, d in _parse_sse_data(rsse)}
        assert revents["response.completed"]["response"]["usage"] == {
            "input_tokens": 2,
            "output_tokens": 3,
            "total_tokens": 5,
        }

        # 3. Anthropic Messages JSON + SSE
        _, key_ant = gw.open_episode()
        ant_headers = {"x-api-key": key_ant}
        status, abody = _http_post(
            f"{gw.base_url}/v1/messages",
            {"model": "test-policy", "max_tokens": 32, "messages": [{"role": "user", "content": "w1 w2 w3 w4 w5 w6"}]},
            headers=ant_headers,
        )
        assert status == 200
        assert isinstance(abody, dict)
        assert abody["usage"] == {"input_tokens": 6, "output_tokens": 3}

        status, asse = _http_post(
            f"{gw.base_url}/v1/messages",
            {
                "model": "test-policy",
                "max_tokens": 32,
                "stream": True,
                "messages": [{"role": "user", "content": "x1 x2 x3"}],
            },
            headers=ant_headers,
        )
        assert status == 200
        assert isinstance(asse, str)
        aevents = [(ev, json.loads(d)) for ev, d in _parse_sse_data(asse)]
        msg_start = next(d for ev, d in aevents if ev == "message_start")
        msg_delta = next(d for ev, d in aevents if ev == "message_delta")
        assert msg_start["message"]["usage"]["input_tokens"] == 3
        assert msg_delta["usage"]["input_tokens"] == 3
        assert msg_delta["usage"]["output_tokens"] == 3
    finally:
        gw.close()


def test_gateway_anthropic_count_tokens_endpoint_uses_prefix_cache_without_mutation():
    def _gen(ctx: list[int], _msgs: list[dict[str, tp.Any]], _tools: tp.Any) -> GatewayTurnOutput:
        return GatewayTurnOutput(token_ids=[51, 52], text="assistant reply", logprobs=[-0.2, -0.3])

    gw = HarnessTITOGateway(generate_fn=_gen, encode_messages_fn=_word_encode, model_name="test-policy").start()
    try:
        # Missing/invalid episode token returns 401.
        status, _ = _http_post(
            f"{gw.base_url}/v1/messages/count_tokens",
            {"model": "test-policy", "messages": [{"role": "user", "content": "a b c"}]},
            headers={"x-api-key": "invalid-token"},
        )
        assert status == 401

        _, api_key = gw.open_episode()
        headers = {"x-api-key": api_key}
        ep = gw._lookup_episode(api_key)
        assert ep is not None

        # Turn 0 count_tokens before any generation (also supports /messages/count_tokens alias).
        status, body = _http_post(
            f"{gw.base_url}/messages/count_tokens",
            {"model": "test-policy", "messages": [{"role": "user", "content": "one two three"}]},
            headers=headers,
        )
        assert status == 200
        assert body == {"input_tokens": 3}
        assert ep.active_streams == {}
        assert ep.sealed_segments == []

        # Run turn 1 -> 3 prompt tokens + 2 action tokens = 5 tokens in active stream.
        status, _ = _http_post(
            f"{gw.base_url}/v1/messages",
            {"model": "test-policy", "max_tokens": 32, "messages": [{"role": "user", "content": "one two three"}]},
            headers=headers,
        )
        assert status == 200
        seg_tokens_before = list(ep.active_streams["root"].token_ids)
        assert len(seg_tokens_before) == 5

        # Continuation count_tokens uses active prefix (5) + delta ("obs1 obs2 obs3 obs4" = 4) = 9, with ZERO mutation.
        status, body_cont = _http_post(
            f"{gw.base_url}/v1/messages/count_tokens",
            {
                "model": "test-policy",
                "messages": [
                    {"role": "user", "content": "one two three"},
                    {"role": "assistant", "content": "assistant reply"},
                    {"role": "user", "content": "obs1 obs2 obs3 obs4"},
                ],
            },
            headers=headers,
        )
        assert status == 200
        assert body_cont == {"input_tokens": 9}
        assert ep.active_streams["root"].token_ids == seg_tokens_before
        assert ep.sealed_segments == []
    finally:
        gw.close()


def test_gateway_overflow_rejection_and_atomic_compaction_across_protocols():
    with pytest.raises(ValueError, match="max_context_tokens"):
        HarnessTITOGateway(generate_fn=lambda *a: None, encode_messages_fn=_word_encode, max_context_tokens=0)  # type: ignore[arg-type]

    gen_calls: list[int] = []

    def _gen(ctx: list[int], _msgs: list[dict[str, tp.Any]], _tools: tp.Any) -> GatewayTurnOutput:
        gen_calls.append(len(ctx))
        return GatewayTurnOutput(
            token_ids=[71, 72],
            text=f"reply_{len(gen_calls)}",
            logprobs=[-0.4, -0.5],
        )

    gw = HarnessTITOGateway(
        generate_fn=_gen,
        encode_messages_fn=_word_encode,
        model_name="test-policy",
        max_context_tokens=10,
    ).start()
    try:
        # 1. Anthropic flow: Turn 1 (4 prompt + 2 action = 6) -> Turn 2 overflows (6 + 5 = 11 >= 10) -> Compact -> Turn 3 succeeds!
        _, ant_key = gw.open_episode()
        ant_headers = {"x-api-key": ant_key}
        ep = gw._lookup_episode(ant_key)
        assert ep is not None

        st1, b1 = _http_post(
            f"{gw.base_url}/v1/messages",
            {"model": "test-policy", "max_tokens": 16, "messages": [{"role": "user", "content": "p1 p2 p3 p4"}]},
            headers=ant_headers,
        )
        assert st1 == 200
        assert b1["usage"] == {"input_tokens": 4, "output_tokens": 2}
        seg0_tokens_snapshot = list(ep.active_streams["root"].token_ids)
        assert len(gen_calls) == 1

        # Turn 2 overflows: 6 base + 5 new = 11 >= 10 -> HTTP 400 Anthropic prompt is too long, NO generate call, NO mutation.
        st2, b2 = _http_post(
            f"{gw.base_url}/v1/messages",
            {
                "model": "test-policy",
                "max_tokens": 16,
                "messages": [
                    {"role": "user", "content": "p1 p2 p3 p4"},
                    {"role": "assistant", "content": "reply_1"},
                    {"role": "user", "content": "o1 o2 o3 o4 o5"},
                ],
            },
            headers=ant_headers,
        )
        assert st2 == 400
        assert b2 == {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 11 tokens > 10 maximum",
            },
        }
        assert len(gen_calls) == 1
        assert ep.active_streams["root"].token_ids == seg0_tokens_snapshot
        assert ep.sealed_segments == []

        # Turn 3: harness compacted history into 3 summary tokens -> seals seg 0, opens seg 1!
        st3, b3 = _http_post(
            f"{gw.base_url}/v1/messages",
            {
                "model": "test-policy",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "summary compacted state"}],
            },
            headers=ant_headers,
        )
        assert st3 == 200
        assert b3["usage"] == {"input_tokens": 3, "output_tokens": 2}
        assert len(gen_calls) == 2

        trajs, _ = gw.finalize_episode(ant_key, reward=1.0)
        assert len(trajs) == 2
        assert list(trajs[0].input_ids) == seg0_tokens_snapshot
        assert sum(trajs[0].action_mask) == 2
        assert len(trajs[1].input_ids) == 5
        assert sum(trajs[1].action_mask) == 2

        # 2. OpenAI Chat & Responses overflow format check
        _, oai_key = gw.open_episode()
        oai_headers = {"Authorization": f"Bearer {oai_key}"}
        oversized_text = " ".join(f"tok{i}" for i in range(12))

        st_chat, b_chat = _http_post(
            f"{gw.base_url}/v1/chat/completions",
            {"model": "test-policy", "messages": [{"role": "user", "content": oversized_text}]},
            headers=oai_headers,
        )
        assert st_chat == 400
        assert b_chat == {
            "error": {
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "message": (
                    "This model's maximum context length is 10 tokens. However, your messages resulted in 12 tokens."
                ),
            }
        }

        st_resp, b_resp = _http_post(
            f"{gw.base_url}/v1/responses",
            {"model": "test-policy", "input": oversized_text},
            headers=oai_headers,
        )
        assert st_resp == 400
        assert b_resp["error"]["code"] == "context_length_exceeded"
        assert b_resp["error"]["type"] == "invalid_request_error"
        assert "10 tokens" in b_resp["error"]["message"] and "12 tokens" in b_resp["error"]["message"]
    finally:
        gw.close()


def test_continuous_rollout_session_reject_on_overflow_and_gateway_forwarding():
    seen_prompt_lens: list[int] = []

    class _FakeESurge:
        def generate(self, prompts, sampling_params, use_tqdm=False, request_id=None, prompt_token_ids=None):
            del prompts, sampling_params, use_tqdm, request_id
            assert prompt_token_ids is not None
            seen_prompt_lens.append(len(prompt_token_ids[0]))
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(token_ids=[88], text="ok", raw_text="ok", logprobs=[-0.1], finish_reason="stop")
                    ]
                )
            ]

        def abort_request(self, request_id: str) -> None:
            del request_id

    session = ContinuousRolloutSession(
        esurge=_FakeESurge(),
        base_sampling_params=SimpleNamespace(n=1, max_tokens=8, logprobs=0),
        total_length_bound=6,
        pad_token_id=0,
    )
    try:
        # Default reject_on_overflow=False preserves legacy left-clipping to total_length_bound - 1.
        out = session.generate_raw([1, 2, 3, 4, 5, 6, 7])
        assert out.token_ids == [88]
        assert seen_prompt_lens[-1] == 5

        # reject_on_overflow=True raises ContextLengthExceededError without calling eSurge.
        with pytest.raises(ContextLengthExceededError) as exc_info:
            session.generate_raw([1, 2, 3, 4, 5, 6, 7], reject_on_overflow=True)
        assert exc_info.value.prompt_tokens == 7
        assert exc_info.value.max_context_tokens == 6
        assert len(seen_prompt_lens) == 1

        # start_tito_gateway forwards max_context_tokens to HarnessTITOGateway and reject_on_overflow to generate_raw.
        fake_env = SimpleNamespace(uses_tito_gateway=True, _gateway=None)
        gw = session.start_tito_gateway(
            [fake_env],
            parse_output_fn=lambda text, tids, lps: GatewayTurnOutput(token_ids=tids, text=text, logprobs=lps),
            encode_messages_fn=_word_encode,
            max_context_tokens=6,
        )
        assert gw is not None
        assert gw._max_context_tokens == 6
        _, key = gw.open_episode()
        st, err = _http_post(
            f"{gw.base_url}/v1/messages",
            {"model": "easydel-rl-policy", "max_tokens": 8, "messages": [{"role": "user", "content": "a b c d e f"}]},
            headers={"x-api-key": key},
        )
        assert st == 400
        assert err["error"]["message"] == "prompt is too long: 6 tokens > 6 maximum"
        assert len(seen_prompt_lens) == 1
    finally:
        session.drain_and_close()
