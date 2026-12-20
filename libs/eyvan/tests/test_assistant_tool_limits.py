# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Turn-wide limits for the assistant and research tool loop, without a live provider."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from eyvan.server.api import assistant_stream as st


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _batch(count: int) -> list[dict[str, object]]:
    return [{"id": str(i), "function": {"name": "list_fleets", "arguments": "{}"}} for i in range(count)]


class _Model:
    model = "scripted"

    def __init__(self, *batches: object) -> None:
        self.batches = iter(batches)

    async def stream(self, messages, tools) -> AsyncIterator[st.StreamEvent]:
        yield {"type": "message", "message": {"tool_calls": next(self.batches, None), "content": "done"}}


class _Tools:
    def __init__(self) -> None:
        self.drafts = []
        self.requests = []
        self.calls = []

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return name, True, {}


def _turn(model: st.ChatModel, tools: _Tools) -> AsyncIterator[st.StreamEvent]:
    return st.run_turn_stream(model, tools, [], system="test", tool_specs=[], max_steps=6)


@pytest.mark.parametrize(("counts", "accepted"), [([9], 0), ([8, 8, 7, 2], 23)])
async def test_excess_batch_neither_announced_nor_partially_dispatched(counts, accepted) -> None:
    tools = _Tools()
    model = _Model(*(_batch(count) for count in counts))
    events = []
    with pytest.raises(st.AssistantProviderError, match="tool call"):
        async for event in _turn(model, tools):
            events.append(event["type"])
    assert len(tools.calls) == events.count("tool_call") == events.count("tool_result") == accepted
    assert "done" not in events


async def test_exact_budget_still_allows_the_final_answer() -> None:
    tools = _Tools()
    turn = await st.collect_turn(_turn(_Model(_batch(8), _batch(8), _batch(8)), tools))
    assert turn["reply"] == "done" and turn["steps"] == 4
    assert turn["tool_calls"] == [{"tool": "list_fleets", "ok": True}] * 24
    assert tools.calls == [("list_fleets", {})] * 24


@pytest.mark.parametrize(
    "batch",
    [
        42,
        {"private": "private"},
        ["private"],
        [{"id": "0", "function": {"name": "finish", "arguments": "{}"}}],
        [{"id": "private", "function": "private"}],
        [{"id": "private", "function": {"name": ["private"], "arguments": "{}"}}],
        [{"id": "private", "function": {"name": "finish", "arguments": {"private": True}}}],
        [{"id": "private", "function": {"name": "finish", "arguments": "[private"}}],
        [{"id": "private", "function": {"name": "finish", "arguments": "[]"}}],
        [{"id": "private", "function": {"name": "finish", "arguments": '{"private":NaN}'}}],
    ],
)
async def test_malformed_provider_batch_is_rejected_without_exposing_details(batch) -> None:
    tools = _Tools()
    if isinstance(batch, list):
        batch = [*_batch(1), *batch]
    events = []
    with pytest.raises(st.AssistantProviderError) as error:
        async for event in _turn(_Model(batch), tools):
            events.append(event)
    assert "private" not in str(error.value) + repr(events)
    assert not tools.calls


def _sse_model(*chunks) -> st.OpenAICompatibleChat:
    def respond(request: httpx.Request) -> httpx.Response:
        data = [json.dumps({"choices": [{"delta": {"tool_calls": calls}}]}) for calls in chunks]
        headers = {"content-type": "text/event-stream"}
        return httpx.Response(200, headers=headers, text="".join(f"data: {line}\n\n" for line in [*data, "[DONE]"]))

    return st.OpenAICompatibleChat(
        base_url="https://provider.test", api_key=None, model="m", transport=httpx.MockTransport(respond)
    )


@pytest.mark.parametrize(
    "chunks",
    [
        [_batch(9)],
        [_batch(8), _batch(9)[8:]],
        [[*_batch(1), "private"]],
        [[{"function": {"name": "finish", "arguments": 1}}]],
        [_batch(1), [{"index": 0, "id": "changed"}]],
    ],
)
async def test_sse_cannot_drop_or_coerce_bad_calls(chunks) -> None:
    tools = _Tools()
    with pytest.raises(st.AssistantProviderError):
        await st.collect_turn(_turn(_sse_model(*chunks), tools))
    assert not tools.calls


async def test_sse_fragments_are_not_separate_calls() -> None:
    first = [{"index": 0, "id": "a", "function": {"name": "list_fleets", "arguments": "{"}}]
    parts = [
        [{"index": 0, "type": None, "id": None, "function": {"name": None, "arguments": c}}] for c in '"region":"x"}'
    ]
    tools = _Tools()
    events = st.run_turn_stream(_sse_model(first, *parts), tools, [], system="test", tool_specs=[], max_steps=1)
    await st.collect_turn(events)
    assert tools.calls == [("list_fleets", {"region": "x"})]


@pytest.mark.parametrize("block", ["model", "dispatch"])
async def test_deadline_interrupts_stalled_work(monkeypatch, block) -> None:
    monkeypatch.setattr(st, "TURN_TIMEOUT_S", 0.05)
    stopped = asyncio.Event()

    async def stall(*args):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def stall_model(*args):
        yield {"type": "text", "delta": "partial"}
        await stall()

    model, tools = _Model(_batch(2)), _Tools()
    if block == "model":
        monkeypatch.setattr(model, "stream", stall_model)
    else:
        monkeypatch.setattr(tools, "call", stall)
    with pytest.raises(st.AssistantProviderError, match="timed out"):
        await asyncio.wait_for(st.collect_turn(_turn(model, tools)), 1)
    assert stopped.is_set()


async def test_deadline_does_not_cancel_consumer_or_allow_late_dispatch(monkeypatch) -> None:
    monkeypatch.setattr(st, "TURN_TIMEOUT_S", 0.05)
    tools = _Tools()
    events = _turn(_Model(_batch(1)), tools)
    assert (await anext(events))["type"] == "step"
    assert (await anext(events))["type"] == "tool_call"
    await asyncio.sleep(0.08)
    with pytest.raises(st.AssistantProviderError, match="timed out"):
        await anext(events)
    assert not tools.calls


async def test_external_cancellation_propagates_during_dispatch(monkeypatch) -> None:
    tools = _Tools()
    started = asyncio.Event()

    async def stall(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(tools, "call", stall)
    task = asyncio.create_task(st.collect_turn(_turn(_Model(_batch(1)), tools)))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
