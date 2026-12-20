# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Streaming assistant turns: one chat-model interface, one tool loop, live events."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import typing as tp

if tp.TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)
PROVIDER_TIMEOUT_S, MAX_TOOL_RESULT_CHARS, TOOL_RESULT_PREVIEW_CHARS = 120.0, 12000, 400
TURN_TIMEOUT_S = 300.0
MAX_TOOL_CALLS_PER_ROUND = 8
MAX_TOOL_CALLS_PER_TURN = 24
_BAD_CALL = "the assistant provider returned a malformed tool call"
_TOO_MANY_CALLS = "the assistant provider exceeded the tool call limit"
_Obj: tp.TypeAlias = dict[str, tp.Any]
StreamEvent: tp.TypeAlias = _Obj


class AssistantProviderError(RuntimeError):
    """The provider could not answer; the message never carries a key or token."""


class ChatModel(tp.Protocol):
    model: str

    def stream(self, messages: list[_Obj], tools: list[_Obj]) -> tp.AsyncIterator[StreamEvent]: ...


class ToolRunner(tp.Protocol):
    drafts: list[_Obj]
    requests: list[tp.Any]

    async def call(self, name: str, arguments: _Obj) -> tp.Any: ...


def scrub(text: str, secret: str | None) -> str:
    return text.replace(secret, "[redacted]") if secret else text


class OpenAICompatibleChat:
    """OpenAI-compatible ``/chat/completions`` endpoint streamed over SSE or plain JSON."""

    def __init__(self, *, base_url: str, model: str, api_key: str | None, transport: tp.Any = None) -> None:
        self.url, self.model = base_url.rstrip("/") + "/chat/completions", model
        self._key, self._transport = api_key, transport

    def __repr__(self) -> str:
        return f"OpenAICompatibleChat(url={self.url!r}, model={self.model!r})"

    async def stream(self, messages: list[_Obj], tools: list[_Obj]) -> tp.AsyncIterator[StreamEvent]:
        import httpx

        hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self._key:
            hdrs["Authorization"] = f"Bearer {self._key}"
        body: _Obj = {"model": self.model, "messages": messages, "stream": True}
        if tools:
            body |= {"tools": [{"type": "function", "function": s} for s in tools], "tool_choice": "auto"}
        try:
            async with (
                httpx.AsyncClient(timeout=PROVIDER_TIMEOUT_S, transport=self._transport) as client,
                client.stream("POST", self.url, json=body, headers=hdrs) as resp,
            ):
                if resp.status_code != 200:
                    raw = (await resp.aread()).decode("utf-8", "replace")
                    logger.warning("assistant provider answered HTTP %s", resp.status_code)
                    msg = f"the assistant provider answered HTTP {resp.status_code}: {scrub(raw[:300], self._key)}"
                    raise AssistantProviderError(msg)
                if "text/event-stream" not in resp.headers.get("content-type", ""):
                    parsed = None
                    with contextlib.suppress(ValueError, KeyError, IndexError, TypeError, RecursionError):
                        parsed = json.loads(await resp.aread())["choices"][0]["message"]
                    if not isinstance(parsed, dict):
                        raise AssistantProviderError("the assistant provider returned an unreadable answer")
                    if parsed.get("content"):
                        yield {"type": "text", "delta": str(parsed["content"])}
                    yield {"type": "message", "message": parsed}
                    return
                async for ev in _sse_round(resp):
                    yield ev
        except httpx.HTTPError as exc:
            logger.warning("assistant provider unreachable: %s", type(exc).__name__)
            raise AssistantProviderError(f"the assistant provider is unreachable ({type(exc).__name__})") from None


def _call_list(raw: object) -> list[_Obj]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise AssistantProviderError(_BAD_CALL)
    if len(raw) > MAX_TOOL_CALLS_PER_ROUND:
        raise AssistantProviderError(_TOO_MANY_CALLS)
    for call in raw:
        if not isinstance(call, dict) or call.get("type") not in (None, "function"):
            raise AssistantProviderError(_BAD_CALL)
    return raw


def _finite_number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise AssistantProviderError(_BAD_CALL)
    return value


def _parse_batch(calls: list[_Obj], used: int) -> list[tuple[str, str, _Obj]]:
    # Validate the entire batch before announcing or executing even its first action.
    if used + len(calls) > MAX_TOOL_CALLS_PER_TURN:
        raise AssistantProviderError(_TOO_MANY_CALLS)
    parsed = []
    ids: set[str] = set()
    for call in calls:
        cid, fn = call.get("id"), call.get("function")
        if not isinstance(cid, str) or not cid.strip() or cid in ids or not isinstance(fn, dict):
            raise AssistantProviderError(_BAD_CALL)
        ids.add(cid)
        name, raw = fn.get("name"), fn.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(raw, str):
            raise AssistantProviderError(_BAD_CALL)
        try:
            args = json.loads(raw, parse_constant=_finite_number, parse_float=_finite_number)
        except (ValueError, RecursionError):
            raise AssistantProviderError(_BAD_CALL) from None
        if not isinstance(args, dict):
            raise AssistantProviderError(_BAD_CALL)
        parsed.append((cid, name, args))
    return parsed


async def _sse_round(response: httpx.Response) -> tp.AsyncIterator[StreamEvent]:
    content: list[str] = []
    calls: dict[int, _Obj] = {}
    async for raw_line in response.aiter_lines():
        if not (line := raw_line.strip()).startswith("data:"):
            continue
        if (data := line[5:].strip()) == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except (ValueError, RecursionError):
            raise AssistantProviderError("the assistant provider returned an unreadable answer") from None
        ch = chunk.get("choices") if isinstance(chunk, dict) else None
        first = ch[0] if isinstance(ch, list) and ch and isinstance(ch[0], dict) else {}
        if not isinstance(delta := first.get("delta"), dict):
            continue
        if isinstance(think := (delta.get("reasoning_content") or delta.get("reasoning")), str) and think:
            yield {"type": "thinking", "delta": think}
        if isinstance(text := delta.get("content"), str) and text:
            content.append(text)
            yield {"type": "text", "delta": text}
        for call in _call_list(delta.get("tool_calls")):
            idx, cid, fn = call.get("index", len(calls)), call.get("id"), call.get("function", {})
            if type(idx) is not int or idx < 0 or not isinstance(fn, dict):
                raise AssistantProviderError(_BAD_CALL)
            if idx not in calls and len(calls) >= MAX_TOOL_CALLS_PER_ROUND:
                raise AssistantProviderError(_TOO_MANY_CALLS)
            name, args = fn.get("name"), fn.get("arguments", "")
            if not isinstance(cid, str | None) or not isinstance(name, str | None) or not isinstance(args, str):
                raise AssistantProviderError(_BAD_CALL)
            slot = calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if (cid and slot["id"] not in ("", cid)) or (name and slot["function"]["name"] not in ("", name)):
                raise AssistantProviderError(_BAD_CALL)
            slot["id"] = cid or slot["id"]
            slot["function"]["name"] = slot["function"]["name"] or name or ""
            slot["function"]["arguments"] += args
    tcalls = [{**calls[i], "id": calls[i]["id"] or f"call_{i}"} for i in sorted(calls)]
    msg: _Obj = {"role": "assistant", "content": "".join(content) or None, **({"tool_calls": tcalls} if calls else {})}
    yield {"type": "message", "message": msg}


@contextlib.asynccontextmanager
async def _within_turn(deadline: float) -> tp.AsyncIterator[None]:
    # Never leave a cancellation timer armed while the consumer owns the task at a yield.
    loop = asyncio.get_running_loop()
    try:
        if loop.time() >= deadline:
            raise TimeoutError
        async with asyncio.timeout_at(deadline):
            yield
        if loop.time() >= deadline:
            raise TimeoutError
    except TimeoutError:
        raise AssistantProviderError("the assistant turn timed out") from None


async def run_turn_stream(
    model: ChatModel,
    tools: ToolRunner,
    history: list[_Obj],
    *,
    system: str,
    tool_specs: list[_Obj],
    max_steps: int,
    before_request: tp.Callable[[], tp.Awaitable[None]] | None = None,
) -> tp.AsyncIterator[StreamEvent]:
    """Run at most ``max_steps`` rounds, yielding every step, delta and tool call as it happens."""

    deadline = asyncio.get_running_loop().time() + TURN_TIMEOUT_S
    messages: list[_Obj] = [{"role": "system", "content": system}, *history]
    trace: list[_Obj] = []
    plans = p if isinstance(p := getattr(tools, "plans", None), list) else []

    def _done(reply: str, steps: int) -> StreamEvent:
        reqs = [r.model_dump(mode="json") for r in tools.requests]
        ev: StreamEvent = {"type": "done", "reply": reply, "steps": steps, "tool_calls": trace}
        return ev | {"drafts": list(tools.drafts), "requests": reqs, "plans": list(plans)}

    for step in range(1, max_steps + 1):
        yield {"type": "step", "step": step, "max_steps": max_steps}
        msg: _Obj | None = None
        # The consumer may pause at the step event. Check only after it resumes,
        # including for the final model request after tool dispatch.
        if before_request is not None:
            async with _within_turn(deadline):
                await before_request()
        stream = model.stream(messages, tool_specs)
        while True:
            async with _within_turn(deadline):
                ev = await anext(stream, None)
            if ev is None:
                break
            if ev.get("type") == "message":
                msg = ev.get("message")
            else:
                yield ev
        if not isinstance(msg, dict):
            raise AssistantProviderError("the assistant provider ended its answer without a message")
        if not (calls := _call_list(msg.get("tool_calls"))):
            yield _done(str(msg.get("content") or ""), step)
            return
        batch = _parse_batch(calls, len(trace))
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for cid, name, args in batch:
            n_d, n_r, n_p = len(tools.drafts), len(tools.requests), len(plans)
            yield {"type": "tool_call", "id": cid, "name": name, "arguments": args}
            async with _within_turn(deadline):
                out_name, ok, result = await tools.call(name, args)
            enc = json.dumps(result, default=str)
            preview = enc if len(enc) <= TOOL_RESULT_PREVIEW_CHARS else enc[:TOOL_RESULT_PREVIEW_CHARS] + "…"
            yield {"type": "tool_result", "id": cid, "name": out_name, "ok": ok, "summary": preview}
            reqs = [r.model_dump(mode="json") for r in tools.requests[n_r:]]
            for kind, items in (("draft", tools.drafts[n_d:]), ("plan", plans[n_p:]), ("request", reqs)):
                for item in items:
                    yield {"type": kind, kind: item}
            if len(enc) > MAX_TOOL_RESULT_CHARS:
                enc = enc[:MAX_TOOL_RESULT_CHARS] + '..."(truncated)"'
            trace.append({"tool": name, "ok": ok})
            messages.append({"role": "tool", "tool_call_id": cid, "content": enc})
    yield _done(f"I stopped after {max_steps} steps without a final answer; ask a narrower question.", max_steps)


async def collect_turn(events: tp.AsyncIterator[StreamEvent]) -> _Obj:
    async for ev in events:
        if ev.get("type") == "done":
            return {k: v for k, v in ev.items() if k != "type"}
    raise AssistantProviderError("the assistant turn ended without an answer")


__all__ = tuple(
    "PROVIDER_TIMEOUT_S AssistantProviderError ChatModel OpenAICompatibleChat "
    "StreamEvent collect_turn run_turn_stream scrub".split()
)
