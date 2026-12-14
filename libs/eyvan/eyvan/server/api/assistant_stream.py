# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Streaming assistant turns: one chat-model interface, one tool loop, live events."""

from __future__ import annotations

import contextlib
import json
import logging
import typing as tp

if tp.TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)
PROVIDER_TIMEOUT_S, MAX_TOOL_RESULT_CHARS, TOOL_RESULT_PREVIEW_CHARS = 120.0, 12000, 400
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
                    with contextlib.suppress(ValueError, KeyError, IndexError, TypeError):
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
        except ValueError:
            continue
        ch = chunk.get("choices") if isinstance(chunk, dict) else None
        first = ch[0] if ch and isinstance(ch[0], dict) else {}
        if not isinstance(delta := first.get("delta"), dict):
            continue
        if isinstance(think := (delta.get("reasoning_content") or delta.get("reasoning")), str) and think:
            yield {"type": "thinking", "delta": think}
        if isinstance(text := delta.get("content"), str) and text:
            content.append(text)
            yield {"type": "text", "delta": text}
        for call in (c for c in delta.get("tool_calls") or () if isinstance(c, dict)):
            idx = call["index"] if isinstance(call.get("index"), int) else len(calls)
            slot = calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            slot["id"] = str(call["id"]) if call.get("id") else slot["id"]
            if isinstance(fn := call.get("function"), dict):
                sfn = slot["function"]
                sfn["name"] = sfn["name"] or (str(fn["name"]) if fn.get("name") else "")
                sfn["arguments"] += fn["arguments"] if isinstance(fn.get("arguments"), str) else ""
    tcalls = [{**calls[i], "id": calls[i]["id"] or f"call_{i}"} for i in sorted(calls)]
    msg: _Obj = {"role": "assistant", "content": "".join(content) or None, **({"tool_calls": tcalls} if calls else {})}
    yield {"type": "message", "message": msg}


async def run_turn_stream(
    model: ChatModel, tools: ToolRunner, history: list[_Obj], *, system: str, tool_specs: list[_Obj], max_steps: int
) -> tp.AsyncIterator[StreamEvent]:
    """Run at most ``max_steps`` rounds, yielding every step, delta and tool call as it happens."""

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
        async for ev in model.stream(messages, tool_specs):
            if ev.get("type") == "message":
                msg = ev["message"]
            else:
                yield ev
        if msg is None:
            raise AssistantProviderError("the assistant provider ended its answer without a message")
        if not (calls := [c for c in msg.get("tool_calls") or () if isinstance(c, dict)]):
            yield _done(str(msg.get("content") or ""), step)
            return
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for call in calls:
            fn = call.get("function") or {}
            name, cid = str(fn.get("name", "")), str(call.get("id", ""))
            n_d, n_r, n_p = len(tools.drafts), len(tools.requests), len(plans)
            args = None
            with contextlib.suppress(ValueError):
                if isinstance(parsed := json.loads(fn.get("arguments") or "{}"), dict):
                    args = parsed
            yield {"type": "tool_call", "id": cid, "name": name, "arguments": args}
            if args is None:
                out_name, ok, result = name, False, {"error": "arguments were not a JSON object"}
            else:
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
