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

"""Anthropic Messages API (``/v1/messages`` and ``/v1/messages/count_tokens``) for :class:`eSurgeApiServer`."""

from __future__ import annotations

import asyncio
import json
import re
import traceback
import typing as tp
import uuid

from eformer.loggings import get_logger
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ...openai_api_modules import (
    ChatCompletionRequest,
    ChatCompletionStreamResponse,
    ChatMessage,
    FunctionDefinition,
    ToolDefinition,
    UsageInfo,
)
from ..engine.chat_templating import format_chat_prompt
from ..esurge_engine import RequestOutput, eSurge
from ._streaming import StreamCodec

logger = get_logger("eSurgeAnthropicAPI")

_SSE_PING_INTERVAL_S = 15.0
_STATUS_TO_ANTHROPIC_ERROR_TYPE: dict[int, str] = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    503: "overloaded_error",
    529: "overloaded_error",
}
_TOOL_CHOICE_MAP = {"auto": "auto", "none": "none", "any": "required"}
_OVERFLOW_PATTERNS = tuple(
    re.compile(p, flags=re.IGNORECASE | re.DOTALL)
    for p in (
        r"prompt_len\s*=\s*(\d+).*?max_model_len\s*=\s*(\d+)",
        r"prompt too long:\s*length\s*=\s*(\d+).*?model_max\s*=\s*(\d+)",
        r"(\d+)\s*tokens.*?(?:does not fit|exceeds)\s*max_model_len\s*=\s*(\d+)",
    )
)
_OVERFLOW_ANTHROPIC_RE = re.compile(r"prompt is too long:\s*\d+\s*tokens\s*>\s*\d+\s*maximum", flags=re.IGNORECASE)
_OVERFLOW_MAX_MODEL_LEN_ONLY_RE = re.compile(
    r"(?:does not fit|exceeds)\s*max_model_len\s*=\s*(\d+)", flags=re.IGNORECASE
)


class _AnthropicRequestBase(BaseModel):
    """Shared input fields for Anthropic Messages and token-counting requests."""

    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[dict[str, tp.Any]]
    system: str | list[dict[str, tp.Any]] | None = None
    tools: list[dict[str, tp.Any]] | None = None
    tool_choice: dict[str, tp.Any] | str | None = None
    thinking: dict[str, tp.Any] | None = None
    output_config: dict[str, tp.Any] | None = None
    chat_template_kwargs: dict[str, tp.Any] | None = None


class AnthropicMessagesRequest(_AnthropicRequestBase):
    """Official Anthropic Messages API ``POST /v1/messages`` request schema."""

    max_tokens: int = Field(..., ge=1)
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] | None = None
    metadata: dict[str, tp.Any] | None = None


class AnthropicCountTokensRequest(_AnthropicRequestBase):
    """Official Anthropic ``POST /v1/messages/count_tokens`` request schema."""


class AnthropicUsage(BaseModel):
    """Token usage payload returned by Anthropic Messages responses."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class AnthropicMessagesResponse(BaseModel):
    """Official Anthropic Messages API response body."""

    id: str
    type: tp.Literal["message"] = "message"
    role: tp.Literal["assistant"] = "assistant"
    model: str
    content: list[dict[str, tp.Any]]
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: AnthropicUsage


class AnthropicCountTokensResponse(BaseModel):
    """Official Anthropic token count response body."""

    input_tokens: int


def create_anthropic_error_response(
    status_code: int, message: str, *, error_type: str | None = None, request_id: str | None = None
) -> JSONResponse:
    """Create a JSON response matching the official Anthropic error envelope."""
    resolved = error_type or _STATUS_TO_ANTHROPIC_ERROR_TYPE.get(int(status_code), "api_error")
    return JSONResponse(
        status_code=int(status_code),
        content={"type": "error", "error": {"type": resolved, "message": str(message)}},
        headers={"request-id": request_id} if request_id else None,
    )


def _format_anthropic_context_overflow_message(exc_or_msg: Exception | str) -> str | None:
    """Translate eSurge context-overflow errors into Anthropic's auto-compaction trigger text."""
    pt, mc = getattr(exc_or_msg, "prompt_tokens", None), getattr(exc_or_msg, "max_context_tokens", None)
    if isinstance(pt, int) and isinstance(mc, int):
        return f"prompt is too long: {pt} tokens > {mc} maximum"
    msg = str(exc_or_msg)
    if _OVERFLOW_ANTHROPIC_RE.search(msg):
        return msg
    for pattern in _OVERFLOW_PATTERNS:
        if (match := pattern.search(msg)) is not None:
            return f"prompt is too long: {match.group(1)} tokens > {match.group(2)} maximum"
    if (fallback := _OVERFLOW_MAX_MODEL_LEN_ONLY_RE.search(msg)) is not None:
        return f"prompt is too long: input exceeds {fallback.group(1)} maximum"
    return None


def _format_anthropic_sse(event: str, data: dict[str, tp.Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _flatten_anthropic_text_blocks(value: tp.Any) -> str:
    if value is None or isinstance(value, str):
        return value or ""
    if not isinstance(value, list):
        return str(value)
    parts: list[str] = []
    for item in value:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            it = item.get("type")
            if it in ("text", "thinking"):
                parts.append(str(item.get(it, "")))
            elif "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def _convert_anthropic_image_block(block: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
    if not isinstance(src := block.get("source"), dict):
        return None
    if src.get("type") == "base64":
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{src.get('media_type') or 'image/png'};base64,{src.get('data') or ''}"},
        }
    if src.get("type") == "url" and src.get("url"):
        return {"type": "image_url", "image_url": {"url": str(src["url"])}}
    return None


def _parse_json_object(raw: tp.Any) -> dict[str, tp.Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


def _map_finish_reason_to_anthropic(finish_reason: str | None, *, has_tool_use: bool) -> str:
    if has_tool_use or finish_reason in ("tool_calls", "function_call"):
        return "tool_use"
    return {"length": "max_tokens", "stop_sequence": "stop_sequence"}.get(finish_reason or "", "end_turn")


def _convert_anthropic_tools(raw_tools: list[dict[str, tp.Any]] | None) -> list[ToolDefinition] | None:
    if not raw_tools:
        return None
    converted: list[ToolDefinition] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            continue
        src, pkey = (raw["function"], "parameters") if isinstance(raw.get("function"), dict) else (raw, "input_schema")
        if name := src.get("name"):
            params = src.get(pkey)
            converted.append(
                ToolDefinition(
                    type="function",
                    function=FunctionDefinition(
                        name=str(name),
                        description=src.get("description"),
                        parameters=params if isinstance(params, dict) else {"type": "object", "properties": {}},
                    ),
                )
            )
    return converted or None


def _convert_anthropic_tool_choice(raw_choice: dict[str, tp.Any] | str | None) -> str | dict[str, tp.Any] | None:
    if isinstance(raw_choice, str):
        return _TOOL_CHOICE_MAP.get(lo := raw_choice.strip().lower(), lo)
    if not isinstance(raw_choice, dict):
        return None
    if (ctype := str(raw_choice.get("type", "")).strip().lower()) in _TOOL_CHOICE_MAP:
        return _TOOL_CHOICE_MAP[ctype]
    return (
        {"type": "function", "function": {"name": str(raw_choice["name"])}}
        if ctype == "tool" and raw_choice.get("name")
        else None
    )


def _convert_anthropic_messages(
    raw_messages: list[dict[str, tp.Any]], system: str | list[dict[str, tp.Any]] | None = None
) -> list[dict[str, tp.Any]]:
    """Normalize Anthropic ``system`` + ``messages`` into engine-ready chat messages."""
    messages: list[dict[str, tp.Any]] = (
        [{"role": "system", "content": sys_text}] if (sys_text := _flatten_anthropic_text_blocks(system).strip()) else []
    )
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        role, content = str(raw.get("role", "user")), raw.get("content", "")
        if not isinstance(content, list):
            messages.append({"role": role, "content": content if isinstance(content, str) else str(content)})
            continue
        blocks = [b for b in content if isinstance(b, dict)]
        if role == "assistant":
            thinking = [v for b in blocks if b.get("type") == "thinking" and (v := str(b.get("thinking", "") or ""))]
            texts = [v for b in blocks if b.get("type") == "text" and (v := str(b.get("text", "") or ""))]
            tcs = [
                {
                    "id": str(b.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(b.get("name", "")),
                        "arguments": b["input"]
                        if isinstance(b.get("input", {}), str)
                        else json.dumps(b.get("input", {}), ensure_ascii=False),
                    },
                }
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "\n".join(texts),
                    **({"reasoning_content": "\n".join(thinking)} if thinking else {}),
                    **({"tool_calls": tcs} if tcs else {}),
                }
            )
        else:
            tool_msgs, u_texts, u_media = [], [], []
            for b in blocks:
                bt = b.get("type")
                if bt == "tool_result":
                    txt = _flatten_anthropic_text_blocks(b.get("content", ""))
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(b.get("tool_use_id", "")),
                            "content": f"[ERROR]\n{txt}" if b.get("is_error") else txt,
                        }
                    )
                elif bt == "text" and (v := str(b.get("text", "") or "")):
                    u_texts.append(v)
                    u_media.append({"type": "text", "text": v})
                elif bt == "image" and (img := _convert_anthropic_image_block(b)) is not None:
                    u_media.append(img)
            messages.extend(tool_msgs)
            if any(p.get("type") != "text" for p in u_media):
                messages.append({"role": "user", "content": u_media})
            elif u_texts or not tool_msgs:
                messages.append({"role": "user", "content": "\n".join(u_texts)})
    return messages


def _resolve_anthropic_chat_template_kwargs(
    request: AnthropicMessagesRequest | AnthropicCountTokensRequest, processor: tp.Any
) -> dict[str, tp.Any] | None:
    kwargs: dict[str, tp.Any] = dict(request.chat_template_kwargs or {})
    if isinstance(request.thinking, dict) and "enable_thinking" not in kwargs:
        if (ttype := str(request.thinking.get("type", "")).strip().lower()) in ("disabled", "enabled", "adaptive"):
            kwargs["enable_thinking"] = ttype != "disabled"
    template_src = str(getattr(processor, "chat_template", "") or "")
    if (
        isinstance(out_cfg := request.output_config, dict)
        and out_cfg.get("effort")
        and "reasoning_effort" not in kwargs
        and "reasoning_effort" in template_src
    ):
        effort = str(out_cfg["effort"]).strip().lower()
        if effort in ("high", "max") and "'xhigh'" in template_src and f"'{effort}'" not in template_src:
            effort = "xhigh"
        kwargs["reasoning_effort"] = effort
    if "preserve_thinking" not in kwargs and "preserve_thinking" in template_src:
        kwargs["preserve_thinking"] = True
    return kwargs or None


def _extract_tool_call_fields(tc: tp.Any) -> tuple[str, str, tp.Any]:
    get = tc.get if isinstance(tc, dict) else (lambda k, d=None: getattr(tc, k, d))
    tc_id, fn = str(get("id") or f"toolu_{uuid.uuid4().hex[:12]}"), get("function")
    fget = fn.get if isinstance(fn, dict) else (lambda k, d=None: getattr(fn, k, d) if fn is not None else d)
    return tc_id, str(fget("name") or ""), fget("arguments")


class AnthropicSSECodec(StreamCodec):
    """Anthropic Messages SSE state-machine codec translating engine chunks to Anthropic events."""

    def __init__(self, *args: tp.Any, msg_id: str, initial_prompt_tokens: int = 0, **kwargs: tp.Any) -> None:
        super().__init__(*args, **kwargs)
        self.msg_id, self.started_message, self.block_index = msg_id, False, 0
        self.open_block_kind = self.open_tool_stream_idx = self.finish_reason = None
        self.tool_slots: dict[int, dict[str, tp.Any]] = {}
        self.has_tool_use, self.prompt_tokens = False, max(0, int(initial_prompt_tokens))
        self.completion_tokens = self.cache_read_tokens = self.cache_written_tokens = 0

    @staticmethod
    def _sse(event: str, **body: tp.Any) -> str:
        return _format_anthropic_sse(event, {"type": event, **body})

    def _usage_dict(self, output_tokens: int) -> dict[str, int]:
        return {
            "input_tokens": self.prompt_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": self.cache_written_tokens,
            "cache_read_input_tokens": self.cache_read_tokens,
        }

    def _emit_message_start(self) -> str:
        self.started_message = True
        msg = {
            "id": self.msg_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": self._usage_dict(1),
        }
        return self._sse("message_start", message=msg)

    def _close_open_block(self) -> list[str]:
        if self.open_block_kind is None:
            return []
        idx, frames = self.block_index, []
        if self.open_block_kind == "thinking":
            frames.append(
                self._sse(
                    "content_block_delta",
                    index=idx,
                    delta={"type": "signature_delta", "signature": f"sig_{self.msg_id}_{idx}"},
                )
            )
        frames.append(self._sse("content_block_stop", index=idx))
        self.block_index, self.open_block_kind, self.open_tool_stream_idx = idx + 1, None, None
        return frames

    def _emit_text_or_thinking(self, kind: str, delta_type: str, field: str, value: str) -> list[str]:
        frames: list[str] = []
        if self.open_block_kind != kind:
            frames.extend(self._close_open_block())
            frames.append(
                self._sse("content_block_start", index=self.block_index, content_block={"type": kind, field: ""})
            )
            self.open_block_kind = kind
        frames.append(self._sse("content_block_delta", index=self.block_index, delta={"type": delta_type, field: value}))
        return frames

    def _flush_tool_slot(self, t_idx: int, slot: dict[str, tp.Any]) -> list[str]:
        frames: list[str] = []
        if not slot["started"] and slot["name"]:
            frames.extend(self._close_open_block())
            cb = {"type": "tool_use", "id": slot["id"], "name": slot["name"], "input": {}}
            frames.append(self._sse("content_block_start", index=self.block_index, content_block=cb))
            self.open_block_kind, self.open_tool_stream_idx, slot["started"] = "tool_use", t_idx, True
        if slot["started"] and self.open_tool_stream_idx == t_idx and slot["pending_args"]:
            partial = "".join(slot["pending_args"])
            slot["pending_args"].clear()
            frames.append(
                self._sse(
                    "content_block_delta",
                    index=self.block_index,
                    delta={"type": "input_json_delta", "partial_json": partial},
                )
            )
        return frames

    def _update_usage(self, chunk: ChatCompletionStreamResponse) -> None:
        if (u := getattr(chunk, "usage", None)) is None:
            return
        for dst, src in (
            ("prompt_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("cache_read_tokens", "cache_read"),
            ("cache_written_tokens", "cache_written"),
        ):
            if val := getattr(u, src, None):
                setattr(self, dst, int(val))
        self.server._observe_api_key_stream_usage(self.raw_request, self.prompt_tokens, self.completion_tokens)
        if any(choice.finish_reason is not None for choice in chunk.choices):
            self.server._record_api_key_usage(self.raw_request, self.prompt_tokens, self.completion_tokens)

    def _ingest_tool_delta(self, tcd: tp.Any) -> list[str]:
        t_idx, t_id, fn = int(getattr(tcd, "index", 0) or 0), getattr(tcd, "id", None), getattr(tcd, "function", None)
        fn_name = getattr(fn, "name", None) if fn is not None else None
        fn_args = getattr(fn, "arguments", None) if fn is not None else None
        if (slot := self.tool_slots.get(t_idx)) is None:
            slot = self.tool_slots[t_idx] = {
                "id": str(t_id or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn_name or ""),
                "started": False,
                "pending_args": [],
            }
        else:
            if t_id:
                slot["id"] = str(t_id)
            if fn_name:
                slot["name"] += str(fn_name)
        if fn_args:
            slot["pending_args"].append(str(fn_args))
        return self._flush_tool_slot(t_idx, slot)

    def on_timeout(self) -> list[str]:
        return [*([] if self.started_message else [self._emit_message_start()]), self._sse("ping")]

    async def on_item(self, payload: tp.Any) -> list[str]:
        chunk = tp.cast(ChatCompletionStreamResponse, payload)
        self._update_usage(chunk)
        frames = [self._emit_message_start()] if not self.started_message else []
        if not chunk.choices:
            return frames
        choice = chunk.choices[0]
        if choice.finish_reason is not None:
            self.finish_reason = str(choice.finish_reason)
        if (delta := choice.delta) is None:
            return frames
        if r_delta := getattr(delta, "reasoning_content", None):
            frames.extend(self._emit_text_or_thinking("thinking", "thinking_delta", "thinking", str(r_delta)))
        if c_delta := getattr(delta, "content", None):
            frames.extend(self._emit_text_or_thinking("text", "text_delta", "text", str(c_delta)))
        if tc_deltas := getattr(delta, "tool_calls", None):
            self.has_tool_use = True
            for tcd in tc_deltas:
                frames.extend(self._ingest_tool_delta(tcd))
        return frames

    async def on_finish(self) -> list[str]:
        frames = [self._emit_message_start()] if not self.started_message else []
        for t_idx in sorted(self.tool_slots):
            frames.extend(self._flush_tool_slot(t_idx, self.tool_slots[t_idx]))
        frames.extend(self._close_open_block())
        self._record_usage(self.prompt_tokens, self.completion_tokens)
        stop_reason = _map_finish_reason_to_anthropic(self.finish_reason, has_tool_use=self.has_tool_use)
        frames.append(
            self._sse(
                "message_delta",
                delta={"stop_reason": stop_reason, "stop_sequence": None},
                usage=self._usage_dict(max(1, self.completion_tokens)),
            )
        )
        frames.append(self._sse("message_stop"))
        return frames

    def on_error(self, exc: Exception, **err_ctx: tp.Any) -> str:
        del err_ctx
        if (overflow_msg := _format_anthropic_context_overflow_message(exc)) is not None:
            return self._sse("error", error={"type": "invalid_request_error", "message": overflow_msg})
        logger.exception("Error during /v1/messages streaming: %s", exc)
        return self._sse("error", error={"type": "api_error", "message": str(exc)})


class AnthropicEndpointsMixin:
    """Mixin adding official Anthropic Messages API endpoints to :class:`eSurgeApiServer`."""

    def _anthropic_endpoints(self) -> list[tp.Any]:
        from ...inference_engine_interface import EndpointConfig

        return [
            EndpointConfig(path=path, handler=handler, methods=["POST"], tags=["Anthropic"], summary=summary)
            for path, handler, summary in (
                ("/v1/messages", self.anthropic_messages, "Create a message using Anthropic Messages API v1."),
                (
                    "/v1/messages/count_tokens",
                    self.anthropic_count_tokens,
                    "Count input tokens for an Anthropic Messages payload.",
                ),
            )
        ]

    def _build_internal_chat_request(
        self,
        request: AnthropicMessagesRequest,
        messages: list[dict[str, tp.Any]],
        tools: list[ToolDefinition] | None,
        tool_choice: str | dict[str, tp.Any] | None,
        chat_template_kwargs: dict[str, tp.Any] | None,
    ) -> ChatCompletionRequest:
        chat_msgs = [
            ChatMessage.model_validate({**m, "role": str(m.get("role", "user")), "content": m.get("content", "")})
            for m in messages
        ]
        chat_req = ChatCompletionRequest(
            model=request.model,
            messages=chat_msgs,
            max_tokens=int(request.max_tokens),
            stop=request.stop_sequences,
            stream=bool(request.stream),
            tools=tools,
            tool_choice=tool_choice,
            chat_template_kwargs=chat_template_kwargs,
            **{k: v for k in ("temperature", "top_p", "top_k") if (v := getattr(request, k, None)) is not None},
        )
        if (cb := getattr(self, "_refine_chat_request_callback", None)) and (refined := cb(chat_req)) is not None:
            return refined
        return chat_req

    def _prepare_anthropic_inputs(
        self, request: AnthropicMessagesRequest | AnthropicCountTokensRequest
    ) -> tuple[tp.Any, list[dict[str, tp.Any]], list[ToolDefinition] | None, dict[str, tp.Any] | None]:
        adapter, messages = (
            self._get_adapter(request.model),
            _convert_anthropic_messages(request.messages, request.system),
        )
        if self._messages_have_multimodal_content(messages):
            self._reject_local_media_references(messages)
        return (
            adapter,
            messages,
            _convert_anthropic_tools(request.tools),
            _resolve_anthropic_chat_template_kwargs(request, adapter.processor),
        )

    async def _run_anthropic_guarded(
        self,
        raw_request: Request,
        request_id: str,
        endpoint: str,
        coro: tp.Awaitable[tp.Any],
        *,
        is_messages: bool = False,
    ) -> tp.Any:
        try:
            return await coro
        except asyncio.CancelledError:
            if is_messages:
                self._release_api_key_reservation(raw_request)
            raise
        except HTTPException as exc:
            if is_messages:
                self._release_api_key_reservation(raw_request)
            detail = str(exc.detail)
            overflow = _format_anthropic_context_overflow_message(detail) if is_messages else None
            return create_anthropic_error_response(
                400 if overflow is not None else exc.status_code, overflow or detail, request_id=request_id
            )
        except Exception as exc:
            if is_messages:
                self._release_api_key_reservation(raw_request)
                if (overflow := _format_anthropic_context_overflow_message(exc)) is not None:
                    return create_anthropic_error_response(400, overflow, request_id=request_id)
                traceback.print_exc()
            logger.exception("Error in %s: %s", endpoint, exc)
            return create_anthropic_error_response(500, str(exc), request_id=request_id)

    async def anthropic_count_tokens(self, request: AnthropicCountTokensRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/messages/count_tokens``."""
        request_id = str(uuid.uuid4())

        async def _impl() -> AnthropicCountTokensResponse:
            self._authorize_endpoint(
                raw_request,
                endpoint="/v1/messages/count_tokens",
                model=request.model,
                requested_tokens=0,
                stream=False,
                uses_tools=bool(request.tools),
                reconcile_immediately=True,
            )
            adapter, messages, tools, ctk = self._prepare_anthropic_inputs(request)
            raw_tools = [t.model_dump(exclude_none=True) for t in tools] if tools else None
            return AnthropicCountTokensResponse(
                input_tokens=self._estimate_anthropic_input_tokens(
                    adapter, adapter.esurge, request.model, messages, raw_tools, ctk
                )
            )

        return await self._run_anthropic_guarded(raw_request, request_id, "/v1/messages/count_tokens", _impl())

    def _estimate_anthropic_input_tokens(
        self,
        adapter: tp.Any,
        esurge: eSurge,
        model: str,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
        ctk: dict[str, tp.Any] | None,
    ) -> int:
        prompt_text, tokenizer = None, getattr(esurge, "tokenizer", None) or getattr(adapter, "processor", None)
        if hasattr(tokenizer, "apply_chat_template") and messages:
            try:
                prompt_text = format_chat_prompt(
                    tokenizer, messages, tools=tools, add_generation_prompt=True, chat_template_kwargs=ctk
                )
            except Exception:
                prompt_text = None
        if prompt_text is None:
            prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        try:
            return max(0, int(self._count_tokens(prompt_text, model)))
        except Exception:
            return 0

    async def anthropic_messages(self, request: AnthropicMessagesRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/messages`` (non-streaming JSON and streaming SSE)."""
        request_id, msg_id = str(uuid.uuid4()), f"msg_{uuid.uuid4().hex[:24]}"

        async def _impl() -> tp.Any:
            self._auth_generation(
                raw_request, "/v1/messages", request, tokens=int(request.max_tokens), uses_tools=bool(request.tools)
            )
            if not request.messages:
                self._get_adapter(request.model)
                raise HTTPException(400, "messages: at least one message is required")
            adapter, messages, tools, ctk = self._prepare_anthropic_inputs(request)
            esurge = adapter.esurge
            chat_req = self._build_internal_chat_request(
                request, messages, tools, _convert_anthropic_tool_choice(request.tool_choice), ctk
            )
            extracted_tools = self.extract_tools(request=chat_req)
            if request.stream:
                est_toks = self._estimate_anthropic_input_tokens(
                    adapter, esurge, request.model, messages, extracted_tools, chat_req.chat_template_kwargs
                )
                max_len = int(getattr(esurge, "max_model_len", 0) or 0)
                ctx_cfg = getattr(esurge, "context_config", None)
                auto_trunc = bool(getattr(ctx_cfg if ctx_cfg is not None else esurge, "auto_truncate_prompt", True))
                reserve = max(0, int(getattr(esurge, "reserve_tokens", 0) or 0))
                if max_len > 0 and not auto_trunc and (est_toks + reserve) >= max_len:
                    raise HTTPException(400, f"prompt is too long: {est_toks} tokens > {max_len} maximum")
                codec = AnthropicSSECodec(
                    self,
                    "/v1/messages",
                    request.model,
                    request_id,
                    raw_request,
                    msg_id=msg_id,
                    initial_prompt_tokens=est_toks,
                    log=logger,
                )
                resp = self._build_chat_stream_response(
                    esurge,
                    codec,
                    messages=messages,
                    tools=extracted_tools,
                    tool_choice=chat_req.tool_choice,
                    sampling_params=self._prepare_sampling_or_400(chat_req, esurge),
                    chat_template_kwargs=chat_req.chat_template_kwargs,
                    ping_interval_s=_SSE_PING_INTERVAL_S,
                    extra_headers={"request-id": request_id},
                )
                return self._track_api_key_stream(resp, raw_request)
            output = await self._run_non_streaming_chat(
                endpoint="/v1/messages",
                esurge=esurge,
                model=request.model,
                messages=messages,
                tools=extracted_tools,
                tool_choice=chat_req.tool_choice,
                sampling_params=lambda: self._prepare_sampling_params(chat_req, esurge),
                request_id=request_id,
                raw_request=raw_request,
                chat_template_kwargs=chat_req.chat_template_kwargs,
            )
            return self._build_anthropic_response(request, output, msg_id, raw_request)

        return await self._run_anthropic_guarded(raw_request, request_id, "/v1/messages", _impl(), is_messages=True)

    def _build_anthropic_response(
        self, request: AnthropicMessagesRequest, output: RequestOutput, msg_id: str, raw_request: Request
    ) -> AnthropicMessagesResponse:
        c_tok, p_tok = int(output.num_generated_tokens or 0), int(self._prompt_token_count_from_output(output))
        self._record_completed_usage(
            raw_request, p_tok, c_tok, tps=getattr(output, "tokens_per_second", 0.0) or 0.0, ignore_zero_tps=True
        )
        blocks: list[dict[str, tp.Any]] = []
        stop_reason = "end_turn"
        if output.outputs:
            comp = output.outputs[0]
            if reasoning := getattr(comp, "reasoning_content", None):
                blocks.append({"type": "thinking", "thinking": str(reasoning), "signature": f"sig_{msg_id}_0"})
            if tool_calls := getattr(comp, "tool_calls", None):
                if visible := self._resolved_tool_call_visible_text(comp, output):
                    blocks.append({"type": "text", "text": str(visible)})
                for tc in tool_calls:
                    tc_id, fn_name, raw_args = _extract_tool_call_fields(tc)
                    if fn_name:
                        blocks.append(
                            {"type": "tool_use", "id": tc_id, "name": fn_name, "input": _parse_json_object(raw_args)}
                        )
                stop_reason = _map_finish_reason_to_anthropic(getattr(comp, "finish_reason", None), has_tool_use=True)
            else:
                if (text := getattr(comp, "text", None) or "") or not blocks:
                    blocks.append({"type": "text", "text": str(text)})
                stop_reason = _map_finish_reason_to_anthropic(getattr(comp, "finish_reason", None), has_tool_use=False)

        cache_info = UsageInfo.cache_fields(output)
        is_map = isinstance(cache_info, dict)
        return AnthropicMessagesResponse(
            id=msg_id,
            model=request.model,
            content=blocks,
            stop_reason=stop_reason,
            stop_sequence=None,
            usage=AnthropicUsage(
                input_tokens=p_tok,
                output_tokens=c_tok,
                cache_creation_input_tokens=int(cache_info.get("cache_written") or 0) if is_map else 0,
                cache_read_input_tokens=int(cache_info.get("cache_read") or 0) if is_map else 0,
            ),
        )
