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
from collections.abc import Iterator

from eformer.loggings import get_logger
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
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
from ._streaming import StreamCodec, StreamingEndpointDriver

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
_OVERFLOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"prompt_len\s*=\s*(\d+).*?max_model_len\s*=\s*(\d+)", flags=re.IGNORECASE | re.DOTALL),
    re.compile(r"prompt too long:\s*length\s*=\s*(\d+).*?model_max\s*=\s*(\d+)", flags=re.IGNORECASE | re.DOTALL),
    re.compile(
        r"(\d+)\s*tokens.*?(?:does not fit|exceeds)\s*max_model_len\s*=\s*(\d+)", flags=re.IGNORECASE | re.DOTALL
    ),
)
_OVERFLOW_ANTHROPIC_RE = re.compile(r"prompt is too long:\s*\d+\s*tokens\s*>\s*\d+\s*maximum", flags=re.IGNORECASE)
_OVERFLOW_MAX_MODEL_LEN_ONLY_RE = re.compile(
    r"(?:does not fit|exceeds)\s*max_model_len\s*=\s*(\d+)", flags=re.IGNORECASE
)


class _AnthropicRequestBase(BaseModel):
    """Shared input fields for Anthropic Messages and token-counting requests."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="Target served model identifier.")
    messages: list[dict[str, tp.Any]] = Field(..., description="Ordered conversation messages.")
    system: str | list[dict[str, tp.Any]] | None = None
    tools: list[dict[str, tp.Any]] | None = None
    tool_choice: dict[str, tp.Any] | str | None = None
    thinking: dict[str, tp.Any] | None = None
    output_config: dict[str, tp.Any] | None = None
    chat_template_kwargs: dict[str, tp.Any] | None = None


class AnthropicMessagesRequest(_AnthropicRequestBase):
    """Official Anthropic Messages API ``POST /v1/messages`` request schema."""

    max_tokens: int = Field(..., ge=1, description="Maximum number of output tokens to generate.")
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
    status_code: int,
    message: str,
    *,
    error_type: str | None = None,
    request_id: str | None = None,
) -> JSONResponse:
    """Create a JSON response matching the official Anthropic error envelope."""
    resolved_type = error_type or _STATUS_TO_ANTHROPIC_ERROR_TYPE.get(int(status_code), "api_error")
    return JSONResponse(
        status_code=int(status_code),
        content={"type": "error", "error": {"type": resolved_type, "message": str(message)}},
        headers={"request-id": request_id} if request_id else None,
    )


def _format_anthropic_context_overflow_message(exc_or_msg: Exception | str) -> str | None:
    """Translate eSurge context-overflow errors into Anthropic's auto-compaction trigger text."""
    prompt_tokens_attr = getattr(exc_or_msg, "prompt_tokens", None)
    max_context_attr = getattr(exc_or_msg, "max_context_tokens", None)
    if isinstance(prompt_tokens_attr, int) and isinstance(max_context_attr, int):
        return f"prompt is too long: {prompt_tokens_attr} tokens > {max_context_attr} maximum"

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
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return str(value)
    parts: list[str] = []
    for item in value:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            itype = item.get("type")
            if itype == "text":
                parts.append(str(item.get("text", "")))
            elif itype == "thinking":
                parts.append(str(item.get("thinking", "")))
            elif "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(part for part in parts if part)


def _convert_anthropic_image_block(block: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    src_type = source.get("type")
    if src_type == "base64":
        media_type = str(source.get("media_type") or "image/png")
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{source.get('data') or ''}"}}
    if src_type == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": str(source["url"])}}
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
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _convert_anthropic_tools(raw_tools: list[dict[str, tp.Any]] | None) -> list[ToolDefinition] | None:
    if not raw_tools:
        return None
    converted: list[ToolDefinition] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            continue
        if isinstance(fn := raw.get("function"), dict):
            name, desc, params = fn.get("name"), fn.get("description"), fn.get("parameters")
        else:
            name, desc, params = raw.get("name"), raw.get("description"), raw.get("input_schema")
        if not name:
            continue
        converted.append(
            ToolDefinition(
                type="function",
                function=FunctionDefinition(
                    name=str(name),
                    description=desc,
                    parameters=params if isinstance(params, dict) else {"type": "object", "properties": {}},
                ),
            )
        )
    return converted or None


def _convert_anthropic_tool_choice(raw_choice: dict[str, tp.Any] | str | None) -> str | dict[str, tp.Any] | None:
    if raw_choice is None:
        return None
    if isinstance(raw_choice, str):
        lowered = raw_choice.strip().lower()
        return "required" if lowered == "any" else lowered
    if not isinstance(raw_choice, dict):
        return None
    ctype = str(raw_choice.get("type", "")).strip().lower()
    if ctype in ("auto", "none"):
        return ctype
    if ctype == "any":
        return "required"
    if ctype == "tool" and raw_choice.get("name"):
        return {"type": "function", "function": {"name": str(raw_choice["name"])}}
    return None


def _convert_anthropic_messages(
    raw_messages: list[dict[str, tp.Any]], system: str | list[dict[str, tp.Any]] | None = None
) -> list[dict[str, tp.Any]]:
    """Normalize Anthropic ``system`` + ``messages`` into engine-ready chat messages."""
    messages: list[dict[str, tp.Any]] = []
    if sys_text := _flatten_anthropic_text_blocks(system).strip():
        messages.append({"role": "system", "content": sys_text})
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        role, content = str(raw.get("role", "user")), raw.get("content", "")
        if not isinstance(content, list):
            messages.append({"role": role, "content": content if isinstance(content, str) else str(content)})
            continue
        if role == "assistant":
            thinking, texts, tcs = [], [], []
            for b in content:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "thinking" and (v := str(b.get("thinking", "") or "")):
                    thinking.append(v)
                elif bt == "text" and (v := str(b.get("text", "") or "")):
                    texts.append(v)
                elif bt == "tool_use":
                    raw_in = b.get("input", {})
                    args = raw_in if isinstance(raw_in, str) else json.dumps(raw_in, ensure_ascii=False)
                    tcs.append(
                        {
                            "id": str(b.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {"name": str(b.get("name", "")), "arguments": args},
                        }
                    )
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
            for b in content:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "tool_result":
                    txt = _flatten_anthropic_text_blocks(b.get("content", ""))
                    txt = f"[ERROR]\n{txt}" if b.get("is_error") else txt
                    tool_msgs.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id", "")), "content": txt})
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
        ttype = str(request.thinking.get("type", "")).strip().lower()
        if ttype == "disabled":
            kwargs["enable_thinking"] = False
        elif ttype in ("enabled", "adaptive"):
            kwargs["enable_thinking"] = True

    template_src = str(getattr(processor, "chat_template", "") or "")
    out_cfg = request.output_config
    if (
        isinstance(out_cfg, dict)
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
    fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
    tc_id = str((tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)) or f"toolu_{uuid.uuid4().hex[:12]}")
    if isinstance(fn, dict):
        return tc_id, str(fn.get("name") or ""), fn.get("arguments")
    return (
        tc_id,
        str(getattr(fn, "name", "") or "") if fn is not None else "",
        getattr(fn, "arguments", None) if fn is not None else None,
    )


class AnthropicSSECodec(StreamCodec):
    """Anthropic Messages SSE state-machine codec translating engine chunks to Anthropic events."""

    def __init__(self, *args: tp.Any, msg_id: str, initial_prompt_tokens: int = 0, **kwargs: tp.Any) -> None:
        super().__init__(*args, **kwargs)
        self.msg_id, self.started_message, self.block_index = msg_id, False, 0
        self.open_block_kind = self.open_tool_stream_idx = self.finish_reason = None
        self.tool_slots: dict[int, dict[str, tp.Any]] = {}
        self.has_tool_use = False
        self.prompt_tokens = max(0, int(initial_prompt_tokens))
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
        return self._sse(
            "message_start",
            message={
                "id": self.msg_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": self._usage_dict(1),
            },
        )

    def _close_open_block(self) -> list[str]:
        if self.open_block_kind is None:
            return []
        frames: list[str] = []
        if self.open_block_kind == "thinking":
            sig = {"type": "signature_delta", "signature": f"sig_{self.msg_id}_{self.block_index}"}
            frames.append(self._sse("content_block_delta", index=self.block_index, delta=sig))
        frames.append(self._sse("content_block_stop", index=self.block_index))
        self.block_index += 1
        self.open_block_kind = self.open_tool_stream_idx = None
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

    def on_timeout(self) -> list[str]:
        return [*([] if self.started_message else [self._emit_message_start()]), self._sse("ping")]

    async def on_item(self, payload: tp.Any) -> list[str]:
        chunk = tp.cast(ChatCompletionStreamResponse, payload)
        frames: list[str] = []
        if (u := getattr(chunk, "usage", None)) is not None:
            self.prompt_tokens = int(u.prompt_tokens) if u.prompt_tokens else self.prompt_tokens
            self.completion_tokens = int(u.completion_tokens) if u.completion_tokens else self.completion_tokens
            self.cache_read_tokens = int(u.cache_read) if getattr(u, "cache_read", None) else self.cache_read_tokens
            self.cache_written_tokens = (
                int(u.cache_written) if getattr(u, "cache_written", None) else self.cache_written_tokens
            )
            self.server._observe_api_key_stream_usage(self.raw_request, self.prompt_tokens, self.completion_tokens)
            if any(choice.finish_reason is not None for choice in chunk.choices):
                self.server._record_api_key_usage(self.raw_request, self.prompt_tokens, self.completion_tokens)

        if not self.started_message:
            frames.append(self._emit_message_start())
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
                t_idx, t_id, fn = (
                    int(getattr(tcd, "index", 0) or 0),
                    getattr(tcd, "id", None),
                    getattr(tcd, "function", None),
                )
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
                frames.extend(self._flush_tool_slot(t_idx, slot))
        return frames

    async def on_finish(self) -> list[str]:
        frames = [self._emit_message_start()] if not self.started_message else []
        for t_idx in sorted(self.tool_slots):
            frames.extend(self._flush_tool_slot(t_idx, self.tool_slots[t_idx]))
        frames.extend(self._close_open_block())
        self.server.metrics.total_tokens_generated += self.completion_tokens
        self.server._record_api_key_usage(self.raw_request, self.prompt_tokens, self.completion_tokens)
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

    def on_error(
        self, exc: Exception, *, queue_kind: str | None, disconnected: bool, stream_error: Exception | None
    ) -> str:
        del queue_kind, disconnected, stream_error
        if (overflow_msg := _format_anthropic_context_overflow_message(exc)) is not None:
            return self._sse("error", error={"type": "invalid_request_error", "message": overflow_msg})
        logger.exception("Error during /v1/messages streaming: %s", exc)
        return self._sse("error", error={"type": "api_error", "message": str(exc)})


class AnthropicEndpointsMixin:
    """Mixin adding official Anthropic Messages API endpoints to :class:`eSurgeApiServer`."""

    def _anthropic_endpoints(self) -> list[tp.Any]:
        from ...inference_engine_interface import EndpointConfig

        return [
            EndpointConfig(
                path="/v1/messages",
                handler=self.anthropic_messages,
                methods=["POST"],
                tags=["Anthropic"],
                summary="Create a message using Anthropic Messages API v1.",
            ),
            EndpointConfig(
                path="/v1/messages/count_tokens",
                handler=self.anthropic_count_tokens,
                methods=["POST"],
                tags=["Anthropic"],
                summary="Count input tokens for an Anthropic Messages payload.",
            ),
        ]

    def _build_internal_chat_request(
        self,
        request: AnthropicMessagesRequest,
        messages: list[dict[str, tp.Any]],
        tools: list[ToolDefinition] | None,
        tool_choice: str | dict[str, tp.Any] | None,
        chat_template_kwargs: dict[str, tp.Any] | None,
    ) -> ChatCompletionRequest:
        chat_messages = [
            ChatMessage(
                role=str(m.get("role", "user")),
                content=m.get("content", ""),
                tool_call_id=m.get("tool_call_id"),
                tool_calls=m.get("tool_calls"),
                reasoning_content=m.get("reasoning_content"),
            )
            for m in messages
        ]
        chat_req = ChatCompletionRequest(
            model=request.model,
            messages=chat_messages,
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
        adapter = self._get_adapter(request.model)
        messages = _convert_anthropic_messages(request.messages, request.system)
        if self._messages_have_multimodal_content(messages):
            self._reject_local_media_references(messages)
        return (
            adapter,
            messages,
            _convert_anthropic_tools(request.tools),
            _resolve_anthropic_chat_template_kwargs(request, adapter.processor),
        )

    async def anthropic_count_tokens(self, request: AnthropicCountTokensRequest, raw_request: Request) -> tp.Any:
        """Handle ``POST /v1/messages/count_tokens``."""
        request_id = str(uuid.uuid4())
        try:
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
            n_toks = self._estimate_anthropic_input_tokens(
                adapter, adapter.esurge, request.model, messages, raw_tools, ctk
            )
            return AnthropicCountTokensResponse(input_tokens=n_toks)
        except HTTPException as exc:
            return create_anthropic_error_response(exc.status_code, str(exc.detail), request_id=request_id)
        except Exception as exc:
            logger.exception("Error in /v1/messages/count_tokens: %s", exc)
            return create_anthropic_error_response(500, str(exc), request_id=request_id)

    def _estimate_anthropic_input_tokens(
        self,
        adapter: tp.Any,
        esurge: eSurge,
        model: str,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
        chat_template_kwargs: dict[str, tp.Any] | None,
    ) -> int:
        prompt_text: str | None = None
        tokenizer = getattr(esurge, "tokenizer", None) or getattr(adapter, "processor", None)
        if hasattr(tokenizer, "apply_chat_template") and messages:
            try:
                prompt_text = format_chat_prompt(
                    tokenizer,
                    messages,
                    tools=tools,
                    add_generation_prompt=True,
                    chat_template_kwargs=chat_template_kwargs,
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
        try:
            self._authorize_endpoint(
                raw_request,
                endpoint="/v1/messages",
                model=request.model,
                requested_tokens=int(request.max_tokens),
                stream=bool(request.stream),
                uses_tools=bool(request.tools),
                reconcile_immediately=False,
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
                resp = await self._handle_anthropic_streaming(
                    request=request,
                    chat_req=chat_req,
                    esurge=esurge,
                    messages=messages,
                    tools=extracted_tools,
                    request_id=request_id,
                    msg_id=msg_id,
                    raw_request=raw_request,
                    initial_prompt_tokens=est_toks,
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
        except asyncio.CancelledError:
            self._release_api_key_reservation(raw_request)
            raise
        except HTTPException as exc:
            self._release_api_key_reservation(raw_request)
            detail = str(exc.detail)
            overflow = _format_anthropic_context_overflow_message(detail)
            return create_anthropic_error_response(
                400 if overflow is not None else exc.status_code, overflow or detail, request_id=request_id
            )
        except Exception as exc:
            self._release_api_key_reservation(raw_request)
            if (overflow := _format_anthropic_context_overflow_message(exc)) is not None:
                return create_anthropic_error_response(400, overflow, request_id=request_id)
            traceback.print_exc()
            logger.exception("Error in /v1/messages: %s", exc)
            return create_anthropic_error_response(500, str(exc), request_id=request_id)

    def _build_anthropic_response(
        self, request: AnthropicMessagesRequest, output: RequestOutput, msg_id: str, raw_request: Request
    ) -> AnthropicMessagesResponse:
        completion_tokens = int(output.num_generated_tokens or 0)
        prompt_tokens = int(self._prompt_token_count_from_output(output))
        self.metrics.total_tokens_generated += completion_tokens
        self._update_tps_metric(getattr(output, "tokens_per_second", 0.0) or 0.0, ignore_zero=True)
        self._record_api_key_usage(raw_request, prompt_tokens, completion_tokens)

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
                text = getattr(comp, "text", None) or ""
                if text or not blocks:
                    blocks.append({"type": "text", "text": str(text)})
                stop_reason = _map_finish_reason_to_anthropic(getattr(comp, "finish_reason", None), has_tool_use=False)

        cache_info = UsageInfo.cache_fields(output)
        return AnthropicMessagesResponse(
            id=msg_id,
            model=request.model,
            content=blocks,
            stop_reason=stop_reason,
            stop_sequence=None,
            usage=AnthropicUsage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cache_creation_input_tokens=int(cache_info.get("cache_written") or 0)
                if isinstance(cache_info, dict)
                else 0,
                cache_read_input_tokens=int(cache_info.get("cache_read") or 0) if isinstance(cache_info, dict) else 0,
            ),
        )

    async def _handle_anthropic_streaming(
        self,
        *,
        request: AnthropicMessagesRequest,
        chat_req: ChatCompletionRequest,
        esurge: eSurge,
        messages: list[dict[str, tp.Any]],
        tools: list[dict[str, tp.Any]] | None,
        request_id: str,
        msg_id: str,
        raw_request: Request,
        initial_prompt_tokens: int = 0,
    ) -> StreamingResponse:
        try:
            sampling_params = self._prepare_sampling_params(chat_req, esurge)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        codec = AnthropicSSECodec(
            self,
            "/v1/messages",
            request.model,
            request_id,
            raw_request,
            msg_id=msg_id,
            initial_prompt_tokens=initial_prompt_tokens,
            log=logger,
        )
        return StreamingEndpointDriver(
            esurge,
            codec,
            stream_fn=lambda: tp.cast(
                Iterator[ChatCompletionStreamResponse],
                esurge.iter_chat_completion_stream(
                    model=request.model,
                    messages=messages,
                    tools=tools,
                    tool_choice=chat_req.tool_choice,
                    sampling_params=sampling_params,
                    request_id=request_id,
                    chat_template_kwargs=chat_req.chat_template_kwargs,
                    **self._stream_usage_callback_kwargs(esurge.iter_chat_completion_stream, raw_request),
                ),
            ),
            ping_interval_s=_SSE_PING_INTERVAL_S,
            extra_headers={"request-id": request_id},
        ).build_response()
