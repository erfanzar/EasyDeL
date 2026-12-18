# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mixin class providing batch and per-stream tool calling for inference servers."""

from __future__ import annotations

import dataclasses
import json
import typing as tp
from http import HTTPStatus

from eformer.loggings import get_logger
from fastapi.responses import JSONResponse

from ..openai_api_modules import ChatCompletionRequest, ChatMessage, DeltaFunctionCall, DeltaMessage, DeltaToolCall
from ..reasoning._stream_table import (
    get_instance_lock,
    get_or_create_stream_state,
    normalize_delta_message,
    pop_stream_state,
)
from . import ToolParser, ToolParserManager

logger = get_logger("ToolCallingMixin")

_MAX_TRACKED_TOOL_STREAMS = 512
_HARD_MAX_TRACKED_TOOL_STREAMS_FACTOR = 4
_STREAMS_ATTR = "_mixin_tool_streams"
_LOCK_ATTR = "_mixin_tool_streams_lock"
_EXAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "example_function",
            "description": "An example function for demonstration",
            "parameters": {
                "type": "object",
                "properties": {
                    "param1": {"type": "string", "description": "First parameter"},
                    "param2": {"type": "number", "description": "Second parameter"},
                },
                "required": ["param1"],
            },
        },
    }
]


@dataclasses.dataclass
class _ToolStreamState:
    """Per-stream bookkeeping for :meth:`ToolCallingMixin.extract_tool_calls_streaming`."""

    parser: tp.Any
    arguments: dict[int, str] = dataclasses.field(default_factory=dict)
    named: set[int] = dataclasses.field(default_factory=set)
    call_ids: dict[int, str] = dataclasses.field(default_factory=dict)
    call_types: dict[int, str] = dataclasses.field(default_factory=dict)
    emitted_content: bool = False

    @property
    def emitted(self) -> bool:
        return bool(self.emitted_content or self.arguments or self.named or self.call_ids or self.call_types)

    def record(self, tool_calls: tp.Iterable[DeltaToolCall]) -> None:
        """Fold emitted tool-call deltas into the per-stream accumulators."""
        for call in tool_calls:
            index = call.index if isinstance(call.index, int) else 0
            if call.id:
                self.call_ids[index] = call.id
            if call.type:
                self.call_types[index] = call.type
            if (fn := call.function) is not None:
                if fn.name:
                    self.named.add(index)
                if fn.arguments:
                    self.arguments[index] = self.arguments.get(index, "") + fn.arguments


def _missing_args_suffix(final_args: str, streamed: str) -> str:
    """Return the missing trailing JSON suffix needed to complete *streamed* into *final_args*."""
    if not streamed:
        return final_args
    if final_args == streamed:
        return ""
    if final_args.startswith(streamed):
        return final_args[len(streamed) :]
    try:
        final_payload = json.loads(final_args)
    except Exception:
        return ""
    try:
        if json.loads(streamed) == final_payload:
            return ""
    except Exception:
        pass
    for ensure_ascii in (False, True):
        for seps in ((", ", ": "), (",", ":")):
            cand = json.dumps(final_payload, ensure_ascii=ensure_ascii, separators=seps)
            if cand.startswith(streamed):
                return cand[len(streamed) :]
    return ""


def build_tool_parser_or_none(
    parser_class: type[ToolParser] | None, tokenizer: tp.Any, *, context: str = ""
) -> ToolParser | None:
    """Instantiate *parser_class* with *tokenizer*, returning ``None`` on failure."""
    if parser_class is None:
        return None
    try:
        return parser_class(tokenizer)
    except Exception as exc:
        logger.warning(
            "Tool parser %s is incompatible with the tokenizer%s; function calling disabled. Reason: %s",
            getattr(parser_class, "__name__", parser_class),
            f" for {context}" if context else "",
            exc,
        )
        return None


class ToolCallingMixin:
    """Mixin providing tool parser lifecycle, batch extraction, and streaming extraction."""

    tool_parsers: dict[str, ToolParser]

    def initialize_tool_parsers(
        self,
        model_processors: dict[str, tp.Any],
        tool_parser_name: str | dict[str, str | None],
        enable_function_calling: bool,
    ) -> dict[str, ToolParser]:
        """Initialize tool parsers for all registered models."""
        tool_parsers: dict[str, ToolParser] = {}
        if not enable_function_calling:
            return tool_parsers
        for model_name, processor in model_processors.items():
            parser_name = tool_parser_name.get(model_name) if isinstance(tool_parser_name, dict) else tool_parser_name
            if not isinstance(parser_name, str) or not parser_name.strip():
                logger.warning(f"No tool parser resolved for model {model_name}, function calling disabled")
                continue
            try:
                parser = build_tool_parser_or_none(
                    ToolParserManager.get_tool_parser(parser_name), processor, context=f"model {model_name}"
                )
            except KeyError:
                logger.warning(f"Tool parser '{parser_name}' not found, function calling disabled for {model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize tool parser for {model_name}: {e}")
            else:
                if parser is not None:
                    tool_parsers[model_name] = parser
                    logger.info(f"Initialized {parser_name} tool parser for model {model_name}")
        return tool_parsers

    def extract_tool_calls_batch(
        self, response_text: str, request: ChatCompletionRequest, model_name: str
    ) -> tuple[ChatMessage, str]:
        """Extract tool calls from a complete response, returning ``(ChatMessage, finish_reason)``."""
        if not hasattr(self, "tool_parsers") or model_name not in self.tool_parsers:
            return ChatMessage(role="assistant", content=response_text), "stop"
        extracted = self.tool_parsers[model_name].extract_tool_calls(response_text, request)
        if extracted.tools_called and extracted.tool_calls:
            return ChatMessage(
                role="assistant", content=extracted.content, tool_calls=extracted.tool_calls
            ), "tool_calls"
        return ChatMessage(
            role="assistant", content=extracted.content if extracted.content is not None else response_text
        ), "stop"

    def extract_tool_calls_streaming(
        self,
        model_name: str,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: list[int] | None = None,
        current_token_ids: list[int] | None = None,
        delta_token_ids: list[int] | None = None,
        request: ChatCompletionRequest | None = None,
        finished: bool = False,
        stream_id: str | None = None,
    ) -> DeltaMessage | None:
        """Extract tool calls from streaming chunks with per-stream parser isolation."""
        if not hasattr(self, "tool_parsers") or model_name not in self.tool_parsers:
            return None
        stream_key = stream_id if stream_id is not None else (id(request) if request is not None else None)
        state = get_or_create_stream_state(
            self,
            streams_attr=_STREAMS_ATTR,
            lock_attr=_LOCK_ATTR,
            key=(model_name, stream_key),
            restart=not previous_text,
            factory=lambda: self._new_stream_parser(self.tool_parsers[model_name]),
            soft_cap=_MAX_TRACKED_TOOL_STREAMS,
            hard_factor=_HARD_MAX_TRACKED_TOOL_STREAMS_FACTOR,
            state_cls=_ToolStreamState,
            allow_none_parser=True,
            on_soft_overflow=lambda cap: logger.warn_once(
                f"More than {cap} tool streams have emitted output and are still open; keeping them until they finish."
            ),
            on_hard_overflow=lambda cap: logger.warn_once(
                f"More than {cap} tool streams are open; dropping the least recently used. "
                "Call abort_tool_stream() for streams that end without a finished=True call."
            ),
        )
        tool_parser = state.parser
        if tool_parser is None:
            normalized = DeltaMessage(content=delta_text) if delta_text else None
            if normalized is not None and normalized.content:
                with get_instance_lock(self, _LOCK_ATTR):
                    state.emitted_content = True
            if finished:
                pop_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=(model_name, stream_key))
            return normalized

        try:
            delta = tool_parser.extract_tool_calls_streaming(
                previous_text=previous_text,
                current_text=current_text,
                delta_text=delta_text,
                previous_token_ids=previous_token_ids or [],
                current_token_ids=current_token_ids or [],
                delta_token_ids=delta_token_ids or [],
                request=request,
            )
        except Exception:
            logger.debug("Tool parser streaming failed for %s; falling back to raw delta.", model_name, exc_info=True)
            normalized = DeltaMessage(content=delta_text)
        else:
            normalized = normalize_delta_message(delta, delta_text)

        if normalized is not None:
            with get_instance_lock(self, _LOCK_ATTR):
                if normalized.tool_calls:
                    state.record(normalized.tool_calls)
                if normalized.content:
                    state.emitted_content = True

        if not finished:
            return normalized

        flushed = ""
        if callable(flush := getattr(tool_parser, "flush_streaming_content", None)):
            try:
                flushed = flush() or ""
            except Exception:
                logger.debug("Tool parser content flush failed for model %s.", model_name, exc_info=True)
        if flushed:
            normalized = (
                DeltaMessage(content=flushed)
                if normalized is None
                else normalized.model_copy(update={"content": (normalized.content or "") + flushed})
            )
        pop_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=(model_name, stream_key))
        if request is None or not (
            catch_up := self._build_final_tool_catch_up(tool_parser, current_text, request, state)
        ):
            return normalized
        base_calls = list(normalized.tool_calls) if normalized is not None and normalized.tool_calls else []
        if normalized is None:
            return DeltaMessage(tool_calls=base_calls + catch_up)
        normalized.tool_calls = base_calls + catch_up
        return normalized

    def abort_tool_stream(
        self, model_name: str, stream_id: tp.Hashable | None = None, request: ChatCompletionRequest | None = None
    ) -> None:
        """Drop a stream's isolated state without invoking ``finished=True``."""
        key = (model_name, stream_id if stream_id is not None else (id(request) if request is not None else None))
        pop_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=key)

    @staticmethod
    def _new_stream_parser(registered: tp.Any) -> tp.Any:
        """Build an isolated parser for one stream; refuse shared fallback for real ``ToolParser``s."""
        tokenizer = getattr(registered, "model_tokenizer", None)
        if isinstance(registered, ToolParser):
            fresh = build_tool_parser_or_none(type(registered), tokenizer, context="a new tool stream")
            if fresh is None:
                logger.warning(
                    "Refusing shared %s fallback for streaming (tokenizer=%s).",
                    type(registered).__name__,
                    "None" if tokenizer is None else type(tokenizer).__name__,
                )
            return fresh
        if tokenizer is None:
            return registered
        fresh = build_tool_parser_or_none(type(registered), tokenizer, context="a new tool stream")
        return fresh if fresh is not None else registered

    @staticmethod
    def _build_final_tool_catch_up(
        tool_parser: ToolParser, current_text: str, request: ChatCompletionRequest, state: _ToolStreamState
    ) -> list[DeltaToolCall]:
        """Synthesize final tool-call deltas for withheld trailing JSON closers."""
        try:
            extracted = tool_parser.extract_tool_calls(current_text, request)
        except Exception:
            logger.debug("Final tool batch extraction failed; skipping tool stream catch-up.", exc_info=True)
            return []
        if not (extracted.tools_called and extracted.tool_calls):
            return []

        synthesized: list[DeltaToolCall] = []
        for index, tool_call in enumerate(extracted.tool_calls):
            missing = _missing_args_suffix(tool_call.function.arguments or "", state.arguments.get(index, ""))
            include_name = index not in state.named and bool(tool_call.function.name)
            if not include_name and not missing:
                continue
            synthesized.append(
                DeltaToolCall(
                    index=index,
                    id=(state.call_ids.get(index) or tool_call.id)
                    if (include_name and index not in state.call_ids)
                    else None,
                    type=(state.call_types.get(index) or tool_call.type)
                    if (include_name and index not in state.call_types)
                    else None,
                    function=DeltaFunctionCall(
                        name=tool_call.function.name if include_name else None, arguments=missing or None
                    ),
                )
            )
        return synthesized

    def get_tool_parser_for_model(self, model_name: str) -> ToolParser | None:
        """Return the initialized :class:`ToolParser` for *model_name*, or ``None``."""
        return self.tool_parsers.get(model_name) if hasattr(self, "tool_parsers") else None

    def create_tools_response(self, model_names: list[str]) -> dict[str, tp.Any]:
        """Create a standardized tools listing payload for API endpoints."""
        formats = list(ToolParserManager.tool_parsers.keys())
        return {
            "models": {
                name: {
                    "tools": _EXAMPLE_TOOLS,
                    "tool_parser": getattr(self, "tool_parser_name", None)
                    if (hasattr(self, "tool_parsers") and name in self.tool_parsers)
                    else None,
                    "formats_supported": formats,
                    "parallel_calls": True,
                }
                for name in model_names
            },
            "default_format": "openai",
        }

    def create_tool_execution_placeholder(self) -> JSONResponse:
        """Return an HTTP 501 placeholder response for tool execution endpoints."""
        return JSONResponse(
            content={
                "error": {
                    "message": "Tool execution endpoint is a placeholder. Implement based on your needs.",
                    "type": HTTPStatus.NOT_IMPLEMENTED.name,
                }
            },
            status_code=HTTPStatus.NOT_IMPLEMENTED.value,
        )
