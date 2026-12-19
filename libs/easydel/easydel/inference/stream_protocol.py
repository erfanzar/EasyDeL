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

"""Streaming protocol helpers for OpenAI Chat Completions and Responses API SSE output."""

from __future__ import annotations

import contextlib
import json
import time
import typing as tp
import uuid
from typing import Protocol

from . import typed_models as tm
from .openai_api_modules import (
    ChatCompletionStreamResponse,
    ChatCompletionStreamResponseChoice,
    ChatMessage,
    DeltaMessage,
    DeltaToolCall,
    ToolCall,
    UsageInfo,
)
from .typed_models import StreamEventFrame

_TModel = tp.TypeVar("_TModel", ToolCall, DeltaToolCall)


class CompletionOutputLike(Protocol):
    """Duck-typed protocol for a single completion sample from the engine."""

    finish_reason: str | None
    tool_calls: list[ToolCall] | None
    reasoning_content: str | None


class RequestOutputLike(Protocol):
    """Duck-typed protocol for an engine output snapshot."""

    prompt_token_ids: list[list[int]] | list[int]
    outputs: list[CompletionOutputLike]
    num_generated_tokens: int
    tokens_per_second: float
    processing_time: float
    first_token_time: float | None
    delta_text: str
    delta_reasoning_content: str | None
    delta_tool_calls: list[tp.Any] | None
    reasoning_content: str | None
    accumulated_text: str
    tool_calls: list[ToolCall] | None


def _longest_suffix_prefix_overlap(previous_text: str, current_text: str) -> int:
    max_overlap = min(len(previous_text), len(current_text))
    if max_overlap == 0:
        return 0
    pattern, pi, k = current_text[:max_overlap], [0] * max_overlap, 0
    for i in range(1, max_overlap):
        ch = pattern[i]
        while k > 0 and pattern[k] != ch:
            k = pi[k - 1]
        if pattern[k] == ch:
            k += 1
        pi[i] = k
    k = 0
    for ch in previous_text[len(previous_text) - max_overlap :]:
        while k > 0 and pattern[k] != ch:
            k = pi[k - 1]
        if pattern[k] == ch:
            k += 1
    return k


def compute_stream_delta_text(current_text: str, previous_text: str, fallback_delta: str) -> str:
    """Compute a safe streaming text delta from two accumulated snapshots."""
    current_text, previous_text, fallback_delta = current_text or "", previous_text or "", fallback_delta or ""
    if current_text.startswith(previous_text):
        return current_text[len(previous_text) :]
    if (current_text and previous_text.startswith(current_text)) or (
        not current_text and previous_text and not fallback_delta
    ):
        return ""
    if (overlap := _longest_suffix_prefix_overlap(previous_text, current_text)) > 0:
        return current_text[overlap:]
    if len(current_text) <= len(previous_text):
        return fallback_delta if (fallback_delta and not previous_text.endswith(fallback_delta)) else ""
    if fallback_delta and (not previous_text or not previous_text.endswith(fallback_delta)):
        return fallback_delta
    return current_text if not previous_text else ""


def prompt_token_count_from_output(output: RequestOutputLike) -> int:
    """Return total prompt token count across flat or segmented prompt IDs."""
    prompt_ids = output.prompt_token_ids
    if not prompt_ids:
        return 0
    if isinstance(prompt_ids[0], list):
        return sum(len(seg) for seg in tp.cast(list[list[int]], prompt_ids))
    return len(tp.cast(list[int], prompt_ids))


def _normalize_model_list(items: tp.Any, model_cls: type[_TModel]) -> list[_TModel] | None:
    if not items or not isinstance(items, list):
        return None
    normalized: list[_TModel] = []
    for item in items:
        if isinstance(item, model_cls):
            normalized.append(item)
        else:
            with contextlib.suppress(Exception):
                normalized.append(model_cls.model_validate(item))
    return normalized or None


def normalize_tool_calls(tool_calls: tp.Any) -> list[ToolCall] | None:
    """Validate and coerce heterogeneous tool-call entries into ``ToolCall`` instances."""
    return _normalize_model_list(tool_calls, ToolCall)


def normalize_delta_tool_calls(tool_calls: tp.Any) -> list[DeltaToolCall] | None:
    """Validate and coerce heterogeneous streaming tool-call entries into ``DeltaToolCall`` instances."""
    return _normalize_model_list(tool_calls, DeltaToolCall)


def jsonify_tool_calls(tool_calls: tp.Any) -> list[tp.Any] | None:
    """Normalize tool calls and serialize each to a compact JSON-safe dict."""
    normalized = normalize_tool_calls(tool_calls)
    return [c.model_dump(exclude_unset=True, exclude_none=True) for c in normalized] if normalized is not None else None


def coerce_stream_delta_message(
    delta_message: tp.Any, *, fallback_text: str = "", default_role: str | None = None
) -> DeltaMessage | None:
    """Coerce an engine/parser streaming delta into a normalized ``DeltaMessage``."""
    if delta_message is None:
        return None
    if isinstance(delta_message, DeltaMessage):
        normalized: DeltaMessage | None = delta_message
    elif isinstance(delta_message, str):
        normalized = DeltaMessage(content=delta_message)
    else:
        try:
            normalized = DeltaMessage.model_validate(delta_message)
        except Exception:
            normalized = None
    if normalized is None:
        return DeltaMessage(content=fallback_text) if fallback_text else None
    if default_role and not normalized.role:
        normalized.role = default_role
    if normalized.content is not None and not isinstance(normalized.content, (str, list)):
        normalized.content = str(normalized.content)
    if isinstance(normalized.content, list):
        normalized.content = [part for part in normalized.content if isinstance(part, dict)] or None
    normalized.tool_calls = normalize_delta_tool_calls(normalized.tool_calls)
    return normalized


def stream_delta_has_payload(delta_message: DeltaMessage) -> bool:
    """Return ``True`` when a delta carries visible content, reasoning, or tool calls."""
    return bool(
        delta_message.tool_calls
        or delta_message.function_call
        or delta_message.reasoning_content
        or delta_message.content
    )


def build_responses_reasoning_item(reasoning_text: str) -> tm.ResponseReasoningItem:
    """Create a ``ResponseReasoningItem`` wrapping ``reasoning_text``."""
    return tm.ResponseReasoningItem(summary=[tm.ResponseSummaryText(text=reasoning_text)])


def build_responses_function_call_items(tool_calls: list[tp.Any] | None) -> list[tm.ResponseFunctionCallItem]:
    """Convert raw or normalized tool calls into completed ``ResponseFunctionCallItem`` instances."""
    return [
        tm.ResponseFunctionCallItem(
            call_id=c.id, name=c.function.name, arguments=c.function.arguments, status="completed"
        )
        for c in (normalize_tool_calls(tool_calls) or ())
        if c.function.name.strip()
    ]


def build_responses_message_item(output_text: str) -> tm.ResponseMessageItem:
    """Create a completed ``ResponseMessageItem`` containing ``output_text``."""
    return tm.ResponseMessageItem(content=[tm.ResponseOutputTextPart(text=output_text)], status="completed")


def should_emit_responses_message_item(output_text: str, tool_calls: list[tp.Any] | None = None) -> bool:
    """Return whether a message output item should be emitted alongside any tool calls."""
    return bool(output_text) or not tool_calls


def build_responses_output_items(
    *,
    output_text: str,
    tool_calls: list[tp.Any] | None = None,
    reasoning_text: str | None = None,
    include_reasoning_summary: bool = False,
) -> list[tm.ResponsesOutputItem]:
    """Assemble ordered output items (reasoning, function calls, message) for a ``ResponsesResponse``."""
    items: list[tm.ResponsesOutputItem] = []
    if include_reasoning_summary and isinstance(reasoning_text, str) and reasoning_text.strip():
        items.append(build_responses_reasoning_item(reasoning_text))
    items.extend(build_responses_function_call_items(tool_calls))
    if should_emit_responses_message_item(output_text, tool_calls):
        items.append(build_responses_message_item(output_text))
    return items


def responses_assistant_message_from_output_items(output_items: list[tm.ResponsesOutputItem]) -> ChatMessage:
    """Convert Responses API output items back into an assistant ``ChatMessage``."""
    return tm.assistant_message_from_output_items(output_items)


def build_responses_object(
    *,
    response_id: str,
    model: str,
    output_text: str,
    prompt_tokens: int,
    completion_tokens: int,
    tool_calls: list[tp.Any] | None = None,
    reasoning_text: str | None = None,
    include_reasoning_summary: bool = False,
    output_items: list[tm.ResponsesOutputItem] | None = None,
    created_at: int | None = None,
) -> tm.ResponsesResponse:
    """Build a completed non-streaming ``ResponsesResponse`` payload."""
    if output_items is None:
        output_items = build_responses_output_items(
            output_text=output_text,
            tool_calls=tool_calls,
            reasoning_text=reasoning_text,
            include_reasoning_summary=include_reasoning_summary,
        )
    p_tok, c_tok = int(prompt_tokens), int(completion_tokens)
    return tm.ResponsesResponse(
        id=response_id,
        object="response",
        created_at=int(created_at if created_at is not None else time.time()),
        model=model,
        status="completed",
        output=output_items,
        usage=tm.ResponsesUsage(input_tokens=p_tok, output_tokens=c_tok, total_tokens=p_tok + c_tok),
        text=tm.ResponsesTextConfig(),
    )


class _OutputStreamTracker:
    __slots__ = ("last_output", "prompt_tokens")

    def __init__(self) -> None:
        self.last_output: RequestOutputLike | None = None
        self.prompt_tokens = 0

    @contextlib.contextmanager
    def closing(self, outputs: tp.Iterator[RequestOutputLike]) -> tp.Iterator[None]:
        try:
            yield
        finally:
            if callable(close_fn := getattr(outputs, "close", None)):
                close_fn()

    def iter(
        self, outputs: tp.Iterator[RequestOutputLike], usage_callback: tp.Callable[[int, int], None] | None
    ) -> tp.Iterator[RequestOutputLike]:
        for output in outputs:
            prompt_count = prompt_token_count_from_output(output)
            if usage_callback is not None:
                usage_callback(prompt_count, int(output.num_generated_tokens or 0))
            self.last_output = output
            if not self.prompt_tokens:
                self.prompt_tokens = prompt_count
            yield output


def _choice_index(completion: CompletionOutputLike | None, pos: int) -> int:
    raw = getattr(completion, "index", pos) if completion is not None else pos
    return raw if isinstance(raw, int) else pos


def iter_chat_completion_stream_responses(
    outputs: tp.Iterator[RequestOutputLike],
    *,
    model: str,
    completion_id: str | None = None,
    created: int | None = None,
    usage_callback: tp.Callable[[int, int], None] | None = None,
) -> tp.Iterator[ChatCompletionStreamResponse]:
    """Convert engine output snapshots into OpenAI Chat Completions SSE chunks."""
    stream_id = completion_id or f"chat-{uuid.uuid4().hex}"
    created_at = int(created if created is not None else time.time())
    tracker = _OutputStreamTracker()
    total_generated, gen_time, tps = 0, 0.0, 0.0
    saw_tool_calls: set[int] = set()
    sent_role: set[int] = set()
    prev_texts: dict[int, str] = {}
    prev_reasonings: dict[int, str] = {}
    emitted_tc: dict[int, int] = {}

    def _chunk(choices: list[ChatCompletionStreamResponseChoice], usage: UsageInfo | None = None):
        return ChatCompletionStreamResponse(
            id=stream_id, object="chat.completion.chunk", created=created_at, model=model, choices=choices, usage=usage
        )

    with tracker.closing(outputs):
        for output in tracker.iter(outputs, usage_callback):
            total_generated, tps, gen_time = (
                int(output.num_generated_tokens or 0),
                output.tokens_per_second,
                output.processing_time,
            )
            choices: list[ChatCompletionStreamResponseChoice] = []
            for pos, completion in enumerate(output.outputs or [None]):
                idx = _choice_index(completion, pos)
                if pos == 0:
                    delta_text = output.delta_text or ""
                    raw_delta = DeltaMessage(
                        role="assistant",
                        content=delta_text or None,
                        tool_calls=normalize_delta_tool_calls(output.delta_tool_calls),
                        reasoning_content=output.delta_reasoning_content,
                    )
                else:
                    cur_text = getattr(completion, "text", None) or ""
                    delta_text = compute_stream_delta_text(cur_text, prev_texts.get(idx, ""), "")
                    prev_texts[idx] = cur_text
                    cur_reason = getattr(completion, "reasoning_content", None) or ""
                    delta_reason = (
                        compute_stream_delta_text(cur_reason, prev_reasonings.get(idx, ""), "") if cur_reason else ""
                    )
                    if cur_reason:
                        prev_reasonings[idx] = cur_reason
                    norm_tc = normalize_tool_calls(getattr(completion, "tool_calls", None)) or []
                    prev_n, delta_tc = emitted_tc.get(idx, 0), None
                    if len(norm_tc) > prev_n:
                        delta_tc = [
                            DeltaToolCall(
                                index=i,
                                id=tc.id,
                                type="function",
                                function={"name": tc.function.name, "arguments": tc.function.arguments},
                            )
                            for i, tc in enumerate(norm_tc[prev_n:], start=prev_n)
                        ]
                        emitted_tc[idx] = len(norm_tc)
                    raw_delta = DeltaMessage(
                        role="assistant",
                        content=delta_text or None,
                        tool_calls=delta_tc,
                        reasoning_content=delta_reason or None,
                    )

                delta_msg = coerce_stream_delta_message(raw_delta, fallback_text=delta_text, default_role="assistant")
                if delta_msg is None or not stream_delta_has_payload(delta_msg):
                    continue
                if delta_msg.tool_calls:
                    saw_tool_calls.add(idx)
                if idx in sent_role:
                    delta_msg.role = None
                else:
                    sent_role.add(idx)
                choices.append(ChatCompletionStreamResponseChoice(index=idx, delta=delta_msg, finish_reason=None))
            if choices:
                yield _chunk(choices)

        if (last_output := tracker.last_output) is None:
            raise RuntimeError("Streaming finished without any output")

        final_choices: list[ChatCompletionStreamResponseChoice] = []
        for pos, completion in enumerate(last_output.outputs or [None]):
            idx = _choice_index(completion, pos)
            comp_tc = completion.tool_calls if completion is not None else None
            has_tc = (idx in saw_tool_calls) or bool(
                normalize_tool_calls((last_output.tool_calls or comp_tc) if pos == 0 else comp_tc)
            )
            finish_reason = "tool_calls" if has_tc else (completion.finish_reason if completion is not None else None)
            if finish_reason in (None, "finished"):
                finish_reason = "stop"
            final_choices.append(
                ChatCompletionStreamResponseChoice(
                    index=idx,
                    delta=DeltaMessage(content=None if has_tc else "", role=None if idx in sent_role else "assistant"),
                    finish_reason=finish_reason,
                )
            )
        yield _chunk(
            final_choices,
            UsageInfo(
                prompt_tokens=tracker.prompt_tokens,
                completion_tokens=total_generated,
                total_tokens=tracker.prompt_tokens + total_generated,
                tokens_per_second=tps,
                processing_time=gen_time,
                first_token_time=last_output.first_token_time,
                **UsageInfo.cache_fields(last_output),
            ),
        )


class ResponsesStreamAccumulator:
    """Single-use stateful accumulator turning engine snapshots into Responses API SSE frames."""

    _ITEM_EVENTS: tp.ClassVar[dict[str, type[tp.Any]]] = {
        "content_part.added": tm.ResponseContentPartAddedEvent,
        "reasoning_summary_text.delta": tm.ResponseReasoningSummaryTextDeltaEvent,
        "reasoning_summary_text.done": tm.ResponseReasoningSummaryTextDoneEvent,
        "function_call_arguments.delta": tm.ResponseFunctionCallArgumentsDeltaEvent,
        "function_call_arguments.done": tm.ResponseFunctionCallArgumentsDoneEvent,
        "output_text.delta": tm.ResponseOutputTextDeltaEvent,
        "output_text.done": tm.ResponseOutputTextDoneEvent,
    }

    def __init__(
        self,
        *,
        response_id: str,
        model: str,
        include_reasoning_summary: bool = False,
        final_response_overrides: tm.ResponsesFinalizationOptions | dict[str, tp.Any] | None = None,
        created_at: int | None = None,
    ):
        self.response_id, self.model, self.include_reasoning_summary = response_id, model, include_reasoning_summary
        if isinstance(final_response_overrides, tm.ResponsesFinalizationOptions):
            self.final_response_overrides = final_response_overrides
        elif isinstance(final_response_overrides, dict):
            self.final_response_overrides = tm.ResponsesFinalizationOptions.model_validate(final_response_overrides)
        else:
            self.final_response_overrides = tm.ResponsesFinalizationOptions()
        self.created_at = int(created_at if created_at is not None else time.time())
        self.output_items_stream: list[tm.ResponsesOutputItem] = []
        self.next_output_index = 0
        self.reasoning_state: tm.ReasoningStreamState | None = None
        self.reasoning_text_accum = self.message_text_accum = ""
        self.function_states: dict[str, tm.FunctionCallStreamState] = {}
        self.function_order: list[str] = []
        self.saw_function_call_delta = False
        self.message_state: tm.MessageStreamState | None = None

    @staticmethod
    def _primary_output(output: RequestOutputLike) -> CompletionOutputLike | None:
        return output.outputs[0] if output.outputs else None

    @staticmethod
    def _extract_reasoning(output: RequestOutputLike, *, default: str | None = None) -> str | None:
        primary = ResponsesStreamAccumulator._primary_output(output)
        return output.reasoning_content or (primary.reasoning_content if primary else default)

    @staticmethod
    def _json_dump_arguments(arguments: tp.Any) -> str:
        if isinstance(arguments, str):
            return arguments
        if isinstance(arguments, (dict, list)):
            return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        return "" if arguments is None else str(arguments)

    def _frame(self, event: str, payload: tp.Any) -> StreamEventFrame:
        return StreamEventFrame(event=event, payload=payload)

    def _item_event(self, suffix: str, state: tp.Any, **kwargs: tp.Any) -> StreamEventFrame:
        return self._frame(
            f"response.{suffix}",
            self._ITEM_EVENTS[suffix](output_index=state.output_index, item_id=state.item_id, **kwargs),
        )

    def _register_output_item(
        self, item: tm.ResponsesOutputItem, state_cls: type[tp.Any], added_update: dict[str, tp.Any]
    ) -> tuple[tp.Any, StreamEventFrame]:
        state = state_cls(item=item, output_index=self.next_output_index)
        self.next_output_index += 1
        self.output_items_stream.append(item)
        snapshot = item.model_copy(deep=True, update=added_update)
        return state, self._frame(
            "response.output_item.added", tm.ResponseOutputItemAddedEvent(output_index=state.output_index, item=snapshot)
        )

    def _complete_item(
        self, state: tp.Any, done_suffix: str | None = None, **done_kwargs: tp.Any
    ) -> list[StreamEventFrame]:
        frames = [self._item_event(done_suffix, state, **done_kwargs)] if done_suffix is not None else []
        state.item.status = "completed"
        if not state.done:
            state.done = True
            frames.append(
                self._frame(
                    "response.output_item.done",
                    tm.ResponseOutputItemDoneEvent(
                        output_index=state.output_index, item=state.item.model_copy(deep=True)
                    ),
                )
            )
        return frames

    def initial_frames(self) -> list[StreamEventFrame]:
        """Return the opening ``response.created`` frame."""
        response = tm.ResponsesResponse(
            id=self.response_id,
            object="response",
            created_at=self.created_at,
            model=self.model,
            status="in_progress",
            output=[],
            usage=None,
        )
        return [self._frame("response.created", tm.ResponseCreatedEvent(response=response))]

    def _ensure_reasoning_item(self, initial_text: str = "") -> tuple[tm.ReasoningStreamState, list[StreamEventFrame]]:
        if self.reasoning_state is not None:
            return self.reasoning_state, []
        item = build_responses_reasoning_item(initial_text)
        item.status = "in_progress"
        self.reasoning_state, frame = self._register_output_item(
            item, tm.ReasoningStreamState, {"summary": [tm.ResponseSummaryText(text="")], "status": "in_progress"}
        )
        return self.reasoning_state, [frame]

    def _ensure_message_item(self) -> tuple[tm.MessageStreamState, list[StreamEventFrame]]:
        if self.message_state is not None:
            return self.message_state, []
        self.message_state, added = self._register_output_item(
            tm.ResponseMessageItem(content=[], status="in_progress"),
            tm.MessageStreamState,
            {"content": [], "status": "in_progress"},
        )
        ms = self.message_state
        part = self._item_event(
            "content_part.added", ms, content_index=ms.content_index, part=tm.ResponseOutputTextPart(text="")
        )
        return ms, [added, part]

    def _resolve_function_state(
        self, *, call_index: int, call_id: str | None, name: str = ""
    ) -> tuple[tm.FunctionCallStreamState, list[StreamEventFrame]]:
        call_key = f"idx:{call_index}"
        if (state := self.function_states.get(call_key)) is not None:
            if name:
                state.item.name = name
            return state, []
        cid = call_id if (isinstance(call_id, str) and call_id) else f"call_{self.response_id}_{call_index}"
        state, frame = self._register_output_item(
            tm.ResponseFunctionCallItem(call_id=cid, name=name or "", arguments="", status="in_progress"),
            tm.FunctionCallStreamState,
            {"arguments": "", "status": "in_progress"},
        )
        self.function_states[call_key] = state
        self.function_order.append(call_key)
        return state, [frame]

    def add_output(self, output: RequestOutputLike) -> list[StreamEventFrame]:
        """Process one engine output snapshot and emit incremental Responses SSE frames."""
        frames: list[StreamEventFrame] = []
        delta_text, delta_reasoning = output.delta_text or "", output.delta_reasoning_content or ""
        delta_tc = normalize_delta_tool_calls(output.delta_tool_calls) or []
        if self.include_reasoning_summary and isinstance(cur_reason := self._extract_reasoning(output, default=""), str):
            delta_reasoning = compute_stream_delta_text(cur_reason, self.reasoning_text_accum, delta_reasoning)
        if self.include_reasoning_summary and delta_reasoning:
            rs, added = self._ensure_reasoning_item("")
            frames.extend(added)
            self.reasoning_text_accum += delta_reasoning
            rs.item.summary[0].text = self.reasoning_text_accum
            frames.append(self._item_event("reasoning_summary_text.delta", rs, summary_index=0, delta=delta_reasoning))
        if delta_tc:
            self.saw_function_call_delta = True
        for pos, dc in enumerate(delta_tc):
            fn = dc.function
            state, added = self._resolve_function_state(
                call_index=dc.index if isinstance(dc.index, int) else pos,
                call_id=dc.id,
                name=(fn.name if fn and fn.name else ""),
            )
            frames.extend(added)
            if fn is not None and fn.arguments is not None:
                args_delta = self._json_dump_arguments(fn.arguments)
                state.item.arguments += args_delta
                frames.append(self._item_event("function_call_arguments.delta", state, delta=args_delta))
        if delta_text:
            ms, added = self._ensure_message_item()
            frames.extend(added)
            self.message_text_accum += delta_text
            frames.append(self._item_event("output_text.delta", ms, content_index=ms.content_index, delta=delta_text))
        return frames

    def finalize(
        self, *, last_output: RequestOutputLike, prompt_tokens: int
    ) -> tuple[list[StreamEventFrame], tm.ResponsesResponse]:
        """Close all open items and emit ``response.completed`` with the final ``ResponsesResponse``."""
        frames: list[StreamEventFrame] = []
        primary = self._primary_output(last_output)
        full_text = last_output.accumulated_text or self.message_text_accum
        reasoning_final = self._extract_reasoning(last_output)
        tc_payload = normalize_tool_calls(last_output.tool_calls or (primary.tool_calls if primary else None))
        if (
            self.include_reasoning_summary
            and not self.reasoning_text_accum
            and isinstance(reasoning_final, str)
            and reasoning_final.strip()
        ):
            self.reasoning_text_accum = reasoning_final
        if (
            self.include_reasoning_summary
            and self.reasoning_text_accum
            and not (self.reasoning_state and self.reasoning_state.done)
        ):
            rs, added = self._ensure_reasoning_item("")
            frames.extend(added)
            rs.item.summary[0].text = self.reasoning_text_accum
            frames.extend(
                self._complete_item(rs, "reasoning_summary_text.done", summary_index=0, text=self.reasoning_text_accum)
            )
        for idx, tc in enumerate(tc_payload or ()):
            state, added = self._resolve_function_state(call_index=idx, call_id=tc.id, name=tc.function.name or "")
            frames.extend(added)
            if args_text := self._json_dump_arguments(tc.function.arguments):
                was_empty = not state.item.arguments
                state.item.arguments = args_text
                if was_empty:
                    frames.append(self._item_event("function_call_arguments.delta", state, delta=args_text))
        for call_key in self.function_order:
            if (state := self.function_states.get(call_key)) is not None and not state.done:
                frames.extend(self._complete_item(state, "function_call_arguments.done", arguments=state.item.arguments))
        if self.message_state is not None or should_emit_responses_message_item(full_text, tc_payload or ()):
            ms, added = self._ensure_message_item()
            frames.extend(added)
            self.message_text_accum = full_text
            ms.item.content = [tm.ResponseOutputTextPart(text=full_text)]
            frames.extend(self._complete_item(ms, "output_text.done", content_index=ms.content_index, text=full_text))
        final_obj = build_responses_object(
            response_id=self.response_id,
            model=self.model,
            output_text=full_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(last_output.num_generated_tokens or 0),
            tool_calls=tc_payload,
            reasoning_text=self.reasoning_text_accum or None,
            include_reasoning_summary=self.include_reasoning_summary,
            output_items=[item.model_copy(deep=True) for item in self.output_items_stream],
            created_at=self.created_at,
        ).model_copy(update=self.final_response_overrides.as_update_dict())
        frames.append(self._frame("response.completed", tm.ResponseCompletedEvent(response=final_obj)))
        return frames, final_obj


def iter_responses_stream_frames(
    outputs: tp.Iterator[RequestOutputLike],
    *,
    response_id: str,
    model: str,
    include_reasoning_summary: bool = False,
    final_response_overrides: tm.ResponsesFinalizationOptions | dict[str, tp.Any] | None = None,
    created_at: int | None = None,
    usage_callback: tp.Callable[[int, int], None] | None = None,
) -> tp.Iterator[StreamEventFrame]:
    """Convert engine output snapshots into Responses API SSE ``StreamEventFrame`` events."""
    acc = ResponsesStreamAccumulator(
        response_id=response_id,
        model=model,
        include_reasoning_summary=include_reasoning_summary,
        final_response_overrides=final_response_overrides,
        created_at=created_at,
    )
    tracker = _OutputStreamTracker()
    with tracker.closing(outputs):
        yield from acc.initial_frames()
        for output in tracker.iter(outputs, usage_callback):
            yield from acc.add_output(output)
        if tracker.last_output is None:
            raise RuntimeError("Streaming finished without any output")
        yield from acc.finalize(last_output=tracker.last_output, prompt_tokens=tracker.prompt_tokens)[0]
