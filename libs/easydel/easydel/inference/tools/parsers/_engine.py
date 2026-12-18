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

"""Core primitives for the declarative EasyDeL tool parser engine."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

from eformer.loggings import get_logger
from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]

from ...openai_api_modules import ChatCompletionRequest, DeltaFunctionCall, DeltaMessage, DeltaToolCall
from ..abstract_tool import ToolParser, _PendingTailToolParser
from ..utils import (
    PARTIAL_JSON_ERRORS,
    has_open_marker_or_trailing_prefix,
    partial_json_loads,
    stable_json_stream_prefix,
    trailing_prefix_len,
    trailing_prefix_len_any,
)

logger = get_logger(__name__)

RAW_JSON_ERRORS = (json.JSONDecodeError, ValueError, RecursionError)


def default_tool_call_id() -> str:
    """Generate a standard OpenAI-compatible streaming tool-call identifier."""
    return f"chatcmpl-tool-{uuid4()}"


def serialize_arguments(arguments: object) -> str:
    """Return *arguments* as a JSON string, passing pre-serialized strings through."""
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def decode_json_at(text: str, pos: int) -> tuple[Any, int] | None:
    """Decode one complete JSON value starting at ``text[pos]``, or ``None`` on error."""
    try:
        return json.JSONDecoder().raw_decode(text, pos)
    except RAW_JSON_ERRORS:
        return None


def parse_partial_json_pair(text: str) -> tuple[Any, Any, bool]:
    """Parse incomplete JSON with both ``Allow.ALL`` and string-safe flags."""
    try:
        partial_obj, _ = partial_json_loads(text, Allow.ALL)
    except PARTIAL_JSON_ERRORS:
        return None, None, True
    try:
        safe_obj, _ = partial_json_loads(text, Allow.ALL & ~Allow.STR)
    except PARTIAL_JSON_ERRORS:
        safe_obj = [] if isinstance(partial_obj, list) else {}
    return partial_obj, safe_obj, False


def find_earliest_marker(text: str, markers: Sequence[str], start: int) -> tuple[int, str] | None:
    """Return ``(index, marker)`` for the earliest match among *markers* at or after *start*."""
    candidates = [(idx, m) for m in markers if (idx := text.find(m, start)) != -1]
    return min(candidates, key=lambda pair: pair[0]) if candidates else None


def iter_recovering_blocks(
    text: str,
    start_tok: str,
    end_tok: str,
    parse_body: Callable[[str], Any],
) -> list[Any]:
    """Scan ``start_tok...end_tok`` blocks, recovering inner *start_tok* on malformed bodies."""
    results: list[Any] = []
    start_len, end_len = len(start_tok), len(end_tok)
    pos, n, cached_end = 0, len(text), -1
    while pos < n and (call_start := text.find(start_tok, pos)) != -1:
        body_start = call_start + start_len
        if cached_end < body_start:
            cached_end = text.find(end_tok, body_start)
        if cached_end == -1:
            break
        if (parsed := parse_body(text[body_start:cached_end])) is not None:
            results.append(parsed)
            pos = cached_end + end_len
        else:
            nxt = text.find(start_tok, body_start, cached_end)
            pos = nxt if nxt != -1 else cached_end + end_len
    return results


def disable_skip_special_tokens(request: ChatCompletionRequest) -> ChatCompletionRequest:
    """Keep special delimiter tokens visible when tools are active on *request*."""
    if request.tools and request.tool_choice != "none":
        request.skip_special_tokens = False
    return request


def build_delta_message(content: str | None, tool_deltas: list[DeltaToolCall]) -> DeltaMessage | None:
    """Assemble a :class:`DeltaMessage` from optional content and tool deltas."""
    if content and tool_deltas:
        return DeltaMessage(content=content, tool_calls=tool_deltas)
    if tool_deltas:
        return DeltaMessage(tool_calls=tool_deltas)
    return DeltaMessage(content=content) if content else None


def emit_prose_with_hold(
    text: str,
    cursor: int,
    markers: str | Sequence[str],
    content_parts: list[str],
) -> tuple[int, int]:
    """Emit ``text[cursor:]`` minus any trailing partial prefix of *markers*; return ``(new_cursor, hold)``."""
    rem = text[cursor:]
    hold = trailing_prefix_len(rem, markers) if isinstance(markers, str) else trailing_prefix_len_any(rem, markers)
    safe_end = len(text) - hold
    if safe_end > cursor:
        content_parts.append(text[cursor:safe_end])
        cursor = safe_end
    return cursor, hold


def init_cursor_stream(parser: Any, previous_text: str, *, cursor_attr: str = "_cursor") -> bool:
    """Reset *parser* on stream start or initialize *cursor_attr* when joining mid-stream."""
    if not previous_text:
        parser._reset_streaming_state()
        parser._streaming_initialized = True
        return False
    if not parser._streaming_initialized:
        parser._reset_streaming_state()
        setattr(parser, cursor_attr, len(previous_text))
        parser._streaming_initialized = True
        return True
    return False


class SpanStreamingToolParser(_PendingTailToolParser):
    """Reusable base for span-scanning parsers with monotonic delta emission."""

    def _init_span_state(self, emitted_pos: int | None = None) -> None:
        self.current_tool_name_sent = self._streaming_initialized = False
        self.prev_tool_call_arr, self.streamed_args_for_tool = [], []
        self._tool_name_sent: list[bool] = []
        self._tool_call_ids: list[str] = []
        self.current_tool_id = -1
        self._emitted_content_pos: int | None = emitted_pos
        self._pending_tail_start: int | None = None
        self._last_current_text = ""
        self._scan_pos = self._closed_emitted_idx = self._closed_span_count = 0

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)

    def _begin_stream(self, previous_text: str, current_text: str) -> None:
        if not previous_text or self._scan_pos > len(current_text):
            self._reset_streaming_state(0)
        elif self._emitted_content_pos is None:
            self._reset_streaming_state(len(previous_text))
        self._streaming_initialized = True
        self._last_current_text = current_text
        self._pending_tail_start = None

    def _require_vocab_tokens(
        self,
        required: Sequence[str],
        *,
        error_message: str,
        optional: Sequence[str] = (),
        optional_log_message: str | None = None,
    ) -> dict[str, int | None]:
        """Validate tokenizer presence and resolve required/optional vocab IDs."""
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        vocab = self.vocab
        resolved: dict[str, int | None] = {tok: vocab.get(tok) for tok in (*required, *optional)}
        if any(resolved[tok] is None for tok in required):
            raise RuntimeError(error_message)
        if optional and optional_log_message and any(resolved[tok] is None for tok in optional):
            logger.debug(optional_log_message)
        return resolved

    def _ensure_tool_slot(self, idx: int) -> None:
        if self.prev_tool_call_arr is None:
            self.prev_tool_call_arr = []
        for lst, default in (
            (self.prev_tool_call_arr, dict),
            (self.streamed_args_for_tool, str),
            (self._tool_name_sent, bool),
            (self._tool_call_ids, str),
        ):
            while len(lst) <= idx:
                lst.append(default())

    def _emit_slot_delta(
        self,
        deltas: list[DeltaToolCall],
        idx: int,
        func_name: str,
        target_args: str | None,
        *,
        call_id: str | None = None,
        id_factory: Callable[[], str] = default_tool_call_id,
        empty_args_on_first: bool = False,
        record: dict | None = None,
    ) -> bool:
        """Emit an append-only ``DeltaToolCall`` for slot *idx* if new data exists."""
        self._ensure_tool_slot(idx)
        if idx > self.current_tool_id:
            self.current_tool_id, self.current_tool_name_sent = idx, self._tool_name_sent[idx]

        first = not self._tool_name_sent[idx]
        if first:
            self._tool_call_ids[idx] = call_id or id_factory()
            self._tool_name_sent[idx] = True
            if idx == self.current_tool_id:
                self.current_tool_name_sent = True

        streamed = self.streamed_args_for_tool[idx]
        diff = ""
        if target_args is not None and target_args.startswith(streamed):
            diff = target_args[len(streamed) :]
            if diff:
                self.streamed_args_for_tool[idx] = streamed + diff
        if record is not None:
            self.prev_tool_call_arr[idx] = record
        if not (first or diff):
            return False

        arg_payload = diff if diff else ("" if (first and empty_args_on_first) else None)
        deltas.append(
            DeltaToolCall(
                index=idx,
                type="function" if first else None,
                id=self._tool_call_ids[idx] if first else None,
                function=DeltaFunctionCall(name=func_name if first else None, arguments=arg_payload).model_dump(
                    exclude_none=True
                ),
            )
        )
        return True

    @staticmethod
    def _stable_args_target(raw_args: object, *, complete: bool) -> str:
        serialized = serialize_arguments(raw_args)
        return serialized if complete else stable_json_stream_prefix(serialized)


class BufferedBlockToolParser(ToolParser):
    """Base for tool parsers that buffer ``start..end`` blocks and emit on close."""

    tool_call_start_token: str = "<tool_call>"
    tool_call_end_token: str = "</tool_call>"
    _emit_empty_content_delta: bool = True

    def _init_buffered_state(self) -> None:
        self.current_tool_name_sent = self._streaming_initialized = False
        self.prev_tool_call_arr, self.streamed_args_for_tool = [], []
        self.current_tool_id = -1
        self.tool_calls_start_token, self.tool_calls_end_token = self.tool_call_start_token, self.tool_call_end_token
        self._buffer = ""

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return bool(self._buffer)
        return has_open_marker_or_trailing_prefix(current_text, self.tool_call_start_token, self.tool_call_end_token)

    def _find_block_end(self, cur_text: str, start_idx: int) -> int | None:
        end_idx = cur_text.find(self.tool_call_end_token, start_idx + len(self.tool_call_start_token))
        return None if end_idx == -1 else end_idx + len(self.tool_call_end_token)

    def _clean_plain_segment(self, text: str, previous_token_ids: Sequence[int], delta_token_ids: Sequence[int]) -> str:
        del previous_token_ids, delta_token_ids
        return text if self.current_tool_id <= 0 else ""

    def _clean_preamble_before_block(self, text: str) -> str:
        return text

    def flush_streaming_content(self) -> str:
        buffered, self._buffer = self._buffer, ""
        return "" if (not buffered or self.tool_call_start_token in buffered or self.current_tool_id > 0) else buffered

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        """Buffer incoming text until complete tool blocks arrive, then emit them."""
        del current_text, current_token_ids
        if not previous_text:
            self._init_buffered_state()

        self._streaming_initialized = True
        self._buffer += delta_text
        cur_text = self._buffer
        content_parts: list[str] = []
        emitted_tool_calls: list[DeltaToolCall] = []

        while cur_text:
            if (start_idx := cur_text.find(self.tool_call_start_token)) == -1:
                hold = trailing_prefix_len(cur_text, self.tool_call_start_token)
                self._buffer, plain = (cur_text[-hold:], cur_text[:-hold]) if hold else ("", cur_text)
                if plain and (cleaned := self._clean_plain_segment(plain, previous_token_ids, delta_token_ids)):
                    content_parts.append(cleaned)
                break

            block_end = self._find_block_end(cur_text, start_idx)
            extracted = (
                self.extract_tool_calls(cur_text[start_idx:block_end], request) if block_end is not None else None
            )
            if start_idx > 0 and self.current_tool_id <= 0:
                pre = (
                    cur_text[:start_idx]
                    if (extracted is not None and not extracted.tool_calls)
                    else self._clean_preamble_before_block(cur_text[:start_idx])
                )
                if pre:
                    content_parts.append(pre)
            if block_end is None:
                self._buffer = cur_text[start_idx:]
                break
            if extracted is None or not extracted.tool_calls:
                cur_text = self._buffer = cur_text[block_end:]
                continue

            if self.current_tool_id == -1:
                self.current_tool_id, self.prev_tool_call_arr, self.streamed_args_for_tool = 0, [], []

            for tc in extracted.tool_calls:
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                    self.streamed_args_for_tool.append("")
                try:
                    parsed_args: Any = json.loads(tc.function.arguments)
                except Exception:
                    parsed_args = tc.function.arguments
                self.prev_tool_call_arr[self.current_tool_id] = {"name": tc.function.name, "arguments": parsed_args}
                self.streamed_args_for_tool[self.current_tool_id] = tc.function.arguments
                emitted_tool_calls.append(
                    DeltaToolCall(
                        index=self.current_tool_id,
                        id=tc.id,
                        type=tc.type,
                        function=DeltaFunctionCall(name=tc.function.name, arguments=tc.function.arguments),
                    )
                )
                self.current_tool_id += 1
            cur_text = self._buffer = cur_text[block_end:]

        content_out = "".join(content_parts)
        if emitted_tool_calls:
            return DeltaMessage(content=content_out or None, tool_calls=emitted_tool_calls)
        return DeltaMessage(content=content_out if self._emit_empty_content_delta else (content_out or None))
