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

"""Granite 3.0 tool parser for ``<|tool_call|>[...]`` and bare JSON arrays."""

from __future__ import annotations

import json
from collections.abc import Sequence

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ..utils import consume_space, is_complete_json, trailing_prefix_len_any
from ._engine import (
    SpanStreamingToolParser,
    build_delta_message,
    decode_json_at,
    emit_prose_with_hold,
    find_earliest_marker,
    init_cursor_stream,
)
from ._json_engine import (
    build_json_tool_calls,
    emit_json_array_slots,
    normalize_call_dict,
    parse_streaming_json_array,
)

logger = get_logger(__name__)


@ToolParserManager.register_module("granite")  # pyright: ignore[reportUntypedClassDecorator]
class GraniteToolParser(SpanStreamingToolParser):
    """Tool call parser for Granite 3.0 ``<|tool_call|>[...]`` / ``<tool_call>[...]`` outputs."""

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Granite tool parser."""
        super().__init__(tokenizer)
        self.bot_token, self.bot_string = "<|tool_call|>", "<tool_call>"
        self._reset_streaming_state()

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)
        self._cursor = self._ws_scan_pos = self._post_tool_ws_pos = 0
        self._accumulated_text = ""
        self._buffering_tool_call = self._emitted_tool_call = self._bare_decided_plain = False
        self._in_tool_mode = self._has_marker = self._tool_block_done = False
        self._marker_start = self._payload_start = -1

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call
        if (stripped := current_text.lstrip()).startswith("["):
            return not is_complete_json(stripped)
        return (
            self.bot_token in current_text
            or self.bot_string in current_text
            or trailing_prefix_len_any(current_text, (self.bot_token, self.bot_string)) > 0
        )

    def flush_streaming_content(self) -> str | None:
        if self._in_tool_mode and (self._emitted_tool_call or self._has_marker):
            self._accumulated_text = ""
            return None
        flushed: str | None = None
        if self._cursor < len(self._accumulated_text):
            flushed = self._accumulated_text[self._cursor :] or None
            self._cursor = len(self._accumulated_text)
            self._buffering_tool_call = self._in_tool_mode = False
        self._accumulated_text = ""
        return flushed

    def get_tool_machinery_hints(self) -> Sequence[str]:
        return tuple(dict.fromkeys((*super().get_tool_machinery_hints(), "[")))

    @staticmethod
    def _build_tool_calls(raw_function_calls: object) -> list[ToolCall] | None:
        if not isinstance(raw_function_calls, list) or not raw_function_calls:
            return None
        normalized = [norm for item in raw_function_calls if (norm := normalize_call_dict(item)) is not None]
        return build_json_tool_calls(normalized) if len(normalized) == len(raw_function_calls) else None

    def _locate_array_start(self, text: str, marker_start: int, is_bot_token: bool) -> tuple[str, int]:
        """Locate ``[`` after a Granite tool marker; returns ``('ok'|'wait'|'plain', index)``."""
        after = marker_start + len(self.bot_token if is_bot_token else self.bot_string)
        idx = consume_space(after, text)
        if is_bot_token:
            if text.startswith(self.bot_string, idx):
                idx = consume_space(idx + len(self.bot_string), text)
            elif idx < len(text) and self.bot_string.startswith(text[idx:]):
                return "wait", after
        if idx >= len(text):
            return "wait", after
        return ("ok", idx) if text[idx] == "[" else ("plain", after)

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Granite tool calls from marked or bare JSON arrays."""
        del request
        markers, pos = (self.bot_token, self.bot_string), 0
        while (found := find_earliest_marker(model_output, markers, pos)) is not None:
            m_idx, marker = found
            status, arr_start = self._locate_array_start(model_output, m_idx, marker == self.bot_token)
            if (
                status == "ok"
                and (pair := decode_json_at(model_output, arr_start)) is not None
                and (tool_calls := self._build_tool_calls(pair[0]))
            ):
                trailing = model_output[pair[1] :]
                combined = model_output[:m_idx] + (trailing if trailing.strip() else "")
                return ExtractedToolCallInformation(
                    tools_called=True, tool_calls=tool_calls, content=combined if combined.strip() else None
                )
            pos = m_idx + len(marker)

        if (stripped := model_output.strip()).startswith("["):
            try:
                if tool_calls := self._build_tool_calls(json.loads(stripped)):
                    return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=None)
            except Exception as e:
                logger.debug("Ignoring non-JSON bare bracket content in Granite parser: %s", e)
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _release_as_prose(self, current_text: str, emit_to: int, content_parts: list[str]) -> None:
        if not self._has_marker:
            self._bare_decided_plain = True
        if emit_to > self._cursor:
            content_parts.append(current_text[self._cursor : emit_to])
            self._cursor = emit_to
        self._in_tool_mode = self._has_marker = self._buffering_tool_call = False

    def _fallback_if_unemitted(self, current_text: str, emit_to: int, content_parts: list[str]) -> bool:
        if not self._emitted_tool_call:
            self._release_as_prose(current_text, emit_to, content_parts)
            return True
        self._buffering_tool_call = True
        return False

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
        """Extract Granite tool calls incrementally during streaming."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if init_cursor_stream(self, previous_text):
            if previous_text.strip():
                self._bare_decided_plain = True
            else:
                self._ws_scan_pos = len(previous_text)

        self._accumulated_text = current_text
        if not current_text:
            return None

        content_parts: list[str] = []
        deltas: list[DeltaToolCall] = []
        markers = (self.bot_token, self.bot_string)

        if not self._bare_decided_plain and not self._in_tool_mode and not self._tool_block_done:
            self._ws_scan_pos = consume_space(self._ws_scan_pos, current_text)
            if self._ws_scan_pos >= len(current_text):
                self._buffering_tool_call = True
                return None
            if current_text[self._ws_scan_pos] == "[":
                self._in_tool_mode, self._buffering_tool_call, self._has_marker = True, True, False
                self._marker_start, self._payload_start = 0, self._ws_scan_pos
            else:
                self._bare_decided_plain = True

        while True:
            if self._tool_block_done:
                self._post_tool_ws_pos = consume_space(self._post_tool_ws_pos, current_text)
                if self._post_tool_ws_pos < len(current_text):
                    content_parts.append(current_text[self._cursor :])
                    self._cursor = self._post_tool_ws_pos = len(current_text)
                self._buffering_tool_call = False
                break

            if not self._in_tool_mode:
                if (found := find_earliest_marker(current_text, markers, self._cursor)) is None:
                    self._cursor, hold = emit_prose_with_hold(current_text, self._cursor, markers, content_parts)
                    self._buffering_tool_call = hold > 0
                    break
                m_idx = found[0]
                if m_idx > self._cursor:
                    content_parts.append(current_text[self._cursor : m_idx])
                self._cursor = self._marker_start = m_idx
                self._in_tool_mode = self._has_marker = self._buffering_tool_call = True
                self._payload_start = -1
                continue

            if self._payload_start == -1:
                status, idx = self._locate_array_start(
                    current_text, self._marker_start, current_text.startswith(self.bot_token, self._marker_start)
                )
                if status == "wait":
                    self._buffering_tool_call = True
                    break
                if status == "plain":
                    self._release_as_prose(current_text, idx, content_parts)
                    continue
                self._payload_start = idx

            try:
                tool_calls_all, safe_names, end_idx, array_complete, failed = parse_streaming_json_array(
                    current_text[self._payload_start :]
                )
                if failed or any(not isinstance(item, dict) for item in tool_calls_all):
                    if self._fallback_if_unemitted(current_text, self._payload_start + 1, content_parts):
                        continue
                    break
                if not tool_calls_all:
                    if array_complete:
                        self._release_as_prose(current_text, self._payload_start + end_idx, content_parts)
                        continue
                    self._buffering_tool_call = True
                    break
                if not self._emitted_tool_call and any(
                    (array_complete or i < len(tool_calls_all) - 1) and normalize_call_dict(item) is None
                    for i, item in enumerate(tool_calls_all)
                ):
                    self._release_as_prose(
                        current_text, self._payload_start + (end_idx if array_complete else 1), content_parts
                    )
                    continue

                emitted = emit_json_array_slots(
                    self,
                    deltas,
                    tool_calls_all,
                    safe_names,
                    [array_complete or i < len(tool_calls_all) - 1 for i in range(len(tool_calls_all))],
                    require_args_key=True,
                    advance_id_before_slot=self._has_marker,
                )
                self._emitted_tool_call = self._emitted_tool_call or emitted

                self.prev_tool_call_arr = tool_calls_all
                if array_complete and self._emitted_tool_call:
                    self._tool_block_done, self._buffering_tool_call = True, False
                    self._cursor = self._post_tool_ws_pos = self._payload_start + end_idx
                    continue
                self._buffering_tool_call = not array_complete
                break
            except Exception as e:
                logger.error("Error trying to handle streaming tool call: %s", e)
                if self._fallback_if_unemitted(
                    current_text, min(len(current_text), self._payload_start + 1), content_parts
                ):
                    continue
                break

        return build_delta_message("".join(content_parts), deltas)
