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

"""Sectioned tool-call parser archetype (DeepSeek V3 / V3.1, Kimi K2)."""

from __future__ import annotations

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
from ..utils import collect_visible_segments, scan_delimited_spans
from ._engine import SpanStreamingToolParser, build_delta_message, iter_recovering_blocks

logger = get_logger(__name__)


class SectionedCallToolParser(SpanStreamingToolParser):
    """Archetype base class for two-level sectioned tool-call grammars."""

    tool_calls_start_token: str = ""
    tool_calls_end_token: str = ""
    tool_call_start_token: str = ""
    tool_call_end_token: str = ""
    parser_label: str = "Sectioned"
    _buffer_open_attr = "_in_open_section"
    _buffer_marker_attrs = ("tool_calls_start_token", "tool_calls_end_token")

    def __init__(self, tokenizer: AnyTokenizer):
        """Validate section/call tokens in the tokenizer vocabulary and init state."""
        super().__init__(tokenizer)
        self._init_span_state()
        self._in_open_section = False
        ids = self._require_vocab_tokens(
            (self.tool_calls_start_token, self.tool_calls_end_token),
            error_message=f"{self.parser_label} Tool parser could not locate tool call start/end tokens in the tokenizer!",
            optional=(self.tool_call_start_token, self.tool_call_end_token),
            optional_log_message=(
                f"{self.parser_label} Tool parser could not locate per-call start/end token IDs; using string markers."
            ),
        )
        self.tool_calls_start_token_id = ids[self.tool_calls_start_token]
        self.tool_calls_end_token_id = ids[self.tool_calls_end_token]
        self.tool_call_start_token_id = ids[self.tool_call_start_token]
        self.tool_call_end_token_id = ids[self.tool_call_end_token]

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        return ((self.tool_calls_start_token, self.tool_calls_end_token),)

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        super()._reset_streaming_state(emitted_pos)
        self._in_open_section = False

    def _parse_batch_body(self, body: str) -> ToolCall | None:
        raise NotImplementedError

    def _parse_stream_span(
        self, body: str, *, is_closed: bool
    ) -> tuple[str | None, str | None, str | None, dict | None]:
        raise NotImplementedError

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from complete sectioned model output."""
        del request
        if self.tool_calls_start_token not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tool_calls = iter_recovering_blocks(
                model_output, self.tool_call_start_token, self.tool_call_end_token, self._parse_batch_body
            )
            if not tool_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            content = model_output[: model_output.find(self.tool_calls_start_token)]
            return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=content or None)
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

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
        """Incrementally scan outer sections and inner call spans."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        self._begin_stream(previous_text, current_text)
        self._in_open_section = False
        try:
            sections, visible_parts, next_scan_pos, self._pending_tail_start, self._in_open_section = (
                scan_delimited_spans(
                    current_text, self.tool_calls_start_token, self.tool_calls_end_token, self._scan_pos
                )
            )
            spans: list[tuple[str, bool]] = []
            next_closed_span_count = self._closed_span_count
            for sec_body, sec_closed in sections:
                sec_spans, *_ = scan_delimited_spans(sec_body, self.tool_call_start_token, self.tool_call_end_token, 0)
                spans.extend(sec_spans)
                if sec_closed:
                    next_closed_span_count += len(sec_spans)

            content_out, self._emitted_content_pos = collect_visible_segments(
                current_text, visible_parts, self._emitted_content_pos or 0
            )
            tool_deltas: list[DeltaToolCall] = []
            for offset, (body, is_closed) in enumerate(spans):
                idx = self._closed_span_count + offset
                self._ensure_tool_slot(idx)
                if idx > self.current_tool_id:
                    self.current_tool_id, self.current_tool_name_sent = idx, self._tool_name_sent[idx]
                func_name, target_args, call_id, record = self._parse_stream_span(body, is_closed=is_closed)
                if func_name:
                    self._emit_slot_delta(tool_deltas, idx, func_name, target_args, call_id=call_id, record=record)

            self._scan_pos, self._closed_span_count = next_scan_pos, next_closed_span_count
            return build_delta_message(content_out, tool_deltas)
        except Exception:
            logger.exception("Error trying to handle streaming tool call.")
            return None
