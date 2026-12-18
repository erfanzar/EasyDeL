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

"""Step3 tool parser module for ``<｜tool_calls_begin｜>...<steptml:invoke>`` format."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ._engine import (
    SpanStreamingToolParser,
    build_delta_message,
    disable_skip_special_tokens,
    emit_prose_with_hold,
    init_cursor_stream,
)
from ._schema_params import lookup_tool_properties
from ._xml_engine import safe_convert_param_value

_INVOKE_RE = re.compile(r'<steptml:invoke name="([^"]+)">')
_PARAM_RE = re.compile(r'<steptml:parameter name="([^"]+)">(.*?)</steptml:parameter>', re.DOTALL)


@ToolParserManager.register_module(["step3"])  # pyright: ignore[reportUntypedClassDecorator]
class Step3ToolParser(SpanStreamingToolParser):
    """Tool parser for Step3 models using ``<｜tool_calls_begin｜>`` / ``<steptml:invoke>``."""

    TOOL_CALLS_BEGIN = "<\uff5ctool_calls_begin\uff5c>"
    TOOL_CALLS_END = "<\uff5ctool_calls_end\uff5c>"
    TOOL_CALL_BEGIN = "<\uff5ctool_call_begin\uff5c>"
    TOOL_CALL_END = "<\uff5ctool_call_end\uff5c>"
    TOOL_SEP = "<\uff5ctool_sep\uff5c>"
    SPECIAL_TOKENS = (TOOL_CALLS_BEGIN, TOOL_CALLS_END, TOOL_CALL_BEGIN, TOOL_CALL_END)

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Step3 tool parser."""
        super().__init__(tokenizer)
        self._reset_streaming_state()

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        return ((self.TOOL_CALLS_BEGIN, self.TOOL_CALLS_END),)

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            return (
                self.tool_block_started
                or self._in_single_call
                or self._has_trailing_marker_prefix(current_text[self.position :], (self.TOOL_CALLS_BEGIN,))
            )
        return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)
        self.position = self._next_tool_index = 0
        self.tool_block_started = self._in_single_call = False
        self._accumulated_text = ""

    def flush_streaming_content(self) -> str:
        pending = "" if self.tool_block_started else self._accumulated_text[self.position :]
        self._accumulated_text, self.position = "", 0
        return pending

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        return disable_skip_special_tokens(request)

    @classmethod
    def _parse_call_body(cls, body: str) -> tuple[str | None, dict[str, str] | None]:
        if cls.TOOL_SEP not in body:
            return None, None
        type_part, invoke_part = body.split(cls.TOOL_SEP, 1)
        if type_part.strip() != "function" or (match := _INVOKE_RE.search(invoke_part)) is None:
            return None, None
        return match.group(1), {name: value.strip() for name, value in _PARAM_RE.findall(invoke_part)}

    def _serialize_casted(self, func_name: str, params: dict[str, Any], request: ChatCompletionRequest | None) -> str:
        props = lookup_tool_properties(func_name, request.tools if request else None)
        casted = (
            {
                k: safe_convert_param_value(v, k, props, func_name) if isinstance(v, str) and k in props else v
                for k, v in params.items()
            }
            if props
            else dict(params)
        )
        try:
            return json.dumps(casted, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError):
            return json.dumps(dict(params), ensure_ascii=False)

    def _advance_past_closed_call(self, end_tool_pos: int, end_block_pos: int, closed_by_block: bool) -> bool:
        if end_tool_pos != -1:
            self.position += end_tool_pos + len(self.TOOL_CALL_END)
            self._in_single_call = False
            return True
        if closed_by_block:
            self.position += end_block_pos + len(self.TOOL_CALLS_END)
            self._in_single_call, self.tool_block_started, self.current_tool_id = False, False, -1
            return True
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
        """Extract tool calls incrementally from streaming model output."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids
        init_cursor_stream(self, previous_text, cursor_attr="position")
        self._accumulated_text = current_text
        content_parts: list[str] = []
        tool_deltas: list[DeltaToolCall] = []

        while self.position < len(current_text):
            rem = current_text[self.position :]
            if not self.tool_block_started:
                if (start_pos := rem.find(self.TOOL_CALLS_BEGIN)) == -1:
                    self.position, _ = emit_prose_with_hold(
                        current_text, self.position, self.TOOL_CALLS_BEGIN, content_parts
                    )
                    break
                if start_pos > 0:
                    content_parts.append(rem[:start_pos])
                self.position += start_pos + len(self.TOOL_CALLS_BEGIN)
                self.tool_block_started = True
                continue

            if not self._in_single_call:
                if offset := len(rem) - len(rem.lstrip()):
                    self.position += offset
                    if not (rem := rem[offset:]):
                        break
                if rem.startswith(self.TOOL_CALLS_END):
                    self.position += len(self.TOOL_CALLS_END)
                    self.tool_block_started, self.current_tool_id = False, -1
                    continue
                if rem.startswith(self.TOOL_CALL_BEGIN):
                    self.position += len(self.TOOL_CALL_BEGIN)
                    self._in_single_call, self.current_tool_name_sent = True, False
                    continue
                if self.TOOL_CALL_BEGIN.startswith(rem) or self.TOOL_CALLS_END.startswith(rem):
                    break
                if candidates := [p for p in (rem.find(self.TOOL_CALL_BEGIN), rem.find(self.TOOL_CALLS_END)) if p != -1]:
                    self.position += min(candidates)
                    continue
                break

            end_block_pos = rem.find(self.TOOL_CALLS_END)
            end_tool_pos = rem.find(self.TOOL_CALL_END, 0, end_block_pos if end_block_pos != -1 else len(rem))
            closed_by_block = end_tool_pos == -1 and end_block_pos != -1
            tool_body = rem[:end_tool_pos] if end_tool_pos != -1 else (rem[:end_block_pos] if closed_by_block else rem)

            function_name, arguments = self._parse_call_body(tool_body)
            if not function_name:
                if self._advance_past_closed_call(end_tool_pos, end_block_pos, closed_by_block):
                    continue
                break

            if not self.current_tool_name_sent:
                tool_idx, self._next_tool_index = self._next_tool_index, self._next_tool_index + 1
            else:
                tool_idx = self.current_tool_id
            closed_now = self._advance_past_closed_call(end_tool_pos, end_block_pos, closed_by_block)
            target_args = self._serialize_casted(function_name, arguments or {}, request) if closed_now else None
            self._emit_slot_delta(
                tool_deltas,
                tool_idx,
                function_name,
                target_args,
                record={"name": function_name, "parameters": arguments or {}, "finished": closed_now},
            )
            if closed_now:
                continue
            break

        return build_delta_message("".join(content_parts), tool_deltas)

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from all ``<｜tool_calls_begin｜>...<｜tool_calls_end｜>`` blocks."""
        if self.TOOL_CALLS_BEGIN not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

        tool_calls, content_parts, pos, n = [], [], 0, len(model_output)
        while pos < n:
            if (begin_idx := model_output.find(self.TOOL_CALLS_BEGIN, pos)) == -1:
                content_parts.append(model_output[pos:])
                break
            body_start = begin_idx + len(self.TOOL_CALLS_BEGIN)
            if (end_idx := model_output.find(self.TOOL_CALLS_END, body_start)) == -1:
                content_parts.append(model_output[pos:])
                break
            block_calls = [
                ToolCall(function=FunctionCall(name=fn, arguments=self._serialize_casted(fn, params, request)))
                for part in model_output[body_start:end_idx].split(self.TOOL_CALL_BEGIN)
                if part and self.TOOL_CALL_END in part
                for fn, params in (self._parse_call_body(part.split(self.TOOL_CALL_END, 1)[0]),)
                if fn and params is not None
            ]
            block_end = end_idx + len(self.TOOL_CALLS_END)
            content_parts.append(model_output[pos : begin_idx if block_calls else block_end])
            tool_calls.extend(block_calls)
            pos = block_end

        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content="".join(content_parts).strip() or None
            )
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
