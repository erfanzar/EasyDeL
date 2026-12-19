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

"""DeepSeek V3.2 DSML tool parser module."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..abstract_tool import ToolParserManager, _PendingTailToolParser
from ..utils import collect_visible_segments, scan_delimited_spans
from ._engine import build_delta_message, disable_skip_special_tokens
from ._schema_params import lookup_tool_properties
from ._xml_engine import coerce_scalar_param, generate_xml_tool_call_id, scan_regex_tag_blocks

logger = get_logger(__name__)

_STRING_SCHEMA_TYPES = frozenset({"string", "str", "text"})
_INVOKE_OPEN_RE = re.compile(r'<｜DSML｜invoke\s+name="([^"]+)"\s*>')
_INVOKE_PARTIAL_RE = re.compile(r'<｜DSML｜invoke\s+name="([^"]+)"')
_PARAM_OPEN_RE = re.compile(r'<｜DSML｜parameter\s+name="([^"]+)"\s+string="(true|false)"\s*>')
_PARAM_PARTIAL_RE = re.compile(r'<｜DSML｜parameter name="([^"]+)"')


@ToolParserManager.register_module("deepseek_v32")  # pyright: ignore[reportUntypedClassDecorator]
class DeepSeekV32ToolParser(_PendingTailToolParser):
    """Tool parser for DeepSeek V3.2 models using DSML XML markup."""

    _buffer_open_attr = "is_tool_call_started"
    _buffer_marker_attrs = ("tool_call_start_token", "tool_call_end_token")

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the DeepSeek V3.2 tool parser."""
        super().__init__(tokenizer)
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self.prev_tool_call_arr: list[dict] = []
        self.streamed_args_for_tool: list[str] = []
        self.dsml_token = "｜DSML｜"
        self.dsml_start_check = f"<{self.dsml_token}"
        self.invoke_start_prefix = f"{self.dsml_start_check}invoke name="
        self.tool_call_start_token = f"{self.dsml_start_check}function_calls>"
        self.tool_call_end_token = f"</{self.dsml_token}function_calls>"
        self.invoke_end_token = "</｜DSML｜invoke>"
        self.parameter_prefix = "<｜DSML｜parameter name="
        self.parameter_end_token = "</｜DSML｜parameter>"
        self._reset_streaming_state()

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        return ((self.tool_call_start_token, self.tool_call_end_token),)

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        return disable_skip_special_tokens(super().adjust_request(request))

    def _reset_streaming_state(self) -> None:
        self.current_tool_index = self.failed_count = self.invoke_index = self.param_count = 0
        self.current_tool_id = -1
        self.is_tool_call_started = self.current_tool_name_sent = self.header_sent = False
        self.in_param = self.in_function = self.json_started = self.json_closed = self._streaming_initialized = False
        self.current_function_name: str | None = None
        self.current_param_name: str | None = None
        self.current_param_value = self._last_current_text = ""
        self.accumulated_params: dict[str, Any] = {}
        self.prev_tool_call_arr.clear()
        self.streamed_args_for_tool.clear()
        self.streaming_request: ChatCompletionRequest | None = None
        self._emitted_content_pos: int | None = None
        self._pending_tail_start: int | None = None

    def flush_streaming_content(self) -> str | None:
        flushed = super().flush_streaming_content()
        self.streaming_request = None
        return flushed

    def _find_complete_invokes(self, text: str) -> list[tuple[str, str]]:
        return [
            (m.group(1), body)
            for m, body in scan_regex_tag_blocks(
                text, f"{self.dsml_start_check}invoke", _INVOKE_OPEN_RE, self.invoke_end_token
            )
        ]

    def _parse_invoke_params_with_flags(self, invoke_str: str) -> tuple[dict[str, str], dict[str, str]]:
        params, flags = {}, {}
        for m, body in scan_regex_tag_blocks(
            invoke_str, f"{self.dsml_start_check}parameter", _PARAM_OPEN_RE, self.parameter_end_token
        ):
            params[m.group(1)], flags[m.group(1)] = body, m.group(2)
        return params, flags

    def _convert_param_value(self, value: str, param_type: str, *, allow_null: bool = True) -> Any:
        return coerce_scalar_param(
            value,
            param_type,
            allow_null=allow_null,
            bool_true=("true", "1"),
            bool_false=(),
            strict_bool=False,
            fallback_json=True,
        )

    def _convert_union_param(
        self, value: str, lower_types: list[str], allows_null: bool, string_flag: str | None
    ) -> Any:
        has_string = any(k in _STRING_SCHEMA_TYPES for k in lower_types)
        if string_flag == "true" and has_string:
            return value
        if string_flag == "false":
            if allows_null and value.strip().lower() == "null":
                return None
            if non_string := [k for k in lower_types if k != "null" and k not in _STRING_SCHEMA_TYPES]:
                for cand_type in non_string:
                    if cand_type in ("boolean", "bool") and value.strip().lower() not in ("true", "false", "1", "0"):
                        continue
                    if not isinstance(cand := self._convert_param_value(value, cand_type, allow_null=False), str):
                        return cand
                return value
            if has_string:
                return value
        if allows_null and value.strip().lower() == "null":
            return None
        first_non_null = next((k for k in lower_types if k != "null"), None)
        if isinstance(first_non_null, str):
            return (
                value
                if first_non_null in _STRING_SCHEMA_TYPES
                else self._convert_param_value(value, first_non_null, allow_null=allows_null)
            )
        return value

    def _convert_params_with_schema(
        self,
        function_name: str,
        param_dict: dict[str, str],
        request: ChatCompletionRequest | None,
        string_flags: dict[str, str],
    ) -> dict[str, Any]:
        param_config = lookup_tool_properties(function_name, request.tools if request else None)
        converted: dict[str, Any] = {}
        for name, value in param_dict.items():
            schema = param_config.get(name)
            param_type = schema.get("type") if isinstance(schema, dict) else None
            string_flag = string_flags.get(name)
            if isinstance(param_type, list) and (
                lower_types := [k.strip().lower() for k in param_type if isinstance(k, str)]
            ):
                allows_null = "null" in lower_types or (isinstance(schema, dict) and schema.get("nullable") is True)
                converted[name] = self._convert_union_param(value, lower_types, allows_null, string_flag)
            elif isinstance(param_type, str):
                converted[name] = (
                    value
                    if param_type.strip().lower() in _STRING_SCHEMA_TYPES
                    else self._convert_param_value(value, param_type)
                )
            elif string_flag == "false":
                try:
                    converted[name] = json.loads(value)
                except (ValueError, TypeError, RecursionError):
                    converted[name] = value
            else:
                converted[name] = value
        return converted

    def _parse_and_convert_invoke(
        self, invoke_name: str, invoke_body: str, request: ChatCompletionRequest | None
    ) -> tuple[dict[str, Any], str]:
        param_dict, string_flags = self._parse_invoke_params_with_flags(invoke_body)
        converted = self._convert_params_with_schema(invoke_name, param_dict, request, string_flags)
        return converted, json.dumps(converted, ensure_ascii=False)

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from complete DSML model output."""
        if self.tool_call_start_token not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            spans, *_ = scan_delimited_spans(model_output, self.tool_call_start_token, self.tool_call_end_token, 0)
            tool_calls = [
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=name, arguments=self._parse_and_convert_invoke(name, invoke_body, request)[1]
                    ),
                )
                for body, closed in spans
                if closed
                for name, invoke_body in self._find_complete_invokes(body)
            ]
            if not tool_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            first_idx = model_output.find(self.tool_call_start_token)
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=model_output[:first_idx] if first_idx > 0 else None
            )
        except Exception:
            logger.exception("Error extracting tool calls")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _update_active_section_state(self, active: str) -> None:
        invoke_start = active.rfind(f"{self.dsml_start_check}invoke")
        self.in_function = invoke_start > active.rfind(self.invoke_end_token)
        if invoke_start < 0:
            self.in_param = False
            return
        invoke_text = active[invoke_start:]
        name_match = _INVOKE_PARTIAL_RE.match(invoke_text)
        self.current_function_name = name_match.group(1) if name_match else None
        self.param_count = len(self._parse_invoke_params_with_flags(invoke_text)[0])
        param_start = invoke_text.rfind(self.parameter_prefix)
        self.in_param = param_start > invoke_text.rfind(self.parameter_end_token)
        self.current_param_name, self.current_param_value = None, ""
        if param_start >= 0:
            param_text = invoke_text[param_start:]
            param_match = _PARAM_PARTIAL_RE.match(param_text)
            self.current_param_name = param_match.group(1) if param_match else None
            _, sep, val_text = param_text.partition(">")
            if sep:
                self.current_param_value = val_text.split(self.parameter_end_token, 1)[0]
            self.param_count += int(self.in_param)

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
        """Extract DSML tool calls incrementally during streaming."""
        del previous_token_ids, current_token_ids
        if not previous_text:
            self._reset_streaming_state()
            self._emitted_content_pos = 0
        elif self._emitted_content_pos is None:
            self._emitted_content_pos = len(previous_text)

        self._streaming_initialized, self.streaming_request, self._last_current_text = True, request, current_text
        spans, visible_parts, _, self._pending_tail_start, is_open_section = scan_delimited_spans(
            current_text, self.tool_call_start_token, self.tool_call_end_token, 0
        )
        content_text, self._emitted_content_pos = collect_visible_segments(
            current_text, visible_parts, self._emitted_content_pos or 0
        )
        self.is_tool_call_started, self.json_started, self.json_closed = (
            is_open_section,
            bool(spans),
            bool(spans) and not is_open_section,
        )
        if not spans:
            return DeltaMessage(content=content_text) if content_text else None

        self._update_active_section_state(spans[-1][0])
        try:
            complete_invokes = [item for body, _ in spans for item in self._find_complete_invokes(body)]
            deltas: list[DeltaToolCall] = []
            while len(complete_invokes) > self.current_tool_index:
                invoke_name, invoke_body = complete_invokes[self.current_tool_index]
                converted, args_json = self._parse_and_convert_invoke(invoke_name, invoke_body, request)
                idx, self.current_tool_index = self.current_tool_index, self.current_tool_index + 1
                self.prev_tool_call_arr.append({"name": invoke_name, "arguments": converted})
                self.streamed_args_for_tool.append(args_json)
                self.current_tool_id, self.invoke_index, self.accumulated_params = idx, idx, converted
                self.header_sent = self.current_tool_name_sent = True
                deltas.append(
                    DeltaToolCall(
                        index=idx,
                        id=generate_xml_tool_call_id(),
                        function=DeltaFunctionCall(name=invoke_name, arguments=args_json),
                        type="function",
                    )
                )
        except Exception:
            self.failed_count += 1
            logger.exception("Error extracting streaming DSML tool calls")
            return None

        if (msg := build_delta_message(content_text, deltas)) is not None:
            return msg
        return DeltaMessage(content="") if (not delta_text and delta_token_ids and self.prev_tool_call_arr) else None
