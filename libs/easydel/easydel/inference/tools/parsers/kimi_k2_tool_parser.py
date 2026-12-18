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

"""Kimi K2 tool parser for ``<|tool_calls_section_begin|>`` sectioned calls."""

from __future__ import annotations

import re

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import FunctionCall, ToolCall
from ..abstract_tool import ToolParserManager
from ..utils import stable_json_stream_prefix, strip_trailing_partial_marker
from ._sectioned import SectionedCallToolParser

_KIMI_CALL_HEADER_RE = re.compile(r"\s*(?P<tool_call_id>[^<>\s]+:\d+)\s*<\|tool_call_argument_begin\|>")


@ToolParserManager.register_module(["kimi_k2"])  # pyright: ignore[reportUntypedClassDecorator]
class KimiK2ToolParser(SectionedCallToolParser):
    """Tool parser for Kimi K2 hierarchical sectioned ``namespace.fn:id`` calls."""

    tool_calls_start_token = "<|tool_calls_section_begin|>"
    tool_calls_end_token = "<|tool_calls_section_end|>"
    tool_call_start_token = "<|tool_call_begin|>"
    tool_call_end_token = "<|tool_call_end|>"
    parser_label = "Kimi-K2"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Kimi K2 tool parser and compatibility regexes."""
        super().__init__(tokenizer)
        self.tool_call_regex = re.compile(
            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[^<>\s]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>.*?)\s*<\|tool_call_end\|>",
            re.DOTALL,
        )
        self.stream_tool_call_portion_regex = re.compile(
            r"^\s*(?P<tool_call_id>[^<>\s]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>.*)",
            re.DOTALL,
        )
        self.stream_tool_call_name_regex = re.compile(r"^\s*(?P<tool_call_id>[^<>\s]+:\d+)\s+")

    @staticmethod
    def _parse_function_name(function_id: str) -> str:
        """Extract the function name from a Kimi K2 ``[namespace.]name[:digits]`` ID."""
        base = re.sub(r":\d+$", "", function_id)
        return base.split(".", 1)[1] if "." in base else base

    def _parse_batch_body(self, body: str) -> ToolCall | None:
        if (header_match := _KIMI_CALL_HEADER_RE.match(body)) is None:
            return None
        function_id = header_match.group("tool_call_id")
        return ToolCall(
            id=function_id,
            type="function",
            function=FunctionCall(
                name=self._parse_function_name(function_id), arguments=body[header_match.end() :].strip()
            ),
        )

    def _parse_stream_span(
        self, body: str, *, is_closed: bool
    ) -> tuple[str | None, str | None, str | None, dict | None]:
        if portion := self.stream_tool_call_portion_regex.match(body):
            tool_id = portion.group("tool_call_id")
            raw_args = portion.group("function_arguments")
            target_args = (
                raw_args.rstrip()
                if is_closed
                else stable_json_stream_prefix(
                    strip_trailing_partial_marker(raw_args, self.tool_call_end_token).rstrip()
                )
            )
        elif not is_closed and (name_match := self.stream_tool_call_name_regex.match(body)):
            tool_id, target_args = name_match.group("tool_call_id"), ""
        else:
            return None, None, None, None
        func_name = self._parse_function_name(tool_id)
        if not func_name or not tool_id:
            return None, None, None, None
        return func_name, target_args, tool_id, {"id": tool_id, "name": func_name, "arguments": target_args}
