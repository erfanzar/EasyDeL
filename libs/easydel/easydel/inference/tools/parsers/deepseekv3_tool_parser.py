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

"""DeepSeek V3 tool parser for ``<｜tool▁calls▁begin｜>`` fenced JSON calls."""

from __future__ import annotations

import re

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import FunctionCall, ToolCall
from ..abstract_tool import ToolParserManager
from ..utils import stable_json_stream_prefix, strip_trailing_partial_marker
from ._sectioned import SectionedCallToolParser

_TRAILING_FENCE_RE = re.compile(r"\n```[ \t\r\n]*$")
_SEP_TOKEN = "<｜tool▁sep｜>"
_FENCE_OPEN = "\n```json\n"
_FENCE_CLOSE = "\n```"


@ToolParserManager.register_module("deepseek_v3")  # pyright: ignore[reportUntypedClassDecorator]
class DeepSeekV3ToolParser(SectionedCallToolParser):
    """Tool parser for DeepSeek V3 sectioned tool calls with ``json`` code fences."""

    tool_calls_start_token = "<｜tool▁calls▁begin｜>"
    tool_calls_end_token = "<｜tool▁calls▁end｜>"
    tool_call_start_token = "<｜tool▁call▁begin｜>"
    tool_call_end_token = "<｜tool▁call▁end｜>"
    parser_label = "DeepSeek-V3"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the DeepSeek V3 tool parser and regex patterns."""
        super().__init__(tokenizer)
        self.tool_call_regex = re.compile(
            r"<｜tool▁call▁begin｜>(?P<type>[^<\n]*)<｜tool▁sep｜>(?P<function_name>[^\n]*)\n```json\n(?P<function_arguments>.*?)\n```<｜tool▁call▁end｜>",
            re.DOTALL,
        )
        self._closed_call_body_regex = re.compile(
            r"^(?P<type>[^<\n]*)<｜tool▁sep｜>(?P<function_name>[^\n]*)\n```json\n(?P<function_arguments>.*?)\n```\s*$",
            re.DOTALL,
        )
        self.stream_tool_call_portion_regex = re.compile(
            r"(?P<type>[^<\n]*)<｜tool▁sep｜>(?P<function_name>[^\n]*)\n```json\n(?P<function_arguments>.*)",
            re.DOTALL,
        )
        self.stream_tool_call_name_regex = re.compile(r"(?P<type>[^<\n]*)<｜tool▁sep｜>(?P<function_name>[^\n]*)\n")

    def _parse_batch_body(self, body: str) -> ToolCall | None:
        sep_idx = body.find(_SEP_TOKEN)
        if sep_idx == -1:
            return None
        tool_type = body[:sep_idx]
        if "<" in tool_type or "\n" in tool_type:
            return None
        rest_start = sep_idx + len(_SEP_TOKEN)
        fence_idx = body.find(_FENCE_OPEN, rest_start)
        if fence_idx == -1 or not body.endswith(_FENCE_CLOSE):
            return None
        function_name = body[rest_start:fence_idx]
        args_start, args_end = fence_idx + len(_FENCE_OPEN), len(body) - len(_FENCE_CLOSE)
        if "\n" in function_name or args_start > args_end:
            return None
        return ToolCall(type=tool_type, function=FunctionCall(name=function_name, arguments=body[args_start:args_end]))

    def _parse_stream_span(
        self, body: str, *, is_closed: bool
    ) -> tuple[str | None, str | None, str | None, dict | None]:
        if is_closed:
            if not (match := self._closed_call_body_regex.match(body)):
                return None, None, None, None
            func_name, target_args = match.group("function_name"), match.group("function_arguments")
        elif portion := self.stream_tool_call_portion_regex.match(body):
            func_name = portion.group("function_name")
            cleaned = _TRAILING_FENCE_RE.sub(
                "", strip_trailing_partial_marker(portion.group("function_arguments"), self.tool_call_end_token)
            )
            target_args = stable_json_stream_prefix(strip_trailing_partial_marker(cleaned, _FENCE_CLOSE))
        elif name_match := self.stream_tool_call_name_regex.match(body):
            func_name, target_args = name_match.group("function_name"), ""
        else:
            return None, None, None, None
        return (
            (func_name, target_args, None, {"name": func_name, "arguments": target_args})
            if func_name
            else (None, None, None, None)
        )
