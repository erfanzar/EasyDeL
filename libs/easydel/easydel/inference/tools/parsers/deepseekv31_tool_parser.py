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

"""DeepSeek V3.1 tool parser for ``<｜tool▁call▁begin｜>name<｜tool▁sep｜>args`` calls."""

from __future__ import annotations

import re

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import FunctionCall, ToolCall
from ..abstract_tool import ToolParserManager
from ..utils import stable_json_stream_prefix, strip_trailing_partial_marker
from ._sectioned import SectionedCallToolParser

_SEP_TOKEN = "<｜tool▁sep｜>"


@ToolParserManager.register_module("deepseek_v31")  # pyright: ignore[reportUntypedClassDecorator]
class DeepSeekV31ToolParser(SectionedCallToolParser):
    """Tool parser for DeepSeek V3.1 sectioned tool calls without a type prefix."""

    tool_calls_start_token = "<｜tool▁calls▁begin｜>"
    tool_calls_end_token = "<｜tool▁calls▁end｜>"
    tool_call_start_token = "<｜tool▁call▁begin｜>"
    tool_call_end_token = "<｜tool▁call▁end｜>"
    parser_label = "DeepSeek-V3.1"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the DeepSeek V3.1 tool parser and compatibility regexes."""
        super().__init__(tokenizer)
        self.tool_call_regex = re.compile(
            r"<｜tool▁call▁begin｜>(?P<function_name>.*?)<｜tool▁sep｜>(?P<function_arguments>.*?)<｜tool▁call▁end｜>",
            re.DOTALL,
        )
        self.stream_tool_call_portion_regex = re.compile(
            r"(?P<function_name>.*?)<｜tool▁sep｜>(?P<function_arguments>.*)", re.DOTALL
        )
        self.stream_tool_call_name_regex = re.compile(r"(?P<function_name>.*?)<｜tool▁sep｜>", re.DOTALL)

    def _parse_batch_body(self, body: str) -> ToolCall | None:
        if (sep_idx := body.find(_SEP_TOKEN)) == -1:
            return None
        return ToolCall(
            type="function", function=FunctionCall(name=body[:sep_idx], arguments=body[sep_idx + len(_SEP_TOKEN) :])
        )

    def _parse_stream_span(
        self, body: str, *, is_closed: bool
    ) -> tuple[str | None, str | None, str | None, dict | None]:
        if (sep_idx := body.find(_SEP_TOKEN)) == -1 or not (func_name := body[:sep_idx]):
            return None, None, None, None
        raw_args = body[sep_idx + len(_SEP_TOKEN) :]
        target_args = (
            raw_args
            if is_closed
            else stable_json_stream_prefix(strip_trailing_partial_marker(raw_args, self.tool_call_end_token))
        )
        return func_name, target_args, None, {"name": func_name, "arguments": target_args}
