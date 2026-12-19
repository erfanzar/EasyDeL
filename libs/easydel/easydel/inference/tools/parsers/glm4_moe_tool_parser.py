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

"""GLM-4 MoE tool parser for ``<tool_call>name\\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>``."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
    ToolDefinition,
)
from ..abstract_tool import ToolParserManager
from ..utils import consume_space, scan_delimited_spans
from ._engine import BufferedBlockToolParser
from ._schema_params import lookup_tool_properties

logger = get_logger(__name__)


def _deserialize_glm_value(value: str) -> Any:
    """Deserialize a non-string GLM argument via JSON then ``ast.literal_eval``."""
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(value)
        except Exception:
            continue
    return value


@ToolParserManager.register_module(["glm45", "glm-4.5"])  # pyright: ignore[reportUntypedClassDecorator]
class Glm4MoeModelToolParser(BufferedBlockToolParser):
    """Tool parser for GLM-4 MoE ``<tool_call>`` + ``<arg_key>``/``<arg_value>`` calls."""

    tool_call_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the GLM-4 MoE tool parser and compatibility regexes."""
        super().__init__(tokenizer)
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self._init_buffered_state()
        self.func_call_regex = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
        self.func_detail_regex = re.compile(r"<tool_call>([^\n]*)(?:\n(.*))?</tool_call>", re.DOTALL)
        self.func_arg_regex = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)

    def _extract_func_detail(self, block_body: str) -> tuple[str, str]:
        nl_idx = block_body.find("\n")
        return (block_body.strip(), "") if nl_idx == -1 else (block_body[:nl_idx].strip(), block_body[nl_idx + 1 :])

    @staticmethod
    def _extract_arg_pairs(tc_args: str) -> list[tuple[str, str]]:
        """Linearly extract ``<arg_key>...</arg_key>\\s*<arg_value>...</arg_value>`` pairs."""
        pairs: list[tuple[str, str]] = []
        pos = 0
        while (k_start := tc_args.find("<arg_key>", pos)) != -1:
            if (k_end := tc_args.find("</arg_key>", k_start + 9)) == -1:
                break
            after_k = consume_space(k_end + 10, tc_args)
            if not tc_args.startswith("<arg_value>", after_k):
                pos = k_end + 10
                continue
            if (v_end := tc_args.find("</arg_value>", after_k + 11)) == -1:
                break
            pairs.append((tc_args[k_start + 9 : k_end], tc_args[after_k + 11 : v_end]))
            pos = v_end + 12
        return pairs

    @staticmethod
    def _is_string_type(tool_name: str, arg_name: str, tools: list[ToolDefinition] | None) -> bool:
        prop = lookup_tool_properties(tool_name, tools).get(arg_name)
        return isinstance(prop, dict) and prop.get("type") == "string"

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract GLM-4 MoE tool calls from complete output."""
        try:
            spans, *_ = scan_delimited_spans(model_output, self.tool_call_start_token, self.tool_call_end_token, 0)
            tool_calls: list[ToolCall] = []
            for block_body, closed in spans:
                if not closed:
                    continue
                tc_name, tc_args = self._extract_func_detail(block_body)
                if not tc_name or self.tool_call_start_token in tc_name:
                    continue
                arg_dct = {
                    (k := key.strip()): (
                        v if self._is_string_type(tc_name, k, request.tools) else _deserialize_glm_value(v)
                    )
                    for key, value in self._extract_arg_pairs(tc_args)
                    for v in (value.strip(),)
                }
                tool_calls.append(
                    ToolCall(type="function", function=FunctionCall(name=tc_name, arguments=json.dumps(arg_dct)))
                )
        except Exception:
            logger.exception("Failed to extract tool call spec")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=model_output[: model_output.find(self.tool_calls_start_token)],
            )
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
