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

"""MiniMax M2 tool parser for ``<minimax:tool_call><invoke name=...><parameter name=...>``."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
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
from ._schema_params import lookup_tool_properties
from ._xml_engine import (
    XmlFunctionStreamParser,
    convert_param_with_schema_types,
    extract_quoted_name,
    extract_schema_types,
    strip_param_newlines,
)

logger = get_logger(__name__)

_INVOKE_RE = re.compile(r"<invoke name=(.*?)</invoke>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter name=([^>]+)>(.*?)</parameter>", re.DOTALL)


@ToolParserManager.register_module("minimax_m2")  # pyright: ignore[reportUntypedClassDecorator]
class MinimaxM2ToolParser(XmlFunctionStreamParser):
    """Tool parser for MiniMax M2 ``<minimax:tool_call>`` XML invocations."""

    _allow_bare_functions = False
    _unquote_names = True
    _validate_func_name = False
    _wait_for_body_activity = False
    _eager_open_brace = True
    _skip_params_on_close = False

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize markers, compatibility regexes, and validate vocab tokens."""
        super().__init__(tokenizer)
        self._init_xml_tokens(
            start_token="<minimax:tool_call>",
            end_token="</minimax:tool_call>",
            func_prefix="<invoke name=",
            func_end="</invoke>",
            param_prefix="<parameter name=",
            param_end="</parameter>",
            vocab_error="MiniMax M2 Tool parser could not locate tool call start/end tokens in the tokenizer!",
        )
        self.invoke_start_prefix, self.invoke_end_token = self.tool_call_prefix, self.function_end_token

    def _reset_streaming_state(self) -> None:
        super()._reset_streaming_state()
        self.invoke_index: int = 0

    def _on_function_opened(self) -> None:
        self.invoke_index = self.current_tool_index

    def flush_streaming_content(self) -> str:
        return self._flush_cursor(suppress=self._in_tool_wrapper)

    def _lookup_stream_param_config(self, func_name: str, tools: list[ToolDefinition] | None) -> dict:
        return lookup_tool_properties(func_name, tools)

    def _coerce(self, value: str, param_name: str, param_config: dict) -> Any:
        return convert_param_with_schema_types(value, extract_schema_types(param_config.get(param_name)))

    def _stream_param_coerce_fn(self) -> Callable[[str, str, dict], Any] | None:
        return self._coerce

    def _parse_single_invoke(self, invoke_str: str, tools: list | None) -> ToolCall | None:
        if (gt_idx := invoke_str.find(">")) == -1 or gt_idx == 0:
            return None
        function_name = extract_quoted_name(invoke_str[:gt_idx])
        param_config = lookup_tool_properties(function_name, tools)
        param_dict = {
            (pname := extract_quoted_name(raw_name)): self._coerce(strip_param_newlines(raw_val), pname, param_config)
            for raw_name, raw_val in _PARAM_RE.findall(invoke_str[gt_idx + 1 :])
        }
        return ToolCall(
            type="function",
            function=FunctionCall(name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False)),
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract MiniMax M2 XML tool calls from complete output."""
        if self.tool_call_start_token not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tools = request.tools if request else None
            tool_calls = [
                tc
                for block in self.tool_call_complete_regex.findall(model_output)
                for inv in _INVOKE_RE.findall(block)
                if (tc := self._parse_single_invoke(inv, tools)) is not None
            ]
            if not tool_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return self._build_batch_result(model_output, tool_calls, model_output.find(self.tool_call_start_token))
        except Exception:
            logger.exception("Error extracting tool calls")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
