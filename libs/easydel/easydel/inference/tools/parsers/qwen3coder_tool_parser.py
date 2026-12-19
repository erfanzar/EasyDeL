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

"""Qwen3 Coder tool parser for ``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``."""

from __future__ import annotations

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, ExtractedToolCallInformation, ToolCall, ToolDefinition
from ..abstract_tool import ToolParserManager
from ._xml_engine import XmlFunctionStreamParser

logger = get_logger(__name__)


@ToolParserManager.register_module(["qwen3_coder"])  # pyright: ignore[reportUntypedClassDecorator]
class Qwen3CoderToolParser(XmlFunctionStreamParser):
    """Tool parser for Qwen3 Coder wrapped and bare ``<function=...>`` XML calls."""

    _require_vocab_tokens: bool = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize markers, compatibility regexes, and vocab token IDs."""
        super().__init__(tokenizer)
        self._init_xml_tokens(
            start_token="<tool_call>",
            end_token="</tool_call>",
            func_prefix="<function=",
            func_end="</function>",
            param_prefix="<parameter=",
            param_end="</parameter>",
            require_vocab=self._require_vocab_tokens,
            vocab_error="Qwen3 XML Tool parser could not locate tool call start/end tokens in the tokenizer!",
        )

    def flush_streaming_content(self) -> str:
        suppress = self._in_tool_wrapper or self.in_function
        pending = self._flush_cursor(suppress=suppress)
        if not suppress:
            self.is_tool_call_started = False
        return pending

    def _parse_xml_function_call(self, function_call_str: str, tools: list[ToolDefinition] | None) -> ToolCall | None:
        return self._parse_tagged_function_call(
            function_call_str, tools, param_prefix=self.parameter_prefix, param_end=self.parameter_end_token
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Qwen3 Coder XML tool calls from complete model output."""
        if self.tool_call_prefix not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tools = request.tools if request else None
            valid_calls = [
                tc
                for name, params, _ in self._extract_xml_functions(
                    model_output,
                    prefix=self.tool_call_prefix,
                    func_end=self.function_end_token,
                    param_prefix=self.parameter_prefix,
                    param_end=self.parameter_end_token,
                    env_end=self.tool_call_end_token,
                )
                if (tc := self._parse_xml_function_call(f"{name}>{params}", tools)) is not None
            ]
            if not valid_calls:
                tc_idx = model_output.find(self.tool_call_start_token)
                return ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=(model_output[:tc_idx] or None) if tc_idx != -1 else model_output,
                )
            markers = [
                i
                for i in (model_output.find(self.tool_call_start_token), model_output.find(self.tool_call_prefix))
                if i >= 0
            ]
            return self._build_batch_result(model_output, valid_calls, min(markers) if markers else 0)
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
