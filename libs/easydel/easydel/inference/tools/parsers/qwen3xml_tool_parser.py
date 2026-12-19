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

"""Qwen3 XML tool parser supporting both ``<function=name>`` and ``<function name="name">``."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ._schema_params import get_arguments_config
from ._xml_engine import (
    find_tag_skipping_xml_params,
    generate_xml_tool_call_id,
    iter_xml_parameters,
    safe_convert_param_value,
)
from .qwen3coder_tool_parser import Qwen3CoderToolParser

_PARAM_OPEN_RE = re.compile(r"<parameter(?:=([^<>\s]+)|\s+name=\"([^\"<>]+)\"|\s+name='([^'<>]+)')\s*>", re.DOTALL)
_POSSIBLE_FN_OPEN_RE = re.compile(
    r"<function=(?:[^<>\s]+[^\S\r\n]*)?|<function\s+(?:n|na|nam|name|name=(?:\"[^\"<>]*(?:\"[^\S]*|)|'[^'<>]*(?:'[^\S]*|))?)?"
)


def _find_xml_function_close(text: str, start_after_open: int, limit: int, *, env_end: str | None = None) -> int:
    return find_tag_skipping_xml_params(
        text,
        "</function>",
        start_after_open,
        limit,
        param_end="</parameter>",
        func_end="</function>",
        env_end=env_end,
        param_open_re=_PARAM_OPEN_RE,
    )


@ToolParserManager.register_module(["qwen3_xml"])  # pyright: ignore[reportUntypedClassDecorator]
class Qwen3XMLToolParser(Qwen3CoderToolParser):
    """Qwen3 XML parser accepting both ``=`` and ``name="..."`` forms without vocab checks."""

    _require_vocab_tokens = False
    _retain_streaming_request = False
    _OPEN_PREFIXES = ("<tool_call>", "<function=", "<function ")

    def __init__(self, tokenizer):
        """Initialize the Qwen3 XML tool parser with attribute-style regexes."""
        super().__init__(tokenizer)
        self.function_start_regex = re.compile(
            r"<function(?:=([^<>\s]+)|\s+name=\"([^\"<>]+)\"|\s+name='([^'<>]+)')\s*>", re.DOTALL
        )

    def _open_markers(self) -> tuple[str, ...]:
        return self._OPEN_PREFIXES

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        return (*super().get_streaming_buffer_marker_pairs(), ("<function name=", self.function_end_token))

    def flush_streaming_content(self) -> str:
        """Release withheld prose or unconfirmed bare ``<function`` prefix at EOF."""
        suppress = (
            self._in_tool_wrapper
            or (self.in_function and self.function_start_regex.match(self.accumulated_text, self._cursor) is not None)
            or (not self.in_function and self.is_tool_call_started)
        )
        pending = self._flush_cursor(suppress=suppress)
        if not suppress:
            self.in_function = self.is_tool_call_started = False
        return pending

    def _iter_function_blocks(self, text: str) -> list[str]:
        blocks: list[str] = []
        pos, n = 0, len(text)
        while pos < n and (start_match := self.function_start_regex.search(text, pos)) is not None:
            if (
                close_idx := _find_xml_function_close(text, start_match.end(), n, env_end=self.tool_call_end_token)
            ) != -1:
                pos = close_idx + len(self.function_end_token)
                blocks.append(text[start_match.start() : pos])
                continue
            tc_close = text.find(self.tool_call_end_token, start_match.end())
            next_match = self.function_start_regex.search(text, start_match.end())
            if tc_close != -1 and (next_match is None or tc_close < next_match.start()):
                blocks.append(text[start_match.start() : tc_close])
                pos = tc_close + len(self.tool_call_end_token)
            else:
                pos = next_match.start() if next_match is not None else n
                blocks.append(text[start_match.start() : pos])
        return blocks

    def _parse_xml_function_call(self, function_block: str, tools) -> ToolCall | None:
        if (start_match := self.function_start_regex.search(function_block)) is None:
            return None
        if not (function_name := next((g for g in start_match.groups() if g), None)):
            return None
        params_text = function_block[start_match.end() :]
        for suffix in (self.function_end_token, self.tool_call_end_token):
            if params_text.endswith(suffix):
                params_text = params_text[: -len(suffix)]
                break
        param_config = get_arguments_config(function_name, tools)
        param_dict = {
            pname: safe_convert_param_value(pval, pname, param_config, function_name)
            for pname, pval in iter_xml_parameters(
                params_text,
                param_end=self.parameter_end_token,
                param_open_re=_PARAM_OPEN_RE,
                func_end=self.function_end_token,
                env_end=self.tool_call_end_token,
            )
        }
        return ToolCall(
            type="function",
            function=FunctionCall(name=function_name, arguments=json.dumps(param_dict, ensure_ascii=False)),
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Qwen3 XML tool calls from complete output."""
        if "<function" not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tools = request.tools if request else None
            valid_calls = [
                tc
                for b in self._iter_function_blocks(model_output)
                if (tc := self._parse_xml_function_call(b, tools)) is not None
            ]
            if not valid_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            first_fn = self.function_start_regex.search(model_output)
            content_idx = (
                first_fn.start()
                if first_fn is not None
                else min((i for p in self._OPEN_PREFIXES if (i := model_output.find(p)) >= 0), default=0)
            )
            prefix = model_output[:content_idx].rstrip()
            if prefix.endswith(self.tool_call_start_token):
                content_idx = len(prefix) - len(self.tool_call_start_token)
            return self._build_batch_result(model_output, valid_calls, content_idx)
        except Exception:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _enter_bare_function(
        self, current_text: str, start_idx: int, content_parts: list[str], tool_deltas: list[DeltaToolCall]
    ) -> bool:
        del current_text, content_parts, tool_deltas
        self.in_function, self._cursor = True, start_idx
        return True

    def _step_in_wrapper(self, current_text: str, tool_deltas: list[DeltaToolCall]) -> bool:
        del tool_deltas
        fn_match = self.function_start_regex.search(current_text, self._cursor)
        tc_end = current_text.find(self.tool_call_end_token, self._cursor)
        if tc_end != -1 and (fn_match is None or tc_end < fn_match.start()):
            self._in_tool_wrapper = self.is_tool_call_started = False
            self._cursor = tc_end + len(self.tool_call_end_token)
            return True
        if fn_match is None:
            return False
        self.in_function, self._cursor = True, fn_match.start()
        return True

    def _step_open_function(
        self,
        current_text: str,
        content_parts: list[str],
        tool_deltas: list[DeltaToolCall],
        request: ChatCompletionRequest | None,
    ) -> bool:
        if (start_match := self.function_start_regex.match(current_text, self._cursor)) is None:
            tail = current_text[self._cursor :]
            if _POSSIBLE_FN_OPEN_RE.fullmatch(tail) is not None:
                return False
            advance = 9 if tail.startswith("<function") else 1
            self.in_function = False
            if not self._in_tool_wrapper:
                self.is_tool_call_started = False
                content_parts.append(current_text[self._cursor : self._cursor + advance])
            self._cursor += advance
            return True

        tc_end = current_text.find(self.tool_call_end_token, start_match.end()) if self._in_tool_wrapper else -1
        close_idx = _find_xml_function_close(
            current_text,
            start_match.end(),
            tc_end if tc_end != -1 else len(current_text),
            env_end=self.tool_call_end_token if self._in_tool_wrapper else None,
        )
        if close_idx != -1:
            block_end = close_idx + len(self.function_end_token)
        elif tc_end != -1:
            block_end = tc_end
        else:
            return False

        if (
            parsed_tool := self._parse_xml_function_call(
                current_text[start_match.start() : block_end], request.tools if request else None
            )
        ) is not None:
            tool_idx, self.current_tool_index = self.current_tool_index, self.current_tool_index + 1
            tool_deltas.append(
                DeltaToolCall(
                    index=tool_idx,
                    id=generate_xml_tool_call_id(),
                    function=DeltaFunctionCall(name=parsed_tool.function.name, arguments=parsed_tool.function.arguments),
                    type="function",
                )
            )
            self.prev_tool_call_arr.append(
                {"name": parsed_tool.function.name, "arguments": parsed_tool.function.arguments}
            )
            self.streamed_args_for_tool.append(parsed_tool.function.arguments)

        self.in_function, self._cursor = False, block_end
        if not self._in_tool_wrapper:
            self.is_tool_call_started = False
        return True

    def _empty_delta_token_check(self, current_text: str, delta_token_ids: Sequence[int]) -> DeltaMessage | None:
        del current_text
        return DeltaMessage(content="") if (delta_token_ids and self.prev_tool_call_arr) else None
