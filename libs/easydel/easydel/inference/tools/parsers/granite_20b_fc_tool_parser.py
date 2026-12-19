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

"""Granite 20B function-calling tool parser for ``<function_call>{...}`` outputs."""

from __future__ import annotations

import re

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ..utils import consume_space
from ._engine import decode_json_at
from ._json_engine import PrefixJsonObjectToolParser, build_json_tool_calls

logger = get_logger(__name__)


@ToolParserManager.register_module("granite-20b-fc")  # pyright: ignore[reportUntypedClassDecorator]
class Granite20bFCToolParser(PrefixJsonObjectToolParser):
    """Tool call parser for Granite 20B ``<function_call>{...}`` outputs."""

    allow_multiple_calls = True
    require_args_key_before_name = False
    flush_unemitted_tool_header = False

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Granite 20B FC tool parser."""
        super().__init__(tokenizer)
        self.bot_token = self.tool_start_token = "<function_call>"
        self.tool_call_regex = re.compile(r"<function_call>\s*")
        self._reset_streaming_state(0)
        self._emitted_content_pos = None

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_prefix_obj_state(emitted_pos)

    def _hold_markers(self) -> str:
        return self.bot_token

    def _find_object_trigger(self, text: str, cursor: int) -> tuple[int, int, int] | None:
        if (pos := text.find(self.bot_token, cursor)) == -1:
            return None
        return pos, pos + len(self.bot_token), -1

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call
        return self.bot_token in current_text or self._has_trailing_marker_prefix(current_text, (self.bot_token,))

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract sequential ``<function_call>{...}`` JSON objects."""
        del request
        if (first_pos := model_output.find(self.tool_start_token)) == -1:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            raw_calls, pos = [], first_pos
            while (marker_pos := model_output.find(self.bot_token, pos)) != -1:
                if (start_json := consume_space(marker_pos + len(self.bot_token), model_output)) >= len(model_output):
                    break
                if (pair := decode_json_at(model_output, start_json)) is None:
                    raise ValueError("Invalid JSON after <function_call>")
                obj, pos = pair
                if not isinstance(obj, dict) or "name" not in obj or "arguments" not in obj:
                    raise TypeError("Expected tool call dict with 'name' and 'arguments'")
                raw_calls.append(obj)
            if not raw_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=build_json_tool_calls(raw_calls), content=model_output[:first_pos] or None
            )
        except Exception as e:
            logger.error("Error in extracting tool call from response %s", e)
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
