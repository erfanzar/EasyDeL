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

"""Tool parser implementation for GigaChat3 ``function call{...}`` outputs."""

from __future__ import annotations

import re
from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ._engine import decode_json_at
from ._json_engine import PrefixJsonObjectToolParser, build_json_tool_calls, normalize_call_dict

REGEX_FUNCTION_CALL = re.compile(r"function call(?:<\|role_sep\|>)?\n?(\{.*)", re.DOTALL)
_REGEX_FUNCTION_CALL_HEADER = re.compile(r"function call(?:<\|role_sep\|>)?\n?(?=\{)")
_TRIGGER_WORD = "function call"
_FULL_TRIGGERS = (
    "function call{",
    "function call\n{",
    "function call<|role_sep|>{",
    "function call<|role_sep|>\n{",
)
NAME_REGEX = re.compile(r'"name"\s*:\s*"([^"]*)"', re.DOTALL)
ARGS_REGEX = re.compile(r'"arguments"\s*:\s*(.*)', re.DOTALL)


@ToolParserManager.register_module("gigachat3")  # pyright: ignore[reportUntypedClassDecorator]
class GigaChat3ToolParser(PrefixJsonObjectToolParser):
    """Tool parser for GigaChat3 ``function call<|role_sep|>{...}`` outputs."""

    allow_multiple_calls = False
    require_args_key_before_name = True
    flush_unemitted_tool_header = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the GigaChat3 tool parser."""
        super().__init__(tokenizer)
        self.trigger_start = "function call{"
        self._reset_streaming_state(0)

    def _reset_streaming_state(self, cursor: int = 0) -> None:
        self._init_prefix_obj_state(cursor)
        self.tool_name_sent, self.tool_id = False, None

    @property
    def tool_started(self) -> bool:
        return self._in_tool_mode

    @property
    def content_buffer(self) -> str:
        if self.tool_name_sent or self._all_done or not (self._in_tool_mode or self._pending_tail_start is not None):
            return ""
        return self._last_current_text[self._cursor :]

    def _hold_markers(self) -> Sequence[str]:
        return _FULL_TRIGGERS

    def _find_object_trigger(self, text: str, cursor: int) -> tuple[int, int, int] | None:
        if (m := _REGEX_FUNCTION_CALL_HEADER.search(text, cursor)) is None:
            return None
        return m.start(), m.end(), m.end()

    def _on_object_emitted(self, idx: int, obj: dict) -> None:
        self.tool_name_sent, self.tool_id = True, self._tool_call_ids[idx]
        self.prev_tool_call_arr[idx] = {"name": obj.get("name"), "arguments": self.streamed_args_for_tool[idx]}

    def get_tool_machinery_hints(self) -> Sequence[str]:
        return (_TRIGGER_WORD, *super().get_tool_machinery_hints())

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            return self._in_tool_mode or self._pending_tail_start is not None
        return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract a GigaChat3 ``function call`` JSON object."""
        del request
        for match in _REGEX_FUNCTION_CALL_HEADER.finditer(model_output):
            if (pair := decode_json_at(model_output, match.end())) is None or (
                norm := normalize_call_dict(pair[0])
            ) is None:
                continue
            prefix = model_output[: match.start()]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls([norm]),
                content=prefix.rstrip() if (prefix and prefix.strip()) else None,
            )
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
