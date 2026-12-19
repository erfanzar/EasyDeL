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

"""Gemma 4 tool parser for ``<|tool_call>call:fn{key:<|"|>val<|"|>}<tool_call|>``."""

from __future__ import annotations

import json

from ..abstract_tool import ToolParserManager
from ..utils import stable_json_stream_prefix
from ._gemma_engine import (
    STRING_DELIM,
    GemmaEscapeToolParser,
    parse_gemma4_args,
    parse_gemma4_array,
)

TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
_parse_gemma4_args = parse_gemma4_args
_parse_gemma4_array = parse_gemma4_array


@ToolParserManager.register_module("gemma4")  # pyright: ignore[reportUntypedClassDecorator]
class Gemma4ToolParser(GemmaEscapeToolParser):
    """Parse Gemma 4 ``<|tool_call>call:...<tool_call|>`` tool invocations."""

    tool_call_start_token = TOOL_CALL_START
    tool_call_end_token = TOOL_CALL_END
    escape_tokens = (STRING_DELIM,)
    require_closed_in_batch = True
    emit_empty_args_on_first = True

    def _parse_complete_args(self, args_str: str, func_name: str, tools: list | None) -> dict:
        del func_name, tools
        return parse_gemma4_args(args_str, partial=False)

    def _parse_open_args_prefix(
        self, args_part: str, func_name: str, tools: list | None
    ) -> tuple[str | None, dict | None]:
        del func_name, tools
        try:
            current_args = parse_gemma4_args(args_part, partial=True)
        except Exception:
            return None, None
        if not current_args:
            return None, None
        safe_json = stable_json_stream_prefix(json.dumps(current_args, ensure_ascii=False))
        while safe_json and safe_json[-1] in ("}", '"', "]", "<", "|", "\\", ">"):
            safe_json = safe_json[:-1]
        return (safe_json or None), current_args
