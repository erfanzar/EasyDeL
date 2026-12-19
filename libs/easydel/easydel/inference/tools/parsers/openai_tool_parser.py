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

"""OpenAI-style tool call parser for bare JSON and markdown fenced JSON blocks."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, ExtractedToolCallInformation, ToolCall
from ..abstract_tool import ToolParserManager
from ..utils import is_complete_json, trailing_prefix_len
from ._engine import RAW_JSON_ERRORS
from ._json_engine import FencedJsonToolParser, build_json_tool_calls, normalize_call_dict


def _normalize_single_call(
    item: object, *, partial_item: object | None = None, allow_missing_args: bool = False
) -> dict | None:
    return normalize_call_dict(
        item,
        partial_item=partial_item,
        accept_parameters=True,
        allow_missing_args=allow_missing_args,
        accept_function_wrapper=True,
    )


@ToolParserManager.register_module("openai")  # pyright: ignore[reportUntypedClassDecorator]
class OpenAIToolParser(FencedJsonToolParser):
    """Best-effort OpenAI-style JSON / code-fenced JSON tool call parser."""

    _json_block_re = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.MULTILINE)

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the OpenAI tool parser."""
        super().__init__(tokenizer)
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_fenced_state()

    def get_tool_machinery_hints(self) -> Sequence[str]:
        """Engage streaming tool machinery on ``[``, ``{``, and fenced `` ``` `` blocks."""
        return tuple(dict.fromkeys((*super().get_tool_machinery_hints(), "[", "{", "```")))

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        """Return True only while buffering a potential JSON/fenced tool call."""
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call
        stripped = current_text.lstrip()
        if stripped.startswith(("{", "[")):
            return not is_complete_json(stripped)
        return current_text.count("```") % 2 == 1 or trailing_prefix_len(current_text, "```") > 0

    def flush_streaming_content(self) -> str:
        """Release withheld non-tool text at end-of-stream."""
        suppress = (not self._bare_decided_plain and self._emitted_tool_call) or (
            self._active_wrapper == "```" and self._current_wrapper_emitted
        )
        return self._flush_fenced_content(suppress=suppress)

    @staticmethod
    def _normalize_tool_call_objects(
        obj: object, *, partial_obj: object | None = None, allow_missing_args: bool = False
    ) -> list[dict]:
        """Normalize OpenAI JSON structures into ``[{"name": ..., "arguments": ...}]``."""
        if isinstance(obj, dict):
            if isinstance(obj.get("tool_calls"), list):
                p_list = (
                    partial_obj.get("tool_calls")
                    if isinstance(partial_obj, dict) and isinstance(partial_obj.get("tool_calls"), list)
                    else None
                )
                items = obj["tool_calls"]
            else:
                norm = _normalize_single_call(obj, partial_item=partial_obj, allow_missing_args=allow_missing_args)
                return [norm] if norm is not None else []
        elif isinstance(obj, list):
            items, p_list = obj, partial_obj if isinstance(partial_obj, list) else None
        else:
            return []
        return [
            norm
            for idx, item in enumerate(items)
            if (
                norm := _normalize_single_call(
                    item,
                    partial_item=p_list[idx] if p_list is not None and idx < len(p_list) else None,
                    allow_missing_args=allow_missing_args,
                )
            )
            is not None
        ]

    def _normalize_streaming_obj(self, safe_obj: object, partial_obj: object, complete: bool) -> list[dict]:
        return self._normalize_tool_call_objects(safe_obj, partial_obj=partial_obj, allow_missing_args=complete)

    @classmethod
    def _build_batch_tool_calls(cls, parsed: object) -> list[ToolCall]:
        return build_json_tool_calls(cls._normalize_tool_call_objects(parsed, allow_missing_args=True))

    @classmethod
    def _parse_json_calls(cls, text: str) -> list[ToolCall]:
        try:
            return cls._build_batch_tool_calls(json.loads(text.strip()))
        except (TypeError, *RAW_JSON_ERRORS):
            return []

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from bare JSON or fenced code blocks."""
        del request
        stripped = model_output.strip()
        if stripped.startswith(("{", "[")) and (tool_calls := self._parse_json_calls(stripped)):
            return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=None)
        all_tool_calls, content = self._extract_code_fences_batch(model_output, self._parse_json_calls)
        if all_tool_calls:
            return ExtractedToolCallInformation(tools_called=True, tool_calls=all_tool_calls, content=content)
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
