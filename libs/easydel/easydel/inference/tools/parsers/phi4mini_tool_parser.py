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

"""Phi-4 Mini JSON tool parser for ``functools[...]`` outputs."""

from __future__ import annotations

import re
from typing import Any

from transformers import PreTrainedTokenizerBase

from ...openai_api_modules import ChatCompletionRequest, DeltaToolCall, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ..utils import is_complete_json, trailing_prefix_len
from ._engine import decode_json_at, default_tool_call_id, parse_partial_json_pair
from ._json_engine import FencedJsonToolParser, build_json_tool_calls, is_incomplete_json_prefix, normalize_call_dict


def _normalize_phi4_calls(
    obj: Any, *, partial_obj: Any = None, default_empty_args: bool = False
) -> list[dict[str, Any]]:
    if not isinstance(obj, list):
        return []
    p_list = partial_obj if isinstance(partial_obj, list) else []
    return [
        norm
        for idx, item in enumerate(obj)
        if (
            norm := normalize_call_dict(
                item,
                partial_item=p_list[idx] if idx < len(p_list) else None,
                accept_parameters=True,
                allow_missing_args=default_empty_args,
                require_args_or_type=False,
            )
        )
        is not None
    ]


@ToolParserManager.register_module("phi4_mini_json")  # pyright: ignore[reportUntypedClassDecorator]
class Phi4MiniJsonToolParser(FencedJsonToolParser):
    """Tool call parser for Phi-4-mini ``functools[...]`` outputs."""

    _ALLOW_BARE_JSON = False
    _SCAN_MARKERS = ("functools[",)

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Initialize the Phi-4 Mini JSON tool parser."""
        super().__init__(tokenizer)
        self.bot_token: str = "functools["
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_fenced_state()

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        """Return True while inside an unclosed ``functools[...`` payload or partial prefix."""
        del delta_text
        if self._streaming_initialized:
            return (
                self._active_wrapper is not None or trailing_prefix_len(current_text[self._cursor :], self.bot_token) > 0
            )
        if (idx := current_text.find(self.bot_token)) != -1:
            return is_incomplete_json_prefix(current_text[idx + len("functools") :])
        return trailing_prefix_len(current_text, self.bot_token) > 0

    def flush_streaming_content(self) -> str:
        """Release withheld non-tool text at end-of-stream."""
        suppress = self._active_wrapper is not None and self._current_wrapper_emitted
        pending = self._flush_fenced_content(suppress=suppress)
        if not suppress:
            self._active_wrapper, self._current_wrapper_emitted = None, False
        return pending

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Phi-4 Mini tool calls from ``functools[...]``."""
        del request
        if not (match := re.search(r"functools\[", model_output)):
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            pair = decode_json_at(model_output, match.end() - 1)
            if pair is None or not isinstance(pair[0], list):
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            if not (normalized := _normalize_phi4_calls(pair[0], default_empty_args=True)):
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls(normalized, id_factory=lambda _: default_tool_call_id()),
                content=(model_output[: match.start()] + model_output[pair[1] :]) or None,
            )
        except Exception:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _step_extra_wrapper(self, current_text: str, content_parts: list[str], tool_deltas: list[DeltaToolCall]) -> bool:
        json_start = self._wrapper_body_start - 1
        json_slice = current_text[json_start:]
        if (pair := decode_json_at(json_slice, 0)) is not None:
            calls = _normalize_phi4_calls(pair[0], default_empty_args=True)
            self._finish_wrapper(calls, current_text, json_start + pair[1], content_parts, tool_deltas)
            return True

        partial_obj, safe_obj, malformed = parse_partial_json_pair(json_slice)
        if malformed or not isinstance(partial_obj, list):
            if not self._current_wrapper_emitted:
                content_parts.append(current_text[self._wrapper_start : json_start + 1])
                self._active_wrapper, self._current_wrapper_emitted, self._buffering_tool_call = None, False, False
                self._cursor = json_start + 1
                return True
            return False

        if calls := _normalize_phi4_calls(
            safe_obj, partial_obj=partial_obj, default_empty_args=is_complete_json(json_slice.strip())
        ):
            deltas = self._emit_combined_calls(calls, complete=False)
            self._current_wrapper_emitted = self._current_wrapper_emitted or bool(deltas)
            tool_deltas.extend(deltas)
        return False
