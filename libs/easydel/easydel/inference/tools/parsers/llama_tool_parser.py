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

"""Llama 3.x and 4 JSON-format tool call parser."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]
from transformers import PreTrainedTokenizerBase

from ...openai_api_modules import ChatCompletionRequest, DeltaMessage, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ..utils import PARTIAL_JSON_ERRORS, consume_space, is_complete_json, partial_json_loads, trailing_prefix_len
from ._engine import (
    RAW_JSON_ERRORS,
    build_delta_message,
    decode_json_at,
    emit_prose_with_hold,
    init_cursor_stream,
    parse_partial_json_pair,
)
from ._json_engine import FencedJsonToolParser, build_json_tool_calls, normalize_call_dict


def _normalize_llama_obj(obj: object, *, partial_obj: object | None = None) -> dict | None:
    return normalize_call_dict(obj, partial_item=partial_obj, accept_parameters=True, allow_missing_args=False)


@ToolParserManager.register_module("llama3_json")
@ToolParserManager.register_module("llama4_json")  # pyright: ignore[reportUntypedClassDecorator]
class Llama3JsonToolParser(FencedJsonToolParser):
    """Tool call parser for Llama 3.x / 4 JSON function calling."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        """Initialize the Llama JSON tool parser."""
        super().__init__(tokenizer)
        self.bot_token = "<|python_tag|>"
        self.bot_token_id: int | None = None
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            if encoded := tokenizer.encode(self.bot_token, add_special_tokens=False):
                self.bot_token_id = encoded[0]
        self.tool_call_regex = re.compile(r"\{")
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_fenced_state()
        self._tool_mode = self._explicit_bot = False
        self._tool_payload_start = -1

    def get_tool_machinery_hints(self) -> Sequence[str]:
        return tuple(dict.fromkeys((*super().get_tool_machinery_hints(), "{")))

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call
        if self.bot_token in current_text or trailing_prefix_len(current_text, self.bot_token) > 0:
            return True
        stripped = current_text.lstrip()
        return stripped.startswith("{") and not is_complete_json(stripped)

    def flush_streaming_content(self) -> str:
        suppress = self._emitted_tool_call or self._explicit_bot
        pending = self._flush_fenced_content(suppress=suppress)
        if not suppress:
            self._tool_mode = False
        return pending

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from a complete Llama model response."""
        del request
        if "{" not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            normalized, first_obj_start, pos = [], None, model_output.find("{")
            while (idx := model_output.find("{", pos)) != -1:
                if (pair := decode_json_at(model_output, idx)) is None:
                    pos = idx + 1
                    continue
                obj, pos = pair
                if (norm := _normalize_llama_obj(obj)) is not None:
                    first_obj_start = idx if first_obj_start is None else first_obj_start
                    normalized.append(norm)
            if not normalized or first_obj_start is None:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            bot_idx = model_output.find(self.bot_token)
            content_end = bot_idx if (bot_idx != -1 and bot_idx < first_obj_start) else first_obj_start
            preamble = model_output[:content_end]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls(normalized),
                content=preamble if preamble.strip() else None,
            )
        except Exception:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    @staticmethod
    def _parse_streaming_payload(payload: str) -> tuple[list[dict], bool, int | None, bool]:
        decoder, calls, last_complete = json.JSONDecoder(), [], False
        pos, n = consume_space(0, payload), len(payload)
        while pos < n:
            if payload[pos] == ";":
                pos = consume_space(pos + 1, payload)
                continue
            if payload[pos] != "{":
                return ([], False, None, True) if not calls else (calls, last_complete, None, False)
            if (
                not calls
                and (after_brace := consume_space(pos + 1, payload)) < n
                and payload[after_brace] not in ('"', "}")
            ):
                return [], False, None, True
            try:
                obj, next_pos = decoder.raw_decode(payload, pos)
                if (norm := _normalize_llama_obj(obj)) is None:
                    return ([], True, next_pos, False) if not calls else (calls, last_complete, None, False)
                calls.append(norm)
                last_complete, pos = True, consume_space(next_pos, payload)
                if pos < n and payload[pos] == ";":
                    pos = consume_space(pos + 1, payload)
            except json.JSONDecodeError:
                tail = payload[pos:]
                partial_obj, safe_obj, malformed = parse_partial_json_pair(tail)
                if malformed:
                    if not calls:
                        return (
                            ([], True, len(payload), False)
                            if is_complete_json(tail.strip())
                            else ([], False, None, True)
                        )
                    break
                if (norm := _normalize_llama_obj(safe_obj, partial_obj=partial_obj)) is not None:
                    calls.append(norm)
                    last_complete = is_complete_json(tail.strip())
                break
            except RAW_JSON_ERRORS:
                return ([], False, None, True) if not calls else (calls, last_complete, None, False)
        return calls, last_complete, None, False

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        """Extract Llama JSON tool calls incrementally during streaming."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        init_cursor_stream(self, previous_text)
        self._accumulated_text = current_text
        content_parts: list[str] = []

        while not self._tool_mode:
            bot_idx, brace_idx = current_text.find(self.bot_token, self._cursor), current_text.find("{", self._cursor)
            if bot_idx != -1 and (brace_idx == -1 or bot_idx < brace_idx):
                if bot_idx > self._cursor:
                    content_parts.append(current_text[self._cursor : bot_idx])
                self._tool_mode = self._explicit_bot = self._buffering_tool_call = True
                self._tool_payload_start = self._cursor = bot_idx + len(self.bot_token)
                break
            if brace_idx != -1:
                if brace_idx > self._cursor:
                    content_parts.append(current_text[self._cursor : brace_idx])
                    self._cursor = brace_idx
                payload = current_text[brace_idx:]
                calls, last_complete, non_tool_end, malformed_start = self._parse_streaming_payload(payload)
                if non_tool_end is not None:
                    end_abs = brace_idx + non_tool_end
                    content_parts.append(current_text[brace_idx:end_abs])
                    self._cursor, self._buffering_tool_call = end_abs, False
                    continue
                if calls:
                    self._tool_mode, self._explicit_bot, self._tool_payload_start = True, False, brace_idx
                    self._buffering_tool_call = not last_complete
                    break
                if not malformed_start and "}" in payload:
                    try:
                        partial_json_loads(payload, Allow.ALL)
                    except PARTIAL_JSON_ERRORS:
                        malformed_start = True
                if malformed_start:
                    content_parts.append(current_text[brace_idx : brace_idx + 1])
                    self._cursor, self._buffering_tool_call = brace_idx + 1, False
                    continue
                self._buffering_tool_call = True
                break

            self._cursor, hold = emit_prose_with_hold(current_text, self._cursor, self.bot_token, content_parts)
            self._buffering_tool_call = hold > 0
            break

        deltas = []
        if self._tool_mode:
            calls, last_complete, non_tool_end, _ = self._parse_streaming_payload(
                current_text[self._tool_payload_start :]
            )
            if non_tool_end is not None and not self._emitted_tool_call and not self._explicit_bot:
                end_abs = self._tool_payload_start + non_tool_end
                content_parts.append(current_text[self._tool_payload_start : end_abs])
                self._cursor, self._tool_mode, self._buffering_tool_call = end_abs, False, False
            elif calls:
                deltas = self._emit_calls_delta(calls, complete=last_complete)
                self._buffering_tool_call = not last_complete
            else:
                self._buffering_tool_call = True

        return build_delta_message("".join(content_parts), deltas)
