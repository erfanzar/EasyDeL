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

"""Mistral model tool call parser for ``[TOOL_CALLS]`` arrays and v11+ calls."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from random import choices
from string import ascii_letters, digits

from eformer.loggings import get_logger
from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]
from pydantic import Field
from transformers import AutoTokenizer as AnyTokenizer

try:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # pyright: ignore[reportMissingImports]
except ImportError:
    MistralTokenizer = None

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ..utils import PARTIAL_JSON_ERRORS, consume_space, is_complete_json, partial_json_loads
from ._engine import (
    RAW_JSON_ERRORS,
    SpanStreamingToolParser,
    build_delta_message,
    decode_json_at,
    disable_skip_special_tokens,
    emit_prose_with_hold,
    init_cursor_stream,
)
from ._json_engine import (
    build_json_tool_calls,
    emit_json_array_slots,
    is_incomplete_json_prefix,
    parse_streaming_json_array,
)

logger = get_logger(__name__)

ALPHANUMERIC = ascii_letters + digits
_V11_FN_HEAD_RE = re.compile(r"([a-zA-Z0-9_.-]+)\s*(?=\{)")
_V11_FN_PARTIAL_RE = re.compile(r"^[a-zA-Z0-9_.-]+\s*$")


class MistralToolCall(ToolCall):
    """Specialized ``ToolCall`` with 9-character alphanumeric Mistral IDs."""

    id: str = Field(default_factory=lambda: MistralToolCall.generate_random_id())

    @staticmethod
    def generate_random_id() -> str:
        return "".join(choices(ALPHANUMERIC, k=9))

    @staticmethod
    def is_valid_id(id: str) -> bool:  # noqa: A002
        return id.isalnum() and len(id) == 9


@ToolParserManager.register_module("mistral")  # pyright: ignore[reportUntypedClassDecorator]
class MistralToolParser(SpanStreamingToolParser):
    """Tool call parser for Mistral models (``[TOOL_CALLS][...]`` and v11+ ``fn{...}``)."""

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Mistral tool parser."""
        super().__init__(tokenizer)
        self.bot_token = "[TOOL_CALLS]"
        self.bot_token_id = self.vocab.get(self.bot_token)
        self.tool_call_regex = re.compile(r"\[[\s\S]*\]", re.DOTALL)
        is_v11 = bool(
            MistralTokenizer
            and isinstance(self.model_tokenizer, MistralTokenizer)
            and self.model_tokenizer.version >= 11
        )
        self.fn_name_regex = _V11_FN_HEAD_RE if is_v11 else None
        if self.bot_token_id is None:
            raise RuntimeError("Mistral Tool Parser could not locate the tool call token in the tokenizer!")
        self._reset_streaming_state()

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)
        self._stream_content_sent, self._accumulated_text, self._tool_block_start = 0, "", -1
        self._buffering_tool_call = self._in_tool_block = self._tool_payload_completed = self._emitted_tool_call = False

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call or self._has_trailing_marker_prefix(
                current_text[self._stream_content_sent :], (self.bot_token,)
            )
        if (bot_idx := current_text.find(self.bot_token)) != -1:
            after = current_text[bot_idx + len(self.bot_token) :].lstrip()
            if not after:
                return True
            if after.startswith("["):
                return is_incomplete_json_prefix(after)
            if _V11_FN_HEAD_RE.match(after) is not None:
                v11 = self._parse_v11_calls(after, partial_flags=Allow.ALL)
                return True if v11 is None else not (bool(v11[0]) and all(v11[1]))
            return _V11_FN_PARTIAL_RE.fullmatch(after) is not None
        return self._has_trailing_marker_prefix(current_text, (self.bot_token,))

    def flush_streaming_content(self) -> str:
        pending = (
            ""
            if (self._emitted_tool_call or self._in_tool_block)
            else self._accumulated_text[self._stream_content_sent :]
        )
        self._accumulated_text, self._stream_content_sent, self._buffering_tool_call = "", 0, False
        return pending

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        if MistralTokenizer is None or not isinstance(self.model_tokenizer, MistralTokenizer):
            return disable_skip_special_tokens(request)
        return request

    def _parse_v11_calls(self, text: str, *, partial_flags: Allow | None = None) -> tuple[list[dict], list[bool]] | None:
        decoder, calls, complete_flags, pos, n = json.JSONDecoder(), [], [], 0, len(text)
        while (pos := consume_space(pos, text)) < n:
            if text[pos] == ",":
                pos += 1
                continue
            if text.startswith(self.bot_token, pos):
                pos += len(self.bot_token)
                continue
            if (match := _V11_FN_HEAD_RE.match(text, pos)) is None:
                return None if (partial_flags is not None and not calls) else (calls, complete_flags)
            fn_name, json_start = match.group(1), match.end()
            try:
                args_obj, pos = decoder.raw_decode(text, json_start)
                calls.append({"name": fn_name, "arguments": args_obj})
                complete_flags.append(True)
            except json.JSONDecodeError:
                if partial_flags is None:
                    break
                tail = text[json_start:]
                try:
                    args_obj, _ = partial_json_loads(tail, partial_flags)
                    calls.append({"name": fn_name, "arguments": args_obj})
                    complete_flags.append(is_complete_json(tail.strip()))
                except PARTIAL_JSON_ERRORS:
                    calls.append({"name": fn_name})
                    complete_flags.append(False)
                break
            except RAW_JSON_ERRORS:
                break
        return calls, complete_flags

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from a complete Mistral model response."""
        del request
        if self.bot_token not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        content, after_bot = model_output.split(self.bot_token, 1)
        tool_content = after_bot.strip()
        try:
            raw_arr: list[dict] = []
            if tool_content.startswith("[") and (pair := decode_json_at(tool_content, 0)) and isinstance(pair[0], list):
                raw_arr = pair[0]
            elif self.fn_name_regex is not None or _V11_FN_HEAD_RE.match(tool_content) is not None:
                parsed_v11 = self._parse_v11_calls(tool_content)
                raw_arr = parsed_v11[0] if parsed_v11 is not None else []
            elif (
                (b_idx := tool_content.find("[")) != -1
                and (pair := decode_json_at(tool_content, b_idx))
                and isinstance(pair[0], list)
            ):
                raw_arr = pair[0]
            valid = [
                {"name": item["name"], "arguments": item.get("arguments", {})}
                for item in raw_arr
                if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]
            ]
            if not valid:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls(valid, tool_call_cls=MistralToolCall),
                content=content or None,
            )
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _release_marker(self, current_text: str, emit_end: int, content_parts: list[str]) -> bool:
        if self._emitted_tool_call:
            self._buffering_tool_call = False
            return False
        content_parts.append(current_text[self._stream_content_sent : emit_end])
        self._stream_content_sent = emit_end
        self._in_tool_block, self._buffering_tool_call, self._tool_block_start = False, False, -1
        return True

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
        """Extract Mistral tool calls incrementally during streaming."""
        del delta_text, previous_token_ids, current_token_ids, request
        init_cursor_stream(self, previous_text, cursor_attr="_stream_content_sent")
        self._accumulated_text = current_text
        if self._tool_payload_completed:
            self._buffering_tool_call, self._stream_content_sent = False, len(current_text)
            return None

        content_parts: list[str] = []
        deltas: list[DeltaToolCall] = []

        while True:
            if not self._in_tool_block:
                if (bot_idx := current_text.find(self.bot_token, self._stream_content_sent)) == -1:
                    self._stream_content_sent, hold = emit_prose_with_hold(
                        current_text, self._stream_content_sent, self.bot_token, content_parts
                    )
                    self._buffering_tool_call = hold > 0
                    break
                if bot_idx > self._stream_content_sent:
                    content_parts.append(current_text[self._stream_content_sent : bot_idx])
                    self._stream_content_sent = bot_idx
                self._in_tool_block, self._buffering_tool_call, self._tool_block_start = True, True, bot_idx
                if self.bot_token_id is not None and self.bot_token_id in delta_token_ids and len(delta_token_ids) == 1:
                    break

            bot_idx = self._tool_block_start
            try:
                parsable = current_text[bot_idx + len(self.bot_token) :]
                stripped = parsable.lstrip()
                if not stripped:
                    self._buffering_tool_call = True
                    break

                arr_complete, is_array = False, stripped.startswith("[")
                if is_array:
                    raw_parsed, raw_safe, consumed, arr_complete, failed = parse_streaming_json_array(stripped)
                    if failed:
                        if self._release_marker(current_text, bot_idx + len(self.bot_token), content_parts):
                            continue
                        break
                    last_raw = len(raw_parsed) - 1
                    entries = [
                        (
                            item,
                            raw_safe[i] if i < len(raw_safe) and isinstance(raw_safe[i], dict) else {},
                            i < last_raw or arr_complete,
                        )
                        for i, item in enumerate(raw_parsed)
                        if isinstance(item, dict)
                        and not (
                            (i < last_raw or arr_complete)
                            and (not isinstance(item.get("name"), str) or not item["name"])
                        )
                    ]
                    if arr_complete and not entries:
                        leading_ws = len(parsable) - len(stripped)
                        if self._release_marker(
                            current_text, bot_idx + len(self.bot_token) + leading_ws + consumed, content_parts
                        ):
                            continue
                        self._tool_payload_completed, self._in_tool_block = True, False
                        break
                    tool_call_arr, safe_call_arr, per_call_complete = (
                        ([e[0] for e in entries], [e[1] for e in entries], [e[2] for e in entries])
                        if entries
                        else ([], [], [])
                    )
                elif _V11_FN_HEAD_RE.match(stripped) is not None:
                    if (v11 := self._parse_v11_calls(stripped, partial_flags=Allow.ALL)) is None:
                        self._buffering_tool_call = True
                        break
                    tool_call_arr, per_call_complete = v11
                    safe_call_arr = tool_call_arr
                elif _V11_FN_PARTIAL_RE.fullmatch(stripped) is not None:
                    self._buffering_tool_call = True
                    break
                else:
                    if self._release_marker(current_text, bot_idx + len(self.bot_token), content_parts):
                        continue
                    break

                if not tool_call_arr:
                    self._buffering_tool_call = True
                    break

                emitted = emit_json_array_slots(
                    self,
                    deltas,
                    tool_call_arr,
                    safe_call_arr,
                    per_call_complete,
                    id_factory=MistralToolCall.generate_random_id,
                    advance_id_on_missing_name=True,
                )
                self._emitted_tool_call = self._emitted_tool_call or emitted

                self.prev_tool_call_arr = tool_call_arr
                if is_array and arr_complete:
                    self._tool_payload_completed, self._in_tool_block, self._buffering_tool_call = True, False, False
                    self._stream_content_sent = len(current_text)
                else:
                    self._buffering_tool_call = (not all(per_call_complete)) if not is_array else True
                break
            except Exception:
                logger.exception("Error trying to handle streaming tool call.")
                self._buffering_tool_call = False
                break

        return build_delta_message("".join(content_parts), deltas)
