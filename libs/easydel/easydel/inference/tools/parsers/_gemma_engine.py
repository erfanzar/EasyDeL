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

"""Gemma escape-syntax tool-call archetype (FunctionGemma and Gemma 4)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from functools import cached_property

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..utils import collect_visible_segments, scan_delimited_spans, strip_trailing_partial_marker
from ._engine import SpanStreamingToolParser, build_delta_message, disable_skip_special_tokens, iter_recovering_blocks

logger = get_logger(__name__)

_FUNC_NAME_RE = re.compile(r"^[\w\-\.]+$")
STRING_DELIM = '<|"|>'
_BRACE_OR_DELIM_RE = re.compile(r'[{}]|<\|"\|>')
_BRACKET_OR_DELIM_RE = re.compile(r'[\[\]]|<\|"\|>')
_ARGS_BARE_END_RE = re.compile(r"[,}\]]")
_ARR_BARE_END_RE = re.compile(r"[,\]]")
_MAX_GEMMA4_NESTING_DEPTH = 128
_SKIP_WS_COMMA = (" ", ",", "\n", "\t")


def _parse_gemma4_scalar(value_str: str) -> object:
    if not (value_str := value_str.strip()):
        return value_str
    if value_str in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[value_str]
    try:
        if any(c in value_str for c in ".eE"):
            val = float(value_str)
            return val if math.isfinite(val) else value_str
        return int(value_str)
    except ValueError:
        return value_str


def _skip_balanced_container(text: str, pos: int, n: int, open_ch: str, pattern: re.Pattern[str]) -> int:
    depth, i = 1, pos
    while depth > 0 and (m := pattern.search(text, i)) is not None:
        if m.group(0) == STRING_DELIM:
            if (nxt := text.find(STRING_DELIM, m.end())) == -1:
                return n
            i = nxt + len(STRING_DELIM)
        else:
            depth, i = depth + (1 if m.group(0) == open_ch else -1), m.end()
    return i if depth == 0 else n


def _parse_gemma4_value_at(
    text: str, i: int, n: int, *, bare_end_re: re.Pattern[str], partial: bool, depth: int
) -> tuple[bool, object, int]:
    ch = text[i]
    if ch == "<" and text.startswith(STRING_DELIM, i):
        start = i + len(STRING_DELIM)
        end = text.find(STRING_DELIM, start)
        return (True, text[start:], n) if end == -1 else (True, text[start:end], end + len(STRING_DELIM))
    if ch == "{":
        if depth >= _MAX_GEMMA4_NESTING_DEPTH:
            return True, {}, _skip_balanced_container(text, i + 1, n, "{", _BRACE_OR_DELIM_RE)
        return (True, *_parse_gemma4_object_at(text, i + 1, n, partial=partial, depth=depth + 1))
    if ch == "[":
        if depth >= _MAX_GEMMA4_NESTING_DEPTH:
            return True, [], _skip_balanced_container(text, i + 1, n, "[", _BRACKET_OR_DELIM_RE)
        return (True, *_parse_gemma4_array_at(text, i + 1, n, partial=partial, depth=depth + 1))
    if (m_end := bare_end_re.search(text, i)) is None:
        return (False, None, n) if (partial or depth > 0) else (True, _parse_gemma4_scalar(text[i:n]), n)
    return (
        (False, None, i) if m_end.start() == i else (True, _parse_gemma4_scalar(text[i : m_end.start()]), m_end.start())
    )


def _parse_gemma4_object_at(args_str: str, i: int, n: int, *, partial: bool = False, depth: int = 0) -> tuple[dict, int]:
    result: dict = {}
    while i < n:
        while i < n and args_str[i] in _SKIP_WS_COMMA:
            i += 1
        if i >= n:
            break
        if args_str[i] == "}":
            if depth > 0:
                return result, i + 1
            i += 1
            continue
        colon_idx = args_str.find(":", i)
        if depth > 0 and (close_idx := args_str.find("}", i)) != -1 and (colon_idx == -1 or close_idx < colon_idx):
            return result, close_idx + 1
        if colon_idx == -1:
            return result, n
        key, i = args_str[i:colon_idx].strip(), colon_idx + 1
        while i < n and args_str[i] in (" ", "\n", "\t"):
            i += 1
        if i >= n:
            if not partial and depth == 0:
                result[key] = ""
            return result, n
        if depth > 0 and args_str[i] == "}":
            result[key] = ""
            return result, i + 1
        has_val, val, nxt = _parse_gemma4_value_at(
            args_str, i, n, bare_end_re=_ARGS_BARE_END_RE, partial=partial, depth=depth
        )
        if has_val:
            result[key], i = val, nxt
        elif nxt == i:
            if depth > 0 and args_str[i] == "}":
                return result, i + 1
            i += 1
        else:
            return result, nxt
    return result, i


def _parse_gemma4_array_at(arr_str: str, i: int, n: int, *, partial: bool = False, depth: int = 0) -> tuple[list, int]:
    items: list = []
    while i < n:
        while i < n and arr_str[i] in _SKIP_WS_COMMA:
            i += 1
        if i >= n:
            break
        if arr_str[i] == "]":
            return items, i + 1
        has_val, val, nxt = _parse_gemma4_value_at(
            arr_str, i, n, bare_end_re=_ARR_BARE_END_RE, partial=partial, depth=depth
        )
        if has_val:
            items.append(val)
            i = nxt
        elif nxt == i:
            i += 1
        else:
            return items, nxt
    return items, i


def parse_gemma4_args(args_str: str, *, partial: bool = False) -> dict:
    """Parse Gemma4's custom ``key:value`` format into a Python dict."""
    return (
        _parse_gemma4_object_at(args_str, 0, len(args_str), partial=partial)[0] if args_str and args_str.strip() else {}
    )


def parse_gemma4_array(arr_str: str, *, partial: bool = False) -> list:
    """Parse a Gemma4 ``[...]`` array body into a Python list."""
    return _parse_gemma4_array_at(arr_str, 0, len(arr_str), partial=partial)[0] if arr_str else []


class GemmaEscapeToolParser(SpanStreamingToolParser):
    """Archetype base class for Gemma ``call:name{...}`` escape-delimited parsers."""

    tool_call_start_token: str = ""
    tool_call_end_token: str = ""
    escape_tokens: tuple[str, ...] = (STRING_DELIM,)
    require_closed_in_batch: bool = False
    emit_empty_args_on_first: bool = False
    _buffer_open_attr = "_in_open_call"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize span streaming state and compatibility regex."""
        super().__init__(tokenizer)
        self._init_span_state()
        self._in_open_call, self.buffered_delta_text = False, ""
        s_tok, e_tok = re.escape(self.tool_call_start_token), re.escape(self.tool_call_end_token)
        pattern = (
            rf"{s_tok}call:([\w\-\.]+)\{{(.*?)\}}{e_tok}"
            if self.require_closed_in_batch
            else rf"{s_tok}call:([\w\-\.]+)\{{(.*?)\}}{e_tok}|{s_tok}call:([\w\-\.]+)\{{(.*)"
        )
        self.tool_call_regex = re.compile(pattern, re.DOTALL)
        self._body_token_re = re.compile("|".join([r"[{}]", *(re.escape(t) for t in self.escape_tokens)]))

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        super()._reset_streaming_state(emitted_pos)
        self.buffered_delta_text, self._in_open_call = "", False

    @cached_property
    def tool_call_start_token_ids(self) -> list[int]:
        return (
            self.model_tokenizer.encode(self.tool_call_start_token, add_special_tokens=False)
            if self.model_tokenizer
            else []
        )

    @cached_property
    def tool_call_end_token_ids(self) -> list[int]:
        return (
            self.model_tokenizer.encode(self.tool_call_end_token, add_special_tokens=False)
            if self.model_tokenizer
            else []
        )

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        return disable_skip_special_tokens(super().adjust_request(request))

    def _match_escape_token(self, text: str, index: int) -> str | None:
        return next((tok for tok in self.escape_tokens if text.startswith(tok, index)), None)

    def _split_call_body(self, body: str) -> tuple[str | None, str, bool]:
        if not body.startswith("call:") or (brace_pos := body.find("{", 5)) == -1:
            return None, "", False
        func_name = body[5:brace_pos].strip()
        if not func_name or _FUNC_NAME_RE.fullmatch(func_name) is None:
            return None, "", False
        args_raw, depth, i = body[brace_pos + 1 :], 1, 0
        while depth > 0 and (m := self._body_token_re.search(args_raw, i)) is not None:
            tok = m.group(0)
            if tok == "{":
                depth, i = depth + 1, m.end()
            elif tok == "}":
                depth -= 1
                if depth == 0:
                    return func_name, args_raw[: m.start()], True
                i = m.end()
            else:
                if (end_delim := args_raw.find(tok, m.end())) == -1:
                    return func_name, args_raw, False
                i = end_delim + len(tok)
        return func_name, args_raw, False

    def _parse_complete_args(self, args_str: str, func_name: str, tools: list | None) -> dict:
        raise NotImplementedError

    def _parse_open_args_prefix(
        self, args_part: str, func_name: str, tools: list | None
    ) -> tuple[str | None, dict | None]:
        raise NotImplementedError

    def _parse_batch_body(self, body: str, tools: list | None, *, require_closed: bool) -> ToolCall | None:
        func_name, args_str, args_closed = self._split_call_body(body)
        if func_name is None or (require_closed and not (args_closed and body.endswith("}"))):
            return None
        args = self._parse_complete_args(args_str, func_name, tools)
        return ToolCall(
            type="function", function=FunctionCall(name=func_name, arguments=json.dumps(args, ensure_ascii=False))
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract all Gemma escape-syntax tool calls from complete model output."""
        start_tok, end_tok = self.tool_call_start_token, self.tool_call_end_token
        if start_tok not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tools = getattr(request, "tools", None)
            if self.require_closed_in_batch:
                tool_calls = iter_recovering_blocks(
                    model_output, start_tok, end_tok, lambda b: self._parse_batch_body(b, tools, require_closed=True)
                )
            else:
                tool_calls = [
                    tc
                    for body, _ in scan_delimited_spans(model_output, start_tok, end_tok, 0)[0]
                    if (tc := self._parse_batch_body(body, tools, require_closed=False)) is not None
                ]
            if not tool_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            content_end = model_output.find(start_tok)
            content = model_output[:content_end].strip() if content_end > 0 else None
            return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=content or None)
        except Exception:
            logger.exception("Error extracting tool calls from %s response", self.__class__.__name__)
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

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
        """Stream Gemma tool calls incrementally without rewinding emitted JSON."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids
        self._begin_stream(previous_text, current_text)
        self._in_open_call = False
        try:
            spans, visible_parts, next_scan_pos, self._pending_tail_start, self._in_open_call = scan_delimited_spans(
                current_text, self.tool_call_start_token, self.tool_call_end_token, self._scan_pos
            )
            content_out, self._emitted_content_pos = collect_visible_segments(
                current_text, visible_parts, self._emitted_content_pos or 0
            )
            tools, deltas = getattr(request, "tools", None), []
            emitted_idx = next_closed_idx = self._closed_emitted_idx

            for body, is_closed in spans:
                clean_body = body if is_closed else strip_trailing_partial_marker(body, self.tool_call_end_token)
                func_name, args_part, args_closed = self._split_call_body(clean_body)
                if func_name is None:
                    continue
                idx, emitted_idx = emitted_idx, emitted_idx + 1
                if is_closed:
                    next_closed_idx = emitted_idx
                self._ensure_tool_slot(idx)
                target_args, record = None, None
                if is_closed or args_closed:
                    final_args = self._parse_complete_args(args_part, func_name, tools)
                    target_args, record = (
                        json.dumps(final_args, ensure_ascii=False),
                        {"name": func_name, "arguments": final_args},
                    )
                else:
                    self.prev_tool_call_arr[idx].setdefault("name", func_name)
                    if args_part:
                        safe_json, current_args = self._parse_open_args_prefix(args_part, func_name, tools)
                        if safe_json:
                            target_args = safe_json
                            if current_args is not None and safe_json.startswith(self.streamed_args_for_tool[idx]):
                                record = {"name": func_name, "arguments": current_args}
                self._emit_slot_delta(
                    deltas, idx, func_name, target_args, empty_args_on_first=self.emit_empty_args_on_first, record=record
                )

            self._scan_pos, self._closed_emitted_idx = next_scan_pos, next_closed_idx
            return build_delta_message(content_out, deltas)
        except Exception:
            logger.exception("Error in %s streaming tool call extraction", self.__class__.__name__)
            return None
