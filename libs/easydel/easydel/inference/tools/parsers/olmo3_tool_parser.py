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

"""OLMo-3 Pythonic tool parser for ``<function_calls>`` and bare multiline calls."""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ..utils import find_tag_outside_strings, strip_trailing_partial_tag_outside_strings
from ._engine import build_delta_message, emit_prose_with_hold, init_cursor_stream
from ._pythonic_ast import make_valid_python
from ._pythonic_engine import _AST_ERRORS, PythonicToolParserBase, extract_calls_from_ast, has_balanced_brackets

_BARE_IDENT_ONLY_RE = re.compile(r"^[A-Za-z_]\w*$")
_BARE_CALL_START_RE = re.compile(r"^[A-Za-z_]\w*\s*\(")


def _parse_olmo3_block(body: str) -> list[ToolCall] | None:
    if not (stripped := textwrap.dedent(body).strip()):
        return None
    try:
        return extract_calls_from_ast(ast.parse(stripped), allow_trailing_name=False) or None
    except _AST_ERRORS:
        return None


@ToolParserManager.register_module("olmo3")  # pyright: ignore[reportUntypedClassDecorator]
class Olmo3PythonicToolParser(PythonicToolParserBase):
    """Parser for OLMo-3 newline-separated and ``<function_calls>`` pythonic calls."""

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the OLMo-3 Pythonic tool parser."""
        super().__init__(tokenizer)
        self.tool_call_start_token, self.tool_call_end_token = "<function_calls>", "</function_calls>"
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_pythonic_state()
        self._in_tool_block = self._seen_any_block = self._bare_check_done = False
        self._bare_completed = self._in_bare_call = self._buffering_bare_call = False
        self._cursor, self._block_content_start, self._bare_last_stripped_len = 0, -1, -1

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            return (
                self._in_tool_block
                or self._buffering_bare_call
                or self._has_trailing_marker_prefix(current_text[self._cursor :], (self.tool_call_start_token,))
            )
        return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)

    def flush_streaming_content(self) -> str:
        pending = (
            ""
            if (self._in_tool_block or (self._in_bare_call and self._emitted_tool_call))
            else self._accumulated_text[self._cursor :]
        )
        self._accumulated_text, self._cursor, self._in_bare_call, self._buffering_bare_call = "", 0, False, False
        return pending

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from ``<function_calls>`` blocks or bare multiline calls."""
        del request
        if self.tool_call_start_token in model_output:
            tool_calls, content_parts, pos, n = [], [], 0, len(model_output)
            while pos < n:
                if (start_idx := model_output.find(self.tool_call_start_token, pos)) == -1:
                    content_parts.append(model_output[pos:])
                    break
                body_start = start_idx + len(self.tool_call_start_token)
                end_idx = find_tag_outside_strings(model_output, self.tool_call_end_token, body_start)
                parsed = _parse_olmo3_block(
                    model_output[body_start:] if end_idx == -1 else model_output[body_start:end_idx]
                )
                block_end = n if end_idx == -1 else end_idx + len(self.tool_call_end_token)
                content_parts.append(model_output[pos : start_idx if parsed else block_end])
                if parsed:
                    tool_calls.extend(parsed)
                pos = block_end
            if tool_calls:
                content = "".join(content_parts)
                return ExtractedToolCallInformation(
                    tools_called=True, tool_calls=tool_calls, content=content if content.strip() else None
                )
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

        if bare_calls := _parse_olmo3_block(model_output):
            return ExtractedToolCallInformation(tools_called=True, tool_calls=bare_calls, content=None)
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _emit_block_calls(
        self, raw_body: str, *, block_closed: bool, base_index: int
    ) -> tuple[list[DeltaToolCall], int, bool]:
        body = (
            raw_body if block_closed else strip_trailing_partial_tag_outside_strings(raw_body, self.tool_call_end_token)
        )
        if not body.strip():
            return [], self._block_local_index, False
        try:
            if block_closed:
                valid_text, added_text = textwrap.dedent(body).strip(), ""
            elif (completed := make_valid_python(textwrap.dedent(body).lstrip())) is None:
                return [], self._block_local_index, False
            else:
                valid_text, added_text = completed
            tool_calls = extract_calls_from_ast(ast.parse(valid_text), allow_trailing_name=not block_closed)
        except Exception:
            return [], self._block_local_index, True
        deltas, local_idx = self._emit_ast_deltas(
            tool_calls,
            added_text,
            base_index=base_index,
            local_index=self._block_local_index,
            block_closed=block_closed,
            list_wrapped=False,
        )
        return deltas, local_idx, False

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
        """Incrementally parse OLMo-3 bare or ``<function_calls>`` pythonic calls."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if init_cursor_stream(self, previous_text):
            self._bare_check_done = True
        self._accumulated_text = current_text
        if self._bare_completed:
            self._buffering_bare_call, self._cursor = False, len(current_text)
            return None

        if not self._bare_check_done and not self._seen_any_block:
            if self.tool_call_start_token in current_text:
                self._bare_check_done, self._buffering_bare_call, self._in_bare_call = True, False, False
            else:
                stripped = current_text.lstrip()
                if not stripped or _BARE_IDENT_ONLY_RE.fullmatch(stripped):
                    self._buffering_bare_call = True
                    return None
                if _BARE_CALL_START_RE.match(stripped):
                    self._in_bare_call = True
                    stripped_trimmed = stripped.rstrip()
                    if self._emitted_tool_call and len(stripped_trimmed) == self._bare_last_stripped_len:
                        self._buffering_bare_call = False
                        return None
                    balanced, mismatched = has_balanced_brackets(stripped)
                    deltas, self._block_local_index, had_error = self._emit_block_calls(
                        current_text, block_closed=False, base_index=0
                    )
                    if mismatched or (balanced and had_error):
                        self._bare_check_done = self._buffering_bare_call = False
                        self._bare_check_done = True
                        if self._emitted_tool_call:
                            self._bare_completed, self._cursor = True, len(current_text)
                            return DeltaMessage(tool_calls=deltas) if deltas else None
                        self._in_bare_call = False
                    else:
                        if balanced and self._emitted_tool_call:
                            self._bare_last_stripped_len = len(stripped_trimmed)
                        self._buffering_bare_call = not balanced or not self._emitted_tool_call
                        return DeltaMessage(tool_calls=deltas) if deltas else None
                else:
                    self._bare_check_done, self._buffering_bare_call = True, False

        content_parts, tool_deltas = [], []
        while True:
            if not self._in_tool_block:
                if (start_idx := current_text.find(self.tool_call_start_token, self._cursor)) != -1:
                    if start_idx > self._cursor:
                        content_parts.append(current_text[self._cursor : start_idx])
                    self._in_tool_block = self._seen_any_block = True
                    self._block_content_start = self._cursor = start_idx + len(self.tool_call_start_token)
                    self._block_base_tool_index, self._block_local_index = self._next_tool_index, 0
                    continue
                self._cursor, _ = emit_prose_with_hold(
                    current_text, self._cursor, self.tool_call_start_token, content_parts
                )
                break

            end_idx = find_tag_outside_strings(current_text, self.tool_call_end_token, self._block_content_start)
            closed = end_idx != -1
            body = (
                current_text[self._block_content_start : end_idx]
                if closed
                else current_text[self._block_content_start :]
            )
            deltas, self._block_local_index, _ = self._emit_block_calls(
                body, block_closed=closed, base_index=self._block_base_tool_index
            )
            tool_deltas.extend(deltas)
            if closed:
                self._next_tool_index = self._block_base_tool_index + self._block_local_index
                self._in_tool_block, self._cursor = False, end_idx + len(self.tool_call_end_token)
                continue
            break
        return build_delta_message("".join(content_parts), tool_deltas)
