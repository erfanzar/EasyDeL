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

"""Pythonic AST tool-call archetype (Pythonic, Llama 4 Pythonic, OLMo 3)."""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from typing import Any

from eformer.loggings import get_logger
from transformers import PreTrainedTokenizerBase

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    ToolCall,
)
from ..abstract_tool import ToolParser
from ..utils import find_tag_outside_strings
from ._engine import build_delta_message, emit_prose_with_hold
from ._pythonic_ast import (
    UnexpectedAstError,
    compute_tool_delta,
    handle_single_tool,
    make_valid_python,
    parse_pythonic_call_list,
)

try:
    import regex as _regex_engine  # pyright: ignore[reportMissingImports]

    _HAS_REGEX_TIMEOUT = True
except ImportError:  # pragma: no cover
    _regex_engine = re
    _HAS_REGEX_TIMEOUT = False

logger = get_logger(__name__)

_IDENT_PREFIX_RE = re.compile(r"^\[\s*(?:([A-Za-z_]\w*)\s*(.*))?$", re.DOTALL)
_OPEN_FOR = {"]": "[", ")": "(", "}": "{"}
_AST_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError, UnexpectedAstError)


def _scan_brackets(text: str, *, stop_at_root_close: bool = False) -> tuple[int, bool, bool]:
    """Scan Python brackets ignoring string literals; return ``(close_idx, is_balanced, mismatched)``."""
    stack, quote, escaped = [], None, False
    for idx, ch in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in {"'", '"'}:
            quote = ch
        elif ch in {"[", "(", "{"}:
            stack.append(ch)
        elif ch in _OPEN_FOR:
            if not stack or stack.pop() != _OPEN_FOR[ch]:
                return -1, False, True
            if stop_at_root_close and not stack:
                return idx, True, False
    return -1, (quote is None and not stack), False


def find_matching_list_end(text: str) -> tuple[int, bool]:
    """Locate the matching closing ``]`` for a list starting at index 0."""
    close_idx, _, mismatched = _scan_brackets(text, stop_at_root_close=True)
    return close_idx, mismatched


def has_balanced_brackets(text: str) -> tuple[bool, bool]:
    """Return ``(is_balanced, is_mismatched)`` ignoring Python string literals."""
    _, balanced, mismatched = _scan_brackets(text, stop_at_root_close=False)
    return balanced, mismatched


def is_potential_call_list_prefix(text: str) -> bool:
    """Return whether *text* could still grow into a bare ``[fn(...)]`` call list."""
    stripped = text.lstrip()
    if not stripped.startswith("[") or (match := _IDENT_PREFIX_RE.match(stripped)) is None:
        return False
    ident, rest = match.group(1), match.group(2)
    if ident is None or not rest:
        return True
    if not rest.startswith("("):
        return False
    close_idx, mismatched = find_matching_list_end(stripped)
    return not mismatched and close_idx == -1


def _validate_calls(calls: Sequence[ast.Call], *, allow_duplicate_kwargs: bool = False) -> list[ast.Call]:
    for call in calls:
        if not isinstance(call.func, ast.Name) or call.args:
            raise UnexpectedAstError("Tool calls require a simple name and keyword-only arguments")
        names = [kw.arg for kw in call.keywords]
        if None in names or (not allow_duplicate_kwargs and len(names) != len(set(names))):
            raise UnexpectedAstError("Tool calls cannot unpack or repeat keyword arguments")
    return list(calls)


def validate_call_list_ast(module: ast.Module, *, allow_duplicate_kwargs: bool = False) -> list[ast.Call]:
    """Validate that *module* is a single expression containing a list of keyword-only calls."""
    if len(module.body) != 1 or not isinstance(module.body[0], ast.Expr):
        raise UnexpectedAstError("Tool output must be one list of function calls")
    parsed = module.body[0].value
    if not isinstance(parsed, ast.List) or not all(isinstance(elt, ast.Call) for elt in parsed.elts):
        raise UnexpectedAstError("Tool output must be a list of function calls")
    return _validate_calls(parsed.elts, allow_duplicate_kwargs=allow_duplicate_kwargs)


def extract_calls_from_ast(module: ast.Module, *, allow_trailing_name: bool = False) -> list[ToolCall]:
    """Extract validated ``ToolCall`` objects from a statement-list Python AST."""
    calls: list[ast.Call] = []
    for idx, stmt in enumerate(module.body):
        if not isinstance(stmt, ast.Expr):
            raise UnexpectedAstError("Tool output statements must be function call expressions")
        expr = stmt.value
        if isinstance(expr, ast.Call):
            calls.append(expr)
        elif isinstance(expr, ast.Tuple | ast.List) and all(isinstance(elt, ast.Call) for elt in expr.elts):
            calls.extend(expr.elts)
        elif allow_trailing_name and idx == len(module.body) - 1 and isinstance(expr, ast.Name):
            break
        else:
            raise UnexpectedAstError("Tool output must contain only function calls")
    return [handle_single_tool(call) for call in _validate_calls(calls)]


class PythonicToolParserBase(ToolParser):
    """Shared base for AST-driven pythonic tool parsers."""

    @property
    def current_tool_index(self) -> int:
        return self.current_tool_id

    @current_tool_index.setter
    def current_tool_index(self, value: int) -> None:
        self.current_tool_id = value

    def _init_pythonic_state(self) -> None:
        self.prev_tool_call_arr, self.streamed_args_for_tool = [], []
        self.current_tool_id, self.current_tool_name_sent = -1, False
        self._streaming_initialized = self._emitted_tool_call = False
        self._block_base_tool_index = self._block_local_index = self._next_tool_index = 0
        self._accumulated_text = ""

    def _emit_ast_deltas(
        self,
        tool_calls: list[ToolCall],
        added_text: str,
        *,
        base_index: int,
        local_index: int,
        block_closed: bool,
        list_wrapped: bool,
    ) -> tuple[list[DeltaToolCall], int]:
        """Compute incremental ``DeltaToolCall`` updates from parsed AST calls."""
        deltas: list[DeltaToolCall] = []
        close_marker, trim = (")]", 2) if list_wrapped else (")", 1)
        for idx, new_call in enumerate(tool_calls):
            if idx < local_index:
                continue
            global_index = base_index + idx
            self.current_tool_index = global_index
            while len(self.streamed_args_for_tool) <= global_index:
                self.streamed_args_for_tool.append("")
            call_complete = block_closed or idx < len(tool_calls) - 1 or close_marker not in added_text
            if call_complete:
                local_index, self.current_tool_index = idx + 1, global_index + 1
            withheld = ""
            if not call_complete:
                withheld = added_text[:-trim]
                if (list_wrapped and len(added_text) >= 2 and added_text[-2] == ")") or (
                    not list_wrapped and added_text.endswith(")")
                ):
                    withheld += "}"
                withheld = withheld.replace("'", '"')
            if (
                delta := compute_tool_delta(self.streamed_args_for_tool[global_index], new_call, global_index, withheld)
            ) is not None:
                deltas.append(delta)
                if delta.function is not None and delta.function.arguments is not None:
                    self.streamed_args_for_tool[global_index] += delta.function.arguments
        if deltas:
            self._emitted_tool_call = self.current_tool_name_sent = True
            if not self.prev_tool_call_arr:
                self.prev_tool_call_arr = [{"arguments": {}}]
        return deltas, local_index


class PythonicListToolParser(PythonicToolParserBase):
    """Archetype for ``[fn(k=v), ...]`` parsers with optional start/end delimiters."""

    REGEX_TIMEOUT_S: float = 1.0
    TOOL_CALL_REGEX: Any = None
    default_bot_token: str | None = None
    default_eot_token: str | None = None
    allow_duplicate_kwargs: bool = False

    def __init__(self, tokenizer: PreTrainedTokenizerBase, *, regex_timeout: float | None = None):
        """Initialize the pythonic list tool parser."""
        super().__init__(tokenizer)
        if regex_timeout is not None and not 0 < regex_timeout < float("inf"):
            raise ValueError("regex_timeout must be positive and finite")
        self.regex_timeout = self.REGEX_TIMEOUT_S if regex_timeout is None else regex_timeout
        self.bot_token: str | None = self.default_bot_token
        self.eot_token: str | None = self.default_eot_token if self.default_bot_token is not None else None
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_pythonic_state()
        self._delimited_start, self._stream_content_sent = -1, 0
        self._plain_content_mode = self._buffering_tool_call = self._list_completed = self._in_delimited_block = False

    def get_tool_machinery_hints(self) -> Sequence[str]:
        return tuple(dict.fromkeys((*super().get_tool_machinery_hints(), "[")))

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            if self._in_delimited_block or (
                self.bot_token
                and self._has_trailing_marker_prefix(current_text[self._stream_content_sent :], (self.bot_token,))
            ):
                return True
            if self._plain_content_mode:
                return False
            return (not self._list_completed) if self._emitted_tool_call else self._buffering_tool_call
        return bool(
            self.bot_token and super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)
        ) or is_potential_call_list_prefix(current_text)

    def flush_streaming_content(self) -> str:
        pending = (
            ""
            if (self._in_delimited_block or (self._emitted_tool_call and not self._plain_content_mode))
            else self._accumulated_text[self._stream_content_sent :]
        )
        self._accumulated_text, self._stream_content_sent, self._buffering_tool_call = "", 0, False
        return pending

    def _matches_tool_call_pattern(self, stripped: str) -> bool:
        timeout = self.regex_timeout if self.bot_token is not None else self.REGEX_TIMEOUT_S
        if not (0 < timeout < float("inf")) or not (stripped.startswith("[") and stripped.endswith("]")):
            return False
        if self.TOOL_CALL_REGEX is None:
            return True
        try:
            return (
                self.TOOL_CALL_REGEX.fullmatch(stripped, **({"timeout": timeout} if _HAS_REGEX_TIMEOUT else {}))
                is not None
            )
        except TimeoutError:
            logger.warning("Regex timeout occurred when matching tool call pattern.")
            return False

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract pythonic list tool calls from complete model output."""
        del request
        preamble, stripped = None, model_output.strip()
        if self.bot_token and self.eot_token and (bot_idx := model_output.find(self.bot_token)) != -1:
            rest = model_output[bot_idx + len(self.bot_token) :].lstrip()
            eot_idx = find_tag_outside_strings(rest, self.eot_token, 0)
            stripped, trailing = (
                (rest[:eot_idx].strip(), rest[eot_idx + len(self.eot_token) :]) if eot_idx != -1 else (rest.strip(), "")
            )
            combined = model_output[:bot_idx] + trailing
            preamble = combined if combined.strip() else None
        if not self._matches_tool_call_pattern(stripped):
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tool_calls = [
                handle_single_tool(call)
                for call in validate_call_list_ast(
                    ast.parse(stripped), allow_duplicate_kwargs=self.allow_duplicate_kwargs
                )
            ]
        except _AST_ERRORS:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        if not tool_calls:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=preamble)

    def _parse_streaming_pythonic(
        self, raw_body: str, *, delimited: bool, block_closed: bool = False
    ) -> tuple[list[DeltaToolCall], bool, bool]:
        if not (body := raw_body.lstrip()):
            return [], False, False
        if not body.startswith("["):
            return [], (not delimited), False

        close_idx, mismatched = find_matching_list_end(body)
        parse_target, list_closed = body, False
        if not mismatched and close_idx != -1:
            tail = body[close_idx + 1 :].strip()
            if delimited and self.eot_token:
                if block_closed:
                    parse_target, list_closed = (body[: close_idx + 1] if not tail else body), True
                elif (
                    not tail
                    or tail == self.eot_token
                    or self.eot_token.startswith(tail)
                    or tail.startswith(self.eot_token)
                ):
                    parse_target, list_closed = body[: close_idx + 1], True
            elif not tail:
                parse_target, list_closed = body[: close_idx + 1], True
            elif not self._emitted_tool_call:
                return [], True, False

        if not self._emitted_tool_call and not delimited:
            match = _IDENT_PREFIX_RE.match(body)
            if (
                match is None
                or mismatched
                or (match.group(1) is not None and match.group(2) and not match.group(2).startswith("("))
            ):
                return [], True, False

        try:
            if (
                not self._emitted_tool_call
                and not delimited
                and list_closed
                and parse_pythonic_call_list(parse_target) is None
            ):
                return [], True, False
            if block_closed:
                valid_text, added_text = parse_target, ""
            elif (completed_src := make_valid_python(parse_target)) is None:
                return [], False, False
            else:
                valid_text, added_text = completed_src
            module = ast.parse(valid_text)
            if not module.body:
                return [], False, False
            if not (calls := validate_call_list_ast(module, allow_duplicate_kwargs=self.allow_duplicate_kwargs)):
                return [], (not added_text and not delimited), False
            tool_calls = [handle_single_tool(call) for call in calls]
        except _AST_ERRORS:
            return [], (not self._emitted_tool_call and not delimited and list_closed), False
        except Exception:
            logger.debug("Skipping chunk as a result of tool streaming extraction error", exc_info=True)
            return [], False, False

        base_idx = self._block_base_tool_index if delimited else 0
        local_idx = self._block_local_index if delimited else self.current_tool_index
        deltas, local_idx = self._emit_ast_deltas(
            tool_calls,
            added_text,
            base_index=base_idx,
            local_index=local_idx,
            block_closed=block_closed,
            list_wrapped=True,
        )
        if delimited:
            self._block_local_index = local_idx
        self._next_tool_index = max(self._next_tool_index, base_idx + max(local_idx, 0))
        return deltas, False, ((not added_text and list_closed) or block_closed)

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
        """Incrementally parse bare and/or delimited pythonic tool call lists."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if not previous_text or not self._streaming_initialized:
            self._reset_streaming_state()
            if previous_text and not (
                self.bot_token and (previous_text.startswith(self.bot_token) or previous_text.lstrip().startswith("["))
            ):
                self._stream_content_sent = len(previous_text)
            self._streaming_initialized = True

        self._accumulated_text = current_text
        if not self._in_delimited_block and not self._plain_content_mode and self._list_completed:
            self._buffering_tool_call, self._stream_content_sent = False, len(current_text)
            return None

        content_parts, tool_deltas, closed_empty_delimited = [], [], False
        while True:
            if self._in_delimited_block and self.eot_token:
                if (eot_idx := find_tag_outside_strings(current_text, self.eot_token, self._delimited_start)) != -1:
                    deltas, _, _ = self._parse_streaming_pythonic(
                        current_text[self._delimited_start : eot_idx], delimited=True, block_closed=True
                    )
                    tool_deltas.extend(deltas)
                    closed_empty_delimited = closed_empty_delimited or (not deltas and not self._emitted_tool_call)
                    self._in_delimited_block = self._buffering_tool_call = False
                    self._delimited_start, self._stream_content_sent = -1, eot_idx + len(self.eot_token)
                    self._plain_content_mode, self._list_completed = True, self._emitted_tool_call
                    continue
                deltas, _, completed = self._parse_streaming_pythonic(
                    current_text[self._delimited_start :], delimited=True, block_closed=False
                )
                tool_deltas.extend(deltas)
                self._list_completed, self._buffering_tool_call = completed, True
                break

            if (
                self.bot_token
                and (bot_idx := current_text.find(self.bot_token, self._stream_content_sent)) != -1
                and (self._plain_content_mode or not self._emitted_tool_call)
            ):
                if bot_idx > self._stream_content_sent:
                    content_parts.append(current_text[self._stream_content_sent : bot_idx])
                self._stream_content_sent, self._delimited_start = bot_idx, bot_idx + len(self.bot_token)
                self._in_delimited_block, self._buffering_tool_call, self._plain_content_mode = True, True, False
                self._block_base_tool_index, self._block_local_index = self._next_tool_index, 0
                continue

            if self._plain_content_mode:
                if self.bot_token:
                    self._stream_content_sent, hold = emit_prose_with_hold(
                        current_text, self._stream_content_sent, self.bot_token, content_parts
                    )
                else:
                    if self._stream_content_sent < len(current_text):
                        content_parts.append(current_text[self._stream_content_sent :])
                        self._stream_content_sent = len(current_text)
                    hold = 0
                self._buffering_tool_call = hold > 0
                break

            if not (stripped := current_text.lstrip()):
                self._buffering_tool_call = True
                break
            if not stripped.startswith("["):
                self._plain_content_mode = True
                continue
            deltas, decided_plain, completed = self._parse_streaming_pythonic(
                stripped, delimited=False, block_closed=False
            )
            if decided_plain:
                self._plain_content_mode = True
                continue
            tool_deltas.extend(deltas)
            self._list_completed, self._buffering_tool_call = completed, not completed
            if completed:
                self._stream_content_sent = len(current_text)
            break

        if (delta := build_delta_message("".join(content_parts), tool_deltas)) is not None:
            return delta
        if closed_empty_delimited or (
            not self._in_delimited_block and self._list_completed and self.current_tool_id > 0
        ):
            return DeltaMessage(content="")
        return None
