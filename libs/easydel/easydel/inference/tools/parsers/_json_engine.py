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

"""Delimited, fenced, skip-tag, and prefix-triggered JSON tool-call archetype engine."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from eformer.loggings import get_logger
from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..abstract_tool import ToolParser
from ..utils import (
    PARTIAL_JSON_ERRORS,
    collect_visible_segments,
    consume_space,
    find_tag_outside_json_strings,
    is_complete_json,
    parse_streaming_json_candidate,
    partial_json_loads,
    strip_trailing_partial_tag_outside_json_strings,
    trailing_prefix_len,
)
from ._engine import (
    RAW_JSON_ERRORS,
    SpanStreamingToolParser,
    build_delta_message,
    decode_json_at,
    default_tool_call_id,
    emit_prose_with_hold,
    find_earliest_marker,
    parse_partial_json_pair,
    serialize_arguments,
)
from .utils import stream_json_calls

logger = get_logger(__name__)


def _plain_end_finder(text: str, body_start: int, end_tok: str) -> int | None:
    return None if (idx := text.find(end_tok, body_start)) == -1 else idx


def _json_end_finder(text: str, body_start: int, end_tok: str) -> int | None:
    return None if (idx := find_tag_outside_json_strings(text, end_tok, body_start)) == -1 else idx


def _advance_past_skip_tags(
    text: str,
    pos: int,
    n: int,
    start_tok: str,
    skip_pair: tuple[str, str] | None,
    in_skip: bool,
    visible_parts: list[tuple[int, int]] | None,
) -> tuple[int, int, bool, int | None]:
    """Advance *pos* past *skip_pair* blocks to the next *start_tok* or EOF."""
    while pos < n:
        if skip_pair is not None and in_skip:
            if (s_end := text.find(skip_pair[1], pos)) == -1:
                if visible_parts is not None:
                    visible_parts.append((pos, n))
                return -1, n - trailing_prefix_len(text, skip_pair[1], pos), True, None
            close_end = s_end + len(skip_pair[1])
            if visible_parts is not None:
                visible_parts.append((pos, close_end))
            pos, in_skip = close_end, False
            continue

        b_idx = text.find(start_tok, pos)
        if skip_pair is not None and (s_idx := text.find(skip_pair[0], pos)) != -1 and (b_idx == -1 or s_idx < b_idx):
            s_body = s_idx + len(skip_pair[0])
            if visible_parts is not None:
                visible_parts.append((pos, s_body))
            pos, in_skip = s_body, True
            continue

        if b_idx == -1:
            hold_start = trailing_prefix_len(text, start_tok, pos)
            hold_skip = trailing_prefix_len(text, skip_pair[0], pos) if skip_pair is not None else 0
            safe_end = n - hold_start
            if visible_parts is not None and safe_end > pos:
                visible_parts.append((pos, safe_end))
            return -1, n - max(hold_start, hold_skip), False, (safe_end if hold_start > 0 else None)

        if visible_parts is not None and b_idx > pos:
            visible_parts.append((pos, b_idx))
        return b_idx, pos, False, None
    return -1, pos, in_skip, None


def normalize_call_dict(
    item: object,
    *,
    partial_item: object | None = None,
    accept_parameters: bool = False,
    allow_missing_args: bool = False,
    require_args_or_type: bool = True,
    accept_function_wrapper: bool = False,
) -> dict[str, Any] | None:
    """Normalize a decoded JSON dict into ``{"name": ..., "arguments": ...}``."""
    if not isinstance(item, dict):
        return None
    pdict = partial_item if isinstance(partial_item, dict) else item
    wrapped = accept_function_wrapper and isinstance(item.get("function"), dict)
    target = item["function"] if wrapped else item
    ptarget: dict[str, Any]
    if wrapped:
        pfunc = pdict.get("function")
        ptarget = pfunc if isinstance(pfunc, dict) else target
    else:
        ptarget = pdict

    if not isinstance(name := target.get("name"), str) or not name:
        return None
    has_args = "arguments" in ptarget or (accept_parameters and "parameters" in ptarget)
    is_fn_type = accept_function_wrapper and (item.get("type") == "function" or pdict.get("type") == "function")
    if (wrapped or require_args_or_type) and not (has_args or is_fn_type):
        return None
    if "arguments" in ptarget:
        args = ptarget["arguments"]
    elif accept_parameters and "parameters" in ptarget:
        args = ptarget["parameters"]
    else:
        args = {} if allow_missing_args else None
    return {"name": name, "arguments": args}


def build_json_tool_calls(
    calls: Sequence[dict[str, Any]],
    *,
    tool_call_cls: type[ToolCall] = ToolCall,
    id_factory: Callable[[int], str] | None = None,
    set_type: bool = True,
) -> list[ToolCall]:
    """Convert normalized ``{"name", "arguments"}`` dicts into ``ToolCall`` items."""
    result: list[ToolCall] = []
    for idx, call in enumerate(calls):
        if not isinstance(name := call.get("name"), str) or not name:
            continue
        raw_args = call.get("arguments")
        kwargs: dict[str, Any] = {
            "function": FunctionCall(name=name, arguments=serialize_arguments({} if raw_args is None else raw_args)),
        }
        if set_type:
            kwargs["type"] = "function"
        if id_factory is not None:
            kwargs["id"] = id_factory(idx)
        result.append(tool_call_cls(**kwargs))
    return result


def is_incomplete_json_prefix(text: str) -> bool:
    """Return ``True`` if *text* is incomplete but still parseable by ``partial_json_loads``."""
    return decode_json_at(text, 0) is None and not parse_partial_json_pair(text)[2]


def decode_json_after_marker(text: str, start: int) -> tuple[Any, int] | None:
    """Skip whitespace from *start* and decode one JSON object or array."""
    pos = consume_space(start, text)
    return decode_json_at(text, pos) if (pos < len(text) and text[pos] in "{[") else None


def parse_or_partial_json_object(text: str, start: int) -> tuple[Any, Any, int, bool, bool]:
    """Decode complete or partial JSON starting at *start*; returns ``(obj, safe_obj, end, complete, malformed)``."""
    if (pair := decode_json_at(text, start)) is not None:
        return pair[0], pair[0], pair[1], True, False
    obj, safe_obj, malformed = parse_partial_json_pair(text[start:])
    return obj, safe_obj, start, False, malformed


def parse_streaming_json_array(payload: str) -> tuple[list[Any], list[Any], int, bool, bool]:
    """Parse a streaming JSON array payload into ``(raw_parsed, raw_safe, consumed, is_complete, failed)``."""
    try:
        raw_parsed, consumed = partial_json_loads(payload, Allow.ALL)
    except PARTIAL_JSON_ERRORS:
        return [], [], 0, False, True
    if type(raw_parsed) is not list:
        return [], [], consumed, False, True
    json_slice = payload[:consumed]
    try:
        raw_safe, _ = partial_json_loads(json_slice, Allow.ALL & ~Allow.STR)
        raw_safe = raw_safe if isinstance(raw_safe, list) else []
    except PARTIAL_JSON_ERRORS:
        raw_safe = []
    return raw_parsed, raw_safe, consumed, is_complete_json(json_slice), False


def decode_json_call_sequence(
    body: str, *, allow_partial: bool = False, closed: bool = True, end_token: str = ""
) -> list[tuple[dict, bool]]:
    """Decode one or more JSON call dicts/arrays separated by whitespace, ``,``, or ``;``."""
    payload = body if (closed or not end_token) else strip_trailing_partial_tag_outside_json_strings(body, end_token)
    decoder, results, pos, length = json.JSONDecoder(), [], 0, len(payload)
    while pos < length:
        if payload[pos].isspace() or payload[pos] in ",;":
            pos += 1
            continue
        try:
            parsed, pos = decoder.raw_decode(payload, pos)
        except RAW_JSON_ERRORS as exc:
            if allow_partial and isinstance(exc, json.JSONDecodeError) and (tail := payload[pos:].strip()):
                partial_obj, safe_obj, malformed = parse_partial_json_pair(tail)
                if not malformed:
                    safe_items = safe_obj if isinstance(safe_obj, list) else [safe_obj]
                    partial_items = partial_obj if isinstance(partial_obj, list) else [partial_obj]
                    for idx, item in enumerate(safe_items):
                        if isinstance(item, dict):
                            merged = dict(item)
                            if (
                                idx < len(partial_items)
                                and isinstance(partial_items[idx], dict)
                                and "arguments" in partial_items[idx]
                            ):
                                merged["arguments"] = partial_items[idx]["arguments"]
                            results.append((merged, closed))
            if allow_partial or (nl := payload.find("\n", pos)) < 0:
                break
            pos = nl + 1
            continue
        if isinstance(parsed, dict):
            results.append((parsed, True))
        elif isinstance(parsed, list):
            results.extend((item, True) for item in parsed if isinstance(item, dict))
    return results


def scan_skip_tag_regions(
    text: str,
    start_tok: str,
    end_tok: str,
    skip_pair: tuple[str, str],
    *,
    scan_pos: int = 0,
    in_skip: bool = False,
    end_finder: Callable[[str, int, str], int | None] = _json_end_finder,
) -> tuple[list[tuple[int, str, int | None]], list[tuple[int, int]], int, bool, int | None, bool]:
    """Scan ``start_tok..end_tok`` regions outside ``skip_pair`` in O(N) incremental time."""
    pos, n, visible_spans, regions, pending_tail_start, has_open = scan_pos, len(text), [], [], None, False
    while pos < n:
        b_idx, pos, in_skip, pending_tail_start = _advance_past_skip_tags(
            text, pos, n, start_tok, skip_pair, in_skip, visible_spans
        )
        if b_idx == -1:
            break
        body_start = b_idx + len(start_tok)
        if (call_end := end_finder(text, body_start, end_tok)) is None:
            regions.append((b_idx, text[body_start:], None))
            has_open, pos = True, b_idx
            break
        region_end = call_end + len(end_tok)
        regions.append((b_idx, text[body_start:call_end], region_end))
        pos = region_end
    return regions, visible_spans, pos, in_skip, pending_tail_start, has_open


def scan_skip_tag_buffering(
    text: str, start_tok: str, end_tok: str, skip_pair: tuple[str, str], *, string_aware_end: bool = False
) -> bool:
    """Return ``True`` if *text* has an unclosed block or partial *start_tok* outside *skip_pair*."""
    _, _, _, in_skip, pending, has_open = scan_skip_tag_regions(
        text, start_tok, end_tok, skip_pair, end_finder=_json_end_finder if string_aware_end else _plain_end_finder
    )
    return has_open or (not in_skip and pending is not None)


def _inspect_fence_header(text: str, start_idx: int) -> tuple[str, int, str]:
    after = start_idx + 3
    nl = text.find("\n", after)
    brace = min((i for i in (text.find("{", after), text.find("[", after)) if i != -1), default=-1)
    inline_close = text.find("```", after)
    terminators = [i for i in (nl, brace, inline_close) if i != -1]
    if not terminators:
        return "incomplete", after, text[after:].strip().lower()
    earliest = min(terminators)
    if earliest == inline_close:
        return "inline", inline_close + 3, ""
    return "body", (earliest + 1 if text[earliest] == "\n" else earliest), text[after:earliest].strip().lower()


def scan_code_fence_batch(text: str, start_idx: int) -> tuple[int, str, str | None] | None:
    """Inspect one markdown `` ``` `` block starting at *start_idx*."""
    status, pos, lang = _inspect_fence_header(text, start_idx)
    if status != "body":
        return None if status == "incomplete" else (pos, "", None)
    is_json = lang in ("", "json")
    close_idx = find_tag_outside_json_strings(text, "```", pos) if is_json else text.find("```", pos)
    return None if close_idx == -1 else (close_idx + 3, lang, (text[pos:close_idx] if is_json else None))


def emit_json_call_slot(
    parser: SpanStreamingToolParser,
    deltas: list[DeltaToolCall],
    idx: int,
    call: dict,
    safe_call: dict,
    *,
    complete: bool,
    require_args_key: bool = False,
    id_factory: Callable[[], str] = default_tool_call_id,
    record: dict | None = None,
) -> tuple[bool, bool]:
    """Emit a slot delta for *call* on *parser*. Returns ``(has_name, emitted)``."""
    parser._ensure_tool_slot(idx)
    raw_name = call.get("name") if (parser._tool_name_sent[idx] or complete) else safe_call.get("name")
    if not isinstance(raw_name, str) or not raw_name or (require_args_key and "arguments" not in call):
        return False, False
    cur_args = call.get("arguments")
    target_args = parser._stable_args_target(cur_args, complete=complete) if cur_args is not None else None
    emitted = parser._emit_slot_delta(deltas, idx, raw_name, target_args, id_factory=id_factory, record=record)
    if idx >= parser.current_tool_id:
        parser.current_tool_id, parser.current_tool_name_sent = idx, True
    return True, emitted


def emit_json_array_slots(
    parser: SpanStreamingToolParser,
    deltas: list[DeltaToolCall],
    calls: Sequence[dict],
    safe_calls: Sequence[Any],
    complete_flags: Sequence[bool],
    *,
    require_args_key: bool = False,
    id_factory: Callable[[], str] = default_tool_call_id,
    advance_id_before_slot: bool = False,
    advance_id_on_missing_name: bool = False,
) -> bool:
    """Emit slot deltas for an array of streaming JSON calls; returns whether anything emitted."""
    any_emitted = False
    for idx, call in enumerate(calls):
        parser._ensure_tool_slot(idx)
        if advance_id_before_slot and idx > parser.current_tool_id:
            parser.current_tool_id, parser.current_tool_name_sent = idx, parser._tool_name_sent[idx]
        safe_call = safe_calls[idx] if idx < len(safe_calls) and isinstance(safe_calls[idx], dict) else {}
        has_name, emitted = emit_json_call_slot(
            parser,
            deltas,
            idx,
            call,
            safe_call,
            complete=complete_flags[idx],
            require_args_key=require_args_key,
            id_factory=id_factory,
        )
        if not has_name:
            if advance_id_on_missing_name and idx > parser.current_tool_id:
                parser.current_tool_id, parser.current_tool_name_sent = idx, False
            break
        any_emitted = any_emitted or emitted
    return any_emitted


class SkipTagRegionJsonParser(SpanStreamingToolParser):
    """Shared base for ``<start>...</end>`` JSON parsers that ignore a skip-tag pair."""

    skip_tag_pair: tuple[str, str] = ("<think>", "</think>")

    def _init_skip_region_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)
        self._in_skip_tag = self._has_open_region = False

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._has_open_region or (not self._in_skip_tag and self._pending_tail_start is not None)
        return scan_skip_tag_buffering(
            current_text, self.tool_call_start_token, self.tool_call_end_token, self.skip_tag_pair, string_aware_end=True
        )

    def _begin_skip_region_stream(self, previous_text: str, current_text: str) -> None:
        if (
            not previous_text
            or not self._streaming_initialized
            or self._scan_pos > len(current_text)
            or (self._emitted_content_pos or 0) > len(current_text)
        ):
            self._reset_streaming_state(len(previous_text) if previous_text else 0)
            if previous_text:
                open_tag, close_tag = self.skip_tag_pair
                self._in_skip_tag = previous_text.rfind(open_tag) > previous_text.rfind(close_tag)
                hold = (
                    trailing_prefix_len(previous_text, close_tag)
                    if self._in_skip_tag
                    else max(
                        trailing_prefix_len(previous_text, open_tag),
                        trailing_prefix_len(previous_text, self.tool_call_start_token),
                    )
                )
                self._scan_pos = max(0, len(previous_text) - hold)
            self._streaming_initialized = True
        self._last_current_text = current_text

    def _scan_skip_regions(self, current_text: str) -> tuple[list[tuple[int, str, int | None]], str]:
        regions, visible_spans, next_pos, next_in_skip, pending_start, has_open = scan_skip_tag_regions(
            current_text,
            self.tool_call_start_token,
            self.tool_call_end_token,
            self.skip_tag_pair,
            scan_pos=self._scan_pos,
            in_skip=self._in_skip_tag,
        )
        content_out, self._emitted_content_pos = collect_visible_segments(
            current_text, visible_spans, self._emitted_content_pos or 0
        )
        self._scan_pos, self._in_skip_tag, self._has_open_region = next_pos, next_in_skip, has_open
        self._pending_tail_start = pending_start
        return regions, content_out

    def flush_streaming_content(self) -> str:
        pending = (
            ""
            if (self._has_open_region or self._pending_tail_start is None)
            else self._last_current_text[self._pending_tail_start :]
        )
        self._last_current_text, self._pending_tail_start = "", None
        return pending


class DelimitedJsonBlockParser(SpanStreamingToolParser):
    """Archetype for ``<start>...<end>`` JSON-array or JSON-object parsers."""

    payload_kind: str = "array"
    skip_tag_pair: tuple[str, str] | None = None
    accept_parameters_key: bool = False
    require_arguments_key: bool = True
    allow_next_start_recovery: bool = False
    track_complete_only: bool = False
    update_tool_id_on_incomplete_skip: bool = False
    require_end_token_in_batch: bool = True
    batch_set_type: bool = True

    def _get_block_markers(self) -> tuple[str, str]:
        raise NotImplementedError

    def _reset_block_state(self, emitted_pos: int = 0) -> None:
        self._init_span_state(emitted_pos)
        self._in_open_block = self._in_skip_tag = False
        self._closed_tracked_calls: list[dict] = []

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._reset_block_state(emitted_pos)

    def _make_call_id(self, idx: int) -> str:
        return default_tool_call_id()

    def _is_call_allowed(self, func_name: str, request: ChatCompletionRequest | None) -> bool:
        return True

    def _extract_call_args(self, call: dict) -> tuple[bool, Any]:
        if self.accept_parameters_key and "parameters" in call:
            return True, call.get("parameters")
        return (True, call.get("arguments")) if "arguments" in call else (False, None)

    def _before_slot_emit(self, idx: int) -> None:
        pass

    def _after_slot_emit(self, idx: int, first: bool, args_diff: str, safe_json: str) -> None:
        pass

    def _sync_tracked_calls(self, new_closed: list[dict], open_calls: list[dict], *, always_assign: bool = True) -> None:
        if new_closed:
            self._closed_tracked_calls.extend(new_closed)
        combined = [*self._closed_tracked_calls, *open_calls] if open_calls else self._closed_tracked_calls
        if always_assign or combined:
            self.prev_tool_call_arr = list(combined)

    def _should_short_circuit_start_token(self, current_text: str, delta_token_ids: Sequence[int]) -> bool:
        return False

    def _format_batch_content(self, content: str) -> str | None:
        return content or None

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract delimited JSON tool calls from complete model output."""
        start_tok, end_tok = self._get_block_markers()
        if start_tok not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tool_calls, first_pos = [], None
            for start, parsed, _ in parse_delimited_json_blocks_batch(
                model_output,
                start_tok,
                end_tok,
                skip_tag_pair=self.skip_tag_pair,
                require_end_token=self.require_end_token_in_batch,
            ):
                items = (
                    parsed
                    if (self.payload_kind == "array" and isinstance(parsed, list))
                    else ([parsed] if self.payload_kind == "object" and isinstance(parsed, dict) else [])
                )
                normalized = [
                    norm
                    for item in items
                    if (
                        norm := normalize_call_dict(
                            item,
                            accept_parameters=self.accept_parameters_key,
                            allow_missing_args=not self.require_arguments_key,
                            require_args_or_type=self.require_arguments_key,
                        )
                    )
                    is not None
                    and self._is_call_allowed(norm["name"], request)
                ]
                if normalized:
                    first_pos = start if first_pos is None else first_pos
                    tool_calls.extend(build_json_tool_calls(normalized, set_type=self.batch_set_type))
            if not tool_calls or first_pos is None:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=self._format_batch_content(model_output[:first_pos])
            )
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        if self._streaming_initialized:
            return self._in_open_block or self._pending_tail_start is not None
        if self.skip_tag_pair is None:
            return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)
        return scan_skip_tag_buffering(current_text, *self._get_block_markers(), self.skip_tag_pair)

    def _find_recovery_pos(self, text: str, from_pos: int, start_tok: str, end_tok: str) -> tuple[int | None, bool]:
        eot_idx = text.find(end_tok, from_pos)
        next_start = text.find(start_tok, from_pos) if self.allow_next_start_recovery else -1
        if eot_idx != -1 and (next_start == -1 or eot_idx < next_start):
            return eot_idx + len(end_tok), self.allow_next_start_recovery
        return (next_start, True) if next_start != -1 else (None, self.allow_next_start_recovery)

    def _scan_stream_blocks(
        self, current_text: str
    ) -> tuple[list[tuple[int, int]], list[tuple[dict, dict, bool, bool]], list[dict], list[dict], int, bool]:
        start_tok, end_tok = self._get_block_markers()
        start_len, end_len = len(start_tok), len(end_tok)
        pos, n, in_skip = self._scan_pos, len(current_text), self._in_skip_tag
        visible_parts, all_calls, closed_complete, open_complete = [], [], [], []

        while pos < n:
            sec_start, pos, in_skip, pending = _advance_past_skip_tags(
                current_text, pos, n, start_tok, self.skip_tag_pair, in_skip, visible_parts
            )
            if sec_start == -1:
                self._pending_tail_start = pending
                break
            if (payload_start := consume_space(sec_start + start_len, current_text)) >= n:
                self._in_open_block, pos = True, sec_start
                break

            if (decoded_pair := decode_json_at(current_text, payload_start)) is not None:
                parsed, end_pos = decoded_pair
                after_json = consume_space(end_pos, current_text)
                items = (
                    [x for x in parsed if isinstance(x, dict)]
                    if self.payload_kind == "array" and isinstance(parsed, list)
                    else ([parsed] if self.payload_kind == "object" and isinstance(parsed, dict) else [])
                )
                if current_text.startswith(end_tok, after_json):
                    all_calls.extend((item, item, True, True) for item in items)
                    closed_complete.extend(items)
                    pos = after_json + end_len
                    continue
                if after_json == n or end_tok.startswith(current_text[after_json:]):
                    all_calls.extend((item, item, True, False) for item in items)
                    open_complete.extend(items)
                    self._in_open_block, pos = True, sec_start
                    break
                next_pos, keep_items = self._find_recovery_pos(current_text, end_pos, start_tok, end_tok)
                if keep_items:
                    all_calls.extend((item, item, True, next_pos is not None) for item in items)
                if next_pos is not None:
                    pos = next_pos
                    continue
                self._in_open_block, pos = True, sec_start
                break

            part_all, part_safe, malformed = parse_partial_json_pair(current_text[payload_start:])
            if malformed:
                if (next_pos := self._find_recovery_pos(current_text, payload_start, start_tok, end_tok)[0]) is not None:
                    pos = next_pos
                    continue
                self._in_open_block, pos = True, sec_start
                break

            if self.payload_kind == "array" and isinstance(part_all, list):
                safe_list = part_safe if isinstance(part_safe, list) else []
                for i, item in enumerate(part_all):
                    if isinstance(item, dict):
                        safe_item = safe_list[i] if i < len(safe_list) and isinstance(safe_list[i], dict) else {}
                        all_calls.append((item, safe_item, i < len(part_all) - 1, False))
            elif self.payload_kind == "object" and isinstance(part_all, dict):
                all_calls.append((part_all, part_safe if isinstance(part_safe, dict) else {}, False, False))
            self._in_open_block, pos = True, sec_start
            break

        return visible_parts, all_calls, closed_complete, open_complete, pos, in_skip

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
        """Extract tool calls incrementally from delimited JSON blocks."""
        del delta_text, previous_token_ids, current_token_ids
        self._begin_stream(previous_text, current_text)
        self._in_open_block = False
        if self._should_short_circuit_start_token(current_text, delta_token_ids):
            self._in_open_block = True
            return None

        try:
            visible_parts, all_calls, closed_complete, open_complete, next_pos, in_skip = self._scan_stream_blocks(
                current_text
            )
            if self.track_complete_only:
                self._sync_tracked_calls(closed_complete, open_complete, always_assign=False)
            content_out, self._emitted_content_pos = collect_visible_segments(
                current_text, visible_parts, self._emitted_content_pos or 0
            )
            deltas, new_closed_calls, open_tracked_calls = [], [], []
            emitted_idx = next_closed_emitted_idx = self._closed_emitted_idx

            for call, safe_call, call_complete, block_closed in all_calls:
                already_sent = emitted_idx < len(self._tool_name_sent) and self._tool_name_sent[emitted_idx]
                func_name = call.get("name") if (already_sent or call_complete) else safe_call.get("name")
                has_args, cur_arguments = self._extract_call_args(call)
                if (
                    not isinstance(func_name, str)
                    or not func_name
                    or (self.require_arguments_key and not has_args)
                    or not self._is_call_allowed(func_name, request)
                ):
                    if (
                        self.update_tool_id_on_incomplete_skip
                        and not call_complete
                        and emitted_idx > self.current_tool_id
                    ):
                        self.current_tool_id, self.current_tool_name_sent = emitted_idx, already_sent
                    continue

                idx, emitted_idx = emitted_idx, emitted_idx + 1
                if block_closed:
                    next_closed_emitted_idx = emitted_idx
                self._before_slot_emit(idx)
                self._ensure_tool_slot(idx)
                first = not self._tool_name_sent[idx]
                if cur_arguments is None and call_complete and not self.require_arguments_key:
                    cur_arguments = {}
                target_args = (
                    self._stable_args_target(cur_arguments, complete=call_complete)
                    if cur_arguments is not None
                    else None
                )
                prev_len = len(self.streamed_args_for_tool[idx])
                self._emit_slot_delta(
                    deltas, idx, func_name, target_args, call_id=self._make_call_id(idx) if first else None
                )
                if idx >= self.current_tool_id:
                    self.current_tool_id, self.current_tool_name_sent = idx, True
                new_sent = self.streamed_args_for_tool[idx]
                self._after_slot_emit(idx, first, new_sent[prev_len:], new_sent)
                if not self.track_complete_only:
                    record = {**call, "arguments": cur_arguments} if self.accept_parameters_key else call
                    (new_closed_calls if block_closed else open_tracked_calls).append(record)

            if not self.track_complete_only:
                self._sync_tracked_calls(
                    new_closed_calls, open_tracked_calls, always_assign=not self.accept_parameters_key
                )
            self._scan_pos, self._in_skip_tag, self._closed_emitted_idx = next_pos, in_skip, next_closed_emitted_idx
            return build_delta_message(content_out, deltas)
        except Exception:
            logger.exception("Error trying to handle streaming tool call.")
            return None


class FencedJsonToolParser(ToolParser):
    """Shared base for bare-JSON and fenced/wrapped JSON parsers (OpenAI, xLAM, Llama, Phi4)."""

    _SCAN_MARKERS: tuple[str, ...] = ("```",)
    _ALLOW_BARE_JSON: bool = True

    def _init_fenced_state(self) -> None:
        self.prev_tool_call_arr, self.streamed_args_for_tool, self._stream_tool_ids = [], [], []
        self.current_tool_id, self.current_tool_name_sent = -1, False
        self._streaming_initialized = self._buffering_tool_call = self._emitted_tool_call = False
        self._bare_decided_plain, self._bare_completed = (not self._ALLOW_BARE_JSON), False
        self._cursor, self._accumulated_text, self._closed_wrapper_calls = 0, "", []
        self._active_wrapper: str | None = None
        self._wrapper_start, self._wrapper_body_start, self._current_wrapper_emitted = -1, -1, False

    def _init_fenced_stream(self, previous_text: str) -> bool:
        if not previous_text or not self._streaming_initialized:
            self._reset_streaming_state()
            self._streaming_initialized = True
            if previous_text:
                self._cursor = len(previous_text)
                if previous_text.strip():
                    self._bare_decided_plain = True
                return True
        return False

    def _flush_fenced_content(self, *, suppress: bool) -> str:
        pending = "" if suppress else self._accumulated_text[self._cursor :]
        self._accumulated_text, self._cursor, self._buffering_tool_call = "", 0, False
        return pending

    def _normalize_streaming_obj(self, safe_obj: object, partial_obj: object, complete: bool) -> list[dict]:
        raise NotImplementedError

    def _parse_streaming_json(self, json_text: str) -> tuple[list[dict], bool, bool]:
        return parse_streaming_json_candidate(json_text, self._normalize_streaming_obj)

    def _emit_calls_delta(self, calls: list[dict], *, complete: bool) -> list[DeltaToolCall]:
        deltas = stream_json_calls(
            calls, self.prev_tool_call_arr, self.streamed_args_for_tool, self._stream_tool_ids, complete
        )
        if deltas:
            self._emitted_tool_call = True
        self.current_tool_id = len(calls) - 1
        self.current_tool_name_sent = bool(self._stream_tool_ids and self._stream_tool_ids[-1])
        return deltas

    def _emit_combined_calls(self, calls: list[dict], *, complete: bool) -> list[DeltaToolCall]:
        combined = [*self._closed_wrapper_calls, *calls]
        deltas = self._emit_calls_delta(combined, complete=complete)
        if complete:
            self._closed_wrapper_calls = combined
        return deltas

    def _finish_wrapper(
        self,
        calls: list[dict],
        current_text: str,
        block_end: int,
        content_parts: list[str],
        tool_deltas: list[DeltaToolCall],
    ) -> None:
        if calls:
            tool_deltas.extend(self._emit_combined_calls(calls, complete=True))
        elif not self._current_wrapper_emitted:
            content_parts.append(current_text[self._wrapper_start : block_end])
        self._active_wrapper, self._current_wrapper_emitted, self._buffering_tool_call, self._cursor = (
            None,
            False,
            False,
            block_end,
        )

    def _try_bare_json_path(
        self, current_text: str, *, skip_bare: Callable[[str], bool] | None = None
    ) -> tuple[bool, DeltaMessage | None]:
        if not (stripped := current_text.lstrip()):
            self._buffering_tool_call = True
            return True, None
        if (skip_bare is not None and skip_bare(stripped)) or not stripped.startswith(("{", "[")):
            self._bare_decided_plain = True
            return False, None
        if self._bare_completed:
            self._buffering_tool_call = False
            return True, None
        calls, complete, non_tool = self._parse_streaming_json(stripped)
        if non_tool and not self._emitted_tool_call:
            self._bare_decided_plain, self._buffering_tool_call = True, False
            return False, None
        if calls:
            deltas = self._emit_calls_delta(calls, complete=complete)
            if complete:
                self._bare_completed, self._cursor = True, len(current_text)
            self._buffering_tool_call = not complete
            return True, (DeltaMessage(tool_calls=deltas) if deltas else None)
        self._buffering_tool_call = not complete
        return True, None

    def _fallback_to_plain_fence(
        self, current_text: str, fence_start: int, content_parts: list[str]
    ) -> tuple[str, bool]:
        content_parts.append(current_text[self._cursor : fence_start + 3])
        self._cursor, self._buffering_tool_call = fence_start + 3, False
        return "plain", False

    def _step_code_fence(
        self,
        current_text: str,
        fence_start: int,
        emitted_in_fence: bool,
        content_parts: list[str],
        tool_deltas: list[DeltaToolCall],
    ) -> tuple[str, bool]:
        status, pos, tag = _inspect_fence_header(current_text, fence_start)
        if status == "incomplete":
            if not tag or "json".startswith(tag):
                self._buffering_tool_call = True
                return "break", emitted_in_fence
            return self._fallback_to_plain_fence(current_text, fence_start, content_parts)
        if status == "inline":
            content_parts.append(current_text[self._cursor : pos])
            self._cursor, self._buffering_tool_call = pos, False
            return "closed", False
        if tag not in ("", "json"):
            return self._fallback_to_plain_fence(current_text, fence_start, content_parts)

        if (end_idx := find_tag_outside_json_strings(current_text, "```", pos)) != -1:
            calls = self._parse_streaming_json(current_text[pos:end_idx])[0]
            block_end = end_idx + 3
            if calls:
                tool_deltas.extend(self._emit_combined_calls(calls, complete=True))
            elif not emitted_in_fence:
                content_parts.append(current_text[fence_start:block_end])
            self._cursor, self._buffering_tool_call = block_end, False
            return "closed", False

        raw_body = strip_trailing_partial_tag_outside_json_strings(current_text[pos:], "```")
        calls, _, non_tool = self._parse_streaming_json(raw_body)
        if calls:
            deltas = self._emit_combined_calls(calls, complete=False)
            emitted_in_fence = emitted_in_fence or bool(deltas)
            tool_deltas.extend(deltas)
        elif non_tool and not emitted_in_fence and tag == "":
            return self._fallback_to_plain_fence(current_text, fence_start, content_parts)
        self._buffering_tool_call = True
        return "break", emitted_in_fence

    def _skip_bare_json(self, stripped: str) -> bool:
        return False

    def _on_midstream_init(self, previous_text: str) -> None:
        pass

    def _pre_scan_wrapper(self, current_text: str, content_parts: list[str]) -> str | None:
        return None

    def _on_wrapper_marker(self, marker: str, start_idx: int, current_text: str, content_parts: list[str]) -> bool:
        return False

    def _step_extra_wrapper(self, current_text: str, content_parts: list[str], tool_deltas: list[DeltaToolCall]) -> bool:
        return False

    def _extract_code_fences_batch(
        self, model_output: str, parse_body: Callable[[str], list[Any]]
    ) -> tuple[list[Any], str | None]:
        all_calls, content_parts, pos, n = [], [], 0, len(model_output)
        while pos < n:
            start_idx = model_output.find("```", pos)
            if (scanned := scan_code_fence_batch(model_output, start_idx) if start_idx != -1 else None) is None:
                content_parts.append(model_output[pos:])
                break
            block_end, _, body = scanned
            block_calls = parse_body(body) if body is not None else []
            content_parts.append(model_output[pos : start_idx if block_calls else block_end])
            all_calls.extend(block_calls)
            pos = block_end
        return all_calls, ("".join(content_parts).strip() or None)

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
        """Stream bare JSON and fenced/wrapped JSON tool calls incrementally."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if self._init_fenced_stream(previous_text):
            self._on_midstream_init(previous_text)
        self._accumulated_text = current_text
        if not self._bare_decided_plain and self._active_wrapper is None:
            handled, delta = self._try_bare_json_path(current_text, skip_bare=self._skip_bare_json)
            if handled:
                return delta

        content_parts, tool_deltas = [], []
        while True:
            if self._active_wrapper == "PLAIN_FENCE":
                if (close_idx := current_text.find("```", self._cursor)) != -1:
                    block_end = close_idx + 3
                    content_parts.append(current_text[self._cursor : block_end])
                    self._cursor, self._buffering_tool_call, self._active_wrapper = block_end, False, None
                    continue
                self._cursor, hold = emit_prose_with_hold(current_text, self._cursor, "```", content_parts)
                self._buffering_tool_call = hold > 0
                break

            if self._active_wrapper is None:
                if (action := self._pre_scan_wrapper(current_text, content_parts)) == "continue":
                    continue
                if action == "break":
                    break
                if (found := find_earliest_marker(current_text, self._SCAN_MARKERS, self._cursor)) is None:
                    self._cursor, hold = emit_prose_with_hold(
                        current_text, self._cursor, self._SCAN_MARKERS, content_parts
                    )
                    self._buffering_tool_call = hold > 0
                    break
                start_idx, marker = found
                if self._on_wrapper_marker(marker, start_idx, current_text, content_parts):
                    continue
                if start_idx > self._cursor:
                    content_parts.append(current_text[self._cursor : start_idx])
                self._cursor = self._wrapper_start = start_idx
                self._active_wrapper, self._wrapper_body_start = marker, start_idx + len(marker)
                self._current_wrapper_emitted, self._buffering_tool_call = False, True
                continue

            if self._active_wrapper == "```":
                action, self._current_wrapper_emitted = self._step_code_fence(
                    current_text, self._wrapper_start, self._current_wrapper_emitted, content_parts, tool_deltas
                )
                if action in ("plain", "closed"):
                    self._active_wrapper = "PLAIN_FENCE" if action == "plain" else None
                    continue
                break

            if self._step_extra_wrapper(current_text, content_parts, tool_deltas):
                continue
            break

        return build_delta_message("".join(content_parts), tool_deltas)


class PrefixJsonObjectToolParser(SpanStreamingToolParser):
    """Archetype for prefix-triggered JSON-object parsers (Granite 20B FC, GigaChat3)."""

    allow_multiple_calls: bool = True
    require_args_key_before_name: bool = False
    flush_unemitted_tool_header: bool = False

    def _init_prefix_obj_state(self, cursor: int = 0) -> None:
        self._init_span_state(cursor)
        self._cursor, self._header_start, self._after_header, self._payload_start = cursor, -1, -1, -1
        self._in_tool_mode = self._buffering_tool_call = self._emitted_for_active = self._all_done = False
        self._completed_tool_count = 0

    def _hold_markers(self) -> str | Sequence[str]:
        raise NotImplementedError

    def _find_object_trigger(self, text: str, cursor: int) -> tuple[int, int, int] | None:
        """Return ``(header_start, after_header, payload_start_or_minus1)`` or ``None``."""
        raise NotImplementedError

    def _on_object_emitted(self, idx: int, obj: dict) -> None:
        pass

    def _close_active_object(self, next_cursor: int, *, completed: bool = False) -> None:
        if completed:
            self._completed_tool_count += 1
            if not self.allow_multiple_calls:
                self._all_done = True
        self._cursor = self._emitted_content_pos = next_cursor
        self._in_tool_mode = self._emitted_for_active = self._buffering_tool_call = False
        self._header_start = self._after_header = self._payload_start = -1

    def _release_as_prose(self, current_text: str, emit_to: int, content_parts: list[str]) -> None:
        content_parts.append(current_text[self._cursor : emit_to])
        self._close_active_object(emit_to)

    def flush_streaming_content(self) -> str:
        """Release withheld non-tool prefix (or unconfirmed header) at end-of-stream."""
        suppress = self._emitted_for_active or (self._in_tool_mode and not self.flush_unemitted_tool_header)
        flushed = ""
        if not suppress and self._cursor < len(self._last_current_text):
            if self._in_tool_mode or self._pending_tail_start is not None:
                start = self._cursor if self._in_tool_mode else self._pending_tail_start
                flushed = self._last_current_text[start:]
                self._cursor = self._emitted_content_pos = len(self._last_current_text)
        self._in_tool_mode = self._buffering_tool_call = False
        self._header_start = self._after_header = self._payload_start = -1
        self._pending_tail_start, self._last_current_text = None, ""
        return flushed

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
        """Incrementally parse prefix-triggered JSON-object tool calls."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if not previous_text or self._cursor > len(current_text):
            self._reset_streaming_state(0)
        elif not self._streaming_initialized:
            self._reset_streaming_state(len(previous_text))
        self._streaming_initialized, self._last_current_text, self._pending_tail_start = True, current_text, None
        if self._all_done:
            return None

        try:
            content_parts, deltas = [], []
            while True:
                if not self._in_tool_mode:
                    if (found := self._find_object_trigger(current_text, self._cursor)) is None:
                        self._cursor, hold = emit_prose_with_hold(
                            current_text, self._cursor, self._hold_markers(), content_parts
                        )
                        self._emitted_content_pos = self._cursor
                        self._pending_tail_start = self._cursor if hold > 0 else None
                        self._buffering_tool_call = hold > 0
                        break
                    h_start, after_h, p_start = found
                    if h_start > self._cursor:
                        content_parts.append(current_text[self._cursor : h_start])
                    self._cursor = self._emitted_content_pos = self._header_start = h_start
                    self._after_header, self._payload_start = after_h, p_start
                    self._in_tool_mode, self._buffering_tool_call, self._emitted_for_active = True, True, False
                    continue

                if self._payload_start == -1:
                    if (idx := consume_space(self._after_header, current_text)) >= len(current_text):
                        self._buffering_tool_call = True
                        break
                    if current_text[idx] != "{":
                        self._release_as_prose(current_text, self._after_header, content_parts)
                        continue
                    self._payload_start = idx

                obj, safe_obj, abs_end, call_complete, malformed = parse_or_partial_json_object(
                    current_text, self._payload_start
                )
                if malformed:
                    if not self._emitted_for_active:
                        self._release_as_prose(
                            current_text, min(len(current_text), self._payload_start + 1), content_parts
                        )
                        continue
                    if (
                        self.allow_multiple_calls
                        and (nxt := self._find_object_trigger(current_text, self._payload_start)) is not None
                    ):
                        self._close_active_object(nxt[0], completed=True)
                        continue
                    self._buffering_tool_call = self.allow_multiple_calls
                    break

                if not isinstance(obj, dict) or (
                    call_complete and not self._emitted_for_active and normalize_call_dict(obj) is None
                ):
                    if not self._emitted_for_active:
                        self._release_as_prose(
                            current_text, abs_end if call_complete else self._payload_start + 1, content_parts
                        )
                        continue
                    self._buffering_tool_call = not call_complete
                    break

                idx = self._completed_tool_count
                has_name, emitted = emit_json_call_slot(
                    self,
                    deltas,
                    idx,
                    obj,
                    safe_obj if isinstance(safe_obj, dict) else {},
                    complete=call_complete,
                    require_args_key=self.require_args_key_before_name and not self._emitted_for_active,
                    record=obj,
                )
                if not has_name:
                    self._buffering_tool_call = True
                    break
                if emitted or not self._emitted_for_active:
                    self._emitted_for_active = True
                    self._on_object_emitted(idx, obj)
                if call_complete:
                    self._close_active_object(abs_end, completed=True)
                    if not self._all_done:
                        continue
                    break
                self._buffering_tool_call = True
                break

            return build_delta_message("".join(content_parts), deltas)
        except Exception as e:
            logger.error("Error trying to handle streaming tool call: %s", e)
            return None


def parse_delimited_json_blocks_batch(
    model_output: str,
    start_token: str,
    end_token: str,
    *,
    skip_tag_pair: tuple[str, str] | None = None,
    require_end_token: bool = True,
) -> list[tuple[int, Any, str]]:
    """Scan *model_output* for complete ``start_token <json> end_token`` blocks."""
    blocks, pos, n = [], 0, len(model_output)
    while pos < n:
        start, pos, _, _ = _advance_past_skip_tags(model_output, pos, n, start_token, skip_tag_pair, False, None)
        if start == -1 or (payload_start := consume_space(start + len(start_token), model_output)) >= n:
            break
        if (decoded_pair := decode_json_at(model_output, payload_start)) is None:
            pos = start + len(start_token)
            continue
        parsed, end_pos = decoded_pair
        after_json = consume_space(end_pos, model_output)
        has_end = model_output.startswith(end_token, after_json)
        if require_end_token and not has_end:
            pos = end_pos
            continue
        pos = after_json + len(end_token) if has_end else end_pos
        blocks.append((start, parsed, model_output[payload_start:end_pos].strip()))
    return blocks


__all__ = [
    "RAW_JSON_ERRORS",
    "DelimitedJsonBlockParser",
    "FencedJsonToolParser",
    "PrefixJsonObjectToolParser",
    "SkipTagRegionJsonParser",
    "build_json_tool_calls",
    "decode_json_after_marker",
    "decode_json_call_sequence",
    "emit_json_array_slots",
    "emit_json_call_slot",
    "is_incomplete_json_prefix",
    "normalize_call_dict",
    "parse_delimited_json_blocks_batch",
    "parse_or_partial_json_object",
    "parse_streaming_json_array",
    "scan_code_fence_batch",
    "scan_skip_tag_buffering",
    "scan_skip_tag_regions",
]
