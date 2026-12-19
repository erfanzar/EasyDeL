# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared string, marker-scanning, and partial-JSON utilities for tool parsers."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from json import JSONDecodeError, JSONDecoder
from typing import Any

import partial_json_parser  # pyright: ignore[reportMissingTypeStubs]
from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]

from ..reasoning._stream_table import trailing_prefix_len_any

_TRAILING_NUMBER = re.compile(r"([:,\[]\s*)(-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|Infinity|NaN))$")
PARTIAL_JSON_ERRORS = (
    partial_json_parser.core.exceptions.MalformedJSON,
    ValueError,
    AssertionError,
    IndexError,
    RecursionError,
)


def find_common_prefix(s1: str, s2: str) -> str:
    """Return the longest common prefix of *s1* and *s2*."""
    matched = 0
    for i in range(min(len(s1), len(s2))):
        if s1[i] != s2[i]:
            break
        matched = i + 1
    return s1[:matched]


def find_common_suffix(s1: str, s2: str) -> str:
    """Return the longest common non-alphanumeric suffix of *s1* and *s2*."""
    matched = 0
    for i in range(1, min(len(s1), len(s2)) + 1):
        if s1[-i] == s2[-i] and not s1[-i].isalnum():
            matched = i
        else:
            break
    return s1[len(s1) - matched :] if matched else ""


def extract_intermediate_diff(curr: str, old: str) -> str:
    """Return the middle difference between *curr* and *old* after stripping shared prefix/suffix."""
    suffix = find_common_suffix(curr, old)
    old_trimmed = old[: -len(suffix)] if suffix else old
    prefix = find_common_prefix(curr, old_trimmed)
    diff = curr[: -len(suffix)] if suffix else curr
    return diff[len(prefix) :] if prefix and diff.startswith(prefix) else diff


def find_all_indices(string: str, substring: str) -> list[int]:
    """Return all start offsets of *substring* inside *string*."""
    indices: list[int] = []
    idx = -1
    while (idx := string.find(substring, idx + 1)) != -1:
        indices.append(idx)
    return indices


def partial_json_loads(input_str: str, flags: Allow) -> tuple[Any, int]:
    """Parse potentially incomplete JSON, falling back to ``raw_decode`` on extra trailing data."""
    try:
        return (partial_json_parser.loads(input_str, flags), len(input_str))
    except (AssertionError, IndexError) as e:
        raise partial_json_parser.core.exceptions.MalformedJSON(str(e) or "Malformed partial JSON") from e
    except JSONDecodeError as e:
        if "Extra data" in e.msg:
            return JSONDecoder().raw_decode(input_str)
        raise


def is_complete_json(input_str: str) -> bool:
    """Return ``True`` if *input_str* is complete, valid JSON."""
    try:
        json.loads(input_str)
        return True
    except (JSONDecodeError, ValueError, RecursionError, MemoryError):
        return False


def stable_json_stream_prefix(serialized: str) -> str:
    """Return the append-only stable prefix of a partial-JSON serialization."""
    safe = serialized.rstrip('"}]')
    if (match := _TRAILING_NUMBER.search(safe)) is not None:
        safe = safe[: match.start(2)]
    return safe[:-1] if (safe and "\ud800" <= safe[-1] <= "\udbff") else safe


def consume_space(i: int, s: str) -> int:
    """Advance *i* past whitespace characters in *s*."""
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def trailing_prefix_len(text: str, marker: str, start: int = 0) -> int:
    """Return length of the longest proper prefix of *marker* at the end of ``text[start:]``."""
    return trailing_prefix_len_any(text, (marker,), start)


def strip_trailing_partial_marker(text: str, marker: str) -> str:
    """Strip any trailing proper prefix of *marker* from *text*."""
    hold = trailing_prefix_len(text, marker)
    return text[:-hold] if hold else text


def has_open_marker_or_trailing_prefix(text: str, start_token: str, end_token: str) -> bool:
    """Return ``True`` if *text* has an unclosed block or ends with a partial *start_token*."""
    pos, n = 0, len(text)
    while pos < n:
        if (start_idx := text.find(start_token, pos)) == -1:
            return trailing_prefix_len(text, start_token, start=pos) > 0
        if (end_idx := text.find(end_token, start_idx + len(start_token))) == -1:
            return True
        pos = end_idx + len(end_token)
    return False


def find_tag_outside_strings(text: str, tag: str, start: int = 0, *, quotes: str = "'\"") -> int:
    """Find *tag* in *text* from *start*, ignoring occurrences inside quoted strings."""
    quote: str | None = None
    escaped = False
    i, n = start, len(text)
    while i < n:
        ch = text[i]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in quotes:
            quote = ch
        elif text.startswith(tag, i):
            return i
        i += 1
    return -1


def find_tag_outside_json_strings(text: str, tag: str, start: int = 0) -> int:
    """Find *tag* in *text* from *start* outside JSON double-quoted strings (C-accelerated)."""
    pos, n, in_string = start, len(text), False
    while pos < n:
        quote_idx = text.find('"', pos)
        if not in_string:
            end_idx = text.find(tag, pos)
            if end_idx != -1 and (quote_idx == -1 or end_idx < quote_idx):
                return end_idx
            if quote_idx == -1:
                return -1
            in_string, pos = True, quote_idx + 1
        else:
            if quote_idx == -1:
                return -1
            bs_idx = text.find("\\", pos, quote_idx)
            in_string, pos = (False, quote_idx + 1) if bs_idx == -1 else (True, bs_idx + 2)
    return -1


def strip_trailing_partial_tag_outside_strings(text: str, tag: str, *, quotes: str = "'\"") -> str:
    """Strip a trailing proper prefix of *tag* only when the tail is outside quoted strings."""
    quote: str | None = None
    escaped = False
    for ch in text:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in quotes:
            quote = ch
    return text if quote is not None else strip_trailing_partial_marker(text, tag)


def strip_trailing_partial_tag_outside_json_strings(text: str, tag: str) -> str:
    """Strip a trailing proper prefix of *tag* only when outside JSON double-quoted strings."""
    return strip_trailing_partial_tag_outside_strings(text, tag, quotes='"')


def parse_streaming_json_candidate(
    json_text: str, normalizer: Callable[[Any, Any, bool], list[dict]]
) -> tuple[list[dict], bool, bool]:
    """Parse a streaming JSON tool-call candidate into ``(calls, is_complete, definitely_non_tool)``."""
    stripped = json_text.strip()
    if not stripped:
        return [], False, False
    if not stripped.startswith(("{", "[")):
        return [], False, True

    complete = is_complete_json(stripped)
    try:
        safe_obj, _ = partial_json_loads(stripped, Allow.ALL & ~Allow.STR)
    except PARTIAL_JSON_ERRORS:
        try:
            partial_json_loads(stripped, Allow.ALL)
        except PARTIAL_JSON_ERRORS:
            return [], complete, True
        return [], complete, complete

    try:
        partial_obj, _ = partial_json_loads(stripped, Allow.ALL)
    except PARTIAL_JSON_ERRORS:
        partial_obj = safe_obj

    if calls := normalizer(safe_obj, partial_obj, complete):
        return calls, complete, False
    if complete:
        return [], True, True
    if isinstance(partial_obj, list) and any(not isinstance(elt, dict) for elt in partial_obj):
        return [], False, True
    return [], False, False


def scan_delimited_spans(
    text: str, start_token: str, end_token: str, scan_pos: int = 0
) -> tuple[list[tuple[str, bool]], list[tuple[int, int]], int, int | None, bool]:
    """Partition ``text[scan_pos:]`` into visible prose ranges and delimited call spans."""
    pos = next_scan_pos = scan_pos
    pending_tail_start: int | None = None
    in_open_call = False
    spans: list[tuple[str, bool]] = []
    visible_parts: list[tuple[int, int]] = []
    start_len, end_len, text_len = len(start_token), len(end_token), len(text)

    while pos < text_len:
        if (call_start := text.find(start_token, pos)) == -1:
            tail = text[pos:]
            safe_tail = strip_trailing_partial_marker(tail, start_token)
            safe_end = pos + len(safe_tail)
            if safe_tail:
                visible_parts.append((pos, safe_end))
            if len(safe_tail) < len(tail):
                pending_tail_start = safe_end
            next_scan_pos = safe_end
            break
        if call_start > pos:
            visible_parts.append((pos, call_start))
        body_start = call_start + start_len
        if (call_end := text.find(end_token, body_start)) == -1:
            spans.append((text[body_start:], False))
            in_open_call, next_scan_pos = True, call_start
            break
        spans.append((text[body_start:call_end], True))
        pos = next_scan_pos = call_end + end_len
    return spans, visible_parts, next_scan_pos, pending_tail_start, in_open_call


def collect_visible_segments(text: str, visible_parts: Sequence[tuple[int, int]], emitted_pos: int) -> tuple[str, int]:
    """Extract unemitted visible content from *visible_parts* advancing *emitted_pos*."""
    chunks: list[str] = []
    for seg_start, seg_end in visible_parts:
        if seg_end > emitted_pos:
            chunks.append(text[max(seg_start, emitted_pos) : seg_end])
            emitted_pos = seg_end
    return "".join(chunks), emitted_pos


def buffer_delimiter_delta(
    buffered: str,
    delta_text: str,
    markers: Sequence[str],
) -> tuple[str, str]:
    """Withhold trailing partial prefixes of *markers* across streaming deltas."""
    combined = buffered + delta_text
    if any(combined.endswith(tag) for tag in markers):
        return combined, ""
    for tag in markers:
        for i in range(1, len(tag)):
            if combined.endswith(tag[:i]):
                return combined[:-i], combined[-i:]
    return combined, ""
