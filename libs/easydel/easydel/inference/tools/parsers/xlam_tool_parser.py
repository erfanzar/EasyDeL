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

"""xLAM tool parser for fenced JSON, ``[TOOL_CALLS]``, ``<tool_call>``, and bare JSON."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, DeltaToolCall, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ..utils import (
    consume_space,
    find_tag_outside_json_strings,
    is_complete_json,
    strip_trailing_partial_tag_outside_json_strings,
    trailing_prefix_len_any,
)
from ._engine import RAW_JSON_ERRORS, find_earliest_marker
from ._json_engine import (
    FencedJsonToolParser,
    build_json_tool_calls,
    decode_json_after_marker,
    normalize_call_dict,
    scan_code_fence_batch,
)

logger = get_logger(__name__)


def _valid_call_dicts(obj: Any, *, partial_obj: Any = None) -> list[dict]:
    items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
    p_items = partial_obj if isinstance(partial_obj, list) else ([partial_obj] if isinstance(partial_obj, dict) else [])
    return [
        norm
        for idx, item in enumerate(items)
        if (
            norm := normalize_call_dict(
                item, partial_item=p_items[idx] if idx < len(p_items) else None, accept_parameters=True
            )
        )
        is not None
    ]


@ToolParserManager.register_module("xlam")  # pyright: ignore[reportUntypedClassDecorator]
class xLAMToolParser(FencedJsonToolParser):
    """Tool parser for xLAM models with flexible JSON wrapper formats."""

    _WRAPPER_MARKERS = ("[TOOL_CALLS]", "<tool_call>", "```")
    _SCAN_MARKERS = ("[TOOL_CALLS]", "<tool_call>", "```", "</think>")

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the xLAM tool parser."""
        super().__init__(tokenizer)
        self.thinking_tag_pattern = r"</think>([\s\S]*)"
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._init_fenced_state()
        self.prev_tool_calls: list[dict] = []
        self.streamed_args: list[str] = self.streamed_args_for_tool
        self.current_tools_sent: list[bool] = []
        self._awaiting_post_think_json = False

    def get_tool_machinery_hints(self) -> Sequence[str]:
        return tuple(dict.fromkeys((*super().get_tool_machinery_hints(), "[", "{", *self._SCAN_MARKERS)))

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        if self._streaming_initialized:
            return self._buffering_tool_call
        if (stripped := current_text.lstrip()).startswith(("{", "[")):
            return not is_complete_json(stripped)
        if current_text.count("<tool_call>") > current_text.count("</tool_call>") or current_text.count("```") % 2 == 1:
            return True
        if "[TOOL_CALLS]" in current_text:
            after = current_text.split("[TOOL_CALLS]", 1)[1].strip()
            return not after or (after.startswith(("[", "{")) and not is_complete_json(after))
        return trailing_prefix_len_any(current_text, self._SCAN_MARKERS) > 0

    def flush_streaming_content(self) -> str:
        suppress = (not self._bare_decided_plain and self._emitted_tool_call) or (
            self._active_wrapper not in (None, "PLAIN_FENCE") and self._current_wrapper_emitted
        )
        pending = self._flush_fenced_content(suppress=suppress)
        if not suppress:
            self._awaiting_post_think_json = False
        return pending

    def _normalize_streaming_obj(self, safe_obj: object, partial_obj: object, complete: bool) -> list[dict]:
        del complete
        return _valid_call_dicts(safe_obj, partial_obj=partial_obj)

    def _emit_calls_delta(self, calls: list[dict], *, complete: bool) -> list[DeltaToolCall]:
        deltas = super()._emit_calls_delta(calls, complete=complete)
        self.prev_tool_calls, self.streamed_args = self.prev_tool_call_arr, self.streamed_args_for_tool
        self.current_tools_sent = [bool(tid) for tid in self._stream_tool_ids]
        return deltas

    def _extract_wrapped_payloads(self, text: str) -> tuple[list[dict], str | None]:
        calls, content_parts, pos, n = [], [], 0, len(text)
        while pos < n:
            if (found := find_earliest_marker(text, self._WRAPPER_MARKERS, pos)) is None:
                content_parts.append(text[pos:])
                break
            start_idx, marker = found
            if marker == "[TOOL_CALLS]":
                decoded = decode_json_after_marker(text, start_idx + len(marker))
                if decoded is not None and (block_calls := _valid_call_dicts(decoded[0])):
                    content_parts.append(text[pos:start_idx])
                    calls.extend(block_calls)
                    pos = decoded[1]
                else:
                    end_m = start_idx + len(marker)
                    content_parts.append(text[pos:end_m])
                    pos = end_m
                continue
            if marker == "<tool_call>":
                body_start = start_idx + len(marker)
                if (end_idx := find_tag_outside_json_strings(text, "</tool_call>", body_start)) == -1:
                    content_parts.append(text[pos:])
                    break
                block_end, body = end_idx + len("</tool_call>"), text[body_start:end_idx]
            else:
                if (scanned := scan_code_fence_batch(text, start_idx)) is None:
                    content_parts.append(text[pos:])
                    break
                block_end, _, body = scanned

            block_calls = []
            if body is not None:
                try:
                    block_calls = _valid_call_dicts(json.loads(body.strip()))
                except RAW_JSON_ERRORS:
                    pass
            content_parts.append(text[pos : start_idx if block_calls else block_end])
            calls.extend(block_calls)
            pos = block_end
        return calls, ("".join(content_parts).strip() or None)

    def preprocess_model_output(self, model_output: str) -> tuple[str | None, str | None]:
        """Extract potential tool call JSON and remaining prose from *model_output*."""
        if thinking_match := re.search(self.thinking_tag_pattern, model_output):
            content = model_output[: thinking_match.start() + len("</think>")].strip()
            tail = thinking_match.group(1).strip()
            if tail.startswith(("[", "{")) and is_complete_json(tail):
                return content or None, tail
            wrapped_calls, extra = self._extract_wrapped_payloads(tail)
            if wrapped_calls:
                return (f"{content}\n{extra}".strip() if extra else (content or None)), json.dumps(
                    wrapped_calls, ensure_ascii=False
                )

        wrapped_calls, remaining = self._extract_wrapped_payloads(model_output)
        if wrapped_calls:
            return remaining, json.dumps(wrapped_calls, ensure_ascii=False)

        stripped = model_output.strip()
        if stripped.startswith(("[", "{")) and (
            is_complete_json(stripped) or ("{" in stripped and '"name"' in stripped and '"arguments"' in stripped)
        ):
            return None, stripped
        return model_output, None

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract xLAM tool calls from a complete model response."""
        del request
        try:
            content, payload = self.preprocess_model_output(model_output)
            if not payload or not (normalized := _valid_call_dicts(json.loads(payload))):
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls(normalized, id_factory=lambda idx: f"call_{idx}_{uuid4().hex}"),
                content=content or None,
            )
        except Exception as e:
            logger.exception("Error extracting tool calls: %s", str(e))
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _skip_bare_json(self, stripped: str) -> bool:
        return stripped.startswith("[TOOL_CALLS]") or (stripped != "[" and "[TOOL_CALLS]".startswith(stripped))

    def _on_midstream_init(self, previous_text: str) -> None:
        if previous_text.rstrip().endswith("</think>"):
            self._awaiting_post_think_json = True

    def _pre_scan_wrapper(self, current_text: str, content_parts: list[str]) -> str | None:
        del content_parts
        if not self._awaiting_post_think_json:
            return None
        if (pos_ws := consume_space(self._cursor, current_text)) >= len(current_text):
            self._buffering_tool_call = pos_ws > self._cursor
            return "break"
        ch = current_text[pos_ws]
        if ch == "[":
            after_ws = current_text[pos_ws:]
            if after_ws == "[":
                self._buffering_tool_call = True
                return "break"
            if after_ws.startswith("[TOOL_CALLS]") or "[TOOL_CALLS]".startswith(after_ws):
                self._awaiting_post_think_json = False
                return "continue"
        if ch in "[{":
            self._active_wrapper, self._wrapper_start, self._wrapper_body_start = "THINK_JSON", self._cursor, pos_ws
            self._current_wrapper_emitted = self._awaiting_post_think_json = False
            self._buffering_tool_call = True
            return "continue"
        self._awaiting_post_think_json = False
        return None

    def _on_wrapper_marker(self, marker: str, start_idx: int, current_text: str, content_parts: list[str]) -> bool:
        if marker != "</think>":
            return False
        after_think = start_idx + len("</think>")
        content_parts.append(current_text[self._cursor : after_think])
        self._cursor, self._awaiting_post_think_json, self._buffering_tool_call = after_think, True, False
        return True

    def _emit_open_wrapper_calls(self, calls: list[dict], tool_deltas: list[DeltaToolCall]) -> None:
        if calls:
            deltas = self._emit_combined_calls(calls, complete=False)
            self._current_wrapper_emitted = self._current_wrapper_emitted or bool(deltas)
            tool_deltas.extend(deltas)
        self._buffering_tool_call = True

    def _step_extra_wrapper(self, current_text: str, content_parts: list[str], tool_deltas: list[DeltaToolCall]) -> bool:
        if self._active_wrapper == "<tool_call>":
            if (end_idx := find_tag_outside_json_strings(current_text, "</tool_call>", self._wrapper_body_start)) != -1:
                calls, _, _ = self._parse_streaming_json(current_text[self._wrapper_body_start : end_idx])
                self._finish_wrapper(calls, current_text, end_idx + len("</tool_call>"), content_parts, tool_deltas)
                return True
            raw_body = strip_trailing_partial_tag_outside_json_strings(
                current_text[self._wrapper_body_start :], "</tool_call>"
            )
            self._emit_open_wrapper_calls(self._parse_streaming_json(raw_body)[0], tool_deltas)
            return False

        if (decoded := decode_json_after_marker(current_text, self._wrapper_body_start)) is not None:
            self._finish_wrapper(_valid_call_dicts(decoded[0]), current_text, decoded[1], content_parts, tool_deltas)
            return True
        calls, _, non_tool = self._parse_streaming_json(current_text[self._wrapper_body_start :])
        if non_tool and not self._current_wrapper_emitted:
            emit_to = self._wrapper_body_start + (1 if self._active_wrapper == "THINK_JSON" else 0)
            content_parts.append(current_text[self._cursor : emit_to])
            self._cursor, self._active_wrapper, self._buffering_tool_call = emit_to, None, False
            return True
        self._emit_open_wrapper_calls(calls, tool_deltas)
        return False
