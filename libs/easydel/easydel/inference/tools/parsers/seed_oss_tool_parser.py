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

"""Tool parser for Seed OSS ``<seed:think>`` / ``<seed:tool_call>`` / bare ``<function=...>``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
)
from ..abstract_tool import ToolParserManager
from ..utils import trailing_prefix_len_any
from ._engine import build_delta_message, emit_prose_with_hold, init_cursor_stream
from ._schema_params import get_arguments_config
from ._xml_engine import (
    XmlFunctionStreamParser,
    find_tag_skipping_xml_params,
    generate_xml_tool_call_id,
    is_valid_xml_func_name,
    iter_xml_parameters,
    safe_convert_param_value,
)

logger = get_logger(__name__)


@ToolParserManager.register_module("seed_oss")  # pyright: ignore[reportUntypedClassDecorator]
class SeedOssToolParser(XmlFunctionStreamParser):
    """Tool parser for Seed OSS outputs with thinking suppression and bare/wrapped XML calls."""

    TOOL_CALL_START = "<seed:tool_call>"
    TOOL_CALL_END = "</seed:tool_call>"

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Seed OSS tool parser."""
        super().__init__(tokenizer)
        self.think_start_token, self.think_end_token = "<seed:think>", "</seed:think>"
        self._init_xml_tokens(
            start_token=self.TOOL_CALL_START,
            end_token=self.TOOL_CALL_END,
            func_prefix="<function=",
            func_end="</function>",
            param_prefix="<parameter=",
            param_end="</parameter>",
            require_tokenizer=False,
            vocab_error="Seed_Oss XML parser: tokenizer did not include <seed:tool_call> or its closing tag.",
        )
        self.think_end_token_id = self.vocab.get(self.think_end_token)

    @staticmethod
    def _new_scan_state() -> dict[str, Any]:
        return {"scan_pos": 0, "in_think": False, "think_pos": 0, "saw_think": False, "saw_tool": False}

    def _reset_streaming_state(self) -> None:
        self._init_xml_stream_fields()
        self.current_tool_id = -1  # type: ignore[assignment]
        self._stream_calls: list[dict] = []
        self._stream_content_sent = self._closed_emit_index = 0
        self.is_thinking_end = False
        self._scan_state = self._new_scan_state()

    def _find_tag(self, text: str, target_tag: str, start: int, limit: int) -> int:
        return find_tag_skipping_xml_params(
            text,
            target_tag,
            start,
            limit,
            param_prefix=self.parameter_prefix,
            param_end=self.parameter_end_token,
            func_end=self.function_end_token,
            env_end=self.tool_call_end_token,
        )

    def _scan_one_region(
        self, text: str, start_idx: int, kind: str
    ) -> tuple[tuple[int, int | None, str] | None, int, bool]:
        n = len(text)
        if kind == "envelope":
            end_env = self._find_tag(text, self.tool_call_end_token, start_idx + len(self.tool_call_start_token), n)
            if end_env == -1:
                return (start_idx, None, "envelope"), start_idx, True
            end_after = end_env + len(self.tool_call_end_token)
            return (start_idx, end_after, "envelope"), end_after, False

        name_start = start_idx + len(self.tool_call_prefix)
        if (gt_idx := text.find(">", name_start)) == -1:
            candidate = text[name_start:]
            if (bad_lt := candidate.find("<")) != -1:
                return None, name_start + bad_lt, False
            return (
                (None, name_start, False)
                if ("\n" in candidate or "\r" in candidate)
                else ((start_idx, None, "bare"), start_idx, True)
            )
        if (lt_idx := text.find("<", name_start, gt_idx)) != -1:
            return None, lt_idx, False
        if not is_valid_xml_func_name(text[name_start:gt_idx]):
            return None, gt_idx + 1, False
        if (close_fn := self._find_tag(text, self.function_end_token, gt_idx + 1, n)) == -1:
            return (start_idx, None, "bare"), start_idx, True
        end_after = close_fn + len(self.function_end_token)
        return (start_idx, end_after, "bare"), end_after, False

    def _consume_think_until_end(
        self, text: str, state: dict[str, Any], search_from: int, open_pos: int, *, incremental: bool
    ) -> int | None:
        """Advance past ``</seed:think>`` or record in-think cursor; returns next pos or ``None`` if still open."""
        if (close_think := text.find(self.think_end_token, search_from)) == -1:
            if incremental:
                state["in_think"] = True
                state["think_pos"] = max(search_from, len(text) - len(self.think_end_token))
                state["scan_pos"] = open_pos
            return None
        if incremental:
            self.is_thinking_end = True
        state["in_think"] = False
        state["scan_pos"] = close_think + len(self.think_end_token)
        return state["scan_pos"]

    def _scan_regions(
        self, text: str, state: dict[str, Any], *, incremental: bool
    ) -> tuple[list[tuple[int, int | None, str]], bool]:
        """Scan tool regions outside ``<seed:think>`` blocks (shared stateless & O(N) streaming path)."""
        regions: list[tuple[int, int | None, str]] = []
        n, pos = len(text), state["scan_pos"]
        max_marker = max(
            len(self.think_start_token),
            len(self.think_end_token),
            len(self.tool_call_start_token),
            len(self.tool_call_prefix),
        )

        if state["in_think"]:
            if (
                next_pos := self._consume_think_until_end(
                    text, state, state["think_pos"], state["scan_pos"], incremental=incremental
                )
            ) is None:
                return regions, True
            pos = next_pos

        if not state["saw_think"] and not state["saw_tool"] and pos == 0 and self.think_end_token in text:
            first_open = self._find_tag(text, self.think_start_token, 0, n)
            first_close = self._find_tag(text, self.think_end_token, 0, n)
            if first_close != -1 and (first_open == -1 or first_close < first_open):
                pos = state["scan_pos"] = first_close + len(self.think_end_token)
                if incremental:
                    self.is_thinking_end = True

        while pos < n:
            unmatched = (
                text.find(self.think_end_token, pos)
                if (incremental and not state["saw_think"] and not state["saw_tool"])
                else -1
            )
            candidates = [
                (idx, kind)
                for idx, kind in (
                    (unmatched, "unmatched_close"),
                    (text.find(self.think_start_token, pos), "think"),
                    (text.find(self.tool_call_start_token, pos), "envelope"),
                    (text.find(self.tool_call_prefix, pos), "bare"),
                )
                if idx != -1
            ]
            if not candidates:
                if incremental:
                    state["scan_pos"] = max(pos, n - max_marker)
                break
            start_idx, kind = min(candidates, key=lambda pair: pair[0])
            if kind == "unmatched_close":
                self.is_thinking_end = True
                pos = state["scan_pos"] = start_idx + len(self.think_end_token)
                continue
            if kind == "think":
                state["saw_think"] = True
                next_pos = self._consume_think_until_end(
                    text, state, start_idx + len(self.think_start_token), start_idx, incremental=incremental
                )
                if next_pos is None:
                    return regions, True
                pos = next_pos
                continue

            if kind == "envelope":
                state["saw_tool"] = True
            region, next_pos, should_break = self._scan_one_region(text, start_idx, kind)
            if region is not None:
                if kind == "bare" and (region[1] is not None or ">" in text[start_idx:]):
                    state["saw_tool"] = True
                regions.append(region)
            pos = state["scan_pos"] = next_pos
            if should_break:
                break
        return regions, False

    def _extract_functions_from_region(
        self, region_text: str, kind: str, *, region_closed: bool = False
    ) -> list[tuple[str, str, bool]]:
        body = region_text[len(self.tool_call_start_token) :] if kind == "envelope" else region_text
        if kind == "envelope" and body.endswith(self.tool_call_end_token):
            body = body[: -len(self.tool_call_end_token)]
        return self._extract_xml_functions(
            body,
            prefix=self.tool_call_prefix,
            func_end=self.function_end_token,
            param_prefix=self.parameter_prefix,
            param_end=self.parameter_end_token,
            env_end=self.tool_call_end_token,
            region_closed=region_closed,
            stop_on_unclosed=True,
        )

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from a complete model output (stateless)."""
        if self.tool_call_prefix not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            regions, _ = self._scan_regions(model_output, self._new_scan_state(), incremental=False)
            tools, tool_calls, first_start = (request.tools if request else None), [], None
            for start_idx, end_idx, kind in regions:
                region_text = model_output[start_idx : end_idx if end_idx is not None else len(model_output)]
                region_calls = [
                    parsed
                    for fn_name, params_text, _ in self._extract_functions_from_region(
                        region_text, kind, region_closed=end_idx is not None
                    )
                    if (
                        parsed := self._parse_tagged_function_call(
                            f"{fn_name}>{params_text}",
                            tools,
                            param_prefix=self.parameter_prefix,
                            param_end=self.parameter_end_token,
                        )
                    )
                    is not None
                ]
                if region_calls:
                    first_start = start_idx if first_start is None else first_start
                    tool_calls.extend(region_calls)
            if not tool_calls or first_start is None:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return self._build_batch_result(model_output, tool_calls, first_start)
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        del delta_text
        markers = (self.tool_call_start_token, self.tool_call_prefix)
        if self._streaming_initialized:
            return self.is_tool_call_started or (
                not self._scan_state["in_think"]
                and trailing_prefix_len_any(current_text[self._stream_content_sent :], markers) > 0
            )
        regions, active_thinking = self._scan_regions(current_text, self._new_scan_state(), incremental=False)
        if regions and regions[-1][1] is None:
            return True
        if active_thinking:
            return False
        tail_start = regions[-1][1] if regions and regions[-1][1] is not None else 0
        return trailing_prefix_len_any(current_text[tail_start:], markers) > 0

    def flush_streaming_content(self) -> str:
        pending = "" if self.is_tool_call_started else self.accumulated_text[self._stream_content_sent :]
        self.accumulated_text, self._stream_content_sent = "", 0
        return pending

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
        """Extract tool calls incrementally during streaming generation."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids
        init_cursor_stream(self, previous_text, cursor_attr="_stream_content_sent")
        self.accumulated_text = current_text
        regions, active_thinking = self._scan_regions(current_text, self._scan_state, incremental=True)
        in_open_region = self.is_tool_call_started = bool(regions and regions[-1][1] is None)

        content_parts: list[str] = []
        for start_idx, end_idx, _ in regions:
            if self._stream_content_sent < start_idx:
                content_parts.append(current_text[self._stream_content_sent : start_idx])
            if end_idx is None:
                self._stream_content_sent = start_idx
                break
            self._stream_content_sent = max(self._stream_content_sent, end_idx)

        if not in_open_region and self._stream_content_sent < len(current_text):
            if active_thinking:
                content_parts.append(current_text[self._stream_content_sent :])
                self._stream_content_sent = len(current_text)
            else:
                self._stream_content_sent, _ = emit_prose_with_hold(
                    current_text,
                    self._stream_content_sent,
                    (self.tool_call_start_token, self.tool_call_prefix),
                    content_parts,
                )

        deltas: list[DeltaToolCall] = []
        tools, emit_index = (request.tools if request else None), self._closed_emit_index
        for start_idx, end_idx, kind in regions:
            region_text = current_text[start_idx : end_idx if end_idx is not None else len(current_text)]
            for name, params_body, closed in self._extract_functions_from_region(
                region_text, kind, region_closed=end_idx is not None
            ):
                if not is_valid_xml_func_name(name):
                    continue
                index, emit_index = emit_index, emit_index + 1
                first = index >= len(self._stream_calls)
                if first:
                    self._stream_calls.append({"id": generate_xml_tool_call_id(), "count": 0, "closed": False})
                    self.streamed_args_for_tool.append("")
                    self.prev_tool_call_arr.append({"name": name, "arguments": "{}"})
                state, parts, config = (
                    self._stream_calls[index],
                    (["{"] if first else []),
                    get_arguments_config(name, tools),
                )
                for key, value in iter_xml_parameters(
                    params_body, param_prefix=self.parameter_prefix, param_end=self.parameter_end_token, is_closed=closed
                )[state["count"] :]:
                    converted = safe_convert_param_value(value, key, config, name)
                    parts.append(
                        f"{', ' if state['count'] else ''}{json.dumps(key, ensure_ascii=False)}: {json.dumps(converted, ensure_ascii=False)}"
                    )
                    state["count"] += 1
                if closed and not state["closed"]:
                    parts.append("}")
                    state["closed"] = True
                if first or (fragment := "".join(parts)):
                    fragment = "".join(parts)
                    self.streamed_args_for_tool[index] += fragment
                    deltas.append(
                        DeltaToolCall(
                            index=index,
                            id=state["id"] if first else None,
                            type="function" if first else None,
                            function=DeltaFunctionCall(name=name if first else None, arguments=fragment or None),
                        )
                    )
                if closed:
                    self.prev_tool_call_arr[index]["arguments"] = self.streamed_args_for_tool[index]
                self.current_tool_index, self.current_function_name, self.current_tool_id = index, name, state["id"]
                self.header_sent = self.json_started = True
                self.json_closed, self.in_function, self.param_count = (
                    state["closed"],
                    not state["closed"],
                    state["count"],
                )
            if end_idx is not None:
                self._closed_emit_index = emit_index

        return build_delta_message("".join(content_parts), deltas)
