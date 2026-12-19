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

"""Tool parser implementation for Hunyuan A13B models."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
)
from ..abstract_tool import ToolParserManager
from ..utils import stable_json_stream_prefix
from ._engine import decode_json_at, serialize_arguments
from ._json_engine import (
    DelimitedJsonBlockParser,
    build_json_tool_calls,
    normalize_call_dict,
    parse_delimited_json_blocks_batch,
    parse_or_partial_json_object,
)


@ToolParserManager.register_module("hunyuan_a13b")  # pyright: ignore[reportUntypedClassDecorator]
class HunyuanA13BToolParser(DelimitedJsonBlockParser):
    """Tool parser for Hunyuan A13B ``<tool_calls>[...]</tool_calls>`` outputs."""

    payload_kind = "array"
    skip_tag_pair = ("<think>", "</think>")
    track_complete_only = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Hunyuan A13B tool parser."""
        super().__init__(tokenizer)
        self.bot_string, self.eot_string = "<tool_calls>", "</tool_calls>"
        self._reset_streaming_state(0)
        self._emitted_content_pos = None

    def _get_block_markers(self) -> tuple[str, str]:
        return self.bot_string, self.eot_string

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._reset_block_state(emitted_pos)
        self.streamed_args: list[str] = []
        self.prev_tool_calls: list[dict] = []
        self.current_tools_sent: list[bool] = []
        self.streaming_state: dict[str, Any] = {"current_tool_index": -1, "tool_ids": [], "sent_tools": []}

    def _make_call_id(self, idx: int) -> str:
        return f"call_{idx}_{uuid4()}"

    def _before_slot_emit(self, idx: int) -> None:
        self._ensure_state_arrays(idx + 1)
        while len(self.streamed_args) <= idx:
            self.streamed_args.append("")

    def _after_slot_emit(self, idx: int, first: bool, args_diff: str, safe_json: str) -> None:
        if first:
            self.streaming_state["tool_ids"][idx] = self._tool_call_ids[idx]
            self.streaming_state["sent_tools"][idx]["sent_name"] = True
            self.streaming_state["current_tool_index"] = idx
            self.current_tools_sent[idx] = True
        if args_diff:
            state = self.streaming_state["sent_tools"][idx]
            state["sent_arguments_prefix"], state["sent_arguments"] = True, safe_json
            self.streamed_args[idx] = safe_json

    def _sync_tracked_calls(self, new_closed: list[dict], open_calls: list[dict], *, always_assign: bool = True) -> None:
        super()._sync_tracked_calls(new_closed, open_calls, always_assign=always_assign)
        if self.prev_tool_call_arr:
            self.prev_tool_calls = list(self.prev_tool_call_arr)

    def preprocess_model_output(self, model_output: str) -> tuple[str | None, str | None]:
        """Extract JSON payload outside ``<think>`` blocks, returning ``(content, payload)``."""
        merged_calls, valid_blocks = [], 0
        first_valid: tuple[int, str] | None = None
        first_non_list: tuple[int, str] | None = None
        for start, parsed, raw_payload in parse_delimited_json_blocks_batch(
            model_output, self.bot_string, self.eot_string, skip_tag_pair=self.skip_tag_pair
        ):
            if isinstance(parsed, list):
                first_valid = (start, raw_payload) if first_valid is None else first_valid
                valid_blocks += 1
                merged_calls.extend(parsed)
            elif first_non_list is None:
                first_non_list = (start, raw_payload)
        if first_valid is not None:
            payload = first_valid[1] if valid_blocks == 1 else json.dumps(merged_calls, ensure_ascii=False)
            return model_output[: first_valid[0]], payload
        if first_non_list is not None:
            return model_output[: first_non_list[0]], first_non_list[1]
        return model_output, None

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from a complete Hunyuan A13B response."""
        del request
        try:
            content, payload = self.preprocess_model_output(model_output)
            if not payload:
                return ExtractedToolCallInformation(
                    tools_called=False, tool_calls=[], content=content.replace("助手：", "", 1) if content else content
                )
            parsed = json.loads(payload)
            normalized = (
                [c for item in parsed if (c := normalize_call_dict(item)) is not None]
                if isinstance(parsed, list)
                else []
            )
            if not normalized:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=build_json_tool_calls(normalized, id_factory=lambda _: f"call_{uuid4()}"),
                content=content if (content and content.strip()) else None,
            )
        except Exception:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _try_parse_json_tools(self, current_text: str) -> None:
        if (pair := decode_json_at(current_text, 0)) is not None and isinstance(pair[0], list):
            self.prev_tool_call_arr = self.prev_tool_calls = pair[0]

    def _ensure_state_arrays(self, tool_count: int) -> None:
        while len(self.streaming_state["sent_tools"]) < tool_count:
            self.streaming_state["sent_tools"].append(
                {"sent_name": False, "sent_arguments_prefix": False, "sent_arguments": ""}
            )
            self.streaming_state["tool_ids"].append(None)
            self.current_tools_sent.append(False)

    def _handle_tool_args_streaming(self, current_text: str, current_idx: int, tool_count: int) -> DeltaMessage | None:
        if not (0 <= current_idx < tool_count) or not self.current_tools_sent[current_idx]:
            return None
        call, _, _, complete, malformed = parse_or_partial_json_object(current_text, 0)
        if malformed or not isinstance(call, dict) or "arguments" not in call:
            return None
        args_text = serialize_arguments(call["arguments"])
        if not complete:
            args_text = stable_json_stream_prefix(args_text)
        state = self.streaming_state["sent_tools"][current_idx]
        sent_args = state["sent_arguments"]
        if not args_text.startswith(sent_args) or not (args_diff := args_text[len(sent_args) :]):
            return None
        state["sent_arguments_prefix"], state["sent_arguments"] = True, args_text
        while len(self.streamed_args) <= current_idx:
            self.streamed_args.append("")
        self.streamed_args[current_idx] = args_text
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=current_idx,
                    function=DeltaFunctionCall(arguments=args_diff).model_dump(exclude_none=True),
                )
            ]
        )
