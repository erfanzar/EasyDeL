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

"""Hermes model tool call parser for ``<tool_call>{...}</tool_call>`` outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

import partial_json_parser  # pyright: ignore[reportMissingTypeStubs]
from eformer.loggings import get_logger
from partial_json_parser.core.options import Allow  # pyright: ignore[reportMissingTypeStubs]
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ..utils import PARTIAL_JSON_ERRORS, stable_json_stream_prefix, strip_trailing_partial_marker
from ._engine import RAW_JSON_ERRORS
from ._json_engine import SkipTagRegionJsonParser, scan_skip_tag_regions

logger = get_logger(__name__)


@ToolParserManager.register_module("hermes")  # pyright: ignore[reportUntypedClassDecorator]
class HermesToolParser(SkipTagRegionJsonParser):
    """Tool call parser for NousResearch Hermes ``<tool_call>{...}</tool_call>`` outputs."""

    TOOL_CALL_START: str = "<tool_call>"
    TOOL_CALL_END: str = "</tool_call>"
    skip_tag_pair = ("<scratch_pad>", "</scratch_pad>")

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Hermes parser and pre-encode delimiter tokens."""
        super().__init__(tokenizer)
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self.tool_call_start_token: str = self.TOOL_CALL_START
        self.tool_call_end_token: str = self.TOOL_CALL_END
        start_re, end_re = re.escape(self.tool_call_start_token), re.escape(self.tool_call_end_token)
        self.tool_call_regex = re.compile(rf"{start_re}(.*?){end_re}|{start_re}(.*)", re.DOTALL)
        self.scratch_pad_regex = re.compile(r"<scratch_pad>.*?(?:</scratch_pad>|\Z)", re.DOTALL)
        self.tool_call_start_token_ids = self.model_tokenizer.encode(
            self.tool_call_start_token, add_special_tokens=False
        )
        self.tool_call_end_token_ids = self.model_tokenizer.encode(self.tool_call_end_token, add_special_tokens=False)
        self._reset_streaming_state(0)

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_skip_region_state(emitted_pos)
        self._region_to_emitted_index: dict[int, int] = {}

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Hermes tool calls, ignoring ``<scratch_pad>`` blocks."""
        del request
        try:
            regions = scan_skip_tag_regions(
                model_output, self.tool_call_start_token, self.tool_call_end_token, self.skip_tag_pair
            )[0]
            if not regions:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            tool_calls: list[ToolCall] = []
            content_parts: list[str] = []
            content_start = 0
            for start, body, end in regions:
                content_parts.append(model_output[content_start:start])
                content_start = end if end is not None else len(model_output)
                try:
                    call = json.loads(body)
                except RAW_JSON_ERRORS:
                    continue
                if isinstance(call, dict) and isinstance(call.get("name"), str) and call["name"]:
                    tool_calls.append(
                        ToolCall(
                            type="function",
                            function=FunctionCall(
                                name=call["name"], arguments=json.dumps(call.get("arguments", {}), ensure_ascii=False)
                            ),
                        )
                    )
            if not tool_calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            content_parts.append(model_output[content_start:])
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content="".join(content_parts) or None
            )
        except Exception:
            logger.exception("Failed to extract Hermes tool calls from model output")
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
        """Emit stable JSON argument prefixes and content outside ``<tool_call>`` blocks."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        self._begin_skip_region_stream(previous_text, current_text)
        try:
            regions, content_delta = self._scan_skip_regions(current_text)
            deltas: list[DeltaToolCall] = []
            for start, body, end in regions:
                assigned = self._region_to_emitted_index.get(start)
                announced = (
                    assigned is not None and assigned < len(self._tool_name_sent) and self._tool_name_sent[assigned]
                )
                try:
                    call = (
                        json.loads(body)
                        if end is not None
                        else partial_json_parser.loads(
                            strip_trailing_partial_marker(body, self.tool_call_end_token),
                            Allow.ALL if announced else Allow.ALL & ~Allow.STR,
                        )
                    )
                except PARTIAL_JSON_ERRORS:
                    continue
                if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
                    continue
                if assigned is None:
                    assigned = len(self._region_to_emitted_index)
                    self._region_to_emitted_index[start] = assigned

                target: str | None = None
                if "arguments" in call or end is not None:
                    raw_args = call.get("arguments", {})
                    serialized = json.dumps(raw_args, ensure_ascii=False)
                    target = (
                        serialized
                        if end is not None
                        else (
                            ""
                            if isinstance(raw_args, (int, float)) and not isinstance(raw_args, bool)
                            else stable_json_stream_prefix(serialized)
                        )
                    )
                self._emit_slot_delta(deltas, assigned, call["name"], target, record=call)

            if deltas or content_delta or self._pending_tail_start is not None:
                return DeltaMessage(tool_calls=deltas, content=content_delta)
            return None
        except Exception:
            logger.exception("Error trying to handle Hermes streaming tool call")
            return None
