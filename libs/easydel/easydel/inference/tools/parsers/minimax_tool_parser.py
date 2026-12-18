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

"""Minimax tool parser with ``<think>`` filtering and multi-object JSON support."""

from __future__ import annotations

import re
from collections.abc import Sequence

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import (
    ChatCompletionRequest,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    ToolCall,
)
from ..abstract_tool import ToolParserManager
from ._engine import build_delta_message
from ._json_engine import (
    SkipTagRegionJsonParser,
    build_json_tool_calls,
    decode_json_call_sequence,
    normalize_call_dict,
    scan_skip_tag_regions,
)
from .utils import stream_json_calls

logger = get_logger(__name__)


@ToolParserManager.register_module("minimax")  # pyright: ignore[reportUntypedClassDecorator]
class MinimaxToolParser(SkipTagRegionJsonParser):
    """Tool parser for Minimax ``<tool_calls>...</tool_calls>`` outputs."""

    skip_tag_pair = ("<think>", "</think>")

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Minimax tool parser."""
        super().__init__(tokenizer)
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self.tool_call_start_token = "<tool_calls>"
        self.tool_call_end_token = "</tool_calls>"
        self.thinking_tag_pattern = r"<think>(.*?)</think>"
        self.tool_call_regex = re.compile(r"<tool_calls>(.*?)</tool_calls>|<tool_calls>(.*)", re.DOTALL)
        self._reset_streaming_state(0)
        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)
        if self.tool_call_start_token_id is None or self.tool_call_end_token_id is None:
            logger.warning("Minimax Tool parser could not locate tool call start/end tokens; using string matching.")

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._init_skip_region_state(emitted_pos)
        self._stream_tool_ids: list[str] = []
        self.in_thinking_tag, self._closed_call_count = False, 0
        self._active_block_prev, self._active_block_sent, self._active_block_ids = [], [], []

    def preprocess_model_output(self, model_output: str) -> str:
        """Remove closed and unclosed ``<tool_calls>`` markup from inside ``<think>`` sections."""

        def _strip_inner(content: str) -> str:
            cleaned = re.sub(r"<tool_calls>.*?(?:</tool_calls>|$)", "", content, flags=re.DOTALL)
            return cleaned.replace("</tool_calls>", "")

        def _replace_closed(match: re.Match[str]) -> str:
            return f"<think>{_strip_inner(match.group(1))}</think>"

        result = re.sub(self.thinking_tag_pattern, _replace_closed, model_output, flags=re.DOTALL)
        last_open = result.rfind("<think>")
        last_close = result.rfind("</think>")
        if last_open > last_close:
            result = result[: last_open + len("<think>")] + _strip_inner(result[last_open + len("<think>") :])
        return result

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract Minimax tool calls outside ``<think>`` blocks."""
        del request
        regions = scan_skip_tag_regions(
            model_output, self.tool_call_start_token, self.tool_call_end_token, self.skip_tag_pair
        )[0]
        if not regions:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            tool_calls: list[ToolCall] = []
            first_start: int | None = None
            for block_start, body, _ in regions:
                normalized = [
                    c for item, _ in decode_json_call_sequence(body) if (c := normalize_call_dict(item)) is not None
                ]
                if normalized:
                    first_start = block_start if first_start is None else first_start
                    tool_calls.extend(build_json_tool_calls(normalized))
            if not tool_calls or first_start is None:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=model_output[:first_start].strip() or None
            )
        except Exception:
            logger.exception("An unexpected error occurred during tool call extraction.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def _emit_active_block_deltas(self, block_calls: list[dict], *, last_complete: bool) -> list[DeltaToolCall]:
        base = self._closed_call_count
        deltas = stream_json_calls(
            block_calls, self._active_block_prev, self._active_block_sent, self._active_block_ids, last_complete
        )
        for delta in deltas:
            delta.index += base
        self.prev_tool_call_arr[base:] = self._active_block_prev
        self.streamed_args_for_tool[base:] = self._active_block_sent
        self._stream_tool_ids[base:] = self._active_block_ids
        self.current_tool_id = base + len(block_calls) - 1
        self.current_tool_name_sent = bool(self._stream_tool_ids and self._stream_tool_ids[-1])
        return deltas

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
        """Extract Minimax tool calls incrementally during streaming."""
        del delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        self._begin_skip_region_stream(previous_text, current_text)
        regions, content_out = self._scan_skip_regions(current_text)
        self.in_thinking_tag = self._in_skip_tag

        tool_deltas: list[DeltaToolCall] = []
        for _, body, end_after in regions:
            closed = end_after is not None
            decoded = decode_json_call_sequence(
                body, allow_partial=True, closed=closed, end_token=self.tool_call_end_token
            )
            if valid := [(obj, done) for obj, done in decoded if isinstance(obj.get("name"), str) and obj["name"]]:
                tool_deltas.extend(self._emit_active_block_deltas([obj for obj, _ in valid], last_complete=valid[-1][1]))
            if closed:
                self._closed_call_count += len(self._active_block_ids)
                self._active_block_prev, self._active_block_sent, self._active_block_ids = [], [], []
        return build_delta_message(content_out, tool_deltas)
