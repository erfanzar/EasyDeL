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

"""Tool parser implementation for ERNIE 4.5 models."""

from __future__ import annotations

import re
from collections.abc import Sequence

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, ExtractedToolCallInformation
from ..abstract_tool import ToolParserManager
from ..utils import consume_space
from ._engine import BufferedBlockToolParser, decode_json_at, parse_partial_json_pair
from ._json_engine import build_json_tool_calls, parse_delimited_json_blocks_batch

logger = get_logger(__name__)

_MAX_CROSS_TAG_LOOKAHEAD = 512


@ToolParserManager.register_module("ernie45")  # pyright: ignore[reportUntypedClassDecorator]
class Ernie45ToolParser(BufferedBlockToolParser):
    """Tool parser for ERNIE 4.5 ``<tool_call>{...}</tool_call>`` outputs."""

    tool_call_start_token = "<tool_call>"
    tool_call_end_token = "</tool_call>"
    _emit_empty_content_delta = False

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the ERNIE 4.5 tool parser and special token IDs."""
        super().__init__(tokenizer)
        if not self.model_tokenizer:
            raise ValueError("The model tokenizer must be passed to the ToolParser constructor during construction.")
        self.think_end_token = "</think>"
        self.response_start_token = "<response>"
        self.response_end_token = "</response>"
        self.newline_token = "<0x0A>"
        self.tool_call_regex = re.compile(
            r"<tool_call>\s*(?P<json>\{(?:(?!</tool_call>).)*?\})\s*</tool_call>", re.DOTALL
        )
        self.think_end_token_id = self.vocab.get(self.think_end_token)
        self.response_start_token_id = self.vocab.get(self.response_start_token)
        self.response_end_token_id = self.vocab.get(self.response_end_token)
        self.tool_call_start_token_id = self.vocab.get(self.tool_call_start_token)
        self.tool_call_end_token_id = self.vocab.get(self.tool_call_end_token)
        self.newline_token_id = self.vocab.get(self.newline_token)
        self.parser_token_ids = [self.think_end_token_id, self.response_start_token_id, self.response_end_token_id]
        self._init_buffered_state()

    def _find_block_end(self, cur_text: str, start_idx: int) -> int | None:
        search_from = start_idx + len(self.tool_call_start_token)
        payload_start = consume_space(search_from, cur_text)
        if payload_start < len(cur_text) and cur_text[payload_start] == "{":
            if (pair := decode_json_at(cur_text, payload_start)) is not None:
                after_json = consume_space(pair[1], cur_text)
                if cur_text.startswith(self.tool_call_end_token, after_json):
                    return after_json + len(self.tool_call_end_token)
                if after_json == len(cur_text) or self.tool_call_end_token.startswith(cur_text[after_json:]):
                    return None
                end_idx = cur_text.find(self.tool_call_end_token, search_from)
                return None if end_idx == -1 else end_idx + len(self.tool_call_end_token)

            end_idx = cur_text.find(self.tool_call_end_token, search_from)
            if end_idx == -1:
                return None
            candidate_end = end_idx + len(self.tool_call_end_token)
            after_end = cur_text[candidate_end:]
            if (
                len(after_end) <= _MAX_CROSS_TAG_LOOKAHEAD
                and self.tool_call_end_token not in after_end
                and not parse_partial_json_pair(cur_text[payload_start:])[2]
            ):
                return None
            return candidate_end

        end_idx = cur_text.find(self.tool_call_end_token, search_from)
        return None if end_idx == -1 else end_idx + len(self.tool_call_end_token)

    def _clean_plain_segment(self, text: str, previous_token_ids: Sequence[int], delta_token_ids: Sequence[int]) -> str:
        """Apply ERNIE 4.5 response-tag and leading-newline stripping."""
        if self.current_tool_id > 0:
            return ""
        content = text
        if (
            self.current_tool_id == -1
            and self.newline_token_id is not None
            and all(tid == self.newline_token_id for tid in previous_token_ids)
        ):
            content = content.strip("\n")

        if self.response_start_token_id is not None and self.response_start_token_id in delta_token_ids:
            content = content.lstrip("\n")
            if (start_idx := content.find(self.response_start_token)) != -1:
                content = content[start_idx + len(self.response_start_token) :]
            if (end_idx := content.rfind(self.response_end_token)) != -1:
                content = content[:end_idx]
        elif self.response_end_token_id is not None and self.response_end_token_id in delta_token_ids:
            if (end_idx := content.rfind(self.response_end_token)) != -1:
                content = content[:end_idx]

        if (
            previous_token_ids
            and previous_token_ids[-1] in self.parser_token_ids
            and self.newline_token_id is not None
            and delta_token_ids
            and delta_token_ids[0] == self.newline_token_id
        ):
            content = content.lstrip("\n")
        return content

    def _clean_preamble_before_block(self, text: str) -> str:
        return text.rstrip("\n")

    def flush_streaming_content(self) -> str:
        """Release withheld prefix or trailing prose past a malformed block at EOS."""
        buffered, self._buffer = self._buffer, ""
        if not buffered or self.current_tool_id > 0:
            return ""
        if (start_idx := buffered.find(self.tool_call_start_token)) == -1:
            return buffered
        if (end_idx := buffered.find(self.tool_call_end_token, start_idx + len(self.tool_call_start_token))) != -1:
            trailing = buffered[end_idx + len(self.tool_call_end_token) :]
            if trailing and self.tool_call_start_token not in trailing:
                return trailing
        return ""

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from ``<tool_call>{...}</tool_call>`` blocks."""
        del request
        if self.tool_calls_start_token not in model_output:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        try:
            calls = [
                {"name": parsed["name"], "arguments": parsed.get("arguments", {})}
                for _, parsed, _ in parse_delimited_json_blocks_batch(
                    model_output, self.tool_call_start_token, self.tool_call_end_token
                )
                if isinstance(parsed, dict) and isinstance(parsed.get("name"), str) and parsed["name"]
            ]
            if not calls:
                return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
            content = model_output[: model_output.find(self.tool_calls_start_token)].rstrip("\n")
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=build_json_tool_calls(calls), content=content or None
            )
        except Exception:
            logger.exception("Error in extracting tool call from response.")
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
