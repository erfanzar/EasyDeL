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

"""Jamba tool parser for ``<tool_calls>[...]</tool_calls>`` JSON arrays."""

from __future__ import annotations

import re
from collections.abc import Sequence
from importlib import import_module

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest
from ..abstract_tool import ToolParserManager
from ._engine import disable_skip_special_tokens
from ._json_engine import DelimitedJsonBlockParser


@ToolParserManager.register_module("jamba")  # pyright: ignore[reportUntypedClassDecorator]
class JambaToolParser(DelimitedJsonBlockParser):
    """Tool parser for Jamba models using ``<tool_calls>[...]</tool_calls>``."""

    _buffer_marker_attrs = ("tool_calls_start_token", "tool_calls_end_token")
    payload_kind = "array"
    update_tool_id_on_incomplete_skip = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Jamba tool parser and reject MistralTokenizers."""
        super().__init__(tokenizer)
        try:
            mistral_cls = getattr(import_module("mistral_common.tokens.tokenizers.mistral"), "MistralTokenizer", None)
        except ImportError:
            mistral_cls = None
        if mistral_cls is not None and isinstance(self.model_tokenizer, mistral_cls):
            raise ValueError("Detected a MistralTokenizer tokenizer when using a Jamba model")

        self.tool_calls_start_token = "<tool_calls>"
        self.tool_calls_end_token = "</tool_calls>"
        self.tool_calls_regex = re.compile(rf"{self.tool_calls_start_token}(.*?){self.tool_calls_end_token}", re.DOTALL)
        ids = self._require_vocab_tokens(
            (self.tool_calls_start_token, self.tool_calls_end_token),
            error_message="Jamba Tool parser could not locate tool calls start/end tokens in the tokenizer!",
        )
        self.tool_calls_start_token_id = ids[self.tool_calls_start_token]
        self.tool_calls_end_token_id = ids[self.tool_calls_end_token]
        self._reset_block_state(0)
        self._emitted_content_pos = None

    def _get_block_markers(self) -> tuple[str, str]:
        return self.tool_calls_start_token, self.tool_calls_end_token

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        """Keep special delimiter tokens visible when tools are enabled."""
        return disable_skip_special_tokens(request)

    def _format_batch_content(self, content: str) -> str | None:
        return content if (content and content != " ") else None

    def _should_short_circuit_start_token(self, current_text: str, delta_token_ids: Sequence[int]) -> bool:
        return (
            self.tool_calls_start_token_id is not None
            and len(delta_token_ids) == 1
            and delta_token_ids[0] == self.tool_calls_start_token_id
            and current_text.find(self.tool_calls_start_token, self._scan_pos) <= (self._emitted_content_pos or 0)
        )
