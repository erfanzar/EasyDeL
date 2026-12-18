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

"""InternLM2 tool parser for ``<|action_start|><|plugin|>{...}<|action_end|>`` calls."""

from __future__ import annotations

from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import ChatCompletionRequest, DeltaMessage
from ..abstract_tool import ToolParserManager
from ._engine import disable_skip_special_tokens
from ._json_engine import DelimitedJsonBlockParser


@ToolParserManager.register_module(["internlm"])  # pyright: ignore[reportUntypedClassDecorator]
class Internlm2ToolParser(DelimitedJsonBlockParser):
    """Tool parser for InternLM2 action/plugin calls."""

    payload_kind = "object"
    accept_parameters_key = True
    require_arguments_key = False
    allow_next_start_recovery = True
    require_end_token_in_batch = False
    batch_set_type = False

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the InternLM2 tool parser."""
        super().__init__(tokenizer)
        self.tool_call_start_token = "<|action_start|><|plugin|>"
        self.tool_call_end_token = "<|action_end|>"
        self.position = 0
        self._reset_block_state(0)
        self._emitted_content_pos = None

    def _get_block_markers(self) -> tuple[str, str]:
        return self.tool_call_start_token, self.tool_call_end_token

    def _reset_streaming_state(self, emitted_pos: int = 0) -> None:
        self._reset_block_state(emitted_pos)
        self.position = emitted_pos

    def flush_streaming_content(self) -> str | None:
        """Flush any trailing partial ``<|action_start|><|plugin|>`` prefix at EOS."""
        flushed = super().flush_streaming_content()
        if flushed is not None and self._emitted_content_pos is not None:
            self.position = self._emitted_content_pos
        return flushed

    def _is_call_allowed(self, func_name: str, request: ChatCompletionRequest | None) -> bool:
        tools = getattr(request, "tools", None) if request is not None else None
        return bool(tools) and func_name in {
            t.function.name for t in tools if hasattr(t, "function") and hasattr(t.function, "name")
        }

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        """Keep special action tokens visible when tools are enabled."""
        return disable_skip_special_tokens(request)

    def get_arguments(self, obj: dict) -> dict | None:
        """Extract arguments from either ``parameters`` or ``arguments``."""
        return self._extract_call_args(obj)[1]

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
        """Extract InternLM2 tool calls incrementally and maintain ``position``."""
        delta = super().extract_tool_calls_streaming(
            previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        )
        if self._emitted_content_pos is not None:
            self.position = self._emitted_content_pos
        return delta
