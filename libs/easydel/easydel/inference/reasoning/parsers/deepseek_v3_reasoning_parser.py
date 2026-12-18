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

"""Conditional reasoning parser for DeepSeek V3, GLM-4.5, Holo2, and Kimi-K2."""

from __future__ import annotations

from collections.abc import Sequence

from ...openai_api_modules import DeltaMessage
from ..abstract_reasoning import ReasoningParser, ReasoningParserManager
from .deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser
from .identity_reasoning_parser import IdentityReasoningParser


@ReasoningParserManager.register_module(["deepseek_v3", "glm45", "holo2", "kimi_k2"])  # pyright: ignore[reportUntypedClassDecorator]
class DeepSeekV3ReasoningParser(ReasoningParser):
    """Conditional reasoning parser delegating to DeepSeek-R1 or Identity."""

    start_token = DeepSeekR1ReasoningParser.start_token
    end_token = DeepSeekR1ReasoningParser.end_token

    def __init__(self, tokenizer):
        """Select :class:`DeepSeekR1ReasoningParser` if thinking is enabled, else Identity."""
        super().__init__(tokenizer)
        template = getattr(tokenizer, "chat_template", "") or "" if tokenizer is not None else ""
        has_thinking = tokenizer is None or any(
            marker in template for marker in ("thinking", "enable_thinking", DeepSeekR1ReasoningParser.start_token)
        )
        self._delegate: ReasoningParser = (
            DeepSeekR1ReasoningParser(tokenizer) if has_thinking else IdentityReasoningParser(tokenizer)
        )

    @property
    def streaming_all_phases(self) -> bool:
        return bool(getattr(self._delegate, "streaming_all_phases", False))

    def _synced(self) -> ReasoningParser:
        self._delegate.assume_reasoning = self.assume_reasoning
        return self._delegate

    def adjust_request(self, request):
        return self._synced().adjust_request(request)

    def configure_prompt_context(self, prompt_text: str, prompt_token_ids: Sequence[int]) -> None:
        super().configure_prompt_context(prompt_text, prompt_token_ids)
        if isinstance(self._delegate, IdentityReasoningParser):
            start_token = DeepSeekR1ReasoningParser.start_token
            start_id = self.vocab.get(start_token)
            if (prompt_text and prompt_text.rstrip().endswith(start_token)) or (
                prompt_token_ids and start_id is not None and prompt_token_ids[-1] == start_id
            ):
                self._delegate = DeepSeekR1ReasoningParser(self.model_tokenizer)
        self._synced().configure_prompt_context(prompt_text, prompt_token_ids)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return self._synced().is_reasoning_end(input_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return self._synced().extract_content_ids(input_ids)

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        return self._synced().extract_reasoning(model_output, request)

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        return self._synced().extract_reasoning_final(model_output, request)

    def finalize_streaming(
        self, current_text: str, current_token_ids: Sequence[int] = (), request=None
    ) -> DeltaMessage | None:
        return self._synced().finalize_streaming(current_text, current_token_ids, request)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request=None,
    ) -> DeltaMessage | None:
        return self._synced().extract_reasoning_streaming(
            previous_text, current_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        )
