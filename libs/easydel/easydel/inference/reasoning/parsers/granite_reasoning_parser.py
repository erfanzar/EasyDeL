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

"""Reasoning parser for IBM Granite English-phrase chain-of-thought outputs."""

from __future__ import annotations

from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import DeltaMessage
from .._stream_table import trailing_prefix_len_any
from ..abstract_reasoning import ReasoningParser, ReasoningParserManager

_THOUGHT_STARTERS = ("Here's my thought process:", "Here is my thought process:")
_RESPONSE_STARTERS = ("Here's my response:", "Here is my response:")


@ReasoningParserManager.register_module(["granite"])  # pyright: ignore[reportUntypedClassDecorator]
class GraniteReasoningParser(ReasoningParser):
    """Reasoning parser for IBM Granite outputs using English-phrase delimiters."""

    streaming_all_phases = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize Granite thought/response phrase state."""
        super().__init__(tokenizer)
        self._thought_starters, self._response_starters = _THOUGHT_STARTERS, _RESPONSE_STARTERS
        self._in_reasoning = self._reasoning_done = False
        self._finalized_text: str | None = None

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        text = self.model_tokenizer.decode(list(input_ids), skip_special_tokens=False)
        return any(s in text for s in self._response_starters)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return list(input_ids)

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        if (
            self._find_earliest(model_output, self._thought_starters) is None
            and self._find_earliest(model_output, self._response_starters) is None
        ):
            return None, model_output
        reasoning, content = self._split_stream(model_output, final=True)
        return reasoning.strip() or None, content.strip() or None

    @staticmethod
    def _diff_delta(prev_r: str, prev_c: str, curr_r: str, curr_c: str) -> DeltaMessage | None:
        r_delta = curr_r[len(prev_r) :] if curr_r.startswith(prev_r) else curr_r
        c_delta = curr_c[len(prev_c) :] if curr_c.startswith(prev_c) else curr_c
        return DeltaMessage(reasoning_content=r_delta or None, content=c_delta or None) if (r_delta or c_delta) else None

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
        del previous_token_ids, current_token_ids, delta_token_ids, request
        if not delta_text:
            return None
        self._finalized_text = None
        if self._reasoning_done:
            return DeltaMessage(content=delta_text)
        if self._find_earliest(current_text, self._thought_starters) is not None:
            self._in_reasoning = True
        if self._find_earliest(current_text, self._response_starters) is not None:
            self._reasoning_done = True
        return self._diff_delta(*self._split_stream(previous_text), *self._split_stream(current_text))

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        reasoning, content = self._split_stream(model_output, final=True)
        return reasoning or None, content

    def finalize_streaming(
        self, current_text: str, current_token_ids: Sequence[int] = (), request=None
    ) -> DeltaMessage | None:
        del current_token_ids, request
        if self._finalized_text == current_text:
            return None
        self._finalized_text = current_text
        return self._diff_delta(*self._split_stream(current_text), *self._split_stream(current_text, final=True))

    @staticmethod
    def _find_earliest(text: str, starters: Sequence[str]) -> tuple[int, int] | None:
        cands = [(idx, idx + len(s)) for s in starters if (idx := text.find(s)) >= 0]
        return min(cands, key=lambda pair: (pair[0], -pair[1])) if cands else None

    def _split_stream(self, text: str, *, final: bool = False) -> tuple[str, str]:
        thought = self._find_earliest(text, self._thought_starters)
        response = self._find_earliest(text, self._response_starters)
        if response is not None and (thought is None or response[0] < thought[0]):
            return "", text[: response[0]] + text[response[1] :]
        if thought is not None:
            content = text[: thought[0]]
            if response is None:
                hold = 0 if final else trailing_prefix_len_any(text, self._response_starters)
                return text[thought[1] : len(text) - hold], content
            return text[thought[1] : response[0]], content + text[response[1] :]
        hold = 0 if final else trailing_prefix_len_any(text, (*self._thought_starters, *self._response_starters))
        return "", text[: len(text) - hold]
