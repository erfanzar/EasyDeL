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

"""Token-delimited reasoning parsers with boundary-safe cumulative streaming."""

from __future__ import annotations

from collections.abc import Sequence

from transformers import AutoTokenizer as AnyTokenizer

from ..openai_api_modules import DeltaMessage
from ._stream_table import trailing_prefix_len_any
from .abstract_reasoning import ReasoningParser


class BaseThinkingReasoningParser(ReasoningParser):
    """Split symmetric, multi-pair, or prompt-started reasoning without leaking markers."""

    start_token: str = "<think>"
    end_token: str = "</think>"
    tag_pairs: tuple[tuple[str, str], ...] = ()
    asymmetric_reasoning: bool = False
    preserve_empty_output: bool = False
    prepend_start_in_batch: bool = False
    copy_content_ids: bool = False
    streaming_all_phases = True

    def __init__(self, tokenizer: AnyTokenizer):
        """Resolve marker IDs and initialize emitted-channel snapshots."""
        super().__init__(tokenizer)
        self._tag_pairs: tuple[tuple[str, str], ...] = self.tag_pairs or ((self.start_token, self.end_token),)
        self._pair_ids = [(s, e, self.vocab.get(s), self.vocab.get(e)) for s, e in self._tag_pairs]
        self._start_token_id, self._end_token_id = self._pair_ids[0][2], self._pair_ids[0][3]
        self._active_pair: tuple[str, str] | None = None
        self._prompt_started_reasoning = self._stream_seen_start = self._stream_seen_end = False
        self._stream_state_initialized = self._streaming_entered = False
        self._emitted_reasoning = self._emitted_content = ""

    def configure_prompt_context(self, prompt_text: str, prompt_token_ids: Sequence[int]) -> None:
        """Detect a reasoning opener at the end of the prompt and reset streaming state."""
        super().configure_prompt_context(prompt_text, prompt_token_ids)
        self._prompt_started_reasoning, self._active_pair = False, None
        for start, end, start_id, _ in self._pair_ids:
            if (start_id is not None and prompt_token_ids and prompt_token_ids[-1] == start_id) or (
                prompt_text and prompt_text.rstrip().endswith(start)
            ):
                self._prompt_started_reasoning, self._active_pair = True, (start, end)
                break
        self._stream_seen_start, self._stream_seen_end = self._prompt_started_reasoning, False
        self._stream_state_initialized, self._streaming_entered = True, False
        self._emitted_reasoning = self._emitted_content = ""

    def _delimiters_contain_special_tokens(self) -> bool:
        if (tokenizer := self.model_tokenizer) is None:
            return False
        delimiters = tuple(
            dict.fromkeys(
                [
                    *(
                        tok
                        for attr in ("reasoning_start_tokens", "reasoning_end_tokens")
                        for tok in (getattr(self, attr, None) or ())
                        if isinstance(tok, str) and tok
                    ),
                    *(tok for pair in self._tag_pairs for tok in pair if tok),
                ]
            )
        )
        if not delimiters:
            return False
        inner = getattr(tokenizer, "tokenizer", None)
        for tok_obj in (tokenizer, inner) if inner is not None else (tokenizer,):
            for attr in ("all_special_tokens", "additional_special_tokens"):
                if isinstance(specials := getattr(tok_obj, attr, None), (list, tuple, set, frozenset)) and any(
                    m in set(specials) for m in delimiters
                ):
                    return True
            if isinstance(added := getattr(tok_obj, "added_tokens_decoder", None), dict):
                vocab = self.vocab
                if any(
                    getattr(added.get(tid), "special", False) for m in delimiters if (tid := vocab.get(m)) is not None
                ):
                    return True
        return False

    def adjust_request(self, request):
        if hasattr(request, "skip_special_tokens") and self._delimiters_contain_special_tokens():
            request.skip_special_tokens = False
        return request

    def _is_prompt_reasoning_active(self) -> bool:
        return self.asymmetric_reasoning or self._prompt_started_reasoning or self.assume_reasoning

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return any(end_id is not None and end_id in input_ids for _, _, _, end_id in self._pair_ids)

    def is_reasoning_end_streaming(self, input_ids: Sequence[int], delta_ids: Sequence[int]) -> bool:
        del input_ids
        return self.is_reasoning_end(delta_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        positions = [input_ids.index(eid) for _, _, _, eid in self._pair_ids if eid is not None and eid in input_ids]
        if not positions:
            return list(input_ids) if self.copy_content_ids else input_ids
        return input_ids[min(positions) + 1 :]

    @staticmethod
    def _without_marker_prefix(text: str, marker: str) -> str:
        hold = trailing_prefix_len_any(text, (marker,))
        return text[:-hold] if hold else text

    def _channel_snapshot(self, text: str, *, final: bool = False) -> tuple[str, str]:
        """Return stable ``(reasoning, content)`` snapshots withholding partial markers."""
        pairs, stripped = self._tag_pairs, text.lstrip()
        leading = text[: len(text) - len(stripped)]
        active_pair: tuple[str, str] | None = None

        if self._is_prompt_reasoning_active():
            content = ""
            if not final and not stripped:
                return "", ""
            for start, end in pairs:
                if stripped.startswith(start):
                    active_pair, reasoning_text = (start, end), stripped[len(start) :]
                    break
            else:
                if not final and stripped and any(start.startswith(stripped) for start, _ in pairs):
                    return "", ""
                reasoning_text = text
                if self._active_pair is not None:
                    active_pair = self._active_pair
                elif len(pairs) == 1:
                    active_pair = pairs[0]
                elif found := [(idx, pair) for pair in pairs if (idx := reasoning_text.find(pair[1])) != -1]:
                    active_pair = min(found, key=lambda item: item[0])[1]
        else:
            for start, end in pairs:
                if stripped.startswith(start):
                    active_pair, content, reasoning_text = (start, end), leading, stripped[len(start) :]
                    break
            else:
                return (
                    ("", leading)
                    if (not final and stripped and any(start.startswith(stripped) for start, _ in pairs))
                    else ("", text)
                )

        if active_pair is not None:
            reasoning, ended, after_end = reasoning_text.partition(active_pair[1])
            if ended:
                return reasoning, content + after_end
            return (reasoning if final else self._without_marker_prefix(reasoning, active_pair[1])), content
        reasoning = (
            reasoning_text
            if final
            else min((self._without_marker_prefix(reasoning_text, end) for _, end in pairs), key=len)
        )
        return reasoning, content

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        if self.preserve_empty_output and not model_output:
            return None, model_output
        if self.prepend_start_in_batch and self.start_token not in model_output:
            model_output = self.start_token + model_output
        reasoning, content = self._channel_snapshot(model_output, final=True)
        return reasoning.strip() or None, content or None

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        reasoning, content = self._channel_snapshot(model_output, final=True)
        openers = getattr(self, "reasoning_start_tokens", tuple(s for s, _ in self._tag_pairs))
        recognized = self._is_prompt_reasoning_active() or any(model_output.lstrip().startswith(m) for m in openers)
        return reasoning if recognized or reasoning else None, content or None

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
        del previous_text, delta_text, previous_token_ids, current_token_ids, delta_token_ids, request
        self._streaming_entered = True
        return self._emit_snapshot(*self._channel_snapshot(current_text))

    def _emit_snapshot(self, reasoning: str, content: str) -> DeltaMessage | None:
        r_delta = reasoning[len(self._emitted_reasoning) :] if reasoning.startswith(self._emitted_reasoning) else ""
        c_delta = content[len(self._emitted_content) :] if content.startswith(self._emitted_content) else ""
        self._emitted_reasoning += r_delta
        self._emitted_content += c_delta
        return DeltaMessage(reasoning_content=r_delta or None, content=c_delta or None) if (r_delta or c_delta) else None

    def finalize_streaming(
        self, current_text: str, current_token_ids: Sequence[int] = (), request=None
    ) -> DeltaMessage | None:
        del current_token_ids, request
        return self._emit_snapshot(*self._channel_snapshot(current_text, final=True))


class AsymmetricThinkingReasoningParser(BaseThinkingReasoningParser):
    """Asymmetric ``<think>``/``</think>`` parser keyed off ``</think>`` only."""

    start_token: str = "<think>"
    end_token: str = "</think>"
    asymmetric_reasoning: bool = True

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        if self.end_token not in model_output and not model_output.lstrip().startswith(self.start_token):
            return None, model_output
        return super().extract_reasoning(model_output, request)

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        if (
            not self._streaming_entered
            and not self._prompt_started_reasoning
            and not self.assume_reasoning
            and self.start_token not in model_output
            and self.end_token not in model_output
        ):
            return self.extract_reasoning(model_output, request)
        return super().extract_reasoning_final(model_output, request)
