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

"""Reasoning parser for Gemma4 ``<|channel>...<channel|>`` outputs."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

from transformers import AutoTokenizer as AnyTokenizer

from ...openai_api_modules import DeltaMessage
from ..abstract_reasoning import ReasoningParserManager
from ..basic_parsers import BaseThinkingReasoningParser

_THOUGHT_PREFIX = "thought\n"
_NATIVE_REASONING_PREFIXES = ("thought\r\n", "thought\n", "analysis\r\n", "analysis\n")
_KNOWN_HEADER_CHANNELS = frozenset({"thought", "analysis", "final", "commentary"})
CHANNEL_START, CHANNEL_END = "<|channel>", "<channel|>"
_HEADER_PREFIXES = (*_NATIVE_REASONING_PREFIXES, *(f"{name}{CHANNEL_END}" for name in _KNOWN_HEADER_CHANNELS))


def _extract_native_reasoning_body(text: str) -> str | None:
    return next((text[len(p) :] for p in _NATIVE_REASONING_PREFIXES if text.startswith(p)), None)


@ReasoningParserManager.register_module("gemma4")  # pyright: ignore[reportUntypedClassDecorator]
class Gemma4ReasoningParser(BaseThinkingReasoningParser):
    """Extract reasoning content from native inline and header-tag Gemma4 channels."""

    start_token = f"{CHANNEL_START}thought{CHANNEL_END}"
    end_token = f"{CHANNEL_START}final{CHANNEL_END}"
    reasoning_start_tokens = (
        f"{CHANNEL_START}thought\n",
        f"{CHANNEL_START}analysis\n",
        f"{CHANNEL_START}thought{CHANNEL_END}",
        f"{CHANNEL_START}analysis{CHANNEL_END}",
    )
    _REASONING_CHANNELS = frozenset({"thought", "analysis"})

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the Gemma4 reasoning parser."""
        super().__init__(tokenizer)
        self._prompt_channel: str | None = None
        self._prompt_inline_reasoning = False

    @cached_property
    def start_token_id(self) -> int | None:
        return self.vocab.get(CHANNEL_START)

    @cached_property
    def end_token_id(self) -> int | None:
        return self.vocab.get(CHANNEL_END)

    def adjust_request(self, request) -> object:
        request.skip_special_tokens = False
        return request

    def configure_prompt_context(self, prompt_text: str, prompt_token_ids: Sequence[int]) -> None:
        """Track the channel opened by the prompt (native inline or header-tag)."""
        del prompt_token_ids
        self._emitted_reasoning = self._emitted_content = ""
        self._prompt_channel, self._prompt_inline_reasoning, text, cursor = None, False, prompt_text or "", 0
        while (start_idx := text.find(CHANNEL_START, cursor)) >= 0:
            after = start_idx + len(CHANNEL_START)
            if (end_idx := text.find(CHANNEL_END, after)) < 0:
                if _extract_native_reasoning_body(text[after:]) is not None:
                    self._prompt_channel, self._prompt_inline_reasoning = "thought", True
                break
            inner = text[after:end_idx]
            self._prompt_channel = None if _extract_native_reasoning_body(inner) is not None else (inner.strip() or None)
            self._prompt_inline_reasoning, cursor = False, end_idx + len(CHANNEL_END)

    def _decode_tokens_best_effort(self, token_ids: Sequence[int]) -> str | None:
        if not callable(decode := getattr(self.model_tokenizer, "decode", None)):
            return None
        try:
            try:
                out = decode(list(token_ids), skip_special_tokens=False)
            except TypeError:
                out = decode(list(token_ids))
            return out if isinstance(out, str) else None
        except Exception:
            return None

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Check whether reasoning has ended across native and header-tag formats."""
        vocab = self.vocab
        start_id, end_id, tool_call_id = self.start_token_id, self.end_token_id, vocab.get("<|tool_call>")
        reset_ids = {tid for tok in ("<|turn>", "<|tool_response>") if (tid := vocab.get(tok)) is not None}
        comp_reasoning = {
            tid
            for name in self._REASONING_CHANNELS
            if (tid := vocab.get(f"{CHANNEL_START}{name}{CHANNEL_END}")) is not None
        }
        comp_final = vocab.get(f"{CHANNEL_START}final{CHANNEL_END}")
        scan_start = (
            next((i + 1 for i in range(len(input_ids) - 1, -1, -1) if input_ids[i] in reset_ids), 0) if reset_ids else 0
        )
        in_reasoning, ended, open_idx = (self._prompt_channel in self._REASONING_CHANNELS), False, None
        for i in range(scan_start, len(input_ids)):
            tid = input_ids[i]
            if tid in comp_reasoning:
                in_reasoning, ended, open_idx = True, False, None
            elif tid == comp_final or (tool_call_id is not None and tid == tool_call_id):
                in_reasoning, ended, open_idx = False, True, None
            elif start_id is not None and tid == start_id:
                open_idx, in_reasoning, ended = i, True, False
            elif end_id is not None and tid == end_id:
                if open_idx is None:
                    in_reasoning, ended = False, True
                else:
                    inner = self._decode_tokens_best_effort(input_ids[open_idx + 1 : i])
                    is_hdr = (
                        inner is not None
                        and _extract_native_reasoning_body(inner) is None
                        and inner.strip() in self._REASONING_CHANNELS
                    )
                    in_reasoning, ended, open_idx = is_hdr, not is_hdr, None
        return ended and not in_reasoning

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return list(input_ids)

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        if CHANNEL_START not in model_output and CHANNEL_END not in model_output and self._prompt_channel is None:
            return None, model_output
        reasoning, content = self._channel_snapshot(model_output, final=True)
        return reasoning or None, content or None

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
        return self._emit_snapshot(*self._channel_snapshot(current_text, final=False))

    def _channel_snapshot(self, text: str, *, final: bool = False) -> tuple[str, str]:
        reasoning, content, last_channel = self._parse_channels_with_state(text, final=final)
        reasoning = reasoning or ""
        if (
            not final
            and last_channel in self._REASONING_CHANNELS
            and reasoning
            and _THOUGHT_PREFIX.startswith(reasoning)
        ):
            reasoning = ""
        elif reasoning.startswith(_THOUGHT_PREFIX):
            reasoning = reasoning[len(_THOUGHT_PREFIX) :]
        return reasoning, content or ""

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        del request
        reasoning, content = self._channel_snapshot(model_output, final=True)
        recognized = (content != model_output) or self._prompt_channel is not None
        return reasoning if recognized or reasoning else None, content or None

    def _parse_channels_with_state(self, text: str, *, final: bool = True) -> tuple[str | None, str | None, str | None]:
        cursor, current_channel = 0, self._prompt_channel
        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        def _append(chunk: str) -> None:
            if chunk:
                (reasoning_parts if current_channel in self._REASONING_CHANNELS else content_parts).append(chunk)

        if self._prompt_inline_reasoning:
            if (end_idx := text.find(CHANNEL_END)) < 0:
                return (
                    ((text if final else self._without_marker_prefix(text, CHANNEL_END)) or None),
                    None,
                    current_channel,
                )
            if end_idx > 0:
                reasoning_parts.append(text[:end_idx])
            cursor, current_channel = end_idx + len(CHANNEL_END), None

        while cursor < len(text):
            if (start_idx := text.find(CHANNEL_START, cursor)) < 0:
                chunk = text[cursor:]
                _append(chunk if final else self._without_marker_prefix(chunk, CHANNEL_START))
                break
            _append(text[cursor:start_idx])
            after_start = start_idx + len(CHANNEL_START)
            if (end_idx := text.find(CHANNEL_END, after_start)) < 0:
                tail = text[after_start:]
                if (native_body := _extract_native_reasoning_body(tail)) is not None:
                    if body := (native_body if final else self._without_marker_prefix(native_body, CHANNEL_END)):
                        reasoning_parts.append(body)
                    current_channel = "thought"
                elif not final:
                    if tail and not any(p.startswith(tail) for p in _HEADER_PREFIXES):
                        _append(self._without_marker_prefix(text[start_idx:], CHANNEL_START))
                elif (stripped := tail.strip()) and not any(
                    name.startswith(stripped) for name in _KNOWN_HEADER_CHANNELS
                ):
                    _append(text[start_idx:])
                break

            inner = text[after_start:end_idx]
            if (native_body := _extract_native_reasoning_body(inner)) is not None:
                if native_body:
                    reasoning_parts.append(native_body)
                current_channel = None
            else:
                current_channel = inner.strip() or None
            cursor = end_idx + len(CHANNEL_END)

        return ("".join(reasoning_parts) or None), ("".join(content_parts) or None), current_channel
