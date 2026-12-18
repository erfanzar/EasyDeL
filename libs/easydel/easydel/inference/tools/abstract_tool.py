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

"""Abstract base classes and registry for tool call parsing."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cached_property
from typing import Literal, TypeAlias

from eformer.loggings import get_logger
from transformers import AutoTokenizer as AnyTokenizer

from easydel.utils._parser_utils import BaseParserManager
from easydel.utils._parser_utils import import_from_path as _import_from_path
from easydel.utils._parser_utils import is_list_of as _is_list_of

from ..openai_api_modules import ChatCompletionRequest, DeltaMessage, ExtractedToolCallInformation
from .utils import has_open_marker_or_trailing_prefix, trailing_prefix_len_any

logger = get_logger(__name__)

ToolParserName: TypeAlias = Literal[
    "glm47",
    "glm-4.7",
    "openai",
    "phi4_mini_json",
    "qwen3_xml",
    "pythonic",
    "deepseek_v3",
    "step3",
    "internlm",
    "xlam",
    "glm45",
    "glm-4.5",
    "gigachat3",
    "minimax_m2",
    "deepseek_v31",
    "jamba",
    "ernie45",
    "llama3_json",
    "llama4_json",
    "granite-20b-fc",
    "deepseek_v32",
    "kimi_k2",
    "minimax",
    "longcat",
    "granite",
    "olmo3",
    "hunyuan_a13b",
    "step3p5",
    "step3.5",
    "seed_oss",
    "hermes",
    "qwen3_coder",
    "functiongemma",
    "gemma4",
    "llama4_pythonic",
    "mistral",
]


class ToolParser:
    """Abstract base class for batch and streaming tool-call extraction."""

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize shared streaming state and store *tokenizer*."""
        self.prev_tool_call_arr: list[dict] = []
        self.current_tool_id: int = -1
        self.current_tool_name_sent: bool = False
        self.streamed_args_for_tool: list[str] = []
        self.model_tokenizer = tokenizer

    @cached_property
    def vocab(self) -> dict[str, int]:
        """Return the cached tokenizer vocabulary mapping."""
        from easydel.inference.reasoning.abstract_reasoning import shared_vocab

        return shared_vocab(self.model_tokenizer)

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        """Adjust request parameters before generation (no-op by default)."""
        return request

    def _tool_protocol_has_unclosed_marker(self, text: str, start_marker: str | None, end_marker: str | None) -> bool:
        if not text or not isinstance(start_marker, str) or not start_marker or start_marker not in text:
            return False
        if not isinstance(end_marker, str) or not end_marker:
            return True
        if text.rfind(end_marker) < text.rfind(start_marker):
            return True
        return text.count(start_marker) > text.count(end_marker)

    def get_streaming_buffer_marker_pairs(self) -> Sequence[tuple[str, str | None]]:
        """Discover ``(start, end)`` marker pairs from standard parser attributes."""
        return tuple(
            (s, e if isinstance(e, str) and e else None)
            for s_attr, e_attr in (
                ("tool_call_start_token", "tool_call_end_token"),
                ("tool_calls_start_token", "tool_calls_end_token"),
                ("tool_call_prefix", "function_end_token"),
                ("parameter_prefix", "parameter_end_token"),
                ("bot_token", "eot_token"),
                ("bot_string", "eot_string"),
                ("tool_start_token", "tool_end_token"),
                ("trigger_start", "trigger_end"),
                ("TOOL_CALLS_BEGIN", "TOOL_CALLS_END"),
                ("TOOL_CALL_BEGIN", "TOOL_CALL_END"),
            )
            if isinstance(s := getattr(self, s_attr, None), str) and s
            for e in (getattr(self, e_attr, None),)
        )

    def get_streaming_buffer_hints(self) -> Sequence[str]:
        """Return unique start-marker substrings hinting an in-flight protocol block."""
        return tuple(
            dict.fromkeys(
                hint
                for start_marker, _ in self.get_streaming_buffer_marker_pairs()
                for hint in (
                    start_marker,
                    start_marker[:-1] if start_marker.endswith(">") and len(start_marker) > 1 else None,
                )
                if isinstance(hint, str) and hint
            )
        )

    def get_tool_machinery_hints(self) -> Sequence[str]:
        """Return substrings whose presence must engage streaming tool machinery."""
        return self.get_streaming_buffer_hints()

    @staticmethod
    def _has_trailing_marker_prefix(text: str, markers: Sequence[str]) -> bool:
        return trailing_prefix_len_any(text, markers) > 0

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        """Return whether the parser is buffering an unfinished protocol section."""
        del delta_text
        if bool(getattr(self, "is_tool_call_started", False)):
            return True
        for start_marker, end_marker in self.get_streaming_buffer_marker_pairs():
            if self._tool_protocol_has_unclosed_marker(current_text, start_marker, end_marker):
                return True
        return self._has_trailing_marker_prefix(current_text, self.get_streaming_buffer_hints())

    def extract_tool_calls(self, model_output: str, request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        """Extract tool calls from complete model output (stateless batch mode)."""
        raise NotImplementedError("AbstractToolParser.extract_tool_calls has not been implemented!")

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
        """Extract tool calls incrementally during streaming generation."""
        raise NotImplementedError("AbstractToolParser.extract_tool_calls_streaming has not been implemented!")


class _PendingTailToolParser(ToolParser):
    """Base for span-based tool parsers that withhold trailing partial start markers."""

    _buffer_open_attr: str = "_in_open_block"
    _buffer_marker_attrs: tuple[str, str] = ("tool_call_start_token", "tool_call_end_token")

    def is_buffering_protocol(self, *, current_text: str, delta_text: str) -> bool:
        """Report whether an open tool block or trailing start-marker prefix is buffered."""
        if self._streaming_initialized:
            return bool(getattr(self, self._buffer_open_attr, False)) or self._pending_tail_start is not None
        start_attr, end_attr = self._buffer_marker_attrs
        start_tok = getattr(self, start_attr, None)
        end_tok = getattr(self, end_attr, None)
        if isinstance(start_tok, str) and start_tok and isinstance(end_tok, str) and end_tok:
            return has_open_marker_or_trailing_prefix(current_text, start_tok, end_tok)
        return super().is_buffering_protocol(current_text=current_text, delta_text=delta_text)

    def flush_streaming_content(self) -> str | None:
        """Flush any trailing partial marker prefix withheld at end-of-stream."""
        flushed: str | None = None
        if self._pending_tail_start is not None and self._pending_tail_start < len(self._last_current_text):
            flushed = self._last_current_text[self._pending_tail_start :] or None
            self._emitted_content_pos = len(self._last_current_text)
            self._pending_tail_start = None
        self._last_current_text = ""
        return flushed


class ToolParserManager(BaseParserManager):
    """Central registry for :class:`ToolParser` implementations."""

    tool_parsers: dict[str, type] = {}  # noqa: RUF012
    _registry_attr = "tool_parsers"
    _base_parser_cls = ToolParser
    _name_list_check = "first"

    @classmethod
    def get_tool_parser(cls, name: str) -> type:
        """Retrieve a registered tool parser class by *name*."""
        if name in cls.tool_parsers:
            return cls.tool_parsers[name]
        raise KeyError(f"tool helper: '{name}' not found in tool_parsers")

    @classmethod
    def import_tool_parser(cls, plugin_path: str) -> None:
        """Import and register a tool parser plugin from *plugin_path*."""
        module_name = os.path.splitext(os.path.basename(plugin_path))[0]
        try:
            import_from_path(module_name, plugin_path)
        except Exception:
            logger.exception("Failed to load module '%s' from %s.", module_name, plugin_path)


def import_from_path(module_name: str, file_path: str | os.PathLike):
    """Dynamically import a Python module from *file_path*."""
    return _import_from_path(module_name, file_path)


def is_list_of(value: object, typ, *, check: Literal["first", "all"] = "first") -> bool:
    """Return whether *value* is a ``list`` of instances of *typ*."""
    return _is_list_of(value, typ, check=check)
