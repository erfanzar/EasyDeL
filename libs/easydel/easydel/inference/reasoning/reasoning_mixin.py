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

"""Mixin class providing per-stream reasoning extraction for inference servers."""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

from ..openai_api_modules import DeltaMessage
from ._stream_table import (
    get_instance_lock,
    get_or_create_stream_state,
    has_stream_state,
    normalize_delta_message,
    pop_stream_state,
)
from .abstract_reasoning import ReasoningParser, ReasoningParserManager

logger = get_logger("ReasoningMixin")

_MAX_TRACKED_REASONING_STREAMS = 512
_HARD_MAX_TRACKED_REASONING_STREAMS_FACTOR = 4
_STREAMS_ATTR = "_mixin_reasoning_streams"
_LOCK_ATTR = "_mixin_reasoning_streams_lock"


def _new_reasoning_stream_parser(registered: tp.Any) -> tp.Any:
    try:
        fresh = type(registered)(getattr(registered, "model_tokenizer", None))
    except Exception:
        return registered
    if hasattr(registered, "assume_reasoning"):
        fresh.assume_reasoning = registered.assume_reasoning
    return fresh


class ReasoningMixin:
    """Mixin class providing batch and streaming reasoning extraction for API servers."""

    reasoning_parsers: dict[str, ReasoningParser]

    def initialize_reasoning_parsers(
        self, model_processors: dict[str, tp.Any], reasoning_parser_name: str, enable_reasoning: bool
    ) -> dict[str, ReasoningParser]:
        """Initialize reasoning parsers for all registered models."""
        parsers: dict[str, ReasoningParser] = {}
        if not enable_reasoning:
            return parsers
        for model_name, processor in model_processors.items():
            try:
                parsers[model_name] = ReasoningParserManager.get_reasoning_parser(reasoning_parser_name)(processor)
                logger.info(f"Initialized {reasoning_parser_name} reasoning parser for model {model_name}")
            except KeyError:
                logger.warning(
                    f"Reasoning parser '{reasoning_parser_name}' not found, reasoning disabled for {model_name}"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize reasoning parser for {model_name}: {e}")
        return parsers

    def extract_reasoning_batch(self, response_text: str, model_name: str) -> tuple[str | None, str | None]:
        """Extract ``(reasoning_content, visible_content)`` from a complete response."""
        if not hasattr(self, "reasoning_parsers") or model_name not in self.reasoning_parsers:
            return None, response_text
        return self.reasoning_parsers[model_name].extract_reasoning(response_text)

    def extract_reasoning_streaming(
        self,
        model_name: str,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: list[int] | None = None,
        current_token_ids: list[int] | None = None,
        delta_token_ids: list[int] | None = None,
        request=None,
        final: bool = False,
        stream_id: tp.Hashable | None = None,
    ) -> DeltaMessage | None:
        """Extract reasoning from streaming chunks with per-stream parser isolation."""
        if not hasattr(self, "reasoning_parsers") or model_name not in self.reasoning_parsers:
            return None
        key = (model_name, stream_id if stream_id is not None else (id(request) if request is not None else None))
        if (
            final
            and not delta_text
            and not has_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=key)
        ):
            return None

        state = get_or_create_stream_state(
            self,
            streams_attr=_STREAMS_ATTR,
            lock_attr=_LOCK_ATTR,
            key=key,
            restart=not previous_text and not (final and not delta_text),
            factory=lambda: _new_reasoning_stream_parser(self.reasoning_parsers[model_name]),
            soft_cap=_MAX_TRACKED_REASONING_STREAMS,
            hard_factor=_HARD_MAX_TRACKED_REASONING_STREAMS_FACTOR,
        )
        assert state is not None
        parser, normalized = state.parser, None
        if delta_text:
            try:
                raw_delta = parser.extract_reasoning_streaming(
                    previous_text=previous_text,
                    current_text=current_text,
                    delta_text=delta_text,
                    previous_token_ids=previous_token_ids or [],
                    current_token_ids=current_token_ids or [],
                    delta_token_ids=delta_token_ids or [],
                    request=request,
                )
            except Exception:
                normalized = DeltaMessage(content=delta_text)
            else:
                normalized = normalize_delta_message(raw_delta, delta_text, str_field="reasoning_content")
            if normalized is not None and (normalized.content or normalized.reasoning_content):
                with get_instance_lock(self, _LOCK_ATTR):
                    state.emitted = True

        if final:
            try:
                tail = parser.finalize_streaming(current_text, current_token_ids or [], request)
            except Exception:
                tail = None
            pop_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=key)
            if tail is not None:
                if normalized is None:
                    return tail
                return normalized.model_copy(
                    update={
                        "content": (normalized.content or "") + (tail.content or "") or None,
                        "reasoning_content": (normalized.reasoning_content or "") + (tail.reasoning_content or "")
                        or None,
                    }
                )
        return normalized

    def abort_reasoning_stream(self, model_name: str, stream_id: tp.Hashable | None = None, request=None) -> None:
        """Drop a stream's isolated reasoning parser state without finalizing."""
        key = (model_name, stream_id if stream_id is not None else (id(request) if request is not None else None))
        pop_stream_state(self, streams_attr=_STREAMS_ATTR, lock_attr=_LOCK_ATTR, key=key)

    def get_reasoning_parser_for_model(self, model_name: str) -> ReasoningParser | None:
        """Return the registered reasoning parser for *model_name*, or ``None``."""
        return self.reasoning_parsers.get(model_name) if hasattr(self, "reasoning_parsers") else None
