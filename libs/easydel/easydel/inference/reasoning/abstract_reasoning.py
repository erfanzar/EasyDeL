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

"""Abstract base classes and registry for reasoning content extraction."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from functools import cached_property
from typing import Literal, TypeAlias

from transformers import AutoTokenizer as AnyTokenizer

from easydel.utils._parser_utils import BaseParserManager
from easydel.utils._parser_utils import import_from_path as _import_from_path
from easydel.utils._parser_utils import is_list_of as _is_list_of  # noqa: F401

from ..openai_api_modules import DeltaMessage

ReasoningParserName: TypeAlias = Literal[
    "deepseek_r1",
    "deepseek-r1",
    "deepseek_v3",
    "glm45",
    "holo2",
    "kimi_k2",
    "qwen3",
    "qwen3_reasoning",
    "granite",
    "olmo3",
    "mistral",
    "seed_oss",
    "ernie45",
    "step3p5",
    "step3.5",
    "openai_gptoss",
    "gptoss",
    "gemma4",
    "identity",
    "none",
    "passthrough",
    "minimax_m2",
    "minimax_m2_append_think",
    "step3",
    "hunyuan_a13b",
]


def shared_vocab(tokenizer) -> dict[str, int]:
    """Return ``tokenizer.get_vocab()``, cached once per tokenizer instance."""
    cached = getattr(tokenizer, "_easydel_shared_vocab", None)
    if cached is not None:
        return cached
    if not callable(getattr(tokenizer, "get_vocab", None)):
        return {}
    vocab = tokenizer.get_vocab()
    try:
        tokenizer._easydel_shared_vocab = vocab
    except Exception:
        pass
    return vocab


class ReasoningParser:
    """Abstract base class for batch and streaming reasoning extraction."""

    streaming_all_phases: bool = False

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the reasoning parser with *tokenizer*."""
        self.model_tokenizer = tokenizer
        self.assume_reasoning: bool = False

    def configure_prompt_context(self, prompt_text: str, prompt_token_ids: Sequence[int]) -> None:
        """Configure parser state from prompt context (no-op by default)."""
        del prompt_text, prompt_token_ids

    def adjust_request(self, request):
        """Adjust request/sampling params before generation (no-op by default)."""
        return request

    def finalize_streaming(
        self, current_text: str, current_token_ids: Sequence[int] = (), request=None
    ) -> DeltaMessage | None:
        """Release any withheld delimiter prefix at end of stream."""
        del current_text, current_token_ids, request
        return None

    @cached_property
    def vocab(self) -> dict[str, int]:
        """Return the cached tokenizer vocabulary mapping."""
        return shared_vocab(self.model_tokenizer)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Return ``True`` if the reasoning block has closed in *input_ids*."""
        raise NotImplementedError

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """Strip reasoning-only token IDs from *input_ids*."""
        raise NotImplementedError

    def extract_reasoning(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        """Split a complete generation into ``(reasoning_content, visible_content)``."""
        raise NotImplementedError

    def extract_reasoning_final(self, model_output: str, request=None) -> tuple[str | None, str | None]:
        """Return terminal channel snapshots for streaming catch-up."""
        return self.extract_reasoning(model_output) if request is None else self.extract_reasoning(model_output, request)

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
        """Stream-aware variant of :meth:`extract_reasoning`."""
        raise NotImplementedError


class ReasoningParserManager(BaseParserManager):
    """Central registry for :class:`ReasoningParser` implementations."""

    reasoning_parsers: dict[str, type] = {}  # noqa: RUF012
    _registry_attr = "reasoning_parsers"
    _base_parser_cls = ReasoningParser
    _name_list_check = "all"

    @classmethod
    def get_reasoning_parser(cls, name: str) -> type:
        """Retrieve a registered reasoning parser class by *name*."""
        if name in cls.reasoning_parsers:
            return cls.reasoning_parsers[name]
        raise KeyError(f"reasoning parser: '{name}' not found in reasoning_parsers")

    @classmethod
    def import_reasoning_parser(cls, plugin_path: str) -> None:
        """Import and register a reasoning parser plugin from *plugin_path*."""
        module_name = os.path.splitext(os.path.basename(plugin_path))[0]
        try:
            _import_from_path(module_name, plugin_path)
        except Exception:
            logging.getLogger(__name__).warning("Failed to load module '%s' from %s.", module_name, plugin_path)
