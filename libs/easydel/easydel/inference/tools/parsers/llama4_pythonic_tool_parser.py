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

"""Llama 4 Pythonic tool parser with optional ``<|python_start|>`` delimiters."""

from __future__ import annotations

import regex as re
from transformers import PreTrainedTokenizerBase

from ..abstract_tool import ToolParserManager
from ._pythonic_ast import UnexpectedAstError
from ._pythonic_engine import PythonicListToolParser

_UnexpectedAstError = UnexpectedAstError


@ToolParserManager.register_module("llama4_pythonic")  # pyright: ignore[reportUntypedClassDecorator]
class Llama4PythonicToolParser(PythonicListToolParser):
    """Tool parser for Llama 4 pythonic tool calls with optional delimiters."""

    TOOL_CALL_REGEX = re.compile(r"\s*\[.*\]\s*", re.DOTALL)
    default_bot_token = "<|python_start|>"
    default_eot_token = "<|python_end|>"

    def __init__(self, tokenizer: PreTrainedTokenizerBase, regex_timeout: float = 0.05):
        """Initialize the Llama 4 Pythonic tool parser with a bounded regex timeout."""
        super().__init__(tokenizer, regex_timeout=regex_timeout)
