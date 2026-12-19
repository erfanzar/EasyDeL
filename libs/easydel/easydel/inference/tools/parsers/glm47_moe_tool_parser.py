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

"""GLM-4.7 MoE tool parser extending GLM-4 MoE with ``<arg_key>``-delimited splitting."""

from __future__ import annotations

import re

from transformers import AutoTokenizer as AnyTokenizer

from ..abstract_tool import ToolParserManager
from .glm4_moe_tool_parser import Glm4MoeModelToolParser


@ToolParserManager.register_module(["glm47", "glm-4.7"])  # pyright: ignore[reportUntypedClassDecorator]
class Glm47MoeModelToolParser(Glm4MoeModelToolParser):
    """Tool parser for GLM-4.7 MoE models."""

    def __init__(self, tokenizer: AnyTokenizer):
        """Initialize the GLM-4.7 MoE parser with updated regex patterns."""
        super().__init__(tokenizer)
        self.func_detail_regex = re.compile(r"<tool_call>(.*?)(<arg_key>.*?)?</tool_call>", re.DOTALL)
        self.func_arg_regex = re.compile(
            r"<arg_key>(.*?)</arg_key>(?:\n|\s)*<arg_value>(.*?)</arg_value>",
            re.DOTALL,
        )

    def _extract_func_detail(self, block_body: str) -> tuple[str, str]:
        """Split a GLM-4.7 tool-call body at the first ``<arg_key>`` marker."""
        arg_idx = block_body.find("<arg_key>")
        return (block_body.strip(), "") if arg_idx == -1 else (block_body[:arg_idx].strip(), block_body[arg_idx:])
