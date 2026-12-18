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

"""Auto-detection of tool call parsers from model configuration and tokenizer."""

from __future__ import annotations

import typing as tp

from ..reasoning._stream_table import detect_registered_parser, expand_model_map
from .abstract_tool import ToolParserManager, ToolParserName

MODEL_TYPE_TO_TOOL_PARSER: dict[str, ToolParserName] = expand_model_map(
    (
        (("qwen3_5_moe", "qwen3_5", "qwen3_5_moe_text", "qwen3_5_text"), "qwen3_coder"),
        (("qwen3_next",), "qwen3_xml"),
        (("deepseek_v32",), "deepseek_v32"),
        (("deepseek_v31",), "deepseek_v31"),
        (("deepseek_v3", "deepseek_v2"), "deepseek_v3"),
        (("llama4",), "llama4_json"),
        (("llama",), "llama3_json"),
        (("mistral3", "mistral", "mixtral"), "mistral"),
        (("granite",), "granite"),
        (("olmo3", "olmo2", "olmo"), "olmo3"),
        (("phi4",), "phi4_mini_json"),
        (("glm5_next", "glm_moe_dsa", "glm4_moe_lite", "glm4_moe", "glm46v", "glm4v_moe"), "glm47"),
        (("glm4v", "glm4", "glm"), "glm45"),
        (("internlm2", "internlm"), "internlm"),
        (("seed_oss", "seed"), "seed_oss"),
        (("ernie",), "ernie45"),
        (("minimax_text_01", "minimax"), "minimax_m2"),
        (("hunyuan",), "hunyuan_a13b"),
        (("step3p5", "step3.5"), "step3p5"),
        (("step3", "step"), "step3"),
        (("gemma4_text", "gemma4"), "gemma4"),
        (("gemma2", "gemma"), "functiongemma"),
        (("jamba",), "jamba"),
        (("kimi_k2", "kimi"), "kimi_k2"),
        (("gpt_oss",), "openai"),
        (
            (
                "qwen3_moe",
                "qwen3",
                "qwen2_moe",
                "qwen2",
                "deepseek",
                "phimoe",
                "phi3",
                "phi",
                "gemma3",
                "cohere2",
                "cohere",
                "command_r",
                "smollm3",
                "exaone4",
                "exaone",
                "falcon_h1",
                "falcon",
                "xerxes2",
                "xerxes",
                "stablelm",
            ),
            "hermes",
        ),
    )
)

_TEMPLATE_HINTS: tuple[tuple[str, ToolParserName], ...] = (
    ("<|tool_calls_section_begin|>", "kimi_k2"),
    ("<｜DSML｜function_calls>", "deepseek_v32"),
    ("<｜tool▁calls▁begin｜>", "deepseek_v3"),
    ("[TOOL_CALLS]", "mistral"),
    ("<|action_start|>", "internlm"),
    ("<seed:tool_call>", "seed_oss"),
    ("<minimax:tool_call>", "minimax_m2"),
    ("<steptml:invoke", "step3"),
    ("functools[", "phi4_mini_json"),
    ("<tool_calls>", "hunyuan_a13b"),
    ("<|tool_call>call:", "gemma4"),
    ("<function=", "qwen3_xml"),
    ('<function name="', "qwen3_xml"),
    ("<arg_key>", "glm45"),
    ("<tool_call>", "hermes"),
)
_VOCAB_HINTS: tuple[tuple[str, ToolParserName], ...] = (
    ("<|tool_calls_section_begin|>", "kimi_k2"),
    ("<｜DSML｜function_calls>", "deepseek_v32"),
    ("<｜tool▁calls▁begin｜>", "deepseek_v3"),
    ("[TOOL_CALLS]", "mistral"),
    ("<|action_start|>", "internlm"),
    ("<seed:tool_call>", "seed_oss"),
    ("<tool_call>", "hermes"),
)
_DEFAULT_PARSER: ToolParserName = "hermes"


def detect_tool_parser(
    *, parser_name: str | None = None, model_type: str | None = None, tokenizer: tp.Any | None = None
) -> ToolParserName:
    """Auto-detect the appropriate tool call parser name."""
    return detect_registered_parser(
        parser_name=parser_name,
        model_type=model_type,
        tokenizer=tokenizer,
        registry=ToolParserManager.tool_parsers,
        model_type_map=MODEL_TYPE_TO_TOOL_PARSER,
        template_hints=_TEMPLATE_HINTS,
        vocab_hints=_VOCAB_HINTS,
        default=_DEFAULT_PARSER,
    )
