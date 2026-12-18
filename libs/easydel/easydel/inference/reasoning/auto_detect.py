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

"""Auto-detection of reasoning parsers from model configuration and tokenizer."""

from __future__ import annotations

import re
import typing as tp

from ._stream_table import detect_registered_parser, expand_model_map
from .abstract_reasoning import ReasoningParserManager, ReasoningParserName

MODEL_TYPE_TO_REASONING_PARSER: dict[str, ReasoningParserName] = expand_model_map(
    (
        (("qwen3_5_moe", "qwen3_5", "qwen3_moe", "qwen3_next", "qwen3"), "qwen3"),
        (("deepseek_v3",), "deepseek_v3"),
        (("mistral3", "mistral", "mixtral"), "mistral"),
        (("granite",), "granite"),
        (("olmo3", "olmo2", "olmo"), "olmo3"),
        (
            ("glm5_next", "glm_moe_dsa", "glm4_moe_lite", "glm4_moe", "glm46v", "glm4v_moe", "glm4v", "glm4", "glm"),
            "glm45",
        ),
        (("seed_oss", "seed"), "seed_oss"),
        (("ernie",), "ernie45"),
        (("minimax_text_01", "minimax"), "minimax_m2"),
        (("hunyuan",), "hunyuan_a13b"),
        (("step3p5", "step3.5"), "step3p5"),
        (("step3", "step"), "step3"),
        (("gemma4_text", "gemma4"), "gemma4"),
        (("kimi_k2", "kimi"), "kimi_k2"),
        (("gpt_oss",), "gptoss"),
        (
            (
                "qwen2_moe",
                "qwen2",
                "deepseek_v2",
                "deepseek",
                "llama4",
                "llama",
                "phi4",
                "phimoe",
                "phi3",
                "phi",
                "internlm2",
                "internlm",
                "gemma3",
                "gemma2",
                "gemma",
                "cohere2",
                "cohere",
                "command_r",
                "jamba",
                "smollm3",
                "exaone4",
                "exaone",
                "falcon_h1",
                "falcon",
                "xerxes2",
                "xerxes",
                "stablelm",
                "starcoder",
            ),
            "deepseek_r1",
        ),
    )
)

_TEMPLATE_HINTS: tuple[tuple[str, ReasoningParserName], ...] = (
    ("[THINK]", "mistral"),
    ("Here's my thought process:", "granite"),
    ("Here is my thought process:", "granite"),
    ("<|channel>", "gemma4"),
    ("<|channel|>", "gptoss"),
    ("<seed:think>", "seed_oss"),
    ("<think>", "deepseek_r1"),
)
_VOCAB_HINTS: tuple[tuple[str, ReasoningParserName], ...] = (
    ("[THINK]", "mistral"),
    ("<|channel>", "gemma4"),
    ("<|channel|>", "gptoss"),
    ("<seed:think>", "seed_oss"),
    ("<think>", "deepseek_r1"),
)
_DEFAULT_PARSER: ReasoningParserName = "deepseek_r1"


def detect_reasoning_parser(
    *, parser_name: str | None = None, model_type: str | None = None, tokenizer: tp.Any | None = None
) -> ReasoningParserName:
    """Auto-detect the appropriate reasoning parser name."""
    return detect_registered_parser(
        parser_name=parser_name,
        model_type=model_type,
        tokenizer=tokenizer,
        registry=ReasoningParserManager.reasoning_parsers,
        model_type_map=MODEL_TYPE_TO_REASONING_PARSER,
        template_hints=_TEMPLATE_HINTS,
        vocab_hints=_VOCAB_HINTS,
        default=_DEFAULT_PARSER,
    )


def get_reasoning_tags(
    *, parser_name: str | None = None, model_type: str | None = None, tokenizer: tp.Any | None = None
) -> tuple[str, str]:
    """Resolve ``(start_tag, end_tag)`` for a model's reasoning parser."""
    name = detect_reasoning_parser(parser_name=parser_name, model_type=model_type, tokenizer=tokenizer)
    try:
        parser_cls = ReasoningParserManager.get_reasoning_parser(name)
        return getattr(parser_cls, "start_token", "<think>"), getattr(parser_cls, "end_token", "</think>")
    except KeyError:
        return "<think>", "</think>"


def make_reasoning_stripper(
    *, parser_name: str | None = None, model_type: str | None = None, tokenizer: tp.Any | None = None
) -> tp.Callable[[str], str]:
    """Build a callable that strips closed and unclosed reasoning blocks from text."""
    name = detect_reasoning_parser(parser_name=parser_name, model_type=model_type, tokenizer=tokenizer)
    try:
        parser_cls = ReasoningParserManager.get_reasoning_parser(name)
    except KeyError:
        closed_re = re.compile(r"<think>.*?</think>", re.DOTALL)
        unclosed_re = re.compile(r"<think>.*", re.DOTALL)
        return lambda text: unclosed_re.sub("", closed_re.sub("", text)).strip()

    def strip_registered_reasoning(text: str) -> str:
        parser = parser_cls(tokenizer)
        _, content = parser.extract_reasoning(text)
        result = content or ""
        openers = getattr(parser, "reasoning_start_tokens", (getattr(parser, "start_token", ""),))
        if isinstance(openers, str):
            openers = (openers,)
        while result and (positions := [result.find(m) for m in openers if m and m in result]):
            at = min(positions)
            _, following = parser.extract_reasoning(result[at:])
            stripped = result[:at] + (following or "")
            if stripped == result:
                break
            result = stripped
        return result.strip()

    return strip_registered_reasoning
