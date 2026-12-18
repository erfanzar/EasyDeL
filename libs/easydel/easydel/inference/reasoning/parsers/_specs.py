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

"""Declarative specification table for token-delimited reasoning parsers."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..abstract_reasoning import ReasoningParserManager
from ..basic_parsers import AsymmetricThinkingReasoningParser, BaseThinkingReasoningParser


@dataclasses.dataclass(frozen=True)
class ThinkingParserSpec:
    """Declarative specification for a token-delimited reasoning parser."""

    class_name: str
    names: tuple[str, ...]
    doc: str
    start_token: str = "<think>"
    end_token: str = "</think>"
    base: type[BaseThinkingReasoningParser] = BaseThinkingReasoningParser
    asymmetric_reasoning: bool | None = None
    preserve_empty_output: bool = False
    prepend_start_in_batch: bool = False
    copy_content_ids: bool = False
    tag_pairs: tuple[tuple[str, str], ...] = ()
    extra_attrs: dict[str, Any] = dataclasses.field(default_factory=dict)
    module_name: str | None = None


def build_thinking_parser(spec: ThinkingParserSpec) -> type[BaseThinkingReasoningParser]:
    """Create and register a :class:`BaseThinkingReasoningParser` subclass from *spec*."""
    namespace: dict[str, Any] = {
        "__doc__": spec.doc,
        "__module__": spec.module_name or __name__,
        "start_token": spec.start_token,
        "end_token": spec.end_token,
        "preserve_empty_output": spec.preserve_empty_output,
        "prepend_start_in_batch": spec.prepend_start_in_batch,
        "copy_content_ids": spec.copy_content_ids,
        "tag_pairs": spec.tag_pairs,
        **spec.extra_attrs,
    }
    if spec.asymmetric_reasoning is not None:
        namespace["asymmetric_reasoning"] = spec.asymmetric_reasoning
    cls = type(spec.class_name, (spec.base,), namespace)
    ReasoningParserManager.register_module(list(spec.names))(cls)
    return cls


def _spec(class_name: str, names: tuple[str, ...], doc: str, **kwargs: Any) -> type[BaseThinkingReasoningParser]:
    return build_thinking_parser(ThinkingParserSpec(class_name=class_name, names=names, doc=doc, **kwargs))


DeepSeekR1ReasoningParser = _spec(
    "DeepSeekR1ReasoningParser",
    ("deepseek_r1", "deepseek-r1"),
    "Reasoning parser for DeepSeek-R1 ``<think>...</think>`` outputs.",
    module_name="easydel.inference.reasoning.parsers.deepseek_r1_reasoning_parser",
)
Ernie45ReasoningParser = _spec(
    "Ernie45ReasoningParser",
    ("ernie45",),
    "Reasoning parser for Baidu ERNIE-4.5 ``<think>...</think>`` outputs.",
    module_name="easydel.inference.reasoning.parsers.ernie45_reasoning_parser",
)
HunyuanA13BReasoningParser = _spec(
    "HunyuanA13BReasoningParser",
    ("hunyuan_a13b",),
    "Reasoning parser for Tencent Hunyuan-A13B ``<think>...</think>`` outputs.",
    module_name="easydel.inference.reasoning.parsers.hunyuan_a13b_reasoning_parser",
)
MistralReasoningParser = _spec(
    "MistralReasoningParser",
    ("mistral",),
    "Reasoning parser for Mistral ``[THINK]...[/THINK]`` outputs.",
    start_token="[THINK]",
    end_token="[/THINK]",
    module_name="easydel.inference.reasoning.parsers.mistral_reasoning_parser",
)
Olmo3ReasoningParser = _spec(
    "Olmo3ReasoningParser",
    ("olmo3",),
    "Reasoning parser for AI2 OLMo-3 ``<think>...</think>`` outputs.",
    module_name="easydel.inference.reasoning.parsers.olmo3_reasoning_parser",
)
Qwen3ReasoningParser = _spec(
    "Qwen3ReasoningParser",
    ("qwen3", "qwen3_reasoning"),
    "Reasoning parser for Qwen3 ``<think>...</think>`` outputs.",
    preserve_empty_output=True,
    module_name="easydel.inference.reasoning.parsers.qwen3_reasoning_parser",
)
Step3ReasoningParser = _spec(
    "Step3ReasoningParser",
    ("step3",),
    "Asymmetric reasoning parser for Step3 ``</think>``-delimited outputs.",
    base=AsymmetricThinkingReasoningParser,
    module_name="easydel.inference.reasoning.parsers.step3_reasoning_parser",
)
Step3p5ReasoningParser = _spec(
    "Step3p5ReasoningParser",
    ("step3p5", "step3.5"),
    "Asymmetric reasoning parser for Step-3.5 outputs.",
    base=Step3ReasoningParser,
    module_name="easydel.inference.reasoning.parsers.step3p5_reasoning_parser",
)
MiniMaxM2ReasoningParser = _spec(
    "MiniMaxM2ReasoningParser",
    ("minimax_m2",),
    "Asymmetric MiniMax M2 reasoning parser keyed off ``</think>`` only.",
    base=AsymmetricThinkingReasoningParser,
    module_name="easydel.inference.reasoning.parsers.minimax_m2_reasoning_parser",
)
MiniMaxM2AppendThinkReasoningParser = _spec(
    "MiniMaxM2AppendThinkReasoningParser",
    ("minimax_m2_append_think",),
    "MiniMax M2 reasoning parser synthesizing a missing ``<think>`` tag in batch mode.",
    asymmetric_reasoning=True,
    prepend_start_in_batch=True,
    module_name="easydel.inference.reasoning.parsers.minimax_m2_reasoning_parser",
)
GptOssReasoningParser = _spec(
    "GptOssReasoningParser",
    ("openai_gptoss", "gptoss"),
    "Reasoning parser for GptOss ``<|channel|>...<|message|>`` outputs.",
    start_token="<|channel|>",
    end_token="<|message|>",
    preserve_empty_output=True,
    copy_content_ids=True,
    extra_attrs={"CHANNEL_TAG": "<|channel|>", "MESSAGE_TAG": "<|message|>"},
    module_name="easydel.inference.reasoning.parsers.gptoss_reasoning_parser",
)
SeedOSSReasoningParser = _spec(
    "SeedOSSReasoningParser",
    ("seed_oss",),
    "Reasoning parser for Seed-OSS ``<seed:think>`` and ``<think>`` outputs.",
    start_token="<seed:think>",
    end_token="</seed:think>",
    tag_pairs=(("<seed:think>", "</seed:think>"), ("<think>", "</think>")),
    extra_attrs={
        "reasoning_start_tokens": ("<seed:think>", "<think>"),
        "reasoning_end_tokens": ("</seed:think>", "</think>"),
    },
    module_name="easydel.inference.reasoning.parsers.seedoss_reasoning_parser",
)

__all__ = [
    "DeepSeekR1ReasoningParser",
    "Ernie45ReasoningParser",
    "GptOssReasoningParser",
    "HunyuanA13BReasoningParser",
    "MiniMaxM2AppendThinkReasoningParser",
    "MiniMaxM2ReasoningParser",
    "MistralReasoningParser",
    "Olmo3ReasoningParser",
    "Qwen3ReasoningParser",
    "SeedOSSReasoningParser",
    "Step3ReasoningParser",
    "Step3p5ReasoningParser",
    "ThinkingParserSpec",
    "build_thinking_parser",
]
