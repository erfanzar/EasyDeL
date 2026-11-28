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

"""Reasoning parser for StepFun Step3 thinking models.

Step3 uses an asymmetric chain-of-thought grammar: the opening ``<think>``
marker is *never* emitted by the model, only the closing ``</think>`` marker
appears. The parser therefore treats every text chunk before the first
``</think>`` as reasoning and everything after as visible content. If a
stray ``<think>`` literal does appear in the output it is stripped before
the reasoning is surfaced.
"""

from __future__ import annotations

from ..abstract_reasoning import ReasoningParserManager
from ..basic_parsers import AsymmetricThinkingReasoningParser


@ReasoningParserManager.register_module(["step3"])  # pyright: ignore[reportUntypedClassDecorator]
class Step3ReasoningParser(AsymmetricThinkingReasoningParser):
    """Reasoning parser for Step3 chain-of-thought outputs (asymmetric grammar).

    Inherits the asymmetric ``</think>``-keyed grammar from
    :class:`AsymmetricThinkingReasoningParser`.
    """

    start_token = "<think>"
    end_token = "</think>"
