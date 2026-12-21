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
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gemma4 Assistant (MTP drafter) - speculative-decoding draft model."""

from .configuration_gemma4_assistant import (
    Gemma4AssistantConfig,
    Gemma4AssistantTextConfig,
)
from .modeling_gemma4_assistant import (
    Gemma4AssistantCentroidHead,
    Gemma4AssistantForCausalLM,
    Gemma4AssistantModel,
    Gemma4AssistantOutput,
)

__all__ = (
    "Gemma4AssistantCentroidHead",
    "Gemma4AssistantConfig",
    "Gemma4AssistantForCausalLM",
    "Gemma4AssistantModel",
    "Gemma4AssistantOutput",
    "Gemma4AssistantTextConfig",
)
