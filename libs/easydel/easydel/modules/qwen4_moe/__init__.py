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

"""Qwen4-MoE: multimodal hybrid GatedDeltaNet / QSA MoE with hyper-connections, PLE, and MTP."""

from .modeling_qwen4_moe import (
    QWEN4_MOE_CAUSAL_LM_KEY_RULES,
    QWEN4_MOE_FP32_PARAM_PATTERNS,
    QWEN4_MOE_MODEL_KEY_RULES,
    QWEN4_MOE_TEXT_KEY_RULES,
    QWEN4_MOE_VLM_KEY_RULES,
    Qwen4MoeAttention,
    Qwen4MoeAttentionOutput,
    Qwen4MoeCausalLMOutputWithPast,
    Qwen4MoeDecoderLayer,
    Qwen4MoeDecoderOutput,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeGatedDeltaNet,
    Qwen4MoeModel,
    Qwen4MoeMTPHead,
    Qwen4MoeMTPLayer,
    Qwen4MoeMTPOutput,
    Qwen4MoeSparseMoeBlock,
    Qwen4MoeTextModel,
    Qwen4MoeTextModelOutputWithPast,
    Qwen4MoeVisionModel,
)
from .qwen4_moe_configuration import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig

__all__ = (
    "QWEN4_MOE_CAUSAL_LM_KEY_RULES",
    "QWEN4_MOE_FP32_PARAM_PATTERNS",
    "QWEN4_MOE_MODEL_KEY_RULES",
    "QWEN4_MOE_TEXT_KEY_RULES",
    "QWEN4_MOE_VLM_KEY_RULES",
    "Qwen4MoeAttention",
    "Qwen4MoeAttentionOutput",
    "Qwen4MoeCausalLMOutputWithPast",
    "Qwen4MoeConfig",
    "Qwen4MoeDecoderLayer",
    "Qwen4MoeDecoderOutput",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeGatedDeltaNet",
    "Qwen4MoeMTPHead",
    "Qwen4MoeMTPLayer",
    "Qwen4MoeMTPOutput",
    "Qwen4MoeModel",
    "Qwen4MoeSparseMoeBlock",
    "Qwen4MoeTextConfig",
    "Qwen4MoeTextModel",
    "Qwen4MoeTextModelOutputWithPast",
    "Qwen4MoeVisionConfig",
    "Qwen4MoeVisionModel",
)
