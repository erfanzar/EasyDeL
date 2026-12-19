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

"""Quantization configuration, array/model quantizers, QAT/QT rules, STE, and TurboQuant."""

from ._configs import DEFAULT_QUANTIZATION_PATTERN, QuantizationConfig, QuantizationType, resolve_quantization_pattern
from ._quantized_training import (
    DEFAULT_QUANTIZED_MODULE_PATH,
    apply_quantization_rules,
    build_quantization_provider,
    quantization_config_to_rule,
)
from ._quants import EasyQuantizer, quantize
from ._straight_through import (
    straight_through,
    straight_through_1bit,
    straight_through_8bit,
    straight_through_channelwise,
    straight_through_mxfp4,
    straight_through_mxfp8,
    straight_through_nf4,
    straight_through_nvfp8,
)
from ._turboquant import TurboQuantConfig, TurboQuantConstants

EasyDeLQuantizationConfig = QuantizationConfig

__all__ = (
    "DEFAULT_QUANTIZATION_PATTERN",
    "DEFAULT_QUANTIZED_MODULE_PATH",
    "EasyDeLQuantizationConfig",
    "EasyQuantizer",
    "QuantizationConfig",
    "QuantizationType",
    "TurboQuantConfig",
    "TurboQuantConstants",
    "apply_quantization_rules",
    "build_quantization_provider",
    "quantization_config_to_rule",
    "quantize",
    "resolve_quantization_pattern",
    "straight_through",
    "straight_through_1bit",
    "straight_through_8bit",
    "straight_through_channelwise",
    "straight_through_mxfp4",
    "straight_through_mxfp8",
    "straight_through_nf4",
    "straight_through_nvfp8",
)
