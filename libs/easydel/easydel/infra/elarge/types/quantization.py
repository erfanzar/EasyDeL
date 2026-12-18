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

"""Quantization TypedDict schemas for post-training compression and QAT/QT."""

from __future__ import annotations

import typing as tp
from typing import NotRequired, TypedDict

from easydel.infra.etils import EasyDeLPlatforms
from easydel.layers import QuantizationConfig


class EasyDeLQuantizationCfg(TypedDict, total=False):
    """Per-tensor weight or KV-cache quantization configuration."""

    dtype: NotRequired[
        tp.Literal[
            "nf4",
            "int8",
            "affine",
            "ternary",
            "binary",
            "mxfp8",
            "nvfp8",
            "mxfp4",
            "nvfp4",
            "channelwise",
            "w4a16",
            "w8a16",
            "w4a8",
            "w4a4",
            "w8a8",
        ]
    ]
    runtime_dtype: NotRequired[
        tp.Literal["nf4", "int8", "affine", "ternary", "binary", "mxfp8", "nvfp8", "mxfp4", "nvfp4", "channelwise"]
    ]
    group_size: NotRequired[int]
    bits: NotRequired[int]
    simulate: NotRequired[bool]
    jax_native: NotRequired[bool]
    pattern: NotRequired[str | None]
    activation_bits: NotRequired[tp.Literal[4, 8, 16]]
    activation_policy: NotRequired[tp.Literal["auto", "explicit"]]


class QuantizedTrainingCfg(TypedDict, total=False):
    """Training-time quantization (QT / QAT) keys of the ``quantization`` section."""

    training: NotRequired[str]
    training_config_path: NotRequired[str]
    training_module_path: NotRequired[str]
    training_tile_size: NotRequired[int]


class QuantizationCfg(QuantizedTrainingCfg, total=False):
    """Top-level quantization configuration for weights, KV cache, QMM, and QT/QAT."""

    method: NotRequired[str | None]
    group_size: NotRequired[int]
    linear_pattern: NotRequired[str | None]
    linear_group_size: NotRequired[int | None]
    platform: NotRequired[EasyDeLPlatforms | None]
    kv_cache: NotRequired[QuantizationConfig | EasyDeLQuantizationCfg | None]
    model: NotRequired[QuantizationConfig | EasyDeLQuantizationCfg | None]
    apply_quantization: NotRequired[bool]
    use_qmm_best_config: NotRequired[bool]
    qmm_platform_override: NotRequired[str | None]
    qmm_tpu_path_override: NotRequired[str | None]
