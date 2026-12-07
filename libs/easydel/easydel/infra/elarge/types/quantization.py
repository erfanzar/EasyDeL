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

"""Quantization TypedDicts.

Defines configuration structures for model weight quantization and
KV cache compression, supporting various quantization formats
(NF4, INT8, FP8, ternary, binary) with configurable group sizes.
"""

from __future__ import annotations

import typing as tp
from typing import NotRequired, TypedDict

from easydel.infra.etils import EasyDeLPlatforms
from easydel.layers import QuantizationConfig


class EasyDeLQuantizationCfg(TypedDict, total=False):
    """Extended quantization configuration with layer selection patterns.

    Attributes:
        dtype: Quantization format for model weights (e.g., ``"nf4"``,
            ``"int8"``, ``"mxfp8"``).
        runtime_dtype: Quantization format used at inference time, allowing
            a different format than the stored weights.
        group_size: Number of elements per quantization group for
            block-wise quantization.
        bits: Number of bits for quantized representation.
        simulate: If ``True``, simulate quantization without actually
            quantizing (for debugging).
        jax_native: Use JAX-native quantization kernels instead of custom
            implementations.
        pattern: Regex pattern to select which layers to quantize
            (e.g., ``".*mlp.*"``). Omit or pass ``"auto"`` / ``None`` to use
            EasyDeL's safe automatic pattern (which honors model-specific
            ``default_quantization_pattern(dtype)`` hooks and excludes
            embeddings, norms, output heads, MoE routers/scalar gates,
            indexers, hyper-connections, PLE/Engram, MLA ``kv_b_proj``, tiny
            recurrent gates, MTP heads, and vision/audio towers).
        activation_bits: Activation precision (4, 8 or 16) for channelwise
            integer matmuls; used with ``activation_policy="explicit"``.
        activation_policy: ``"explicit"`` makes kernels honor
            ``activation_bits``; ``"auto"`` keeps legacy selection.

    The integer matmul presets ``"w4a16"``, ``"w8a16"``, ``"w4a8"``,
    ``"w4a4"`` and ``"w8a8"`` are accepted as ``dtype`` and expand to
    channelwise storage with the matching explicit activation precision.
    """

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
    """Training-time quantization keys of the ``quantization`` section.

    Distinct from the post-training keys alongside them, which compress a
    finished checkpoint. These change what happens during training, and
    which of two regimes you get depends on the preset:

    * ``int8``, ``int4``, ``fp8`` quantize both operands, so the matmul
      itself runs in the narrow type -- *quantized training*, and the
      reason to use it is throughput.
    * ``w8a16``, ``w4a16``, ``nf4``, ``mxfp4`` quantize only the weight
      and reconstruct it, leaving the matmul in the compute dtype --
      *quantization-aware training*, whose product is a model that
      tolerates the quantization applied later at deployment.

    Attributes:
        training: The numeric regime. A preset name (``"int8"``, ``"int4"``,
            ``"fp8"``, ``"fp4"``, ``"w4a16"``, ``"w8a16"``, ``"nf4"``), or
            ``"intmp"`` to read per-module rules from
            ``training_config_path``. Absent or empty leaves training in
            full precision.
        training_config_path: Path to a mixed-precision JSON file mapping
            module-path patterns to ``{w_bits, a_bits, w_scale, a_scale,
            tile_size}`` entries. Required when ``training`` is ``"intmp"``.
            MaxText's files are read verbatim.
        training_module_path: Regex narrowing which modules the preset applies
            to. Defaults to every projection except embeddings, norms, the
            language-model head, and mixture-of-experts routers.
        training_tile_size: Subchannel tile size on the contracted axis. Use
            64-256; smaller tiles spend more on scales than they save on
            values.
    """

    training: NotRequired[str]
    training_config_path: NotRequired[str]
    training_module_path: NotRequired[str]
    training_tile_size: NotRequired[int]


class QuantizationCfg(QuantizedTrainingCfg, total=False):
    """Quantization configuration for model compression and efficiency.

    Attributes:
        platform: Target platform for quantization kernel selection.
            ``None`` for auto-detection.
        kv_cache: Quantization config applied to the KV cache for memory
            savings during inference. ``None`` to disable KV cache
            quantization.
        model: Quantization config applied to model weights. ``None`` to
            disable weight quantization.
        apply_quantization: Master switch to enable/disable quantization.
        use_qmm_best_config: Use QMM (Quantized Matrix Multiply) best-known
            configuration for the target platform.
        qmm_platform_override: Override the detected platform for QMM
            kernel selection (e.g., ``"xla"``).
        qmm_tpu_path_override: Override the TPU QMM code path
            (e.g., ``"packed"``).

    The ``training*`` keys inherited from :class:`QuantizedTrainingCfg`
    change what happens *during training*, which is a different job from
    the compression keys above: they leave the stored weights at full
    precision and act on the matmul instead.
    """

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
