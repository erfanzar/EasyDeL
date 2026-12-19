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

"""Externally quantized checkpoint decoding seam, adapters, schemes, and reform rules."""

from ._adapter import (
    CHECKPOINT_QUANT_CATEGORY,
    CheckpointQuantAdapter,
    ConfigParse,
    DeclarativeCheckpointAdapter,
    IgnoreRules,
    available_quant_methods,
    get_adapter,
    register_adapter,
)
from ._canonical import (
    ActivationPolicy,
    ActivationQuantKind,
    CanonicalQuantizedWeight,
    QuantSpec,
    SourceFormat,
)
from ._codecs import (
    decode_awq_int4,
    decode_gptq_int4,
    decode_mxfp4,
    decode_nvfp4,
    decode_scaled_elements,
)
from ._decode import (
    decode_e4m3_scale,
    decode_e8m0_scale,
    expand_scale,
    largest_supported_group_size,
    unpack_uint8_to_e2m1,
    unpack_uint32_to_uint4,
)

# Importing format adapters registers them under CHECKPOINT_QUANT_CATEGORY.
from ._formats import (
    AwqAdapter,
    CompressedTensorsAdapter,
    GptqAdapter,
    Mxfp4Adapter,
    Nvfp4Adapter,
    ScaledElementsAdapter,
)
from ._reform import (
    LOADABLE_PARAM_NAMES,
    ExtractField,
    FromCanonical,
    RebuildCanonical,
    ToCanonical,
    canonical_param_names,
    checkpoint_quant_reform_param,
)
from ._scheme import CheckpointQuantScheme, ResolvedScheme

__all__ = (
    "CHECKPOINT_QUANT_CATEGORY",
    "LOADABLE_PARAM_NAMES",
    "ActivationPolicy",
    "ActivationQuantKind",
    "AwqAdapter",
    "CanonicalQuantizedWeight",
    "CheckpointQuantAdapter",
    "CheckpointQuantScheme",
    "CompressedTensorsAdapter",
    "ConfigParse",
    "DeclarativeCheckpointAdapter",
    "ExtractField",
    "FromCanonical",
    "GptqAdapter",
    "IgnoreRules",
    "Mxfp4Adapter",
    "Nvfp4Adapter",
    "QuantSpec",
    "RebuildCanonical",
    "ResolvedScheme",
    "ScaledElementsAdapter",
    "SourceFormat",
    "ToCanonical",
    "available_quant_methods",
    "canonical_param_names",
    "checkpoint_quant_reform_param",
    "decode_awq_int4",
    "decode_e4m3_scale",
    "decode_e8m0_scale",
    "decode_gptq_int4",
    "decode_mxfp4",
    "decode_nvfp4",
    "decode_scaled_elements",
    "expand_scale",
    "get_adapter",
    "largest_supported_group_size",
    "register_adapter",
    "unpack_uint8_to_e2m1",
    "unpack_uint32_to_uint4",
)
