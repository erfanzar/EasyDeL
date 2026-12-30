# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL RMSNorm & RMSNormGated kernels."""

from ._sm100_common import has_blackwell_cute_rms_norm_support
from ._sm100_dw_reduce import CuteDwReduceKernel, get_cute_dw_reduce_ffi
from ._sm100_rms_norm import (
    CuteRmsNormBwdKernel,
    CuteRmsNormFwdKernel,
    get_cute_rms_norm_bwd_ffi,
    get_cute_rms_norm_fwd_ffi,
    resolve_cute_rms_bwd_blocks,
    resolve_cute_rms_tiling,
)
from ._sm100_rms_norm_gated import (
    CuteRmsNormGatedBwdKernel,
    CuteRmsNormGatedFwdKernel,
    get_cute_rms_norm_gated_bwd_ffi,
    get_cute_rms_norm_gated_fwd_ffi,
    resolve_cute_rms_gated_bwd_blocks,
    resolve_cute_rms_gated_tiling,
)
from ._sm100_rms_norm_gated_f32 import (
    CuteRmsNormGatedF32Warp128BwdKernel,
    CuteRmsNormGatedF32Warp128FwdKernel,
    get_cute_rms_norm_gated_f32_128_bwd_ffi,
    get_cute_rms_norm_gated_f32_128_fwd_ffi,
    resolve_cute_rms_gated_f32_128_bwd_blocks,
)

__all__ = (
    "CuteDwReduceKernel",
    "CuteRmsNormBwdKernel",
    "CuteRmsNormFwdKernel",
    "CuteRmsNormGatedBwdKernel",
    "CuteRmsNormGatedF32Warp128BwdKernel",
    "CuteRmsNormGatedF32Warp128FwdKernel",
    "CuteRmsNormGatedFwdKernel",
    "get_cute_dw_reduce_ffi",
    "get_cute_rms_norm_bwd_ffi",
    "get_cute_rms_norm_fwd_ffi",
    "get_cute_rms_norm_gated_bwd_ffi",
    "get_cute_rms_norm_gated_f32_128_bwd_ffi",
    "get_cute_rms_norm_gated_f32_128_fwd_ffi",
    "get_cute_rms_norm_gated_fwd_ffi",
    "has_blackwell_cute_rms_norm_support",
    "resolve_cute_rms_bwd_blocks",
    "resolve_cute_rms_gated_bwd_blocks",
    "resolve_cute_rms_gated_f32_128_bwd_blocks",
    "resolve_cute_rms_gated_tiling",
    "resolve_cute_rms_tiling",
)
