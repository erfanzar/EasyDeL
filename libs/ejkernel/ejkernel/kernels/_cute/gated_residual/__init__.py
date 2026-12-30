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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL ``gated_residual_inject_rms_norm`` kernels."""

from ._sm100_common import has_blackwell_cute_gated_residual_support
from ._sm100_dw_reduce import CuteGrDwReduceKernel, get_cute_gr_dw_reduce_ffi
from ._sm100_inject_norm import (
    CuteInjectRmsNormBwdKernel,
    CuteInjectRmsNormFwdKernel,
    can_use_cute_inject_norm_bwd,
    get_cute_inject_rms_norm_bwd_ffi,
    get_cute_inject_rms_norm_fwd_ffi,
    resolve_cute_inject_norm_bwd_blocks,
    resolve_cute_inject_norm_bwd_ctas_per_sm,
    resolve_cute_inject_norm_tiling,
)

__all__ = (
    "CuteGrDwReduceKernel",
    "CuteInjectRmsNormBwdKernel",
    "CuteInjectRmsNormFwdKernel",
    "can_use_cute_inject_norm_bwd",
    "get_cute_gr_dw_reduce_ffi",
    "get_cute_inject_rms_norm_bwd_ffi",
    "get_cute_inject_rms_norm_fwd_ffi",
    "has_blackwell_cute_gated_residual_support",
    "resolve_cute_inject_norm_bwd_blocks",
    "resolve_cute_inject_norm_bwd_ctas_per_sm",
    "resolve_cute_inject_norm_tiling",
)
