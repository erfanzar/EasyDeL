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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL QSA block-sparse attention kernels."""

from ._sm100_bwd_dq import CuteQsaBwdDQ256Kernel, CuteQsaSortBlockStartsKernel, get_cute_qsa_bwd_dq_d256_ffi
from ._sm100_common import has_blackwell_cute_qsa_dkv_support, has_blackwell_cute_qsa_support
from ._sm100_dkv import (
    CuteQsaBwdDKV256Kernel,
    get_cute_qsa_bwd_dkv_d256_ffi,
    sm100_cute_qsa_bwd_dkv_d256,
)
from ._sm100_fwd import CuteQsaFwd256Kernel, get_cute_qsa_fwd_d256_ffi
from ._sm100_mask import CuteQsaBuildTileMask128Kernel, get_cute_qsa_build_tile_mask_128_ffi

__all__ = (
    "CuteQsaBuildTileMask128Kernel",
    "CuteQsaBwdDKV256Kernel",
    "CuteQsaBwdDQ256Kernel",
    "CuteQsaFwd256Kernel",
    "CuteQsaSortBlockStartsKernel",
    "get_cute_qsa_build_tile_mask_128_ffi",
    "get_cute_qsa_bwd_dkv_d256_ffi",
    "get_cute_qsa_bwd_dq_d256_ffi",
    "get_cute_qsa_fwd_d256_ffi",
    "has_blackwell_cute_qsa_dkv_support",
    "has_blackwell_cute_qsa_support",
    "sm100_cute_qsa_bwd_dkv_d256",
)
