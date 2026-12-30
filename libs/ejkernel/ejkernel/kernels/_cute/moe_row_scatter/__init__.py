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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL ``moe_row_scatter`` package."""

from ._cute_impl import moe_row_scatter_cute, moe_row_scatter_cute_unsupported_reason
from ._interface import moe_row_scatter
from ._sm100_common import has_blackwell_cute_moe_row_scatter_support
from ._sm100_scatter import (
    CuteMoeRowScatterDotKernel,
    CuteMoeRowScatterKernel,
    get_cute_moe_row_scatter_dot_ffi,
    get_cute_moe_row_scatter_ffi,
    resolve_cute_scatter_dot_tiling,
    resolve_cute_scatter_tiling,
)

__all__ = (
    "CuteMoeRowScatterDotKernel",
    "CuteMoeRowScatterKernel",
    "get_cute_moe_row_scatter_dot_ffi",
    "get_cute_moe_row_scatter_ffi",
    "has_blackwell_cute_moe_row_scatter_support",
    "moe_row_scatter",
    "moe_row_scatter_cute",
    "moe_row_scatter_cute_unsupported_reason",
    "resolve_cute_scatter_dot_tiling",
    "resolve_cute_scatter_tiling",
)
