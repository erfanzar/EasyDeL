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

"""CuTe DSL grouped matrix multiplication kernel implementations."""

from ._cute_impl import (
    grouped_matmul_cute,
    grouped_matmul_cute_down_bwd_fused,
    grouped_matmul_cute_drhs,
    grouped_matmul_cute_fwd,
)
from ._cute_kernels import has_blackwell_cute_gmm_support, is_cute_grouped_matmul_eligible
from ._interface import grouped_matmul

__all__ = (
    "grouped_matmul",
    "grouped_matmul_cute",
    "grouped_matmul_cute_down_bwd_fused",
    "grouped_matmul_cute_drhs",
    "grouped_matmul_cute_fwd",
    "has_blackwell_cute_gmm_support",
    "is_cute_grouped_matmul_eligible",
)
