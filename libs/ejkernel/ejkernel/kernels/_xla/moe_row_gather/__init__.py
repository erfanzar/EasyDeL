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

"""XLA backend for the MoE row gathers (gather reference and mandatory fallback)."""

from ._interface import (
    moe_row_gather,
    moe_row_gather_quantized,
    moe_row_gather_sum,
    moe_row_gather_sum_packed,
    moe_row_scatter,
)
from ._xla_impl import (
    moe_row_gather_quantized_xla,
    moe_row_gather_sum_packed_xla,
    moe_row_gather_sum_xla,
    moe_row_gather_xla,
    moe_row_scatter_xla,
    pack_rows_paired,
    unpack_rows_paired,
)

__all__ = (
    "moe_row_gather",
    "moe_row_gather_quantized",
    "moe_row_gather_quantized_xla",
    "moe_row_gather_sum",
    "moe_row_gather_sum_packed",
    "moe_row_gather_sum_packed_xla",
    "moe_row_gather_sum_xla",
    "moe_row_gather_xla",
    "moe_row_scatter",
    "moe_row_scatter_xla",
    "pack_rows_paired",
    "unpack_rows_paired",
)
