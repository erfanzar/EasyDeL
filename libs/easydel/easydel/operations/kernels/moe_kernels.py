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

"""MoE local-expert FFN and row-gather operation adapters over eJKernel."""

from __future__ import annotations

from ejkernel.modules import (  # pyright: ignore[reportMissingTypeStubs]
    moe_local_ffn as ejkernel_moe_local_ffn,  # noqa: F401
)
from ejkernel.modules import (
    moe_route_sort as ejkernel_moe_route_sort,  # noqa: F401
)
from ejkernel.modules import (
    moe_row_gather as ejkernel_moe_row_gather,  # noqa: F401
)
from ejkernel.modules import (
    moe_row_gather_quantized as ejkernel_moe_row_gather_quantized,  # noqa: F401
)
from ejkernel.modules import (
    moe_row_gather_sum as ejkernel_moe_row_gather_sum,  # noqa: F401
)
from ejkernel.modules import (
    moe_row_gather_sum_packed as ejkernel_moe_row_gather_sum_packed,  # noqa: F401
)
from ejkernel.modules import (
    moe_row_scatter as ejkernel_moe_row_scatter,  # noqa: F401
)
from ejkernel.modules.operations.moe_group_topk_select import (
    moe_group_topk_select as ejkernel_moe_group_topk_select,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = (
    "MoeGroupTopKSelectOp",
    "MoeLocalFfnOp",
    "MoeRouteSortOp",
    "MoeRowGatherOp",
    "MoeRowGatherQuantizedOp",
    "MoeRowGatherSumOp",
    "MoeRowGatherSumPackedOp",
    "MoeRowScatterOp",
)

MoeGroupTopKSelectOp = make_ejkernel_op(
    "MoeGroupTopKSelectOp",
    "moe_group_topk_select",
    "ejkernel_moe_group_topk_select",
    module=__name__,
    pass_mesh_specs=True,
)
MoeLocalFfnOp = make_ejkernel_op(
    "MoeLocalFfnOp", "moe_local_ffn", "ejkernel_moe_local_ffn", module=__name__, pass_mesh_specs=True
)
MoeRouteSortOp = make_ejkernel_op(
    "MoeRouteSortOp", "moe_route_sort", "ejkernel_moe_route_sort", module=__name__, pass_mesh_specs=True
)
MoeRowGatherOp = make_ejkernel_op(
    "MoeRowGatherOp", "moe_row_gather", "ejkernel_moe_row_gather", module=__name__, pass_mesh_specs=True
)
MoeRowGatherSumOp = make_ejkernel_op(
    "MoeRowGatherSumOp", "moe_row_gather_sum", "ejkernel_moe_row_gather_sum", module=__name__, pass_mesh_specs=True
)
MoeRowGatherQuantizedOp = make_ejkernel_op(
    "MoeRowGatherQuantizedOp",
    "moe_row_gather_quantized",
    "ejkernel_moe_row_gather_quantized",
    module=__name__,
    pass_mesh_specs=True,
)
MoeRowGatherSumPackedOp = make_ejkernel_op(
    "MoeRowGatherSumPackedOp",
    "moe_row_gather_sum_packed",
    "ejkernel_moe_row_gather_sum_packed",
    module=__name__,
    pass_mesh_specs=True,
)
MoeRowScatterOp = make_ejkernel_op(
    "MoeRowScatterOp", "moe_row_scatter", "ejkernel_moe_row_scatter", module=__name__, pass_mesh_specs=True
)
