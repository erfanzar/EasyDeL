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

"""Collective communication and fused collective-matmul operation adapters over eJKernel."""

from __future__ import annotations

from ejkernel.modules.operations import (  # pyright: ignore[reportMissingTypeStubs]
    all_gather as ejkernel_all_gather,  # noqa: F401
)
from ejkernel.modules.operations import (
    all_gather_matmul as ejkernel_all_gather_matmul,  # noqa: F401
)
from ejkernel.modules.operations import (
    all_reduce as ejkernel_all_reduce,  # noqa: F401
)
from ejkernel.modules.operations import (
    reduce_scatter as ejkernel_reduce_scatter,  # noqa: F401
)
from ejkernel.modules.operations import (
    reduce_scatter_matmul as ejkernel_reduce_scatter_matmul,  # noqa: F401
)

from ._common import make_ejkernel_op

__all__ = (
    "AllGatherMatmulOp",
    "AllGatherOp",
    "AllReduceOp",
    "ReduceScatterMatmulOp",
    "ReduceScatterOp",
)

AllReduceOp = make_ejkernel_op("AllReduceOp", "all_reduce", "ejkernel_all_reduce", module=__name__, pass_mesh_specs=True)
ReduceScatterOp = make_ejkernel_op(
    "ReduceScatterOp", "reduce_scatter", "ejkernel_reduce_scatter", module=__name__, pass_mesh_specs=True
)
AllGatherOp = make_ejkernel_op("AllGatherOp", "all_gather", "ejkernel_all_gather", module=__name__, pass_mesh_specs=True)
AllGatherMatmulOp = make_ejkernel_op(
    "AllGatherMatmulOp", "all_gather_matmul", "ejkernel_all_gather_matmul", module=__name__, pass_mesh_specs=True
)
ReduceScatterMatmulOp = make_ejkernel_op(
    "ReduceScatterMatmulOp",
    "reduce_scatter_matmul",
    "ejkernel_reduce_scatter_matmul",
    module=__name__,
    pass_mesh_specs=True,
)
