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

"""Parallel, quantized, grouped, MoE, and LoRA linear layers for EasyDeL."""

from ._distributed_matmul import tp_sharded_column_linear, tp_sharded_column_matmul
from ._fused_proj import (
    can_fuse_column_linears,
    can_fuse_parallel_linears,
    fused_column_projections_and_split,
    fused_parallel_projections_and_split,
)
from ._grouped import GroupedLinear
from ._init import rescaled_residual_init
from ._linear import ColumnParallelLinear, ParallelLinear, RowParallelLinear
from ._linear_moe import ColumnParallelMoELinear, ParallelMoELinear, RowParallelMoELinear
from ._linear_quantized import (
    W4A4_FUSED_PAIR_MIN_PACKED_BYTES,
    ColumnParallelLinearQuantized,
    ParallelLinearQuantized,
    RowParallelLinearQuantized,
)
from ._lora import eLoRA
from ._shared_input import gather_shared_input, resolve_gather_shared_projection_input

__all__ = (
    "W4A4_FUSED_PAIR_MIN_PACKED_BYTES",
    "ColumnParallelLinear",
    "ColumnParallelLinearQuantized",
    "ColumnParallelMoELinear",
    "GroupedLinear",
    "ParallelLinear",
    "ParallelLinearQuantized",
    "ParallelMoELinear",
    "RowParallelLinear",
    "RowParallelLinearQuantized",
    "RowParallelMoELinear",
    "can_fuse_column_linears",
    "can_fuse_parallel_linears",
    "eLoRA",
    "fused_column_projections_and_split",
    "fused_parallel_projections_and_split",
    "gather_shared_input",
    "rescaled_residual_init",
    "resolve_gather_shared_projection_input",
    "tp_sharded_column_linear",
    "tp_sharded_column_matmul",
)
