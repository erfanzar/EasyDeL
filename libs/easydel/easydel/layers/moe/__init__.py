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

"""EasyDeL Mixture-of-Experts (MoE) layers, routers, expert banks, and dispatch utilities."""

from ._communication_utils import (
    MoeFusedHooks,
    MoeLoadBalancingStrategy,
    MoEMethods,
    MoeMetrics,
    MoeRoutingStrategy,
    get_moe_partition_spec,
)
from ._expert_stats import (
    ExpertLoadRecord,
    ExpertLoadRecorder,
    active_expert_load_recorder,
    balancedness,
    optimal_shard_loads,
    record_expert_load,
    shard_active_experts,
    shard_loads,
)
from ._experts import GatedMoEExperts, UngatedMoEExperts
from ._layout_planner import MoeLayoutEstimate, auto_moe_chunk_size, estimate_moe_layout, validate_moe_layout
from ._moe_module import BaseMoeModule
from ._routing import (
    TopKRouter,
    fp32_router_logits,
    make_group_topk_select_hook,
    make_sigmoid_bias_select_hook,
    moe_group_topk_select,
    normalize_selected_weights,
    normalize_topk_weights,
)

__all__ = (
    "BaseMoeModule",
    "ExpertLoadRecord",
    "ExpertLoadRecorder",
    "GatedMoEExperts",
    "MoEMethods",
    "MoeFusedHooks",
    "MoeLayoutEstimate",
    "MoeLoadBalancingStrategy",
    "MoeMetrics",
    "MoeRoutingStrategy",
    "TopKRouter",
    "UngatedMoEExperts",
    "active_expert_load_recorder",
    "auto_moe_chunk_size",
    "balancedness",
    "estimate_moe_layout",
    "fp32_router_logits",
    "get_moe_partition_spec",
    "make_group_topk_select_hook",
    "make_sigmoid_bias_select_hook",
    "moe_group_topk_select",
    "normalize_selected_weights",
    "normalize_topk_weights",
    "optimal_shard_loads",
    "record_expert_load",
    "shard_active_experts",
    "shard_loads",
    "validate_moe_layout",
)
