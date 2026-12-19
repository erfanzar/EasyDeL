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

"""Fused projection layouts, builders, splitters, canonical TP transforms, and reform rules."""

from __future__ import annotations

from ._builders import (
    build_fused_gate_up_projection,
    build_fused_qkv_projection,
    split_fused_gate_up_projection,
    split_fused_qkv_projection,
)
from ._canonical import (
    canonicalize_fused_optimizer_state,
    canonicalize_fused_state,
    fused_layout_param_specs,
    read_fused_checkpoint_tp,
    retp_fused_optimizer_state,
    retp_fused_state,
    runtimeize_fused_optimizer_state,
    runtimeize_fused_state,
    stamp_fused_tp_config,
    strip_fused_tp_config,
    write_fused_layout_marker,
)
from ._dense import FusedColumnLayout, FusedSegment, dense_gate_up_layout, dense_qkv_layout
from ._moe import FusedExpertLayout
from ._reform import (
    gate_up_fusion_reform_param,
    hf_per_expert_swiglu_reform_param,
    interleaved_fusion_reform_param,
    mixtral_moe_reform_param,
    moe_down_projection_reform_param,
    moe_fused_gate_up_reform_param,
    moe_gate_up_fusion_reform_param,
    moe_per_expert_down_reform_param,
    pretransposed_weight_reform_param,
    qkv_fusion_reform_param,
)
from ._runtime import (
    interleave_segments_last_axis,
    keep_interleaved_segments_last_axis,
    normalize_segment_sizes,
    split_contiguous_segments_last_axis,
    split_interleaved_pair_last_axis,
    split_interleaved_segments_last_axis,
    tensor_parallel_axis,
    tensor_parallel_size,
    with_tp_last_axis_sharding,
)
from ._torch_packing import (
    torch_deinterleave_axis_segments_for_tp,
    torch_deinterleave_segments_for_tp,
    torch_interleave_axis_segments_for_tp,
    torch_interleave_segments_for_tp,
)
from ._types import ReformParam, ReformRule

__all__ = [
    "FusedColumnLayout",
    "FusedExpertLayout",
    "FusedSegment",
    "ReformParam",
    "ReformRule",
    "build_fused_gate_up_projection",
    "build_fused_qkv_projection",
    "canonicalize_fused_optimizer_state",
    "canonicalize_fused_state",
    "dense_gate_up_layout",
    "dense_qkv_layout",
    "gate_up_fusion_reform_param",
    "hf_per_expert_swiglu_reform_param",
    "interleave_segments_last_axis",
    "interleaved_fusion_reform_param",
    "keep_interleaved_segments_last_axis",
    "mixtral_moe_reform_param",
    "moe_down_projection_reform_param",
    "moe_fused_gate_up_reform_param",
    "moe_gate_up_fusion_reform_param",
    "moe_per_expert_down_reform_param",
    "normalize_segment_sizes",
    "pretransposed_weight_reform_param",
    "qkv_fusion_reform_param",
    "read_fused_checkpoint_tp",
    "retp_fused_optimizer_state",
    "retp_fused_state",
    "runtimeize_fused_optimizer_state",
    "runtimeize_fused_state",
    "split_contiguous_segments_last_axis",
    "split_fused_gate_up_projection",
    "split_fused_qkv_projection",
    "split_interleaved_pair_last_axis",
    "split_interleaved_segments_last_axis",
    "stamp_fused_tp_config",
    "strip_fused_tp_config",
    "tensor_parallel_axis",
    "tensor_parallel_size",
    "torch_deinterleave_axis_segments_for_tp",
    "torch_deinterleave_segments_for_tp",
    "torch_interleave_axis_segments_for_tp",
    "torch_interleave_segments_for_tp",
    "with_tp_last_axis_sharding",
    "write_fused_layout_marker",
]
