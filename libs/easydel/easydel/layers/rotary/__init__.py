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

"""Rotary Position Embeddings (RoPE) and ALiBi helpers for EasyDeL."""

from ._alibi import AlibiStyle, build_alibi_bias, compute_alibi_slopes
from ._compute_fns import (
    apply_basic_rope,
    apply_phi3_rope,
    compute_basic_frequencies,
    compute_basic_inv_frequencies,
    compute_deepseek_frequencies,
    compute_dynamic_frequencies,
    compute_labeled_inv_frequencies,
    compute_linear_frequencies,
    compute_llama3_frequencies,
    compute_llama3_inv_frequencies,
    compute_phi3_frequencies,
    compute_yarn_frequencies,
    compute_yarn_inv_frequencies,
    labeled_rope_cos_sin,
)
from ._configs import RopeConfig
from ._modules import (
    AVAILABLE_ROPE_TYPES,
    ROPE_STRATEGIES,
    DeepseekScalingRotaryEmbedding,
    DynamicNTKScalingRotaryEmbedding,
    LinearScalingRotaryEmbedding,
    Llama3RotaryEmbedding,
    MultiModalRotaryEmbedding,
    Phi3LongRoPEScaledRotaryEmbedding,
    RopeStrategy,
    RotaryEmbedding,
    YaRNScalingRotaryEmbedding,
    register_rope_strategy,
)
from ._rotary import get_frequencies, get_inv_frequencies, get_rope, partial_rope_frequencies
from ._utils import (
    apply_mla_rope,
    apply_rope_interleaved,
    apply_rope_interleaved_partial,
    apply_rope_split_half,
    cos_sin_from_inv_frequencies,
    gather_mla_cos_sin,
    rope_scaling_from_rope_parameters,
    rotate_half,
    yarn_get_mscale,
)
from ._vision import (
    AxialVisionRotaryEmbedding,
    vision_grid_pos_embed_interpolate,
    vision_grid_pos_embed_interpolation_indices_and_weights,
    vision_grid_position_ids,
    vision_grid_rotary_embeddings,
)

__all__ = (
    "AVAILABLE_ROPE_TYPES",
    "ROPE_STRATEGIES",
    "AlibiStyle",
    "AxialVisionRotaryEmbedding",
    "DeepseekScalingRotaryEmbedding",
    "DynamicNTKScalingRotaryEmbedding",
    "LinearScalingRotaryEmbedding",
    "Llama3RotaryEmbedding",
    "MultiModalRotaryEmbedding",
    "Phi3LongRoPEScaledRotaryEmbedding",
    "RopeConfig",
    "RopeStrategy",
    "RotaryEmbedding",
    "YaRNScalingRotaryEmbedding",
    "apply_basic_rope",
    "apply_mla_rope",
    "apply_phi3_rope",
    "apply_rope_interleaved",
    "apply_rope_interleaved_partial",
    "apply_rope_split_half",
    "build_alibi_bias",
    "compute_alibi_slopes",
    "compute_basic_frequencies",
    "compute_basic_inv_frequencies",
    "compute_deepseek_frequencies",
    "compute_dynamic_frequencies",
    "compute_labeled_inv_frequencies",
    "compute_linear_frequencies",
    "compute_llama3_frequencies",
    "compute_llama3_inv_frequencies",
    "compute_phi3_frequencies",
    "compute_yarn_frequencies",
    "compute_yarn_inv_frequencies",
    "cos_sin_from_inv_frequencies",
    "gather_mla_cos_sin",
    "get_frequencies",
    "get_inv_frequencies",
    "get_rope",
    "labeled_rope_cos_sin",
    "partial_rope_frequencies",
    "register_rope_strategy",
    "rope_scaling_from_rope_parameters",
    "rotate_half",
    "vision_grid_pos_embed_interpolate",
    "vision_grid_pos_embed_interpolation_indices_and_weights",
    "vision_grid_position_ids",
    "vision_grid_rotary_embeddings",
    "yarn_get_mscale",
)
