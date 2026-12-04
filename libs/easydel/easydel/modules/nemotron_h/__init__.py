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

"""Nemotron-H: Hybrid Mamba-2, NoPE GQA Attention, and LatentMoE Architecture.

Implements NVIDIA's Nemotron-H model family for EasyDeL, including:

- **NVIDIA-Nemotron-3-Nano-30B-A3B**: Interleaved Mamba-2 (``M``), NoPE GQA
  Attention (``*``), and non-gated squared-ReLU MoE (``E``) blocks.
- **NVIDIA-Nemotron-3-Super-120B-A12B**: Adds LatentMoE bottleneck projections
  (``fc1_latent_proj`` / ``fc2_latent_proj`` over ``moe_latent_size``) and MTP
  checkpoint metadata/filtering.
- **NVIDIA-Nemotron-3.5-Lightning-30B-A3B** and **Nemotron-3.5 VL text backbones**:
  Explicit ``layers_block_type`` schedules, both ``backbone.*`` and ``model.*``
  checkpoint prefixes, and both per-expert and 3D stacked expert formats.

Available Classes:
    - :class:`NemotronHConfig`: Configuration class registered under ``"nemotron_h"``.
    - :class:`NemotronHModel`: Decoder trunk registered under ``TaskType.BASE_MODULE``.
    - :class:`NemotronHForCausalLM`: Causal LM registered under ``TaskType.CAUSAL_LM``.
"""

from .modeling_nemotron_h import NemotronHForCausalLM, NemotronHModel
from .nemotron_h_configuration import NemotronHConfig

__all__ = (
    "NemotronHConfig",
    "NemotronHForCausalLM",
    "NemotronHModel",
)
