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

"""Configuration class for the Mamba2 structured state-space duality model."""

import math
import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


@register_config("mamba2")
class Mamba2Config(SchemaConfig):
    """Configuration for Mamba2 SSD models."""

    model_type: str = "mamba2"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "num_heads": 128,
        "head_dim": 64,
        "vocab_size": 32768,
        "hidden_size": 4096,
        "state_size": 128,
        "num_hidden_layers": 64,
        "layer_norm_epsilon": 1e-5,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "expand": 2,
        "conv_kernel": 4,
        "n_groups": 8,
        "use_bias": False,
        "use_conv_bias": True,
        "hidden_act": "silu",
        "initializer_range": 0.1,
        "residual_in_fp32": True,
        "time_step_rank": "auto",
        "time_step_min": 0.001,
        "time_step_max": 0.1,
        "time_step_floor": 1e-4,
        "time_step_limit": None,
        "rescale_prenorm_residual": False,
        "use_cache": True,
        "norm_before_gate": True,
        "rms_norm": True,
        "chunk_size": 256,
        "tie_word_embeddings": False,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
    }
    _direct_assign_keys: tp.ClassVar[frozenset[str]] = frozenset({"pad_token_id", "bos_token_id", "eos_token_id"})

    def _finalize_config(self) -> None:
        if self.time_step_rank == "auto":
            self.time_step_rank = math.ceil(self.hidden_size / 16)
        limit = (0.0, float("inf")) if self.time_step_limit is None else self.time_step_limit
        self.time_step_limit = tuple(float(v) for v in limit)
        self.intermediate_size = int(self.expand * self.hidden_size)

    @property
    def layer_types(self) -> list[str]:
        """Per-layer types (all ``linear_attention``)."""
        return ["linear_attention"] * self.num_hidden_layers

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Mamba2 uses pure SSM layers."""
        return False
