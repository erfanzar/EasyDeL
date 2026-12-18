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

"""Configuration class for the FalconMamba state-space model."""

import math
import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


@register_config("falcon_mamba")
class FalconMambaConfig(SchemaConfig):
    """Configuration for FalconMamba models with RMS-normalized SSM mixers."""

    model_type: str = "falcon_mamba"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "vocab_size": 50280,
        "hidden_size": 768,
        "state_size": 16,
        "num_hidden_layers": 32,
        "layer_norm_epsilon": 1e-5,
        "pad_token_id": 0,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "expand": 2,
        "conv_kernel": 4,
        "use_bias": False,
        "use_conv_bias": True,
        "hidden_act": "silu",
        "initializer_range": 0.1,
        "residual_in_fp32": True,
        "time_step_rank": "auto",
        "time_step_scale": 1.0,
        "time_step_min": 0.001,
        "time_step_max": 0.1,
        "time_step_init_scheme": "random",
        "time_step_floor": 1e-4,
        "rescale_prenorm_residual": False,
        "use_cache": True,
        "use_falcon_mambapy": False,
        "use_associative_scan": True,
        "mixer_rms_eps": 1e-6,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
    }
    _direct_assign_keys: tp.ClassVar[frozenset[str]] = frozenset({"pad_token_id", "bos_token_id", "eos_token_id"})

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        self._incoming_intermediate_size = kwargs.pop("intermediate_size", None)

    def _finalize_config(self) -> None:
        if self.time_step_rank == "auto":
            self.time_step_rank = math.ceil(self.hidden_size / 16)
        self.use_mambapy = self.use_falcon_mambapy
        inc = self._incoming_intermediate_size
        del self._incoming_intermediate_size
        self.intermediate_size = int(self.expand * self.hidden_size) if inc is None else inc

    @property
    def layer_types(self) -> list[str]:
        """Per-layer types (all ``linear_attention``)."""
        return ["linear_attention"] * self.num_hidden_layers

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """FalconMamba uses pure SSM layers."""
        return False

    def get_mask_details(self):
        """Return loop mask details if looped, otherwise ``None``."""
        return self._apply_loop_mask_details(None)
