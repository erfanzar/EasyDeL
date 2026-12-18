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

"""Configuration class for the RWKV recurrent language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import SchemaConfig


@register_config("rwkv")
class RwkvConfig(SchemaConfig):
    """Configuration for RWKV linear-time recurrent models."""

    model_type: str = "rwkv"
    attribute_map: tp.ClassVar = {"max_position_embeddings": "context_length"}
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "vocab_size": 50277,
        "context_length": 1024,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "attention_hidden_size": None,
        "intermediate_size": None,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "rescale_every": 6,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bits": None,
        "gradient_checkpointing": EasyDeLGradientCheckPointers.NONE,
    }

    def _finalize_config(self) -> None:
        if self.attention_hidden_size is None:
            self.attention_hidden_size = self.hidden_size
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """RWKV uses pure recurrence in every layer."""
        return False
