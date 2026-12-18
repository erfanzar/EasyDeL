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

"""Configuration class for the Mistral decoder-only language model."""

import typing as tp

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("mistral")
class MistralConfig(TextDecoderConfig):
    """Configuration for Mistral decoder models with GQA and optional sliding-window attention."""

    model_type: str = "mistral"
    _empty_mask_details_when_unset = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("mlp_bias",),
        intermediate_size=14336,
        num_key_value_heads=8,
        max_position_embeddings=4096 * 32,
        sliding_window=4096,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        number_rep_kv=1,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_head_dim()
        if self.num_key_value_heads is None:
            if self.number_rep_kv < 1 or self.num_attention_heads % self.number_rep_kv:
                raise ValueError("number_rep_kv must be a positive divisor of num_attention_heads.")
            self.num_key_value_heads = self.num_attention_heads // self.number_rep_kv
        self._resolve_layer_types(pattern="sliding")
