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

"""Configuration class for the GLM-4 decoder-only language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import TextDecoderConfig


@register_config("glm4")
class Glm4Config(TextDecoderConfig):
    """Configuration for the GLM-4 architecture with partial RoPE and post-norm layers."""

    model_type = "glm4"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("rope_scaling", "mlp_bias", "sliding_window"),
        vocab_size=151552,
        intermediate_size=13696,
        num_hidden_layers=40,
        num_key_value_heads=2,
        partial_rotary_factor=0.5,
        head_dim=128,
        max_position_embeddings=131072,
        rms_norm_eps=0.00000015625,
        pad_token_id=151329,
        eos_token_id=None,
        bos_token_id=None,
        attention_bias=True,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        if params["eos_token_id"] is None:
            params["eos_token_id"] = [151329, 151336, 151338]

    def _finalize_config(self) -> None:
        self._resolve_layer_types(pattern="full")


__all__ = ["Glm4Config"]
