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

from easydel.infra.factory import register_config
from easydel.modules._base.configs import VisionEncoderConfig


@register_config("pixtral")
class PixtralVisionConfig(VisionEncoderConfig):
    """Configuration for the Pixtral 2D-RoPE vision encoder."""

    model_type = "pixtral"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("layer_norm_eps",),
        hidden_size=1024,
        intermediate_size=4096,
        num_hidden_layers=24,
        num_attention_heads=16,
        image_size=1024,
        rope_theta=10000.0,
    )

    def _finalize_config(self) -> None:
        self.head_dim = self.hidden_size // self.num_attention_heads


__all__ = ["PixtralVisionConfig"]
