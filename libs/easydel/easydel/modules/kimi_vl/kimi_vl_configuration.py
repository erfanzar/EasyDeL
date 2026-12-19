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

from __future__ import annotations

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig, VisionEncoderConfig

from ..deepseek_v3.deepseek_configuration import DeepseekV3Config


@register_config("moonvit")
class MoonViTConfig(VisionEncoderConfig):
    """Configuration for the MoonViT vision encoder used in Kimi-VL."""

    model_type = "moonvit"
    base_config_key = "vision_config"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _only=("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size"),
        patch_size=14,
        init_pos_emb_height=64,
        init_pos_emb_width=64,
        num_attention_heads=16,
        num_hidden_layers=27,
        hidden_size=1152,
        intermediate_size=4304,
        merge_kernel_size=(2, 2),
    )

    def _finalize_config(self) -> None:
        self.merge_kernel_size = tuple(self.merge_kernel_size)


@register_config("kimi_vl")
class KimiVLConfig(CompositeVLMConfig):
    """Configuration for Kimi-VL multimodal models."""

    model_type = "kimi_vl"
    sub_configs: tp.ClassVar = {"vision_config": MoonViTConfig, "text_config": DeepseekV3Config}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "ignore_index": -100,
        "media_placeholder_token_id": 163605,
        "pad_token_id": 0,
        "tie_word_embeddings": False,
    }

    def _finalize_config(self) -> None:
        self.vocab_size = getattr(self.text_config, "vocab_size", None)


__all__ = ["KimiVLConfig", "MoonViTConfig"]
