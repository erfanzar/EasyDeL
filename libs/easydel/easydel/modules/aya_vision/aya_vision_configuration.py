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

import typing as tp

from easydel.infra.factory import register_config, registry
from easydel.modules._base.configs import CompositeVLMConfig

from ..auto import AutoEasyDeLConfig


@register_config("aya_vision")
class AyaVisionConfig(CompositeVLMConfig):
    """Configuration for Cohere Aya Vision multimodal models."""

    model_type = "aya_vision"
    attribute_map: tp.ClassVar = {"image_token_id": "image_token_index"}
    sub_configs: tp.ClassVar = {"text_config": AutoEasyDeLConfig, "vision_config": AutoEasyDeLConfig}
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "vision_feature_select_strategy": "full",
        "vision_feature_layer": -1,
        "downsample_factor": 2,
        "adapter_layer_norm_eps": 1e-6,
        "image_token_index": 255036,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        strategy = params["vision_feature_select_strategy"]
        if strategy not in ("default", "full"):
            raise ValueError(f"vision_feature_select_strategy should be one of 'default', 'full'.Got: {strategy}")

        vision_config = params["vision_config"]
        if isinstance(vision_config, dict):
            vision_config = dict(vision_config)
            vision_config.setdefault("model_type", "clip_vision_model")
            vision_config = registry.get_config(vision_config["model_type"])(**vision_config)
        elif vision_config is None:
            from ..siglip import SiglipVisionConfig

            vision_config = SiglipVisionConfig(
                hidden_size=1152,
                intermediate_size=4304,
                patch_size=14,
                image_size=384,
                num_hidden_layers=26,
                num_attention_heads=16,
                vision_use_head=False,
            )
        if vision_config.num_attention_heads <= 0 or vision_config.hidden_size % vision_config.num_attention_heads:
            raise ValueError("vision_config.hidden_size must be divisible by a positive num_attention_heads")
        params["vision_config"] = vision_config

        text_config = params["text_config"]
        if isinstance(text_config, dict):
            text_config = dict(text_config)
            text_config.setdefault("model_type", "llama")
            text_config = registry.get_config(text_config["model_type"])(**text_config)
        elif text_config is None:
            from ..cohere2 import Cohere2Config

            text_config = Cohere2Config()
        params["text_config"] = text_config


__all__ = ["AyaVisionConfig"]
