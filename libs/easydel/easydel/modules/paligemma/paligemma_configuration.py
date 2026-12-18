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

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig

from ..auto import AutoEasyDeLConfig


@register_config("paligemma")
class PaliGemmaConfig(CompositeVLMConfig):
    """Configuration for PaliGemma vision-language models."""

    model_type = "paligemma"
    attribute_map: tp.ClassVar = {"image_token_id": "image_token_index"}
    sub_configs: tp.ClassVar = {"text_config": AutoEasyDeLConfig, "vision_config": AutoEasyDeLConfig}
    _subconfig_fix_parent_kws = False
    _subconfig_auto_resolve = True
    _subconfig_default_model_types: tp.ClassVar = {"vision_config": "siglip_vision_model", "text_config": "gemma"}
    _default_subconfig_kwargs: tp.ClassVar = {
        "vision_config": {
            "intermediate_size": 4096,
            "hidden_size": 1152,
            "patch_size": 14,
            "image_size": 224,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "vocab_size": 257152,
            "vision_use_head": False,
        }
    }
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_index": 256000,
        "vocab_size": 257152,
        "projection_dim": 2048,
        "hidden_size": 2048,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        params["vision_config"] = self._hydrate_sub_config("vision_config", params["vision_config"], kwargs)
        params["text_config"] = self._hydrate_sub_config(
            "text_config",
            params["text_config"],
            kwargs,
            default_kwargs={
                "hidden_size": 2048,
                "num_hidden_layers": 18,
                "intermediate_size": 16384,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "vocab_size": params["vocab_size"],
            },
        )

    def _finalize_config(self) -> None:
        self.vision_config.projection_dim = self.projection_dim
        self.text_config.num_image_tokens = (self.vision_config.image_size // self.vision_config.patch_size) ** 2


__all__ = ["PaliGemmaConfig"]
