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

from easydel.infra.base_module import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig


@register_config("mistral3")
class Mistral3Config(CompositeVLMConfig):
    """Configuration for Mistral 3 vision-language models."""

    model_type = "mistral3"
    attribute_map: tp.ClassVar = {"image_token_id": "image_token_index"}
    sub_configs: tp.ClassVar = {"text_config": EasyDeLBaseConfig, "vision_config": EasyDeLBaseConfig}
    is_composition = True
    _call_super_first = True
    _subconfig_fix_parent_kws = False
    _subconfig_auto_resolve = True
    _subconfig_default_model_types: tp.ClassVar = {"vision_config": "pixtral", "text_config": "mistral"}
    _default_subconfig_kwargs: tp.ClassVar = {
        "vision_config": {
            "intermediate_size": 4096,
            "hidden_size": 1024,
            "patch_size": 14,
            "image_size": 1540,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vocab_size": 32000,
            "head_dim": 64,
            "hidden_act": "gelu",
        },
        "text_config": {
            "attention_dropout": 0.0,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 5120,
            "initializer_range": 0.02,
            "intermediate_size": 32768,
            "max_position_embeddings": 131072,
            "model_type": "mistral",
            "num_attention_heads": 32,
            "num_hidden_layers": 40,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-05,
            "rope_theta": 1000000000.0,
            "sliding_window": None,
            "use_cache": True,
            "vocab_size": 131072,
        },
    }
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_index": 10,
        "projector_hidden_act": "gelu",
        "vision_feature_layer": -1,
        "multimodal_projector_bias": False,
        "spatial_merge_size": 2,
        "layer_types": None,
    }

    def _finalize_config(self) -> None:
        if self.layer_types is None and hasattr(self.text_config, "num_hidden_layers"):
            self.layer_types = ["full_attention"] * self.text_config.num_hidden_layers


__all__ = ["Mistral3Config"]
