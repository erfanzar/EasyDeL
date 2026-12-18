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
from easydel.modules.glm4v.glm4v_configuration import Glm4vTextConfig, Glm4vVisionConfig


@register_config("glm46v")
class Glm46VConfig(CompositeVLMConfig):
    """Configuration for GLM-4.6V multimodal models."""

    model_type = "glm46v"
    esurge_flat_patch_inputs = True
    sub_configs: tp.ClassVar = {"vision_config": Glm4vVisionConfig, "text_config": Glm4vTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 151343,
        "video_token_id": 151344,
        "image_start_token_id": 151339,
        "image_end_token_id": 151340,
        "video_start_token_id": 151361,
        "video_end_token_id": 151362,
        "tie_word_embeddings": False,
    }


__all__ = ["Glm46VConfig"]
