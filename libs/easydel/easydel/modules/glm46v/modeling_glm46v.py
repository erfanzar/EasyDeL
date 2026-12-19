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

"""Spectrax implementation of GLM-4.6V vision-language model (reusing GLM-4V)."""

from easydel.infra.factory import TaskType, register_module
from easydel.modules.glm4v.modeling_glm4v import Glm4vForConditionalGeneration, Glm4vModel

from .glm46v_configuration import Glm46VConfig


@register_module(TaskType.VISION_LM, config=Glm46VConfig, model_type="glm46v")
class Glm46VModel(Glm4vModel):
    """GLM-4.6V multimodal backbone reusing :class:`Glm4vModel`."""


@register_module(TaskType.IMAGE_TEXT_TO_TEXT, config=Glm46VConfig, model_type="glm46v")
class Glm46VForConditionalGeneration(Glm4vForConditionalGeneration):
    """GLM-4.6V conditional-generation VLM reusing :class:`Glm4vForConditionalGeneration`."""

    _task_type = TaskType.IMAGE_TEXT_TO_TEXT
    _model_type = "glm46v"
    _config_class = Glm46VConfig
    _base_model_class = Glm46VModel


__all__ = [
    "Glm46VConfig",
    "Glm46VForConditionalGeneration",
    "Glm46VModel",
]
