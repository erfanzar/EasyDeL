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

"""Configuration classes for the SigLIP dual-encoder vision-language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig


@register_config("siglip_text_model")
class SiglipTextConfig(TextDecoderConfig):
    """Configuration for the SigLIP text encoder."""

    model_type = "siglip_text_model"
    base_config_key = "text_config"
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _only=(
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "max_position_embeddings",
            "hidden_act",
            "attention_dropout",
            "pad_token_id",
            "bos_token_id",
            "eos_token_id",
        ),
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        max_position_embeddings=64,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        pad_token_id=1,
        bos_token_id=49406,
        eos_token_id=49407,
        projection_size=None,
    )

    def _finalize_config(self) -> None:
        if self.projection_size is None:
            self.projection_size = self.hidden_size


@register_config("siglip_vision_model")
class SiglipVisionConfig(VisionEncoderConfig):
    """Configuration for the SigLIP vision encoder."""

    model_type = "siglip_vision_model"
    base_config_key = "vision_config"
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = VisionEncoderConfig.schema(
        _exclude=("initializer_range",),
        hidden_act="gelu_pytorch_tanh",
    )


@register_config("siglip")
class SiglipConfig(CompositeVLMConfig):
    """Composite configuration combining :class:`SiglipTextConfig` and :class:`SiglipVisionConfig`."""

    model_type = "siglip"
    sub_configs: tp.ClassVar = {"text_config": SiglipTextConfig, "vision_config": SiglipVisionConfig}
    _call_super_first = True
    _subconfig_fix_parent_kws = False
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "text_config": None,
        "vision_config": None,
    }

    def _finalize_config(self) -> None:
        self.text_config.read_basics_from_config(self)
        self.vision_config.read_basics_from_config(self)
        self.initializer_factor = 1.0


__all__ = ["SiglipConfig", "SiglipTextConfig", "SiglipVisionConfig"]
