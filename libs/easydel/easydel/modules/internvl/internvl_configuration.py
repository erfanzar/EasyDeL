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
from easydel.modules._base.configs import CompositeVLMConfig, VisionEncoderConfig

from ..auto import AutoEasyDeLConfig


@register_config("internvl_vision")
class InternVLVisionConfig(VisionEncoderConfig):
    """Configuration for the InternVL vision encoder."""

    model_type = "internvl_vision"
    base_config_key = "vision_config"
    _default_values = VisionEncoderConfig.schema(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        attention_bias=False,
        use_qk_norm=False,
        intermediate_size=4096,
        hidden_dropout_prob=0.0,
        projection_dropout=0.0,
        norm_type="layer_norm",
        image_size=(448, 448),
        patch_size=(14, 14),
        use_mask_token=False,
        use_absolute_position_embeddings=True,
        layer_scale_init_value=0.1,
        use_mean_pooling=True,
    )

    def _finalize_config(self) -> None:
        if self.norm_type not in ("layer_norm", "rms_norm"):
            raise ValueError(f"norm_type should be one of 'layer_norm', 'rms_norm'. Got: {self.norm_type}")
        self.image_size = (
            tuple(self.image_size) if isinstance(self.image_size, (list, tuple)) else (self.image_size, self.image_size)
        )
        self.patch_size = (
            tuple(self.patch_size) if isinstance(self.patch_size, (list, tuple)) else (self.patch_size, self.patch_size)
        )


@register_config("internvl")
class InternVLConfig(CompositeVLMConfig):
    """Configuration for InternVL multimodal models."""

    model_type = "internvl"
    sub_configs: tp.ClassVar = {"text_config": AutoEasyDeLConfig, "vision_config": AutoEasyDeLConfig}
    _subconfig_fix_parent_kws = False
    _subconfig_auto_resolve = True
    _subconfig_default_model_types: tp.ClassVar = {"vision_config": "internvl_vision", "text_config": "qwen2"}
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_id": 151667,
        "image_seq_length": 256,
        "downsample_ratio": 0.5,
        "projector_hidden_act": "gelu",
        "vision_feature_layer": -1,
        "vision_feature_select_strategy": "default",
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        strategy = params["vision_feature_select_strategy"]
        if strategy not in ("default", "full"):
            raise ValueError(f"vision_feature_select_strategy should be one of 'default', 'full'.Got: {strategy}")
        vfl = params["vision_feature_layer"]
        if isinstance(vfl, list) and not vfl:
            raise ValueError("`vision_feature_layer` must select at least one vision layer.")
        super()._prepare_init(params, kwargs)
        kwargs.setdefault("tie_word_embeddings", True)


__all__ = ["InternVLConfig", "InternVLVisionConfig"]
