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
from easydel.layers.rotary._scaling import rope_scaling_from_rope_parameters as rope_scaling_from_rope_parameters
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig

GLM4V_DEFAULT_ROPE_SCALING: dict[str, tp.Any] = {"rope_type": "default", "mrope_section": [8, 12, 12]}


@register_config("glm4v_vision")
class Glm4vVisionConfig(VisionEncoderConfig):
    """Configuration for the GLM-4V vision encoder."""

    model_type = "glm4v_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("num_hidden_layers", "num_attention_heads", "num_channels", "layer_norm_eps"),
        depth=24,
        hidden_size=1536,
        hidden_act="silu",
        attention_bias=False,
        num_heads=12,
        in_channels=3,
        image_size=336,
        patch_size=14,
        rms_norm_eps=1e-5,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=4096,
        intermediate_size=13696,
    )

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads


@register_config("glm4v_text")
class Glm4vTextConfig(TextDecoderConfig):
    """Configuration for the GLM-4V text decoder."""

    model_type = "glm4v_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window", "layer_types", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151552,
        intermediate_size=13696,
        num_hidden_layers=40,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-5,
        attention_bias=True,
        partial_rotary_factor=0.5,
        rope_theta=None,
        rope_parameters=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        rope_parameters = params.pop("rope_parameters")
        rope_theta = params["rope_theta"]
        if rope_theta is None and rope_parameters is not None:
            rope_theta = rope_parameters.get("rope_theta", 10000.0)
        params["rope_theta"] = 10000.0 if rope_theta is None else float(rope_theta)
        params["rope_scaling"] = rope_scaling_from_rope_parameters(
            rope_parameters, params["rope_scaling"], default=GLM4V_DEFAULT_ROPE_SCALING
        )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()
        self._external_rope_config_kwargs = {"repetition_style": True}


@register_config("glm4v")
class Glm4vConfig(CompositeVLMConfig):
    """Configuration for GLM-4V multimodal models."""

    model_type = "glm4v"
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
        "video_start_token_id": 151341,
        "video_end_token_id": 151342,
        "tie_word_embeddings": False,
    }


__all__ = ["GLM4V_DEFAULT_ROPE_SCALING", "Glm4vConfig", "Glm4vTextConfig", "Glm4vVisionConfig"]
