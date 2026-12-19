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
from collections.abc import Mapping

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig


def _normalize_rope_dict(
    rope_parameters: Mapping[str, tp.Any] | None,
    rope_scaling: Mapping[str, tp.Any] | None,
    *,
    default_theta: float,
    rope_theta: float | None,
) -> tuple[float, dict[str, tp.Any]]:
    source = rope_scaling if rope_scaling is not None else rope_parameters
    rope_dict = dict(source) if source is not None else None
    if rope_dict is not None:
        if "type" in rope_dict and "rope_type" not in rope_dict:
            rope_dict["rope_type"] = rope_dict["type"]
        rope_dict.setdefault("rope_type", "default")
    if rope_theta is None:
        rope_theta = float(rope_dict.get("rope_theta", default_theta)) if rope_dict else default_theta
    if rope_dict is None:
        rope_dict = {"rope_type": "default"}
    rope_dict.setdefault("rope_theta", rope_theta)
    return rope_theta, rope_dict


@register_config("muse_glimmer_vision")
class MuseGlimmerVisionConfig(VisionEncoderConfig):
    """Configuration for the Muse Glimmer vision encoder."""

    model_type = "muse_glimmer_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    _default_values = VisionEncoderConfig.schema(
        _exclude=("num_channels", "image_size", "attention_dropout"),
        patch_size=14,
        pos_emb_height=32,
        pos_emb_width=32,
        num_attention_heads=16,
        num_hidden_layers=50,
        hidden_size=1536,
        intermediate_size=8960,
        in_channels=3,
        rope_theta=None,
        rope_parameters=None,
        rope_scaling=None,
        max_position_embeddings=None,
        patch_temporal=2,
        merge_size=2,
        layer_norm_eps=1e-5,
        layer_types=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        rope_parameters = params.pop("rope_parameters")
        theta, rope_dict = _normalize_rope_dict(
            rope_parameters, params["rope_scaling"], default_theta=10000.0, rope_theta=params["rope_theta"]
        )
        params["rope_theta"] = theta
        params["rope_scaling"] = rope_dict
        if params["max_position_embeddings"] is None:
            params["max_position_embeddings"] = params["pos_emb_height"] * params["pos_emb_width"]

        n = params["num_hidden_layers"]
        layer_types = params.pop("layer_types")
        if layer_types is None:
            layer_types = ["full_attention" if (i + 1) % 4 == 0 or i == n - 1 else "window_attention" for i in range(n)]
        self._pending_layer_types = layer_types

    def _finalize_config(self) -> None:
        self.num_heads = self.num_attention_heads
        self.num_key_value_heads = self.num_attention_heads
        self.embed_dim = self.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads

    def _post_super_init(self) -> None:
        self.layer_types = self._pending_layer_types
        del self._pending_layer_types
        self.validate_layer_type()

    def validate_layer_type(self) -> None:
        """Validate vision ``layer_types`` entries against ``('full_attention', 'window_attention')``."""
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None:
            return
        allowed = ("full_attention", "window_attention")
        if not all(lt in allowed for lt in layer_types):
            raise ValueError(f"The `layer_types` entries must be in {allowed} but got {layer_types}")
        if self.num_hidden_layers != len(layer_types):
            raise ValueError(
                f"`num_hidden_layers` ({self.num_hidden_layers}) must be equal to the number of "
                f"`layer_types` ({len(layer_types)})"
            )

    def validate(self) -> None:
        for validator in type(self).__class_validators__:
            getattr(self, validator.__name__)()

    @property
    def window_size(self) -> int:
        return self.pos_emb_height * self.patch_size

    @property
    def spatial_merge_size(self) -> int:
        return self.merge_size

    @property
    def temporal_patch_size(self) -> int:
        return self.patch_temporal

    @property
    def out_hidden_size(self) -> int:
        return self.hidden_size * self.merge_size**2


@register_config("muse_glimmer_text")
class MuseGlimmerTextConfig(TextDecoderConfig):
    """Configuration for the Muse Glimmer text decoder."""

    model_type = "muse_glimmer_text"
    base_config_key = "text_config"
    _empty_mask_details_when_unset = True
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values = TextDecoderConfig.schema(
        _exclude=("hidden_act", "mlp_bias"),
        vocab_size=202_048,
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=52,
        num_key_value_heads=2,
        head_dim=128,
        hidden_activation="silu",
        max_position_embeddings=131_072,
        rms_norm_eps=1e-5,
        rope_theta=None,
        rope_parameters=None,
        sliding_window=2048,
        final_logit_softcapping=20.0,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        post_norm_eps=1e-8,
        layer_rope_theta=None,
        bos_token_id=200_000,
        eos_token_id=200_001,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        rope_parameters = params.pop("rope_parameters")
        theta, rope_dict = _normalize_rope_dict(
            rope_parameters, params["rope_scaling"], default_theta=500_000.0, rope_theta=params["rope_theta"]
        )
        params["rope_theta"] = theta
        params["rope_scaling"] = rope_dict

    def _finalize_config(self) -> None:
        self.hidden_act = self.hidden_activation
        n = self.num_hidden_layers
        if self.layer_types is None:
            self.layer_types = ["full_attention" if (n - 1 - i) % 4 == 0 else "sliding_attention" for i in range(n)]
        if self.layer_rope_theta is None:
            self.layer_rope_theta = [0.0 if (n - 1 - i) % 4 == 0 else self.rope_theta for i in range(n)]
        self.layer_rope_theta = [float(theta) for theta in self.layer_rope_theta]


@register_config("muse_glimmer")
class MuseGlimmerConfig(CompositeVLMConfig):
    """Configuration for Muse Glimmer multimodal models."""

    model_type = "muse_glimmer"
    supports_flat_patch_inputs: tp.ClassVar[bool] = True
    sub_configs: tp.ClassVar = {"text_config": MuseGlimmerTextConfig, "vision_config": MuseGlimmerVisionConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 200_092,
        "video_token_id": 200_091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "tie_word_embeddings": False,
    }


__all__ = ["MuseGlimmerConfig", "MuseGlimmerTextConfig", "MuseGlimmerVisionConfig"]
