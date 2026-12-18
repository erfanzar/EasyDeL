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
from easydel.infra.utils import AttnMaskDetail
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig


@register_config("qwen2_vl_vision")
class Qwen2VLVisionConfig(VisionEncoderConfig):
    """Configuration for the Qwen2-VL vision encoder."""

    model_type = "qwen2_vl"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=(
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_channels",
            "image_size",
            "layer_norm_eps",
            "attention_dropout",
        ),
        depth=32,
        embed_dim=1280,
        hidden_size=3584,
        hidden_act="quick_gelu",
        mlp_ratio=4,
        num_heads=16,
        in_channels=3,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads


@register_config("qwen2_vl_text")
class Qwen2VLTextConfig(TextDecoderConfig):
    """Configuration for the Qwen2-VL text decoder."""

    model_type = "qwen2_vl_text"
    _legacy_native_defaults: tp.ClassVar[dict[str, tp.Any]] = {"attention_bias": False}
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _call_super_first = True
    _default_values = TextDecoderConfig.schema(
        _exclude=("head_dim", "mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=152064,
        hidden_size=8192,
        intermediate_size=29568,
        num_hidden_layers=80,
        num_attention_heads=64,
        max_position_embeddings=32768,
        rms_norm_eps=1e-05,
        rope_theta=1000000.0,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=80,
        rope_parameters=None,
        attention_bias=True,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        self._external_rope_config_kwargs = {"repetition_style": True}
        rope_parameters = params.pop("rope_parameters")
        params["rope_scaling"] = params["rope_scaling"] or rope_parameters

    def _finalize_config(self) -> None:
        self.sliding_window = self.sliding_window if self.use_sliding_window else None
        self._resolve_num_key_value_heads()
        if self.rope_scaling is not None:
            rtype = self.rope_scaling.get("type") or self.rope_scaling.get("rope_type", "default")
            if "mrope_section" in self.rope_scaling or rtype == "mrope":
                self.rope_scaling["type"] = "mrope"
                self.rope_scaling["rope_type"] = "mrope"
            elif "type" in self.rope_scaling:
                self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(pattern="window_suffix")


@register_config("qwen2_vl")
class Qwen2VLConfig(CompositeVLMConfig):
    """Configuration for Qwen2-VL multimodal models."""

    model_type = "qwen2_vl"
    esurge_flat_patch_inputs = True
    _call_super_first = True
    _subconfig_fix_parent_kws = False
    sub_configs: tp.ClassVar = {"vision_config": Qwen2VLVisionConfig, "text_config": Qwen2VLTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["text_config"] is None:
            params["text_config"] = Qwen2VLTextConfig(**kwargs)
        super()._prepare_init(params, kwargs)

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return mask details (defaulting to an empty dict)."""
        return super().get_mask_details() or {}


__all__ = ["Qwen2VLConfig", "Qwen2VLTextConfig", "Qwen2VLVisionConfig"]
