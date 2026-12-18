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

"""Configuration classes for the Qwen3-VL multimodal model family."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig


@register_config("qwen3_vl_vision")
class Qwen3VLVisionConfig(VisionEncoderConfig):
    """Configuration for the Qwen3-VL vision encoder."""

    model_type = "qwen3_vl_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = VisionEncoderConfig.schema(
        _only=("hidden_size", "hidden_act", "intermediate_size", "patch_size", "initializer_range"),
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        deepstack_visual_indexes=None,
        tokens_per_second=2.0,
    )

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads
        if self.deepstack_visual_indexes is None:
            self.deepstack_visual_indexes = [8, 16, 24]
        self.embed_dim = self.hidden_size


@register_config("qwen3_vl_text")
class Qwen3VLTextConfig(TextDecoderConfig):
    """Configuration for the Qwen3-VL language decoder."""

    model_type = "qwen3_vl_text"
    base_config_key = "text_config"
    _call_super_first = True
    _default_values: tp.ClassVar[dict[str, tp.Any]] = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        intermediate_size=22016,
        num_key_value_heads=32,
        head_dim=128,
        max_position_embeddings=128000,
        rope_theta=None,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=80,
    )
    _direct_assign_keys: tp.ClassVar[frozenset[str]] = frozenset({"tie_word_embeddings"})

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["rope_scaling"] is None and isinstance(kwargs.get("rope_parameters"), dict):
            params["rope_scaling"] = dict(kwargs["rope_parameters"])
        if params["rope_theta"] is None:
            params["rope_theta"] = (params["rope_scaling"] or {}).get("rope_theta") or 1000000.0
        if params["rope_scaling"] is None:
            params["rope_scaling"] = {}

    def _finalize_config(self) -> None:
        self._resolve_layer_types(
            pattern="window_prefix",
            use_sliding_window=self.use_sliding_window,
            max_window_layers=self.max_window_layers,
        )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"layer_types must have {self.num_hidden_layers} entries, got {len(self.layer_types)}.")

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer sliding-window mask metadata."""
        return self._sliding_only_mask_details()


@register_config("qwen3_vl")
class Qwen3VLConfig(CompositeVLMConfig):
    """Composite configuration for the Qwen3-VL multimodal model."""

    model_type = "qwen3_vl"
    esurge_flat_patch_inputs: tp.ClassVar[bool] = True
    sub_configs: tp.ClassVar = {"vision_config": Qwen3VLVisionConfig, "text_config": Qwen3VLTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar[dict[str, tp.Any]] = {
        "vision_config": None,
        "text_config": None,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "tie_word_embeddings": False,
    }
