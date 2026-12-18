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

from __future__ import annotations

import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig
from easydel.modules.gemma4.gemma4_configuration import Gemma4TextConfig


@register_config("gemma4_assistant_text")
class Gemma4AssistantTextConfig(Gemma4TextConfig):
    """Text decoder configuration for Gemma 4 Assistant speculative draft models."""

    model_type = "gemma4_assistant_text"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 256,
        intermediate_size: int = 2048,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        global_head_dim: int | None = 512,
        layer_types: list[str] | None = None,
        sliding_window: int = 512,
        num_kv_shared_layers: int | None = None,
        max_position_embeddings: int = 131072,
        rms_norm_eps: float = 1e-6,
        rope_parameters: dict | None = None,
        tie_word_embeddings: bool = True,
        attention_k_eq_v: bool = False,
        vocab_size_per_layer_input: int = 0,
        hidden_size_per_layer_input: int = 0,
        **kwargs,
    ):
        if layer_types is None:
            layer_types = ["sliding_attention"] * (num_hidden_layers - 1) + ["full_attention"]
        if num_kv_shared_layers is None:
            num_kv_shared_layers = num_hidden_layers
        if rope_parameters is None:
            rope_parameters = {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                },
            }
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            global_head_dim=global_head_dim if global_head_dim is not None else head_dim,
            layer_types=layer_types,
            sliding_window=sliding_window,
            num_kv_shared_layers=num_kv_shared_layers,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            rope_parameters=rope_parameters,
            tie_word_embeddings=tie_word_embeddings,
            attention_k_eq_v=attention_k_eq_v,
            vocab_size_per_layer_input=vocab_size_per_layer_input,
            hidden_size_per_layer_input=hidden_size_per_layer_input,
            **kwargs,
        )


@register_config("gemma4_assistant")
class Gemma4AssistantConfig(CompositeVLMConfig):
    """Configuration for Gemma 4 Assistant speculative draft models."""

    model_type = "gemma4_assistant"
    _text_config_cls = Gemma4AssistantTextConfig
    _subconfig_fix_parent_kws = False
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "backbone_hidden_size": 1536,
        "num_centroids": 2048,
        "centroid_intermediate_top_k": 32,
        "use_ordered_embeddings": False,
        "image_token_id": 258880,
        "video_token_id": None,
        "audio_token_id": 258881,
        "boa_token_id": 256000,
        "eoa_token_id": 258883,
        "boi_token_id": 255999,
        "eoi_token_id": 258882,
        "tie_word_embeddings": True,
    }

    def _finalize_config(self) -> None:
        self.backbone_hidden_size = int(self.backbone_hidden_size)
        self.num_centroids = int(self.num_centroids) if self.num_centroids else 0
        self.centroid_intermediate_top_k = int(self.centroid_intermediate_top_k)
        self.use_ordered_embeddings = bool(self.use_ordered_embeddings)


__all__ = ["Gemma4AssistantConfig", "Gemma4AssistantTextConfig"]
