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

from ..auto import AutoEasyDeLConfig


@register_config("llava")
class LlavaConfig(CompositeVLMConfig):
    """Configuration for LLaVA multimodal models."""

    model_type = "llava"
    sub_configs: tp.ClassVar = {"text_config": AutoEasyDeLConfig, "vision_config": AutoEasyDeLConfig}
    _subconfig_fix_parent_kws = False
    _subconfig_auto_resolve = True
    _subconfig_default_model_types: tp.ClassVar = {"vision_config": "clip_vision_model", "text_config": "llama"}
    _default_subconfig_kwargs: tp.ClassVar = {
        "vision_config": {
            "intermediate_size": 4096,
            "hidden_size": 1024,
            "patch_size": 14,
            "image_size": 336,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vocab_size": 32000,
            "projection_dim": 768,
        }
    }
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_id": 32000,
        "projector_hidden_act": "gelu",
        "vision_feature_select_strategy": "default",
        "vision_feature_layer": -2,
        "image_seq_length": 576,
        "multimodal_projector_bias": True,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        strategy = params["vision_feature_select_strategy"]
        if strategy not in ("default", "full"):
            raise ValueError(f"vision_feature_select_strategy should be one of 'default', 'full'.Got: {strategy}")
        super()._prepare_init(params, kwargs)
        kwargs.setdefault("tie_word_embeddings", False)
        if not kwargs["tie_word_embeddings"] and getattr(params["text_config"], "tie_word_embeddings", False):
            kwargs["tie_word_embeddings"] = params["text_config"].tie_word_embeddings


__all__ = ["LlavaConfig"]
