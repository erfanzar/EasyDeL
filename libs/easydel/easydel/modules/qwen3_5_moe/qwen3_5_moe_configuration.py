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

from easydel.infra.base_config import _LOOP_CONFIG_KEYS
from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig
from easydel.modules.qwen3_5.qwen3_5_configuration import _QWEN3_NEXT_RUNTIME_DEFAULTS
from easydel.modules.qwen3_5.rope_utils import normalize_rope_scaling_for_mrope
from easydel.modules.qwen3_next.qwen3_next_configuration import Qwen3NextConfig
from easydel.modules.qwen3_vl_moe.qwen3_vl_moe_configuration import Qwen3VLMoeVisionConfig


@register_config("qwen3_5_moe_text")
class Qwen3_5MoeTextConfig(Qwen3NextConfig):
    """Configuration for the Qwen3.5-MoE hybrid GatedDeltaNet + full-attention MoE text decoder."""

    model_type = "qwen3_5_moe_text"
    _default_values = Qwen3NextConfig.schema(
        _base=Qwen3NextConfig._default_values,
        _exclude=(
            *(k for k, _ in _QWEN3_NEXT_RUNTIME_DEFAULTS),
            *_LOOP_CONFIG_KEYS,
        ),
        vocab_size=248320,
        num_hidden_layers=40,
        rope_theta=None,
        rope_parameters=None,
        num_experts_per_tok=8,
        num_experts=256,
        linear_attention_separate_proj=None,
        mtp_num_hidden_layers=0,
        mtp_use_dedicated_embeddings=False,
        mtp_loss_coef=0.3,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = params.pop("rope_parameters")
        rope_scaling = normalize_rope_scaling_for_mrope(params["rope_scaling"] or rope_parameters)
        params["rope_scaling"] = rope_scaling
        self._resolved_rope_scaling = rope_scaling

        rope_theta = params["rope_theta"]
        if rope_theta is None and isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta")
        params["rope_theta"] = 10000.0 if rope_theta is None else rope_theta

        merged = bool(params["linear_attention_merged_split_proj"])
        params["linear_attention_merged_split_proj"] = merged
        params["linear_attention_separate_proj"] = (
            (not merged)
            if params["linear_attention_separate_proj"] is None
            else bool(params["linear_attention_separate_proj"])
        )

        for key, default in _QWEN3_NEXT_RUNTIME_DEFAULTS:
            params[key] = kwargs.pop(key, default)

        params["mtp_num_hidden_layers"] = int(params["mtp_num_hidden_layers"])
        params["mtp_use_dedicated_embeddings"] = bool(params["mtp_use_dedicated_embeddings"])
        params["mtp_loss_coef"] = float(params["mtp_loss_coef"])

    def _post_super_init(self) -> None:
        self.rope_parameters = self._resolved_rope_scaling
        del self._resolved_rope_scaling


@register_config("qwen3_5_moe_vision")
class Qwen3_5MoeVisionConfig(Qwen3VLMoeVisionConfig):
    """Configuration for the Qwen3.5-MoE vision encoder (deepstack disabled by default)."""

    model_type = "qwen3_5_moe"
    base_config_key = "vision_config"

    def __init__(self, deepstack_visual_indexes: list[int] | None = None, **kwargs):
        requested_indexes = [] if deepstack_visual_indexes is None else list(deepstack_visual_indexes)
        bootstrap_indexes = requested_indexes if requested_indexes else [0]
        super().__init__(deepstack_visual_indexes=bootstrap_indexes, **kwargs)
        self.deepstack_visual_indexes = requested_indexes


@register_config("qwen3_5_moe")
class Qwen3_5MoeConfig(CompositeVLMConfig):
    """Configuration for Qwen3.5-MoE multimodal models."""

    model_type = "qwen3_5_moe"
    sub_configs: tp.ClassVar = {"text_config": Qwen3_5MoeTextConfig, "vision_config": Qwen3_5MoeVisionConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": False,
    }


__all__ = ["Qwen3_5MoeConfig", "Qwen3_5MoeTextConfig", "Qwen3_5MoeVisionConfig"]
