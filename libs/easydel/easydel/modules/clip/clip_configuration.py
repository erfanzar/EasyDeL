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

from eformer.loggings import get_logger

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig, SchemaConfig, VisionEncoderConfig

logger = get_logger(__name__)


@register_config("clip_text_model")
class CLIPTextConfig(SchemaConfig):
    """Configuration for the CLIP text encoder."""

    model_type = "clip_text_model"
    base_config_key = "text_config"
    _call_super_first = True
    _default_values: tp.ClassVar = {
        "vocab_size": 49408,
        "hidden_size": 512,
        "intermediate_size": 2048,
        "projection_dim": 512,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "max_position_embeddings": 77,
        "hidden_act": "quick_gelu",
        "layer_norm_eps": 1e-5,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "initializer_factor": 1.0,
        "pad_token_id": 1,
        "bos_token_id": 49406,
        "eos_token_id": 49407,
    }


@register_config("clip_vision_model")
class CLIPVisionConfig(VisionEncoderConfig):
    """Configuration for the CLIP vision encoder."""

    model_type = "clip_vision_model"
    base_config_key = "vision_config"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        projection_dim=512,
        patch_size=32,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        initializer_factor=1.0,
    )


def _merge_legacy_subconfig_dict(
    base_cfg: dict[str, tp.Any] | None,
    legacy_dict: dict[str, tp.Any] | None,
    cfg_cls: type[SchemaConfig],
    name: str,
    *,
    stringify_id2label: bool = False,
) -> dict[str, tp.Any]:
    if legacy_dict is not None:
        merged = {} if base_cfg is None else dict(base_cfg)
        resolved = cfg_cls(**legacy_dict).to_dict()
        if stringify_id2label and "id2label" in resolved:
            resolved["id2label"] = {str(k): v for k, v in resolved["id2label"].items()}
        for key, value in resolved.items():
            if key in merged and value != merged[key] and key != "transformers_version":
                if key in legacy_dict:
                    logger.info(
                        f"`{key}` is found in both `{name}_dict` and `{name}` but with different values. "
                        f'The value `{name}_dict["{key}"]` will be used instead.'
                    )
                else:
                    logger.info(
                        f"`{name}_dict` is provided which will be used to initialize `{cfg_cls.__name__}`. "
                        f'The value `{name}["{key}"]` will be overridden.'
                    )
        merged.update(resolved)
        return merged
    if base_cfg is None:
        logger.info(f"`{name}` is `None`. Initializing `{cfg_cls.__name__}` with default values.")
        return {}
    return dict(base_cfg) if isinstance(base_cfg, dict) else base_cfg


@register_config("clip")
class CLIPConfig(CompositeVLMConfig):
    """Configuration for composite CLIP dual-encoder models."""

    model_type = "clip"
    _call_super_first = True
    _text_config_cls = CLIPTextConfig
    _vision_config_cls = CLIPVisionConfig
    _subconfig_fix_parent_kws = False
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "projection_dim": 512,
        "logit_scale_init_value": 2.6592,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        text_dict = kwargs.pop("text_config_dict", None)
        vision_dict = kwargs.pop("vision_config_dict", None)
        text_cfg = _merge_legacy_subconfig_dict(params["text_config"], text_dict, CLIPTextConfig, "text_config")
        vision_cfg = _merge_legacy_subconfig_dict(
            params["vision_config"], vision_dict, CLIPVisionConfig, "vision_config", stringify_id2label=True
        )
        params["text_config"] = CLIPTextConfig(**text_cfg) if isinstance(text_cfg, dict) else text_cfg
        params["vision_config"] = CLIPVisionConfig(**vision_cfg) if isinstance(vision_cfg, dict) else vision_cfg

    def _finalize_config(self) -> None:
        self.initializer_factor = 1.0


__all__ = ["CLIPConfig", "CLIPTextConfig", "CLIPVisionConfig"]
