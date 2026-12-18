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
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig, VisionEncoderConfig


def _default_mrope_section(head_dim: int) -> list[int]:
    half = head_dim // 2
    first = half // 4
    second = (half - first) // 2
    return [first, second, half - first - second]


@register_config("hunyuan_vl_vision")
class HunYuanVLVisionConfig(VisionEncoderConfig):
    """Configuration for the HunYuan-VL vision encoder."""

    model_type = "hunyuan_vl_vision"
    base_config_key = "vision_config"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("image_size", "layer_norm_eps"),
        hidden_size=1152,
        intermediate_size=4304,
        interpolate_mode="bilinear",
        rms_norm_eps=1e-5,
        num_attention_heads=16,
        num_key_value_heads=None,
        num_hidden_layers=27,
        out_hidden_size=4096,
        spatial_merge_size=2,
        temporal_patch_size=1,
        img_max_token_num=4096,
        max_image_size=2048,
        min_image_size=512,
        max_vit_seq_len=16384,
        text_hidden_size=3072,
    )

    def _finalize_config(self) -> None:
        self.num_key_value_heads = self.num_key_value_heads or self.num_attention_heads
        self.attention_bias = True
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.attention_heads = self.num_attention_heads
        self.layer_norm_eps = self.rms_norm_eps


@register_config("hunyuan_vl_text")
class HunYuanVLTextConfig(TextDecoderConfig):
    """Configuration for the HunYuan-VL text decoder."""

    model_type = "hunyuan_vl_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _call_super_first = True
    _default_values = TextDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window", "layer_types"),
        vocab_size=290943,
        rms_norm_eps=1e-5,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        eod_token_id=3,
        sep_token_id=4,
        tie_word_embeddings=True,
        rope_parameters=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        rope_parameters = params.pop("rope_parameters")
        head_dim = (
            params["head_dim"]
            if params["head_dim"] is not None
            else params["hidden_size"] // params["num_attention_heads"]
        )
        params["head_dim"] = head_dim

        rope = dict(params["rope_scaling"] or rope_parameters or {})
        xdrope_section = rope.pop("xdrope_section", None)
        if xdrope_section is not None:
            mrope_section = rope.get("mrope_section")
            if mrope_section is not None and [int(s) for s in mrope_section] != [int(s) for s in xdrope_section]:
                raise ValueError(
                    f"rope scaling carries both mrope_section={mrope_section} and a differing "
                    f"legacy xdrope_section={xdrope_section}."
                )
            rope.setdefault("mrope_section", list(xdrope_section))

        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type == "xdrope":
            rope_type = "dynamic"

        theta = float(rope.pop("rope_theta", params["rope_theta"]))
        alpha = rope.pop("alpha", None)
        if rope_type == "dynamic" and alpha is not None:
            theta = theta * float(alpha) ** (head_dim / (head_dim - 2))
            rope_type = "default"
            rope.pop("factor", None)
        params["rope_theta"] = theta

        mrope_section = rope.get("mrope_section")
        if mrope_section is None:
            mrope_section = _default_mrope_section(head_dim)
        mrope_section = [int(s) for s in mrope_section]
        if len(mrope_section) != 3:
            raise NotImplementedError(
                "EasyDeL HunYuanVL supports the 3-axis (width, height, image_index) multimodal RoPE; "
                f"got mrope_section={mrope_section}."
            )
        if sum(mrope_section) != head_dim // 2:
            raise ValueError(
                f"Illegal mrope partition: sections must sum to head_dim // 2 = {head_dim // 2}; got {mrope_section}."
            )
        params["rope_scaling"] = {
            **rope,
            "rope_type": rope_type,
            "type": rope_type,
            "mrope_section": mrope_section,
            "mrope_interleaved": False,
            "repetition_style": False,
        }

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()


@register_config("hunyuan_vl")
class HunYuanVLConfig(CompositeVLMConfig):
    """Configuration for HunYuan-VL multimodal models."""

    model_type = "hunyuan_vl"
    _call_super_first = True
    _subconfig_fix_parent_kws = False
    sub_configs: tp.ClassVar = {"vision_config": HunYuanVLVisionConfig, "text_config": HunYuanVLTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 120120,
        "im_start_id": 120118,
        "im_end_id": 120119,
        "im_newline_id": 120121,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["text_config"] is None:
            params["text_config"] = HunYuanVLTextConfig(**kwargs)
        super()._prepare_init(params, kwargs)

    def _finalize_config(self) -> None:
        self.vision_config.text_hidden_size = self.text_config.hidden_size
        self.tie_word_embeddings = getattr(self.text_config, "tie_word_embeddings", True)


__all__ = ["HunYuanVLConfig", "HunYuanVLTextConfig", "HunYuanVLVisionConfig"]
