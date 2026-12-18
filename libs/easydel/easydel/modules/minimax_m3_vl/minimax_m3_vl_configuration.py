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
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig

DEFAULT_TEXT_ROPE_THETA = 5_000_000.0
DEFAULT_VISION_ROPE_THETA = 10_000.0

_VALID_ATTENTION_LAYER_TYPES = ("full_attention", "minimax_m3_sparse")
_VALID_MLP_LAYER_TYPES = ("dense", "sparse")
_LEGACY_INDEX_MAP: dict[str, str] = {
    "index_n_heads": "sparse_num_index_heads",
    "index_head_dim": "sparse_index_dim",
    "index_block_size": "sparse_block_size",
    "index_topk_blocks": "sparse_topk_blocks",
    "index_local_blocks": "sparse_local_block",
}


@register_config("minimax_m3_vl_text")
class MiniMaxM3VLTextConfig(MoEDecoderConfig):
    """Configuration for the MiniMax-M3-VL sparse-attention MoE text decoder."""

    model_type = "minimax_m3_vl_text"
    attribute_map: tp.ClassVar = {"num_experts": "num_local_experts"}
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "mlp_bias",
            "sliding_window",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "num_experts",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=200064,
        hidden_size=6144,
        intermediate_size=3072,
        dense_intermediate_size=12288,
        shared_intermediate_size=3072,
        num_hidden_layers=60,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=524288,
        rope_theta=DEFAULT_TEXT_ROPE_THETA,
        partial_rotary_factor=1.0,
        rotary_dim=64,
        num_local_experts=128,
        num_experts_per_tok=4,
        routed_scaling_factor=2.0,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        mlp_layer_types=None,
        index_n_heads=4,
        index_head_dim=128,
        index_block_size=128,
        index_topk_blocks=16,
        index_local_blocks=1,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = kwargs.pop("rope_parameters", None)
        if isinstance(rope_parameters, dict):
            params["rope_theta"] = rope_parameters.get("rope_theta", params["rope_theta"])
            params["partial_rotary_factor"] = rope_parameters.get(
                "partial_rotary_factor", params["partial_rotary_factor"]
            )
            if params["rope_scaling"] is None and rope_parameters.get("rope_type", "default") != "default":
                params["rope_scaling"] = {k: v for k, v in rope_parameters.items() if k != "rope_theta"}

        sparse_cfg = kwargs.pop("sparse_attention_config", None) or {}
        moe_layer_freq = kwargs.pop("moe_layer_freq", None)
        for flat, legacy in _LEGACY_INDEX_MAP.items():
            if legacy in sparse_cfg:
                params[flat] = sparse_cfg[legacy]
        if params["layer_types"] is None and "sparse_attention_freq" in sparse_cfg:
            params["layer_types"] = [
                "minimax_m3_sparse" if f else "full_attention" for f in sparse_cfg["sparse_attention_freq"]
            ]
        if params["mlp_layer_types"] is None and moe_layer_freq is not None:
            params["mlp_layer_types"] = ["sparse" if f else "dense" for f in moe_layer_freq]
        if params["hidden_act"] == "swigluoai":
            params["hidden_act"] = "silu"

        kwargs.setdefault("bos_token_id", 200034)
        kwargs.setdefault("eos_token_id", 200020)

    def _finalize_config(self) -> None:
        self._resolve_head_dim()
        self._normalize_rope_scaling_type()

        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`layer_types` must have exactly `num_hidden_layers` ({self.num_hidden_layers}) entries, "
                f"got {len(self.layer_types)}."
            )
        invalid_attn = sorted({t for t in self.layer_types if t not in _VALID_ATTENTION_LAYER_TYPES})
        if invalid_attn:
            raise ValueError(f"`layer_types` entries must be one of {_VALID_ATTENTION_LAYER_TYPES}, got {invalid_attn}.")
        self.layer_types = list(self.layer_types)

        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["sparse"] * self.num_hidden_layers
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`mlp_layer_types` must have exactly `num_hidden_layers` ({self.num_hidden_layers}) entries, "
                f"got {len(self.mlp_layer_types)}."
            )
        invalid_mlp = sorted({t for t in self.mlp_layer_types if t not in _VALID_MLP_LAYER_TYPES})
        if invalid_mlp:
            raise ValueError(f"`mlp_layer_types` entries must be 'dense' or 'sparse', got {invalid_mlp}.")
        self.mlp_layer_types = list(self.mlp_layer_types)

    def _post_super_init(self) -> None:
        if self.partial_rotary_factor != 1.0 and isinstance(getattr(self, "rope_parameters", None), dict):
            self.rope_parameters = {**self.rope_parameters, "partial_rotary_factor": self.partial_rotary_factor}


@register_config("minimax_m3_vl_vision")
class MiniMaxM3VLVisionConfig(VisionEncoderConfig):
    """Configuration for the MiniMax-M3-VL vision encoder."""

    model_type = "minimax_m3_vl_vision"
    default_rope_type = "axial"
    _default_values = VisionEncoderConfig.schema(
        hidden_size=1280,
        intermediate_size=5120,
        num_hidden_layers=32,
        num_attention_heads=16,
        image_size=2016,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
        layer_norm_eps=1e-5,
        rope_theta=DEFAULT_VISION_ROPE_THETA,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = kwargs.pop("rope_parameters", None)
        if isinstance(rope_parameters, dict):
            params["rope_theta"] = rope_parameters.get("rope_theta", params["rope_theta"])


@register_config("minimax_m3_vl")
class MiniMaxM3VLConfig(CompositeVLMConfig):
    """Configuration for MiniMax-M3-VL multimodal models."""

    model_type = "minimax_m3_vl"
    sub_configs: tp.ClassVar = {"vision_config": MiniMaxM3VLVisionConfig, "text_config": MiniMaxM3VLTextConfig}
    attribute_map: tp.ClassVar = {"image_token_id": "image_token_index", "video_token_id": "video_token_index"}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_index": 200025,
        "video_token_index": 200026,
        "projector_hidden_size": 6144,
        "tie_word_embeddings": False,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for key in ("vision_config", "text_config"):
            if isinstance(params[key], dict):
                cleaned = dict(params[key])
                cleaned.pop("model_type", None)
                params[key] = cleaned
        super()._prepare_init(params, kwargs)
        if not params["tie_word_embeddings"] and getattr(params["text_config"], "tie_word_embeddings", False):
            params["tie_word_embeddings"] = params["text_config"].tie_word_embeddings

    def _finalize_config(self) -> None:
        self.merged_hidden_size = self.text_config.hidden_size * (self.vision_config.spatial_merge_size**2)


__all__ = [
    "DEFAULT_TEXT_ROPE_THETA",
    "DEFAULT_VISION_ROPE_THETA",
    "MiniMaxM3VLConfig",
    "MiniMaxM3VLTextConfig",
    "MiniMaxM3VLVisionConfig",
]
