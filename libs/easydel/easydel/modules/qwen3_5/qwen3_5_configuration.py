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

import importlib.util
import typing as tp

from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig
from easydel.modules.qwen3_next.qwen3_next_configuration import Qwen3NextConfig
from easydel.modules.qwen3_vl.qwen3_vl_configuration import Qwen3VLVisionConfig

from .rope_utils import normalize_rope_scaling_for_mrope

_QWEN3_NEXT_RUNTIME_DEFAULTS: tuple[tuple[str, tp.Any], ...] = (
    ("separate_mlp_gate_up_proj", False),
    ("use_tp_ring_mlp_column_matmul", False),
    ("use_tp_ring_full_attention_qkv_matmul", False),
    ("use_grouped_gdr_prefill", True),
    ("use_ragged_gdr", True),
    ("ragged_gdr_chunk_size", 16),
    ("force_recurrent_scan_prefill", False),
    ("recurrent_scan_prefill_max_seq_len", 64),
    ("force_dp_recurrent_scan_prefill", False),
    ("dp_recurrent_scan_prefill_max_seq_len", 64),
)


def _has_hf_qwen3_5_text_impl() -> bool:
    return importlib.util.find_spec("transformers.models.qwen3_5.modeling_qwen3_5") is not None


@register_config("qwen3_5_text")
class Qwen3_5TextConfig(Qwen3NextConfig):
    """Configuration for the Qwen3.5 hybrid GatedDeltaNet + full-attention dense text decoder."""

    model_type = "qwen3_5_text"
    base_config_key = "text_config"
    _default_values = Qwen3NextConfig.schema(
        _base=Qwen3NextConfig._default_values,
        _exclude=(
            "separate_mlp_gate_up_proj",
            "use_tp_ring_mlp_column_matmul",
            "use_tp_ring_full_attention_qkv_matmul",
            "use_grouped_gdr_prefill",
            "use_ragged_gdr",
            "ragged_gdr_chunk_size",
            "force_recurrent_scan_prefill",
            "recurrent_scan_prefill_max_seq_len",
            "force_dp_recurrent_scan_prefill",
            "dp_recurrent_scan_prefill_max_seq_len",
        ),
        vocab_size=248320,
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
        num_key_value_heads=4,
        rope_theta=None,
        rope_parameters=None,
        num_experts_per_tok=8,
        num_experts=256,
        linear_attention_separate_proj=None,
        mtp_num_hidden_layers=0,
        mtp_use_dedicated_embeddings=False,
        mtp_loss_coef=0.3,
        attn_output_gate=True,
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

        mlp_only = params["mlp_only_layers"]
        if mlp_only is None or len(mlp_only) == 0:
            params["mlp_only_layers"] = list(range(params["num_hidden_layers"]))

        if params["linear_attention_separate_proj"] is None:
            params["linear_attention_separate_proj"] = (
                _has_hf_qwen3_5_text_impl() and not params["linear_attention_merged_split_proj"]
            )
        else:
            params["linear_attention_separate_proj"] = bool(params["linear_attention_separate_proj"])

        for key, default in _QWEN3_NEXT_RUNTIME_DEFAULTS:
            params[key] = kwargs.pop(key, default)

        params["mtp_num_hidden_layers"] = int(params["mtp_num_hidden_layers"])
        params["mtp_use_dedicated_embeddings"] = bool(params["mtp_use_dedicated_embeddings"])
        params["mtp_loss_coef"] = float(params["mtp_loss_coef"])
        params["attn_output_gate"] = bool(params["attn_output_gate"])

    def _post_super_init(self) -> None:
        self.rope_parameters = self._resolved_rope_scaling
        del self._resolved_rope_scaling

    def is_moe_layer(self, layer_idx: int) -> bool:
        return False


@register_config("qwen3_5_vision")
class Qwen3_5VisionConfig(Qwen3VLVisionConfig):
    """Configuration for the Qwen3.5 vision encoder (deepstack disabled by default)."""

    model_type = "qwen3_5"
    base_config_key = "vision_config"

    def __init__(self, deepstack_visual_indexes: list[int] | None = None, **kwargs):
        requested_indexes = [] if deepstack_visual_indexes is None else list(deepstack_visual_indexes)
        bootstrap_indexes = requested_indexes if requested_indexes else [0]
        super().__init__(deepstack_visual_indexes=bootstrap_indexes, **kwargs)
        self.deepstack_visual_indexes = requested_indexes


@register_config("qwen3_5")
class Qwen3_5Config(CompositeVLMConfig):
    """Configuration for Qwen3.5 multimodal models."""

    model_type = "qwen3_5"
    _subconfig_forward_loop_to_text = True
    sub_configs: tp.ClassVar = {"text_config": Qwen3_5TextConfig, "vision_config": Qwen3_5VisionConfig}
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


__all__ = ["Qwen3_5Config", "Qwen3_5TextConfig", "Qwen3_5VisionConfig"]
