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

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig


@register_config("gemma4_text")
class Gemma4TextConfig(MoEDecoderConfig):
    """Configuration for the Gemma 4 text decoder (PLE, KV sharing, optional MoE)."""

    model_type: str = "gemma4_text"
    _call_super_first = True
    _empty_mask_details_when_unset = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "hidden_act",
            "rope_theta",
            "rope_scaling",
            "mlp_bias",
            "num_experts_per_tok",
            "router_aux_loss_coef",
            "output_router_logits",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=262_144,
        hidden_size=2304,
        intermediate_size=9216,
        num_hidden_layers=30,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=131_072,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        tie_word_embeddings=True,
        sliding_window=512,
        final_logit_softcapping=None,
        use_bidirectional_attention=None,
        vocab_size_per_layer_input=262_144,
        hidden_size_per_layer_input=256,
        num_global_key_value_heads=None,
        global_head_dim=512,
        attention_k_eq_v=False,
        num_kv_shared_layers=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        num_experts=None,
        top_k_experts=None,
        activations_in_float32=True,
        float32_gate_logits=False,
        rope_parameters=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
        scan_layers=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        self._per_layer_config = kwargs.pop("per_layer_config", None)
        self._orig_global_head_dim = params["global_head_dim"]
        self._pending_rope_parameters = params.pop("rope_parameters", None)

    def _finalize_config(self) -> None:
        per_layer_config = self._per_layer_config
        orig_global_head_dim = self._orig_global_head_dim
        rope_parameters = self._pending_rope_parameters
        del self._per_layer_config
        del self._orig_global_head_dim
        del self._pending_rope_parameters

        if self.use_bidirectional_attention == "all":
            self.sliding_window = (self.sliding_window // 2) + 1

        self._resolve_layer_types(pattern="every_n", sliding_pattern=6)
        if self.layer_types and self.layer_types[-1] != "full_attention":
            self.layer_types[-1] = "full_attention"

        if isinstance(per_layer_config, tp.Mapping):
            full_overrides: dict[str, tp.Any] = {}
            for raw_idx, overrides in per_layer_config.items():
                if not isinstance(overrides, tp.Mapping):
                    continue
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(self.layer_types) and self.layer_types[idx] == "full_attention":
                    full_overrides.update(overrides)
            if "head_dim" in full_overrides and orig_global_head_dim == 512:
                self.global_head_dim = int(full_overrides["head_dim"])
            elif not per_layer_config and orig_global_head_dim == 512:
                self.global_head_dim = self.head_dim
            if "num_key_value_heads" in full_overrides and self.num_global_key_value_heads is None:
                self.num_global_key_value_heads = int(full_overrides["num_key_value_heads"])

        if rope_parameters is None:
            rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                },
            }
        self.rope_parameters = rope_parameters

    def get_kv_shared_layer_mapping(self) -> dict[int, int]:
        """Map each KV-shared layer index to its donor layer index."""
        num_kv_shared = getattr(self, "num_kv_shared_layers", 0) or 0
        if num_kv_shared <= 0 or not self.layer_types:
            return {}
        first_kv_shared = self.num_hidden_layers - num_kv_shared
        if first_kv_shared <= 0:
            return {}
        prev_layers = self.layer_types[:first_kv_shared]
        mapping: dict[int, int] = {}
        for layer_idx in range(first_kv_shared, self.num_hidden_layers):
            layer_type = self.layer_types[layer_idx]
            if layer_type in prev_layers:
                mapping[layer_idx] = len(prev_layers) - 1 - prev_layers[::-1].index(layer_type)
        return mapping

    def to_dict(self) -> dict:
        """Serialize to dict, restoring the un-halved sliding window when ``use_bidirectional_attention == 'all'``."""
        out = super().to_dict()
        if out.get("use_bidirectional_attention") == "all" and out.get("sliding_window") is not None:
            out["sliding_window"] = (out["sliding_window"] - 1) * 2
        return out


@register_config("gemma4_vision")
class Gemma4VisionConfig(VisionEncoderConfig):
    """Configuration for the Gemma 4 vision encoder."""

    model_type: str = "gemma4_vision"
    default_rope_type = "axial"
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("num_channels", "image_size", "hidden_act", "layer_norm_eps"),
        num_hidden_layers=16,
        num_key_value_heads=12,
        head_dim=64,
        hidden_activation="gelu_pytorch_tanh",
        rms_norm_eps=1e-6,
        max_position_embeddings=131_072,
        attention_bias=False,
        rope_parameters=None,
        pooling_kernel_size=3,
        position_embedding_size=10 * 1024,
        use_clipped_linears=False,
        standardize=False,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
    )

    def _finalize_config(self) -> None:
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 100.0}


@register_config("gemma4")
class Gemma4Config(CompositeVLMConfig):
    """Configuration for Gemma 4 multimodal models."""

    model_type = "gemma4"
    _text_config_cls = Gemma4TextConfig
    _vision_config_cls = Gemma4VisionConfig
    _subconfig_fix_parent_kws = False
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "audio_config": None,
        "boi_token_id": 255_999,
        "eoi_token_id": 258_882,
        "image_token_id": 258_880,
        "video_token_id": 258_884,
        "boa_token_id": 256_000,
        "eoa_token_index": 258_883,
        "audio_token_id": 258_881,
        "initializer_range": 0.02,
        "tie_word_embeddings": True,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        params["text_config"] = self._hydrate_sub_config("text_config", params["text_config"], kwargs)
        if isinstance(params["vision_config"], dict):
            params["vision_config"] = Gemma4VisionConfig(**params["vision_config"])
        if isinstance(params["audio_config"], dict):
            params["audio_config"] = dict(params["audio_config"])


__all__ = ["Gemma4Config", "Gemma4TextConfig", "Gemma4VisionConfig"]
