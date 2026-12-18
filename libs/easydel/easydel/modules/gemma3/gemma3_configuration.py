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
from easydel.modules._base.configs import CompositeVLMConfig, TextDecoderConfig

from ..siglip.configuration_siglip import SiglipVisionConfig


@register_config("gemma3_text")
class Gemma3TextConfig(TextDecoderConfig):
    """Configuration for the Gemma 3 text decoder."""

    model_type: str = "gemma3_text"
    per_layer_rope_parameters: tp.ClassVar[bool] = True
    _call_super_first = True
    _empty_mask_details_when_unset = True
    _default_values = TextDecoderConfig.schema(
        _exclude=("hidden_act", "mlp_bias"),
        vocab_size=262_208,
        hidden_size=2304,
        intermediate_size=9216,
        num_hidden_layers=26,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=256,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=131_072,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        tie_word_embeddings=True,
        rope_theta=1_000_000.0,
        query_pre_attn_scalar=256,
        sliding_window=4096,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
        cache_implementation="hybrid",
        rope_local_base_freq=10_000.0,
        sliding_window_pattern=6,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
        scan_layers=False,
        use_bidirectional_attention=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = kwargs.pop("rope_parameters", None)
        if isinstance(rope_parameters, dict):
            full_params = rope_parameters.get("full_attention")
            sliding_params = rope_parameters.get("sliding_attention")
            if full_params is None and sliding_params is None:
                full_params = rope_parameters
            if isinstance(full_params, dict):
                full_params = {k: v for k, v in full_params.items() if not isinstance(v, dict)}
                params["rope_theta"] = full_params.get("rope_theta", params["rope_theta"])
                full_rope_type = full_params.get("rope_type", full_params.get("type", "default"))
                if params["rope_scaling"] is None and full_rope_type != "default":
                    params["rope_scaling"] = {k: v for k, v in full_params.items() if k != "rope_theta"}
            if isinstance(sliding_params, dict):
                params["rope_local_base_freq"] = sliding_params.get("rope_theta", params["rope_local_base_freq"])
        self._raw_rope_scaling = params["rope_scaling"]

    def _finalize_config(self) -> None:
        raw_rope_scaling = self._raw_rope_scaling
        del self._raw_rope_scaling
        if self.use_bidirectional_attention:
            self.sliding_window = (self.sliding_window // 2) + 1
        self._resolve_layer_types(pattern="every_n", sliding_pattern=self.sliding_window_pattern)

        full_rope_params: dict[str, tp.Any] = {"rope_type": "default", "rope_theta": self.rope_theta}
        if isinstance(raw_rope_scaling, dict):
            full_rope_params.update(raw_rope_scaling)
            full_rope_params["rope_type"] = raw_rope_scaling.get("rope_type", raw_rope_scaling.get("type", "default"))
        full_rope_params.setdefault("type", full_rope_params["rope_type"])
        full_rope_params.setdefault("rope_theta", self.rope_theta)

        rope_parameters: dict[str, dict[str, tp.Any]] = {}
        layer_type_set = set(self.layer_types)
        if "sliding_attention" in layer_type_set:
            rope_parameters["sliding_attention"] = {
                "rope_type": "default",
                "rope_theta": self.rope_local_base_freq,
            }
        if "full_attention" in layer_type_set:
            rope_parameters["full_attention"] = full_rope_params
        self.rope_parameters = rope_parameters

    def to_dict(self) -> dict:
        """Serialize to dict, restoring the un-halved sliding window for bidirectional models."""
        out = super().to_dict()
        if out.get("use_bidirectional_attention") and out.get("sliding_window") is not None:
            out["sliding_window"] = (out["sliding_window"] - 1) * 2
        return out


@register_config("gemma3")
class Gemma3Config(CompositeVLMConfig):
    """Configuration for Gemma 3 multimodal models."""

    model_type = "gemma3"
    _text_config_cls = Gemma3TextConfig
    _vision_config_cls = SiglipVisionConfig
    _subconfig_fix_parent_kws = False
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "mm_tokens_per_image": 256,
        "boi_token_index": 255_999,
        "eoi_token_index": 256_000,
        "image_token_id": 262_144,
        "initializer_range": 0.02,
    }


__all__ = ["Gemma3Config", "Gemma3TextConfig"]
