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

"""Configuration class for the Qwen3-MoE mixture-of-experts language model."""

import typing as tp

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("qwen3_moe")
class Qwen3MoeConfig(MoEDecoderConfig):
    """Configuration for the Qwen3-MoE sparse mixture-of-experts decoder architecture."""

    model_type = "qwen3_moe"
    _default_values: tp.ClassVar[dict[str, tp.Any]] = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "bos_token_id", "eos_token_id", "pad_token_id"),
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=24,
        num_attention_heads=32,
        num_key_value_heads=4,
        max_position_embeddings=32768,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        moe_intermediate_size=768,
        num_experts_per_tok=8,
        num_experts=128,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if "num_local_experts" in kwargs:
            params["num_experts"] = kwargs.pop("num_local_experts")

    def _finalize_config(self) -> None:
        if not self.use_sliding_window:
            self.sliding_window = None
        self._resolve_head_dim(falsy_fallback=True)
        self._normalize_rope_scaling_type()
        self._resolve_moe_fields()
        self._resolve_layer_types(pattern="sliding")

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return sliding-window mask details when ``use_sliding_window`` is enabled."""
        mapping = {}
        if self.sliding_window is not None and self.use_sliding_window:
            for layer_idx in range(self.num_hidden_layers):
                mapping[layer_idx] = AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window)
        return self._apply_loop_mask_details(mapping) or {}


__all__ = ["Qwen3MoeConfig"]
