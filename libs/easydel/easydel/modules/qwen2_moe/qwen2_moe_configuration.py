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

from easydel.infra.etils import EasyDeLGradientCheckPointers
from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("qwen2_moe")
class Qwen2MoeConfig(MoEDecoderConfig):
    """Configuration for Qwen2-MoE models."""

    model_type: str = "qwen2_moe"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "rope_scaling",
            "attention_bias",
            "mlp_bias",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
        ),
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=5632,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=16,
        max_position_embeddings=32768,
        qkv_bias=True,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        moe_intermediate_size=1408,
        shared_expert_intermediate_size=5632,
        num_experts_per_tok=4,
        num_experts=60,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_head_dim(falsy_fallback=True)
        self.mlp_only_layers = self.mlp_only_layers or []
        if self.layer_types is None:
            self.layer_types = [
                (
                    "sliding_attention"
                    if bool((i + 1) % 2) and i < self.max_window_layers and self.use_sliding_window
                    else "full_attention"
                )
                for i in range(self.num_hidden_layers)
            ]

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return sliding-window mask details for sliding layers only."""
        return self._sliding_only_mask_details()


__all__ = ["Qwen2MoeConfig"]
