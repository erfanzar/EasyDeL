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
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("minimax")
@register_config("minimax_text_01")
@register_config("MiniMaxText01")
class MiniMaxConfig(MoEDecoderConfig):
    """Configuration for MiniMax hybrid Lightning/full-attention MoE models."""

    model_type = "minimax"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "rope_scaling",
            "attention_bias",
            "mlp_bias",
            "num_experts",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        intermediate_size=14336,
        num_key_value_heads=8,
        max_position_embeddings=4096 * 32,
        rms_norm_eps=1e-5,
        rope_theta=1e6,
        num_local_experts=8,
        router_jitter_noise=0.0,
        block_size=256,
        full_attn_alpha_factor=1,
        full_attn_beta_factor=1,
        linear_attn_alpha_factor=1,
        linear_attn_beta_factor=1,
        mlp_alpha_factor=1,
        mlp_beta_factor=1,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if bool((i + 1) % 2) else "linear_attention" for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`layer_types` length ({len(self.layer_types)}) must match `num_hidden_layers` ({self.num_hidden_layers})."
            )

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer attention mask details for full/sliding layers."""
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx in range(self.num_hidden_layers):
                layer_type = self.layer_types[layer_idx]
                if layer_type == "full_attention" and self.sliding_window is not None:
                    mask_type = AttnMaskType.SLIDING
                    size = int(self.sliding_window)
                else:
                    mask_type = AttnMaskType.FULL
                    size = int(self.max_position_embeddings)
                mapping[layer_idx] = AttnMaskDetail(mask_type=mask_type, size=size)
        return self._apply_loop_mask_details(mapping) or {}


__all__ = ["MiniMaxConfig"]
