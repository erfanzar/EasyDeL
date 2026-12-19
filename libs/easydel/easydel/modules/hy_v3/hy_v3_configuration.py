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
from easydel.modules._base.configs import MoEDecoderConfig

# HF ``HYV3Config.default_theta`` — HYV3 uses a large rotary base frequency.
DEFAULT_ROPE_THETA = 11_158_840.0


@register_config("hy_v3")
class HyV3Config(MoEDecoderConfig):
    """Configuration for Hunyuan-V3 MoE models."""

    model_type = "hy_v3"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "sliding_window",
            "layer_types",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "router_aux_loss_coef",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=120832,
        intermediate_size=13312,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=131072,
        initializer_range=0.006,
        rms_norm_eps=1e-5,
        rope_theta=DEFAULT_ROPE_THETA,
        num_experts=192,
        num_experts_per_tok=8,
        num_shared_experts=1,
        moe_intermediate_size=1536,
        router_scaling_factor=2.826,
        enable_moe_fp32_combine=True,
        mlp_layer_types=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = kwargs.pop("rope_parameters", None)
        if isinstance(rope_parameters, dict):
            params["rope_theta"] = rope_parameters.get("rope_theta", params["rope_theta"])
            if params["rope_scaling"] is None and rope_parameters.get("rope_type", "default") != "default":
                params["rope_scaling"] = {k: v for k, v in rope_parameters.items() if k != "rope_theta"}

    def _finalize_config(self) -> None:
        self._resolve_head_dim()
        self._normalize_rope_scaling_type()
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] * (1 if self.num_hidden_layers > 0 else 0) + ["sparse"] * max(
                self.num_hidden_layers - 1, 0
            )
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`mlp_layer_types` must have exactly `num_hidden_layers` ({self.num_hidden_layers}) entries, "
                f"got {len(self.mlp_layer_types)}."
            )
        invalid_types = sorted({t for t in self.mlp_layer_types if t not in ("dense", "sparse")})
        if invalid_types:
            raise ValueError(f"`mlp_layer_types` entries must be 'dense' or 'sparse', got {invalid_types}.")
        self.mlp_layer_types = list(self.mlp_layer_types)


__all__ = ["DEFAULT_ROPE_THETA", "HyV3Config"]
