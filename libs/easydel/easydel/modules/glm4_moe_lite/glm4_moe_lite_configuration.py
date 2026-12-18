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
from easydel.layers.rotary._scaling import rope_scaling_from_rope_parameters
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("glm4_moe_lite")
class Glm4MoeLiteConfig(MoEDecoderConfig):
    """Configuration for GLM-4 MoE Lite MLA models."""

    model_type: str = "glm4_moe_lite"
    attribute_map: tp.ClassVar = {"num_local_experts": "n_routed_experts"}
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "head_dim",
            "mlp_bias",
            "sliding_window",
            "layer_types",
            "num_experts",
            "router_aux_loss_coef",
            "output_router_logits",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=154880,
        hidden_size=2048,
        intermediate_size=10240,
        moe_intermediate_size=1536,
        num_hidden_layers=47,
        num_attention_heads=20,
        num_key_value_heads=20,
        n_shared_experts=1,
        n_routed_experts=64,
        routed_scaling_factor=1.8,
        kv_lora_rank=512,
        q_lora_rank=768,
        qk_rope_head_dim=64,
        v_head_dim=256,
        qk_nope_head_dim=192,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        max_position_embeddings=202752,
        rms_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        pretraining_tp=1,
        rope_theta=None,
        rope_parameters=None,
        rope_interleave=True,
        mlp_layer_types=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        rope_parameters = params.pop("rope_parameters")
        params["rope_scaling"] = rope_scaling_from_rope_parameters(rope_parameters, params["rope_scaling"])
        rope_theta = params["rope_theta"]
        if rope_theta is None and rope_parameters is not None:
            rope_theta = rope_parameters.get("rope_theta", 10000.0)
        params["rope_theta"] = rope_theta if rope_theta is not None else 10000.0

    def _finalize_config(self) -> None:
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"mlp_layer_types must have length {self.num_hidden_layers}, got {len(self.mlp_layer_types)}."
            )
        for layer_type in self.mlp_layer_types:
            if layer_type not in ("dense", "sparse"):
                raise ValueError(f"Invalid layer type {layer_type}. Expected 'dense' or 'sparse'.")


__all__ = ["Glm4MoeLiteConfig"]
