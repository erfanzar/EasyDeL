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
from easydel.layers.rotary import rope_scaling_from_rope_parameters
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("glm_moe_dsa")
class GlmMoeDsaConfig(MoEDecoderConfig):
    """Configuration for GLM-5 / GLM-MoE-DSA (MLA + DeepSeek Sparse Attention + MoE)."""

    model_type: str = "glm_moe_dsa"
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
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=78,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_shared_experts=1,
        n_routed_experts=256,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_rope_head_dim=64,
        qk_nope_head_dim=192,
        v_head_dim=256,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        max_position_embeddings=202752,
        rms_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        pretraining_tp=1,
        rope_theta=None,
        rope_parameters=None,
        rope_interleave=True,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        indexer_rope_interleave=True,
        indexer_aux_loss_coef=0.0,
        indexer_types=None,
        index_topk_pattern=None,
        index_topk_freq=1,
        index_skip_topk_offset=2,
        mlp_layer_types=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        if not params["indexer_aux_loss_coef"] >= 0.0:
            raise ValueError("indexer_aux_loss_coef must be >= 0.")
        params["indexer_aux_loss_coef"] = float(params["indexer_aux_loss_coef"])

        rope_parameters = params.pop("rope_parameters")
        params["rope_scaling"] = rope_scaling_from_rope_parameters(rope_parameters, params["rope_scaling"])
        rope_theta = params["rope_theta"]
        if rope_theta is None and rope_parameters is not None:
            rope_theta = rope_parameters.get("rope_theta", 10000.0)
        params["rope_theta"] = rope_theta if rope_theta is not None else 10000.0

        if params["index_n_heads"] is None:
            params["index_n_heads"] = max(1, params["num_attention_heads"] // 2)

        pattern = params.pop("index_topk_pattern")
        freq = max(params.pop("index_topk_freq"), 1)
        offset = params.pop("index_skip_topk_offset")
        if params["indexer_types"] is None:
            if pattern is not None:
                params["indexer_types"] = (
                    [{"F": "full", "S": "shared"}[c] for c in pattern] if isinstance(pattern, str) else list(pattern)
                )
            else:
                params["indexer_types"] = [
                    "full" if (max(i - offset + 1, 0) % freq) == 0 else "shared"
                    for i in range(params["num_hidden_layers"])
                ]

    def _finalize_config(self) -> None:
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim

        if self.mlp_layer_types is None:
            dense_layers = min(3, self.num_hidden_layers)
            self.mlp_layer_types = ["dense"] * dense_layers + ["sparse"] * (self.num_hidden_layers - dense_layers)
        if self.n_routed_experts is not None and self.n_group > 0 and self.n_routed_experts % self.n_group != 0:
            raise ValueError(
                f"n_routed_experts ({self.n_routed_experts}) must be divisible by n_group ({self.n_group})."
            )
        if len(self.mlp_layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"mlp_layer_types must have length {self.num_hidden_layers}, got {len(self.mlp_layer_types)}."
            )
        for layer_type in self.mlp_layer_types:
            if layer_type not in ("dense", "sparse"):
                raise ValueError(f"Invalid layer type {layer_type}. Expected 'dense' or 'sparse'.")
        if len(self.indexer_types) != self.num_hidden_layers:
            raise ValueError(f"indexer_types must have length {self.num_hidden_layers}, got {len(self.indexer_types)}.")
        for indexer_type in self.indexer_types:
            if indexer_type not in ("full", "shared"):
                raise ValueError(f"Invalid indexer type {indexer_type}. Expected 'full' or 'shared'.")


__all__ = ["GlmMoeDsaConfig"]
