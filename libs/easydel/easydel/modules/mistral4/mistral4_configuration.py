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
from easydel.layers import RopeConfig
from easydel.modules._base.configs import MoEDecoderConfig


def _default_rope_parameters(qk_rope_head_dim: int, qk_head_dim: int, max_position_embeddings: int) -> dict:
    return {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 128.0,
        "original_max_position_embeddings": 8192,
        "max_position_embeddings": max_position_embeddings,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale_all_dim": 1.0,
        "mscale": 1.0,
        "llama_4_scaling_beta": 0.1,
        "partial_rotary_factor": qk_rope_head_dim / qk_head_dim,
    }


def _normalize_rope_dict(
    rope_parameters: dict[str, tp.Any] | None,
    rope_scaling: dict[str, tp.Any] | None,
) -> dict[str, tp.Any] | None:
    source = rope_scaling if rope_scaling is not None else rope_parameters
    if source is None:
        return None
    normalized = dict(source)
    if "type" in normalized and "rope_type" not in normalized:
        normalized["rope_type"] = normalized["type"]
    normalized.setdefault("rope_type", "default")
    return normalized


@register_config("mistral4")
class Mistral4Config(MoEDecoderConfig):
    """Configuration for Mistral-4 MLA/MoE models."""

    model_type = "mistral4"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    attribute_map: tp.ClassVar = {"num_local_experts": "n_routed_experts"}
    ignore_keys_at_rope_validation: tp.ClassVar[set[str]] = {"llama_4_scaling_beta", "max_position_embeddings"}
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "head_dim",
            "mlp_bias",
            "sliding_window",
            "num_experts",
            "router_aux_loss_coef",
            "output_router_logits",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=131072,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=36,
        num_key_value_heads=32,
        n_shared_experts=1,
        n_routed_experts=128,
        routed_scaling_factor=1.0,
        kv_lora_rank=256,
        q_lora_rank=1024,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=64,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=4,
        first_k_dense_replace=0,
        norm_topk_prob=True,
        max_position_embeddings=1048576,
        pad_token_id=11,
        pretraining_tp=1,
        rope_theta=None,
        rope_parameters=None,
        rope_interleave=True,
        moe_debug=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        qk_head_dim = params["qk_nope_head_dim"] + params["qk_rope_head_dim"]
        rope_dict = _normalize_rope_dict(params["rope_parameters"], params["rope_scaling"])
        if rope_dict is None:
            rope_dict = _default_rope_parameters(
                qk_rope_head_dim=params["qk_rope_head_dim"],
                qk_head_dim=qk_head_dim,
                max_position_embeddings=params["max_position_embeddings"],
            )
        rope_dict.setdefault("partial_rotary_factor", params["qk_rope_head_dim"] / qk_head_dim)
        rope_theta = params["rope_theta"]
        if rope_theta is None:
            rope_theta = rope_dict.get("rope_theta", 10000.0)
        rope_dict.setdefault("rope_theta", rope_theta)
        params["rope_theta"] = rope_theta
        params["rope_scaling"] = dict(rope_dict)
        params["rope_parameters"] = dict(rope_dict)

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_head_dim
        self._resolve_layer_types(pattern="full")
        if self.n_routed_experts is not None and self.n_group > 0 and self.n_routed_experts % self.n_group != 0:
            raise ValueError(
                f"n_routed_experts ({self.n_routed_experts}) must be divisible by n_group ({self.n_group})."
            )

    def _get_rope_config(self) -> RopeConfig:
        rope_scaling = getattr(self, "rope_scaling", None)
        if rope_scaling is None:
            rope_scaling = _default_rope_parameters(
                qk_rope_head_dim=self.qk_rope_head_dim,
                qk_head_dim=self.qk_head_dim,
                max_position_embeddings=self.max_position_embeddings,
            )
        config = RopeConfig.from_dict(rope_scaling)
        if config.original_max_position_embeddings is None:
            config.original_max_position_embeddings = getattr(self, "original_max_position_embeddings", None)
        return config


__all__ = ["Mistral4Config"]
