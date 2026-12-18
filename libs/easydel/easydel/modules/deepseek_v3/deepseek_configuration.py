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


@register_config("deepseek_v3")
class DeepseekV3Config(MoEDecoderConfig):
    """Configuration for DeepSeek-V3 MLA/MoE models."""

    model_type = "deepseek_v3"
    _legacy_native_defaults: tp.ClassVar[dict[str, tp.Any]] = {"rope_interleave": False}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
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
        vocab_size=129280,
        hidden_size=7168,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        num_hidden_layers=61,
        num_nextn_predict_layers=1,
        num_attention_heads=128,
        num_key_value_heads=128,
        n_shared_experts=1,
        n_routed_experts=256,
        ep_size=1,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        topk_method="noaux_tc",
        n_group=8,
        topk_group=4,
        num_experts_per_tok=8,
        moe_layer_freq=1,
        first_k_dense_replace=3,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        aux_loss_alpha=0.001,
        seq_aux=True,
        max_position_embeddings=4096,
        bos_token_id=0,
        eos_token_id=1,
        pretraining_tp=1,
        rope_interleave=True,
    )

    def __setattr__(self, key, value):
        if key == "rope_scaling" and isinstance(value, dict):
            if value.get("rope_type", value.get("type")) in (None, "default"):
                value = None
        super().__setattr__(key, value)

    def _finalize_config(self) -> None:
        self.head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self._resolve_num_key_value_heads()
        self._resolve_layer_types(pattern="full")

    def _post_super_init(self) -> None:
        rs = getattr(self, "rope_scaling", None)
        if isinstance(rs, dict) and rs.get("rope_type", rs.get("type")) in (None, "default"):
            object.__setattr__(self, "rope_scaling", None)

    def _get_rope_config(self) -> RopeConfig:
        if not hasattr(self, "rope_scaling") or self.rope_scaling is None:
            return RopeConfig.from_dict(
                dict(
                    rope_type="yarn",
                    base=10000,
                    scaling_factor=1.0,
                    original_max_position_embeddings=4096,
                    beta_fast=32,
                    beta_slow=1,
                    mscale=1,
                    mscale_all_dim=0,
                )
            )
        config = RopeConfig.from_dict(self.rope_scaling)
        if config.original_max_position_embeddings is None:
            config.original_max_position_embeddings = getattr(self, "original_max_position_embeddings", None)
        return config


__all__ = ["DeepseekV3Config"]
