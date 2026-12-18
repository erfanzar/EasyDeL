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


@register_config("xerxes2")
class Xerxes2Config(MoEDecoderConfig):
    """Configuration for Xerxes-2 MLA/MoE models."""

    model_type: str = "xerxes2"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "num_key_value_heads",
            "head_dim",
            "attention_bias",
            "mlp_bias",
            "attention_dropout",
            "sliding_window",
        ),
        vocab_size=256128,
        intermediate_size=16384,
        moe_intermediate_size=8192,
        num_experts_per_tok=8,
        num_experts=128,
        max_position_embeddings=16384,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        bits=None,
        scan_layers=False,
        q_lora_dim=1536,
        kv_lora_dim=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        vhead_dim=128,
        hidden_act=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["rope_scaling"] is None and kwargs.get("rope_parameters") is None:
            params["rope_scaling"] = {
                "rope_type": "yarn",
                "factor": 1.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1,
                "mscale_all_dim": 0,
            }
        kwargs.setdefault("attention_bias", False)

    def _finalize_config(self) -> None:
        self.mlp_only_layers = [] if self.mlp_only_layers is None else self.mlp_only_layers
        if self.hidden_act is None:
            self.hidden_act = "silu"
        self._resolve_layer_types(pattern="full")

    @property
    def q_lora_rank(self):
        return self.q_lora_dim

    @q_lora_rank.setter
    def q_lora_rank(self, value):
        self.q_lora_dim = value

    @property
    def kv_lora_rank(self):
        return self.kv_lora_dim

    @kv_lora_rank.setter
    def kv_lora_rank(self, value):
        self.kv_lora_dim = value

    @property
    def v_head_dim(self):
        return self.vhead_dim

    @v_head_dim.setter
    def v_head_dim(self, value):
        self.vhead_dim = value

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


__all__ = ["Xerxes2Config"]
