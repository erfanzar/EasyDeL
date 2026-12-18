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

from easydel.infra.factory import register_config
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("gpt_oss")
class GptOssConfig(MoEDecoderConfig):
    """Configuration for GPT-OSS alternating sliding-window MoE models."""

    model_type = "gpt_oss"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "attention_bias",
            "mlp_bias",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "num_experts",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        num_hidden_layers=36,
        num_local_experts=128,
        vocab_size=201088,
        hidden_size=2880,
        intermediate_size=2880,
        head_dim=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        sliding_window=128,
        rope_theta=150000.0,
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        num_experts_per_tok=4,
        router_aux_loss_coef=0.9,
        mlp_activations_limit=7.0,
    )

    def _prepare_init(self, params, kwargs) -> None:
        del kwargs
        if params["rope_scaling"] is None:
            params["rope_scaling"] = {
                "rope_type": "yarn",
                "factor": 32.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "truncate": False,
            }

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()
        self._resolve_layer_types(pattern="alternating")
        self._normalize_rope_scaling_type()
        self.attention_bias = True


__all__ = ["GptOssConfig"]
