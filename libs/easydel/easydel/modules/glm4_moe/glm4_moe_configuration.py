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


@register_config("glm4_moe")
class Glm4MoeConfig(MoEDecoderConfig):
    """Configuration for GLM-4 MoE models."""

    model_type = "glm4_moe"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "head_dim",
            "mlp_bias",
            "sliding_window",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "num_experts",
            "router_aux_loss_coef",
            "output_router_logits",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=151552,
        intermediate_size=10944,
        num_hidden_layers=46,
        num_attention_heads=96,
        partial_rotary_factor=0.5,
        num_key_value_heads=8,
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        moe_intermediate_size=1408,
        num_experts_per_tok=8,
        n_shared_experts=1,
        n_routed_experts=128,
        routed_scaling_factor=1.0,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        norm_topk_prob=True,
        use_qk_norm=False,
    )

    def _finalize_config(self) -> None:
        self._normalize_rope_scaling_type()
        self.head_dim = self.hidden_size // self.num_attention_heads
        self._resolve_layer_types(pattern="full")


__all__ = ["Glm4MoeConfig"]
