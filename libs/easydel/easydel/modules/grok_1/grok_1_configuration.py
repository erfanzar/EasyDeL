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
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("grok-1")
class Grok1Config(MoEDecoderConfig):
    """Configuration for xAI Grok-1 MoE models."""

    model_type: str = "grok-1"
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "head_dim",
            "hidden_act",
            "rope_scaling",
            "attention_bias",
            "mlp_bias",
            "sliding_window",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        intermediate_size=32768,
        num_key_value_heads=32,
        attn_output_multiplier=1.0,
        max_attn_value=1.0,
        max_position_embeddings=4096,
        embedding_multiplier_scale=1.0,
        output_multiplier_scale=1.0,
        rms_norm_eps=1e-5,
        resid_pdrop=0.0,
        tie_word_embeddings=True,
        rope_theta=10000,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_layer_types(pattern="full")


__all__ = ["Grok1Config"]
