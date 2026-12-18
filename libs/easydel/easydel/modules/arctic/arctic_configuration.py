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


@register_config("arctic")
class ArcticConfig(MoEDecoderConfig):
    """Configuration for Snowflake Arctic MoE models."""

    model_type: str = "arctic"
    _empty_mask_details_when_unset = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "attention_bias",
            "mlp_bias",
            "num_experts",
            "moe_intermediate_size",
            "output_router_logits",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        intermediate_size=14336,
        max_position_embeddings=4096,
        rms_norm_eps=1e-5,
        rope_theta=1e6,
        num_experts_per_tok=1,
        num_local_experts=8,
        moe_layer_frequency=2,
        parallel_attn_mlp_res=False,
        moe_train_capacity_factor=1,
        moe_eval_capacity_factor=1,
        enable_expert_tensor_parallelism=False,
        moe_min_capacity=0,
        moe_token_dropping=True,
        quantization=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        bits=None,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim(falsy_fallback=True)
        if self.enable_expert_tensor_parallelism:
            self.use_expert_tensor_mode = True
        self._resolve_layer_types(pattern="sliding")


__all__ = ["ArcticConfig"]
