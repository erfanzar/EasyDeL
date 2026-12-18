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


@register_config("mixtral")
class MixtralConfig(MoEDecoderConfig):
    """Configuration for Mixtral Sparse Mixture-of-Experts models."""

    model_type: str = "mixtral"
    _empty_mask_details_when_unset = True
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "mlp_bias",
            "num_experts",
            "moe_intermediate_size",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        intermediate_size=14336,
        num_key_value_heads=8,
        max_position_embeddings=4096 * 32,
        rms_norm_eps=1e-5,
        rope_theta=1e6,
        sliding_window=4096,
        num_local_experts=8,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        number_rep_kv=1,
        bits=None,
        initialization_of_moe=False,
        router_jitter_noise=0.0,
        moe_checkpoint_loading=False,
    )

    def _finalize_config(self) -> None:
        if self.num_key_value_heads is None:
            if self.number_rep_kv < 1 or self.num_attention_heads % self.number_rep_kv:
                raise ValueError("number_rep_kv must be a positive divisor of num_attention_heads.")
            self.num_key_value_heads = self.num_attention_heads // self.number_rep_kv
        self._resolve_head_dim(falsy_fallback=True)
        self._resolve_layer_types(pattern="sliding")


__all__ = ["MixtralConfig"]
