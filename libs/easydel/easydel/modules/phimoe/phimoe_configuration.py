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


@register_config("phimoe")
class PhiMoeConfig(MoEDecoderConfig):
    """Configuration for Microsoft Phi-MoE models."""

    model_type: str = "phimoe"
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
        vocab_size=32064,
        intermediate_size=6400,
        num_key_value_heads=8,
        max_position_embeddings=4096 * 32,
        rms_norm_eps=1e-5,
        rope_theta=1e6,
        num_local_experts=16,
        router_jitter_noise=0.01,
        input_jitter_noise=0.0,
        embd_pdrop=0.0,
        lm_head_bias=False,
        bits=None,
        gradient_checkpointing=EasyDeLGradientCheckPointers.NONE,
    )

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim(falsy_fallback=True)
        self._rope_scaling_validation()
        if self.rope_scaling is not None and "original_max_position_embeddings" in self.rope_scaling:
            self.original_max_position_embeddings = self.rope_scaling["original_max_position_embeddings"]
        self._resolve_layer_types(pattern="sliding")

    def _rope_scaling_validation(self) -> None:
        if self.rope_scaling is None:
            return
        rope_scaling_type = self.rope_scaling.get("type", self.rope_scaling.get("rope_type"))
        if rope_scaling_type in (None, "default"):
            self.rope_scaling = None
            return
        required_keys = {
            "type",
            "short_factor",
            "long_factor",
            "short_mscale",
            "long_mscale",
            "original_max_position_embeddings",
        }
        if not isinstance(self.rope_scaling, dict) or not required_keys.issubset(self.rope_scaling.keys()):
            raise ValueError(
                "`rope_scaling` must be a dictionary with three fields, `type`, `short_factor`, `long_factor`, "
                f"`short_mscale`, `long_mscale` and `original_max_position_embeddings`, got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type")
        short_factor = self.rope_scaling.get("short_factor")
        long_factor = self.rope_scaling.get("long_factor")
        short_mscale = self.rope_scaling.get("short_mscale")
        long_mscale = self.rope_scaling.get("long_mscale")
        orig_max_pos = self.rope_scaling.get("original_max_position_embeddings")
        if rope_scaling_type != "longrope":
            raise ValueError(f"`rope_scaling`'s type field must be one of ['longrope'], got {rope_scaling_type}")
        for field_name, factors in (("short_factor", short_factor), ("long_factor", long_factor)):
            if not (isinstance(factors, list) and all(isinstance(x, int | float) for x in factors)):
                raise ValueError(f"`rope_scaling`'s {field_name} field must be a list of numbers, got {factors}")
            if len(factors) != self.head_dim // 2:
                raise ValueError(
                    f"`rope_scaling`'s {field_name} field must have length {self.head_dim // 2}, got {len(factors)}"
                )
        if not isinstance(short_mscale, int | float):
            raise ValueError(f"`rope_scaling`'s short_mscale field must be a number, got {short_mscale}")
        if not isinstance(long_mscale, int | float):
            raise ValueError(f"`rope_scaling`'s long_mscale field must be a number, got {long_mscale}")
        if not isinstance(orig_max_pos, int):
            raise ValueError(
                f"`rope_scaling`'s original_max_position_embeddings field must be an integer, got {orig_max_pos}"
            )


__all__ = ["PhiMoeConfig"]
