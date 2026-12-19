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

from easydel.caching.hybrid import FULL_ATTENTION, KDA_LINEAR_ATTENTION
from easydel.infra.factory import register_config
from easydel.layers import RopeConfig
from easydel.modules._base.configs import MoEDecoderConfig


@register_config("kimi_linear")
class KimiLinearConfig(MoEDecoderConfig):
    """Configuration for Kimi Linear / Kimi-K3 hybrid KDA + MLA MoE models."""

    model_type = "kimi_linear"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "mlp_bias",
            "sliding_window",
            "layer_types",
            "num_experts_per_tok",
            "router_aux_loss_coef",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=163840,
        pad_token_id=0,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        num_experts=None,
        num_experts_per_token=None,
        num_shared_experts=0,
        routed_scaling_factor=1.0,
        first_k_dense_replace=0,
        moe_layer_freq=1,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_nope=True,
        num_nextn_predict_layers=0,
        linear_attn_config=None,
        max_position_embeddings=2**16,
        attn_res_block_size=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        routed_expert_hidden_size=None,
        latent_moe_use_norm=False,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        assert params["moe_router_activation_func"] in ("softmax", "sigmoid")
        attn_res = params["attn_res_block_size"]
        if attn_res is not None and (isinstance(attn_res, bool) or not isinstance(attn_res, int) or attn_res <= 0):
            raise ValueError(f"`attn_res_block_size` must be a positive integer or None; got {attn_res!r}.")

        num_hidden_layers = params["num_hidden_layers"]
        linear_attn_config = params["linear_attn_config"]
        if linear_attn_config is not None:
            if linear_attn_config.get("full_attn_layers") is None:
                raise ValueError("`linear_attn_config` must define `full_attn_layers`.")
            if linear_attn_config.get("kda_layers") is None:
                full = {int(i) for i in linear_attn_config["full_attn_layers"]}
                linear_attn_config = dict(linear_attn_config)
                linear_attn_config["kda_layers"] = [i for i in range(1, num_hidden_layers + 1) if i not in full]

        layer_types = kwargs.pop("layer_types", None)
        if layer_types is not None:
            layer_types = [KDA_LINEAR_ATTENTION if t == "linear_attention" else t for t in layer_types]
        derived_types = [
            KDA_LINEAR_ATTENTION if i + 1 in (linear_attn_config or {}).get("kda_layers", []) else FULL_ATTENTION
            for i in range(num_hidden_layers)
        ]
        if layer_types is None:
            layer_types = derived_types
        elif linear_attn_config is not None and list(layer_types) != derived_types:
            raise ValueError("`layer_types` and `linear_attn_config` describe different attention schedules.")

        if linear_attn_config is not None or KDA_LINEAR_ATTENTION in layer_types:
            merged_linear = {
                **(linear_attn_config or {}),
                "kda_layers": [i + 1 for i, kind in enumerate(layer_types) if kind == KDA_LINEAR_ATTENTION],
                "full_attn_layers": [i + 1 for i, kind in enumerate(layer_types) if kind == FULL_ATTENTION],
            }
            if "head_dim" not in merged_linear and kwargs.get("linear_head_dim") is not None:
                merged_linear["head_dim"] = kwargs["linear_head_dim"]
            if "num_heads" not in merged_linear and kwargs.get("linear_num_heads") is not None:
                merged_linear["num_heads"] = kwargs["linear_num_heads"]
            if "short_conv_kernel_size" not in merged_linear and kwargs.get("linear_conv_kernel_dim") is not None:
                merged_linear["short_conv_kernel_size"] = kwargs["linear_conv_kernel_dim"]
            linear_attn_config = merged_linear

        params["linear_attn_config"] = linear_attn_config
        self._pending_layer_types = list(layer_types)

    def _finalize_config(self) -> None:
        self._resolve_num_key_value_heads()
        self._resolve_head_dim()

    def _post_super_init(self) -> None:
        self.layer_types = self._pending_layer_types
        del self._pending_layer_types
        self.validate_layer_type()

    @property
    def is_mla(self) -> bool:
        return (
            self.q_lora_rank is not None
            or self.kv_lora_rank is not None
            or self.qk_nope_head_dim is not None
            or self.qk_rope_head_dim is not None
            or self.v_head_dim is not None
            or self.mla_use_nope is True
        )

    @property
    def is_moe(self) -> bool:
        return self.num_experts is not None

    @property
    def is_linear_attn(self) -> bool:
        return KDA_LINEAR_ATTENTION in self.layer_types

    def is_kda_layer(self, layer_idx: int) -> bool:
        return 0 <= layer_idx < self.num_hidden_layers and self.layer_types[layer_idx] == KDA_LINEAR_ATTENTION

    def is_mla_layer(self, layer_idx: int) -> bool:
        return 0 <= layer_idx < self.num_hidden_layers and self.layer_types[layer_idx] == FULL_ATTENTION

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.num_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    def validate_layer_type(self) -> None:
        """Validate Kimi ``layer_types`` length and allowed entries."""
        num_hidden_layers = getattr(self, "num_hidden_layers", None)
        layer_types = getattr(self, "layer_types", None)
        if num_hidden_layers is None or layer_types is None:
            return
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"`num_hidden_layers` ({num_hidden_layers}) must equal `len(layer_types)` ({len(layer_types)})."
            )
        allowed = (FULL_ATTENTION, KDA_LINEAR_ATTENTION)
        bad = sorted({t for t in layer_types if t not in allowed})
        if bad:
            raise ValueError(f"`layer_types` entries must be one of {allowed} for Kimi; got {bad}.")

    def get_layer_types(self) -> tuple[str, ...]:
        return tuple(self.layer_types)

    @property
    def q_head_dim(self) -> int:
        if self.qk_nope_head_dim is not None and self.qk_rope_head_dim is not None:
            return self.qk_nope_head_dim + self.qk_rope_head_dim
        return self.head_dim

    def get_rope_config(self) -> RopeConfig:
        return super()._get_rope_config()

    def _get_rope_config(self) -> RopeConfig:
        return self.get_rope_config()


__all__ = ["KimiLinearConfig"]
