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

from __future__ import annotations

import copy
import typing as tp

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig

_VALID_LAYER_TYPES: tp.Final[frozenset[str]] = frozenset({"sliding_attention", "full_attention"})
_VALID_MLP_LAYER_TYPES: tp.Final[frozenset[str]] = frozenset({"dense", "sparse"})


def _normalize_rope_parameters(
    rope_parameters: dict[str, tp.Any] | None,
    *,
    rope_theta: float,
    rope_scaling: dict[str, tp.Any] | None = None,
) -> tuple[dict[str, dict[str, tp.Any] | None], float]:
    resolved_theta = float(rope_theta)
    if rope_parameters is None:
        sliding_params: dict[str, tp.Any] = {"rope_type": "default", "rope_theta": resolved_theta}
        if rope_scaling is not None:
            scaling_copy = dict(rope_scaling)
            if "type" in scaling_copy and "rope_type" not in scaling_copy:
                scaling_copy["rope_type"] = scaling_copy["type"]
            sliding_params.update(scaling_copy)
            if "rope_theta" in sliding_params:
                resolved_theta = float(sliding_params["rope_theta"])
        return {"sliding_attention": sliding_params, "full_attention": None}, resolved_theta

    raw = copy.deepcopy(dict(rope_parameters))
    if "sliding_attention" in raw or "full_attention" in raw:
        sliding = raw.get("sliding_attention")
        if isinstance(sliding, dict):
            sliding = dict(sliding)
            if "type" in sliding and "rope_type" not in sliding:
                sliding["rope_type"] = sliding["type"]
            sliding.setdefault("rope_type", "default")
            sliding.setdefault("rope_theta", resolved_theta)
            resolved_theta = float(sliding["rope_theta"])
        full = raw.get("full_attention")
        if isinstance(full, dict):
            full = dict(full)
            if "type" in full and "rope_type" not in full:
                full["rope_type"] = full["type"]
            full.setdefault("rope_type", "default")
            full.setdefault("rope_theta", resolved_theta)
        return {"sliding_attention": sliding, "full_attention": full}, resolved_theta

    if "type" in raw and "rope_type" not in raw:
        raw["rope_type"] = raw["type"]
    raw.setdefault("rope_type", "default")
    raw.setdefault("rope_theta", resolved_theta)
    resolved_theta = float(raw["rope_theta"])
    return {"sliding_attention": raw, "full_attention": None}, resolved_theta


@register_config("ergo")
class ErgoConfig(MoEDecoderConfig):
    """Configuration for Ergo hybrid local-RoPE / global-NoPE MoE models."""

    model_type: str = "ergo"
    attribute_map: tp.ClassVar[dict[str, str]] = {"local_attention_window": "sliding_window"}
    keys_to_ignore_at_inference: tp.ClassVar[list[str]] = ["past_key_value", "past_key_values"]
    default_theta: tp.ClassVar[float] = 1_000_000.0
    per_layer_rope_parameters: tp.ClassVar[bool] = True

    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "norm_topk_prob", "decoder_sparse_step", "mlp_only_layers"),
        vocab_size=262144,
        hidden_size=8192,
        num_hidden_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        first_dense_intermediate_size=32768,
        num_dense_blocks=1,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        intermediate_size=None,
        num_experts=256,
        num_experts_per_tok=8,
        moe_routed_scaling_factor=8**0.5,
        moe_expert_output_rms_norm=True,
        moe_routing_method="sigmoid_topk",
        moe_load_balance_strategy="deepseek",
        moe_latent_size=0,
        model_flavor=None,
        source_tp_size=1,
        max_position_embeddings=524288,
        rms_norm_eps=1e-12,
        rope_theta=1_000_000.0,
        rope_parameters=None,
        global_attention_every_n_layers=4,
        global_attention_scale=None,
        mlp_layer_types=None,
        hidden_act="relu2",
        router_aux_loss_coef=0.0,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        local_window_alias = kwargs.pop("local_attention_window", None)
        sw = params["sliding_window"]
        sw = (512 if local_window_alias is None else int(local_window_alias)) if sw is None else int(sw)

        n_layers = int(params["num_hidden_layers"])
        n_heads = int(params["num_attention_heads"])
        if n_layers <= 0:
            raise ValueError(f"`num_hidden_layers` must be positive, got {params['num_hidden_layers']}.")
        if n_heads <= 0:
            raise ValueError(f"`num_attention_heads` must be positive, got {params['num_attention_heads']}.")
        n_kv = n_heads if params["num_key_value_heads"] is None else int(params["num_key_value_heads"])
        if n_kv <= 0 or n_heads % n_kv != 0:
            raise ValueError(f"`num_attention_heads` ({n_heads}) must be divisible by `num_key_value_heads` ({n_kv}).")

        hidden_size = int(params["hidden_size"])
        if params["head_dim"] is None:
            if hidden_size % n_heads != 0:
                raise ValueError(
                    f"`hidden_size` ({hidden_size}) must be divisible by `num_attention_heads` ({n_heads}) "
                    "when `head_dim` is omitted."
                )
            head_dim = hidden_size // n_heads
        else:
            head_dim = int(params["head_dim"])
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"`head_dim` must be a positive even integer, got {head_dim}.")

        every_n = int(params["global_attention_every_n_layers"])
        if every_n <= 0:
            raise ValueError(f"`global_attention_every_n_layers` must be positive, got {every_n}.")
        ga_scale = params["global_attention_scale"]
        if ga_scale is not None and float(ga_scale) <= 0.0:
            raise ValueError(f"`global_attention_scale` must be positive when set, got {ga_scale}.")
        n_dense = int(params["num_dense_blocks"])
        if n_dense < 0:
            raise ValueError(f"`num_dense_blocks` must be non-negative, got {n_dense}.")
        if sw <= 0:
            raise ValueError(f"`sliding_window` must be positive, got {sw}.")

        layer_types = params["layer_types"]
        resolved_lt = (
            ["sliding_attention" if (i + 1) % every_n else "full_attention" for i in range(n_layers)]
            if layer_types is None
            else list(layer_types)
        )
        mlp_lt = params["mlp_layer_types"]
        resolved_mlp = (
            ["dense" if i < n_dense else "sparse" for i in range(n_layers)] if mlp_lt is None else list(mlp_lt)
        )
        num_experts = int(params["num_experts"])
        topk = int(params["num_experts_per_tok"])
        if "sparse" in resolved_mlp:
            if num_experts <= 0:
                raise ValueError(f"`num_experts` must be positive, got {num_experts}.")
            if not 0 < topk <= num_experts:
                raise ValueError(f"`num_experts_per_tok` ({topk}) must be in [1, num_experts ({num_experts})].")

        rope_parameters = params.pop("rope_parameters")
        normalized_rope, resolved_theta = _normalize_rope_parameters(
            rope_parameters, rope_theta=float(params["rope_theta"]), rope_scaling=params["rope_scaling"]
        )
        self._pending_rope_parameters = normalized_rope
        self._pending_layer_types = resolved_lt
        self._pending_mlp_layer_types = resolved_mlp

        moe_inter = int(params["moe_intermediate_size"])
        params.update(
            vocab_size=int(params["vocab_size"]),
            hidden_size=hidden_size,
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            first_dense_intermediate_size=int(params["first_dense_intermediate_size"]),
            num_dense_blocks=n_dense,
            moe_intermediate_size=moe_inter,
            shared_intermediate_size=int(params["shared_intermediate_size"]),
            intermediate_size=int(moe_inter if params["intermediate_size"] is None else params["intermediate_size"]),
            num_experts=num_experts,
            num_experts_per_tok=topk,
            moe_routed_scaling_factor=float(params["moe_routed_scaling_factor"]),
            moe_expert_output_rms_norm=bool(params["moe_expert_output_rms_norm"]),
            moe_routing_method=str(params["moe_routing_method"]),
            moe_load_balance_strategy=str(params["moe_load_balance_strategy"]),
            moe_latent_size=0 if params["moe_latent_size"] is None else int(params["moe_latent_size"]),
            source_tp_size=int(params["source_tp_size"]),
            max_position_embeddings=int(params["max_position_embeddings"]),
            initializer_range=float(params["initializer_range"]),
            rms_norm_eps=float(params["rms_norm_eps"]),
            use_cache=bool(params["use_cache"]),
            rope_theta=float(resolved_theta),
            rope_scaling=None if params["rope_scaling"] is None else dict(params["rope_scaling"]),
            sliding_window=sw,
            global_attention_every_n_layers=every_n,
            global_attention_scale=None if ga_scale is None else float(ga_scale),
            attention_bias=bool(params["attention_bias"]),
            attention_dropout=float(params["attention_dropout"]),
            hidden_act=str(params["hidden_act"]),
            output_router_logits=bool(params["output_router_logits"]),
            router_aux_loss_coef=float(params["router_aux_loss_coef"]),
            tie_word_embeddings=bool(params["tie_word_embeddings"]),
            layer_types=resolved_lt,
            mlp_layer_types=resolved_mlp,
        )

    def _finalize_config(self) -> None:
        self.validate_layer_type()

    def _post_super_init(self) -> None:
        self.layer_types = self._pending_layer_types
        self.mlp_layer_types = self._pending_mlp_layer_types
        object.__setattr__(self, "rope_parameters", self._pending_rope_parameters)
        del self._pending_layer_types
        del self._pending_mlp_layer_types
        del self._pending_rope_parameters
        self.validate_layer_type()

    def __setattr__(self, key: str, value: tp.Any) -> None:
        if key == "rope_theta" and value is not None:
            rope_params = self.__dict__.get("rope_parameters")
            if isinstance(rope_params, dict) and isinstance(rope_params.get("sliding_attention"), dict):
                object.__setattr__(
                    self,
                    "rope_parameters",
                    {
                        **rope_params,
                        "sliding_attention": {**rope_params["sliding_attention"], "rope_theta": float(value)},
                    },
                )
        super().__setattr__(key, value)

    def _backfill_rope_parameters(self) -> None:
        rope_theta = getattr(self, "rope_theta", self.default_theta)
        rope_parameters = self.__dict__.get("rope_parameters")
        rope_scaling = self.__dict__.get("rope_scaling")
        normalized, resolved_theta = _normalize_rope_parameters(
            rope_parameters if isinstance(rope_parameters, dict) and rope_parameters else None,
            rope_theta=float(self.default_theta if rope_theta is None else rope_theta),
            rope_scaling=rope_scaling if isinstance(rope_scaling, dict) else None,
        )
        object.__setattr__(self, "rope_parameters", normalized)
        object.__setattr__(self, "rope_theta", resolved_theta)

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` and ``mlp_layer_types`` lengths and entries."""
        for name, allowed in (("layer_types", _VALID_LAYER_TYPES), ("mlp_layer_types", _VALID_MLP_LAYER_TYPES)):
            types = getattr(self, name, None)
            if types is None:
                continue
            if not isinstance(types, list) or len(types) != self.num_hidden_layers:
                raise ValueError(
                    f"`{name}` must be a list of length `num_hidden_layers` ({self.num_hidden_layers}), "
                    f"got {len(types) if isinstance(types, list) else type(types).__name__}."
                )
            bad = [t for t in types if t not in allowed]
            if bad:
                raise ValueError(f"`{name}` entries must be in {sorted(allowed)}, got {bad}.")

    @property
    def n_routed_experts(self) -> int:
        return self.num_experts

    @n_routed_experts.setter
    def n_routed_experts(self, value: int) -> None:
        self.num_experts = int(value)

    def is_sliding_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "sliding_attention"

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    def is_dense_mlp_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "dense"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "sparse"

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer mask details with window size only on sliding layers."""
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx, layer_type in enumerate(self.layer_types):
                mapping[layer_idx] = AttnMaskDetail(
                    mask_type=AttnMaskType.from_hf(layer_type),
                    size=self.sliding_window if layer_type == "sliding_attention" else None,
                )
        return self._apply_loop_mask_details(mapping) or {}


__all__ = ["ErgoConfig"]
