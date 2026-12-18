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

import typing as tp

from eformer.loggings import get_logger

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig

logger = get_logger(__name__)

_PATTERN_TO_BLOCK_TYPE: tp.Final[dict[str, str]] = {
    "M": "linear_attention",
    "*": "full_attention",
    "-": "mlp",
    "E": "moe",
}
_BLOCK_TYPE_TO_PATTERN: tp.Final[dict[str, str]] = {v: k for k, v in _PATTERN_TO_BLOCK_TYPE.items()}
_LEGACY_BLOCK_TYPE_ALIASES: tp.Final[dict[str, str]] = {
    "mamba": "linear_attention",
    "attention": "full_attention",
    "linear_attention": "linear_attention",
    "full_attention": "full_attention",
    "mlp": "mlp",
    "moe": "moe",
}
_VALID_CANONICAL_BLOCK_TYPES: tp.Final[frozenset[str]] = frozenset(_BLOCK_TYPE_TO_PATTERN)
_DEFAULT_LAYERS_BLOCK_TYPE: tp.Final[tuple[str, ...]] = ("linear_attention", "moe", "full_attention", "mlp")
_DEFAULT_MTP_LAYERS_BLOCK_TYPE: tp.Final[tuple[str, ...]] = ("full_attention", "moe")
_LEGACY_KWARG_ALIASES: tp.Final[dict[str, str]] = {
    "mamba_n_groups": "n_groups",
    "mamba_d_conv": "conv_kernel",
    "mamba_expand": "expand",
    "mamba_dt_min": "time_step_min",
    "mamba_dt_max": "time_step_max",
    "mamba_dt_limit": "time_step_limit",
    "mamba_dt_init_floor": "time_step_floor",
    "mamba_conv_bias": "use_conv_bias",
    "mamba_chunk_size": "chunk_size",
    "num_local_experts": "n_routed_experts",
}


def _parse_float_bound(value: tp.Any) -> float:
    return float(value["__float__"]) if isinstance(value, dict) and "__float__" in value else float(value)


def _normalize_time_step_limit(limit: tp.Sequence[tp.Any] | None) -> tuple[float, float]:
    if limit is None:
        return (0.0, float("inf"))
    if not isinstance(limit, (list, tuple)) or len(limit) != 2:
        raise ValueError(f"`time_step_limit` must be a 2-element sequence, got {limit!r}.")
    lower, upper = _parse_float_bound(limit[0]), _parse_float_bound(limit[1])
    if lower > upper:
        raise ValueError(f"`time_step_limit` lower bound ({lower}) cannot exceed upper bound ({upper}).")
    return (lower, upper)


def _pattern_to_block_types(pattern: str, *, param_name: str = "hybrid_override_pattern") -> list[str]:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"`{param_name}` must be a non-empty string, got {pattern!r}.")
    invalid = sorted({ch for ch in pattern if ch not in _PATTERN_TO_BLOCK_TYPE})
    if invalid:
        valid = ", ".join(repr(k) for k in _PATTERN_TO_BLOCK_TYPE)
        raise ValueError(f"`{param_name}` contains invalid characters {invalid}; valid characters are {valid}.")
    return [_PATTERN_TO_BLOCK_TYPE[ch] for ch in pattern]


def _normalize_block_types(block_types: tp.Sequence[str], *, param_name: str = "layers_block_type") -> list[str]:
    if not isinstance(block_types, (list, tuple)) or len(block_types) == 0:
        raise ValueError(f"`{param_name}` must be a non-empty list of strings, got {block_types!r}.")
    normalized: list[str] = []
    invalid: list[tp.Any] = []
    for entry in block_types:
        key = str(entry).lower() if isinstance(entry, str) else None
        if key is None or key not in _LEGACY_BLOCK_TYPE_ALIASES:
            invalid.append(entry)
        else:
            normalized.append(_LEGACY_BLOCK_TYPE_ALIASES[key])
    if invalid:
        raise ValueError(
            f"`{param_name}` contains invalid block types {invalid}; "
            f"expected values in {sorted(_LEGACY_BLOCK_TYPE_ALIASES)}."
        )
    return normalized


@register_config("nemotron_h")
class NemotronHConfig(MoEDecoderConfig):
    """Configuration for NVIDIA Nemotron-H hybrid Mamba-2 / Attention / MoE / MLP models."""

    model_type: str = "nemotron_h"
    attribute_map: tp.ClassVar[dict[str, str]] = {
        "layer_types": "layers_block_type",
        "num_local_experts": "n_routed_experts",
    }
    keys_to_ignore_at_inference: tp.ClassVar[list[str]] = ["past_key_values"]
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "hidden_act",
            "rms_norm_eps",
            "rope_scaling",
            "layer_types",
            "num_experts",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=131072,
        layers_block_type=None,
        num_hidden_layers=None,
        hybrid_override_pattern=None,
        num_logits_to_keep=1,
        pad_token_id=0,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=4096,
        intermediate_size=21504,
        mlp_hidden_act="relu2",
        use_mamba_kernels=True,
        ssm_state_size=128,
        mamba_num_heads=128,
        mamba_head_dim=64,
        mamba_hidden_act="silu",
        n_groups=8,
        conv_kernel=4,
        expand=2,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_limit=(0.0, float("inf")),
        time_step_floor=1e-4,
        use_conv_bias=True,
        chunk_size=128,
        mamba_proj_bias=False,
        mamba_ssm_cache_dtype="float32",
        n_routed_experts=8,
        n_shared_experts=1,
        moe_intermediate_size=7688,
        moe_shared_expert_intermediate_size=7688,
        moe_latent_size=None,
        moe_shared_expert_overlap=True,
        routed_scaling_factor=1.0,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        router_aux_loss_coef=0.0,
        num_nextn_predict_layers=0,
        mtp_layers_block_type=None,
        mtp_hybrid_override_pattern=None,
        use_bias=False,
        layer_norm_epsilon=None,
        residual_in_fp32=False,
        hidden_dropout=0.0,
        rescale_prenorm_residual=True,
        partial_rotary_factor=1.0,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for legacy_key, target_key in _LEGACY_KWARG_ALIASES.items():
            if legacy_key in kwargs:
                params[target_key] = kwargs.pop(legacy_key)

        hidden_act_alias = kwargs.pop("hidden_act", None)
        if hidden_act_alias is not None and params["mlp_hidden_act"] == "relu2":
            params["mlp_hidden_act"] = str(hidden_act_alias)

        norm_eps_alias = kwargs.pop("norm_eps", None)
        rms_norm_eps_alias = kwargs.pop("rms_norm_eps", None)
        lne = params["layer_norm_epsilon"]
        if lne is None:
            lne = (
                float(norm_eps_alias)
                if norm_eps_alias is not None
                else (float(rms_norm_eps_alias) if rms_norm_eps_alias is not None else 1e-5)
            )
        else:
            lne = float(lne)

        layers_block_type = params.pop("layers_block_type")
        hybrid_override_pattern = params.pop("hybrid_override_pattern")
        layer_types_alias = kwargs.pop("layer_types", None)
        if layers_block_type is None and layer_types_alias is not None:
            layers_block_type = layer_types_alias

        num_hidden_layers = params["num_hidden_layers"]
        if layers_block_type is not None:
            resolved_bt = _normalize_block_types(layers_block_type, param_name="layers_block_type")
        elif hybrid_override_pattern is not None:
            resolved_bt = _pattern_to_block_types(hybrid_override_pattern, param_name="hybrid_override_pattern")
        elif num_hidden_layers is not None:
            if num_hidden_layers <= 0:
                raise ValueError(f"`num_hidden_layers` must be positive, got {num_hidden_layers}.")
            cycle = ("linear_attention", "full_attention", "moe", "mlp")
            resolved_bt = [cycle[i % len(cycle)] for i in range(int(num_hidden_layers))]
        else:
            resolved_bt = list(_DEFAULT_LAYERS_BLOCK_TYPE)

        if num_hidden_layers is not None and int(num_hidden_layers) != len(resolved_bt):
            logger.warning(
                "NemotronHConfig: num_hidden_layers (%s) does not match layers_block_type length (%s); "
                "using layers_block_type length.",
                num_hidden_layers,
                len(resolved_bt),
            )

        mtp_bt = params["mtp_layers_block_type"]
        mtp_pat = params.pop("mtp_hybrid_override_pattern")
        if mtp_bt is not None:
            resolved_mtp = _normalize_block_types(mtp_bt, param_name="mtp_layers_block_type")
        elif mtp_pat is not None:
            resolved_mtp = _pattern_to_block_types(mtp_pat, param_name="mtp_hybrid_override_pattern")
        else:
            resolved_mtp = list(_DEFAULT_MTP_LAYERS_BLOCK_TYPE)

        n_heads = int(params["num_attention_heads"])
        n_kv = n_heads if params["num_key_value_heads"] is None else int(params["num_key_value_heads"])
        hidden_size = int(params["hidden_size"])
        head_dim = hidden_size // n_heads if params["head_dim"] is None else int(params["head_dim"])

        mamba_nh, mamba_hd = int(params["mamba_num_heads"]), int(params["mamba_head_dim"])
        n_groups = int(params["n_groups"])
        dt_min, dt_max = float(params["time_step_min"]), float(params["time_step_max"])
        if mamba_nh <= 0 or mamba_hd <= 0:
            raise ValueError(f"`mamba_num_heads` ({mamba_nh}) and `mamba_head_dim` ({mamba_hd}) must be positive.")
        if n_groups <= 0 or mamba_nh % n_groups != 0:
            raise ValueError(f"`mamba_num_heads` ({mamba_nh}) must be divisible by `n_groups` ({n_groups}).")
        if not 0 < dt_min <= dt_max:
            raise ValueError(f"Expected 0 < time_step_min ({dt_min}) <= time_step_max ({dt_max}).")

        n_routed = int(params["n_routed_experts"])
        n_group, topk_group, topk = int(params["n_group"]), int(params["topk_group"]), int(params["num_experts_per_tok"])
        if "moe" in resolved_bt:
            if n_group <= 0 or n_routed % n_group != 0:
                raise ValueError(f"`n_routed_experts` ({n_routed}) must be divisible by `n_group` ({n_group}).")
            if not 0 < topk_group <= n_group:
                raise ValueError(f"`topk_group` ({topk_group}) must be in [1, n_group ({n_group})].")
            if not 0 < topk <= n_routed:
                raise ValueError(f"`num_experts_per_tok` ({topk}) must be in [1, n_routed_experts ({n_routed})].")

        self._pending_layers_block_type = resolved_bt
        params.update(
            vocab_size=int(params["vocab_size"]),
            hidden_size=hidden_size,
            num_hidden_layers=len(resolved_bt),
            tie_word_embeddings=bool(params["tie_word_embeddings"]),
            use_cache=bool(params["use_cache"]),
            num_logits_to_keep=1 if params["num_logits_to_keep"] is None else int(params["num_logits_to_keep"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            max_position_embeddings=int(params["max_position_embeddings"]),
            attention_bias=bool(params["attention_bias"]),
            attention_dropout=float(params["attention_dropout"]),
            intermediate_size=int(params["intermediate_size"]),
            mlp_hidden_act=str(params["mlp_hidden_act"]),
            mlp_bias=bool(params["mlp_bias"]),
            use_mamba_kernels=bool(params["use_mamba_kernels"]),
            ssm_state_size=int(params["ssm_state_size"]),
            mamba_num_heads=mamba_nh,
            mamba_head_dim=mamba_hd,
            mamba_hidden_act=str(params["mamba_hidden_act"]),
            n_groups=n_groups,
            conv_kernel=int(params["conv_kernel"]),
            expand=int(params["expand"]),
            time_step_min=dt_min,
            time_step_max=dt_max,
            time_step_limit=_normalize_time_step_limit(params["time_step_limit"]),
            time_step_floor=float(params["time_step_floor"]),
            use_conv_bias=bool(params["use_conv_bias"]),
            chunk_size=int(params["chunk_size"]),
            mamba_proj_bias=bool(params["mamba_proj_bias"]),
            mamba_ssm_cache_dtype=str(params["mamba_ssm_cache_dtype"]),
            n_routed_experts=n_routed,
            n_shared_experts=int(params["n_shared_experts"]),
            moe_intermediate_size=int(params["moe_intermediate_size"]),
            moe_shared_expert_intermediate_size=int(params["moe_shared_expert_intermediate_size"]),
            moe_latent_size=None if params["moe_latent_size"] is None else int(params["moe_latent_size"]),
            moe_shared_expert_overlap=bool(params["moe_shared_expert_overlap"]),
            num_experts_per_tok=topk,
            routed_scaling_factor=float(params["routed_scaling_factor"]),
            n_group=n_group,
            topk_group=topk_group,
            norm_topk_prob=bool(params["norm_topk_prob"]),
            output_router_logits=bool(params["output_router_logits"]),
            router_aux_loss_coef=float(params["router_aux_loss_coef"]),
            num_nextn_predict_layers=int(params["num_nextn_predict_layers"]),
            mtp_layers_block_type=resolved_mtp,
            use_bias=bool(params["use_bias"]),
            initializer_range=float(params["initializer_range"]),
            layer_norm_epsilon=lne,
            residual_in_fp32=bool(params["residual_in_fp32"]),
            hidden_dropout=float(params["hidden_dropout"]),
            rescale_prenorm_residual=bool(params["rescale_prenorm_residual"]),
            rope_theta=float(params["rope_theta"]),
            partial_rotary_factor=float(params["partial_rotary_factor"]),
        )

    def _post_super_init(self) -> None:
        self.layers_block_type: list[str] = self._pending_layers_block_type
        del self._pending_layers_block_type
        self.validate_layer_type()

    def validate_layer_type(self) -> None:
        """Validate ``layers_block_type`` and ``mtp_layers_block_type`` entries and length."""
        for attr, check_len in (("layers_block_type", True), ("mtp_layers_block_type", False)):
            block_types = getattr(self, attr, None)
            if block_types is None:
                continue
            if not isinstance(block_types, list) or not block_types:
                raise ValueError(f"`{attr}` must be a non-empty list of strings, got {block_types!r}.")
            bad = [bt for bt in block_types if bt not in _VALID_CANONICAL_BLOCK_TYPES]
            if bad:
                raise ValueError(f"`{attr}` entries must be in {sorted(_VALID_CANONICAL_BLOCK_TYPES)}, got {bad}.")
            if check_len:
                n = getattr(self, "num_hidden_layers", None)
                if n is not None and len(block_types) != int(n):
                    raise ValueError(
                        f"`num_hidden_layers` ({n}) must match `len(layers_block_type)` ({len(block_types)})."
                    )

    @property
    def hybrid_override_pattern(self) -> str:
        return "".join(_BLOCK_TYPE_TO_PATTERN[lt] for lt in self.layers_block_type)

    @hybrid_override_pattern.setter
    def hybrid_override_pattern(self, value: str) -> None:
        self.layers_block_type = _pattern_to_block_types(value, param_name="hybrid_override_pattern")
        self.num_hidden_layers = len(self.layers_block_type)

    @property
    def mtp_hybrid_override_pattern(self) -> str:
        return "".join(_BLOCK_TYPE_TO_PATTERN[lt] for lt in self.mtp_layers_block_type)

    @mtp_hybrid_override_pattern.setter
    def mtp_hybrid_override_pattern(self, value: str) -> None:
        self.mtp_layers_block_type = _pattern_to_block_types(value, param_name="mtp_hybrid_override_pattern")

    @property
    def rms_norm_eps(self) -> float:
        return self.layer_norm_epsilon

    @rms_norm_eps.setter
    def rms_norm_eps(self, value: float) -> None:
        self.layer_norm_epsilon = float(value)

    @property
    def hidden_act(self) -> str:
        return self.mlp_hidden_act

    @hidden_act.setter
    def hidden_act(self, value: str) -> None:
        self.mlp_hidden_act = str(value)

    @property
    def mamba_intermediate_size(self) -> int:
        return int(self.mamba_num_heads) * int(self.mamba_head_dim)

    @property
    def mamba_conv_dim(self) -> int:
        return self.mamba_intermediate_size + 2 * int(self.n_groups) * int(self.ssm_state_size)

    @property
    def mamba_ssm_dtype(self) -> str:
        return self.mamba_ssm_cache_dtype

    @mamba_ssm_dtype.setter
    def mamba_ssm_dtype(self, value: str) -> None:
        self.mamba_ssm_cache_dtype = str(value)

    @property
    def moe_expert_hidden_size(self) -> int:
        return self.moe_latent_size if self.moe_latent_size is not None else self.hidden_size

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.layers_block_type[layer_idx] == "full_attention"

    def is_mamba_layer(self, layer_idx: int) -> bool:
        return self.layers_block_type[layer_idx] == "linear_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.layers_block_type[layer_idx] == "moe"

    def is_mlp_layer(self, layer_idx: int) -> bool:
        return self.layers_block_type[layer_idx] == "mlp"

    def get_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Return sliding/linear mask details when ``sliding_window`` is set, else loop mask details."""
        if self.sliding_window is not None:
            return {
                idx: (
                    AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window)
                    if block_type == "full_attention"
                    else AttnMaskDetail(mask_type=AttnMaskType.LINEAR)
                )
                for idx, block_type in enumerate(self.layers_block_type)
            }
        return self.get_loop_mask_details()


__all__ = ["NemotronHConfig"]
