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
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import MoEDecoderConfig

DEEPSEEK_V4_LAYER_TYPES = (
    "sliding_attention",
    "compressed_sparse_attention",
    "heavily_compressed_attention",
)

_COMPRESS_RATIO_TO_LAYER_TYPE = {
    0: "sliding_attention",
    4: "compressed_sparse_attention",
    128: "heavily_compressed_attention",
}

DEEPSEEK_V4_MLP_LAYER_TYPES = ("hash_moe", "moe")


@register_config("deepseek_v4")
class DeepseekV4Config(MoEDecoderConfig):
    """Configuration for DeepSeek-V4 (mHC, CSA/HCA sparse attention, Hash/MoE)."""

    model_type = "deepseek_v4"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    attribute_map: tp.ClassVar = {
        "num_local_experts": "n_routed_experts",
        "intermediate_size": "moe_intermediate_size",
    }
    _rope_type_labels: tp.ClassVar[tuple[str, ...]] = ("main", "compress")
    _default_compress_rates: tp.ClassVar = {
        "compressed_sparse_attention": 4,
        "heavily_compressed_attention": 128,
    }
    _default_num_hash_layers: tp.ClassVar[int] = 3
    _default_partial_rotary_factor: tp.ClassVar[float] = 64 / 512

    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "intermediate_size",
            "rope_scaling",
            "num_experts",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=129280,
        moe_intermediate_size=2048,
        num_hidden_layers=43,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        q_lora_rank=1024,
        num_experts_per_tok=6,
        n_routed_experts=256,
        n_shared_experts=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        max_position_embeddings=1048576,
        compress_rates=None,
        compress_rope_theta=160000.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1.0e-6,
        hc_use_fused_coefficients=None,
        mlp_layer_types=None,
        swiglu_limit=10.0,
        sliding_window=128,
        o_groups=8,
        o_lora_rank=1024,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=512,
        num_nextn_predict_layers=1,
        router_jitter_noise=0.0,
        bos_token_id=0,
        eos_token_id=1,
        rope_parameters=None,
        partial_rotary_factor=None,
        compress_ratios=None,
        compress_rate_csa=None,
        compress_rate_hca=None,
        num_hash_layers=None,
        qk_rope_head_dim=None,
        indexer_aux_loss_coef=0.0,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        del kwargs
        coef = float(params["indexer_aux_loss_coef"])
        if not coef >= 0.0:
            raise ValueError(f"indexer_aux_loss_coef must be >= 0; got {params['indexer_aux_loss_coef']}.")
        params["indexer_aux_loss_coef"] = coef

        n = params["num_hidden_layers"]
        compress_ratios = params.pop("compress_ratios")
        compress_rate_csa = params.pop("compress_rate_csa")
        compress_rate_hca = params.pop("compress_rate_hca")
        num_hash_layers = params.pop("num_hash_layers")

        rates = dict(self._default_compress_rates if params["compress_rates"] is None else params["compress_rates"])
        if compress_rate_csa is not None:
            rates["compressed_sparse_attention"] = compress_rate_csa
        if compress_rate_hca is not None:
            rates["heavily_compressed_attention"] = compress_rate_hca
        params["compress_rates"] = rates

        layer_types = params.pop("layer_types")
        if layer_types is None and compress_ratios is not None:
            layer_types = [_COMPRESS_RATIO_TO_LAYER_TYPE[r] for r in compress_ratios]
        if layer_types is None:
            interleave = [
                "compressed_sparse_attention" if i % 2 else "heavily_compressed_attention" for i in range(max(n - 2, 0))
            ]
            layer_types = ["heavily_compressed_attention"] * min(n, 2) + interleave
        self._pending_layer_types = list(layer_types[:n])

        mlp_layer_types = params.pop("mlp_layer_types")
        if mlp_layer_types is None:
            n_hash = self._default_num_hash_layers if num_hash_layers is None else num_hash_layers
            mlp_layer_types = ["hash_moe"] * min(n, n_hash) + ["moe"] * max(0, n - n_hash)
        self._pending_mlp_layer_types = list(mlp_layer_types[:n])

        head_dim = params["head_dim"]
        prf = params["partial_rotary_factor"]
        qk_rope_head_dim = params["qk_rope_head_dim"]
        if prf is None:
            prf = qk_rope_head_dim / head_dim if qk_rope_head_dim is not None else self._default_partial_rotary_factor
        params["partial_rotary_factor"] = prf
        params["qk_rope_head_dim"] = int(head_dim * prf)

        rp = dict(params["rope_parameters"] or {})
        if isinstance(rp.get("main"), dict) and isinstance(rp.get("compress"), dict):
            rope_parameters = {"main": dict(rp["main"]), "compress": dict(rp["compress"])}
        else:
            yarn = {k: v for k, v in rp.items() if k not in ("main", "compress")}
            main = {"rope_type": "default", "rope_theta": params["rope_theta"], "partial_rotary_factor": prf}
            compress = {**yarn, "rope_theta": params["compress_rope_theta"], "partial_rotary_factor": prf}
            compress.setdefault("rope_type", compress.get("type", "default"))
            if compress["rope_type"] == "yarn":
                compress.setdefault("attention_factor", 1.0)
            rope_parameters = {"main": main, "compress": compress}
        self._v4_rope_parameters = {k: dict(v) for k, v in rope_parameters.items()}
        params["rope_parameters"] = rope_parameters

    def _post_super_init(self) -> None:
        self.layer_types = self._pending_layer_types
        self.mlp_layer_types = self._pending_mlp_layer_types
        del self._pending_layer_types
        del self._pending_mlp_layer_types
        self.validate_layer_type()

    def validate_rope(self) -> None:
        """Validate nested ``main`` and ``compress`` RoPE parameter tables."""
        rope_parameters_dict = getattr(self, "rope_parameters", None) or {}
        ignore_keys = getattr(self, "ignore_keys_at_rope_validation", None)
        for label in self._rope_type_labels:
            rope_parameters = rope_parameters_dict.get(label)
            if not isinstance(rope_parameters, dict):
                continue
            rope_type = rope_parameters.get("rope_type", rope_parameters.get("type", "default"))
            rope_parameters["rope_type"] = rope_type
            validation_fn = getattr(self, f"_validate_{rope_type}_rope_parameters", None)
            if validation_fn is None:
                continue
            self.rope_parameters = rope_parameters
            try:
                validation_fn(rope_parameters, ignore_keys=ignore_keys)
            finally:
                self.rope_parameters = rope_parameters_dict

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` and ``mlp_layer_types`` lengths and entries."""
        num_hidden_layers = getattr(self, "num_hidden_layers", None)
        if num_hidden_layers is None:
            return
        for name, types, allowed in (
            ("layer_types", getattr(self, "layer_types", None), DEEPSEEK_V4_LAYER_TYPES),
            ("mlp_layer_types", getattr(self, "mlp_layer_types", None), DEEPSEEK_V4_MLP_LAYER_TYPES),
        ):
            if types is None:
                continue
            if len(types) != num_hidden_layers:
                raise ValueError(f"`num_hidden_layers` ({num_hidden_layers}) must equal `len({name})` ({len(types)}).")
            bad = [t for t in types if t not in allowed]
            if bad:
                raise ValueError(f"`{name}` entries must be one of {allowed} for DeepSeek-V4; got {bad}.")

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return sliding-window mask details for all layers."""
        return {
            layer_idx: AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window, chunks=None)
            for layer_idx in range(self.num_hidden_layers)
        }

    def rope_parameters_for_label(self, label: str) -> dict:
        """Return RoPE parameters for the given label (``"main"`` or ``"compress"``)."""
        private = getattr(self, "_v4_rope_parameters", None)
        if isinstance(private, dict) and isinstance(private.get(label), dict):
            return private[label]
        sub = (getattr(self, "rope_parameters", None) or {}).get(label)
        if isinstance(sub, dict):
            return sub
        raise KeyError(f"DeepSeek-V4 rope parameters for label {label!r} not found.")

    v4_rope_params = rope_parameters_for_label


__all__ = ["DEEPSEEK_V4_LAYER_TYPES", "DEEPSEEK_V4_MLP_LAYER_TYPES", "DeepseekV4Config"]
