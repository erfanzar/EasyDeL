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
from collections.abc import Mapping

from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig

_CANONICAL_LAYER_TYPES: tp.Final[frozenset[str]] = frozenset({"linear_attention", "indexed_attention"})
_LAYER_TYPE_ALIASES: tp.Final[dict[str, str]] = {
    "linear_attention": "linear_attention",
    "indexed_attention": "indexed_attention",
    "full_attention": "indexed_attention",
    "qwen_sparse_attention": "indexed_attention",
}
_VALID_OUTPUT_GATE_TYPES: tp.Final[frozenset[str]] = frozenset({"sigmoid", "silu"})
_VALID_NGRAM_SHARDING_AXES: tp.Final[frozenset[str]] = frozenset({"dp", "fsdp", "ep", "tp", "sp"})
_QSA_FIELDS: tp.Final[tuple[str, ...]] = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)
_DEFAULT_ROPE_THETA: tp.Final[float] = 10000000.0
_DEFAULT_PARTIAL_ROTARY_FACTOR: tp.Final[float] = 0.25


@register_config("qwen4_moe_vision")
class Qwen4MoeVisionConfig(VisionEncoderConfig):
    """Configuration for the Qwen4-MoE vision encoder."""

    model_type = "qwen4_moe_vision"
    default_rope_type = "axial"
    base_config_key = "vision_config"
    attribute_map: tp.ClassVar = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=(
            "num_hidden_layers",
            "num_attention_heads",
            "num_channels",
            "image_size",
            "layer_norm_eps",
            "attention_dropout",
        ),
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=2048,
        num_position_embeddings=2304,
        rope_parameters=None,
        deepstack_visual_indexes=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = params.pop("rope_parameters")
        if rope_parameters is not None:
            kwargs["rope_parameters"] = dict(rope_parameters)

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads
        self.deepstack_visual_indexes = (
            [] if self.deepstack_visual_indexes is None else list(self.deepstack_visual_indexes)
        )
        self.embed_dim = self.hidden_size


@register_config("qwen4_moe_text")
class Qwen4MoeTextConfig(MoEDecoderConfig):
    """Configuration for the Qwen4-MoE hybrid GDN + indexed-attention + PLE + mHC MoE text decoder."""

    model_type = "qwen4_moe_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    ignore_keys_at_rope_validation: tp.ClassVar[set[str]] = {"mrope_section", "mrope_interleaved"}
    _direct_assign_keys = frozenset({"use_scan_mlp", "scan_mlp_chunk_size"})
    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window", "rope_scaling", "decoder_sparse_step"),
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        max_position_embeddings=32768,
        bos_token_id=None,
        eos_token_id=None,
        rope_theta=None,
        partial_rotary_factor=None,
        rope_parameters=None,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        mamba_ssm_dtype="float32",
        linear_attention_separate_proj=True,
        linear_attention_merged_split_proj=False,
        use_grouped_gdr_prefill=True,
        use_ragged_gdr=True,
        ragged_gdr_chunk_size=64,
        force_recurrent_scan_prefill=False,
        recurrent_scan_prefill_max_seq_len=64,
        force_dp_recurrent_scan_prefill=False,
        dp_recurrent_scan_prefill_max_seq_len=64,
        attn_output_gate=True,
        use_scan_mlp=False,
        scan_mlp_chunk_size=1024,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_aux_loss_coef=0.0,
        hc_count=4,
        hc_lowrank=320,
        ple_layer_ids=None,
        ple_embed_dim=None,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        make_ngram_vocab_size_divisible_by=128,
        seed=1234,
        split_ngram_parts=512,
        ngram_table_dtype=None,
        ngram_sharding_axis="tp",
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts_per_tok=10,
        num_experts=512,
        norm_topk_prob=True,
        intermediate_size=None,
        output_gate_type=None,
        num_mtp_layers=None,
        mtp_layer_types=None,
        mtp=None,
        mtp_num_hidden_layers=None,
        mtp_use_dedicated_embeddings=False,
        mtp_loss_coef=0.3,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["intermediate_size"] is None:
            params["intermediate_size"] = 4 * params["hidden_size"]

        rope_scaling = kwargs.pop("rope_scaling", None)
        rope_parameters = params.pop("rope_parameters")
        if rope_parameters is None and isinstance(rope_scaling, Mapping):
            rope_parameters = dict(rope_scaling)

        rope_theta = params["rope_theta"]
        prf = params["partial_rotary_factor"]
        if rope_parameters is None:
            resolved_theta = _DEFAULT_ROPE_THETA if rope_theta is None else float(rope_theta)
            resolved_prf = _DEFAULT_PARTIAL_ROTARY_FACTOR if prf is None else float(prf)
            resolved_rp: dict[str, tp.Any] = {
                "rope_type": "default",
                "rope_theta": resolved_theta,
                "partial_rotary_factor": resolved_prf,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            }
        else:
            resolved_rp = dict(rope_parameters)
            if "rope_type" not in resolved_rp:
                resolved_rp["rope_type"] = resolved_rp.pop("type", "default")
            if rope_theta is not None:
                resolved_theta = float(rope_theta)
            elif resolved_rp.get("rope_theta") is not None:
                resolved_theta = float(resolved_rp["rope_theta"])
            else:
                resolved_theta = _DEFAULT_ROPE_THETA
            resolved_rp["rope_theta"] = resolved_theta
            if prf is not None:
                resolved_prf = float(prf)
            elif resolved_rp.get("partial_rotary_factor") is not None:
                resolved_prf = float(resolved_rp["partial_rotary_factor"])
            else:
                resolved_prf = 1.0
            resolved_rp["partial_rotary_factor"] = resolved_prf

        params["rope_theta"] = resolved_theta
        params["partial_rotary_factor"] = resolved_prf
        kwargs["rope_theta"] = resolved_theta
        kwargs["partial_rotary_factor"] = resolved_prf
        kwargs["rope_parameters"] = resolved_rp

        fai = params["full_attention_interval"]
        if fai <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {fai}.")
        n = params["num_hidden_layers"]
        layer_types = params.pop("layer_types")
        if layer_types is None:
            self._pending_layer_types = ["linear_attention" if (i + 1) % fai else "indexed_attention" for i in range(n)]
        else:
            self._pending_layer_types = [_LAYER_TYPE_ALIASES.get(lt, lt) for lt in layer_types]

        if params["linear_attention_separate_proj"] and params["linear_attention_merged_split_proj"]:
            raise ValueError("linear_attention_separate_proj and linear_attention_merged_split_proj are exclusive.")
        params["use_grouped_gdr_prefill"] = bool(params["use_grouped_gdr_prefill"])
        params["attn_output_gate"] = bool(params["attn_output_gate"])

        if not float(params["indexer_aux_loss_coef"]) >= 0.0:
            raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {params['indexer_aux_loss_coef']}.")
        params["indexer_aux_loss_coef"] = float(params["indexer_aux_loss_coef"])

        ple_ids = [] if params["ple_layer_ids"] is None else sorted(set(params["ple_layer_ids"]))
        params["ple_layer_ids"] = ple_ids
        if params["ple_embed_dim"] is None:
            params["ple_embed_dim"] = params["hidden_size"]
        if params["ngram_sharding_axis"] not in _VALID_NGRAM_SHARDING_AXES:
            raise ValueError(
                f"ngram_sharding_axis must be one of {sorted(_VALID_NGRAM_SHARDING_AXES)}, "
                f"got {params['ngram_sharding_axis']!r}."
            )
        self.number_of_conv_states = 3 if ple_ids else 1
        params["mlp_only_layers"] = [] if params["mlp_only_layers"] is None else list(params["mlp_only_layers"])

        mtp = params["mtp"]
        if mtp is not None and not isinstance(mtp, Mapping):
            raise TypeError(f"mtp must be a mapping or None, got {type(mtp).__name__}.")
        mtp_copy = None if mtp is None else dict(mtp)
        params["mtp"] = mtp_copy

        num_mtp = params["num_mtp_layers"]
        mtp_nhl = params["mtp_num_hidden_layers"]
        if num_mtp is not None and int(num_mtp) < 0:
            raise ValueError(f"num_mtp_layers must be non-negative, got {num_mtp}.")
        if mtp_nhl is not None and int(mtp_nhl) < 0:
            raise ValueError(f"mtp_num_hidden_layers must be non-negative, got {mtp_nhl}.")

        if num_mtp is None:
            if mtp_nhl is not None and int(mtp_nhl) > 0:
                resolved_num_mtp: int | None = int(mtp_nhl)
            elif mtp_copy is not None and mtp_copy.get("num_hidden_layers") is not None:
                resolved_num_mtp = int(mtp_copy["num_hidden_layers"])
            else:
                resolved_num_mtp = None
        else:
            resolved_num_mtp = int(num_mtp)
        params["num_mtp_layers"] = resolved_num_mtp
        params["mtp_num_hidden_layers"] = int(resolved_num_mtp or 0)

        raw_mtp_lt = params["mtp_layer_types"]
        if resolved_num_mtp and raw_mtp_lt is None:
            from_mtp = None if mtp_copy is None else mtp_copy.get("layer_types")
            raw_mtp_lt = ["indexed_attention"] * resolved_num_mtp if from_mtp is None else list(from_mtp)
        params["mtp_layer_types"] = (
            [_LAYER_TYPE_ALIASES.get(lt, lt) for lt in raw_mtp_lt] if raw_mtp_lt is not None else None
        )
        params["mtp_use_dedicated_embeddings"] = bool(params["mtp_use_dedicated_embeddings"])
        if not float(params["mtp_loss_coef"]) >= 0.0:
            raise ValueError(f"mtp_loss_coef must be non-negative, got {params['mtp_loss_coef']}.")
        params["mtp_loss_coef"] = float(params["mtp_loss_coef"])

    def _post_super_init(self) -> None:
        self.layer_types = self._pending_layer_types
        del self._pending_layer_types
        self.validate_layer_type()
        self.validate_architecture()

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` and ``mtp_layer_types`` for Qwen4-MoE."""
        layer_types = getattr(self, "layer_types", None)
        if layer_types is not None:
            if len(layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"layer_types length must equal num_hidden_layers ({self.num_hidden_layers}), "
                    f"got {len(layer_types)}."
                )
            unsupported = sorted(set(layer_types) - _CANONICAL_LAYER_TYPES)
            if unsupported:
                raise ValueError(
                    f"The `layer_types` entries must be in {sorted(_CANONICAL_LAYER_TYPES)} "
                    f"for Qwen4-MoE, got unsupported types {unsupported}."
                )
        mtp_layer_types = getattr(self, "mtp_layer_types", None)
        if mtp_layer_types is not None:
            unsupported_mtp = sorted(set(mtp_layer_types) - _CANONICAL_LAYER_TYPES)
            if unsupported_mtp:
                raise ValueError(
                    f"The `mtp_layer_types` entries must be in {sorted(_CANONICAL_LAYER_TYPES)} "
                    f"for Qwen4-MoE, got unsupported types {unsupported_mtp}."
                )
            expected_mtp = int(self.num_mtp_layers or 0)
            if len(mtp_layer_types) != expected_mtp:
                raise ValueError(
                    f"mtp_layer_types length must equal num_mtp_layers ({expected_mtp}), got {len(mtp_layer_types)}."
                )

    def validate_architecture(self) -> None:
        """Validate MoE, mHC, QSA indexer, and PLE n-gram invariants."""
        self.validate_layer_type()
        output_gate = self.resolved_output_gate_type
        if output_gate not in _VALID_OUTPUT_GATE_TYPES:
            raise ValueError(
                f"Unsupported Qwen4-MoE output gate activation: {output_gate!r}. "
                f"Expected one of {sorted(_VALID_OUTPUT_GATE_TYPES)}."
            )
        if self.hc_count <= 1:
            raise ValueError(f"Qwen4-MoE requires hc_count > 1, got {self.hc_count}.")
        if self.hc_lowrank <= 0:
            raise ValueError(f"Qwen4-MoE requires hc_lowrank > 0, got {self.hc_lowrank}.")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {self.num_experts}.")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError(
                f"num_experts_per_tok must be in [1, num_experts], got {self.num_experts_per_tok} and {self.num_experts}."
            )
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size and shared_expert_intermediate_size must be > 0.")
        if self.num_mtp_layers is not None and self.num_mtp_layers < 0:
            raise ValueError(f"num_mtp_layers must be non-negative, got {self.num_mtp_layers}.")

        qsa_values = {name: getattr(self, name) for name in _QSA_FIELDS}
        if any(value is not None for value in qsa_values.values()):
            missing = [name for name, value in qsa_values.items() if value is None]
            if missing:
                raise ValueError(f"QSA config is missing required fields: {missing}.")
            if any(value <= 0 for value in qsa_values.values()):
                raise ValueError(f"QSA config values must be positive: {qsa_values}.")
            if self.indexer_kv_heads != 1:
                raise ValueError("Qwen4-MoE QSA requires indexer_kv_heads=1.")
            if self.indexer_budget % self.indexer_compress_ratio != 0:
                raise ValueError("indexer_budget must be divisible by indexer_compress_ratio.")
            if self.rotary_dim > self.indexer_head_dim:
                raise ValueError(
                    f"Qwen4-MoE attention RoPE dimensions must fit the QSA index head: "
                    f"rotary_dim={self.rotary_dim}, indexer_head_dim={self.indexer_head_dim}."
                )

        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if ngram_heads <= 0 or self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    "ple_embed_dim and the total number of n-gram heads must be positive, and ple_embed_dim must be "
                    f"divisible by the number of heads: {self.ple_embed_dim} % {ngram_heads} != 0."
                )
            invalid_ple = [lid for lid in self.ple_layer_ids if lid < 1 or lid > self.num_hidden_layers]
            if invalid_ple:
                raise ValueError(
                    f"ple_layer_ids must contain one-indexed ids in [1, {self.num_hidden_layers}], got {invalid_ple}."
                )
            layer_types = getattr(self, "layer_types", None)
            if layer_types is not None:
                non_linear = [lid for lid in self.ple_layer_ids if layer_types[lid - 1] != "linear_attention"]
                if non_linear:
                    raise ValueError(
                        f"Qwen4-MoE PLE is only supported on linear_attention layers, got PLE on layers {non_linear}."
                    )
            if self.eos_token_id is None or (isinstance(self.eos_token_id, list) and not self.eos_token_id):
                raise ValueError("eos_token_id must be set when Qwen4-MoE PLE layers are enabled.")

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer FULL/LINEAR attention mask details."""
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx, layer_type in enumerate(self.layer_types):
                mask_type = AttnMaskType.FULL if layer_type == "indexed_attention" else AttnMaskType.LINEAR
                mapping[layer_idx] = AttnMaskDetail(mask_type=mask_type, size=self.max_position_embeddings)
        return self._apply_loop_mask_details(mapping) or {}

    @property
    def qsa_enabled(self) -> bool:
        return self.indexer_n_heads is not None

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_d_inner(self) -> int:
        return (
            self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def linear_d_state(self) -> int:
        return self.linear_value_head_dim

    @property
    def ple_layer_indices_0based(self) -> dict[int, int]:
        return {layer_id - 1: idx for idx, layer_id in enumerate(self.ple_layer_ids)}

    @property
    def index_group_size(self) -> int | None:
        return self.indexer_compress_ratio

    @property
    def resolved_output_gate_type(self) -> str:
        return self.output_gate_type or self.hidden_act

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "indexed_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx not in self.mlp_only_layers and self.num_experts > 0


@register_config("qwen4_moe")
class Qwen4MoeConfig(CompositeVLMConfig):
    """Configuration for Qwen4-MoE multimodal models."""

    model_type = "qwen4_moe"
    sub_configs: tp.ClassVar = {"vision_config": Qwen4MoeVisionConfig, "text_config": Qwen4MoeTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "vision_config": None,
        "text_config": None,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "language_model_only": False,
        "indexer_aux_loss_coef": None,
        "tie_word_embeddings": False,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if isinstance(params["vision_config"], Mapping):
            vd = dict(params["vision_config"])
            if vd.get("model_type") == "qwen4_moe":
                vd["model_type"] = "qwen4_moe_vision"
            vd.setdefault("model_type", "qwen4_moe_vision")
            params["vision_config"] = vd
        if isinstance(params["text_config"], Mapping):
            td = dict(params["text_config"])
            td.setdefault("model_type", "qwen4_moe_text")
            params["text_config"] = td
        super()._prepare_init(params, kwargs)
        coef = params.pop("indexer_aux_loss_coef")
        if coef is not None:
            if not float(coef) >= 0.0:
                raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {coef}.")
            params["text_config"].indexer_aux_loss_coef = float(coef)

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Delegate mask details to ``text_config``."""
        return self.text_config.get_mask_details()


__all__ = ["Qwen4MoeConfig", "Qwen4MoeTextConfig", "Qwen4MoeVisionConfig"]
