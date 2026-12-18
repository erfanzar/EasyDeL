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
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig


@register_config("qwen4_exp_vision")
class Qwen4ExpVisionConfig(VisionEncoderConfig):
    """Configuration for the Qwen4-Exp vision encoder."""

    model_type = "qwen4_exp_vision"
    default_rope_type = "axial"
    base_config_key = "vision_config"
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
        out_hidden_size=2560,
        num_position_embeddings=2304,
        deepstack_visual_indexes=None,
    )

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads
        self.deepstack_visual_indexes = [] if self.deepstack_visual_indexes is None else self.deepstack_visual_indexes
        self.embed_dim = self.hidden_size


@register_config("qwen4_exp_text")
class Qwen4ExpTextConfig(MoEDecoderConfig):
    """Configuration for the Qwen4-Exp hybrid GDN + QSA + PLE + mHC MoE text decoder."""

    model_type = "qwen4_exp_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _direct_assign_keys = frozenset({"use_scan_mlp", "scan_mlp_chunk_size"})
    _default_values = MoEDecoderConfig.schema(
        _exclude=("mlp_bias", "sliding_window", "rope_scaling", "decoder_sparse_step", "mlp_only_layers"),
        vocab_size=248320,
        hidden_size=2560,
        num_hidden_layers=48,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        max_position_embeddings=262144,
        rope_theta=10000000.0,
        rope_parameters=None,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        mamba_ssm_dtype="float32",
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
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
        split_ngram_parts=128,
        ngram_table_dtype=None,
        ngram_sharding_axis="tp",
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        num_experts_per_tok=10,
        num_experts=512,
        norm_topk_prob=True,
        output_gate_type="sigmoid",
        mtp=None,
        mtp_num_hidden_layers=0,
        mtp_use_dedicated_embeddings=False,
        mtp_loss_coef=0.3,
        intermediate_size=None,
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
        bos_token_id=248044,
        eos_token_id=248044,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["intermediate_size"] is None:
            params["intermediate_size"] = 4 * params["hidden_size"]

        rope_parameters = params.pop("rope_parameters")
        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": params["rope_theta"],
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            }
        self.partial_rotary_factor = float(rope_parameters.get("partial_rotary_factor", 1.0))
        resolved_theta = float(rope_parameters.get("rope_theta", params["rope_theta"]))
        params["rope_theta"] = resolved_theta
        kwargs["rope_theta"] = resolved_theta
        kwargs["rope_parameters"] = rope_parameters

        fai = params["full_attention_interval"]
        if fai <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {fai}.")
        n = params["num_hidden_layers"]
        layer_types = params.pop("layer_types")
        if layer_types is None:
            layer_types = ["linear_attention" if (i + 1) % fai else "qwen_sparse_attention" for i in range(n)]
        else:
            layer_types = [
                "qwen_sparse_attention" if lt in ("full_attention", "indexed_attention") else lt for lt in layer_types
            ]
        if len(layer_types) != n:
            raise ValueError(f"layer_types length must equal num_hidden_layers ({n}), got {len(layer_types)}.")
        bad = sorted(set(layer_types) - {"linear_attention", "qwen_sparse_attention"})
        if bad:
            raise ValueError(f"Unsupported Qwen4-Exp layer types: {bad}.")
        self._pending_layer_types = layer_types

        if params["linear_attention_separate_proj"] and params["linear_attention_merged_split_proj"]:
            raise ValueError("linear_attention_separate_proj and linear_attention_merged_split_proj are exclusive")
        params["use_grouped_gdr_prefill"] = bool(params["use_grouped_gdr_prefill"])
        params["attn_output_gate"] = bool(params["attn_output_gate"])

        if not params["indexer_aux_loss_coef"] >= 0:
            raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {params['indexer_aux_loss_coef']}.")
        params["indexer_aux_loss_coef"] = float(params["indexer_aux_loss_coef"])

        if params["hc_count"] <= 1:
            raise ValueError(f"Qwen4-Exp requires hc_count > 1, got {params['hc_count']}.")

        ple_ids = sorted(set(params["ple_layer_ids"])) if params["ple_layer_ids"] else []
        params["ple_layer_ids"] = ple_ids
        if params["ple_embed_dim"] is None:
            params["ple_embed_dim"] = params["hidden_size"]
        if params["ngram_sharding_axis"] not in {"dp", "fsdp", "ep", "tp", "sp"}:
            raise ValueError(
                f"ngram_sharding_axis must be one of dp/fsdp/ep/tp/sp, got {params['ngram_sharding_axis']!r}."
            )
        self.number_of_conv_states = 3 if ple_ids else 1

        ogt = params["output_gate_type"]
        if ogt is not None and ogt not in ("sigmoid", "silu"):
            raise ValueError(f"Unsupported Qwen4-Exp output gate activation: {ogt}.")

        mtp = params["mtp"]
        if mtp is not None and not isinstance(mtp, dict):
            raise TypeError(f"mtp must be a mapping or None, got {type(mtp).__name__}.")
        mtp_copy = None if mtp is None else dict(mtp)
        params["mtp"] = mtp_copy
        mtp_layers = params["mtp_num_hidden_layers"]
        if mtp_copy is not None:
            mtp_layers = int(mtp_copy.get("num_hidden_layers", mtp_layers))
            mtp_types = mtp_copy.get("layer_types")
            if mtp_types is not None and any(
                t not in {"qwen_sparse_attention", "full_attention", "indexed_attention"} for t in mtp_types
            ):
                raise ValueError("Qwen4-Exp MTP currently supports QSA/full_attention layers only.")
            if mtp_types is not None and len(mtp_types) != mtp_layers:
                raise ValueError("mtp.layer_types length must equal mtp.num_hidden_layers.")
        params["mtp_num_hidden_layers"] = mtp_layers
        params["mtp_use_dedicated_embeddings"] = bool(params["mtp_use_dedicated_embeddings"])
        if params["mtp_loss_coef"] < 0:
            raise ValueError(f"mtp_loss_coef must be non-negative, got {params['mtp_loss_coef']}.")
        params["mtp_loss_coef"] = float(params["mtp_loss_coef"])

    def _post_super_init(self) -> None:
        layer_types = self._pending_layer_types
        del self._pending_layer_types
        self._validate_qsa()
        self._validate_ple(layer_types)
        self.layer_types = layer_types
        self.validate_layer_type()

    def _validate_qsa(self) -> None:
        fields = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        values = {name: getattr(self, name) for name in fields}
        if all(v is None for v in values.values()):
            return
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}.")
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}.")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4-Exp QSA requires indexer_kv_heads=1.")
        if self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio.")
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        if rotary_dim > self.indexer_head_dim:
            raise ValueError(
                f"Qwen4-Exp attention RoPE dimensions must fit the QSA index head: rotary_dim={rotary_dim}, "
                f"indexer_head_dim={self.indexer_head_dim}."
            )

    def _validate_ple(self, layer_types: list[str]) -> None:
        if not self.ple_layer_ids:
            return
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if ngram_heads <= 0 or self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads:
            raise ValueError(
                "ple_embed_dim and the total number of n-gram heads must be positive, and ple_embed_dim must be "
                f"divisible by the number of heads: {self.ple_embed_dim} % {ngram_heads} != 0."
            )
        invalid = [i for i in self.ple_layer_ids if i < 1 or i > self.num_hidden_layers]
        if invalid:
            raise ValueError(
                f"ple_layer_ids must contain one-indexed ids in [1, {self.num_hidden_layers}], got {invalid}."
            )
        non_linear = [i for i in self.ple_layer_ids if layer_types[i - 1] != "linear_attention"]
        if non_linear:
            raise ValueError(
                f"Qwen4-Exp PLE is only supported on linear_attention layers, got PLE on layers {non_linear}."
            )
        if self.eos_token_id is None or (isinstance(self.eos_token_id, list) and not self.eos_token_id):
            raise ValueError("eos_token_id must be set when Qwen4-Exp PLE layers are enabled.")

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` entries for Qwen4-Exp."""
        bad = sorted(set(self.layer_types) - {"linear_attention", "qwen_sparse_attention"})
        if bad:
            raise ValueError(
                f"The `layer_types` entries must be in ('linear_attention', 'qwen_sparse_attention') "
                f"for Qwen4-Exp but got {sorted(set(self.layer_types))}"
            )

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
        return {layer_id - 1: i for i, layer_id in enumerate(self.ple_layer_ids)}

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "qwen_sparse_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return True


@register_config("qwen4_exp")
class Qwen4ExpConfig(CompositeVLMConfig):
    """Configuration for Qwen4-Exp multimodal models."""

    model_type = "qwen4_exp"
    sub_configs: tp.ClassVar = {"vision_config": Qwen4ExpVisionConfig, "text_config": Qwen4ExpTextConfig}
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
        vc = params["vision_config"]
        if isinstance(vc, dict) and vc.get("model_type") == "qwen4_exp":
            params["vision_config"] = {**vc, "model_type": "qwen4_exp_vision"}
        super()._prepare_init(params, kwargs)
        coef = params.pop("indexer_aux_loss_coef")
        if coef is not None:
            if not coef >= 0:
                raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {coef}.")
            params["text_config"].indexer_aux_loss_coef = float(coef)


__all__ = ["Qwen4ExpConfig", "Qwen4ExpTextConfig", "Qwen4ExpVisionConfig"]
