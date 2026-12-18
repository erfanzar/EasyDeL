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
from easydel.infra.utils import AttnMaskDetail, AttnMaskType
from easydel.modules._base.configs import CompositeVLMConfig, MoEDecoderConfig, VisionEncoderConfig

LINEAR_ATTENTION_LAYER_TYPE = "linear_attention"
DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE = "deepseek_sparse_attention"
INDEXED_ATTENTION_LAYER_TYPE = "indexed_attention"

GLM5_NEXT_TEXT_LAYER_TYPES: tuple[str, str] = (
    LINEAR_ATTENTION_LAYER_TYPE,
    DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE,
)
GLM5_NEXT_MLP_LAYER_TYPES: tuple[str, str] = ("dense", "sparse")
GLM5_NEXT_INDEXER_TYPES: tuple[str, str] = ("full", "shared")

_NESTED_REBIND_KEYS: tuple[str, ...] = (
    "vocab_size",
    "num_hidden_layers",
    "mlp_layer_types",
    "layer_types",
    "indexer_types",
    "index_topk_pattern",
    "index_topk_freq",
    "index_skip_topk_offset",
    "linear_attn_config",
    "linear_head_dim",
    "linear_num_heads",
    "linear_conv_kernel_dim",
    "linear_lower_bound",
    "qk_rope_head_dim",
    "qk_nope_head_dim",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "tie_word_embeddings",
)


@register_config("glm5_next_text")
class Glm5NextTextConfig(MoEDecoderConfig):
    """Configuration for GLM-5-Next hybrid KDA + DSA/MLA MoE text decoder."""

    model_type: str = "glm5_next_text"
    base_config_key: str = "text_config"
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    attribute_map: tp.ClassVar = {"num_local_experts": "n_routed_experts"}
    _default_values = MoEDecoderConfig.schema(
        _exclude=("head_dim", "mlp_bias", "sliding_window", "num_experts", "decoder_sparse_step", "mlp_only_layers"),
        vocab_size=154880,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=45,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_shared_experts=1,
        n_routed_experts=288,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=0,
        mla_cache_rope_width=128,
        qk_nope_head_dim=256,
        v_head_dim=256,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        max_position_embeddings=1048576,
        rms_norm_eps=1e-5,
        pad_token_id=154820,
        bos_token_id=None,
        eos_token_id=None,
        mlp_layer_types=None,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_kpool=16,
        index_kpool_always_select_tail=True,
        indexer_aux_loss_coef=0.0,
        indexer_types=None,
        index_topk_pattern=None,
        index_topk_freq=1,
        index_skip_topk_offset=2,
        swiglu_limit=10.0,
        linear_head_dim=128,
        linear_num_heads=64,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-5.0,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        hc_use_fused_coefficients=None,
        linear_attn_config=None,
        rope_parameters=None,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        nested_text = kwargs.pop("text_config", None)
        if isinstance(nested_text, dict):
            nested_clean = {k: v for k, v in nested_text.items() if k not in ("model_type", "architectures")}
            merged = {**nested_clean, **kwargs}
            kwargs.clear()
            kwargs.update(merged)
        kwargs.pop("vision_config", None)
        self._hf_quantization_config = kwargs.pop("quantization_config", None)

        for key in _NESTED_REBIND_KEYS:
            if key in kwargs:
                params[key] = kwargs.pop(key)

        num_hidden_layers = params["num_hidden_layers"]
        if params["mlp_layer_types"] is None:
            dense_layers = min(3, num_hidden_layers)
            params["mlp_layer_types"] = ["dense"] * dense_layers + ["sparse"] * (num_hidden_layers - dense_layers)

        self._pending_layer_types = params.pop("layer_types")
        self._pending_indexer_types = params.pop("indexer_types")
        self._pending_index_topk_pattern = params.pop("index_topk_pattern")
        self._pending_index_topk_freq = params.pop("index_topk_freq")
        self._pending_index_skip_topk_offset = params.pop("index_skip_topk_offset")

        lac = params["linear_attn_config"]
        if lac is not None:
            params["linear_head_dim"] = lac.get("head_dim", params["linear_head_dim"])
            params["linear_num_heads"] = lac.get("num_heads", params["linear_num_heads"])
            params["linear_conv_kernel_dim"] = lac.get("short_conv_kernel_size", params["linear_conv_kernel_dim"])
            gate_lb = lac.get("gate_lower_bound", params["linear_lower_bound"])
            if lac.get("safe_gate", True) and gate_lb is None:
                gate_lb = -5.0
            params["linear_lower_bound"] = gate_lb
        params["linear_attn_config"] = {
            "num_heads": params["linear_num_heads"],
            "head_k_dim": params["linear_head_dim"],
            "head_v_dim": params["linear_head_dim"],
            "d_conv": params["linear_conv_kernel_dim"],
        }

    def _finalize_config(self) -> None:
        self.head_dim = self.qk_rope_head_dim
        self.qk_head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim

    def _post_super_init(self) -> None:
        self.layer_types = self._resolve_layer_types(self._pending_layer_types)
        self.indexer_types = self._resolve_indexer_types(
            indexer_types=self._pending_indexer_types,
            index_topk_pattern=self._pending_index_topk_pattern,
            index_topk_freq=self._pending_index_topk_freq,
            index_skip_topk_offset=self._pending_index_skip_topk_offset,
        )
        hf_quant = self._hf_quantization_config
        for attr in (
            "_pending_layer_types",
            "_pending_indexer_types",
            "_pending_index_topk_pattern",
            "_pending_index_topk_freq",
            "_pending_index_skip_topk_offset",
            "_hf_quantization_config",
        ):
            delattr(self, attr)
        if hf_quant is not None and self.quantization_config is None:
            self.quantization_config = hf_quant
        self.validate_layer_type()
        self.validate_architecture()

    def _resolve_layer_types(self, layer_types: list[str] | None) -> list[str]:
        if layer_types is None:
            layer_types = [
                LINEAR_ATTENTION_LAYER_TYPE if idx % 4 != 3 else DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE
                for idx in range(self.num_hidden_layers)
            ]
        aliases = (FULL_ATTENTION, INDEXED_ATTENTION_LAYER_TYPE)
        return [DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE if lt in aliases else lt for lt in layer_types]

    def _resolve_indexer_types(
        self,
        indexer_types: list[str] | None,
        index_topk_pattern: str | list[str] | None,
        index_topk_freq: int,
        index_skip_topk_offset: int,
    ) -> list[str]:
        if indexer_types is None:
            if index_topk_pattern is not None:
                indexer_types = (
                    [{"F": "full", "S": "shared"}[c] for c in index_topk_pattern]
                    if isinstance(index_topk_pattern, str)
                    else list(index_topk_pattern)
                )
            else:
                freq = max(index_topk_freq, 1)
                indexer_types = [
                    "full" if (max(idx - index_skip_topk_offset + 1, 0) % freq) == 0 else "shared"
                    for idx in range(self.num_hidden_layers)
                ]
        return list(indexer_types)

    def validate_layer_type(self) -> None:
        """Validate ``layer_types``, ``mlp_layer_types``, and ``indexer_types``."""
        num_hidden_layers = getattr(self, "num_hidden_layers", None)
        if num_hidden_layers is None:
            return
        for name, types, allowed in (
            ("layer_types", getattr(self, "layer_types", None), GLM5_NEXT_TEXT_LAYER_TYPES),
            ("mlp_layer_types", getattr(self, "mlp_layer_types", None), GLM5_NEXT_MLP_LAYER_TYPES),
            ("indexer_types", getattr(self, "indexer_types", None), GLM5_NEXT_INDEXER_TYPES),
        ):
            if types is None:
                continue
            if len(types) != num_hidden_layers:
                raise ValueError(f"`num_hidden_layers` ({num_hidden_layers}) must equal `len({name})` ({len(types)}).")
            bad = sorted({t for t in types if t not in allowed})
            if bad:
                raise ValueError(f"`{name}` entries must be one of {allowed} for GLM-5-Next; got {bad}.")

    def validate_architecture(self) -> None:
        """Validate MLA/DSA/MoE invariants."""
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be the same as "
                f"num_key_value_heads ({self.num_key_value_heads})."
            )
        if self.index_kpool < 1:
            raise ValueError(f"index_kpool must be positive, got {self.index_kpool}.")
        if not self.indexer_aux_loss_coef >= 0.0:
            raise ValueError("indexer_aux_loss_coef must be non-negative.")
        if self.dsa_pool_kernel == "gather" and self.index_kpool % 2:
            raise ValueError(
                f"dsa_pool_kernel='gather' requires an even index_kpool (one pool per 32-bit DMA word pair), "
                f"got {self.index_kpool}."
            )
        if self.index_topk % self.index_kpool != 0:
            raise ValueError(f"index_topk ({self.index_topk}) must be divisible by index_kpool ({self.index_kpool}).")
        if self.dsa_pool_training:
            default_bitmap = self.dsa_pool_kernel is None and bool(self.index_kpool % 2 or self.kv_lora_rank % 128)
            if self.dsa_pool_kernel == "bitmap" or default_bitmap:
                tail_error = self.dsa_pool_bitmap_tail_error()
                if tail_error is not None:
                    raise ValueError(tail_error)
        if self.q_lora_rank is None:
            raise ValueError("For DSA usage in the attention layers, the `q_lora_rank` is strictly required!")
        if self.qk_rope_head_dim > 0:
            raise ValueError(
                f"Expecting NoPE for the DSA attention layers, but got {self.qk_rope_head_dim} as RoPE dim."
            )
        if self.n_routed_experts is not None and self.n_group > 0 and self.n_routed_experts % self.n_group != 0:
            raise ValueError(
                f"n_routed_experts ({self.n_routed_experts}) must be divisible by n_group ({self.n_group})."
            )

    def dsa_pool_bitmap_tail_error(self) -> str | None:
        from easydel.layers.indexer import pool_bitmap_tail_error

        return pool_bitmap_tail_error(self.index_kpool, self.index_kpool_always_select_tail)

    def is_kda_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == LINEAR_ATTENTION_LAYER_TYPE

    def is_dsa_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE

    def default_quantization_pattern(self, dtype: str) -> str:
        """Regex pattern selecting MoE MLP and DSA attention linears for quantization."""
        del dtype
        mlp = r"(?:\.mlp\.(?:experts\.|shared_experts\.)?(?:gate_up_proj|gate_proj|up_proj|down_proj)$)"
        dsa_layers = [str(idx) for idx in range(self.num_hidden_layers) if self.is_dsa_layer(idx)]
        if not dsa_layers:
            return mlp
        attention = (
            r"(?:\.layers\.(?:"
            + "|".join(dsa_layers)
            + r")\.self_attn\.(?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)$)"
        )
        return mlp + "|" + attention

    def get_layer_types(self) -> tuple[str, ...]:
        return tuple(
            FULL_ATTENTION if self.is_dsa_layer(idx) else KDA_LINEAR_ATTENTION for idx in range(self.num_hidden_layers)
        )

    def get_mask_details(self) -> dict[int, tp.Any]:
        """Return FULL mask details across all layers for scheduler grouping compatibility."""
        mapping = {
            idx: AttnMaskDetail(mask_type=AttnMaskType.FULL, size=None, chunks=None)
            for idx in range(self.num_hidden_layers)
        }
        return self._apply_loop_mask_details(mapping) or {}


@register_config("glm5_next_vision")
class Glm5NextVisionConfig(VisionEncoderConfig):
    """Configuration for the GLM-5-Next vision encoder."""

    model_type: str = "glm5_next_vision"
    default_rope_type = "axial"
    base_config_key: str = "vision_config"
    attribute_map: tp.ClassVar = {"num_attention_heads": "num_heads"}
    _call_super_first = True
    _default_values = VisionEncoderConfig.schema(
        _exclude=("num_hidden_layers", "num_attention_heads", "num_channels", "layer_norm_eps"),
        depth=24,
        hidden_size=1024,
        hidden_act="silu",
        attention_bias=True,
        num_heads=16,
        in_channels=3,
        image_size=336,
        patch_size=14,
        rms_norm_eps=1e-5,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=1536,
        intermediate_size=4096,
        rope_parameters=None,
        projection_intermediate_size=10240,
        swiglu_limit=10.0,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        rope_parameters = params.pop("rope_parameters")
        if rope_parameters is not None:
            kwargs["rope_parameters"] = rope_parameters

    def _finalize_config(self) -> None:
        self.num_attention_heads = self.num_heads


@register_config("glm5_next")
class Glm5NextConfig(CompositeVLMConfig):
    """Configuration for GLM-5-Next multimodal models."""

    model_type: str = "glm5_next"
    sub_configs: tp.ClassVar = {"vision_config": Glm5NextVisionConfig, "text_config": Glm5NextTextConfig}
    keys_to_ignore_at_inference: tp.ClassVar = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 154854,
        "video_token_id": 154855,
        "image_start_token_id": 154830,
        "image_end_token_id": 154831,
        "video_start_token_id": 154832,
        "video_end_token_id": 154833,
        "tie_word_embeddings": False,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        if params["text_config"] is None:
            params["text_config"] = Glm5NextTextConfig(**kwargs)
        super()._prepare_init(params, kwargs)


__all__ = [
    "DEEPSEEK_SPARSE_ATTENTION_LAYER_TYPE",
    "GLM5_NEXT_INDEXER_TYPES",
    "GLM5_NEXT_MLP_LAYER_TYPES",
    "GLM5_NEXT_TEXT_LAYER_TYPES",
    "INDEXED_ATTENTION_LAYER_TYPE",
    "LINEAR_ATTENTION_LAYER_TYPE",
    "Glm5NextConfig",
    "Glm5NextTextConfig",
    "Glm5NextVisionConfig",
]
