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

DEFAULT_VISION_ROPE_THETA: tp.Final[float] = 10_000.0
DEFAULT_VOCAB_SIZE: tp.Final[int] = 201_024
DEFAULT_UNPADDED_VOCAB_SIZE: tp.Final[int] = 200_058

_LAYER_TYPE_ALIASES: tp.Final[dict[str, str]] = {
    "hybrid": "hybrid",
    "hybrid_sliding": "hybrid_sliding",
    "full_attention": "hybrid",
    "sliding_attention": "hybrid_sliding",
}

_TEXT_INIT_ALIASES: tp.Final[tuple[tuple[str, str, type], ...]] = (
    ("sliding_window", "sliding_window_size", int),
    ("model_max_length", "max_position_embeddings", int),
    ("sconv_kernel_size", "conv_kernel_size", int),
    ("intermediate_size", "moe_intermediate_size", int),
    ("num_local_experts", "n_routed_experts", int),
    ("num_experts", "n_routed_experts", int),
    ("routed_scaling_factor", "route_scale", float),
)


def _normalize_layer_types(
    layer_types: tp.Sequence[str] | None,
    num_hidden_layers: int,
    n_layers_per_attn_res_block: int,
    local_layer_ids: tp.Sequence[int] | None = None,
) -> list[str]:
    if layer_types is None:
        if local_layer_ids is not None:
            local_set = {int(idx) for idx in local_layer_ids}
            out_of_range = sorted(idx for idx in local_set if not (0 <= idx < num_hidden_layers))
            if out_of_range:
                raise ValueError(f"`local_layer_ids` contains indices outside [0, {num_hidden_layers}): {out_of_range}.")
            return ["hybrid_sliding" if i in local_set else "hybrid" for i in range(num_hidden_layers)]
        period = max(1, int(n_layers_per_attn_res_block))
        return ["hybrid" if (i + 1) % period == 0 else "hybrid_sliding" for i in range(num_hidden_layers)]

    if len(layer_types) != num_hidden_layers:
        raise ValueError(
            f"`layer_types` must have length `num_hidden_layers` ({num_hidden_layers}), got {len(layer_types)}."
        )
    normalized: list[str] = []
    for entry in layer_types:
        mapped = _LAYER_TYPE_ALIASES.get(str(entry))
        if mapped is None:
            raise ValueError(f"Unknown Inkling 2 layer type {entry!r}; expected one of {sorted(_LAYER_TYPE_ALIASES)}.")
        normalized.append(mapped)
    return normalized


@register_config("inkling2_text")
class Inkling2TextConfig(MoEDecoderConfig):
    """Configuration for the Inkling 2 hybrid conv/attention MoE text decoder."""

    model_type = "inkling2_text"
    base_config_key = "text_config"
    number_of_conv_states: tp.ClassVar[int] = 4
    total_vocab_size: int | None = None
    attribute_map: tp.ClassVar[dict[str, str]] = {
        "sliding_window": "sliding_window_size",
        "num_local_experts": "n_routed_experts",
        "num_experts": "n_routed_experts",
        "sconv_kernel_size": "conv_kernel_size",
        "model_max_length": "max_position_embeddings",
        "intermediate_size": "moe_intermediate_size",
        "routed_scaling_factor": "route_scale",
    }
    _default_values = MoEDecoderConfig.schema(
        _exclude=(
            "intermediate_size",
            "rope_theta",
            "rope_scaling",
            "attention_bias",
            "mlp_bias",
            "sliding_window",
            "num_experts",
            "norm_topk_prob",
            "decoder_sparse_step",
            "mlp_only_layers",
        ),
        vocab_size=DEFAULT_VOCAB_SIZE,
        unpadded_vocab_size=None,
        hidden_size=4608,
        num_hidden_layers=48,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=128,
        swa_num_attention_heads=None,
        swa_num_key_value_heads=None,
        swa_head_dim=None,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        log_scaling_n_floor=128000,
        log_scaling_alpha=0.1,
        max_position_embeddings=1048576,
        conv_kernel_size=4,
        moe_intermediate_size=2304,
        n_routed_experts=384,
        num_experts_per_tok=8,
        route_scale=8.0,
        bos_token_id=None,
        eos_token_id=200006,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=6,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        scoring_func="sigmoid",
        router_aux_loss_coef=0.0,
        recurrent_cache_dtype="float32",
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for alias, target, cast in _TEXT_INIT_ALIASES:
            if alias in kwargs:
                params[target] = cast(kwargs.pop(alias))
        local_layer_ids = kwargs.pop("local_layer_ids", None)
        self._hf_quantization_config = kwargs.pop("quantization_config", None)

        vocab_size = int(params["vocab_size"])
        unpadded = params["unpadded_vocab_size"]
        if unpadded is None:
            unpadded = DEFAULT_UNPADDED_VOCAB_SIZE if vocab_size == DEFAULT_VOCAB_SIZE else vocab_size
        unpadded = int(unpadded)
        if not (1 <= unpadded <= vocab_size):
            raise ValueError(
                f"`unpadded_vocab_size` ({unpadded}) must satisfy 1 <= unpadded_vocab_size <= vocab_size ({vocab_size})."
            )
        n_per_block = int(params["n_layers_per_attn_res_block"])
        if n_per_block <= 0:
            raise ValueError(f"`n_layers_per_attn_res_block` ({n_per_block}) must be positive.")
        conv_k = int(params["conv_kernel_size"])
        if conv_k <= 0:
            raise ValueError(f"`conv_kernel_size` ({conv_k}) must be positive.")

        n_layers = int(params["num_hidden_layers"])
        n_heads = int(params["num_attention_heads"])
        n_kv = int(params["num_key_value_heads"])
        head_dim = int(params["head_dim"])
        params.update(
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded,
            hidden_size=int(params["hidden_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            swa_num_attention_heads=n_heads
            if params["swa_num_attention_heads"] is None
            else int(params["swa_num_attention_heads"]),
            swa_num_key_value_heads=n_kv
            if params["swa_num_key_value_heads"] is None
            else int(params["swa_num_key_value_heads"]),
            swa_head_dim=head_dim if params["swa_head_dim"] is None else int(params["swa_head_dim"]),
            sliding_window_size=int(params["sliding_window_size"]),
            d_rel=int(params["d_rel"]),
            rel_extent=int(params["rel_extent"]),
            log_scaling_n_floor=int(params["log_scaling_n_floor"]),
            log_scaling_alpha=float(params["log_scaling_alpha"]),
            max_position_embeddings=int(params["max_position_embeddings"]),
            rms_norm_eps=float(params["rms_norm_eps"]),
            conv_kernel_size=conv_k,
            hidden_act=str(params["hidden_act"]),
            moe_intermediate_size=int(params["moe_intermediate_size"]),
            n_routed_experts=int(params["n_routed_experts"]),
            num_experts_per_tok=int(params["num_experts_per_tok"]),
            route_scale=float(params["route_scale"]),
            attention_dropout=float(params["attention_dropout"]),
            initializer_range=float(params["initializer_range"]),
            qk_l2_clip_threshold=float(params["qk_l2_clip_threshold"]),
            rel_l2_clip_threshold=float(params["rel_l2_clip_threshold"]),
            n_layers_per_attn_res_block=n_per_block,
            mlp_gate_softcap=float(params["mlp_gate_softcap"]),
            mlp_up_softcap=float(params["mlp_up_softcap"]),
            final_logit_softcapping=float(params["final_logit_softcapping"]),
            scoring_func=str(params["scoring_func"]),
            use_cache=bool(params["use_cache"]),
            output_router_logits=bool(params["output_router_logits"]),
            router_aux_loss_coef=float(params["router_aux_loss_coef"]),
            recurrent_cache_dtype=str(params["recurrent_cache_dtype"]),
            layer_types=_normalize_layer_types(
                layer_types=params["layer_types"],
                num_hidden_layers=n_layers,
                n_layers_per_attn_res_block=n_per_block,
                local_layer_ids=local_layer_ids,
            ),
        )

    def _post_super_init(self) -> None:
        hf_quant = self._hf_quantization_config
        del self._hf_quantization_config
        if hf_quant is not None:
            self.quantization_config = hf_quant

    @property
    def total_num_hidden_layers(self) -> int:
        return self.num_hidden_layers

    @property
    def effective_layer_types(self) -> list[str]:
        return list(self.layer_types)

    def is_sliding_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "hybrid_sliding"

    def layer_kv_shape(self, cache_layer_idx: int) -> tuple[int, int]:
        if self.effective_layer_types[cache_layer_idx] == "hybrid_sliding":
            return self.swa_num_key_value_heads, self.swa_head_dim
        return self.num_key_value_heads, self.head_dim

    def layer_conv_dims(self, cache_layer_idx: int) -> tuple[int, int, int, int]:
        kv_heads, kv_head_dim = self.layer_kv_shape(cache_layer_idx)
        kv_dim = int(kv_heads) * int(kv_head_dim)
        hidden = int(self.hidden_size)
        return (kv_dim, kv_dim, hidden, hidden)

    def layer_conv_shard_head_axes(self, cache_layer_idx: int) -> tuple[bool, bool, bool, bool]:
        del cache_layer_idx
        return (True, True, False, False)

    def layer_conv_slices(self, cache_layer_idx: int) -> tuple[tuple[int, int], ...]:
        slices: list[tuple[int, int]] = []
        offset = 0
        for dim in self.layer_conv_dims(cache_layer_idx):
            slices.append((offset, offset + dim))
            offset += dim
        return tuple(slices)

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer SLIDING/FULL mask details for Inkling 2."""
        return {
            idx: (
                AttnMaskDetail(mask_type=AttnMaskType.SLIDING, size=self.sliding_window_size)
                if lt == "hybrid_sliding"
                else AttnMaskDetail(mask_type=AttnMaskType.FULL, size=self.max_position_embeddings)
            )
            for idx, lt in enumerate(self.effective_layer_types)
        }


@register_config("inkling2_vision")
class Inkling2VisionConfig(VisionEncoderConfig):
    """Configuration for the Inkling 2 axial-RoPE vision encoder."""

    model_type = "inkling2_vision"
    base_config_key = "vision_config"
    default_rope_type: tp.ClassVar[str] = "axial"
    attribute_map: tp.ClassVar[dict[str, str]] = {
        "in_channels": "num_channels",
        "native_patch_size": "patch_size",
        "adapter_merge_size": "spatial_merge_size",
    }
    _default_values = VisionEncoderConfig.schema(
        _exclude=("image_size",),
        hidden_size=1024,
        intermediate_size=None,
        num_hidden_layers=23,
        num_attention_heads=16,
        patch_size=20,
        layer_norm_eps=1e-5,
        mlp_ratio=4.0,
        layer_scale_init_value=0.1,
        rope_parameters=None,
        rope_theta=DEFAULT_VISION_ROPE_THETA,
        spatial_merge_size=2,
        posemb_grid_size=32,
        projection_hidden_dim=4096,
        projector_bias=False,
        text_hidden_size=4608,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        for alias, target in (
            ("in_channels", "num_channels"),
            ("native_patch_size", "patch_size"),
            ("adapter_merge_size", "spatial_merge_size"),
        ):
            if alias in kwargs:
                params[target] = int(kwargs.pop(alias))

        rope_parameters = params.pop("rope_parameters")
        resolved_rope: dict[str, tp.Any] = dict(rope_parameters) if isinstance(rope_parameters, Mapping) else {}
        resolved_rope.setdefault("rope_type", self.default_rope_type)
        resolved_rope.setdefault("rope_theta", float(params["rope_theta"]))
        if resolved_rope["rope_type"] != "axial":
            raise ValueError(f"Inkling2VisionConfig supports only 'axial' RoPE, got {resolved_rope['rope_type']!r}.")
        self._resolved_rope = resolved_rope

        hidden_size = int(params["hidden_size"])
        mlp_ratio = float(params["mlp_ratio"])
        params.update(
            hidden_size=hidden_size,
            mlp_ratio=mlp_ratio,
            intermediate_size=int(hidden_size * mlp_ratio)
            if params["intermediate_size"] is None
            else int(params["intermediate_size"]),
            num_hidden_layers=int(params["num_hidden_layers"]),
            num_attention_heads=int(params["num_attention_heads"]),
            num_channels=int(params["num_channels"]),
            patch_size=int(params["patch_size"]),
            hidden_act=str(params["hidden_act"]),
            layer_norm_eps=float(params["layer_norm_eps"]),
            attention_dropout=float(params["attention_dropout"]),
            layer_scale_init_value=float(params["layer_scale_init_value"]),
            rope_theta=float(resolved_rope["rope_theta"]),
            spatial_merge_size=int(params["spatial_merge_size"]),
            posemb_grid_size=int(params["posemb_grid_size"]),
            projection_hidden_dim=int(params["projection_hidden_dim"]),
            projector_bias=bool(params["projector_bias"]),
            text_hidden_size=int(params["text_hidden_size"]),
            initializer_range=float(params["initializer_range"]),
        )

    def _post_super_init(self) -> None:
        self.rope_parameters = self._resolved_rope
        del self._resolved_rope


@register_config("inkling2")
class Inkling2Config(CompositeVLMConfig):
    """Configuration for Inkling 2 multimodal models."""

    model_type = "inkling2"
    sub_configs: tp.ClassVar[dict[str, type]] = {
        "text_config": Inkling2TextConfig,
        "vision_config": Inkling2VisionConfig,
    }
    keys_to_ignore_at_inference: tp.ClassVar[list[str]] = ["past_key_values"]
    _default_values: tp.ClassVar = {
        "text_config": None,
        "vision_config": None,
        "image_token_id": 200054,
        "eos_token_id": 200006,
        "tie_word_embeddings": False,
    }

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        self._hf_quantization_config = kwargs.pop("quantization_config", None)
        mtp_config = kwargs.pop("mtp_config", None)
        self._mtp_config = dict(mtp_config) if isinstance(mtp_config, Mapping) else mtp_config

        text_cfg = params["text_config"]
        if isinstance(text_cfg, Mapping):
            text_cfg = dict(text_cfg)
            text_cfg.pop("model_type", None)
        params["text_config"] = self._hydrate_sub_config("text_config", text_cfg, kwargs)

        vision_cfg = params["vision_config"]
        if isinstance(vision_cfg, Mapping):
            vision_cfg = dict(vision_cfg)
            vision_cfg.pop("model_type", None)
            vision_cfg.setdefault("text_hidden_size", params["text_config"].hidden_size)
            params["vision_config"] = self._hydrate_sub_config("vision_config", vision_cfg, kwargs)
        elif vision_cfg is None:
            params["vision_config"] = self._hydrate_sub_config(
                "vision_config", None, kwargs, default_kwargs={"text_hidden_size": params["text_config"].hidden_size}
            )
        params["image_token_id"] = int(params["image_token_id"])

    def _finalize_config(self) -> None:
        self.mtp_config = self._mtp_config
        del self._mtp_config
        self.validate_architecture()

    def _post_super_init(self) -> None:
        hf_quant = self._hf_quantization_config
        del self._hf_quantization_config
        if hf_quant is not None:
            self.quantization_config = hf_quant

    def validate_architecture(self) -> None:
        if self.vision_config.text_hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"`vision_config.text_hidden_size` ({self.vision_config.text_hidden_size}) must match "
                f"`text_config.hidden_size` ({self.text_config.hidden_size})."
            )

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Delegate attention mask details to ``text_config``."""
        return self.text_config.get_mask_details()


@register_config("inkling2_loop_text")
class Inkling2LoopTextConfig(Inkling2TextConfig):
    """Configuration for the looped Inkling 2 text decoder."""

    model_type = "inkling2_loop_text"
    _default_values = Inkling2TextConfig.schema(
        _base=Inkling2TextConfig._default_values,
        hidden_size=2304,
        num_hidden_layers=24,
        num_attention_heads=24,
        log_scaling_n_floor=8192,
        moe_intermediate_size=1152,
        n_routed_experts=128,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=64,
    )

    def _prepare_init(self, params: dict[str, tp.Any], kwargs: dict[str, tp.Any]) -> None:
        loop_config = kwargs.pop("loop_config", None)
        if isinstance(loop_config, Mapping):
            params["loop_layer_index_start"] = int(loop_config.get("core_start", params["loop_layer_index_start"]))
            params["loop_layer_index_end"] = int(loop_config.get("core_end", params["loop_layer_index_end"]))
            params["loop_num_passes"] = int(loop_config.get("num_passes", params["loop_num_passes"]))
            params["loop_gate_rank"] = int(loop_config.get("gate_rank", params["loop_gate_rank"]))
        for k in ("loop_layer_index_start", "loop_layer_index_end", "loop_num_passes", "loop_gate_rank"):
            params[k] = int(params[k])
        super()._prepare_init(params, kwargs)

    def _post_super_init(self) -> None:
        super()._post_super_init()
        self.validate_architecture()

    def validate_architecture(self) -> None:
        """Validate looped core bounds and alignment with attention-residual blocks."""
        if self.loop_num_passes < 1:
            raise ValueError(f"`loop_num_passes` ({self.loop_num_passes}) must be at least 1.")
        if self.loop_gate_rank < 1:
            raise ValueError(f"`loop_gate_rank` ({self.loop_gate_rank}) must be positive.")
        if self.loop_layer_index_start <= 0:
            raise ValueError(f"`loop_layer_index_start` ({self.loop_layer_index_start}) must be greater than 0.")
        if self.loop_layer_index_end <= self.loop_layer_index_start:
            raise ValueError(
                f"`loop_layer_index_end` ({self.loop_layer_index_end}) must be greater than "
                f"`loop_layer_index_start` ({self.loop_layer_index_start})."
            )
        if self.loop_layer_index_end > self.num_hidden_layers:
            raise ValueError(
                f"`loop_layer_index_end` ({self.loop_layer_index_end}) must not exceed "
                f"`num_hidden_layers` ({self.num_hidden_layers})."
            )
        if self.loop_layer_index_start % self.n_layers_per_attn_res_block != 0:
            raise ValueError(
                f"`loop_layer_index_start` ({self.loop_layer_index_start}) must be a multiple of "
                f"`n_layers_per_attn_res_block` ({self.n_layers_per_attn_res_block})."
            )
        if self.loop_layer_index_end % self.n_layers_per_attn_res_block != 0:
            raise ValueError(
                f"`loop_layer_index_end` ({self.loop_layer_index_end}) must be a multiple of "
                f"`n_layers_per_attn_res_block` ({self.n_layers_per_attn_res_block})."
            )

    @property
    def num_loop_layers(self) -> int:
        return self.loop_layer_index_end - self.loop_layer_index_start

    @property
    def is_looped(self) -> bool:
        return self.loop_num_passes > 1

    @property
    def total_num_hidden_layers(self) -> int:
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    @property
    def num_cache_layers(self) -> int:
        return self.total_num_hidden_layers

    @property
    def loop_layer_schedule(self) -> tuple[tuple[int, int], ...]:
        schedule: list[tuple[int, int]] = [(idx, 0) for idx in range(self.num_hidden_layers)]
        for pass_idx in range(1, self.loop_num_passes):
            for phys_idx in range(self.loop_layer_index_start, self.loop_layer_index_end):
                schedule.append((phys_idx, pass_idx))
        return tuple(schedule)

    @property
    def effective_layer_types(self) -> list[str]:
        loop_types = list(self.layer_types[self.loop_layer_index_start : self.loop_layer_index_end])
        return list(self.layer_types) + loop_types * (self.loop_num_passes - 1)


@register_config("inkling2_loop")
class Inkling2LoopConfig(Inkling2Config):
    """Configuration for looped Inkling 2 multimodal models."""

    model_type = "inkling2_loop"
    sub_configs: tp.ClassVar[dict[str, type]] = {
        "text_config": Inkling2LoopTextConfig,
        "vision_config": Inkling2VisionConfig,
    }


__all__ = [
    "Inkling2Config",
    "Inkling2LoopConfig",
    "Inkling2LoopTextConfig",
    "Inkling2TextConfig",
    "Inkling2VisionConfig",
]
