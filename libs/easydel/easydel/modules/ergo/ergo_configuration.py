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

"""Configuration for Amazon's Ergo sparse Mixture-of-Experts architecture.

Defines :class:`ErgoConfig`, supporting Amazon Frontier Model Research's
released ``Amazon-FMR/Ergo`` (MXFP4), ``Amazon-FMR/Ergo-mxfp8`` (MXFP8), and
``Amazon-FMR/Ergo-bf16`` (BF16) checkpoints as well as upstream HuggingFace
``transformers`` ``ErgoConfig`` dictionaries.
"""

from __future__ import annotations

import copy
import typing as tp

from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType

_VALID_LAYER_TYPES: tp.Final[frozenset[str]] = frozenset({"sliding_attention", "full_attention"})
_VALID_MLP_LAYER_TYPES: tp.Final[frozenset[str]] = frozenset({"dense", "sparse"})


def _normalize_rope_parameters(
    rope_parameters: dict[str, tp.Any] | None,
    *,
    rope_theta: float,
    rope_scaling: dict[str, tp.Any] | None = None,
) -> tuple[dict[str, dict[str, tp.Any] | None], float]:
    """Normalize flat or per-layer-type Ergo RoPE parameters.

    In Ergo, ``"sliding_attention"`` layers apply interleaved rotary position
    embeddings while ``"full_attention"`` layers use no position embeddings
    (``None``). Flat checkpoint dictionaries describe the sliding-attention RoPE
    schedule and are wrapped into ``{"sliding_attention": ..., "full_attention": None}``.

    Args:
        rope_parameters: Optional raw RoPE parameter mapping (flat or keyed by
            layer type).
        rope_theta: Default rotary base frequency.
        rope_scaling: Optional legacy ``rope_scaling`` dict merged into the
            sliding-attention parameters when ``rope_parameters`` is ``None``.

    Returns:
        Tuple ``(normalized_rope_parameters, resolved_rope_theta)``.
    """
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

    # Flat dictionary describes sliding-attention RoPE; full attention uses NoPE.
    if "type" in raw and "rope_type" not in raw:
        raw["rope_type"] = raw["type"]
    raw.setdefault("rope_type", "default")
    raw.setdefault("rope_theta", resolved_theta)
    resolved_theta = float(raw["rope_theta"])
    return {"sliding_attention": raw, "full_attention": None}, resolved_theta


@register_config("ergo")
class ErgoConfig(EasyDeLBaseConfig):
    """Configuration class for Amazon's Ergo hybrid sliding/global-NoPE MoE models.

    Ergo is a 1.1T-total / 55B-active decoder-only Mixture-of-Experts language
    model featuring:

    - **Hybrid attention**: Grouped-Query Attention (GQA) with per-head Q/K
      RMSNorm and pre-fused QKV projections. Three out of every
      ``global_attention_every_n_layers`` layers (default 4) use local sliding
      window attention (``sliding_window=512``) with interleaved (GPT-J) RoPE;
      every ``n``-th layer uses global NoPE attention with an optional post-norm
      Q/K logit scale (``global_attention_scale``).
    - **Leading dense MLP + sparse ReLU-squared MoE**: The first
      ``num_dense_blocks`` layers (default 1) use a wide ungated ``relu2`` dense
      MLP (``first_dense_intermediate_size``). Subsequent layers use a sparse MoE
      with ``num_experts`` ungated ``relu2`` experts, sigmoid top-k routing with
      DeepSeek-style ``e_score_correction_bias``, per-expert post-output RMSNorm
      (``post_expert_norm``), and a normalized ``relu2`` shared expert.
    - **FP32 residual stream with orthogonal residual gates**: Token embeddings,
      all layer norms, Q/K norms, router weights/bias, expert output norms, and
      per-channel residual mixing gates stay in ``float32``.

    Attributes:
        vocab_size: Token vocabulary size.
        hidden_size: Residual stream width.
        num_hidden_layers: Total number of decoder layers.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads for GQA.
        head_dim: Per-head attention width.
        first_dense_intermediate_size: Hidden width of leading dense MLP blocks.
        num_dense_blocks: Number of leading layers using a dense MLP instead of MoE.
        moe_intermediate_size: Hidden width of each routed expert.
        shared_intermediate_size: Hidden width of the shared expert.
        intermediate_size: Alias retained from Hub configs (defaults to
            ``moe_intermediate_size``).
        num_experts: Total number of routed experts in MoE layers.
        num_experts_per_tok: Number of routed experts selected per token.
        moe_routed_scaling_factor: Multiplier applied to normalized top-k weights.
        moe_expert_output_rms_norm: Whether each routed expert applies its learned
            per-expert RMSNorm before weighted combination.
        moe_routing_method: Routing algorithm identifier retained from Hub configs.
        moe_load_balance_strategy: Load-balancing strategy identifier retained from
            Hub configs.
        moe_latent_size: Optional latent projection metadata retained from Hub configs.
        model_flavor: Model flavor tag retained from Hub configs (e.g. ``"55b"``).
        source_tp_size: Source tensor-parallel metadata retained from Hub configs.
        max_position_embeddings: Maximum supported sequence length.
        initializer_range: Standard deviation for normal weight initialization.
        rms_norm_eps: Variance epsilon for RMSNorm layers (default ``1e-12``).
        use_cache: Whether inference returns KV caches by default.
        rope_theta: Base frequency for sliding-attention interleaved RoPE.
        rope_parameters: Per-layer-type RoPE configuration mapping.
        rope_scaling: Optional legacy RoPE scaling dictionary.
        sliding_window: Window size for ``"sliding_attention"`` layers (alias:
            ``local_attention_window``).
        global_attention_every_n_layers: Interval at which layers switch to global
            NoPE attention (1-indexed multiples of ``n``).
        global_attention_scale: Optional attention-logit multiplier on global
            attention layers (applied as ``sqrt(global_attention_scale)`` to Q and K).
        layer_types: Per-layer attention schedule (``"sliding_attention"`` or
            ``"full_attention"``).
        mlp_layer_types: Per-layer FFN schedule (``"dense"`` or ``"sparse"``).
        attention_bias: Whether attention projections include bias terms.
        attention_dropout: Attention dropout probability.
        hidden_act: Activation function name (default ``"relu2"``).
        output_router_logits: Whether forward returns MoE router logits by default.
        router_aux_loss_coef: Optional router auxiliary load-balancing loss weight.
        tie_word_embeddings: Whether embeddings and ``lm_head`` share weights.
        pad_token_id: Padding token ID.
        eos_token_id: End-of-sequence token ID (or list of IDs).
        bos_token_id: Beginning-of-sequence token ID.
    """

    model_type: str = "ergo"
    attribute_map: tp.ClassVar[dict[str, str]] = {"local_attention_window": "sliding_window"}
    keys_to_ignore_at_inference: tp.ClassVar[list[str]] = ["past_key_value", "past_key_values"]
    default_theta: tp.ClassVar[float] = 1_000_000.0
    per_layer_rope_parameters: tp.ClassVar[bool] = True

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int | None = 8,
        head_dim: int | None = None,
        first_dense_intermediate_size: int = 32768,
        num_dense_blocks: int = 1,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        intermediate_size: int | None = None,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_routed_scaling_factor: float = 8**0.5,
        moe_expert_output_rms_norm: bool = True,
        moe_routing_method: str = "sigmoid_topk",
        moe_load_balance_strategy: str = "deepseek",
        moe_latent_size: int = 0,
        model_flavor: str | None = None,
        source_tp_size: int = 1,
        max_position_embeddings: int = 524288,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-12,
        use_cache: bool = True,
        rope_theta: float = 1_000_000.0,
        rope_parameters: dict[str, tp.Any] | None = None,
        rope_scaling: dict[str, tp.Any] | None = None,
        sliding_window: int | None = None,
        global_attention_every_n_layers: int = 4,
        global_attention_scale: float | None = None,
        layer_types: list[str] | None = None,
        mlp_layer_types: list[str] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        hidden_act: str = "relu2",
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.0,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = 0,
        eos_token_id: int | list[int] | None = 1,
        bos_token_id: int | None = 2,
        **kwargs,
    ):
        """Initialize an :class:`ErgoConfig`.

        Args:
            vocab_size: Vocabulary size. Defaults to ``262144``.
            hidden_size: Residual hidden width. Defaults to ``8192``.
            num_hidden_layers: Number of decoder layers. Defaults to ``64``.
            num_attention_heads: Number of query attention heads. Defaults to ``64``.
            num_key_value_heads: Number of KV heads for GQA. Defaults to ``8`` (or
                ``num_attention_heads`` when ``None``).
            head_dim: Per-head attention width. Defaults to
                ``hidden_size // num_attention_heads``.
            first_dense_intermediate_size: Hidden width for dense MLP layers.
            num_dense_blocks: Number of leading dense layers before MoE layers begin.
            moe_intermediate_size: Hidden width of each routed expert.
            shared_intermediate_size: Hidden width of the shared expert.
            intermediate_size: Optional Hub metadata alias; defaults to
                ``moe_intermediate_size``.
            num_experts: Number of routed experts per MoE layer.
            num_experts_per_tok: Active routed experts selected per token.
            moe_routed_scaling_factor: Combine-weight multiplier (default ``sqrt(8)``).
            moe_expert_output_rms_norm: Enable per-expert post-output RMSNorm.
            moe_routing_method: Routing identifier stored in Hub configs.
            moe_load_balance_strategy: Load-balance identifier stored in Hub configs.
            moe_latent_size: Latent MoE metadata stored in Hub configs.
            model_flavor: Flavor tag stored in Hub configs (e.g. ``"55b"``).
            source_tp_size: Source TP metadata stored in Hub configs.
            max_position_embeddings: Maximum sequence length.
            initializer_range: Weight initialization stddev.
            rms_norm_eps: RMSNorm epsilon. Defaults to ``1e-12``.
            use_cache: Whether KV caching is enabled by default.
            rope_theta: RoPE base frequency for sliding-attention layers.
            rope_parameters: Flat or per-layer-type RoPE configuration dict.
            rope_scaling: Optional legacy RoPE scaling dict.
            sliding_window: Sliding-window size for local attention layers (defaults
                to ``512``, or ``local_attention_window`` if passed in ``kwargs``).
            global_attention_every_n_layers: Every ``n``-th layer uses global NoPE
                attention.
            global_attention_scale: Optional attention logit scale for global layers.
            layer_types: Explicit per-layer attention schedule.
            mlp_layer_types: Explicit per-layer FFN schedule (``"dense"`` / ``"sparse"``).
            attention_bias: Whether attention projections use bias.
            attention_dropout: Attention dropout probability.
            hidden_act: Activation function name (default ``"relu2"``).
            output_router_logits: Whether forward outputs router logits by default.
            router_aux_loss_coef: Optional MoE router auxiliary loss coefficient.
            tie_word_embeddings: Whether input embeddings and LM head share weights.
            pad_token_id: Padding token ID.
            eos_token_id: End-of-sequence token ID(s).
            bos_token_id: Beginning-of-sequence token ID.
            **kwargs: Legacy aliases (e.g. ``local_attention_window``) and
                :class:`EasyDeLBaseConfig` kwargs.

        Raises:
            ValueError: If layer counts, head geometry, routing parameters, or
                attention/MLP schedules are invalid.
        """
        local_window_alias = kwargs.pop("local_attention_window", None)
        if sliding_window is None:
            sliding_window = 512 if local_window_alias is None else int(local_window_alias)
        else:
            sliding_window = int(sliding_window)

        if int(num_hidden_layers) <= 0:
            raise ValueError(f"`num_hidden_layers` must be positive, got {num_hidden_layers}.")
        if int(num_attention_heads) <= 0:
            raise ValueError(f"`num_attention_heads` must be positive, got {num_attention_heads}.")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if int(num_key_value_heads) <= 0 or int(num_attention_heads) % int(num_key_value_heads) != 0:
            raise ValueError(
                f"`num_attention_heads` ({num_attention_heads}) must be divisible by "
                f"`num_key_value_heads` ({num_key_value_heads})."
            )
        if head_dim is None:
            if int(hidden_size) % int(num_attention_heads) != 0:
                raise ValueError(
                    f"`hidden_size` ({hidden_size}) must be divisible by "
                    f"`num_attention_heads` ({num_attention_heads}) when `head_dim` is omitted."
                )
            head_dim = int(hidden_size) // int(num_attention_heads)
        else:
            head_dim = int(head_dim)
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"`head_dim` must be a positive even integer, got {head_dim}.")
        if int(global_attention_every_n_layers) <= 0:
            raise ValueError(
                f"`global_attention_every_n_layers` must be positive, got {global_attention_every_n_layers}."
            )
        if global_attention_scale is not None and float(global_attention_scale) <= 0.0:
            raise ValueError(f"`global_attention_scale` must be positive when set, got {global_attention_scale}.")
        if int(num_dense_blocks) < 0:
            raise ValueError(f"`num_dense_blocks` must be non-negative, got {num_dense_blocks}.")
        if sliding_window <= 0:
            raise ValueError(f"`sliding_window` must be positive, got {sliding_window}.")

        if layer_types is None:
            resolved_layer_types = [
                "sliding_attention" if (layer_idx + 1) % int(global_attention_every_n_layers) else "full_attention"
                for layer_idx in range(int(num_hidden_layers))
            ]
        else:
            resolved_layer_types = list(layer_types)

        if mlp_layer_types is None:
            resolved_mlp_layer_types = [
                "dense" if layer_idx < int(num_dense_blocks) else "sparse" for layer_idx in range(int(num_hidden_layers))
            ]
        else:
            resolved_mlp_layer_types = list(mlp_layer_types)

        if "sparse" in resolved_mlp_layer_types:
            if int(num_experts) <= 0:
                raise ValueError(f"`num_experts` must be positive, got {num_experts}.")
            if not 0 < int(num_experts_per_tok) <= int(num_experts):
                raise ValueError(
                    f"`num_experts_per_tok` ({num_experts_per_tok}) must be in [1, num_experts ({num_experts})]."
                )

        normalized_rope_params, resolved_rope_theta = _normalize_rope_parameters(
            rope_parameters,
            rope_theta=float(rope_theta),
            rope_scaling=rope_scaling,
        )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.first_dense_intermediate_size = int(first_dense_intermediate_size)
        self.num_dense_blocks = int(num_dense_blocks)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_intermediate_size = int(shared_intermediate_size)
        self.intermediate_size = int(moe_intermediate_size if intermediate_size is None else intermediate_size)
        self.num_experts = int(num_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_routed_scaling_factor = float(moe_routed_scaling_factor)
        self.moe_expert_output_rms_norm = bool(moe_expert_output_rms_norm)
        self.moe_routing_method = str(moe_routing_method)
        self.moe_load_balance_strategy = str(moe_load_balance_strategy)
        self.moe_latent_size = int(moe_latent_size) if moe_latent_size is not None else 0
        self.model_flavor = model_flavor
        self.source_tp_size = int(source_tp_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_cache = bool(use_cache)
        self.rope_theta = float(resolved_rope_theta)
        self.rope_scaling = None if rope_scaling is None else dict(rope_scaling)
        self.sliding_window = int(sliding_window)
        self.global_attention_every_n_layers = int(global_attention_every_n_layers)
        self.global_attention_scale = None if global_attention_scale is None else float(global_attention_scale)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.hidden_act = str(hidden_act)
        self.output_router_logits = bool(output_router_logits)
        self.router_aux_loss_coef = float(router_aux_loss_coef)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.layer_types: list[str] = resolved_layer_types
        self.mlp_layer_types: list[str] = resolved_mlp_layer_types
        self.validate_layer_type()

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Preserve normalized per-layer-type RoPE params (with full_attention=None NoPE)
        # after EasyDeLBaseConfig / PretrainedConfig initialization hooks run.
        self.layer_types = resolved_layer_types
        self.mlp_layer_types = resolved_mlp_layer_types
        object.__setattr__(self, "rope_parameters", normalized_rope_params)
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
        """Preserve Ergo's ``{"sliding_attention": {...}, "full_attention": None}`` layout.

        :meth:`EasyDeLBaseConfig._backfill_rope_parameters` replaces ``None`` layer entries
        with a default RoPE dictionary. Ergo global ``"full_attention"`` layers use NoPE
        (``None``), so we normalize via :func:`_normalize_rope_parameters` without inventing
        RoPE entries for global layers.
        """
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
        """Validate ``layer_types`` and ``mlp_layer_types`` lengths and entries.

        Raises:
            ValueError: If either schedule has invalid entries or length mismatch.
        """
        layer_types = getattr(self, "layer_types", None)
        if layer_types is not None:
            if not isinstance(layer_types, list) or len(layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"`layer_types` must be a list of length `num_hidden_layers` ({self.num_hidden_layers}), "
                    f"got {len(layer_types) if isinstance(layer_types, list) else type(layer_types).__name__}."
                )
            bad = [lt for lt in layer_types if lt not in _VALID_LAYER_TYPES]
            if bad:
                raise ValueError(f"`layer_types` entries must be in {sorted(_VALID_LAYER_TYPES)}, got {bad}.")

        mlp_layer_types = getattr(self, "mlp_layer_types", None)
        if mlp_layer_types is not None:
            if not isinstance(mlp_layer_types, list) or len(mlp_layer_types) != self.num_hidden_layers:
                raise ValueError(
                    f"`mlp_layer_types` must be a list of length `num_hidden_layers` ({self.num_hidden_layers}), "
                    f"got {len(mlp_layer_types) if isinstance(mlp_layer_types, list) else type(mlp_layer_types).__name__}."
                )
            bad_mlp = [mt for mt in mlp_layer_types if mt not in _VALID_MLP_LAYER_TYPES]
            if bad_mlp:
                raise ValueError(
                    f"`mlp_layer_types` entries must be in {sorted(_VALID_MLP_LAYER_TYPES)}, got {bad_mlp}."
                )

    @property
    def n_routed_experts(self) -> int:
        """Alias for ``num_experts`` consumed by generic EasyDeL MoE helpers."""
        return self.num_experts

    @n_routed_experts.setter
    def n_routed_experts(self, value: int) -> None:
        self.num_experts = int(value)

    def is_sliding_attention_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses local sliding-window RoPE attention."""
        return self.layer_types[layer_idx] == "sliding_attention"

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses global NoPE attention."""
        return self.layer_types[layer_idx] == "full_attention"

    def is_dense_mlp_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses the dense MLP instead of MoE."""
        return self.mlp_layer_types[layer_idx] == "dense"

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses sparse MoE."""
        return self.mlp_layer_types[layer_idx] == "sparse"

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer attention mask details for caching and eSurge scheduling.

        Maps ``"sliding_attention"`` layers to ``AttnMaskType.SLIDING`` with
        ``size=self.sliding_window`` and ``"full_attention"`` layers to
        ``AttnMaskType.FULL``.
        """
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx, layer_type in enumerate(self.layer_types):
                mapping[layer_idx] = AttnMaskDetail(
                    mask_type=AttnMaskType.from_hf(layer_type),
                    size=self.sliding_window if layer_type == "sliding_attention" else None,
                )
        return self._apply_loop_mask_details(mapping) or {}


__all__ = ["ErgoConfig"]
