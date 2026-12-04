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

"""Configuration for the NVIDIA Nemotron-H hybrid Mamba-2 / Attention / MoE architecture.

Defines :class:`NemotronHConfig`, supporting the full Nemotron-H model family:

- **Nemotron-3 Nano (30B-A3B)**: Hybrid Mamba-2 (``M``), NoPE GQA Attention (``*``),
  and squared-ReLU MoE (``E``) blocks specified via ``hybrid_override_pattern``.
- **Nemotron-3 Super (120B-A12B)**: Adds LatentMoE bottlenecks (``moe_latent_size``,
  ``fc1_latent_proj``, ``fc2_latent_proj``) and multi-token prediction metadata
  (``num_nextn_predict_layers``, ``mtp_hybrid_override_pattern``).
- **Nemotron-3.5 Lightning (30B-A3B)** and **Nemotron-3.5 VL text backbones**:
  Specify per-layer block schedules through ``layers_block_type`` /
  ``mtp_layers_block_type`` lists and optional extended ``time_step_limit`` JSON
  encodings.
"""

from __future__ import annotations

import typing as tp

from eformer.loggings import get_logger

from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType

logger = get_logger(__name__)

_PATTERN_TO_BLOCK_TYPE: tp.Final[dict[str, str]] = {
    "M": "linear_attention",
    "*": "full_attention",
    "-": "mlp",
    "E": "moe",
}

_BLOCK_TYPE_TO_PATTERN: tp.Final[dict[str, str]] = {
    "linear_attention": "M",
    "full_attention": "*",
    "mlp": "-",
    "moe": "E",
}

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


def _parse_float_bound(value: tp.Any) -> float:
    """Parse a float bound that may use HF JSON ``{"__float__": "Infinity"}`` encoding.

    Args:
        value: Numeric value, string float, or HuggingFace JSON float dict.

    Returns:
        Parsed Python ``float``.

    Raises:
        ValueError: If the value cannot be parsed as a float.
    """
    if isinstance(value, dict) and "__float__" in value:
        return float(value["__float__"])
    return float(value)


def _normalize_time_step_limit(
    limit: tp.Sequence[tp.Any] | None,
) -> tuple[float, float]:
    """Normalize ``time_step_limit`` into a canonical ``(min, max)`` float pair.

    Args:
        limit: Two-element sequence of bounds (supporting ``{"__float__": "Infinity"}``)
            or ``None`` for ``(0.0, inf)``.

    Returns:
        Two-tuple ``(lower, upper)`` of floats.

    Raises:
        ValueError: If ``limit`` is not a two-element sequence or has ``lower > upper``.
    """
    if limit is None:
        return (0.0, float("inf"))
    if not isinstance(limit, (list, tuple)) or len(limit) != 2:
        raise ValueError(f"`time_step_limit` must be a 2-element sequence, got {limit!r}.")
    lower = _parse_float_bound(limit[0])
    upper = _parse_float_bound(limit[1])
    if lower > upper:
        raise ValueError(f"`time_step_limit` lower bound ({lower}) cannot exceed upper bound ({upper}).")
    return (lower, upper)


def _pattern_to_block_types(pattern: str, *, param_name: str = "hybrid_override_pattern") -> list[str]:
    """Convert a Nemotron-H pattern string (``M``, ``*``, ``-``, ``E``) to canonical block types.

    Args:
        pattern: Pattern string where ``M`` is Mamba-2 (``linear_attention``),
            ``*`` is Attention (``full_attention``), ``-`` is dense MLP (``mlp``),
            and ``E`` is MoE (``moe``).
        param_name: Parameter name used in error messages.

    Returns:
        List of canonical block-type names.

    Raises:
        ValueError: If ``pattern`` is empty or contains unsupported characters.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"`{param_name}` must be a non-empty string, got {pattern!r}.")
    invalid = sorted({ch for ch in pattern if ch not in _PATTERN_TO_BLOCK_TYPE})
    if invalid:
        valid = ", ".join(repr(k) for k in _PATTERN_TO_BLOCK_TYPE)
        raise ValueError(f"`{param_name}` contains invalid characters {invalid}; valid characters are {valid}.")
    return [_PATTERN_TO_BLOCK_TYPE[ch] for ch in pattern]


def _normalize_block_types(
    block_types: tp.Sequence[str],
    *,
    param_name: str = "layers_block_type",
) -> list[str]:
    """Validate and canonicalize a per-layer block-type sequence.

    Accepts both legacy NVIDIA names (``"mamba"``, ``"attention"``) and canonical
    HuggingFace / EasyDeL names (``"linear_attention"``, ``"full_attention"``,
    ``"mlp"``, ``"moe"``).

    Args:
        block_types: Sequence of per-layer block-type names.
        param_name: Parameter name used in error messages.

    Returns:
        Canonical list of block types drawn from
        ``{"linear_attention", "full_attention", "mlp", "moe"}``.

    Raises:
        ValueError: If ``block_types`` is not a non-empty sequence of recognized names.
    """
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
class NemotronHConfig(EasyDeLBaseConfig):
    """Configuration class for NVIDIA Nemotron-H hybrid models.

    Nemotron-H interleaves single-mixer decoder blocks according to a per-layer
    schedule (``layers_block_type`` or legacy ``hybrid_override_pattern``):

    - ``"linear_attention"`` (``M`` / ``"mamba"``): Mamba-2 selective state-space
      mixer with causal depthwise 1D convolution and grouped gated RMSNorm.
    - ``"full_attention"`` (``*`` / ``"attention"``): Grouped-query causal attention
      without rotary position embeddings (NoPE).
    - ``"mlp"`` (``-``): Non-gated two-layer feedforward block (squared ReLU by
      default, ``mlp_hidden_act="relu2"``).
    - ``"moe"`` (``E``): Sparse Mixture-of-Experts with sigmoid grouped top-k routing
      and ``e_score_correction_bias``, non-gated squared-ReLU routed experts,
      shared experts, and optional LatentMoE projections (``moe_latent_size``).

    Attributes:
        vocab_size: Token vocabulary size.
        hidden_size: Residual stream hidden dimension.
        layers_block_type: Canonical per-layer block schedule using
            ``"linear_attention"``, ``"full_attention"``, ``"mlp"``, and ``"moe"``.
        num_hidden_layers: Total number of decoder blocks (equals
            ``len(layers_block_type)``).
        num_attention_heads: Number of query heads in attention blocks.
        num_key_value_heads: Number of KV heads for GQA in attention blocks.
        head_dim: Per-head attention dimension (may be decoupled from
            ``hidden_size // num_attention_heads``).
        intermediate_size: Intermediate width for dense ``"mlp"`` blocks.
        mlp_hidden_act: Activation function for dense, routed, and shared MLPs
            (default ``"relu2"``).
        mamba_num_heads: Number of heads in Mamba-2 blocks.
        mamba_head_dim: Per-head state dimension in Mamba-2 blocks.
        ssm_state_size: SSM latent state width (``d_state``).
        n_groups: Number of B/C groups (and grouped RMSNorm groups) in Mamba-2 blocks.
        conv_kernel: Causal depthwise convolution kernel width in Mamba-2 blocks.
        expand: Expansion factor metadata for Mamba-2 blocks.
        chunk_size: SSD scan chunk size.
        time_step_min: Lower bound for log-uniform ``dt_bias`` init and ``dt`` clamp.
        time_step_max: Upper bound for log-uniform ``dt_bias`` init.
        time_step_limit: ``(min, max)`` tuple clamping discretized time steps.
        time_step_floor: Floor applied during ``dt_bias`` initialization.
        use_conv_bias: Whether Mamba-2 ``conv1d`` includes a bias term.
        mamba_proj_bias: Mamba projection bias compatibility flag.
        mamba_hidden_act: Activation applied after Mamba-2 ``conv1d``.
        mamba_ssm_cache_dtype: Storage dtype name for Mamba-2 recurrent cache states.
        n_routed_experts: Total number of routed experts in MoE blocks.
        n_shared_experts: Number of shared experts in MoE blocks.
        moe_intermediate_size: Intermediate width of each routed expert.
        moe_shared_expert_intermediate_size: Intermediate width of the shared expert.
        moe_latent_size: Optional latent projection width for LatentMoE
            (``fc1_latent_proj`` / ``fc2_latent_proj``). ``None`` disables latent
            projection.
        num_experts_per_tok: Number of routed experts selected per token.
        routed_scaling_factor: Scalar multiplier on routed expert combine weights.
        n_group: Number of router expert groups.
        topk_group: Number of router groups eligible per token.
        norm_topk_prob: Whether to normalize top-k sigmoid routing weights.
        num_nextn_predict_layers: Number of multi-token prediction layers stored in
            checkpoints (metadata; MTP heads are excluded from base causal LM forward).
        mtp_layers_block_type: Canonical per-layer block schedule for MTP layers.
    """

    model_type: str = "nemotron_h"
    attribute_map: tp.ClassVar[dict[str, str]] = {
        "layer_types": "layers_block_type",
        "num_local_experts": "n_routed_experts",
    }
    keys_to_ignore_at_inference: tp.ClassVar[list[str]] = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 4096,
        layers_block_type: list[str] | None = None,
        num_hidden_layers: int | None = None,
        hybrid_override_pattern: str | None = None,
        tie_word_embeddings: bool = False,
        use_cache: bool = True,
        num_logits_to_keep: int = 1,
        pad_token_id: int | None = 0,
        bos_token_id: int | None = 1,
        eos_token_id: int | list[int] | None = 2,
        # Attention layer config
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 8,
        head_dim: int | None = 128,
        max_position_embeddings: int = 4096,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        sliding_window: int | None = None,
        # MLP layer config
        intermediate_size: int = 21504,
        mlp_hidden_act: str = "relu2",
        mlp_bias: bool = False,
        # Mamba-2 layer config
        use_mamba_kernels: bool = True,
        ssm_state_size: int = 128,
        mamba_num_heads: int = 128,
        mamba_head_dim: int = 64,
        mamba_hidden_act: str = "silu",
        n_groups: int = 8,
        conv_kernel: int = 4,
        expand: int = 2,
        time_step_min: float = 0.001,
        time_step_max: float = 0.1,
        time_step_limit: list[tp.Any] | tuple[tp.Any, ...] | None = (0.0, float("inf")),
        time_step_floor: float = 1e-4,
        use_conv_bias: bool = True,
        chunk_size: int = 128,
        mamba_proj_bias: bool = False,
        mamba_ssm_cache_dtype: str = "float32",
        # MoE / LatentMoE config
        n_routed_experts: int = 8,
        n_shared_experts: int = 1,
        moe_intermediate_size: int = 7688,
        moe_shared_expert_intermediate_size: int = 7688,
        moe_latent_size: int | None = None,
        moe_shared_expert_overlap: bool = True,
        num_experts_per_tok: int = 2,
        routed_scaling_factor: float = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.0,
        # Multi-token prediction metadata
        num_nextn_predict_layers: int = 0,
        mtp_layers_block_type: list[str] | None = None,
        mtp_hybrid_override_pattern: str | None = None,
        # General config
        use_bias: bool = False,
        initializer_range: float = 0.02,
        layer_norm_epsilon: float | None = None,
        residual_in_fp32: bool = False,
        hidden_dropout: float = 0.0,
        rescale_prenorm_residual: bool = True,
        # Legacy/compatibility fields present in published NVIDIA checkpoints (NoPE does not use RoPE)
        rope_theta: float = 10000.0,
        partial_rotary_factor: float = 1.0,
        **kwargs,
    ):
        """Initialize a :class:`NemotronHConfig`.

        Args:
            vocab_size: Vocabulary size. Defaults to ``131072``.
            hidden_size: Residual hidden dimension. Defaults to ``4096``.
            layers_block_type: Explicit per-layer block schedule (accepts both
                ``"mamba"``/``"attention"`` and ``"linear_attention"``/``"full_attention"``,
                plus ``"mlp"`` and ``"moe"``). Overrides ``hybrid_override_pattern``
                when both are supplied.
            num_hidden_layers: Optional layer count. When ``layers_block_type`` and
                ``hybrid_override_pattern`` are omitted, builds a repeating schedule
                of this length; otherwise derived from ``len(layers_block_type)``.
            hybrid_override_pattern: Compact pattern string of characters ``M``
                (Mamba-2), ``*`` (Attention), ``-`` (MLP), and ``E`` (MoE).
            tie_word_embeddings: Whether input embeddings and LM head share weights.
            use_cache: Whether inference returns KV/SSM caches by default.
            num_logits_to_keep: Number of trailing positions to keep in LM head
                during generation.
            pad_token_id: Padding token ID.
            bos_token_id: Beginning-of-sequence token ID.
            eos_token_id: End-of-sequence token ID (or list of IDs).
            num_attention_heads: Number of query attention heads.
            num_key_value_heads: Number of key/value heads for GQA. Defaults to
                ``num_attention_heads`` when ``None``.
            head_dim: Per-head attention width. Defaults to
                ``hidden_size // num_attention_heads`` when ``None``.
            max_position_embeddings: Maximum supported context length.
            attention_bias: Whether attention QKV/O projections have bias terms.
            attention_dropout: Dropout probability on attention weights.
            sliding_window: Optional sliding window size for attention layers.
            intermediate_size: Intermediate dimension of dense ``"mlp"`` blocks.
            mlp_hidden_act: Activation function for MLP and MoE expert blocks.
            mlp_bias: Whether dense MLP, MoE expert, and latent projections use bias.
            use_mamba_kernels: Compatibility flag retained from HF checkpoints.
            ssm_state_size: Mamba-2 SSM state size.
            mamba_num_heads: Number of Mamba-2 heads.
            mamba_head_dim: Per-head Mamba-2 dimension.
            mamba_hidden_act: Activation applied after Mamba-2 depthwise conv1d.
            n_groups: Number of Mamba-2 B/C groups (alias: ``mamba_n_groups``).
            conv_kernel: Mamba-2 conv1d kernel size (alias: ``mamba_d_conv``).
            expand: Mamba-2 expansion factor (alias: ``mamba_expand``).
            time_step_min: Minimum Mamba-2 time step (alias: ``mamba_dt_min``).
            time_step_max: Maximum Mamba-2 time step (alias: ``mamba_dt_max``).
            time_step_limit: ``(min, max)`` bounds for discretized Mamba-2 time steps
                (alias: ``mamba_dt_limit``).
            time_step_floor: Floor applied when initializing ``dt_bias``
                (alias: ``mamba_dt_init_floor``).
            use_conv_bias: Whether Mamba-2 ``conv1d`` has bias
                (alias: ``mamba_conv_bias``).
            chunk_size: Mamba-2 chunked scan size (alias: ``mamba_chunk_size``).
            mamba_proj_bias: Mamba projection bias compatibility flag.
            mamba_ssm_cache_dtype: Storage dtype name for Mamba-2 recurrent cache.
            n_routed_experts: Total number of routed experts (alias: ``num_local_experts``).
            n_shared_experts: Number of shared experts in MoE blocks.
            moe_intermediate_size: Intermediate width per routed expert.
            moe_shared_expert_intermediate_size: Intermediate width of shared experts.
            moe_latent_size: Optional latent width for LatentMoE bottlenecks.
            moe_shared_expert_overlap: Compatibility flag from NVIDIA checkpoints.
            num_experts_per_tok: Number of routed experts active per token.
            routed_scaling_factor: Multiplier applied to routed expert combine weights.
            n_group: Number of expert routing groups.
            topk_group: Number of routing groups kept per token.
            norm_topk_prob: Whether to renormalize selected top-k sigmoid scores.
            output_router_logits: Whether forward outputs include router logits by default.
            router_aux_loss_coef: Optional router load-balancing auxiliary loss weight.
            num_nextn_predict_layers: Number of multi-token prediction layers.
            mtp_layers_block_type: Explicit block-type list for MTP layers.
            mtp_hybrid_override_pattern: Pattern string for MTP layers.
            use_bias: Whether Mamba-2 ``in_proj`` and ``out_proj`` include bias.
            initializer_range: Standard deviation for parameter initialization.
            layer_norm_epsilon: RMSNorm epsilon (aliases: ``norm_eps``, ``rms_norm_eps``).
            residual_in_fp32: Whether to keep residual additions in float32.
            hidden_dropout: Hidden dropout probability.
            rescale_prenorm_residual: Whether to rescale ``out_proj`` init by
                ``1 / sqrt(num_hidden_layers)``.
            rope_theta: Retained for HF checkpoint config round-trip compatibility.
            partial_rotary_factor: Retained for HF checkpoint config round-trip
                compatibility.
            **kwargs: Legacy Mamba/norm aliases and :class:`EasyDeLBaseConfig` kwargs.

        Raises:
            ValueError: If block schedules, Mamba-2 head/group geometry, time-step
                bounds, or MoE group counts are invalid.
        """
        # Support legacy HuggingFace constructor aliases (configuration_nemotron_h.py v1/v2).
        if "mamba_n_groups" in kwargs:
            n_groups = kwargs.pop("mamba_n_groups")
        if "mamba_d_conv" in kwargs:
            conv_kernel = kwargs.pop("mamba_d_conv")
        if "mamba_expand" in kwargs:
            expand = kwargs.pop("mamba_expand")
        if "mamba_dt_min" in kwargs:
            time_step_min = kwargs.pop("mamba_dt_min")
        if "mamba_dt_max" in kwargs:
            time_step_max = kwargs.pop("mamba_dt_max")
        if "mamba_dt_limit" in kwargs:
            time_step_limit = kwargs.pop("mamba_dt_limit")
        if "mamba_dt_init_floor" in kwargs:
            time_step_floor = kwargs.pop("mamba_dt_init_floor")
        if "mamba_conv_bias" in kwargs:
            use_conv_bias = kwargs.pop("mamba_conv_bias")
        if "mamba_chunk_size" in kwargs:
            chunk_size = kwargs.pop("mamba_chunk_size")
        if "num_local_experts" in kwargs:
            n_routed_experts = kwargs.pop("num_local_experts")
        hidden_act_alias = kwargs.pop("hidden_act", None)
        if hidden_act_alias is not None and mlp_hidden_act == "relu2":
            mlp_hidden_act = str(hidden_act_alias)

        norm_eps_alias = kwargs.pop("norm_eps", None)
        rms_norm_eps_alias = kwargs.pop("rms_norm_eps", None)
        if layer_norm_epsilon is None:
            if norm_eps_alias is not None:
                layer_norm_epsilon = float(norm_eps_alias)
            elif rms_norm_eps_alias is not None:
                layer_norm_epsilon = float(rms_norm_eps_alias)
            else:
                layer_norm_epsilon = 1e-5
        else:
            layer_norm_epsilon = float(layer_norm_epsilon)

        layer_types_alias = kwargs.pop("layer_types", None)
        if layers_block_type is None and layer_types_alias is not None:
            layers_block_type = layer_types_alias

        if layers_block_type is not None:
            resolved_block_types = _normalize_block_types(layers_block_type, param_name="layers_block_type")
        elif hybrid_override_pattern is not None:
            resolved_block_types = _pattern_to_block_types(
                hybrid_override_pattern,
                param_name="hybrid_override_pattern",
            )
        elif num_hidden_layers is not None:
            if num_hidden_layers <= 0:
                raise ValueError(f"`num_hidden_layers` must be positive, got {num_hidden_layers}.")
            cycle = ("linear_attention", "full_attention", "moe", "mlp")
            resolved_block_types = [cycle[i % len(cycle)] for i in range(int(num_hidden_layers))]
        else:
            resolved_block_types = list(_DEFAULT_LAYERS_BLOCK_TYPE)

        if num_hidden_layers is not None and int(num_hidden_layers) != len(resolved_block_types):
            logger.warning(
                "NemotronHConfig: num_hidden_layers (%s) does not match layers_block_type length (%s); "
                "using layers_block_type length.",
                num_hidden_layers,
                len(resolved_block_types),
            )

        if mtp_layers_block_type is not None:
            resolved_mtp_block_types = _normalize_block_types(
                mtp_layers_block_type,
                param_name="mtp_layers_block_type",
            )
        elif mtp_hybrid_override_pattern is not None:
            resolved_mtp_block_types = _pattern_to_block_types(
                mtp_hybrid_override_pattern,
                param_name="mtp_hybrid_override_pattern",
            )
        else:
            resolved_mtp_block_types = list(_DEFAULT_MTP_LAYERS_BLOCK_TYPE)

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        if head_dim is None:
            head_dim = hidden_size // num_attention_heads

        if int(mamba_num_heads) <= 0 or int(mamba_head_dim) <= 0:
            raise ValueError(
                f"`mamba_num_heads` ({mamba_num_heads}) and `mamba_head_dim` ({mamba_head_dim}) must be positive."
            )
        if int(n_groups) <= 0 or int(mamba_num_heads) % int(n_groups) != 0:
            raise ValueError(f"`mamba_num_heads` ({mamba_num_heads}) must be divisible by `n_groups` ({n_groups}).")
        if not 0 < float(time_step_min) <= float(time_step_max):
            raise ValueError(f"Expected 0 < time_step_min ({time_step_min}) <= time_step_max ({time_step_max}).")
        if "moe" in resolved_block_types:
            if int(n_group) <= 0 or int(n_routed_experts) % int(n_group) != 0:
                raise ValueError(f"`n_routed_experts` ({n_routed_experts}) must be divisible by `n_group` ({n_group}).")
            if not 0 < int(topk_group) <= int(n_group):
                raise ValueError(f"`topk_group` ({topk_group}) must be in [1, n_group ({n_group})].")
            if not 0 < int(num_experts_per_tok) <= int(n_routed_experts):
                raise ValueError(
                    f"`num_experts_per_tok` ({num_experts_per_tok}) must be in [1, n_routed_experts ({n_routed_experts})]."
                )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = len(resolved_block_types)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.use_cache = bool(use_cache)
        self.num_logits_to_keep = int(num_logits_to_keep) if num_logits_to_keep is not None else 1

        # Attention config
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.sliding_window = sliding_window

        # MLP config
        self.intermediate_size = int(intermediate_size)
        self.mlp_hidden_act = str(mlp_hidden_act)
        self.mlp_bias = bool(mlp_bias)

        # Mamba-2 config
        self.use_mamba_kernels = bool(use_mamba_kernels)
        self.ssm_state_size = int(ssm_state_size)
        self.mamba_num_heads = int(mamba_num_heads)
        self.mamba_head_dim = int(mamba_head_dim)
        self.mamba_hidden_act = str(mamba_hidden_act)
        self.n_groups = int(n_groups)
        self.conv_kernel = int(conv_kernel)
        self.expand = int(expand)
        self.time_step_min = float(time_step_min)
        self.time_step_max = float(time_step_max)
        self.time_step_limit = _normalize_time_step_limit(time_step_limit)
        self.time_step_floor = float(time_step_floor)
        self.use_conv_bias = bool(use_conv_bias)
        self.chunk_size = int(chunk_size)
        self.mamba_proj_bias = bool(mamba_proj_bias)
        self.mamba_ssm_cache_dtype = str(mamba_ssm_cache_dtype)

        # MoE / LatentMoE config
        self.n_routed_experts = int(n_routed_experts)
        self.n_shared_experts = int(n_shared_experts)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.moe_shared_expert_intermediate_size = int(moe_shared_expert_intermediate_size)
        self.moe_latent_size = None if moe_latent_size is None else int(moe_latent_size)
        self.moe_shared_expert_overlap = bool(moe_shared_expert_overlap)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.output_router_logits = bool(output_router_logits)
        self.router_aux_loss_coef = float(router_aux_loss_coef)

        # MTP config
        self.num_nextn_predict_layers = int(num_nextn_predict_layers)
        self.mtp_layers_block_type: list[str] = resolved_mtp_block_types

        # General config
        self.use_bias = bool(use_bias)
        self.initializer_range = float(initializer_range)
        self.layer_norm_epsilon = float(layer_norm_epsilon)
        self.residual_in_fp32 = bool(residual_in_fp32)
        self.hidden_dropout = float(hidden_dropout)
        self.rescale_prenorm_residual = bool(rescale_prenorm_residual)
        self.rope_theta = float(rope_theta)
        self.partial_rotary_factor = float(partial_rotary_factor)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Assigned after ``super().__init__``: transformers 5.x collects the base
        # class's strict-dataclass ``validate_layer_type`` validator at decoration
        # time, which rejects Nemotron-H's ``"mlp"`` entries when aliased through
        # ``attribute_map = {"layer_types": "layers_block_type"}``.
        self.layers_block_type: list[str] = resolved_block_types
        self.validate_layer_type()

    def validate_layer_type(self) -> None:
        """Validate ``layers_block_type`` and ``mtp_layers_block_type`` against Nemotron-H block types.

        Raises:
            ValueError: If ``layers_block_type`` length mismatches ``num_hidden_layers``
                or either schedule contains an unsupported block type.
        """
        block_types = getattr(self, "layers_block_type", None)
        if block_types is not None:
            if not isinstance(block_types, list) or not block_types:
                raise ValueError(f"`layers_block_type` must be a non-empty list of strings, got {block_types!r}.")
            bad = [bt for bt in block_types if bt not in _VALID_CANONICAL_BLOCK_TYPES]
            if bad:
                raise ValueError(
                    f"`layers_block_type` entries must be in {sorted(_VALID_CANONICAL_BLOCK_TYPES)}, got {bad}."
                )
            num_hidden_layers = getattr(self, "num_hidden_layers", None)
            if num_hidden_layers is not None and len(block_types) != int(num_hidden_layers):
                raise ValueError(
                    f"`num_hidden_layers` ({num_hidden_layers}) must match `len(layers_block_type)` ({len(block_types)})."
                )
        mtp_types = getattr(self, "mtp_layers_block_type", None)
        if mtp_types is not None:
            if not isinstance(mtp_types, list) or not mtp_types:
                raise ValueError(f"`mtp_layers_block_type` must be a non-empty list of strings, got {mtp_types!r}.")
            bad_mtp = [bt for bt in mtp_types if bt not in _VALID_CANONICAL_BLOCK_TYPES]
            if bad_mtp:
                raise ValueError(
                    f"`mtp_layers_block_type` entries must be in {sorted(_VALID_CANONICAL_BLOCK_TYPES)}, got {bad_mtp}."
                )

    @property
    def hybrid_override_pattern(self) -> str:
        """Return the compact pattern string representation of ``layers_block_type``."""
        return "".join(_BLOCK_TYPE_TO_PATTERN[lt] for lt in self.layers_block_type)

    @hybrid_override_pattern.setter
    def hybrid_override_pattern(self, value: str) -> None:
        self.layers_block_type = _pattern_to_block_types(value, param_name="hybrid_override_pattern")
        self.num_hidden_layers = len(self.layers_block_type)

    @property
    def mtp_hybrid_override_pattern(self) -> str:
        """Return the compact pattern string representation of ``mtp_layers_block_type``."""
        return "".join(_BLOCK_TYPE_TO_PATTERN[lt] for lt in self.mtp_layers_block_type)

    @mtp_hybrid_override_pattern.setter
    def mtp_hybrid_override_pattern(self, value: str) -> None:
        self.mtp_layers_block_type = _pattern_to_block_types(value, param_name="mtp_hybrid_override_pattern")

    @property
    def rms_norm_eps(self) -> float:
        """Alias for ``layer_norm_epsilon`` consumed by EasyDeL normalization helpers."""
        return self.layer_norm_epsilon

    @rms_norm_eps.setter
    def rms_norm_eps(self, value: float) -> None:
        self.layer_norm_epsilon = float(value)

    @property
    def hidden_act(self) -> str:
        """Alias for ``mlp_hidden_act`` consumed by generic EasyDeL utilities."""
        return self.mlp_hidden_act

    @hidden_act.setter
    def hidden_act(self, value: str) -> None:
        self.mlp_hidden_act = str(value)

    @property
    def mamba_intermediate_size(self) -> int:
        """Compute the Mamba-2 inner projection width (``mamba_num_heads * mamba_head_dim``)."""
        return int(self.mamba_num_heads) * int(self.mamba_head_dim)

    @property
    def mamba_conv_dim(self) -> int:
        """Compute the Mamba-2 depthwise conv1d channel width."""
        return self.mamba_intermediate_size + 2 * int(self.n_groups) * int(self.ssm_state_size)

    @property
    def mamba_ssm_dtype(self) -> str:
        """Alias for ``mamba_ssm_cache_dtype`` recognized by EasyDeL recurrent cache allocation."""
        return self.mamba_ssm_cache_dtype

    @mamba_ssm_dtype.setter
    def mamba_ssm_dtype(self, value: str) -> None:
        self.mamba_ssm_cache_dtype = str(value)

    @property
    def moe_expert_hidden_size(self) -> int:
        """Input/output feature width of routed MoE experts (``moe_latent_size`` when set)."""
        return self.moe_latent_size if self.moe_latent_size is not None else self.hidden_size

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` is a full-attention block."""
        return self.layers_block_type[layer_idx] == "full_attention"

    def is_mamba_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` is a Mamba-2 (``linear_attention``) block."""
        return self.layers_block_type[layer_idx] == "linear_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` is an MoE block."""
        return self.layers_block_type[layer_idx] == "moe"

    def is_mlp_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` is a dense MLP block."""
        return self.layers_block_type[layer_idx] == "mlp"

    def get_mask_details(self) -> dict[int, AttnMaskDetail] | None:
        """Return per-layer attention mask details when sliding-window or loop masking is active."""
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
