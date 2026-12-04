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

"""Configuration classes for Qwen4-MoE (multimodal hybrid GDN/QSA MoE).

Three classes mirror the official Hugging Face ``transformers`` v5.26.0
``qwen4_moe`` layout and checkpoint schema:

- :class:`Qwen4MoeVisionConfig` (``qwen4_moe_vision``): Qwen3-VL-style vision
  encoder with axial 2-D RoPE and a PatchMerger projecting into the text width.
- :class:`Qwen4MoeTextConfig` (``qwen4_moe_text``): hybrid GatedDeltaNet
  (``linear_attention``) / Qwen Sparse Attention (``indexed_attention``) MoE
  decoder with hyper-connections, Per-Layer Embedding (PLE) hashed n-gram
  tables, and optional Multi-Token Prediction (MTP) layers.
- :class:`Qwen4MoeConfig` (``qwen4_moe``): top-level multimodal composition.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping

from easydel.infra.base_config import EasyDeLBaseConfig
from easydel.infra.factory import register_config
from easydel.infra.utils import AttnMaskDetail, AttnMaskType

_CANONICAL_LAYER_TYPES: typing.Final[frozenset[str]] = frozenset({"linear_attention", "indexed_attention"})
_LAYER_TYPE_ALIASES: typing.Final[dict[str, str]] = {
    "linear_attention": "linear_attention",
    "indexed_attention": "indexed_attention",
    "full_attention": "indexed_attention",
    "qwen_sparse_attention": "indexed_attention",
}
_VALID_OUTPUT_GATE_TYPES: typing.Final[frozenset[str]] = frozenset({"sigmoid", "silu"})
_VALID_NGRAM_SHARDING_AXES: typing.Final[frozenset[str]] = frozenset({"dp", "fsdp", "ep", "tp", "sp"})
_QSA_FIELDS: typing.Final[tuple[str, ...]] = (
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
)
_DEFAULT_ROPE_THETA: typing.Final[float] = 10000000.0
_DEFAULT_PARTIAL_ROTARY_FACTOR: typing.Final[float] = 0.25


@register_config("qwen4_moe_vision")
class Qwen4MoeVisionConfig(EasyDeLBaseConfig):
    """Configuration for the Qwen4-MoE vision encoder.

    Follows the Qwen3-VL-style ViT architecture with learned interpolated 2-D
    position embeddings, axial rotary embeddings, and a PatchMerger projecting
    to ``out_hidden_size``.

    Args:
        depth: Number of vision transformer blocks. Defaults to 27.
        hidden_size: Vision hidden width. Defaults to 1152.
        hidden_act: Vision MLP activation function. Defaults to ``"gelu_pytorch_tanh"``.
        intermediate_size: Vision MLP intermediate width. Defaults to 4304.
        num_heads: Number of vision self-attention heads. Defaults to 16.
        in_channels: Number of input image channels. Defaults to 3.
        patch_size: Spatial patch size (int or 2-tuple/list). Defaults to 16.
        spatial_merge_size: Spatial downsampling factor of the PatchMerger. Defaults to 2.
        temporal_patch_size: Temporal patch size for video inputs. Defaults to 2.
        out_hidden_size: Projected output width matching the text hidden size. Defaults to 2048.
        num_position_embeddings: Number of learned 2-D position embeddings (48 x 48). Defaults to 2304.
        initializer_range: Standard deviation for parameter initialization. Defaults to 0.02.
        rope_parameters: Optional rotary embedding configuration dict. Defaults to ``None``
            (normalized to axial RoPE by :class:`EasyDeLBaseConfig`).
        deepstack_visual_indexes: Optional layer indices for deepstack visual features.
            Defaults to an empty list.
        **kwargs: Additional keyword arguments forwarded to :class:`EasyDeLBaseConfig`.
    """

    model_type = "qwen4_moe_vision"
    # Matches HF: the vision rotary module uses ``rope_type="axial"``.
    default_rope_type = "axial"
    base_config_key = "vision_config"
    attribute_map: typing.ClassVar = {
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "depth",
    }

    def __init__(
        self,
        depth: int = 27,
        hidden_size: int = 1152,
        hidden_act: str = "gelu_pytorch_tanh",
        intermediate_size: int = 4304,
        num_heads: int = 16,
        in_channels: int = 3,
        patch_size: int | list[int] | tuple[int, int] = 16,
        spatial_merge_size: int = 2,
        temporal_patch_size: int | list[int] | tuple[int, int] = 2,
        out_hidden_size: int = 2048,
        num_position_embeddings: int = 2304,
        initializer_range: float = 0.02,
        rope_parameters: dict[str, typing.Any] | None = None,
        deepstack_visual_indexes: list[int] | None = None,
        **kwargs,
    ):
        """Initialize the Qwen4-MoE vision configuration."""
        # Let EasyDeLBaseConfig normalize rope_parameters (filling the HF ``axial``
        # default when unset) rather than overwriting it with ``None`` afterwards.
        if rope_parameters is not None:
            kwargs["rope_parameters"] = dict(rope_parameters)
        super().__init__(**kwargs)
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.num_attention_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self.deepstack_visual_indexes = [] if deepstack_visual_indexes is None else list(deepstack_visual_indexes)
        self.embed_dim = hidden_size


@register_config("qwen4_moe_text")
class Qwen4MoeTextConfig(EasyDeLBaseConfig):
    """Configuration for the Qwen4-MoE language model backbone.

    Hybrid decoder interleaving GatedDeltaNet (``"linear_attention"``) and Qwen
    Sparse Attention (``"indexed_attention"``) layers with:

    - Partial interleaved mRoPE and an optional block top-k QSA token indexer.
    - Sparse Mixture-of-Experts with a gated shared expert.
    - Multi-stream hyper-connections (``hc_count``, ``hc_lowrank``).
    - Optional Per-Layer Embedding (PLE) hashed n-gram tables on selected
      1-indexed ``linear_attention`` layers.
    - Optional Multi-Token Prediction (MTP) layers supporting both HF v5.26.0
      fields (``num_mtp_layers`` / ``mtp_layer_types``) and legacy checkpoint
      fields (``mtp_num_hidden_layers`` / ``mtp``).

    Args:
        vocab_size: Vocabulary size. Defaults to 248320.
        hidden_size: Hidden dimension. Defaults to 2048.
        num_hidden_layers: Number of decoder layers. Defaults to 40.
        num_attention_heads: Number of query attention heads. Defaults to 16.
        num_key_value_heads: Number of key/value heads (GQA). Defaults to 2.
        head_dim: Per-head attention width. Defaults to 256.
        hidden_act: MLP activation function. Defaults to ``"silu"``.
        max_position_embeddings: Maximum sequence length. Defaults to 32768.
        initializer_range: Standard deviation for parameter initialization. Defaults to 0.02.
        rms_norm_eps: Epsilon for RMS normalization. Defaults to 1e-6.
        use_cache: Whether inference returns KV/SSM caches by default. Defaults to ``True``.
        tie_word_embeddings: Whether input and output embeddings are tied. Defaults to ``False``.
        bos_token_id: Beginning-of-sequence token ID. Defaults to ``None``.
        eos_token_id: End-of-sequence token ID (or list of IDs). Required when
            ``ple_layer_ids`` is non-empty. Defaults to ``None``.
        pad_token_id: Padding token ID. Defaults to ``None``.
        rope_theta: Optional RoPE base period reconciled bidirectionally with
            ``rope_parameters["rope_theta"]``. Defaults to ``None`` (resolves to ``10000000.0``).
        partial_rotary_factor: Optional fraction of ``head_dim`` rotated by RoPE,
            reconciled bidirectionally with ``rope_parameters["partial_rotary_factor"]``.
            Defaults to ``None`` (resolves to ``0.25`` when ``rope_parameters`` is ``None``).
        rope_parameters: Optional HF v5 RoPE configuration dict. When ``None``,
            defaults to interleaved mRoPE with ``rope_theta=10000000.0``,
            ``partial_rotary_factor=0.25``, and ``mrope_section=[11, 11, 10]``.
        attention_bias: Whether attention projections use bias. Defaults to ``False``.
        attention_dropout: Attention dropout probability. Defaults to 0.0.
        full_attention_interval: Interval between ``"indexed_attention"`` layers
            when ``layer_types`` is omitted. Defaults to 4.
        layer_types: Per-layer attention schedule. Both ``"full_attention"`` and
            ``"qwen_sparse_attention"`` normalize to ``"indexed_attention"``.
        linear_conv_kernel_dim: Depthwise conv kernel width for linear attention. Defaults to 4.
        linear_key_head_dim: Key head dimension for linear attention. Defaults to 128.
        linear_value_head_dim: Value head dimension for linear attention. Defaults to 128.
        linear_num_key_heads: Number of key heads in linear attention. Defaults to 16.
        linear_num_value_heads: Number of value heads in linear attention. Defaults to 32.
        mamba_ssm_dtype: Storage dtype name for recurrent SSM state. Defaults to ``"float32"``.
        linear_attention_separate_proj: Whether linear attention uses separate QKV/Z/B/A
            projections. Defaults to ``True``.
        linear_attention_merged_split_proj: Whether linear attention uses merged-split
            projections (mutually exclusive with ``linear_attention_separate_proj``).
            Defaults to ``False``.
        use_grouped_gdr_prefill: Use grouped GDR prefill kernel when available. Defaults to ``True``.
        use_ragged_gdr: Use ragged GDR execution for paged serving. Defaults to ``True``.
        ragged_gdr_chunk_size: Chunk size for ragged GDR execution. Defaults to 16.
        force_recurrent_scan_prefill: Force recurrent scan during prefill. Defaults to ``False``.
        recurrent_scan_prefill_max_seq_len: Max sequence length for recurrent scan prefill.
            Defaults to 64.
        force_dp_recurrent_scan_prefill: Force DP recurrent scan during prefill. Defaults to ``False``.
        dp_recurrent_scan_prefill_max_seq_len: Max sequence length for DP recurrent scan prefill.
            Defaults to 64.
        attn_output_gate: Whether attention applies an output gate. Defaults to ``True``.
        use_scan_mlp: Whether to chunk MLP evaluation via scan. Defaults to ``False``.
        scan_mlp_chunk_size: Token chunk size for scanned MLP evaluation. Defaults to 1024.
        indexer_n_heads: Number of QSA indexer query heads (set all five ``indexer_*``
            fields to ``None`` to disable QSA). Defaults to 4.
        indexer_kv_heads: Number of QSA indexer key heads (must be 1 when QSA is enabled).
            Defaults to 1.
        indexer_head_dim: Per-head width of the QSA indexer. Defaults to 256.
        indexer_budget: Maximum tokens selected by QSA per query. Defaults to 2048.
        indexer_compress_ratio: Consecutive keys averaged per QSA index block. Defaults to 4.
        indexer_aux_loss_coef: Non-negative weight for QSA indexer distillation loss.
            Defaults to 0.0.
        hc_count: Number of hyper-connection residual streams (must be ``> 1``). Defaults to 4.
        hc_lowrank: Bottleneck rank of the hyper-connection input mixer (must be ``> 0``).
            Defaults to 320.
        ple_layer_ids: One-indexed decoder layer IDs using Per-Layer Embedding (PLE).
            Defaults to an empty list.
        ple_embed_dim: Concatenated n-gram embedding dimension per PLE module.
            Defaults to ``hidden_size``.
        ple_conv_kernel_size: Kernel size of the PLE depthwise convolution. Defaults to 4.
        ngram_size: Largest token n-gram order represented by PLE. Defaults to 3.
        heads_per_ngram: Number of hashed embedding heads per n-gram order. Defaults to 8.
        ngram_vocab_size_base: Lower bound for per-head prime vocabulary sizing.
            Defaults to 20000000.
        make_ngram_vocab_size_divisible_by: Alignment divisor for combined n-gram vocabulary.
            Defaults to 128.
        seed: Deterministic seed for per-layer n-gram hash multipliers. Defaults to 1234.
        split_ngram_parts: Number of checkpoint shards per PLE n-gram table. Defaults to 512.
        ngram_table_dtype: Optional storage dtype name for PLE n-gram tables. Defaults to ``None``.
        ngram_sharding_axis: Mesh axis used to shard PLE n-gram tables
            (``"dp"``, ``"fsdp"``, ``"ep"``, ``"tp"``, or ``"sp"``). Defaults to ``"tp"``.
        moe_intermediate_size: Intermediate width of each routed expert. Defaults to 512.
        shared_expert_intermediate_size: Intermediate width of the shared expert. Defaults to 512.
        num_experts_per_tok: Active routed experts per token. Defaults to 10.
        num_experts: Total number of routed experts. Defaults to 512.
        norm_topk_prob: Whether to renormalize selected top-k router weights. Defaults to ``True``.
        output_router_logits: Whether forward returns router logits by default. Defaults to ``False``.
        router_aux_loss_coef: MoE load-balancing auxiliary loss coefficient. Defaults to 0.001.
        mlp_only_layers: Optional 0-indexed layer IDs that use dense MLPs instead of MoE.
            Defaults to an empty list.
        intermediate_size: Dense MLP intermediate width. Defaults to ``4 * hidden_size``.
        output_gate_type: Activation for the linear-attention output gate (``"sigmoid"``
            or ``"silu"``). When ``None``, falls back to ``hidden_act``. Defaults to ``None``.
        num_mtp_layers: Number of Multi-Token Prediction (MTP) layers. Falls back to
            ``mtp_num_hidden_layers`` or ``mtp["num_hidden_layers"]`` when ``None``.
        mtp_layer_types: Attention types for each MTP layer. Defaults to
            ``["indexed_attention"] * num_mtp_layers`` when ``num_mtp_layers`` is positive.
        mtp: Optional legacy MTP sub-configuration mapping from checkpoints.
        mtp_num_hidden_layers: Legacy alias for ``num_mtp_layers`` kept synchronized on
            ``self.mtp_num_hidden_layers`` as an ``int``.
        mtp_use_dedicated_embeddings: Whether MTP layers use dedicated token embeddings.
            Defaults to ``False``.
        mtp_loss_coef: Non-negative loss weight for MTP training. Defaults to 0.3.
        **kwargs: Additional keyword arguments forwarded to :class:`EasyDeLBaseConfig`.
    """

    model_type = "qwen4_moe_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference: typing.ClassVar = ["past_key_values"]
    ignore_keys_at_rope_validation: typing.ClassVar[set[str]] = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        rope_theta: float | None = None,
        partial_rotary_factor: float | None = None,
        rope_parameters: dict[str, typing.Any] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        full_attention_interval: int = 4,
        layer_types: list[str] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        mamba_ssm_dtype: str = "float32",
        linear_attention_separate_proj: bool = True,
        linear_attention_merged_split_proj: bool = False,
        use_grouped_gdr_prefill: bool = True,
        use_ragged_gdr: bool = True,
        ragged_gdr_chunk_size: int = 16,
        force_recurrent_scan_prefill: bool = False,
        recurrent_scan_prefill_max_seq_len: int = 64,
        force_dp_recurrent_scan_prefill: bool = False,
        dp_recurrent_scan_prefill_max_seq_len: int = 64,
        attn_output_gate: bool = True,
        use_scan_mlp: bool = False,
        scan_mlp_chunk_size: int = 1024,
        indexer_n_heads: int | None = 4,
        indexer_kv_heads: int | None = 1,
        indexer_head_dim: int | None = 256,
        indexer_budget: int | None = 2048,
        indexer_compress_ratio: int | None = 4,
        indexer_aux_loss_coef: float = 0.0,
        hc_count: int = 4,
        hc_lowrank: int = 320,
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 20_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        seed: int = 1234,
        split_ngram_parts: int = 512,
        ngram_table_dtype: str | None = None,
        ngram_sharding_axis: str = "tp",
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        num_experts_per_tok: int = 10,
        num_experts: int = 512,
        norm_topk_prob: bool = True,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        mlp_only_layers: list[int] | None = None,
        intermediate_size: int | None = None,
        output_gate_type: str | None = None,
        num_mtp_layers: int | None = None,
        mtp_layer_types: list[str] | None = None,
        mtp: dict[str, typing.Any] | None = None,
        mtp_num_hidden_layers: int | None = None,
        mtp_use_dedicated_embeddings: bool = False,
        mtp_loss_coef: float = 0.3,
        **kwargs,
    ):
        """Initialize the Qwen4-MoE text configuration and validate invariants."""
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.intermediate_size = intermediate_size if intermediate_size is not None else 4 * hidden_size

        # Bidirectionally reconcile rope_theta, partial_rotary_factor, and rope_parameters.
        rope_scaling = kwargs.pop("rope_scaling", None)
        if rope_parameters is None and isinstance(rope_scaling, Mapping):
            rope_parameters = dict(rope_scaling)

        if rope_parameters is None:
            resolved_rope_theta = _DEFAULT_ROPE_THETA if rope_theta is None else float(rope_theta)
            resolved_partial_rotary_factor = (
                _DEFAULT_PARTIAL_ROTARY_FACTOR if partial_rotary_factor is None else float(partial_rotary_factor)
            )
            resolved_rope_parameters: dict[str, typing.Any] = {
                "rope_type": "default",
                "rope_theta": resolved_rope_theta,
                "partial_rotary_factor": resolved_partial_rotary_factor,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            }
        else:
            resolved_rope_parameters = dict(rope_parameters)
            if "rope_type" not in resolved_rope_parameters:
                resolved_rope_parameters["rope_type"] = resolved_rope_parameters.pop("type", "default")

            if rope_theta is not None:
                resolved_rope_theta = float(rope_theta)
            elif resolved_rope_parameters.get("rope_theta") is not None:
                resolved_rope_theta = float(resolved_rope_parameters["rope_theta"])
            else:
                resolved_rope_theta = _DEFAULT_ROPE_THETA
            resolved_rope_parameters["rope_theta"] = resolved_rope_theta

            if partial_rotary_factor is not None:
                resolved_partial_rotary_factor = float(partial_rotary_factor)
            elif resolved_rope_parameters.get("partial_rotary_factor") is not None:
                resolved_partial_rotary_factor = float(resolved_rope_parameters["partial_rotary_factor"])
            else:
                resolved_partial_rotary_factor = 1.0
            resolved_rope_parameters["partial_rotary_factor"] = resolved_partial_rotary_factor

        self.rope_theta = resolved_rope_theta
        self.partial_rotary_factor = resolved_partial_rotary_factor

        if full_attention_interval <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {full_attention_interval}.")
        self.full_attention_interval = full_attention_interval

        if layer_types is None:
            resolved_layer_types = [
                "linear_attention" if (i + 1) % full_attention_interval else "indexed_attention"
                for i in range(num_hidden_layers)
            ]
        else:
            # Real checkpoints spell QSA layers "full_attention"; Qwen4-Exp spells them
            # "qwen_sparse_attention". Normalize both to HF v5.26.0's canonical "indexed_attention".
            resolved_layer_types = [_LAYER_TYPE_ALIASES.get(lt, lt) for lt in layer_types]

        # GatedDeltaNet (linear attention) configuration and EasyDeL runtime knobs.
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.mamba_ssm_dtype = mamba_ssm_dtype
        if linear_attention_separate_proj and linear_attention_merged_split_proj:
            raise ValueError("linear_attention_separate_proj and linear_attention_merged_split_proj are exclusive.")
        self.linear_attention_separate_proj = linear_attention_separate_proj
        self.linear_attention_merged_split_proj = linear_attention_merged_split_proj
        self.use_grouped_gdr_prefill = bool(use_grouped_gdr_prefill)
        self.use_ragged_gdr = use_ragged_gdr
        self.ragged_gdr_chunk_size = ragged_gdr_chunk_size
        self.force_recurrent_scan_prefill = force_recurrent_scan_prefill
        self.recurrent_scan_prefill_max_seq_len = recurrent_scan_prefill_max_seq_len
        self.force_dp_recurrent_scan_prefill = force_dp_recurrent_scan_prefill
        self.dp_recurrent_scan_prefill_max_seq_len = dp_recurrent_scan_prefill_max_seq_len
        self.attn_output_gate = bool(attn_output_gate)
        self.use_scan_mlp = use_scan_mlp
        self.scan_mlp_chunk_size = scan_mlp_chunk_size

        # QSA indexer fields (all None disables QSA).
        self.indexer_n_heads = indexer_n_heads
        self.indexer_kv_heads = indexer_kv_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_compress_ratio = indexer_compress_ratio
        if not float(indexer_aux_loss_coef) >= 0.0:
            raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {indexer_aux_loss_coef}.")
        self.indexer_aux_loss_coef = float(indexer_aux_loss_coef)

        # Hyper-connections.
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank

        # Per-Layer Embedding (PLE) hashed n-gram tables.
        self.ple_layer_ids = [] if ple_layer_ids is None else sorted(set(ple_layer_ids))
        self.ple_embed_dim = self.hidden_size if ple_embed_dim is None else ple_embed_dim
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.ngram_vocab_size_base = ngram_vocab_size_base
        self.make_ngram_vocab_size_divisible_by = make_ngram_vocab_size_divisible_by
        self.seed = seed
        self.split_ngram_parts = split_ngram_parts
        self.ngram_table_dtype = ngram_table_dtype
        if ngram_sharding_axis not in _VALID_NGRAM_SHARDING_AXES:
            raise ValueError(
                f"ngram_sharding_axis must be one of {sorted(_VALID_NGRAM_SHARDING_AXES)}, got {ngram_sharding_axis!r}."
            )
        self.ngram_sharding_axis = ngram_sharding_axis
        # Qwen4-MoE keeps GDN conv, PLE conv, and PLE n-gram context in separate cache states.
        self.number_of_conv_states = 3 if self.ple_layer_ids else 1

        # Mixture of Experts.
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.norm_topk_prob = norm_topk_prob
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.mlp_only_layers = [] if mlp_only_layers is None else list(mlp_only_layers)
        self.output_gate_type = output_gate_type

        # Multi-Token Prediction (HF v5.26.0 + legacy MTP dict BC).
        if mtp is not None and not isinstance(mtp, Mapping):
            raise TypeError(f"mtp must be a mapping or None, got {type(mtp).__name__}.")
        self.mtp = None if mtp is None else dict(mtp)

        if num_mtp_layers is not None and int(num_mtp_layers) < 0:
            raise ValueError(f"num_mtp_layers must be non-negative, got {num_mtp_layers}.")
        if mtp_num_hidden_layers is not None and int(mtp_num_hidden_layers) < 0:
            raise ValueError(f"mtp_num_hidden_layers must be non-negative, got {mtp_num_hidden_layers}.")

        if num_mtp_layers is None:
            if mtp_num_hidden_layers is not None and int(mtp_num_hidden_layers) > 0:
                resolved_num_mtp_layers: int | None = int(mtp_num_hidden_layers)
            elif self.mtp is not None and self.mtp.get("num_hidden_layers") is not None:
                resolved_num_mtp_layers = int(self.mtp["num_hidden_layers"])
            else:
                resolved_num_mtp_layers = None
        else:
            resolved_num_mtp_layers = int(num_mtp_layers)

        self.num_mtp_layers = resolved_num_mtp_layers
        self.mtp_num_hidden_layers = int(self.num_mtp_layers or 0)

        raw_mtp_layer_types = mtp_layer_types
        if self.num_mtp_layers and raw_mtp_layer_types is None:
            from_mtp = None if self.mtp is None else self.mtp.get("layer_types")
            raw_mtp_layer_types = ["indexed_attention"] * self.num_mtp_layers if from_mtp is None else list(from_mtp)
        if raw_mtp_layer_types is not None:
            self.mtp_layer_types: list[str] | None = [_LAYER_TYPE_ALIASES.get(lt, lt) for lt in raw_mtp_layer_types]
        else:
            self.mtp_layer_types = None

        self.mtp_use_dedicated_embeddings = bool(mtp_use_dedicated_embeddings)
        if not float(mtp_loss_coef) >= 0.0:
            raise ValueError(f"mtp_loss_coef must be non-negative, got {mtp_loss_coef}.")
        self.mtp_loss_coef = float(mtp_loss_coef)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=resolved_rope_theta,
            partial_rotary_factor=resolved_partial_rotary_factor,
            rope_parameters=resolved_rope_parameters,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )

        # Assigned after ``super().__init__``: transformers 5.x collects the base
        # class's strict-dataclass ``validate_layer_type`` validator at decoration
        # time. Setting ``self.layer_types`` afterwards and running our own
        # validators ensures full compatibility across transformers versions.
        self.layer_types = resolved_layer_types
        self.validate_layer_type()
        self.validate_architecture()

    def validate_layer_type(self) -> None:
        """Validate ``layer_types`` and ``mtp_layer_types`` against Qwen4-MoE layer types.

        Raises:
            ValueError: If ``layer_types`` length mismatches ``num_hidden_layers``,
                or either schedule contains an unsupported attention type.
        """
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
        """Validate Qwen4-MoE architectural invariants (aligned with HF v5.26.0).

        Raises:
            ValueError: If layer types, output gate activation, hyper-connection,
                MoE, QSA indexer, PLE, or MTP settings violate architectural constraints.
        """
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
                "num_experts_per_tok must be in [1, num_experts], "
                f"got {self.num_experts_per_tok} and {self.num_experts}."
            )
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size and shared_expert_intermediate_size must be > 0.")

        if self.num_mtp_layers is not None and self.num_mtp_layers < 0:
            raise ValueError(f"num_mtp_layers must be non-negative, got {self.num_mtp_layers}.")

        # QSA indexer invariants (all-or-nothing fields).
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

        # Per-Layer Embedding (PLE) invariants.
        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if ngram_heads <= 0 or self.ple_embed_dim <= 0 or self.ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    "ple_embed_dim and the total number of n-gram heads must be positive, and ple_embed_dim must be "
                    f"divisible by the number of heads: {self.ple_embed_dim} % {ngram_heads} != 0."
                )
            invalid_ple_layers = [
                layer_id for layer_id in self.ple_layer_ids if layer_id < 1 or layer_id > self.num_hidden_layers
            ]
            if invalid_ple_layers:
                raise ValueError(
                    f"ple_layer_ids must contain one-indexed ids in [1, {self.num_hidden_layers}], "
                    f"got {invalid_ple_layers}."
                )
            layer_types = getattr(self, "layer_types", None)
            if layer_types is not None:
                non_linear_ple_layers = [
                    layer_id for layer_id in self.ple_layer_ids if layer_types[layer_id - 1] != "linear_attention"
                ]
                if non_linear_ple_layers:
                    raise ValueError(
                        "Qwen4-MoE PLE is only supported on linear_attention layers, "
                        f"got PLE on layers {non_linear_ple_layers}."
                    )
            if self.eos_token_id is None or (isinstance(self.eos_token_id, list) and not self.eos_token_id):
                raise ValueError("eos_token_id must be set when Qwen4-MoE PLE layers are enabled.")

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Return per-layer attention mask details for caching and eSurge scheduling.

        Maps ``"indexed_attention"`` layers to ``AttnMaskType.FULL`` and
        ``"linear_attention"`` layers to ``AttnMaskType.LINEAR``, both with
        ``size=self.max_position_embeddings``, then applies any active loop
        mask schedule.

        Returns:
            Mapping from layer (or virtual cache slot) index to
            :class:`~easydel.infra.utils.AttnMaskDetail`.
        """
        mapping: dict[int, AttnMaskDetail] = {}
        if self.layer_types is not None:
            for layer_idx, layer_type in enumerate(self.layer_types):
                mask_type = AttnMaskType.FULL if layer_type == "indexed_attention" else AttnMaskType.LINEAR
                mapping[layer_idx] = AttnMaskDetail(
                    mask_type=mask_type,
                    size=self.max_position_embeddings,
                )
        return self._apply_loop_mask_details(mapping) or {}

    @property
    def qsa_enabled(self) -> bool:
        """Whether QSA indexer fields are configured."""
        return self.indexer_n_heads is not None

    @property
    def rotary_dim(self) -> int:
        """Number of leading head channels rotated by partial RoPE."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def linear_d_inner(self) -> int:
        """GatedDeltaNet depthwise-conv channel width (``2 * key_dim + value_dim``)."""
        key_dim = self.linear_num_key_heads * self.linear_key_head_dim
        value_dim = self.linear_num_value_heads * self.linear_value_head_dim
        return key_dim * 2 + value_dim

    @property
    def linear_d_state(self) -> int:
        """Per-head recurrent-state dimension of linear-attention layers."""
        return self.linear_value_head_dim

    @property
    def ple_layer_indices_0based(self) -> dict[int, int]:
        """Mapping from 0-indexed decoder layer ID to dense PLE layer index."""
        return {layer_id - 1: idx for idx, layer_id in enumerate(self.ple_layer_ids)}

    @property
    def index_group_size(self) -> int | None:
        """Alias for ``indexer_compress_ratio`` matching HF ``Qwen4MoeTextConfig``."""
        return self.indexer_compress_ratio

    @property
    def resolved_output_gate_type(self) -> str:
        """Effective linear-attention output gate activation (``output_gate_type`` or ``hidden_act``)."""
        return self.output_gate_type or self.hidden_act

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses indexed/full attention."""
        return self.layer_types[layer_idx] == "indexed_attention"

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return ``True`` if layer ``layer_idx`` uses MoE instead of a dense MLP."""
        return layer_idx not in self.mlp_only_layers and self.num_experts > 0


@register_config("qwen4_moe")
class Qwen4MoeConfig(EasyDeLBaseConfig):
    """Top-level multimodal configuration for Qwen4-MoE.

    Composes a :class:`Qwen4MoeVisionConfig` for the vision encoder and a
    :class:`Qwen4MoeTextConfig` for the hybrid GDN/QSA MoE language backbone.

    Args:
        vision_config: Vision sub-config (mapping or :class:`Qwen4MoeVisionConfig`).
        text_config: Text sub-config (mapping or :class:`Qwen4MoeTextConfig`).
        image_token_id: Image placeholder token ID. Defaults to 248056.
        video_token_id: Video placeholder token ID. Defaults to 248057.
        vision_start_token_id: Vision span start delimiter token ID. Defaults to 248053.
        vision_end_token_id: Vision span end delimiter token ID. Defaults to 248054.
        language_model_only: Skip initializing the vision tower for text-only serving.
            Defaults to ``False``.
        indexer_aux_loss_coef: Optional non-negative override applied to
            ``text_config.indexer_aux_loss_coef``. ``None`` preserves the nested value.
        tie_word_embeddings: Whether input and output embeddings are tied. Defaults to ``False``.
        **kwargs: Additional keyword arguments forwarded to :class:`EasyDeLBaseConfig`.
    """

    model_type = "qwen4_moe"
    sub_configs: typing.ClassVar = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }
    keys_to_ignore_at_inference: typing.ClassVar = ["past_key_values"]

    def __init__(
        self,
        vision_config: Mapping[str, typing.Any] | Qwen4MoeVisionConfig | None = None,
        text_config: Mapping[str, typing.Any] | Qwen4MoeTextConfig | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        language_model_only: bool = False,
        indexer_aux_loss_coef: float | None = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        """Initialize the composite Qwen4-MoE multimodal configuration."""
        if isinstance(vision_config, Mapping):
            vision_dict = dict(vision_config)
            # Older checkpoints tag vision_config with the parent model_type; normalize it.
            if vision_dict.get("model_type") == "qwen4_moe":
                vision_dict["model_type"] = "qwen4_moe_vision"
            vision_dict.setdefault("model_type", "qwen4_moe_vision")
            self.vision_config = self.sub_configs["vision_config"](**self._fix_parent_kws(vision_dict, kwargs))
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        if isinstance(text_config, Mapping):
            text_dict = dict(text_config)
            text_dict.setdefault("model_type", "qwen4_moe_text")
            self.text_config = self.sub_configs["text_config"](**self._fix_parent_kws(text_dict, kwargs))
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"]()
        else:
            self.text_config = text_config

        if indexer_aux_loss_coef is not None:
            if not float(indexer_aux_loss_coef) >= 0.0:
                raise ValueError(f"indexer_aux_loss_coef must be non-negative, got {indexer_aux_loss_coef}.")
            self.text_config.indexer_aux_loss_coef = float(indexer_aux_loss_coef)

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.language_model_only = language_model_only
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, decoder: bool = False) -> Qwen4MoeTextConfig:
        """Return the text decoder configuration.

        Args:
            decoder: Part of the HF v5 ``get_text_config`` protocol; accepted and
                ignored because Qwen4-MoE has a single decoder text config.

        Returns:
            The nested :class:`Qwen4MoeTextConfig`.
        """
        return self.text_config

    def get_mask_details(self) -> dict[int, AttnMaskDetail]:
        """Delegate per-layer attention mask details to ``text_config``."""
        return self.text_config.get_mask_details()


__all__ = ["Qwen4MoeConfig", "Qwen4MoeTextConfig", "Qwen4MoeVisionConfig"]
