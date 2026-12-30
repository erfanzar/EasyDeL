# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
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


"""Registered kernel operations: public API for ejkernel attention and matmul.

Each operation in this package is a thin dispatch layer that:

1. Wraps a ``Kernel`` subclass (e.g. ``FlashAttention``) responsible for
   ``run()``, ``heuristic_cfg()``, and ``candidate_cfgs()`` methods.
2. Exposes a module-level functional alias (e.g. ``flash_attention``) backed by
   a pre-configured ``Executor`` with config caching and optional autotuning.
3. Selects the fastest registered backend automatically using ``detect_platform``
   from ``ejkernel.modules.base`` - no manual platform specification required.

All operations accept an optional ``cfg`` keyword argument (a typed
``BaseOperationConfig`` subclass from ``configs.py``) to override block sizes,
platform, or backend selection. Pass ``platform=`` directly to the functional
interface as a shorthand for a one-off platform override.

Available Operations:
    Attention:
        - Attention / attention: Standard MHA (XLA); returns (output, weights).
        - FlashAttention / flash_attention: Memory-efficient O(N) attention.
        - ScaledDotProductAttention / scaled_dot_product_attention: XLA SDPA.
        - BlockSparseAttention / blocksparse_attention: Block-sparse with mask builder.
        - NativeSparseAttention / native_sparse_attention: Explicit block patterns.
        - RingAttention / ring_attention: Ring-topology distributed attention.
        - DeepSeekAttention / deepseek_attn: MLA + Lightning Indexer sparse attn.
        - FlashMLA / flash_mla: Flash multi-head latent (low-rank KV) attention.

    Paged / Serving Attention:
        - PageAttention / page_attention: Single-query paged KV decode.
        - DecodeAttention / decode_attention: vLLM paged decode returning output+LSE.
        - UnifiedAttention / unified_attention: vLLM unified prefill+decode attention.
        - PrefillPageAttention / prefill_page_attention: Chunked prefill with paged KV.
        - ChunkedPrefillPagedDecode / chunked_prefill_paged_decode: Fused KV write+decode.
        - RaggedDecodeAttention / ragged_decode_attention: Ragged sequence decode.
        - RaggedPageAttentionv2 / ragged_page_attention_v2: Ragged paged v2 (read-only).
        - RaggedPageAttentionv2TurboQuant / ragged_page_attention_v2_turboquant:
            TurboQuant compressed ragged paged v2.
        - RaggedPageAttentionv3 / ragged_page_attention_v3: Ragged paged v3 with
            chunked-prefill support.
        - RaggedPageAttentionv3TurboQuant / ragged_page_attention_v3_turboquant:
            TurboQuant compressed ragged paged v3.
        - MultiLatentRaggedPageAttention / multi_latent_ragged_page_attention: MLA+ragged.
        - MultiLatentRaggedPageAttentionV2 / multi_latent_ragged_page_attention_v2:
            MLA ragged v2 with per-phase block tuning.

    Linear / Recurrent Attention:
        - GLAttention / gla_attention: Gated linear attention (O(N)).
        - LightningAttention / lightning_attention: Lightning attention with decay.
        - KernelDeltaAttention / kernel_delta_attention / kda_attention: Delta-rule LA.
        - RecurrentAttention / recurrent_attention: Stateful recurrent attention.
        - GatedDeltaRule / gated_delta_rule / gdr_attention: Gated delta rule (O(N)).
        - GatedDeltaRuleGroupedDecode / gated_delta_rule_grouped_decode: Grouped-head
            single-step GDR decode (XLA reference + TPU Pallas for head sharding);
            ``gated_delta_rule_grouped_decode_op`` is a back-compat alias of the functional op.
        - RaggedGatedDeltaRule / ragged_gated_delta_rule: GDR for ragged sequences.
        - RaggedKDA / ragged_kda: Per-channel-decay KDA over a flat packed token stream with a
            recurrent-state pool (``query_start_loc`` / ``state_indices``); single-token rows take one
            vectorised decode step, longer rows run the chunked math on their own chunks only.
            ``ragged_kda_head_sharded`` adds the head-axis ``shard_map`` path.
        - RaggedGatedDeltaRuleV2 / ragged_gated_delta_rule_v2: Packed continuous-batch
            GDN v2 (mixed prefill+decode); consumes a packed mixed-QKV buffer plus
            per-token gates and a recurrent state pool, returns the updated state pool
            and packed output.  ``ragged_gated_delta_rule_decode_only`` and
            ``ragged_gated_delta_rule_mixed_prefill`` are the specialised TPU Pallas
            entry points; ``ragged_gated_delta_rule_v2_op`` is a back-compat alias
            of the functional op.

    GDN / Conv-State Inference Helpers:
        - GDNComputeScheduleV2 / gdn_compute_schedule_v2: Build the GDN v2 schedule
            table splitting a packed batch into decode work, regular prefill chunks,
            and transition rows; ``compute_schedule_table_v2`` is the underlying
            host/XLA reference builder.
        - RaggedCausalConv1D / ragged_causal_conv1d: Short causal depthwise conv1d over
            a packed token buffer with per-request rolling state
            (``query_start_loc``/``state_indices``); ``ragged_causal_conv1d_head_sharded``
            adds the feature-axis ``shard_map`` path and ``ragged_causal_conv1d_op``
            is a back-compat alias of the functional op.
        - FusedConvDecode / fused_conv_decode: Single-token conv-state shift + depthwise
            convolution + activation for GDR/GDN decode; ``fused_conv_decode_op`` is a
            back-compat alias of the functional op.

    Linear Recurrent Models:
        - RWKV4 / rwkv4: WKV recurrence with fixed time-decay.
        - RWKV6 / rwkv6: WKV recurrence with token-dependent decay.
        - RWKV7 / rwkv7: Enhanced RWKV-7 state-update recurrence.
        - RWKV7Mul / rwkv7_mul: RWKV-7 with multiplicative state updates.

    State Space Models:
        - StateSpaceV1 / state_space_v1: Mamba-1 style selective SSM.
        - StateSpaceV2 / state_space_v2: Mamba-2 style SSD.

    Matrix Operations:
        - GroupedMatmul / grouped_matmul: Variable-group-size matmul for MoE.
        - AllGatherMatmul / all_gather_matmul: Fused all-gather + matmul.
        - ReduceScatterMatmul / reduce_scatter_matmul: Fused matmul + reduce-scatter.
        - QuantizedMatmul / quantized_matmul: Packed uint32 symmetric quantized matmul.

    Fused Training Losses:
        - FusedCrossEntropy / fused_cross_entropy: Per-row cross-entropy fused with its
            analytic gradient, never materialising the ``[..., V]`` softmax in HBM;
            supports label smoothing, z-loss, and dense soft targets, with optional
            ``jax.shard_map`` vocab-parallel reduction.  Returns a ``CrossEntropyOutput``.
        - FusedKLDivergence / fused_kl_divergence: Per-row forward KL
            ``KL(softmax(teacher) || softmax(student))`` fused with the analytic student
            gradient (teacher detached); same HBM-free + vocab-parallel behaviour.
            Returns a ``KLDivergenceOutput``.
        - FusedCakldTv / fused_cakld_tv: Per-row confidence-gated forward/reverse KL blend
            (gate = teacher max-probability) with optional TV mix and gated Renyi
            student-entropy penalty; XLA-only, vocab-parallel capable.
            Returns a ``CakldTvOutput``.
        - FusedRenyiEntropy / fused_renyi_entropy: Per-row Renyi entropy of
            ``softmax(logits / T)`` from two logsumexps; XLA-only, vocab-parallel capable.
            Returns a ``RenyiEntropyOutput``.

    Miscellaneous:
        - MeanPooling / mean_pooling: Sequence mean pooling.

Configuration classes (imported from ``configs``):
    Each operation has a corresponding ``*Config`` dataclass documented in
    ``ejkernel.modules.operations.configs``.  All configs inherit ``platform``
    and ``backend`` from ``BaseOperationConfig``.

GDN Tile-Policy Controls:
    Re-exported from the TPU ragged GDN v2 backend for tuning the packed-token
    block size used by ``ragged_gated_delta_rule_v2``:

    - ``KernelTilePolicy``: literal type alias of valid policy names.
    - ``KERNEL_TILE_POLICIES``: frozenset of valid policy strings
      (``"auto"``, ``"b16"``, ``"b8"``, ``"b4"``, ``"b2"``, ``"b1"``).
    - ``normalize_kernel_tile_policy``: validate/lower-case a policy string
      (``None`` -> ``"auto"``); raises ``ValueError`` on an unknown value.
    - ``set_gdn_kernel_tile_policy``: install the active global tile policy.

Aliases:
    ``gdr_attention`` is an alias for ``gated_delta_rule`` (module-level
    assignment at the bottom of this file).

Example:
    >>> from ejkernel.modules.operations import flash_attention, FlashAttentionConfig
    >>>
    >>> # Minimal causal attention (auto platform selection)
    >>> output = flash_attention(query, key, value, causal=True)
    >>>
    >>> # Explicit Triton platform with custom block sizes
    >>> from ejkernel.ops import FwdParams
    >>> cfg = FlashAttentionConfig(
    ...     fwd_params=FwdParams(q_blocksize=128, kv_blocksize=64),
    ...     platform="triton",
    ... )
    >>> output = flash_attention(query, key, value, causal=True, cfg=cfg)
    >>>
    >>> # MLA for memory-efficient inference (low-rank KV compression)
    >>> from ejkernel.modules.operations import flash_mla
    >>> output = flash_mla(query, key_value, w_kc, w_vc, causal=True)

Note:
    All functional interfaces are backed by persistent-cache-aware ``Executor``
    instances that amortise autotuning cost across repeated calls with the same
    tensor shapes.  Set the ``EJKERNEL_AUTOTUNE_POLICY`` environment variable
    to ``"heuristics"`` to skip autotuning and always use heuristic defaults.
"""

from .alibi_blockwise_attention import AlibiBlockwiseAttention, alibi_blockwise_attention
from .all_gather import AllGather, all_gather
from .all_gather_matmul import AllGatherMatmul, all_gather_matmul
from .all_reduce import AllReduce, all_reduce
from .all_to_all import AllToAll, all_to_all
from .attention import Attention, attention
from .blocksparse_attention import BlockSparseAttention, blocksparse_attention
from .causal_conv1d import CausalConv1D, causal_conv1d, causal_conv1d_split3
from .chunked_prefill_paged_decode import ChunkedPrefillPagedDecode, chunked_prefill_paged_decode
from .compressed_window_attention import CompressedWindowAttention, compressed_window_attention
from .compressed_window_decode import CompressedWindowDecode, compressed_window_decode
from .compressed_window_extend import CompressedWindowExtend, compressed_window_extend
from .configs import (
    AlibiBlockwiseAttentionConfig,
    AllGatherConfig,
    AllGatherMatmulConfig,
    AllReduceConfig,
    AllToAllConfig,
    AttentionConfig,
    BlockSparseAttentionConfig,
    CausalConv1DConfig,
    ChunkedPrefillPagedDecodeConfig,
    CompressedWindowAttentionConfig,
    CompressedWindowDecodeConfig,
    CompressedWindowExtendConfig,
    DecodeAttentionConfig,
    DeepSeekAttentionConfig,
    DirectMoeDecodeConfig,
    DsaGatherAttentionConfig,
    DsaSparseAttentionConfig,
    DualStreamAttentionConfig,
    DualStreamRaggedPageAttentionConfig,
    FlashAttentionConfig,
    FlashMLAConfig,
    FusedCakldTvConfig,
    FusedConvDecodeConfig,
    FusedCrossEntropyConfig,
    FusedKLDivergenceConfig,
    FusedMlpConfig,
    FusedRenyiEntropyConfig,
    GatedDeltaRuleConfig,
    GatedDeltaRuleGroupedDecodeConfig,
    GDNComputeScheduleV2Config,
    GdnSpecWindowStatesConfig,
    GLAttentionConfig,
    GroupedMatmulConfig,
    IndexerScoresConfig,
    KdaChunkConfig,
    KdaChunkLocalConfig,
    KernelDeltaAttentionConfig,
    LightningAttentionConfig,
    MeanPoolingConfig,
    MoeDecodeFusedW8A8Config,
    MoeGroupTopKSelectConfig,
    MoeLocalFfnConfig,
    MoeRouteSortConfig,
    MoeRowGatherConfig,
    MultiLatentRaggedPageAttentionConfig,
    MultiLatentRaggedPageAttentionV2Config,
    NativeSparseAttentionConfig,
    PackedCompressedWindowAttentionConfig,
    PageAttentionConfig,
    PagedPoolTopKConfig,
    PrefillPageAttentionConfig,
    QuantizedMatmulConfig,
    RaggedCausalConv1DConfig,
    RaggedDecodeAttentionConfig,
    RaggedGatedDeltaRuleConfig,
    RaggedGatedDeltaRuleV2Config,
    RaggedGatherConfig,
    RaggedGatherReduceConfig,
    RaggedKDAConfig,
    RaggedKDAConvDecodeConfig,
    RaggedKDADecodeConfig,
    RaggedPageAttentionv2Config,
    RaggedPageAttentionv2TurboQuantConfig,
    RaggedPageAttentionv3Config,
    RaggedPageAttentionv3TurboQuantConfig,
    RaggedShortConvDecodeConfig,
    RecurrentAttentionConfig,
    ReduceScatterConfig,
    ReduceScatterMatmulConfig,
    RelativeBiasAttentionConfig,
    RelativeBiasRaggedPageAttentionConfig,
    RingAttentionConfig,
    RowPermuteConfig,
    RWKV4Config,
    RWKV6Config,
    RWKV7Config,
    RWKV7MulConfig,
    ScaledDotProductAttentionConfig,
    SharedExpertW8A8Config,
    SinkhornKnoppConfig,
    SparseMultiLatentRaggedPageAttentionConfig,
    SparseSelectedAttentionConfig,
    StateSpaceV1Config,
    StateSpaceV2Config,
    TopKConfig,
    UnifiedAttentionConfig,
)
from .decode_attention import DecodeAttention, decode_attention
from .deepseek_attn import DeepSeekAttention, deepseek_attn
from .direct_moe_decode import (
    DirectMoeDecode,
    direct_moe_decode,
    direct_moe_decode_op,
    direct_moe_decode_tilelang_available,
)
from .dsa_gather_attention import DsaGatherAttention, dsa_gather_attention
from .dsa_sparse_attention import DSA_SPARSE_MAX_TAIL_KEYS, DsaSparseAttention, dsa_sparse_attention, pack_pool_bits
from .dual_stream_attention import DualStreamAttention, dual_stream_attention
from .dual_stream_ragged_page_attention import DualStreamRaggedPageAttention, dual_stream_ragged_page_attention
from .flash_attention import FlashAttention, flash_attention
from .fused_cakld_tv import CakldTvOutput, FusedCakldTv, fused_cakld_tv
from .fused_conv_decode import FusedConvDecode, fused_conv_decode, fused_conv_decode_op
from .fused_cross_entropy import CrossEntropyOutput, FusedCrossEntropy, fused_cross_entropy
from .fused_kl_divergence import FusedKLDivergence, KLDivergenceOutput, fused_kl_divergence
from .fused_mlp import (
    FusedMlp,
    channelwise_quantized_matmul,
    fused_mlp,
    pack_int4_adjacent,
    resolve_mlp_combine,
    split_gate_up,
)
from .fused_renyi_entropy import FusedRenyiEntropy, RenyiEntropyOutput, fused_renyi_entropy
from .gated_delta_rule import GatedDeltaRule, gated_delta_rule
from .gated_delta_rule_grouped_decode import (
    GatedDeltaRuleGroupedDecode,
    gated_delta_rule_grouped_decode,
    gated_delta_rule_grouped_decode_op,
)
from .gated_linear_attention import GLAttention, gla_attention
from .gated_residual import (
    GatedResidualInjectConfig,
    GatedResidualInjectOperation,
    GatedResidualInjectRmsNormConfig,
    GatedResidualInjectRmsNormOperation,
    GatedResidualMixMeanConfig,
    GatedResidualMixMeanOperation,
    gated_residual_inject,
    gated_residual_inject_rms_norm,
    gated_residual_mix_mean,
    gated_residual_tilelang_available,
)
from .gdn_compute_schedule_v2 import GDNComputeScheduleV2, compute_schedule_table_v2, gdn_compute_schedule_v2
from .gdn_spec_window import (
    GdnSpecWindowStates,
    gdn_spec_window_states,
    gdn_spec_window_states_op,
)
from .grouped_matmul import (
    GroupedMatmul,
    GroupedMatmulChannelwise,
    grouped_matmul,
    grouped_matmul_channelwise,
    grouped_matmul_channelwise_packed_pair_width,
    grouped_matmul_channelwise_pallas_tiles,
    grouped_matmul_channelwise_quantize_rows,
    grouped_matmul_channelwise_slab_tiles,
    grouped_matmul_down_bwd_fused,
    grouped_matmul_drhs,
    grouped_matmul_dual_gated,
    grouped_matmul_w8a8,
)
from .indexer_scores import IndexerScores, indexer_scores
from .kda_chunk import KdaChunk, kda_chunk
from .kda_chunk_local import KdaChunkLocal, kda_chunk_local
from .kernel_delta_attention import KernelDeltaAttention, kda_attention, kernel_delta_attention
from .lightning_attention import LightningAttention, lightning_attention
from .mhc import MHCCollapse, MHCExpand, MHCFusedConfig, mhc_collapse, mhc_expand
from .mhc_coefficients import MHCCoefficients, MHCCoefficientsConfig, mhc_coefficients
from .mhc_decode_fused import (
    MHCDecodeFusedConfig,
    MHCDecodeRead,
    MHCDecodeWrite,
    mhc_decode_gate_layout,
    mhc_decode_read,
    mhc_decode_supports,
    mhc_decode_table_gates,
    mhc_decode_write,
)
from .mhc_prefill_fused import (
    MHCPrefillFusedConfig,
    MHCPrefillProject,
    MHCPrefillRead,
    MHCPrefillWrite,
    mhc_prefill_project,
    mhc_prefill_read,
    mhc_prefill_stats_rows,
    mhc_prefill_supports,
    mhc_prefill_write,
)
from .moe_decode_fused_w8a8 import (
    MoeDecodeFusedW8A8,
    moe_decode_fused_w8a8,
    moe_decode_fused_w8a8_unsupported_reason,
)
from .moe_group_topk_select import (
    MoeGroupTopKSelect,
    moe_group_topk_select,
    moe_group_topk_select_op,
    moe_group_topk_select_tilelang_available,
)
from .moe_local_ffn import MoeLocalFfn, local_ffn_unsupported_reason, moe_local_ffn
from .moe_route_sort import MoeRouteSort, moe_route_sort, moe_route_sort_unsupported_reason
from .moe_row_gather import (
    MoeRowGather,
    MoeRowGatherQuantized,
    MoeRowGatherSum,
    MoeRowGatherSumPacked,
    MoeRowScatter,
    moe_row_gather,
    moe_row_gather_quantized,
    moe_row_gather_sum,
    moe_row_gather_sum_packed,
    moe_row_scatter,
    packed_row_gather_sum_unsupported_reason,
    quantized_row_gather_unsupported_reason,
    row_gather_sum_unsupported_reason,
    row_gather_unsupported_reason,
    row_scatter_unsupported_reason,
)
from .multi_head_latent_attention import FlashMLA, flash_mla
from .multi_latent_ragged_page_attention import (
    MultiLatentRaggedPageAttention,
    multi_latent_ragged_page_attention,
)
from .multi_latent_ragged_page_attention_v2 import (
    MultiLatentRaggedPageAttentionV2,
    multi_latent_ragged_page_attention_v2,
)
from .native_sparse_attention import NativeSparseAttention, native_sparse_attention
from .packed_compressed_window_attention import (
    PackedCompressedWindowAttention,
    attach_selected_entry_ste,
    packed_compressed_window_attention,
)
from .page_attention import PageAttention, page_attention
from .paged_pool_topk import PagedPoolTopK, paged_pool_topk
from .pooling import MeanPooling, mean_pooling
from .prefill_page_attention import PrefillPageAttention, prefill_page_attention
from .qsa_block_sparse_attention import (
    QSABlockSparseAttention,
    QSABlockSparseAttentionConfig,
    qsa_block_sparse_attention,
)
from .qsa_block_topk_select import (
    QSABlockTopKSelect,
    QSABlockTopKSelectConfig,
    qsa_block_topk_select,
)
from .qsa_paged_attention import QSAPagedAttention, QSAPagedAttentionConfig, qsa_paged_attention
from .quantized_matmul import QuantizedMatmul, quantized_matmul
from .ragged_causal_conv1d import (
    RaggedCausalConv1D,
    ragged_causal_conv1d,
    ragged_causal_conv1d_head_sharded,
    ragged_causal_conv1d_op,
    reorder_conv_features_for_sharding,
)
from .ragged_decode_attention import RaggedDecodeAttention, ragged_decode_attention
from .ragged_gated_delta_rule import RaggedGatedDeltaRule, ragged_gated_delta_rule
from .ragged_gated_delta_rule_v2 import (
    KERNEL_TILE_POLICIES,
    KernelTilePolicy,
    RaggedGatedDeltaRuleV2,
    normalize_kernel_tile_policy,
    ragged_gated_delta_rule_decode_only,
    ragged_gated_delta_rule_mixed_prefill,
    ragged_gated_delta_rule_v2,
    ragged_gated_delta_rule_v2_op,
    ragged_gated_delta_rule_v2_with_window_states,
    ragged_gdn_conv_decode_head_sharded,
    set_gdn_kernel_tile_policy,
)
from .ragged_gather import RaggedGather, ragged_gather
from .ragged_gather_reduce import RaggedGatherReduce, ragged_gather_reduce
from .ragged_kda import RaggedKDA, ragged_kda, ragged_kda_head_sharded
from .ragged_kda_conv_decode import (
    RaggedKDAConvDecode,
    ragged_kda_conv_decode,
    ragged_kda_conv_decode_head_sharded,
    ragged_kda_conv_decode_tilelang_unsupported_reason,
    ragged_kda_conv_decode_triton_unsupported_reason,
    ragged_kda_conv_decode_unsupported_reason,
)
from .ragged_kda_decode import RaggedKDADecode, ragged_kda_decode, ragged_kda_decode_head_sharded
from .ragged_page_attention_v2 import RaggedPageAttentionv2, ragged_page_attention_v2
from .ragged_page_attention_v2_turboquant import (
    RaggedPageAttentionv2TurboQuant,
    ragged_page_attention_v2_turboquant,
)
from .ragged_page_attention_v3 import RaggedPageAttentionv3, ragged_page_attention_v3, reduce_sinks_to_heads
from .ragged_page_attention_v3_turboquant import (
    RaggedPageAttentionv3TurboQuant,
    ragged_page_attention_v3_turboquant,
)
from .ragged_short_conv_decode import RaggedShortConvDecode, ragged_short_conv_decode
from .ragged_ssm2 import RaggedSSM2, RaggedSSM2Config, ragged_ssm2, ragged_ssm2_op
from .recurrent import RecurrentAttention, recurrent_attention
from .reduce_scatter import ReduceScatter, reduce_scatter
from .reduce_scatter_matmul import ReduceScatterMatmul, reduce_scatter_matmul
from .relative_bias_attention import RelativeBiasAttention, relative_bias_attention
from .relative_bias_ragged_page_attention import (
    RelativeBiasRaggedPageAttention,
    relative_bias_ragged_page_attention,
)
from .ring_attention import RingAttention, ring_attention
from .rms_norm import (
    RMSNormConfig,
    RMSNormGatedConfig,
    RMSNormGatedOperation,
    RMSNormOperation,
    rms_norm,
    rms_norm_gated,
    rms_norm_tilelang_available,
)
from .row_permute import RowPermute, row_permute
from .rwkv4 import RWKV4, rwkv4
from .rwkv6 import RWKV6, rwkv6
from .rwkv7 import RWKV7, RWKV7Mul, rwkv7, rwkv7_mul
from .scaled_dot_product_attention import ScaledDotProductAttention, scaled_dot_product_attention
from .shared_expert_w8a8 import SharedExpertW8A8, shared_expert_w8a8, shared_expert_w8a8_unsupported_reason
from .sinkhorn_knopp import SinkhornKnopp, sinkhorn_knopp
from .sparse_multi_latent_ragged_page_attention import (
    SparseMultiLatentRaggedPageAttention,
    sparse_multi_latent_ragged_page_attention,
)
from .sparse_selected_attention import SparseSelectedAttention, sparse_selected_attention
from .state_space_v1 import StateSpaceV1, state_space_v1
from .state_space_v2 import StateSpaceV2, state_space_v2
from .topk import TopK, topk
from .unified_attention import UnifiedAttention, unified_attention

gdr_attention = gated_delta_rule

__all__ = (
    "DSA_SPARSE_MAX_TAIL_KEYS",
    "KERNEL_TILE_POLICIES",
    "RWKV4",
    "RWKV6",
    "RWKV7",
    "AlibiBlockwiseAttention",
    "AlibiBlockwiseAttentionConfig",
    "AllGather",
    "AllGatherConfig",
    "AllGatherMatmul",
    "AllGatherMatmulConfig",
    "AllReduce",
    "AllReduceConfig",
    "AllToAll",
    "AllToAllConfig",
    "Attention",
    "AttentionConfig",
    "BlockSparseAttention",
    "BlockSparseAttentionConfig",
    "CakldTvOutput",
    "CausalConv1D",
    "CausalConv1DConfig",
    "ChunkedPrefillPagedDecode",
    "ChunkedPrefillPagedDecodeConfig",
    "CompressedWindowAttention",
    "CompressedWindowAttentionConfig",
    "CompressedWindowDecode",
    "CompressedWindowDecodeConfig",
    "CompressedWindowExtend",
    "CompressedWindowExtendConfig",
    "CrossEntropyOutput",
    "DecodeAttention",
    "DecodeAttentionConfig",
    "DeepSeekAttention",
    "DeepSeekAttentionConfig",
    "DirectMoeDecode",
    "DirectMoeDecodeConfig",
    "DsaGatherAttention",
    "DsaGatherAttentionConfig",
    "DsaSparseAttention",
    "DsaSparseAttentionConfig",
    "DualStreamAttention",
    "DualStreamAttentionConfig",
    "DualStreamRaggedPageAttention",
    "DualStreamRaggedPageAttentionConfig",
    "FlashAttention",
    "FlashAttentionConfig",
    "FlashMLA",
    "FlashMLAConfig",
    "FusedCakldTv",
    "FusedCakldTvConfig",
    "FusedConvDecode",
    "FusedConvDecodeConfig",
    "FusedCrossEntropy",
    "FusedCrossEntropyConfig",
    "FusedKLDivergence",
    "FusedKLDivergenceConfig",
    "FusedMlp",
    "FusedMlpConfig",
    "FusedRenyiEntropy",
    "FusedRenyiEntropyConfig",
    "GDNComputeScheduleV2",
    "GDNComputeScheduleV2Config",
    "GLAttention",
    "GLAttentionConfig",
    "GatedDeltaRule",
    "GatedDeltaRuleConfig",
    "GatedDeltaRuleGroupedDecode",
    "GatedDeltaRuleGroupedDecodeConfig",
    "GatedResidualInjectConfig",
    "GatedResidualInjectOperation",
    "GatedResidualInjectRmsNormConfig",
    "GatedResidualInjectRmsNormOperation",
    "GatedResidualMixMeanConfig",
    "GatedResidualMixMeanOperation",
    "GdnSpecWindowStates",
    "GdnSpecWindowStatesConfig",
    "GroupedMatmul",
    "GroupedMatmulChannelwise",
    "GroupedMatmulConfig",
    "IndexerScores",
    "IndexerScoresConfig",
    "KLDivergenceOutput",
    "KdaChunk",
    "KdaChunkConfig",
    "KdaChunkLocal",
    "KdaChunkLocalConfig",
    "KernelDeltaAttention",
    "KernelDeltaAttentionConfig",
    "KernelTilePolicy",
    "LightningAttention",
    "LightningAttentionConfig",
    "MHCCoefficients",
    "MHCCoefficientsConfig",
    "MHCCollapse",
    "MHCDecodeFusedConfig",
    "MHCDecodeRead",
    "MHCDecodeWrite",
    "MHCExpand",
    "MHCFusedConfig",
    "MHCPrefillFusedConfig",
    "MHCPrefillProject",
    "MHCPrefillRead",
    "MHCPrefillWrite",
    "MeanPooling",
    "MeanPoolingConfig",
    "MoeDecodeFusedW8A8",
    "MoeDecodeFusedW8A8Config",
    "MoeGroupTopKSelect",
    "MoeGroupTopKSelectConfig",
    "MoeLocalFfn",
    "MoeLocalFfnConfig",
    "MoeRouteSort",
    "MoeRouteSortConfig",
    "MoeRowGather",
    "MoeRowGatherConfig",
    "MoeRowGatherQuantized",
    "MoeRowGatherSum",
    "MoeRowGatherSumPacked",
    "MoeRowScatter",
    "MultiLatentRaggedPageAttention",
    "MultiLatentRaggedPageAttentionConfig",
    "MultiLatentRaggedPageAttentionV2",
    "MultiLatentRaggedPageAttentionV2Config",
    "NativeSparseAttention",
    "NativeSparseAttentionConfig",
    "PackedCompressedWindowAttention",
    "PackedCompressedWindowAttentionConfig",
    "PageAttention",
    "PageAttentionConfig",
    "PagedPoolTopK",
    "PagedPoolTopKConfig",
    "PrefillPageAttention",
    "PrefillPageAttentionConfig",
    "QSABlockSparseAttention",
    "QSABlockSparseAttentionConfig",
    "QSABlockTopKSelect",
    "QSABlockTopKSelectConfig",
    "QSAPagedAttention",
    "QSAPagedAttentionConfig",
    "QuantizedMatmul",
    "QuantizedMatmulConfig",
    "RMSNormConfig",
    "RMSNormGatedConfig",
    "RMSNormGatedOperation",
    "RMSNormOperation",
    "RWKV4Config",
    "RWKV6Config",
    "RWKV7Config",
    "RWKV7Mul",
    "RWKV7MulConfig",
    "RaggedCausalConv1D",
    "RaggedCausalConv1DConfig",
    "RaggedDecodeAttention",
    "RaggedDecodeAttentionConfig",
    "RaggedGatedDeltaRule",
    "RaggedGatedDeltaRuleConfig",
    "RaggedGatedDeltaRuleV2",
    "RaggedGatedDeltaRuleV2Config",
    "RaggedGather",
    "RaggedGatherConfig",
    "RaggedGatherReduce",
    "RaggedGatherReduceConfig",
    "RaggedKDA",
    "RaggedKDAConfig",
    "RaggedKDAConvDecode",
    "RaggedKDAConvDecodeConfig",
    "RaggedKDADecode",
    "RaggedKDADecodeConfig",
    "RaggedPageAttentionv2",
    "RaggedPageAttentionv2Config",
    "RaggedPageAttentionv2TurboQuant",
    "RaggedPageAttentionv2TurboQuantConfig",
    "RaggedPageAttentionv3",
    "RaggedPageAttentionv3Config",
    "RaggedPageAttentionv3TurboQuant",
    "RaggedPageAttentionv3TurboQuantConfig",
    "RaggedSSM2",
    "RaggedSSM2Config",
    "RaggedShortConvDecode",
    "RaggedShortConvDecodeConfig",
    "RecurrentAttention",
    "RecurrentAttentionConfig",
    "ReduceScatter",
    "ReduceScatterConfig",
    "ReduceScatterMatmul",
    "ReduceScatterMatmulConfig",
    "RelativeBiasAttention",
    "RelativeBiasAttentionConfig",
    "RelativeBiasRaggedPageAttention",
    "RelativeBiasRaggedPageAttentionConfig",
    "RenyiEntropyOutput",
    "RingAttention",
    "RingAttentionConfig",
    "RowPermute",
    "RowPermuteConfig",
    "ScaledDotProductAttention",
    "ScaledDotProductAttentionConfig",
    "SharedExpertW8A8",
    "SharedExpertW8A8Config",
    "SinkhornKnopp",
    "SinkhornKnoppConfig",
    "SparseMultiLatentRaggedPageAttention",
    "SparseMultiLatentRaggedPageAttentionConfig",
    "SparseSelectedAttention",
    "SparseSelectedAttentionConfig",
    "StateSpaceV1",
    "StateSpaceV1Config",
    "StateSpaceV2",
    "StateSpaceV2Config",
    "TopK",
    "TopKConfig",
    "UnifiedAttention",
    "UnifiedAttentionConfig",
    "alibi_blockwise_attention",
    "all_gather",
    "all_gather_matmul",
    "all_reduce",
    "all_to_all",
    "attach_selected_entry_ste",
    "attention",
    "blocksparse_attention",
    "causal_conv1d",
    "causal_conv1d_split3",
    "channelwise_quantized_matmul",
    "chunked_prefill_paged_decode",
    "compressed_window_attention",
    "compressed_window_decode",
    "compressed_window_extend",
    "compute_schedule_table_v2",
    "decode_attention",
    "deepseek_attn",
    "direct_moe_decode",
    "direct_moe_decode_op",
    "direct_moe_decode_tilelang_available",
    "dsa_gather_attention",
    "dsa_sparse_attention",
    "dual_stream_attention",
    "dual_stream_ragged_page_attention",
    "flash_attention",
    "flash_mla",
    "fused_cakld_tv",
    "fused_conv_decode",
    "fused_conv_decode_op",
    "fused_cross_entropy",
    "fused_kl_divergence",
    "fused_mlp",
    "fused_renyi_entropy",
    "gated_delta_rule",
    "gated_delta_rule_grouped_decode",
    "gated_delta_rule_grouped_decode_op",
    "gated_residual_inject",
    "gated_residual_inject_rms_norm",
    "gated_residual_mix_mean",
    "gated_residual_tilelang_available",
    "gdn_compute_schedule_v2",
    "gdn_spec_window_states",
    "gdn_spec_window_states_op",
    "gdr_attention",
    "gla_attention",
    "grouped_matmul",
    "grouped_matmul_channelwise",
    "grouped_matmul_channelwise_packed_pair_width",
    "grouped_matmul_channelwise_pallas_tiles",
    "grouped_matmul_channelwise_quantize_rows",
    "grouped_matmul_channelwise_slab_tiles",
    "grouped_matmul_down_bwd_fused",
    "grouped_matmul_drhs",
    "grouped_matmul_dual_gated",
    "grouped_matmul_w8a8",
    "indexer_scores",
    "kda_attention",
    "kda_chunk",
    "kda_chunk_local",
    "kernel_delta_attention",
    "lightning_attention",
    "local_ffn_unsupported_reason",
    "mean_pooling",
    "mhc_coefficients",
    "mhc_collapse",
    "mhc_decode_gate_layout",
    "mhc_decode_read",
    "mhc_decode_supports",
    "mhc_decode_table_gates",
    "mhc_decode_write",
    "mhc_expand",
    "mhc_prefill_project",
    "mhc_prefill_read",
    "mhc_prefill_stats_rows",
    "mhc_prefill_supports",
    "mhc_prefill_write",
    "moe_decode_fused_w8a8",
    "moe_decode_fused_w8a8_unsupported_reason",
    "moe_group_topk_select",
    "moe_group_topk_select_op",
    "moe_group_topk_select_tilelang_available",
    "moe_local_ffn",
    "moe_route_sort",
    "moe_route_sort_unsupported_reason",
    "moe_row_gather",
    "moe_row_gather_quantized",
    "moe_row_gather_sum",
    "moe_row_gather_sum_packed",
    "moe_row_scatter",
    "multi_latent_ragged_page_attention",
    "multi_latent_ragged_page_attention_v2",
    "native_sparse_attention",
    "normalize_kernel_tile_policy",
    "pack_int4_adjacent",
    "pack_pool_bits",
    "packed_compressed_window_attention",
    "packed_row_gather_sum_unsupported_reason",
    "page_attention",
    "paged_pool_topk",
    "prefill_page_attention",
    "qsa_block_sparse_attention",
    "qsa_block_topk_select",
    "qsa_paged_attention",
    "quantized_matmul",
    "quantized_row_gather_unsupported_reason",
    "ragged_causal_conv1d",
    "ragged_causal_conv1d_head_sharded",
    "ragged_causal_conv1d_op",
    "ragged_decode_attention",
    "ragged_gated_delta_rule",
    "ragged_gated_delta_rule_decode_only",
    "ragged_gated_delta_rule_mixed_prefill",
    "ragged_gated_delta_rule_v2",
    "ragged_gated_delta_rule_v2_op",
    "ragged_gated_delta_rule_v2_with_window_states",
    "ragged_gather",
    "ragged_gather_reduce",
    "ragged_gdn_conv_decode_head_sharded",
    "ragged_kda",
    "ragged_kda_conv_decode",
    "ragged_kda_conv_decode_head_sharded",
    "ragged_kda_conv_decode_tilelang_unsupported_reason",
    "ragged_kda_conv_decode_triton_unsupported_reason",
    "ragged_kda_conv_decode_unsupported_reason",
    "ragged_kda_decode",
    "ragged_kda_decode_head_sharded",
    "ragged_kda_head_sharded",
    "ragged_page_attention_v2",
    "ragged_page_attention_v2_turboquant",
    "ragged_page_attention_v3",
    "ragged_page_attention_v3_turboquant",
    "ragged_short_conv_decode",
    "ragged_ssm2",
    "ragged_ssm2_op",
    "recurrent_attention",
    "reduce_scatter",
    "reduce_scatter_matmul",
    "reduce_sinks_to_heads",
    "relative_bias_attention",
    "relative_bias_ragged_page_attention",
    "reorder_conv_features_for_sharding",
    "resolve_mlp_combine",
    "ring_attention",
    "rms_norm",
    "rms_norm_gated",
    "rms_norm_tilelang_available",
    "row_gather_sum_unsupported_reason",
    "row_gather_unsupported_reason",
    "row_permute",
    "row_scatter_unsupported_reason",
    "rwkv4",
    "rwkv6",
    "rwkv7",
    "rwkv7_mul",
    "scaled_dot_product_attention",
    "set_gdn_kernel_tile_policy",
    "shared_expert_w8a8",
    "shared_expert_w8a8_unsupported_reason",
    "sinkhorn_knopp",
    "sparse_multi_latent_ragged_page_attention",
    "sparse_selected_attention",
    "split_gate_up",
    "state_space_v1",
    "state_space_v2",
    "topk",
    "unified_attention",
)
