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

"""Attention and sequence modeling operation implementations.

This subpackage contains the concrete implementations of various attention
mechanisms and sequence modeling operations used in EasyDeL. Each implementation
is registered with the OperationRegistry and can be instantiated by name.

Attention Operations:
    BlockSparseAttn: Splash Attention for TPU using Pallas kernels.
        Optimized block-sparse attention for sequences divisible by 128.

    FlashAttn: Flash Attention implementation for GPU and TPU.
        Memory-efficient attention with O(N) memory complexity.

    RingAttn: Ring Attention for sequence parallelism.
        Distributes attention computation across multiple devices.

    ScaledDotProductAttn: Standard SDPA using JAX primitives.
        Leverages jax.nn.dot_product_attention with automatic backend selection.

    VanillaAttn: Reference attention implementation.
        Standard scaled dot-product attention with optional weights.

    AutoRegressiveDecodeAttn: Optimized single-token decoding attention.
        Specialized for autoregressive generation with KV-cache.

    UnifiedAttn: Unified attention for continuous batching.
        Combines prefill and decode in a single kernel for continuous serving.

    RaggedPageAttnV2, RaggedPageAttnV3: Paged attention variants.
        Memory-efficient attention with page-based KV-cache management.

    PagedFlashAttn: Flash attention over a paged KV-cache.
        Combines flash-attention compute with page-based cache addressing.

    MultiLatentRaggedPageAttn: Paged ragged attention for multi-latent (MLA)
        models. Handles the compressed latent KV layout under continuous
        batching.

    GlmMoeDsaIndexerOp: GLM MoE deep-sparse-attention (DSA) sparse indexer.
        Selects the sparse key/value indices consumed by the DSA attention
        path.

State Space Model Operations:
    SSM1Op: Mamba/S4 style selective state space layer.
        Linear-time sequence modeling with selective gating.

    SSM2Op: Mamba-2 style state space layer with SSD kernel.
        Improved state space model with structured state decay.

    packed_ssm1_fwd, packed_ssm2_fwd: Packed selective state-space scans.
        Advance independent request slots while preserving state across padding.

    GatedDeltaRuleOp: Gated Delta Rule linear attention.
        Recurrent linear attention for hybrid transformer architectures.

    KernelDeltaAttnOp: Kernel Delta Attention (KDA).
        Linear attention variant used in Kimi Linear models.

Continuous-Batching / Inference Operations:
    RaggedCausalConv1D: Packed ragged causal depthwise conv1d operation.
        Short causal convolution preceding the GDR recurrence in linear-attention
        hybrids. Re-exports ``ragged_causal_conv1d`` and
        ``ragged_causal_conv1d_head_sharded`` from eJKernel.

    RaggedGatedDeltaRule: Packed ragged GDN v2 operation.
        Mixed prefill/decode gated-delta recurrence over a flat token stream for
        eSurge serving. Also re-exports ``ragged_gdn_conv_decode_head_sharded``
        from eJKernel.

    GDNComputeScheduleV2 / GDNComputeScheduleV2Config / compute_schedule_table_v2:
        Grid-schedule construction for the ragged GDN Pallas kernels under
        continuous batching.

Output Containers:
    GatedDeltaRuleOutput, SSM1Output, SSM2Output, KDAOutput,
    GlmMoeDsaIndexerOutput: ``AttentionOutput`` subclasses carrying the
    operation-specific results (e.g. updated recurrent/convolution state).

Note:
    Several of the linear-attention / state-space operations
    (``GatedDeltaRuleOp``, ``RaggedCausalConv1D``, ``RaggedGatedDeltaRule`` and
    the GDN schedule helpers) are thin EasyDeL adapter layers that declare
    requirements and participate in ``OperationRegistry`` while delegating the
    actual computation and backend selection to eJKernel.

Example:
    >>> from easydel.operations import OperationRegistry, OperationMetadata
    >>> from easydel.operations.kernels import FlashAttn, VanillaAttn
    >>>
    >>> # Create attention by name through registry
    >>> metadata = OperationMetadata(runtime_dtype=jnp.float16)
    >>> attn = OperationRegistry.create("flash", metadata)
    >>>
    >>> # Or instantiate directly
    >>> flash_attn = FlashAttn(metadata)
    >>> vanilla_attn = VanillaAttn(metadata)
"""

from .alibi_blockwise_attention import AlibiBlockwiseAttn
from .blocksparse_attention import BlockSparseAttn
from .causal_conv1d import CausalConv1DOp
from .collectives import (
    AllGatherMatmulOp,
    AllGatherOp,
    AllReduceOp,
    ReduceScatterMatmulOp,
    ReduceScatterOp,
)
from .compressed_window_attention import CompressedWindowAttn
from .compressed_window_decode import CompressedWindowDecodeAttn
from .decode_attention import AutoRegressiveDecodeAttn
from .dsa_gather_attention import DsaGatherAttn
from .dsa_pool_sparse_attention import DsaPoolSparseAttn
from .dsa_sparse_attention import SparseSelectedAttn
from .dual_stream_attention import DualStreamAttn
from .dual_stream_ragged_page_attention import DualStreamRaggedPageAttn
from .flash_attention import FlashAttn
from .fused_mlp import FusedMlpOp
from .gated_delta_rule import GatedDeltaRuleOp, GatedDeltaRuleOutput
from .gated_pool_compress import GatedPoolCompressOp, GatedPoolCompressOutput, gated_pool_compress_op
from .gdn_compute_schedule_v2 import GDNComputeScheduleV2, GDNComputeScheduleV2Config, compute_schedule_table_v2
from .glm_moe_dsa_indexer import GlmMoeDsaIndexerOp, GlmMoeDsaIndexerOutput
from .grouped_matmul import (
    GroupedMatmulChannelwiseOp,
    GroupedMatmulOp,
    GroupedMatmulW8A8Op,
    MoeDecodeFusedW8A8Op,
    SharedExpertW8A8Op,
)
from .indexer_distill import IndexerDistillKLOp, IndexerDistillKLOutput, LazyIndexerScores, indexer_distill_kl_op
from .indexer_scores import IndexerScoresOp, IndexerScoresOutput, indexer_scores_op
from .inference_conv1d import (
    RaggedCausalConv1D,
    RaggedShortConvDecodeOp,
    ragged_causal_conv1d,
    ragged_causal_conv1d_head_sharded,
    ragged_short_conv_decode,
    reorder_conv_features_for_sharding,
)
from .inference_gdn import RaggedGatedDeltaRule, ragged_gdn_conv_decode_head_sharded
from .kda import KdaChunkLocalOp, KDAOutput, KernelDeltaAttnOp, fused_kda_gate, fused_kda_gate_per_channel
from .lightning_attention import LightningAttnOp
from .mean_pooling import MeanPoolingOp
from .mhc import (
    MHCCoefficientsOp,
    MHCCollapseOp,
    MHCDecodeReadOp,
    MHCDecodeWriteOp,
    MHCExpandOp,
    MHCPrefillProjectOp,
    MHCPrefillReadOp,
    MHCPrefillWriteOp,
    SinkhornKnoppOp,
)
from .moe_kernels import (
    MoeLocalFfnOp,
    MoeRowGatherOp,
    MoeRowGatherQuantizedOp,
    MoeRowGatherSumOp,
    MoeRowGatherSumPackedOp,
)
from .multi_latent_ragged_page_attention import MultiLatentRaggedPageAttn, MultiLatentRaggedPageAttnV2
from .packed_compressed_window_attention import PackedCompressedWindowAttn
from .paged_flash_attention import PagedFlashAttn
from .paged_pool_topk import PagedPoolTopKOp
from .quantized_matmul import ChannelwiseQuantizedMatmulOp, QuantizedMatmulOp
from .ragged_kda import RaggedKDAOp, kda_ragged_rows_forward, kda_verify_rows_forward
from .ragged_kda_decode import (
    RaggedKDAConvDecodeOp,
    RaggedKDADecodeOp,
    kda_decode_rows_forward,
    kda_rows_forward,
)
from .ragged_page_attention import PagedReferenceAttn, RaggedPageAttnV2, RaggedPageAttnV3
from .relative_bias_attention import RelativeBiasAttn
from .relative_bias_ragged_page_attention import RelativeBiasRaggedPageAttn
from .ring_attention import RingAttn, RingPagedAttn
from .rwkv import RWKV4Op, RWKV6Op, RWKV7Op
from .scaled_dot_product_attention import ScaledDotProductAttn
from .ssm1 import SSM1Op, SSM1Output, packed_ssm1_fwd
from .ssm2 import SSM2Op, SSM2Output, packed_ssm2_fwd
from .topk import TopKOp
from .unified_attention import UnifiedAttn
from .vanilla_attention import VanillaAttn

__all__ = (
    "AlibiBlockwiseAttn",
    "AllGatherMatmulOp",
    "AllGatherOp",
    "AllReduceOp",
    "AutoRegressiveDecodeAttn",
    "BlockSparseAttn",
    "CausalConv1DOp",
    "ChannelwiseQuantizedMatmulOp",
    "CompressedWindowAttn",
    "CompressedWindowDecodeAttn",
    "DsaGatherAttn",
    "DsaPoolSparseAttn",
    "DualStreamAttn",
    "DualStreamRaggedPageAttn",
    "FlashAttn",
    "FusedMlpOp",
    "GDNComputeScheduleV2",
    "GDNComputeScheduleV2Config",
    "GatedDeltaRuleOp",
    "GatedDeltaRuleOutput",
    "GatedPoolCompressOp",
    "GatedPoolCompressOutput",
    "GlmMoeDsaIndexerOp",
    "GlmMoeDsaIndexerOutput",
    "GroupedMatmulChannelwiseOp",
    "GroupedMatmulOp",
    "GroupedMatmulW8A8Op",
    "IndexerDistillKLOp",
    "IndexerDistillKLOutput",
    "IndexerScoresOp",
    "IndexerScoresOutput",
    "KDAOutput",
    "KdaChunkLocalOp",
    "KernelDeltaAttnOp",
    "LazyIndexerScores",
    "LightningAttnOp",
    "MHCCoefficientsOp",
    "MHCCollapseOp",
    "MHCDecodeReadOp",
    "MHCDecodeWriteOp",
    "MHCExpandOp",
    "MHCPrefillProjectOp",
    "MHCPrefillReadOp",
    "MHCPrefillWriteOp",
    "MeanPoolingOp",
    "MoeDecodeFusedW8A8Op",
    "MoeLocalFfnOp",
    "MoeRowGatherOp",
    "MoeRowGatherQuantizedOp",
    "MoeRowGatherSumOp",
    "MoeRowGatherSumPackedOp",
    "MultiLatentRaggedPageAttn",
    "MultiLatentRaggedPageAttnV2",
    "PackedCompressedWindowAttn",
    "PagedFlashAttn",
    "PagedPoolTopKOp",
    "PagedReferenceAttn",
    "QuantizedMatmulOp",
    "RWKV4Op",
    "RWKV6Op",
    "RWKV7Op",
    "RaggedCausalConv1D",
    "RaggedGatedDeltaRule",
    "RaggedKDAConvDecodeOp",
    "RaggedKDADecodeOp",
    "RaggedKDAOp",
    "RaggedPageAttnV2",
    "RaggedPageAttnV3",
    "RaggedShortConvDecodeOp",
    "ReduceScatterMatmulOp",
    "ReduceScatterOp",
    "RelativeBiasAttn",
    "RelativeBiasRaggedPageAttn",
    "RingAttn",
    "RingPagedAttn",
    "SSM1Op",
    "SSM1Output",
    "SSM2Op",
    "SSM2Output",
    "ScaledDotProductAttn",
    "SharedExpertW8A8Op",
    "SinkhornKnoppOp",
    "SparseSelectedAttn",
    "TopKOp",
    "UnifiedAttn",
    "VanillaAttn",
    "compute_schedule_table_v2",
    "fused_kda_gate",
    "fused_kda_gate_per_channel",
    "gated_pool_compress_op",
    "indexer_distill_kl_op",
    "indexer_scores_op",
    "kda_decode_rows_forward",
    "kda_ragged_rows_forward",
    "kda_rows_forward",
    "kda_verify_rows_forward",
    "packed_ssm1_fwd",
    "packed_ssm2_fwd",
    "ragged_causal_conv1d",
    "ragged_causal_conv1d_head_sharded",
    "ragged_gdn_conv_decode_head_sharded",
    "ragged_short_conv_decode",
    "reorder_conv_features_for_sharding",
)
