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

"""Registered EasyDeL attention, sequence-modeling, MoE, collective, and serving operations."""

from .alibi_blockwise_attention import AlibiBlockwiseAttn
from .blocksparse_attention import BlockSparseAttn
from .causal_conv1d import CausalConv1DOp, CausalConv1DSplit3Op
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
from .gpu_training_ops import (
    FusedCrossEntropyOp,
    GatedResidualInjectOp,
    GatedResidualInjectRmsNormOp,
    GatedResidualMixMeanOp,
    QsaBlockSparseAttentionOp,
    QsaBlockTopKSelectOp,
    RmsNormGatedOp,
    RmsNormOp,
)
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
    MoeGroupTopKSelectOp,
    MoeLocalFfnOp,
    MoeRouteSortOp,
    MoeRowGatherOp,
    MoeRowGatherQuantizedOp,
    MoeRowGatherSumOp,
    MoeRowGatherSumPackedOp,
    MoeRowScatterOp,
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
    "CausalConv1DSplit3Op",
    "ChannelwiseQuantizedMatmulOp",
    "CompressedWindowAttn",
    "CompressedWindowDecodeAttn",
    "DsaGatherAttn",
    "DsaPoolSparseAttn",
    "DualStreamAttn",
    "DualStreamRaggedPageAttn",
    "FlashAttn",
    "FusedCrossEntropyOp",
    "FusedMlpOp",
    "GDNComputeScheduleV2",
    "GDNComputeScheduleV2Config",
    "GatedDeltaRuleOp",
    "GatedDeltaRuleOutput",
    "GatedPoolCompressOp",
    "GatedPoolCompressOutput",
    "GatedResidualInjectOp",
    "GatedResidualInjectRmsNormOp",
    "GatedResidualMixMeanOp",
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
    "MoeGroupTopKSelectOp",
    "MoeLocalFfnOp",
    "MoeRouteSortOp",
    "MoeRowGatherOp",
    "MoeRowGatherQuantizedOp",
    "MoeRowGatherSumOp",
    "MoeRowGatherSumPackedOp",
    "MoeRowScatterOp",
    "MultiLatentRaggedPageAttn",
    "MultiLatentRaggedPageAttnV2",
    "PackedCompressedWindowAttn",
    "PagedFlashAttn",
    "PagedPoolTopKOp",
    "PagedReferenceAttn",
    "QsaBlockSparseAttentionOp",
    "QsaBlockTopKSelectOp",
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
    "RmsNormGatedOp",
    "RmsNormOp",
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
