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

"""Low-level attention operator implementations.

Provides concrete implementations of various attention mechanisms
with hardware-specific optimizations. These operators are used by
the higher-level FlexibleAttentionModule.

Classes:
    OperationImpl: Base class for attention implementations
    OperationMetadata: Metadata for attention computation
    AttentionOutput: Output container for attention results
    OperationRegistry: Registry for attention implementations

Implementations:
    AutoRegressiveDecodeAttn: Optimized for autoregressive decoding
    FlashAttn: FlashAttention implementation
    RaggedPageAttnV3: Paged attention for efficient inference v3
    RaggedPageAttnV2: Paged attention for efficient inference v2
    RingAttn: Ring attention for sequence parallelism
    ScaledDotProductAttn: Standard scaled dot-product attention
    BlockSparseAttn: Splash attention for TPUs
    VanillaAttn: Basic dot-product attention

Example:
    >>> from easydel.layers.attention_operator import FlashAttn
    >>> flash_attn = FlashAttn(
    ...     num_heads=16,
    ...     head_dim=64,
    ...     dtype=jnp.float16
    ... )
    >>> output = flash_attn.compute(
    ...     query, key, value,
    ...     mask=attention_mask
    ... )
"""

from ejkernel.modules.operations.configs import (  # pyright: ignore[reportMissingTypeStubs]
    AttentionConfig,
    BaseOperationConfig,
    BlockSparseAttentionConfig,
    FlashAttentionConfig,
    RaggedPageAttentionv2Config,
    RaggedPageAttentionv3Config,
    RelativeBiasAttentionConfig,
    RelativeBiasRaggedPageAttentionConfig,
    RingAttentionConfig,
    ScaledDotProductAttentionConfig,
    UnifiedAttentionConfig,
)

from ._attention_outputs import AttentionOutput
from ._operation_impl import OperationCapabilities, OperationImpl, OperationMetadata, OperationRegistry
from .executor import OperationExecutor
from .kernels import (
    AlibiBlockwiseAttn,
    AllGatherMatmulOp,
    AllGatherOp,
    AllReduceOp,
    AutoRegressiveDecodeAttn,
    BlockSparseAttn,
    CausalConv1DOp,
    CausalConv1DSplit3Op,
    ChannelwiseQuantizedMatmulOp,
    DualStreamAttn,
    DualStreamRaggedPageAttn,
    FlashAttn,
    FusedCrossEntropyOp,
    FusedMlpOp,
    GatedResidualInjectOp,
    GatedResidualInjectRmsNormOp,
    GatedResidualMixMeanOp,
    GlmMoeDsaIndexerOp,
    GlmMoeDsaIndexerOutput,
    GroupedMatmulChannelwiseOp,
    GroupedMatmulOp,
    GroupedMatmulW8A8Op,
    KdaChunkLocalOp,
    LightningAttnOp,
    MeanPoolingOp,
    MHCCoefficientsOp,
    MHCCollapseOp,
    MHCDecodeReadOp,
    MHCDecodeWriteOp,
    MHCExpandOp,
    MHCPrefillProjectOp,
    MHCPrefillReadOp,
    MHCPrefillWriteOp,
    MoeDecodeFusedW8A8Op,
    MoeGroupTopKSelectOp,
    MoeLocalFfnOp,
    MoeRouteSortOp,
    MoeRowGatherOp,
    MoeRowGatherQuantizedOp,
    MoeRowGatherSumOp,
    MoeRowGatherSumPackedOp,
    MoeRowScatterOp,
    PackedCompressedWindowAttn,
    PagedFlashAttn,
    PagedPoolTopKOp,
    QsaBlockSparseAttentionOp,
    QsaBlockTopKSelectOp,
    QuantizedMatmulOp,
    RaggedPageAttnV2,
    RaggedPageAttnV3,
    RaggedShortConvDecodeOp,
    ReduceScatterMatmulOp,
    ReduceScatterOp,
    RelativeBiasAttn,
    RelativeBiasRaggedPageAttn,
    RingAttn,
    RmsNormGatedOp,
    RmsNormOp,
    RWKV4Op,
    RWKV6Op,
    RWKV7Op,
    ScaledDotProductAttn,
    SharedExpertW8A8Op,
    SinkhornKnoppOp,
    SparseSelectedAttn,
    TopKOp,
    VanillaAttn,
)
from .requirements import (
    CacheRequirements,
    CacheType,
    ExecutionMode,
    MetadataField,
    MetadataRequirements,
    ModeSpecificBuilder,
    ModeSpecificRequirements,
    OperationRequirements,
    RequirementsBuilder,
    RequirementsValidator,
    ValidationResult,
)
from .runtime import (
    active_operation_config,
    invalidate_operation_cache,
    resolve_operation,
    resolve_operation_metadata,
)

__all__ = (
    "AlibiBlockwiseAttn",
    "AllGatherMatmulOp",
    "AllGatherOp",
    "AllReduceOp",
    "AttentionConfig",
    "AttentionOutput",
    "AutoRegressiveDecodeAttn",
    "BaseOperationConfig",
    "BlockSparseAttentionConfig",
    "BlockSparseAttn",
    "CacheRequirements",
    "CacheType",
    "CausalConv1DOp",
    "CausalConv1DSplit3Op",
    "ChannelwiseQuantizedMatmulOp",
    "DualStreamAttn",
    "DualStreamRaggedPageAttn",
    "ExecutionMode",
    "FlashAttentionConfig",
    "FlashAttn",
    "FusedCrossEntropyOp",
    "FusedMlpOp",
    "GatedResidualInjectOp",
    "GatedResidualInjectRmsNormOp",
    "GatedResidualMixMeanOp",
    "GlmMoeDsaIndexerOp",
    "GlmMoeDsaIndexerOutput",
    "GroupedMatmulChannelwiseOp",
    "GroupedMatmulOp",
    "GroupedMatmulW8A8Op",
    "KdaChunkLocalOp",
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
    "MetadataField",
    "MetadataRequirements",
    "ModeSpecificBuilder",
    "ModeSpecificRequirements",
    "MoeDecodeFusedW8A8Op",
    "MoeGroupTopKSelectOp",
    "MoeLocalFfnOp",
    "MoeRouteSortOp",
    "MoeRowGatherOp",
    "MoeRowGatherQuantizedOp",
    "MoeRowGatherSumOp",
    "MoeRowGatherSumPackedOp",
    "MoeRowScatterOp",
    "OperationCapabilities",
    "OperationExecutor",
    "OperationImpl",
    "OperationMetadata",
    "OperationRegistry",
    "OperationRequirements",
    "PackedCompressedWindowAttn",
    "PagedFlashAttn",
    "PagedPoolTopKOp",
    "QsaBlockSparseAttentionOp",
    "QsaBlockTopKSelectOp",
    "QuantizedMatmulOp",
    "RWKV4Op",
    "RWKV6Op",
    "RWKV7Op",
    "RaggedPageAttentionv2Config",
    "RaggedPageAttentionv3Config",
    "RaggedPageAttnV2",
    "RaggedPageAttnV3",
    "RaggedShortConvDecodeOp",
    "ReduceScatterMatmulOp",
    "ReduceScatterOp",
    "RelativeBiasAttentionConfig",
    "RelativeBiasAttn",
    "RelativeBiasRaggedPageAttentionConfig",
    "RelativeBiasRaggedPageAttn",
    "RequirementsBuilder",
    "RequirementsValidator",
    "RingAttentionConfig",
    "RingAttn",
    "RmsNormGatedOp",
    "RmsNormOp",
    "ScaledDotProductAttentionConfig",
    "ScaledDotProductAttn",
    "SharedExpertW8A8Op",
    "SinkhornKnoppOp",
    "SparseSelectedAttn",
    "TopKOp",
    "UnifiedAttentionConfig",
    "ValidationResult",
    "VanillaAttn",
    "active_operation_config",
    "invalidate_operation_cache",
    "resolve_operation",
    "resolve_operation_metadata",
)
