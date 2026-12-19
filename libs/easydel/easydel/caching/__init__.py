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

"""Caching systems for EasyDeL inference (transformer, paged, recurrent, hybrid, compressed window, QSA)."""

from ._abstracts import OperationsMetadata, unwrap_metadata
from ._metadatabuilder import AttentionMetadataBuilder
from .budget import PagedCacheBudget, cap_paged_cache_pages, compute_paged_cache_budget
from .compressed_window import (
    CompressedWindowCache,
    CompressedWindowCacheConfig,
    CompressedWindowCacheView,
    CompressedWindowMetadata,
)
from .conv_kv import ConvKVCache, ConvKVCacheConfig, ConvKVCacheView
from .hybrid import (
    HybridCache,
    HybridCacheConfig,
    HybridCacheView,
    HybridMetadata,
    ParallelHybridCacheView,
)
from .kda import KDACache, KDACacheConfig, KDACacheView, KDAMetadata
from .mla_ragged_page import MLARaggedPagesCache, MLARaggedPagesCacheConfig, MLARaggedPagesCacheView
from .qsa import (
    DEFAULT_QSA_FULL_LAYER_TYPES,
    PagedQSACacheView,
    PLELinearCacheView,
    PLEOperationsLinearView,
    QSACacheView,
    QSAHybridCache,
    adapt_qsa_ple_operations_cache_views,
    attach_qsa_ple_operations_cache_configs,
    paged_qsa_token_map,
)
from .ragged_page import (
    RaggedPagesCache,
    RaggedPagesCacheConfig,
    RaggedPagesCacheView,
    RaggedPagesMetadata,
    canonicalize_dtype,
    dtype_to_string,
    resolve_ragged_cache_layout,
    resolve_v3_kv_head_layout,
)
from .recurrent import (
    RecurrentCache,
    RecurrentCacheConfig,
    RecurrentCacheView,
    RecurrentMetadata,
)
from .transformer import TransformerCache, TransformerCacheConfig, TransformerCacheView, TransformerMetadata
from .turboquant_ragged_page import (
    TurboQuantRaggedPagesCache,
    TurboQuantRaggedPagesCacheConfig,
    TurboQuantRaggedPagesCacheView,
)
from .unified_attention import UnifiedAttentionCache, UnifiedAttentionCacheConfig, UnifiedAttentionCacheView

__all__ = (
    "DEFAULT_QSA_FULL_LAYER_TYPES",
    "AttentionMetadataBuilder",
    "CompressedWindowCache",
    "CompressedWindowCacheConfig",
    "CompressedWindowCacheView",
    "CompressedWindowMetadata",
    "ConvKVCache",
    "ConvKVCacheConfig",
    "ConvKVCacheView",
    "HybridCache",
    "HybridCacheConfig",
    "HybridCacheView",
    "HybridMetadata",
    "KDACache",
    "KDACacheConfig",
    "KDACacheView",
    "KDAMetadata",
    "MLARaggedPagesCache",
    "MLARaggedPagesCacheConfig",
    "MLARaggedPagesCacheView",
    "OperationsMetadata",
    "PLELinearCacheView",
    "PLEOperationsLinearView",
    "PagedCacheBudget",
    "PagedQSACacheView",
    "ParallelHybridCacheView",
    "QSACacheView",
    "QSAHybridCache",
    "RaggedPagesCache",
    "RaggedPagesCacheConfig",
    "RaggedPagesCacheView",
    "RaggedPagesMetadata",
    "RecurrentCache",
    "RecurrentCacheConfig",
    "RecurrentCacheView",
    "RecurrentMetadata",
    "TransformerCache",
    "TransformerCacheConfig",
    "TransformerCacheView",
    "TransformerMetadata",
    "TurboQuantRaggedPagesCache",
    "TurboQuantRaggedPagesCacheConfig",
    "TurboQuantRaggedPagesCacheView",
    "UnifiedAttentionCache",
    "UnifiedAttentionCacheConfig",
    "UnifiedAttentionCacheView",
    "adapt_qsa_ple_operations_cache_views",
    "attach_qsa_ple_operations_cache_configs",
    "canonicalize_dtype",
    "cap_paged_cache_pages",
    "compute_paged_cache_budget",
    "dtype_to_string",
    "paged_qsa_token_map",
    "resolve_ragged_cache_layout",
    "resolve_v3_kv_head_layout",
    "unwrap_metadata",
)
