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

"""QSA (Qwen Sparse Attention) and PLE (Per-Layer Embedding) cache subpackage."""

from .cache import (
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

__all__ = (
    "DEFAULT_QSA_FULL_LAYER_TYPES",
    "PLELinearCacheView",
    "PLEOperationsLinearView",
    "PagedQSACacheView",
    "QSACacheView",
    "QSAHybridCache",
    "adapt_qsa_ple_operations_cache_views",
    "attach_qsa_ple_operations_cache_configs",
    "paged_qsa_token_map",
)
