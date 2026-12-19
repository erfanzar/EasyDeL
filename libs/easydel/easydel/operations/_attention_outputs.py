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

"""Attention output container for EasyDeL attention operations."""

from __future__ import annotations

from eformer.pytree import auto_pytree
from jax import Array
from jaxtyping import Float

from easydel.caching import RaggedPagesCacheView, TransformerCacheView, UnifiedAttentionCacheView

from ._operation_impl import OperationOutput


@auto_pytree
class AttentionOutput(OperationOutput):
    """Pytree container for attention outputs, optional weights, and updated cache view."""

    attention_weights: Float[Array, "batch num_heads seq_len seq_len"] | None = None
    attention_outputs: Float[Array, "batch seq_len num_heads head_dim"] | None = None
    cache_view: TransformerCacheView | RaggedPagesCacheView | UnifiedAttentionCacheView | None = None
