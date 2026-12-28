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

"""Registry entry for the native TileLang GPU paged pool top-k kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..._registry import Backend, Platform, kernel_registry
from ._impl import paged_pool_topk_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


@kernel_registry.register("paged_pool_topk", Platform.TILELANG, Backend.GPU, priority=200)
def paged_pool_topk(
    query: jax.Array,
    head_weights: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    seq_ids: jax.Array,
    num_pools: jax.Array,
    *,
    k: int,
    sm_scale: float,
    relu: bool = True,
    precision=None,
    pool_chunk: int = 1024,
) -> jax.Array:
    """Keep each row's ``k`` best pools from paged pool summaries on GPU via TileLang.

    Runs Tensor-Core ``T.gemm`` paged scoring with early-exit on inactive pool
    blocks, followed by a native zero-atomic ``O(n_pools)`` radix-select kernel
    with ascending compaction.

    Args:
        query: ``[T, H, D]`` indexer queries.
        head_weights: ``[T, H]`` per-head weights (scaling folded in).
        pool_pages: ``[P, pools_per_page, D]`` completed-pool summaries.
        block_tables: ``[S, pages_per_seq]`` page table shared with the KV cache.
        seq_ids: ``[T]`` sequence of each row.
        num_pools: ``[T]`` scorable pools per row (0 = select nothing).
        k: Pools kept per row (static).
        sm_scale: Score scale before the activation.
        relu: Per-head ``relu`` before weighting.
        precision: Accepted for API compatibility (TileLang accumulates in fp32).
        pool_chunk: Accepted for API compatibility (XLA-only chunk hint).

    Returns:
        ``[T, k]`` int32 pool ids, ascending, ``-1``-padded; the set equals
        ``jax.lax.top_k`` over the row's scores (ties to the lowest id).
    """
    _ = (precision, pool_chunk)
    if query.ndim != 3 or head_weights.ndim != 2 or pool_pages.ndim != 3 or block_tables.ndim != 2:
        raise ValueError(
            f"paged_pool_topk: invalid ranks query={query.shape}, head_weights={head_weights.shape}, "
            f"pool_pages={pool_pages.shape}, block_tables={block_tables.shape}"
        )
    if (
        query.dtype not in _SUPPORTED_DTYPES
        or head_weights.dtype not in _SUPPORTED_DTYPES
        or pool_pages.dtype not in _SUPPORTED_DTYPES
    ):
        raise NotImplementedError("TileLang paged_pool_topk supports float16/bfloat16/float32 inputs.")
    k_int = int(k)
    if k_int < 0:
        raise ValueError(f"paged_pool_topk: k must be non-negative, got {k_int}")
    return paged_pool_topk_tilelang(
        query,
        head_weights,
        pool_pages,
        block_tables,
        seq_ids,
        num_pools,
        k=k_int,
        sm_scale=float(sm_scale),
        relu=bool(relu),
    )


__all__ = ("paged_pool_topk",)
