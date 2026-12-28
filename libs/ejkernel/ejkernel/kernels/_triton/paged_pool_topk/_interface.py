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

"""Registry entry for the explicit opt-in Triton GPU paged pool top-k kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.paged_pool_topk._interface import paged_pool_topk as _xla_paged_pool_topk
from ._triton_impl_fwd import paged_pool_topk_triton

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)
_MAX_GRID_ROWS = 65535
_MAX_HEAD_DIM = 256


def _is_triton_supported(
    query: jax.Array,
    head_weights: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    k: int,
) -> bool:
    """Return True when inputs fit the Triton paged pool scorer contract."""
    if query.ndim != 3 or head_weights.ndim != 2 or pool_pages.ndim != 3 or block_tables.ndim != 2:
        return False
    total, heads, dim = (int(x) for x in query.shape)
    num_pages, pools_per_page, pool_dim = (int(x) for x in pool_pages.shape)
    num_seqs, pages_per_seq = (int(x) for x in block_tables.shape)
    max_pools = pages_per_seq * pools_per_page
    return (
        0 < total <= _MAX_GRID_ROWS
        and heads > 0
        and 0 < dim <= _MAX_HEAD_DIM
        and pool_dim == dim
        and head_weights.shape == (total, heads)
        and num_pages > 0
        and pools_per_page > 0
        and num_seqs > 0
        and pages_per_seq > 0
        and 0 < k <= max_pools
        and query.dtype in _SUPPORTED_DTYPES
        and head_weights.dtype in _SUPPORTED_DTYPES
        and pool_pages.dtype in _SUPPORTED_DTYPES
    )


# Priority -1 keeps unqualified GPU lookups on XLA (priority 0) even after opt-in import.
@kernel_registry.register("paged_pool_topk", Platform.TRITON, Backend.GPU, priority=-1)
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
    """Keep each row's ``k`` best pools from paged pool summaries on GPU via Triton.

    Computes exact paged scores in one fused Triton pass with early exit on
    inactive pool blocks, then selects the exact top-k sorted ascending with
    ``-1`` last. Unsupported shapes or dtypes (including ``T == 0``, ``k <= 0``,
    ``max_pools < k``, or ``D > 256``) route cleanly to the XLA implementation.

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
        precision: Matmul precision.
        pool_chunk: Pools scored per running-top-k step (XLA fallback only).

    Returns:
        ``[T, k]`` int32 pool ids, ascending, ``-1``-padded; the set equals
        ``jax.lax.top_k`` over the row's scores (ties to the lowest id).
    """
    k_int = int(k)
    if not _is_triton_supported(query, head_weights, pool_pages, block_tables, k_int):
        return _xla_paged_pool_topk(
            query,
            head_weights,
            pool_pages,
            block_tables,
            seq_ids,
            num_pools,
            k=k_int,
            sm_scale=float(sm_scale),
            relu=bool(relu),
            precision=precision,
            pool_chunk=int(pool_chunk),
        )
    return paged_pool_topk_triton(
        query,
        head_weights,
        pool_pages,
        block_tables,
        seq_ids,
        num_pools,
        k=k_int,
        sm_scale=float(sm_scale),
        relu=bool(relu),
        precision=precision,
        pool_chunk=int(pool_chunk),
    )


__all__ = ("paged_pool_topk",)
