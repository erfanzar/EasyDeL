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

"""TileLang ragged paged attention v3 - JAX-callable public interface.

Executes a clean two-stage TileLang pipeline:
1. In-place aliased KV-cache scatter writing new ``keys``/``values`` into
   packed ``[P, PS, KG, KP, DP]`` (or ``head_dim == 64``) pages.
2. Grouped-head Tensor-Core Split-K attention (decode) or blocked ``BM = 64``
   Tensor-Core attention (prefill), reading packed KV pages once per KV head.
"""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ..._registry import Backend, Platform, kernel_registry
from ._impl import ragged_page_attention_v3_tilelang


@kernel_registry.register("ragged_page_attention_v3", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def ragged_page_attention_v3(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    keys: Float[Array, "total_tokens num_kv_heads head_dim"],
    values: Float[Array, "total_tokens num_kv_heads head_dim"],
    kv_cache: Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
    kv_lens: Int32[Array, "max_num_seqs"],
    block_tables: Int32[Array, "max_num_seqs_times_pages_per_seq"],
    query_start_loc: Int32[Array, "max_num_seqs_plus_1"],
    distribution: Int32[Array, "3"],
    softmax_aux: Float[Array, "..."] | None = None,
    *,
    softmax_scale: float = 1.0,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    chunk_prefill_size: int | None = None,
    num_kv_pages_per_block: int | None = None,
    num_queries_per_block: int | None = None,
    vmem_limit_bytes: int | None = None,
    chunk_size: int | None = None,
    alibi_slopes: Float[Array, "num_q_heads"] | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> tuple[
    Float[Array, "total_tokens num_q_heads head_dim"],
    Float[Array, "num_pages page_size num_kv_heads_x2_per_kv_packing kv_packing head_dim_padded"],
]:
    """Run ragged paged attention v3 via native TileLang kernels.

    Writes new K/V tokens into ``kv_cache`` via an in-place aliased TileLang
    scatter kernel and then computes causal paged attention using grouped-head
    Tensor-Core Split-K (decode) or blocked ``BM = 64`` Tensor-Core (prefill)
    kernels.

    Registered as ``("ragged_page_attention_v3", Platform.TILELANG, Backend.GPU)``.

    Args:
        queries: ``[total_tokens, num_q_heads, head_dim]`` float.
        keys: ``[total_tokens, num_kv_heads, head_dim]`` float.
        values: ``[total_tokens, num_kv_heads, head_dim]`` float.
        kv_cache: ``[num_pages, page_size, kv_groups, kv_packing, head_dim_padded]``
            packed KV page pool, updated in-place via output alias.
        kv_lens: Per-sequence KV length after update, ``[max_num_seqs]`` int32.
        block_tables: Flat page table ``[max_num_seqs * pages_per_seq]`` int32.
        query_start_loc: CSR offsets ``[max_num_seqs + 1]`` int32.
        distribution: ``[3]`` int32 where ``distribution[2]`` is active seq count.
        softmax_aux: Optional ``[num_q_heads]`` float sink logits.
        softmax_scale: Attention scale; defaults to ``1 / sqrt(head_dim)``.
        sliding_window: One-sided window radius; ``None`` disables.
        logits_soft_cap: Logit soft-cap; ``None`` disables.
        q_scale: Optional query affine scale.
        k_scale: Optional key score affine scale.
        v_scale: Optional output affine scale.
        chunk_prefill_size: Accepted for API compatibility; unused by TileLang.
        num_kv_pages_per_block: Optional KV tile size hint.
        num_queries_per_block: Accepted for API compatibility.
        vmem_limit_bytes: Accepted for API compatibility; unused by TileLang.
        chunk_size: Unsupported (routed to XLA by the operation module).
        alibi_slopes: Unsupported (routed to XLA by the operation module).
        num_warps: Optional warp count hint (mapped to CTA thread count).
        num_stages: Optional software-pipeline depth (default 2, SMEM-guarded).

    Returns:
        ``(output, updated_kv_cache)``.
    """
    return ragged_page_attention_v3_tilelang(
        queries=queries,
        keys=keys,
        values=values,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        block_tables=block_tables,
        query_start_loc=query_start_loc,
        distribution=distribution,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        num_kv_pages_per_block=num_kv_pages_per_block,
        num_queries_per_block=num_queries_per_block,
        vmem_limit_bytes=vmem_limit_bytes,
        chunk_size=chunk_size,
        alibi_slopes=alibi_slopes,
        num_warps=num_warps,
        num_stages=num_stages,
    )


__all__ = ["ragged_page_attention_v3"]
