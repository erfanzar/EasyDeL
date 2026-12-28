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

"""TileLang unified paged causal attention (decode + prefill) public interface.

Exposes :func:`unified_attention` registered at ``"unified_attention"`` on
``Platform.TILELANG / Backend.GPU``. Dispatches to grouped-head Tensor-Core
Split-K decode, blocked Tensor-Core prefill, or the small-head-dim fallback
in :mod:`._impl`.
"""

from __future__ import annotations

import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int32

from ..._registry import Backend, Platform, kernel_registry
from ._impl import unified_attention_tilelang


@kernel_registry.register("unified_attention", Platform.TILELANG, Backend.GPU, priority=100)
@jaxtyping.jaxtyped(typechecker=beartype)
def unified_attention(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    key_cache: Float[Array, "num_blocks block_size num_kv_heads head_dim"],
    value_cache: Float[Array, "num_blocks block_size num_kv_heads head_dim"],
    kv_lens: Int32[Array, "num_seqs"],
    block_tables: Int32[Array, "num_seqs max_blocks_per_seq"],
    query_start_loc: Int32[Array, "num_seqs_plus_1"],
    alibi_slopes: Float[Array, "num_q_heads"] | None = None,
    qq_bias: Float[Array, "num_query_tokens num_query_tokens"] | None = None,
    softmax_aux: Float[Array, "num_q_heads"] | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    logits_soft_cap: float | None = None,
    seq_threshold_3d: int | None = None,
    num_par_softmax_segments: int | None = None,
    block_dim: int = 128,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> Float[Array, "total_tokens num_q_heads head_dim"]:
    """Run unified paged causal attention via native TileLang Tensor-Core kernels.

    Registered as ``"unified_attention"`` on ``Platform.TILELANG / Backend.GPU``.

    Routes ``head_dim >= 16`` (multiple of 16) to:
    - Blocked ``BM = 64`` Tensor-Core prefill (``total_tokens > num_seqs``),
      sharing KV reads across all query heads of a KV group with causal block skip.
    - Grouped-head Tensor-Core decode with adaptive Split-K + fused LSE combine
      (``total_tokens <= num_seqs``), reading each KV block once per KV head.

    Args:
        queries: ``(total_tokens, num_q_heads, head_dim, dtype)``.
        key_cache: Paged K cache ``(num_blocks, block_size, num_kv_heads, head_dim, dtype)``.
        value_cache: Paged V cache, same shape as ``key_cache``.
        kv_lens: Int32 ``(num_seqs,)`` total KV length (context + query) per sequence.
        block_tables: Int32 ``(num_seqs, max_blocks_per_seq)`` physical block IDs.
        query_start_loc: Int32 ``(num_seqs + 1,)`` cumulative query token offsets.
        alibi_slopes: Optional float ``(num_q_heads,)`` ALiBi slopes.
        qq_bias: Optional float square QQ-bias matrix for query-query biasing.
        softmax_aux: Optional float ``(num_q_heads,)`` attention sink logits.
        softmax_scale: Attention scale; defaults to ``1 / sqrt(head_dim)``.
        causal: Must be ``True`` (non-causal is unsupported).
        sliding_window: Attend only to keys within this window; ``None``/0 disables.
        logits_soft_cap: Tanh soft-cap applied to raw logits; ``None``/0.0 disables.
        seq_threshold_3d: Sequence threshold below which Split-K is enabled when
            ``num_par_softmax_segments`` is explicitly set.
        num_par_softmax_segments: Explicit Split-K partition count for decode;
            when ``None``, uses adaptive B300 occupancy selection.
        block_dim: Accepted for API compatibility with CUDA; unused by TileLang.
        num_warps: Warp count hint (mapped to CTA thread count).
        num_stages: Software-pipeline stage depth (default 2, SMEM-guarded).

    Returns:
        Output tensor ``(total_tokens, num_q_heads, head_dim, dtype)``.
    """
    return unified_attention_tilelang(
        queries=queries,
        key_cache=key_cache,
        value_cache=value_cache,
        kv_lens=kv_lens,
        block_tables=block_tables,
        query_start_loc=query_start_loc,
        alibi_slopes=alibi_slopes,
        qq_bias=qq_bias,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        seq_threshold_3d=seq_threshold_3d,
        num_par_softmax_segments=num_par_softmax_segments,
        block_dim=block_dim,
        num_warps=num_warps,
        num_stages=num_stages,
    )


__all__ = ["unified_attention"]
