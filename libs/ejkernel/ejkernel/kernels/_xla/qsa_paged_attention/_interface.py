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

"""Registry entry for XLA QSA block-aligned paged sparse gather attention."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import qsa_paged_attention_xla


@kernel_registry.register("qsa_paged_attention", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def qsa_paged_attention(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    kv_pages: Float[Array, "num_pages page_size ... head_dim_padded"],
    block_tables: Int[Array, "num_seqs pages_per_seq"],
    block_ids: Int[Array, "total_tokens num_sel_blocks"],
    req_ids: Int[Array, "total_tokens"],
    logical_positions: Int[Array, "total_tokens"],
    valid: Bool[Array, "total_tokens"],
    *,
    compress_ratio: int,
    softmax_scale: float | None = None,
    pair_in_head_dim: bool = False,
    k_headdim: int | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Float[Array, "total_tokens num_q_heads head_dim"]:
    """QSA block-aligned paged sparse gather attention (XLA reference/fallback).

    Attends each token's ``num_sel_blocks`` selected complete blocks of
    ``compress_ratio`` consecutive KV tokens directly from v3 paged storage,
    plus its incomplete trailing block of length ``(logical + 1) % compress_ratio``.

    Args:
        queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
        kv_pages: Paged v3 KV storage (4D or 5D).
        block_tables: Request page table ``[num_seqs, pages_per_seq]``.
        block_ids: Selected complete logical block IDs ``[total_tokens, num_sel_blocks]``,
            ``-1``-padded.
        req_ids: Request index per packed token ``[total_tokens]``.
        logical_positions: Zero-indexed logical token offset ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
        compress_ratio: Consecutive tokens per QSA block.
        softmax_scale: Attention scale; defaults to ``head_dim ** -0.5``.
        pair_in_head_dim: Whether K and V share the trailing head-dim axis.
        k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``.
        precision: Optional JAX matmul precision hint.
        chunk_size: Maximum query tokens per chunk loop iteration (XLA only).

    Returns:
        Attention outputs ``[total_tokens, num_q_heads, head_dim]`` in ``kv_pages.dtype``.
    """
    return qsa_paged_attention_xla(
        queries,
        kv_pages,
        block_tables,
        block_ids,
        req_ids,
        logical_positions,
        valid,
        compress_ratio=int(compress_ratio),
        softmax_scale=softmax_scale,
        pair_in_head_dim=bool(pair_in_head_dim),
        k_headdim=k_headdim,
        precision=precision,
        chunk_size=int(chunk_size),
    )


__all__ = ("qsa_paged_attention",)
