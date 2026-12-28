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

"""TileLang GPU registry entry for QSA block-aligned paged sparse gather attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ._impl import qsa_paged_attention_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16)


@kernel_registry.register("qsa_paged_attention", Platform.TILELANG, Backend.GPU, priority=200)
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
    """Blackwell/Hopper TileLang QSA block-aligned paged sparse gather attention.

    Reads raw v3 ``kv_pages`` zero-copy with grouped-head GQA reuse, on-device
    ``-1`` block compaction/skipping, dynamic token/page/sequence dimensions,
    Split-K saturation for small-batch decode, and exact IEEE FP32 softmax.

    Args:
        queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
        kv_pages: Paged v3 KV storage (4D or 5D).
        block_tables: Request page table ``[num_seqs, pages_per_seq]``.
        block_ids: Selected complete logical block IDs ``[total_tokens, num_sel_blocks]``,
            ``-1``-padded.
        req_ids: Request index per packed token ``[total_tokens]``.
        logical_positions: Zero-indexed logical token offset ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
        compress_ratio: Consecutive tokens per QSA block (must divide ``page_size``).
        softmax_scale: Attention scale; defaults to ``head_dim ** -0.5``.
        pair_in_head_dim: Whether K and V share the trailing head-dim axis.
        k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``.
        precision: Accepted for API parity and forwarded on XLA fallback.
        chunk_size: Accepted for API parity and forwarded on XLA fallback.

    Returns:
        Attention outputs ``[total_tokens, num_q_heads, head_dim]`` in ``kv_pages.dtype``.
    """
    ratio = int(compress_ratio)
    page_size = int(kv_pages.shape[1])
    if ratio <= 0 or page_size % ratio != 0:
        raise ValueError(f"qsa_paged_attention requires page_size ({page_size}) divisible by compress_ratio ({ratio}).")
    if kv_pages.ndim not in (4, 5):
        raise ValueError(f"kv_pages must be 4D or 5D, got shape {kv_pages.shape}.")

    num_q_heads = int(queries.shape[1])
    head_dim = int(queries.shape[2])
    head_dim_padded = int(kv_pages.shape[-1])
    flat_head_slots = math.prod(int(d) for d in kv_pages.shape[2:-1])
    kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2
    if kv_heads <= 0 or num_q_heads % kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be a positive multiple of kv_heads ({kv_heads}).")

    stored_k_dim = head_dim if k_headdim is None else int(k_headdim)
    if pair_in_head_dim:
        if head_dim > stored_k_dim or stored_k_dim + head_dim > head_dim_padded:
            raise ValueError(
                f"pair_in_head_dim layout requires head_dim ({head_dim}) <= k_headdim ({stored_k_dim}) "
                f"and k_headdim + head_dim <= head_dim_padded ({head_dim_padded})."
            )
    elif head_dim > head_dim_padded:
        raise ValueError(f"head_dim ({head_dim}) exceeds kv_pages storage width ({head_dim_padded}).")

    if (
        not has_tilelang_ffi_support()
        or queries.dtype not in _SUPPORTED_DTYPES
        or kv_pages.dtype not in _SUPPORTED_DTYPES
        or head_dim <= 0
        or head_dim > 256
    ):
        reference = kernel_registry.get("qsa_paged_attention", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            queries,
            kv_pages,
            block_tables,
            block_ids,
            req_ids,
            logical_positions,
            valid,
            compress_ratio=ratio,
            softmax_scale=softmax_scale,
            pair_in_head_dim=bool(pair_in_head_dim),
            k_headdim=k_headdim,
            precision=precision,
            chunk_size=int(chunk_size),
        )

    _ = (precision, chunk_size)
    return qsa_paged_attention_tilelang(
        queries,
        kv_pages,
        block_tables,
        block_ids,
        req_ids,
        logical_positions,
        valid,
        compress_ratio=ratio,
        softmax_scale=softmax_scale,
        pair_in_head_dim=bool(pair_in_head_dim),
        k_headdim=stored_k_dim,
    )


__all__ = ("qsa_paged_attention",)
