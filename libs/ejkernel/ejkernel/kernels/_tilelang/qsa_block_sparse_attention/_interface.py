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

"""TileLang GPU registry entry for differentiable QSA block-gathered sparse attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ._impl import qsa_block_sparse_attention_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


@kernel_registry.register("qsa_block_sparse_attention", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def qsa_block_sparse_attention(
    query: Float[Array, "batch q_len num_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
    kv_token_chunk_size: int = 256,
) -> Float[Array, "batch q_len num_heads value_dim"]:
    """Differentiable TileLang GPU QSA block-gathered sparse attention.

    Uses strictly ``O(S * k_blocks * block_size)`` per-query grouped-head
    block-gather forward + fused backward with exact FP32 straight-through
    ``selected_block_scores`` gradients, coalesced 128-bit ``D``-contiguous KV
    gathers, and exact IEEE FP32 online log2 softmax.

    Args:
        query: Queries ``[batch, q_len, num_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, value_dim]``.
        block_starts: Starting KV token indices of selected blocks
            ``[batch, idx_heads, q_len, k_blocks]``, ``-1`` for empty slots.
        selected_block_scores: Optional float32 block scores
            ``[batch, idx_heads, q_len, k_blocks]`` attached as a zero-primal
            straight-through additive logit bias.
        tail_indices: Optional trailing token indices
            ``[batch, idx_heads, q_len, tail_width]`` (``-1``-padded) attended
            with zero STE bias.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``.
        q_phys_indices: Optional physical KV-aligned query offsets ``[batch, q_len]``.
        key_valid: Optional boolean padding mask ``[batch, kv_len]``.
        q_segment_ids: Optional packed query segment IDs ``[batch, q_len]``.
        kv_segment_ids: Optional packed key segment IDs ``[batch, kv_len]``.
        block_size: Consecutive tokens in each selected block.
        softmax_scale: Multiplicative logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to enforce causal visibility.
        softmax_dtype: Accepted for API parity (TileLang always uses float32 softmax).
        precision: Accepted for API parity and forwarded on XLA fallback.
        q_chunk_size: Accepted for API parity and forwarded on XLA fallback.
        kv_token_chunk_size: Accepted for API parity and forwarded on XLA fallback.

    Returns:
        Attention outputs ``[batch, q_len, num_heads, value_dim]`` in ``query.dtype``.
    """
    _, q_len, num_heads, head_dim = (int(x) for x in query.shape)
    _, kv_len, num_kv_heads, _ = (int(x) for x in key.shape)
    value_dim = int(value.shape[-1])
    idx_heads = int(block_starts.shape[1])
    bs = int(block_size)

    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if num_heads % idx_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by idx_heads ({idx_heads}).")
    if bs < 1:
        raise ValueError(f"block_size must be positive, got {bs}.")

    if (
        not has_tilelang_ffi_support()
        or q_len == 0
        or kv_len == 0
        or query.dtype not in _SUPPORTED_DTYPES
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or head_dim <= 0
        or head_dim > 256
        or value_dim <= 0
        or value_dim > 256
    ):
        reference = kernel_registry.get("qsa_block_sparse_attention", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            query,
            key,
            value,
            block_starts,
            selected_block_scores,
            tail_indices,
            q_positions,
            kv_positions,
            q_phys_indices,
            key_valid,
            q_segment_ids,
            kv_segment_ids,
            block_size=bs,
            softmax_scale=softmax_scale,
            causal=bool(causal),
            softmax_dtype=softmax_dtype,
            precision=precision,
            q_chunk_size=int(q_chunk_size),
            kv_token_chunk_size=int(kv_token_chunk_size),
        )

    _ = (softmax_dtype, precision, q_chunk_size, kv_token_chunk_size)
    return qsa_block_sparse_attention_tilelang(
        query,
        key,
        value,
        block_starts,
        selected_block_scores,
        tail_indices,
        q_positions,
        kv_positions,
        q_phys_indices,
        key_valid,
        q_segment_ids,
        kv_segment_ids,
        block_size=bs,
        softmax_scale=softmax_scale,
        causal=bool(causal),
    )


__all__ = ("qsa_block_sparse_attention",)
