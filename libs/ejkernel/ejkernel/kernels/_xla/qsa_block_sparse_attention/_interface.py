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

"""Registry entry for XLA QSA block-gathered sparse attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import qsa_block_sparse_attention_xla


@kernel_registry.register("qsa_block_sparse_attention", Platform.XLA, Backend.ANY, priority=0)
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
    """QSA block-gathered sparse attention with online float32 softmax (XLA reference).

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
        softmax_dtype: Accumulation dtype for softmax (promoted to at least float32).
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Query tile size for outer XLA scan.
        kv_token_chunk_size: KV token tile size for inner XLA scan.

    Returns:
        Attention outputs ``[batch, q_len, num_heads, value_dim]`` in ``query.dtype``.
    """
    return qsa_block_sparse_attention_xla(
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
        block_size=int(block_size),
        softmax_scale=softmax_scale,
        causal=bool(causal),
        softmax_dtype=softmax_dtype,
        precision=precision,
        q_chunk_size=int(q_chunk_size),
        kv_token_chunk_size=int(kv_token_chunk_size),
    )


__all__ = ("qsa_block_sparse_attention",)
