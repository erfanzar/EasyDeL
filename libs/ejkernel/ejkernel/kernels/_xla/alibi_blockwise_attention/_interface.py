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

"""XLA registry entry (priority 0 fallback) for Q/K-tiled online-softmax ALiBi attention."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jax import numpy as jnp
from jaxtyping import Array, Bool, DTypeLike, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import alibi_blockwise_attention_xla


@kernel_registry.register("alibi_blockwise_attention", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def alibi_blockwise_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    alibi_slopes: Float[Array, "..."] | None = None,
    alibi_bias: Float[Array, "..."] | None = None,
    attention_mask: Bool[Array, "..."] | None = None,
    q_segment_ids: Int[Array, "..."] | None = None,
    kv_segment_ids: Int[Array, "..."] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    softmax_aux: Float[Array, "..."] | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    sliding_window: int | tuple[int, int] | None = None,
    logits_soft_cap: float | None = None,
    query_chunk_size: int = 128,
    key_chunk_size: int = 512,
    softmax_dtype: DTypeLike = jnp.float32,
    out_dtype: DTypeLike | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Q/K-tiled online-softmax ALiBi attention (XLA reference and mandatory fallback).

    Args:
        query: Queries ``[batch, q_len, num_q_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        alibi_slopes: Optional per-head ALiBi slopes ``[num_q_heads]`` or
            ``[batch, num_q_heads]``.
        alibi_bias: Optional additive ALiBi bias tensor (2D, 3D, or 4D).
        attention_mask: Optional boolean attention mask (2D, 3D, or 4D).
        q_segment_ids: Optional query packed-document segment ids.
        kv_segment_ids: Optional key/value packed-document segment ids.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``.
        softmax_aux: Optional attention sink logits (1D, 2D, or 4D).
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to apply causal masking.
        sliding_window: Optional sliding window size or ``(left, right)`` pair.
        logits_soft_cap: Optional tanh logit soft cap.
        query_chunk_size: Query tile size (default: 128).
        key_chunk_size: Key/value tile size (default: 512).
        softmax_dtype: Online-softmax accumulation dtype (default: ``jnp.float32``).
        out_dtype: Output dtype (defaults to ``query.dtype``).
        precision: Optional JAX matmul precision.

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
    """
    return alibi_blockwise_attention_xla(
        query=query,
        key=key,
        value=value,
        alibi_slopes=alibi_slopes,
        alibi_bias=alibi_bias,
        attention_mask=attention_mask,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        logits_soft_cap=logits_soft_cap,
        query_chunk_size=query_chunk_size,
        key_chunk_size=key_chunk_size,
        softmax_dtype=softmax_dtype,
        out_dtype=out_dtype,
        precision=precision,
    )
