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

"""XLA registry entry (priority 0 fallback) for packed/STE compressed-window attention."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import attach_selected_entry_ste_xla, packed_compressed_window_attention_xla

attach_selected_entry_ste = attach_selected_entry_ste_xla


@kernel_registry.register("packed_compressed_window_attention", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def packed_compressed_window_attention(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    softmax_aux: Float[Array, "num_heads"],
    token_valid: Array,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    entry_topk: Int[Array, "batch q_len k"] | None = None,
    entry_bias: Float[Array, "..."] | None = None,
    selected_scores: Float[Array, "batch q_len k"] | None = None,
    *,
    softmax_scale: float | None = None,
    window: int = 128,
    block_q: int = 64,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Packed/STE compressed-window attention (XLA reference and mandatory fallback).

    Args:
        query: Rotated queries ``[B, H, S, D]``.
        kv: Shared token + compressed-entry KV axis ``[B, S + T, D]``.
        softmax_aux: Per-head attention sink logits ``[H]``.
        token_valid: Per-key token validity ``[B, S]``.
        q_segment_ids: Optional packed-document segment ids ``[B, S]``.
        entry_topk: Optional top-k selected compressed-entry indices ``[B, S, k]``.
        entry_bias: Optional dense compressed-entry bias ``[B, S, T]`` or ``[B, 1, S, T]``.
        selected_scores: Optional differentiable indexer scores ``[B, S, k]``
            attached via straight-through estimation.
        softmax_scale: Logit scale; defaults to ``D ** -0.5``.
        window: Sliding-window token span (default: 128).
        block_q: Query tile size (default: 64).
        precision: Optional JAX matmul precision.

    Returns:
        Attention output ``[B, H, S, D]`` in ``query.dtype``.
    """
    return packed_compressed_window_attention_xla(
        query=query,
        kv=kv,
        softmax_aux=softmax_aux,
        token_valid=token_valid,
        q_segment_ids=q_segment_ids,
        entry_topk=entry_topk,
        entry_bias=entry_bias,
        selected_scores=selected_scores,
        softmax_scale=softmax_scale,
        window=window,
        block_q=block_q,
        precision=precision,
    )
