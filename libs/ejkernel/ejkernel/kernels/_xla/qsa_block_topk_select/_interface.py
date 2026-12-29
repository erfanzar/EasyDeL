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

"""Registry entry for XLA differentiable QSA block top-k selection."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import qsa_block_topk_select_xla


@kernel_registry.register("qsa_block_topk_select", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def qsa_block_topk_select(
    q_roped: Float[Array, "batch q_len num_heads head_dim"],
    block_keys: Float[Array, "batch num_blocks head_dim"],
    complete: Bool[Array, "batch num_blocks"],
    block_end: Int[Array, "batch num_blocks"],
    q_idx: Int[Array, "batch q_len"],
    q_valid: Bool[Array, "batch q_len"],
    block_seg: Int[Array, "batch num_blocks"] | None = None,
    q_seg: Int[Array, "batch q_len"] | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
) -> tuple[Int[Array, "batch q_len k_pick"], Float[Array, "batch q_len k_pick"]]:
    """Differentiable QSA block top-k selection (XLA reference/fallback).

    Args:
        q_roped: Roped indexer queries ``[batch, q_len, num_heads, head_dim]``.
        block_keys: Normed, roped pooled block keys ``[batch, num_blocks, head_dim]``.
        complete: Boolean mask of complete blocks ``[batch, num_blocks]``.
        block_end: Inclusive end token position of each block ``[batch, num_blocks]``.
        q_idx: Physical KV-aligned query position ``[batch, q_len]``.
        q_valid: Live query flag ``[batch, q_len]``.
        block_seg: Optional packed segment ID per block ``[batch, num_blocks]``.
        q_seg: Optional packed segment ID per query ``[batch, q_len]``.
        k_pick: Number of blocks selected per query (static).
        sm_scale: Score scale; defaults to ``head_dim ** -0.5``.
        precision: Optional JAX matmul precision hint.
        q_chunk_size: Query chunk size for XLA scan.

    Returns:
        Tuple ``(picked_idx, selected_scores)`` of shapes ``[batch, q_len, k_pick]``
        with dtypes ``(int32, float32)``.
    """
    return qsa_block_topk_select_xla(
        q_roped,
        block_keys,
        complete,
        block_end,
        q_idx,
        q_valid,
        block_seg,
        q_seg,
        k_pick=int(k_pick),
        sm_scale=sm_scale,
        precision=precision,
        q_chunk_size=int(q_chunk_size),
    )


__all__ = ("qsa_block_topk_select",)
