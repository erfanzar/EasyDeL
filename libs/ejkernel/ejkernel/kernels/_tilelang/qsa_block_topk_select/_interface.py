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

"""TileLang GPU registry entry for differentiable QSA block top-k selection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ._impl import qsa_block_topk_select_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


@kernel_registry.register("qsa_block_topk_select", Platform.TILELANG, Backend.GPU, priority=200)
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
    """Differentiable TileLang GPU QSA block top-k selection.

    Single-launch streaming fused Tensor-Core ReLU-sum block scorer + SMEM
    4-bit radix-select merge with zero ``O(Q * P)`` HBM scratch buffers and
    exact FP32 sparse backward over the ``k_pick`` selected blocks.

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
        precision: Accepted for API parity and forwarded on XLA fallback.
        q_chunk_size: Accepted for API parity and forwarded on XLA fallback.

    Returns:
        Tuple ``(picked_idx, selected_scores)`` of shapes ``[batch, q_len, k_pick]``
        with dtypes ``(int32, float32)``.
    """
    b, q_len, num_heads, head_dim = (int(x) for x in q_roped.shape)
    num_blocks = int(block_keys.shape[1])
    k_int = int(k_pick)
    if k_int < 0:
        raise ValueError(f"k_pick must be non-negative, got {k_int}.")

    if (
        not has_tilelang_ffi_support()
        or b == 0
        or q_len == 0
        or num_blocks == 0
        or k_int == 0
        or k_int > 1024
        or num_heads <= 0
        or num_heads > 32
        or head_dim <= 0
        or head_dim > 256
        or q_roped.dtype not in _SUPPORTED_DTYPES
        or block_keys.dtype not in _SUPPORTED_DTYPES
    ):
        reference = kernel_registry.get("qsa_block_topk_select", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            q_roped,
            block_keys,
            complete,
            block_end,
            q_idx,
            q_valid,
            block_seg,
            q_seg,
            k_pick=k_int,
            sm_scale=sm_scale,
            precision=precision,
            q_chunk_size=int(q_chunk_size),
        )

    _ = (precision, q_chunk_size)
    return qsa_block_topk_select_tilelang(
        q_roped,
        block_keys,
        complete,
        block_end,
        q_idx,
        q_valid,
        block_seg,
        q_seg,
        k_pick=k_int,
        sm_scale=sm_scale,
    )


__all__ = ("qsa_block_topk_select",)
