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

"""TileLang GPU registry entry for single-pass Flash-DSA gather attention."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float, Int

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.dsa_gather_attention._layout import validate
from ._impl import dsa_gather_attention_tilelang


@kernel_registry.register("dsa_gather_attention", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def dsa_gather_attention(
    query: Float[Array, "batch seq num_heads head_dim"],
    latent: Float[Array, "batch kv_seq head_dim"],
    indices: Int[Array, "batch seq num_selected"],
    positions: Int[Array, "batch seq"] | None = None,
    *,
    kpool: int,
    softmax_scale: float | None = None,
    include_tail: bool = True,
    block_q: int = 16,
    pools_per_step: int | None = None,
    num_buffers: int | None = None,
    num_cores: int | None = None,
    fused_backward: bool | None = None,
    interpret: bool | None = None,
) -> Float[Array, "batch seq num_heads head_dim"]:
    """Differentiable single-pass Tensor-Core Flash-DSA gather attention on GPU via TileLang.

    Args:
        query: ``[B, N, H, D]`` queries (absorbed-MLA queries for GLM-5 / DeepSeek-style DSA).
        latent: ``[B, S, D]`` shared ``K == V`` latent.
        indices: ``[B, N, K]`` int selected pool ids (``-1`` = none).
        positions: ``[B, N]`` absolute query positions into ``latent`` (negative = invalid);
            ``None`` = ``0 .. N - 1``.
        kpool: Keys per pool.
        softmax_scale: Logit scale; ``None`` = ``D ** -0.5``.
        include_tail: Open each query's own incomplete pool ``kpool * (pos // kpool) .. pos``.
        block_q: Pallas query-block hint (unused on TileLang GPU).
        pools_per_step: Pallas DMA hint (unused on TileLang GPU).
        num_buffers: Pallas DMA ring hint (unused on TileLang GPU).
        num_cores: Pallas TensorCore split hint (unused on TileLang GPU).
        fused_backward: Accepted for API compatibility (TileLang always uses fused sparse backward).
        interpret: Pallas interpret mode; ``True`` is unsupported on TileLang.

    Returns:
        ``[B, N, H, D]`` in ``latent``'s dtype.
    """
    validate(query.shape, latent.shape, indices.shape, None if positions is None else positions.shape, int(kpool))
    _ = (block_q, pools_per_step, num_buffers, num_cores, fused_backward)
    if interpret:
        raise NotImplementedError("interpret=True is not supported by TileLang gather DSA")
    if query.dtype != latent.dtype or latent.dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
        raise NotImplementedError("Unsupported gather DSA dtypes: use matching bf16/fp16/fp32 inputs or platform='xla'")
    return dsa_gather_attention_tilelang(
        query,
        latent,
        indices,
        positions,
        kpool=int(kpool),
        softmax_scale=softmax_scale,
        include_tail=bool(include_tail),
    )


__all__ = ("dsa_gather_attention",)
