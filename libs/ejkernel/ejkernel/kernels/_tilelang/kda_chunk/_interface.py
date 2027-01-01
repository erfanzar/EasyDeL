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

"""TileLang GPU registry entry for chunked per-channel-decay KDA (``kda_chunk``)."""

from __future__ import annotations

from jaxtyping import Array, Float, Int

from ejkernel.kernels._xla.kda_chunk._xla_impl import validate_options

from ..._registry import Backend, Platform, kernel_registry
from ._impl import kda_chunk_tilelang


@kernel_registry.register("kda_chunk", Platform.TILELANG, Backend.GPU, priority=200)
def kda_chunk(
    query: Float[Array, "batch num_heads seq_len head_dim"],
    key: Float[Array, "batch num_heads seq_len head_dim"],
    value: Float[Array, "batch num_heads seq_len v_dim"],
    beta: Float[Array, "batch num_heads seq_len"],
    decay: Float[Array, "batch num_heads seq_len head_dim"],
    initial_state: Float[Array, "batch num_heads head_dim v_dim"] | None = None,
    segment_ids: Int[Array, "batch seq_len"] | None = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    continue_initial_state: bool = False,
    return_chunk_states: bool = False,
    precision: str = "highest",
    block_h: int = 1,
    backward: str = "pallas",
    bwd_reduce: str = "vpu",
    decay_lower_bound: float | None = None,
    pairwise: str = "auto",
) -> tuple[Array, ...]:
    """Run chunked KDA on Blackwell SM100 GPUs via TileLang, falling back to XLA otherwise.

    Args:
        query: Queries ``[B, H, L, K]``.
        key: Keys ``[B, H, L, K]``.
        value: Values ``[B, H, L, V]``.
        beta: Delta-rule gates ``[B, H, L]``.
        decay: Per-token per-channel log-decay ``[B, H, L, K]`` (``<= 0``).
        initial_state: Optional state ``[B, H, K, V]``.
        segment_ids: Optional packed-row ids ``[B, L]`` (negative = padding).
        chunk_size: Chunk length.
        use_qk_l2norm: L2-normalise queries and keys first.
        continue_initial_state: Cached-continuation segment semantics.
        return_chunk_states: Also return per-chunk states ``[B, C, H, K, V]``.
        precision: ``"default"`` (SM100 bf16 path) or ``"highest"`` (XLA fallback).
        block_h: Pallas TPU knob; validated to be positive.
        backward: Pallas backward selector; validated.
        bwd_reduce: Pallas backward reduction selector; validated.
        decay_lower_bound: Optional log-decay lower bound; validated.
        pairwise: ``"auto"`` or ``"dense"``; validated.

    Returns:
        ``(out [B, H, L, V] fp32, final_state [B, H, K, V] fp32)`` (+ ``chunk_states``).
    """
    validate_options(chunk_size, precision, backward, bwd_reduce, pairwise, decay_lower_bound)
    if int(block_h) <= 0:
        raise ValueError(f"block_h must be positive, got {block_h}")
    return kda_chunk_tilelang(
        query,
        key,
        value,
        beta,
        decay,
        initial_state,
        segment_ids,
        chunk_size=int(chunk_size),
        use_qk_l2norm=use_qk_l2norm,
        continue_initial_state=continue_initial_state,
        return_chunk_states=return_chunk_states,
        precision=precision,
        block_h=int(block_h),
        backward=backward,
        bwd_reduce=bwd_reduce,
        decay_lower_bound=decay_lower_bound,
        pairwise=pairwise,
    )


__all__ = ("kda_chunk",)
