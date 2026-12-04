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

"""Relative-Position-Bias + Per-Token-Sink Attention interface (XLA fallback)."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import BwdParams, FwdParams

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import relative_bias_attention_xla


@kernel_registry.register("relative_bias_attention", Platform.XLA, Backend.ANY)
@jaxtyping.jaxtyped(typechecker=beartype)
def relative_bias_attention(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: (
        Float[Array, "sb sq sh ns"] | Float[Array, "sb sq sh"] | Float[Array, "sh ns"] | Float[Array, "ns"] | None
    ) = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    attention_mask: (Bool[Array, "mb mh mq mk"] | Bool[Array, "mb mq mk"] | Bool[Array, "mb mk"] | None) = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
    precision: jax.lax.PrecisionLike = None,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
    q_chunk_size: int = 512,
    kv_chunk_size: int = 512,
    q_offset: int = 0,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention (XLA fallback & reference).

    Registered under ``"relative_bias_attention"`` for ``Platform.XLA`` /
    ``Backend.ANY`` (priority 0). Uses bounded-memory ``lax.scan`` tiling with
    an exact ``@jax.custom_vjp`` backward pass so ``131K`` sequences never
    materialize ``[B, H, Q, K]`` score/bias tensors.

    Args:
        query: Query tensor ``[batch, q_len, num_q_heads, head_dim]``.
        key: Key tensor ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Value tensor ``[batch, kv_len, num_kv_heads, vhead_dim]``.
        rel_states: Optional low-rank query relative states ``[batch, q_len, num_q_heads, d_rel]``.
        rel_proj: Optional relative distance projection ``[d_rel, rel_extent]``.
        softmax_aux: Optional 1-D, 2-D, 3-D, or 4-D attention sink logits.
        q_segment_ids: Optional query segment IDs ``[batch, q_len]`` (negative = padding).
        kv_segment_ids: Optional KV segment IDs ``[batch, kv_len]`` (negative = padding).
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional KV positions ``[batch, kv_len]``.
        attention_mask: Optional explicit boolean mask ``[batch, 1|Hq, q_len, kv_len]``.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Apply causal masking ``kv_pos <= q_pos``. Defaults to ``True``.
        sliding_window: Optional HF window size ``W`` or ``(left, right)`` inclusive bounds.
        precision: Optional JAX matmul precision hint.
        fwd_params: Accepted for interface parity with Pallas; unused by XLA.
        bwd_params: Accepted for interface parity with Pallas; unused by XLA.
        q_chunk_size: Query block size for bounded-memory tiled XLA execution.
        kv_chunk_size: KV block size for bounded-memory tiled XLA execution.
        q_offset: Non-negative position offset added to implicit query positions
            when ``q_positions`` is ``None`` (e.g. left-halo length in sliding-window
            sequence parallelism so query ``i`` aligns with key ``q_offset + i``).

    Returns:
        Attention output ``[batch, q_len, num_q_heads, vhead_dim]``.
    """
    del fwd_params, bwd_params
    return relative_bias_attention_xla(
        query=query,
        key=key,
        value=value,
        rel_states=rel_states,
        rel_proj=rel_proj,
        softmax_aux=softmax_aux,
        q_segment_ids=q_segment_ids,
        kv_segment_ids=kv_segment_ids,
        q_positions=q_positions,
        kv_positions=kv_positions,
        attention_mask=attention_mask,
        softmax_scale=softmax_scale,
        causal=causal,
        sliding_window=sliding_window,
        precision=precision,
        q_chunk_size=q_chunk_size,
        kv_chunk_size=kv_chunk_size,
        q_offset=q_offset,
    )
