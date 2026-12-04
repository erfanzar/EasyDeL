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

"""Relative-Position-Bias + Per-Token-Sink Attention interface (Pallas TPU)."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import BwdParams, FwdParams

from ...._registry import Backend, Platform, kernel_registry
from ._pallas_impl_fwd import relative_bias_attention_tpu


@kernel_registry.register("relative_bias_attention", Platform.PALLAS, Backend.TPU, priority=10)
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
    """Tiled Relative-Position-Bias + Per-Token-Sink Attention on TPU Pallas.

    Registered under ``"relative_bias_attention"`` for ``Platform.PALLAS`` /
    ``Backend.TPU`` (priority 10). Combines a linear-time ``O(L * W_near)``
    TPU Pallas near-window relative-bias + sink kernel with TPU SplashAttention
    for the zero-bias far causal region, merged under one exact fp32 LSE and
    ``@jax.custom_vjp`` backward pass. Supports 128-aligned ``q_offset`` left
    halos (``kv_len == q_offset + q_len``) natively for sliding-window sequence
    parallelism without padding queries. Automatically delegates shapes outside
    TPU Pallas constraints (e.g. cached decode or explicit masks/positions) to
    the tiled XLA fallback.
    """
    return relative_bias_attention_tpu(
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
        fwd_params=fwd_params,
        bwd_params=bwd_params,
        q_chunk_size=q_chunk_size,
        kv_chunk_size=kv_chunk_size,
        q_offset=q_offset,
    )
