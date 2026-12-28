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

"""Compressed-window block-extend attention interface (XLA reference)."""

from __future__ import annotations

import jax
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import FwdParams

from ..._registry import Backend, Platform, kernel_registry
from ._xla_impl_fwd import compressed_window_extend_xla


@kernel_registry.register("compressed_window_extend", Platform.XLA, Backend.ANY, priority=0)
@jaxtyping.jaxtyped(typechecker=beartype)
def compressed_window_extend(
    query: Float[Array, "batch num_heads q_len head_dim"],
    token_keys: Float[Array, "batch token_kv_len head_dim"],
    token_bias: Float[Array, "batch q_len token_kv_len"],
    softmax_aux: Float[Array, "num_heads"] | None = None,
    entries: Float[Array, "batch max_entries head_dim"] | None = None,
    top_k: Int[Array, "batch q_len k_sel"] | None = None,
    valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
    softmax_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    fwd_params: FwdParams | None = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Shared-KV sink-augmented block-extend attention with optional top-k entry gather (XLA).

    Registered under ``"compressed_window_extend"`` for ``Platform.XLA`` /
    ``Backend.ANY`` (``priority=0``). This is the numerical reference for
    DeepSeek-V4 / DeepSeek-V4.1 packed multi-request prefill block extend.

    Args:
        query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
        token_keys: Shared token K/V keys ``[batch, token_kv_len, head_dim]``
            (pre-block ring + block keys, plus optional HCA entries).
        token_bias: Additive fp32 bias ``[batch, q_len, token_kv_len]``
            (head-broadcast).
        softmax_aux: Optional per-head sink logits ``[num_heads]``.
        entries: Optional compressed-entry pool ``[batch, max_entries, head_dim]``.
        top_k: Optional per-query selected entry indices
            ``[batch, q_len, k_sel]`` (int32, ``-1`` = invalid).
        valid: Optional query validity mask ``[batch, q_len]``; invalid cells
            output exact zeros.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        precision: Optional JAX matmul precision; defaults to ``Precision.HIGHEST``.
        fwd_params: Unused tiling hint (interface parity with GPU backends).

    Returns:
        Attention output ``[batch, num_heads, q_len, head_dim]`` in
        ``token_keys``' dtype.
    """
    _ = fwd_params
    return compressed_window_extend_xla(
        query=query,
        token_keys=token_keys,
        token_bias=token_bias,
        softmax_aux=softmax_aux,
        entries=entries,
        top_k=top_k,
        valid=valid,
        softmax_scale=softmax_scale,
        precision=precision,
    )


__all__ = ("compressed_window_extend",)
