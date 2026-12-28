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

"""Compressed-window block-extend attention interface (TileLang GPU)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int

from ejkernel.ops import FwdParams

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ._impl import compressed_window_extend_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


@kernel_registry.register("compressed_window_extend", Platform.TILELANG, Backend.GPU, priority=200)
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
    """Zero-gather, slot-skipping Tensor-Core compressed-window block-extend attention (TileLang GPU).

    Registered under ``"compressed_window_extend"`` for ``Platform.TILELANG`` /
    ``Backend.GPU`` (``priority=200``). Streams ``token_keys`` and optional
    top-k selected ``entries`` directly into SMEM without materializing a
    ``[S, blk, K_sel, D]`` HBM gather tensor, skips inactive ``valid == False``
    slots/queries immediately, skips all-masked token-key tiles when sinks are
    present, and compiles once across dynamic ``(S, blk, L_tok, E_max, K_sel)``
    buckets via ``tilelang_dynamic``.

    Unsupported shapes or dtypes delegate cleanly to the ``Platform.XLA``
    reference.

    Args:
        query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
        token_keys: Shared token K/V keys ``[batch, token_kv_len, head_dim]``.
        token_bias: Additive fp32 bias ``[batch, q_len, token_kv_len]``.
        softmax_aux: Optional per-head sink logits ``[num_heads]``.
        entries: Optional compressed-entry pool ``[batch, max_entries, head_dim]``.
        top_k: Optional per-query selected entry indices
            ``[batch, q_len, k_sel]`` (int32, ``-1`` = invalid).
        valid: Optional query validity mask ``[batch, q_len]``; invalid cells
            output exact zeros.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        precision: Accepted for API parity and forwarded on XLA fallback.
        fwd_params: Optional tiling hints (``q_blocksize`` -> ``BH``,
            ``kv_blocksize`` -> ``BN``, ``num_warps`` -> CTA warps).

    Returns:
        Attention output ``[batch, num_heads, q_len, head_dim]`` in
        ``token_keys``' dtype.
    """
    if (entries is None) != (top_k is None):
        raise ValueError("compressed_window_extend requires `entries` and `top_k` together (or both None).")

    batch, num_heads, q_len, head_dim = (int(x) for x in query.shape)
    l_tok = int(token_keys.shape[1])
    out_dtype = token_keys.dtype
    max_head_dim = 768 if jnp.dtype(out_dtype) != jnp.dtype(jnp.float32) else 4096
    supported = (
        has_tilelang_ffi_support()
        and 0 < batch <= 65535
        and 0 < num_heads <= 1024
        and q_len > 0
        and l_tok > 0
        and 0 < head_dim <= max_head_dim
        and query.dtype in _SUPPORTED_DTYPES
        and out_dtype in _SUPPORTED_DTYPES
        and (entries is None or entries.dtype in _SUPPORTED_DTYPES)
    )
    if not supported:
        reference = kernel_registry.get("compressed_window_extend", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            query=query,
            token_keys=token_keys,
            token_bias=token_bias,
            softmax_aux=softmax_aux,
            entries=entries,
            top_k=top_k,
            valid=valid,
            softmax_scale=softmax_scale,
            precision=precision,
            fwd_params=fwd_params,
        )

    _ = precision
    return compressed_window_extend_tilelang(
        query=query,
        token_keys=token_keys,
        token_bias=token_bias,
        softmax_aux=softmax_aux,
        entries=entries,
        top_k=top_k,
        valid=valid,
        softmax_scale=softmax_scale,
        fwd_params=fwd_params,
    )


__all__ = ("compressed_window_extend",)
