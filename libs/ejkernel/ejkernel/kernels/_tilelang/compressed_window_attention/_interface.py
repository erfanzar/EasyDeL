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

"""Compressed-window full-sequence attention interface (TileLang GPU)."""

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Float

from ejkernel.ops import FwdParams

from ..._registry import Backend, Platform, kernel_registry
from ..._xla.compressed_window_attention._interface import (
    compressed_window_attention as compressed_window_attention_xla_iface,
)
from ._impl import compressed_window_attention_tilelang


@kernel_registry.register("compressed_window_attention", Platform.TILELANG, Backend.GPU)
@jaxtyping.jaxtyped(typechecker=beartype)
def compressed_window_attention(
    query: Float[Array, "batch num_heads q_len head_dim"],
    kv: Float[Array, "batch kv_len head_dim"],
    bias: Float[Array, "batch q_len bias_len"],
    softmax_aux: Float[Array, "num_heads"] | None = None,
    softmax_scale: float | None = None,
    fwd_params: FwdParams | None = None,
    window: int = 0,
    token_kv_len: int = 0,
    token_valid: Array | None = None,
    entry_topk: Array | None = None,
    backward: str = "flash",
    causal: bool = False,
    vmem_capacity_bytes: int | None = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Shared-KV sink-augmented full-sequence attention implemented natively in TileLang (GPU).

    Registered under ``"compressed_window_attention"`` for ``Platform.TILELANG`` /
    ``Backend.GPU``. Matches the signature and numerical/gradient contract of the
    XLA reference (:mod:`ejkernel.kernels._xla.compressed_window_attention`) for
    dense bias, implicit sliding-window token masks (``token_valid``), and sparse
    top-k entry selection (``entry_topk``), with reverse-mode differentiation via
    ``jax.custom_vjp``.

    Args:
        query: Rotated queries ``[batch, num_heads, q_len, head_dim]``.
        kv: Shared key/value axis ``[batch, kv_len, head_dim]`` (``K == V``).
        bias: Additive bias ``[batch, q_len, kv_len]`` (head-broadcast), or
            compressed-entry columns when ``token_valid`` is given.
        softmax_aux: Optional per-head sink logits ``[num_heads]``.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        fwd_params: Optional tiling hints (``q_blocksize`` / ``kv_blocksize`` /
            ``num_warps`` / ``num_stages``).
        window: Sliding-window size for band-skip (``0`` scans the whole KV).
        token_kv_len: Length of the sliding-window token region (entries follow).
        token_valid: Optional per-key token validity ``[batch, token_kv_len]``;
            builds the token-region window / causal / padding mask in-kernel.
        entry_topk: Optional selected entry ids ``[batch, q_len, k]`` (``-1``
            padded; repeats count once) replacing the entry columns of ``bias``.
        backward: ``"flash"`` (native TileLang reverse-mode backward) or
            ``"reference"`` (unsupported on TileLang; raises ``EjkernelRuntimeError``).
        causal: Promise that ``bias`` closes every key past the diagonal; token
            tiles above it are skipped when sinks are active.
        vmem_capacity_bytes: TPU-only VMEM hint; accepted for interface parity.

    Returns:
        Attention output ``[batch, num_heads, q_len, head_dim]`` in ``kv``'s dtype.
    """
    # TileLang `T.gemm` on float32 lowers to TF32 Tensor Cores (10-bit mantissa, ~2e-3 error),
    # which cannot satisfy IEEE-754 float32 parity (<1e-4) expected by fp32 unit/reference callers.
    # Route float32 cleanly to the Precision.HIGHEST XLA implementation while keeping bf16/fp16 on TileLang.
    if backward != "reference" and jnp.dtype(kv.dtype) == jnp.dtype(jnp.float32):
        return compressed_window_attention_xla_iface(
            query=query,
            kv=kv,
            bias=bias,
            softmax_aux=softmax_aux,
            softmax_scale=softmax_scale,
            fwd_params=fwd_params,
            window=window,
            token_kv_len=token_kv_len,
            token_valid=token_valid,
            entry_topk=entry_topk,
            backward=backward,
            causal=causal,
            vmem_capacity_bytes=vmem_capacity_bytes,
        )
    return compressed_window_attention_tilelang(
        query=query,
        kv=kv,
        bias=bias,
        softmax_aux=softmax_aux,
        softmax_scale=softmax_scale,
        fwd_params=fwd_params,
        window=window,
        token_kv_len=token_kv_len,
        token_valid=token_valid,
        entry_topk=entry_topk,
        backward=backward,
        causal=causal,
        vmem_capacity_bytes=vmem_capacity_bytes,
    )


__all__ = ["compressed_window_attention"]
