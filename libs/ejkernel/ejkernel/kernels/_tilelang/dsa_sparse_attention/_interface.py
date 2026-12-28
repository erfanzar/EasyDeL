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

"""TileLang GPU registry entry for differentiable pool-bitmap block-sparse DSA attention."""

from __future__ import annotations

import jax.numpy as jnp
import jaxtyping
from beartype import beartype
from jaxtyping import Array, Bool, Float, Int, Integer

from ....callib._tilelang_ffi import has_tilelang_ffi_support
from ..._registry import Backend, Platform, kernel_registry
from ..._xla.dsa_sparse_attention._tables import TAIL_ROWS, WORD, validate_blocks, validate_options
from ._impl import dsa_sparse_attention_tilelang

_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32)


@kernel_registry.register("dsa_sparse_attention", Platform.TILELANG, Backend.GPU, priority=200)
@jaxtyping.jaxtyped(typechecker=beartype)
def dsa_sparse_attention(
    query: Float[Array, "batch num_heads seq head_dim"],
    latent: Float[Array, "batch seq head_dim"],
    pool_mask: Bool[Array, "batch seq num_pools"] | Integer[Array, "batch seq num_words"],
    tails: Int[Array, "batch seq num_tails"] | None = None,
    ste_pool: Float[Array, "batch seq num_pools"] | None = None,
    *,
    kpool: int,
    softmax_scale: float | None = None,
    mode: str = "sparse",
    block_q: int = 256,
    block_kv: int = 512,
    backward: str = "fused",
    fwd_nt: bool = False,
    fwd_lean: bool = False,
    bwd_lean: bool = False,
    pool_sum: str = "reshape",
    stale_tau: float | None = None,
    fused_groups: int | None = None,
    interpret: bool | None = None,
) -> Float[Array, "batch num_heads seq head_dim"]:
    """Differentiable pool-bitmap block-sparse DSA attention on GPU via TileLang.

    Skips every inactive ``(q_block, kv_block)`` pair on-device using compact
    active-block tables (zero ``O(S^2)`` tensors), supports both bool and packed
    int32/uint32 ``pool_mask``, up to 8 always-selected ``tails`` with set
    semantics, ``"sparse"`` / ``"dense"`` / ``"budget:B"`` modes, and full
    ``custom_vjp`` gradients for ``(query, latent, ste_pool)``.

    Args:
        query: ``[B, H, S, D]`` queries.
        latent: ``[B, S, D]`` shared ``K == V`` latent.
        pool_mask: ``[B, S, P]`` bool selected pools or ``[B, S, W]`` int32/uint32 packed words.
        tails: ``[B, S, T]`` int32 tail keys (``-1`` = none, ``T <= 8``) or ``None``.
        ste_pool: ``[B, S, P]`` pooled straight-through term (value 0) or ``None``.
        kpool: Keys per pool.
        softmax_scale: Logit scale; ``None`` = ``D ** -0.5``.
        mode: ``"sparse"``, ``"dense"``, or ``"budget:B"``.
        block_q: Logical query block (multiple of 128; used by ``budget:B``).
        block_kv: Logical key block (multiple of 128 and ``32 * kpool``; used by ``budget:B``).
        backward: Validated for API parity (TileLang uses fused sparse backward).
        fwd_nt: Accepted for API parity (Pallas-only hint).
        fwd_lean: Accepted for API parity (Pallas-only hint).
        bwd_lean: Accepted for API parity (Pallas-only hint).
        pool_sum: Validated for API parity (Pallas-only hint).
        stale_tau: Validated for API parity (Pallas-only hint).
        fused_groups: Validated for API parity (Pallas-only hint).
        interpret: Pallas interpret mode; ``True`` is unsupported on TileLang.

    Returns:
        ``[B, H, S, D]`` in ``latent``'s dtype.
    """
    mode = validate_options(
        mode=mode,
        backward=backward,
        pool_sum=pool_sum,
        stale_tau=stale_tau,
        fused_groups=fused_groups,
    )
    kpool_i = int(kpool)
    bq_i = int(block_q)
    bkv_i = int(block_kv)
    validate_blocks(bq_i, bkv_i, kpool_i)
    _ = (fwd_nt, fwd_lean, bwd_lean)
    if interpret:
        raise NotImplementedError("interpret=True is not supported by TileLang dsa_sparse_attention.")

    if pool_mask.dtype not in (jnp.bool_, jnp.int32, jnp.uint32):
        raise ValueError(
            "dsa_sparse_attention: the pool selection must be a bool [B, S, P] mask or "
            f"int32 [B, S, W] packed words, got dtype {pool_mask.dtype}"
        )
    if tails is not None and int(tails.shape[-1]) > TAIL_ROWS:
        raise ValueError(f"dsa_sparse_attention: at most {TAIL_ROWS} tail keys per query, got {tails.shape[-1]}")

    seq_len = int(latent.shape[1])
    n_kb = -(-seq_len // bkv_i) if seq_len > 0 else 0
    pools_per_kb = bkv_i // kpool_i
    words_per_kb = pools_per_kb // WORD
    if pool_mask.dtype == jnp.bool_ and int(pool_mask.shape[-1]) > n_kb * pools_per_kb:
        raise ValueError(
            f"dsa_sparse_attention: {pool_mask.shape[-1]} pools exceed the {n_kb * pools_per_kb} the keys can hold"
        )
    if pool_mask.dtype != jnp.bool_ and int(pool_mask.shape[-1]) > n_kb * words_per_kb:
        raise ValueError(
            f"dsa_sparse_attention: {pool_mask.shape[-1]} pool words exceed the {n_kb * words_per_kb} the keys can hold"
        )

    head_dim = int(query.shape[-1])
    if (
        not has_tilelang_ffi_support()
        or query.dtype not in _SUPPORTED_DTYPES
        or latent.dtype not in _SUPPORTED_DTYPES
        or query.dtype != latent.dtype
        or head_dim > 768
        or int(query.shape[2]) != seq_len
    ):
        reference = kernel_registry.get("dsa_sparse_attention", platform=Platform.XLA, backend=Backend.ANY)
        return reference(
            query,
            latent,
            pool_mask,
            tails,
            ste_pool,
            kpool=kpool_i,
            softmax_scale=softmax_scale,
            mode=mode,
            block_q=bq_i,
            block_kv=bkv_i,
            backward=backward,
            fwd_nt=fwd_nt,
            fwd_lean=fwd_lean,
            bwd_lean=bwd_lean,
            pool_sum=pool_sum,
            stale_tau=stale_tau,
            fused_groups=fused_groups,
            interpret=interpret,
        )

    return dsa_sparse_attention_tilelang(
        query,
        latent,
        pool_mask,
        tails,
        ste_pool,
        kpool=kpool_i,
        softmax_scale=softmax_scale,
        mode=mode,
        block_q=bq_i,
        block_kv=bkv_i,
    )


__all__ = ("dsa_sparse_attention",)
