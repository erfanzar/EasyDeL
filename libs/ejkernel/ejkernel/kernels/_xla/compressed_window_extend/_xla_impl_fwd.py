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

"""XLA reference for compressed-window block-extend attention (DeepSeek-V4 / V4.1).

Computes sink-augmented shared-KV (``K == V``) attention for a block of
``q_len`` queries per cache slot over:

1. Shared token keys ``token_keys [S, L_tok, D]`` with per-query additive bias
   ``token_bias [S, q_len, L_tok]`` (e.g. pre-block sliding-window ring +
   current block keys, plus optional HCA compressed entries).
2. Optional per-query top-k selected compressed entries indexed from
   ``entries [S, E_max, D]`` via ``top_k [S, q_len, K_sel]`` (``-1`` = invalid).
3. Optional per-head learnable sink logits ``softmax_aux [H]`` entering only
   the softmax denominator.
4. Optional per-query validity mask ``valid [S, q_len]`` zeroing outputs at
   padded/inactive query positions.

This is the portable correctness reference every accelerator backend must match.
"""

from __future__ import annotations

import jax
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int


def compressed_window_extend_xla(
    query: Float[Array, "batch num_heads q_len head_dim"],
    token_keys: Float[Array, "batch token_kv_len head_dim"],
    token_bias: Float[Array, "batch q_len token_kv_len"],
    softmax_aux: Float[Array, "num_heads"] | None = None,
    entries: Float[Array, "batch max_entries head_dim"] | None = None,
    top_k: Int[Array, "batch q_len k_sel"] | None = None,
    valid: Bool[Array, "batch q_len"] | Int[Array, "batch q_len"] | None = None,
    softmax_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
) -> Float[Array, "batch num_heads q_len head_dim"]:
    """Sink-augmented shared-KV block-extend attention (XLA reference).

    Args:
        query: Rotated queries ``[S, H, blk, D]``.
        token_keys: Shared token K/V keys ``[S, L_tok, D]`` (``K == V``).
        token_bias: Additive fp32 bias ``[S, blk, L_tok]`` (head-broadcast).
        softmax_aux: Optional per-head sink logits ``[H]``.
        entries: Optional compressed-entry pool ``[S, E_max, D]``.
        top_k: Optional per-query selected entry offsets ``[S, blk, K_sel]``
            (int32, ``-1`` = invalid). Required iff ``entries`` is provided.
        valid: Optional query validity mask ``[S, blk]``; invalid cells emit
            exact zeros.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        precision: Matmul precision; defaults to ``jax.lax.Precision.HIGHEST``.

    Returns:
        Attention output ``[S, H, blk, D]`` in ``token_keys``' dtype.
    """
    if (entries is None) != (top_k is None):
        raise ValueError("compressed_window_extend requires `entries` and `top_k` together (or both None).")

    batch, heads, block, head_dim = query.shape
    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)
    eff_precision = jax.lax.Precision.HIGHEST if precision is None else precision

    if jnp.dtype(token_keys.dtype).itemsize < 2 or not jnp.issubdtype(token_keys.dtype, jnp.floating):
        token_keys = token_keys.astype(query.dtype)
    out_dtype = token_keys.dtype
    q_in = query.astype(out_dtype) if query.dtype != out_dtype else query

    if min(batch, heads, block, head_dim) == 0:
        return jnp.zeros((batch, heads, block, head_dim), dtype=out_dtype)

    n_tok = token_keys.shape[1]
    parts: list[Array] = []
    if n_tok > 0:
        tok_bias_f32 = token_bias.astype(jnp.float32)
        if softmax_aux is not None:
            tok_key_live = jnp.any(tok_bias_f32 > -1.0e37, axis=1)
            tok_keys_eff = jnp.where(tok_key_live[..., None], token_keys, jnp.zeros((), dtype=out_dtype))
        else:
            tok_keys_eff = token_keys
        tok_logits = jnp.einsum("shqd,skd->shqk", q_in, tok_keys_eff, precision=eff_precision).astype(jnp.float32)
        tok_logits = jax.lax.optimization_barrier(tok_logits)
        if softmax_aux is not None:
            tok_scores = jnp.where(
                tok_bias_f32[:, None, :, :] > -1.0e37,
                tok_logits * scale + tok_bias_f32[:, None, :, :],
                -jnp.inf,
            )
        else:
            tok_scores = tok_logits * scale + tok_bias_f32[:, None, :, :]
        parts.append(tok_scores)
    else:
        tok_keys_eff = token_keys

    has_entries = entries is not None and top_k is not None and entries.shape[1] > 0 and top_k.shape[-1] > 0
    gathered = None
    if has_entries:
        assert entries is not None and top_k is not None
        e_max = entries.shape[1]
        k_sel = top_k.shape[-1]
        entries_in = entries.astype(out_dtype) if entries.dtype != out_dtype else entries
        picked = (top_k >= 0) & (top_k < e_max)
        safe_idx = jnp.where(picked, jnp.clip(top_k, 0, e_max - 1), 0).astype(jnp.int32)
        flat = jnp.take_along_axis(entries_in, safe_idx.reshape(batch, block * k_sel)[..., None], axis=1)
        gathered = jnp.where(
            picked[..., None], flat.reshape(batch, block, k_sel, head_dim), jnp.zeros((), dtype=out_dtype)
        )
        ent_logits = jnp.einsum("shqd,sqkd->shqk", q_in, gathered, precision=eff_precision).astype(jnp.float32)
        ent_logits = jax.lax.optimization_barrier(ent_logits)
        parts.append(jnp.where(picked[:, None, :, :], ent_logits * scale, -jnp.inf))

    if softmax_aux is not None:
        sink = jnp.broadcast_to(
            softmax_aux.astype(jnp.float32).reshape(1, heads, 1, 1),
            (batch, heads, block, 1),
        )
        parts.append(sink)

    if not parts:
        return jnp.zeros((batch, heads, block, head_dim), dtype=out_dtype)

    combined = jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
    row_max = jnp.max(combined, axis=-1, keepdims=True)
    has_finite = jnp.isfinite(row_max)
    safe_max = jnp.where(has_finite, row_max, 0.0)
    weights = jnp.where(has_finite, jnp.exp(combined - safe_max), 0.0)
    denom = jnp.sum(weights, axis=-1, keepdims=True)
    probs = jnp.where(denom > 0.0, weights / jnp.where(denom > 0.0, denom, 1.0), 0.0).astype(out_dtype)

    out = jnp.zeros((batch, heads, block, head_dim), dtype=out_dtype)
    offset = 0
    if n_tok > 0:
        out = jnp.einsum("shqk,skd->shqd", probs[..., offset : offset + n_tok], tok_keys_eff, precision=eff_precision)
        offset += n_tok
    if has_entries and gathered is not None:
        k_sel = gathered.shape[2]
        ent_out = jnp.einsum("shqk,sqkd->shqd", probs[..., offset : offset + k_sel], gathered, precision=eff_precision)
        out = ent_out if n_tok == 0 else (out + ent_out)

    if valid is not None:
        mask = valid.astype(jnp.bool_)[:, None, :, None]
        out = jnp.where(mask, out, jnp.zeros((), dtype=out_dtype))
    return out
