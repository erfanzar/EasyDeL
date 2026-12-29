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

"""Pure-XLA reference implementation for QSA block-gathered sparse attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int


def qsa_block_sparse_attention_xla(
    query: Float[Array, "batch q_len num_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    *,
    block_size: int,
    softmax_scale: float | None = None,
    causal: bool = True,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
    kv_token_chunk_size: int = 256,
) -> Float[Array, "batch q_len num_heads value_dim"]:
    """Q-tiled, block-gathered sparse attention with online float32 softmax (XLA reference).

    Args:
        query: Queries ``[batch, q_len, num_heads, head_dim]``.
        key: Keys ``[batch, kv_len, num_kv_heads, head_dim]``.
        value: Values ``[batch, kv_len, num_kv_heads, value_dim]``.
        block_starts: Starting KV token indices of selected blocks
            ``[batch, idx_heads, q_len, k_blocks]``, ``-1`` for empty slots.
        selected_block_scores: Optional float32 block scores
            ``[batch, idx_heads, q_len, k_blocks]`` attached as a zero-primal
            straight-through additive logit bias.
        tail_indices: Optional trailing token indices
            ``[batch, idx_heads, q_len, tail_width]`` (``-1``-padded) attended
            with zero STE bias.
        q_positions: Optional query positions ``[batch, q_len]``.
        kv_positions: Optional key positions ``[batch, kv_len]``.
        q_phys_indices: Optional physical KV-aligned query offsets ``[batch, q_len]``.
        key_valid: Optional boolean padding mask ``[batch, kv_len]``.
        q_segment_ids: Optional packed query segment IDs ``[batch, q_len]`` (``-1`` = padding).
        kv_segment_ids: Optional packed key segment IDs ``[batch, kv_len]``.
        block_size: Consecutive tokens in each selected block.
        softmax_scale: Logit scale; defaults to ``head_dim ** -0.5``.
        causal: Whether to enforce causal visibility.
        softmax_dtype: Accumulation dtype (promoted to at least float32).
        precision: Optional JAX matmul precision.
        q_chunk_size: Query tile size for outer rematerialized scan.
        kv_token_chunk_size: Target KV token tile size for inner online softmax scan.

    Returns:
        Attention outputs ``[batch, q_len, num_heads, value_dim]`` in ``query.dtype``.
    """
    batch, q_len, num_heads, head_dim = query.shape
    _, kv_len, num_kv_heads, _ = key.shape
    value_dim = value.shape[-1]
    _, idx_heads, _, k_blocks = block_starts.shape
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if num_heads % idx_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by idx_heads ({idx_heads}).")
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if q_len == 0 or kv_len == 0:
        return jnp.zeros((batch, q_len, num_heads, value_dim), dtype=query.dtype)

    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)
    acc_dtype = jnp.promote_types(softmax_dtype, jnp.float32)
    eff_precision = jax.lax.Precision.HIGHEST if (precision is None and query.dtype == jnp.float32) else precision
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    kv_repeat = num_groups // num_kv_heads
    idx_repeat = num_groups // idx_heads
    has_g = 1 if idx_heads == 1 else num_groups
    kv_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // kv_repeat
    idx_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // idx_repeat

    ste_scores = None
    if selected_block_scores is not None:
        s_f32 = selected_block_scores.astype(acc_dtype)
        ste_scores = s_f32 - jax.lax.stop_gradient(s_f32)

    eff_kv_seg = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    bq = min(max(1, int(q_chunk_size)), q_len)
    q_pad = (-q_len) % bq
    num_q_chunks = (q_len + q_pad) // bq

    if q_pad > 0:
        q_padded = jnp.pad(query, ((0, 0), (0, q_pad), (0, 0), (0, 0)))
        blk_padded = jnp.pad(block_starts, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=-1)
        ste_padded = (
            jnp.pad(ste_scores, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=0.0)
            if ste_scores is not None
            else None
        )
        tail_padded = (
            jnp.pad(tail_indices, ((0, 0), (0, 0), (0, q_pad), (0, 0)), constant_values=-1)
            if tail_indices is not None
            else None
        )
        q_pos_padded = jnp.pad(q_positions, ((0, 0), (0, q_pad)), constant_values=0) if q_positions is not None else None
        q_phys_padded = (
            jnp.pad(q_phys_indices, ((0, 0), (0, q_pad)), constant_values=-1) if q_phys_indices is not None else None
        )
        q_seg_padded = (
            jnp.pad(q_segment_ids, ((0, 0), (0, q_pad)), constant_values=-1) if q_segment_ids is not None else None
        )
    else:
        q_padded = query
        blk_padded = block_starts
        ste_padded = ste_scores
        tail_padded = tail_indices
        q_pos_padded = q_positions
        q_phys_padded = q_phys_indices
        q_seg_padded = q_segment_ids

    b_idx = jnp.arange(batch, dtype=jnp.int32)
    h_kv_idx = jnp.arange(num_kv_heads, dtype=jnp.int32)
    block_offsets = jnp.arange(block_size, dtype=jnp.int32)
    m_blk = max(1, min(k_blocks, max(1, int(kv_token_chunk_size) // block_size))) if k_blocks > 0 else 1
    k_blk_pad = (-k_blocks) % m_blk if k_blocks > 0 else 0
    num_m_chunks = (k_blocks + k_blk_pad) // m_blk if k_blocks > 0 else 0

    @jax.checkpoint
    def _run_q_chunk(chunk_idx: Array) -> Array:
        q_start = chunk_idx * bq
        q_tile = jax.lax.dynamic_slice_in_dim(q_padded, q_start, bq, axis=1)
        q_tile = jnp.transpose(q_tile.reshape(batch, bq, num_groups, q_per_group, head_dim), (0, 2, 3, 1, 4))
        blk_tile = jax.lax.dynamic_slice_in_dim(blk_padded, q_start, bq, axis=2)
        ste_tile = jax.lax.dynamic_slice_in_dim(ste_padded, q_start, bq, axis=2) if ste_padded is not None else None
        tail_tile = jax.lax.dynamic_slice_in_dim(tail_padded, q_start, bq, axis=2) if tail_padded is not None else None
        q_pos_tile = (
            jax.lax.dynamic_slice_in_dim(q_pos_padded, q_start, bq, axis=1) if q_pos_padded is not None else None
        )
        q_phys_tile = (
            jax.lax.dynamic_slice_in_dim(q_phys_padded, q_start, bq, axis=1) if q_phys_padded is not None else None
        )
        q_seg_tile = (
            jax.lax.dynamic_slice_in_dim(q_seg_padded, q_start, bq, axis=1) if q_seg_padded is not None else None
        )
        default_q_phys = (q_start + jnp.arange(bq, dtype=jnp.int32))[None, :]

        def _update_online(carry, tok_idx: Array, slot_valid: Array, ste_tok: Array | None):
            has_prev, m_prev, l_prev, acc = carry
            valid = slot_valid & (tok_idx >= 0) & (tok_idx < kv_len)
            safe_idx = jnp.clip(tok_idx, 0, kv_len - 1)

            if key_valid is not None:
                valid = valid & key_valid[b_idx[:, None, None, None], safe_idx]
            if q_seg_tile is not None and eff_kv_seg is not None:
                kv_seg = eff_kv_seg[b_idx[:, None, None, None], safe_idx]
                q_seg_b = q_seg_tile[:, None, :, None]
                valid = valid & (kv_seg == q_seg_b) & (kv_seg >= 0) & (q_seg_b >= 0)
            if causal:
                if q_phys_tile is not None:
                    valid = valid & (tok_idx <= q_phys_tile[:, None, :, None])
                if q_pos_tile is not None:
                    if kv_positions is not None:
                        kv_pos = kv_positions[b_idx[:, None, None, None], safe_idx]
                        valid = valid & (kv_pos <= q_pos_tile[:, None, :, None])
                    else:
                        valid = valid & (tok_idx <= q_pos_tile[:, None, :, None])
                elif q_phys_tile is None:
                    valid = valid & (tok_idx <= default_q_phys[:, None, :, None])

            if idx_heads == 1:
                idx_flat = safe_idx[:, 0]
                k_tile = jnp.moveaxis(key[b_idx[:, None, None], idx_flat], 3, 1)
                v_tile = jnp.moveaxis(value[b_idx[:, None, None], idx_flat], 3, 1)
                valid_g = valid[:, :, None, :, :]
                ste_g = ste_tok[:, :, None, :, :] if ste_tok is not None else None
            elif idx_heads == num_kv_heads:
                k_tile = key[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                v_tile = value[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                valid_g = valid[:, :, None, :, :]
                ste_g = ste_tok[:, :, None, :, :] if ste_tok is not None else None
            else:
                safe_idx_g = safe_idx[:, idx_group_idx, :, :]
                k_tile = key[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                v_tile = value[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                valid_g = valid[:, idx_group_idx, None, :, :]
                ste_g = ste_tok[:, idx_group_idx, None, :, :] if ste_tok is not None else None

            logits = (
                jnp.einsum(
                    "bgqtd,bgtmd->bgqtm",
                    q_tile,
                    k_tile,
                    precision=eff_precision,
                    preferred_element_type=acc_dtype,
                ).astype(acc_dtype)
                * scale
            )
            if ste_g is not None:
                logits = logits + ste_g

            chunk_has_any = jnp.any(valid_g, axis=-1)
            safe_logits = jnp.where(valid_g, logits, -1e9)
            chunk_max = jnp.where(chunk_has_any, jnp.max(safe_logits, axis=-1), 0.0)
            both_valid = has_prev & chunk_has_any
            m_new = jnp.where(
                both_valid,
                jnp.maximum(m_prev, chunk_max),
                jnp.where(chunk_has_any, chunk_max, m_prev),
            )
            alpha = jnp.where(has_prev, jnp.exp(jnp.where(has_prev, m_prev - m_new, 0.0)), 0.0)
            exp_logits = jnp.where(valid_g, jnp.exp(jnp.where(valid_g, safe_logits - m_new[..., None], -1e9)), 0.0)
            l_new = l_prev * alpha + jnp.sum(exp_logits, axis=-1)
            pv = jnp.einsum(
                "bgqtm,bgtmd->bgqtd",
                exp_logits,
                v_tile.astype(acc_dtype),
                precision=eff_precision,
                preferred_element_type=acc_dtype,
            )
            acc_new = acc * alpha[..., None] + pv
            has_new = has_prev | chunk_has_any
            return (has_new, m_new, l_new, acc_new)

        init_carry = (
            jnp.zeros((batch, has_g, 1, bq), dtype=jnp.bool_),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq, value_dim), dtype=acc_dtype),
        )
        carry = init_carry

        if k_blocks > 0:
            if k_blk_pad > 0:
                blk_m = jnp.pad(blk_tile, ((0, 0), (0, 0), (0, 0), (0, k_blk_pad)), constant_values=-1)
                ste_m = (
                    jnp.pad(ste_tile, ((0, 0), (0, 0), (0, 0), (0, k_blk_pad)), constant_values=0.0)
                    if ste_tile is not None
                    else None
                )
            else:
                blk_m = blk_tile
                ste_m = ste_tile

            def _m_step(inner_carry, m_idx: Array):
                m_start = m_idx * m_blk
                starts = jax.lax.dynamic_slice_in_dim(blk_m, m_start, m_blk, axis=3)
                slot_ok = jnp.broadcast_to(starts[..., None] >= 0, (batch, idx_heads, bq, m_blk, block_size)).reshape(
                    batch, idx_heads, bq, m_blk * block_size
                )
                tok_idx = (starts[..., None] + block_offsets).reshape(batch, idx_heads, bq, m_blk * block_size)
                if ste_m is not None:
                    s_chunk = jax.lax.dynamic_slice_in_dim(ste_m, m_start, m_blk, axis=3)
                    ste_tok = jnp.repeat(s_chunk, block_size, axis=-1)
                else:
                    ste_tok = None
                return _update_online(inner_carry, tok_idx, slot_ok, ste_tok), None

            if num_m_chunks == 1:
                carry, _ = _m_step(carry, jnp.int32(0))
            else:
                carry, _ = jax.lax.scan(_m_step, carry, jnp.arange(num_m_chunks, dtype=jnp.int32))

        if tail_tile is not None and tail_tile.shape[-1] > 0:
            carry = _update_online(carry, tail_tile, tail_tile >= 0, None)

        has_final, _m_final, l_final, acc_final = carry
        out_tile = jnp.where(
            has_final[..., None],
            acc_final / jnp.where(has_final[..., None], l_final[..., None], 1.0),
            0.0,
        )
        return jnp.transpose(out_tile, (0, 3, 1, 2, 4)).reshape(batch, bq, num_heads, value_dim).astype(query.dtype)

    if num_q_chunks == 1:
        out = _run_q_chunk(jnp.int32(0))
    else:
        _, out_chunks = jax.lax.scan(
            lambda _, idx: (None, _run_q_chunk(idx)),
            None,
            jnp.arange(num_q_chunks, dtype=jnp.int32),
        )
        out = jnp.transpose(out_chunks, (1, 0, 2, 3, 4)).reshape(batch, q_len + q_pad, num_heads, value_dim)
    return out[:, :q_len, :, :]
