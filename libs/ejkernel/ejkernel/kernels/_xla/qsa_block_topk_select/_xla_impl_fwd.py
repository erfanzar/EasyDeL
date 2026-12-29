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

"""Pure-XLA reference implementation for differentiable QSA block top-k selection."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int


def qsa_block_topk_select_xla(
    q_roped: Float[Array, "batch q_len num_heads head_dim"],
    block_keys: Float[Array, "batch num_blocks head_dim"],
    complete: Bool[Array, "batch num_blocks"],
    block_end: Int[Array, "batch num_blocks"],
    q_idx: Int[Array, "batch q_len"],
    q_valid: Bool[Array, "batch q_len"],
    block_seg: Int[Array, "batch num_blocks"] | None = None,
    q_seg: Int[Array, "batch q_len"] | None = None,
    *,
    k_pick: int,
    sm_scale: float | None = None,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
) -> tuple[Int[Array, "batch q_len k_pick"], Float[Array, "batch q_len k_pick"]]:
    """Select top-``k_pick`` QSA blocks and return differentiable selected scores (XLA reference).

    Scores each eligible complete block as
    ``sum_h relu(q_roped[b, q, h] . block_keys[b, p]) * sm_scale``,
    selects the top ``k_pick`` blocks with lowest-block-id tie-breaking, emits
    selected block IDs in ascending block-id order (``-1``-padded), and computes
    exact differentiable float32 ``selected_scores`` on the selected indices
    without materializing ``[batch, q_len, num_blocks]`` across the full sequence.

    Args:
        q_roped: Roped indexer queries ``[batch, q_len, num_heads, head_dim]``.
        block_keys: Normed, roped pooled block keys ``[batch, num_blocks, head_dim]``.
        complete: Boolean mask of complete blocks ``[batch, num_blocks]``.
        block_end: Inclusive end token position of each block ``[batch, num_blocks]``.
        q_idx: Physical KV-aligned query position ``[batch, q_len]``.
        q_valid: Live query flag ``[batch, q_len]``.
        block_seg: Optional packed segment ID per block ``[batch, num_blocks]``.
        q_seg: Optional packed segment ID per query ``[batch, q_len]``.
        k_pick: Number of blocks selected per query (static).
        sm_scale: Score scale; defaults to ``head_dim ** -0.5``.
        precision: Optional JAX matmul precision.
        q_chunk_size: Query tile size for chunked scoring scan.

    Returns:
        Tuple ``(picked_idx, selected_scores)`` of shapes ``[batch, q_len, k_pick]``
        with dtypes ``(int32, float32)``.
    """
    batch, q_len, _num_heads, head_dim = q_roped.shape
    num_blocks = block_keys.shape[1]
    k_int = int(k_pick)
    if k_int < 0:
        raise ValueError(f"k_pick must be non-negative, got {k_int}.")
    if batch == 0 or q_len == 0 or k_int == 0:
        return (
            jnp.zeros((batch, q_len, k_int), dtype=jnp.int32),
            jnp.zeros((batch, q_len, k_int), dtype=jnp.float32),
        )
    if num_blocks == 0:
        return (
            jnp.full((batch, q_len, k_int), -1, dtype=jnp.int32),
            jnp.zeros((batch, q_len, k_int), dtype=jnp.float32),
        )

    scale = float((1.0 / math.sqrt(head_dim)) if sm_scale is None else sm_scale)
    eff_precision = jax.lax.Precision.HIGHEST if precision is None else precision
    has_seg = (block_seg is not None) and (q_seg is not None)
    complete_b = complete.astype(jnp.bool_)
    block_end_i = block_end.astype(jnp.int32)
    q_idx_i = q_idx.astype(jnp.int32)
    q_valid_b = q_valid.astype(jnp.bool_)
    block_seg_i = block_seg.astype(jnp.int32) if has_seg else None
    q_seg_i = q_seg.astype(jnp.int32) if has_seg else None

    bq = min(max(1, int(q_chunk_size)), q_len)
    q_pad = (-q_len) % bq
    num_chunks = (q_len + q_pad) // bq
    kk = min(k_int, num_blocks)

    if q_pad > 0:
        q_pad_arr = jnp.pad(q_roped, ((0, 0), (0, q_pad), (0, 0), (0, 0)))
        q_idx_pad = jnp.pad(q_idx_i, ((0, 0), (0, q_pad)), constant_values=-1)
        q_valid_pad = jnp.pad(q_valid_b, ((0, 0), (0, q_pad)), constant_values=False)
        q_seg_pad = jnp.pad(q_seg_i, ((0, 0), (0, q_pad)), constant_values=-1) if has_seg else None
    else:
        q_pad_arr = q_roped
        q_idx_pad = q_idx_i
        q_valid_pad = q_valid_b
        q_seg_pad = q_seg_i

    # Phase 1: discrete top-k selection (non-differentiable, ascending block IDs)
    q_sg = jax.lax.stop_gradient(q_pad_arr).astype(jnp.float32)
    k_sg = jax.lax.stop_gradient(block_keys).astype(jnp.float32)

    def _select_chunk(chunk_idx: Array) -> Array:
        q_start = chunk_idx * bq
        q_sl = jax.lax.dynamic_slice_in_dim(q_sg, q_start, bq, axis=1)
        qi_sl = jax.lax.dynamic_slice_in_dim(q_idx_pad, q_start, bq, axis=1)
        qv_sl = jax.lax.dynamic_slice_in_dim(q_valid_pad, q_start, bq, axis=1)
        dots = jnp.einsum("bqhd,bpd->bqhp", q_sl, k_sg, precision=eff_precision)
        scores = jnp.sum(jax.nn.relu(dots), axis=2) * scale
        open_mask = complete_b[:, None, :] & (block_end_i[:, None, :] <= qi_sl[..., None]) & qv_sl[..., None]
        if has_seg:
            qs_sl = jax.lax.dynamic_slice_in_dim(q_seg_pad, q_start, bq, axis=1)
            open_mask = open_mask & (block_seg_i[:, None, :] == qs_sl[..., None]) & (qs_sl[..., None] >= 0)
        eligible = open_mask & (~jnp.isnan(scores)) & (scores > -jnp.inf)
        masked = jnp.where(eligible, scores, -jnp.inf)
        vals, idxs = jax.lax.top_k(masked, kk)
        valid = vals > -jnp.inf
        sort_keys = jnp.where(valid, idxs.astype(jnp.int32), num_blocks)
        sorted_keys = jnp.sort(sort_keys, axis=-1)
        picked = jnp.where(sorted_keys < num_blocks, sorted_keys, -1).astype(jnp.int32)
        if kk < k_int:
            picked = jnp.pad(picked, ((0, 0), (0, 0), (0, k_int - kk)), constant_values=-1)
        return picked

    if num_chunks == 1:
        picked_all = _select_chunk(jnp.int32(0))
    else:
        _, picked_chunks = jax.lax.scan(
            lambda _, idx: (None, _select_chunk(idx)),
            None,
            jnp.arange(num_chunks, dtype=jnp.int32),
        )
        picked_all = jnp.transpose(picked_chunks, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_int)
    picked_all = jax.lax.stop_gradient(picked_all)

    # Phase 2: differentiable selected-score evaluation (O(B * Q * k_pick * D))
    # Cast inputs to float32 outside the chunked scan so VJP accumulates d_block_keys
    # in exact float32 (avoiding catastrophic bf16 scatter-add + scan-carry drift on
    # heavily-selected early blocks) and casts back to input dtype once at the end.
    b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None, None]
    q_pad_f32 = q_pad_arr.astype(jnp.float32)
    block_keys_f32 = block_keys.astype(jnp.float32)

    @jax.checkpoint
    def _score_selected_chunk(chunk_idx: Array) -> Array:
        q_start = chunk_idx * bq
        q_sl = jax.lax.dynamic_slice_in_dim(q_pad_f32, q_start, bq, axis=1)
        p_sl = jax.lax.dynamic_slice_in_dim(picked_all, q_start, bq, axis=1)
        valid_p = p_sl >= 0
        safe_p = jnp.clip(p_sl, 0, num_blocks - 1)
        k_sel = block_keys_f32[b_idx, safe_p]  # [B, bq, k_int, D]
        dots = jnp.einsum("bqhd,bqkd->bqhk", q_sl, k_sel, precision=eff_precision)
        sel_scores = jnp.sum(jax.nn.relu(dots), axis=2) * scale
        return jnp.where(valid_p & jnp.isfinite(sel_scores), sel_scores, 0.0).astype(jnp.float32)

    if num_chunks == 1:
        scores_all = _score_selected_chunk(jnp.int32(0))
    else:
        _, score_chunks = jax.lax.scan(
            lambda _, idx: (None, _score_selected_chunk(idx)),
            None,
            jnp.arange(num_chunks, dtype=jnp.int32),
        )
        scores_all = jnp.transpose(score_chunks, (1, 0, 2, 3)).reshape(batch, q_len + q_pad, k_int)

    return picked_all[:, :q_len, :], scores_all[:, :q_len, :]
