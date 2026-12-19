# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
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

"""Per-group token-score max pooling with a fixed block-selection budget."""

from __future__ import annotations

import math
import typing as tp
from dataclasses import dataclass
from functools import partial

import jax
import spectrax as spx
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from easydel.layers.linears import ColumnParallelLinear

from ._primitives import chunk_bounds, pad_axis, run_chunk_scan, slice_dim
from ._selection import BaseIndexer, IndexerSelection, SelectionSpec

__all__ = ("BlockMaxIndexer", "BlockMaxIndexerConfig", "block_sparse_attention")


def block_sparse_attention(
    query_states: Float[Array, "batch q_len num_heads head_dim"],
    key_states: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value_states: Float[Array, "batch kv_len num_kv_heads value_dim"],
    block_starts: Int[Array, "batch idx_heads q_len k_blocks"],
    *,
    block_size: int,
    softmax_scale: float,
    selected_block_scores: Float[Array, "batch idx_heads q_len k_blocks"] | None = None,
    tail_indices: Int[Array, "batch idx_heads q_len tail_width"] | None = None,
    causal: bool = True,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    q_phys_indices: Int[Array, "batch q_len"] | None = None,
    key_valid: Bool[Array, "batch kv_len"] | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    softmax_dtype: jnp.dtype = jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    q_chunk_size: int = 64,
    kv_token_chunk_size: int = 256,
) -> Float[Array, "batch q_len num_heads value_dim"]:
    """Q-tiled, block-gathered sparse attention with online float32 softmax."""
    batch, q_len, num_heads, head_dim = query_states.shape
    _, kv_len, num_kv_heads, _ = key_states.shape
    value_dim = value_states.shape[-1]
    _, idx_heads, _, k_blocks = block_starts.shape
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads}).")
    if num_heads % idx_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by idx_heads ({idx_heads}).")
    if block_size < 1:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if q_len == 0 or kv_len == 0:
        return jnp.zeros((batch, q_len, num_heads, value_dim), dtype=query_states.dtype)

    acc_dtype = jnp.promote_types(softmax_dtype, jnp.float32)
    eff_precision = jax.lax.Precision.HIGHEST if (precision is None and query_states.dtype == jnp.float32) else precision
    num_groups = math.lcm(idx_heads, num_kv_heads)
    q_per_group = num_heads // num_groups
    has_g = 1 if idx_heads == 1 else num_groups
    kv_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // (num_groups // num_kv_heads)
    idx_group_idx = jnp.arange(num_groups, dtype=jnp.int32) // (num_groups // idx_heads)

    ste_scores = None
    if selected_block_scores is not None:
        s_f32 = selected_block_scores.astype(acc_dtype)
        ste_scores = s_f32 - jax.lax.stop_gradient(s_f32)

    eff_kv_seg = q_segment_ids if (q_segment_ids is not None and kv_segment_ids is None) else kv_segment_ids
    bq, q_pad, num_q_chunks = chunk_bounds(q_len, q_chunk_size)
    q_padded = pad_axis(query_states, q_pad, axis=1)
    blk_padded = pad_axis(block_starts, q_pad, axis=2, constant_values=-1)
    ste_padded = pad_axis(ste_scores, q_pad, axis=2, constant_values=0.0)
    tail_padded = pad_axis(tail_indices, q_pad, axis=2, constant_values=-1)
    q_pos_padded = pad_axis(q_positions, q_pad, axis=1, constant_values=0)
    q_phys_padded = pad_axis(q_phys_indices, q_pad, axis=1, constant_values=-1)
    q_seg_padded = pad_axis(q_segment_ids, q_pad, axis=1, constant_values=-1)

    b_idx = jnp.arange(batch, dtype=jnp.int32)
    h_kv_idx = jnp.arange(num_kv_heads, dtype=jnp.int32)
    block_offsets = jnp.arange(block_size, dtype=jnp.int32)
    m_blk = max(1, min(k_blocks, max(1, int(kv_token_chunk_size) // block_size))) if k_blocks > 0 else 1
    k_blk_pad = (-k_blocks) % m_blk if k_blocks > 0 else 0
    num_m_chunks = (k_blocks + k_blk_pad) // m_blk if k_blocks > 0 else 0

    @jax.checkpoint
    def _run_q_chunk(chunk_idx: Array) -> Array:
        q_start = chunk_idx * bq
        q_tile = jnp.transpose(
            slice_dim(q_padded, q_start, bq).reshape(batch, bq, num_groups, q_per_group, head_dim), (0, 2, 3, 1, 4)
        )
        blk_tile = slice_dim(blk_padded, q_start, bq, axis=2)
        ste_tile = slice_dim(ste_padded, q_start, bq, axis=2)
        tail_tile = slice_dim(tail_padded, q_start, bq, axis=2)
        q_pos_tile = slice_dim(q_pos_padded, q_start, bq)
        q_phys_tile = slice_dim(q_phys_padded, q_start, bq)
        q_seg_tile = slice_dim(q_seg_padded, q_start, bq)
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
                    cmp = kv_positions[b_idx[:, None, None, None], safe_idx] if kv_positions is not None else tok_idx
                    valid = valid & (cmp <= q_pos_tile[:, None, :, None])
                elif q_phys_tile is None:
                    valid = valid & (tok_idx <= default_q_phys[:, None, :, None])

            if idx_heads == 1:
                idx_flat = safe_idx[:, 0]
                k_tile = jnp.moveaxis(key_states[b_idx[:, None, None], idx_flat], 3, 1)
                v_tile = jnp.moveaxis(value_states[b_idx[:, None, None], idx_flat], 3, 1)
                valid_g, ste_g = valid[:, :, None], (None if ste_tok is None else ste_tok[:, :, None])
            elif idx_heads == num_kv_heads:
                k_tile = key_states[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                v_tile = value_states[b_idx[:, None, None, None], safe_idx, h_kv_idx[None, :, None, None]]
                valid_g, ste_g = valid[:, :, None], (None if ste_tok is None else ste_tok[:, :, None])
            else:
                safe_idx_g = safe_idx[:, idx_group_idx]
                k_tile = key_states[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                v_tile = value_states[b_idx[:, None, None, None], safe_idx_g, kv_group_idx[None, :, None, None]]
                valid_g = valid[:, idx_group_idx, None]
                ste_g = None if ste_tok is None else ste_tok[:, idx_group_idx, None]

            logits = (
                jnp.einsum(
                    "bgqtd,bgtmd->bgqtm", q_tile, k_tile, precision=eff_precision, preferred_element_type=acc_dtype
                ).astype(acc_dtype)
                * softmax_scale
            )
            if ste_g is not None:
                logits = logits + ste_g

            chunk_has_any = jnp.any(valid_g, axis=-1)
            safe_logits = jnp.where(valid_g, logits, -1e9)
            chunk_max = jnp.where(chunk_has_any, jnp.max(safe_logits, axis=-1), 0.0)
            m_new = jnp.where(
                has_prev & chunk_has_any, jnp.maximum(m_prev, chunk_max), jnp.where(chunk_has_any, chunk_max, m_prev)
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
            return (has_prev | chunk_has_any, m_new, l_new, acc * alpha[..., None] + pv)

        carry = (
            jnp.zeros((batch, has_g, 1, bq), dtype=jnp.bool_),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq), dtype=acc_dtype),
            jnp.zeros((batch, num_groups, q_per_group, bq, value_dim), dtype=acc_dtype),
        )
        if k_blocks > 0:
            blk_m = pad_axis(blk_tile, k_blk_pad, axis=3, constant_values=-1)
            ste_m = pad_axis(ste_tile, k_blk_pad, axis=3, constant_values=0.0)

            def _m_step(inner_carry, m_idx: Array):
                m_start = m_idx * m_blk
                starts = jax.lax.dynamic_slice_in_dim(blk_m, m_start, m_blk, axis=3)
                slot_ok = jnp.broadcast_to(starts[..., None] >= 0, (batch, idx_heads, bq, m_blk, block_size)).reshape(
                    batch, idx_heads, bq, m_blk * block_size
                )
                tok_idx = (starts[..., None] + block_offsets).reshape(batch, idx_heads, bq, m_blk * block_size)
                ste_tok = (
                    jnp.repeat(jax.lax.dynamic_slice_in_dim(ste_m, m_start, m_blk, axis=3), block_size, axis=-1)
                    if ste_m is not None
                    else None
                )
                return _update_online(inner_carry, tok_idx, slot_ok, ste_tok), None

            if num_m_chunks == 1:
                carry, _ = _m_step(carry, jnp.int32(0))
            else:
                carry, _ = jax.lax.scan(_m_step, carry, jnp.arange(num_m_chunks, dtype=jnp.int32))

        if tail_tile is not None and tail_tile.shape[-1] > 0:
            carry = _update_online(carry, tail_tile, tail_tile >= 0, None)

        has_final, _, l_final, acc_final = carry
        out_tile = jnp.where(
            has_final[..., None], acc_final / jnp.where(has_final[..., None], l_final[..., None], 1.0), 0.0
        )
        return (
            jnp.transpose(out_tile, (0, 3, 1, 2, 4)).reshape(batch, bq, num_heads, value_dim).astype(query_states.dtype)
        )

    out, scanned = run_chunk_scan(num_q_chunks, _run_q_chunk)
    if scanned:
        out = jnp.transpose(out, (1, 0, 2, 3, 4)).reshape(batch, q_len + q_pad, num_heads, value_dim)
    return out[:, :q_len, :, :]


@dataclass(frozen=True)
class BlockMaxIndexerConfig:
    """Projection dimensions and stateless block-selection policy."""

    hidden_size: int
    num_heads: int
    head_dim: int
    block_size: int
    topk_blocks: int
    local_blocks: int = 0
    initializer_range: float = 0.02

    def __post_init__(self):
        if min(self.hidden_size, self.num_heads, self.head_dim, self.block_size, self.topk_blocks) < 1:
            raise ValueError("Projection dimensions, block_size and topk_blocks must be positive.")
        if self.local_blocks < 0:
            raise ValueError("local_blocks must be nonnegative.")


class BlockMaxIndexer(BaseIndexer):
    """Project, normalize, rotate and max-pool token scores independently per head."""

    selection_spec = SelectionSpec(candidate_unit="block", output_unit="token", grouped=True)

    def __init__(
        self,
        config: BlockMaxIndexerConfig,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: jax.lax.PrecisionLike = None,
        *,
        rngs: spx.Rngs,
        norm_factory: tp.Callable[[], spx.Module],
        gather_cos_sin: tp.Callable,
        apply_rotary: tp.Callable,
    ):
        self.indexer_config = config
        self.dtype, self.param_dtype, self.precision = dtype, param_dtype, precision
        self.head_dim, self.num_heads = config.head_dim, config.num_heads
        self.block_size, self.topk_blocks, self.local_blocks = config.block_size, config.topk_blocks, config.local_blocks
        self.gather_cos_sin, self.apply_rotary = gather_cos_sin, apply_rotary
        linear = partial(
            ColumnParallelLinear,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            kernel_init=jax.nn.initializers.normal(config.initializer_range),
            rngs=rngs,
        )
        self.q_proj = linear(config.hidden_size, config.num_heads * config.head_dim)
        self.k_proj = linear(config.hidden_size, config.head_dim)
        self.q_norm = norm_factory()
        self.k_norm = norm_factory()

    def select_blocks(
        self,
        hidden_states,
        position_ids,
        frequencies,
        *,
        cache_view=None,
        segment_ids=None,
        q_chunk_size: int = 64,
        kv_block_chunk_size: int = 64,
    ) -> IndexerSelection:
        """Return selected causal block IDs ``[B, index_heads, Q, min(topk_blocks, num_blocks)]``."""
        if cache_view is not None:
            raise NotImplementedError(
                "BlockMaxIndexer supports stateless selection only; KV-cache decoding is unsupported."
            )
        batch, seq_len, _ = hidden_states.shape
        if seq_len == 0:
            return IndexerSelection(jnp.zeros((batch, self.num_heads, 0, 0), dtype=jnp.int32))
        idx_q = self.q_norm(self.q_proj(hidden_states).reshape(batch, seq_len, self.num_heads, self.head_dim))
        idx_k = self.k_norm(self.k_proj(hidden_states).reshape(batch, seq_len, 1, self.head_dim))
        cos, sin = self.gather_cos_sin(frequencies, position_ids, width=self.head_dim)
        cos, sin = cos[:, :, None, :].astype(idx_q.dtype), sin[:, :, None, :].astype(idx_q.dtype)
        idx_q, idx_k = self.apply_rotary(idx_q, cos, sin), self.apply_rotary(idx_k, cos, sin)[:, :, 0, :]

        bs = self.block_size
        k_pad = (-seq_len) % bs
        num_blocks = (seq_len + k_pad) // bs
        k_select = min(self.topk_blocks, num_blocks)
        k_phys = jnp.arange(seq_len + k_pad, dtype=jnp.int32).reshape(num_blocks, bs)
        k_blocks = pad_axis(idx_k, k_pad, axis=1).reshape(batch, num_blocks, bs, self.head_dim)
        k_pos_blocks = (
            pad_axis(position_ids, k_pad, axis=1).reshape(batch, num_blocks, bs) if segment_ids is not None else None
        )
        k_seg_blocks = (
            pad_axis(segment_ids, k_pad, axis=1, constant_values=-1).reshape(batch, num_blocks, bs)
            if segment_ids is not None
            else None
        )

        bk, blk_pad, num_kv_chunks = chunk_bounds(num_blocks, kv_block_chunk_size)
        k_blocks_pad = pad_axis(k_blocks, blk_pad, axis=1)
        k_phys_pad = pad_axis(k_phys, blk_pad, axis=0, constant_values=seq_len)
        k_pos_pad = pad_axis(k_pos_blocks, blk_pad, axis=1)
        k_seg_pad = pad_axis(k_seg_blocks, blk_pad, axis=1, constant_values=-1)

        bq, q_pad, num_q_chunks = chunk_bounds(seq_len, q_chunk_size)
        q_padded = pad_axis(idx_q, q_pad, axis=1)
        q_pos_padded = pad_axis(position_ids, q_pad, axis=1)
        q_seg_padded = pad_axis(segment_ids, q_pad, axis=1, constant_values=-1)
        local_offsets = jnp.arange(self.local_blocks, dtype=jnp.int32)[None, None, :] if self.local_blocks > 0 else None

        @jax.checkpoint
        def _score_and_pick_q_chunk(q_chunk_idx: Array) -> Array:
            q_start = q_chunk_idx * bq
            q_tile = slice_dim(q_padded, q_start, bq).astype(jnp.float32)
            q_pos_tile = slice_dim(q_pos_padded, q_start, bq)
            q_phys_tile = q_start + jnp.arange(bq, dtype=jnp.int32)
            q_seg_tile = slice_dim(q_seg_padded, q_start, bq)

            def _kv_block_step(kv_chunk_idx: Array):
                kb_start = kv_chunk_idx * bk
                kb_tile = slice_dim(k_blocks_pad, kb_start, bk).astype(jnp.float32)
                kp_tile = slice_dim(k_phys_pad, kb_start, bk, axis=0)
                tok_scores = jnp.einsum("bqhd,bkmd->bhqkm", q_tile, kb_tile, precision=self.precision)
                valid = kp_tile[None, None, :, :] < seq_len
                if q_seg_tile is None:
                    valid = valid & (kp_tile[None, None, :, :] <= q_pos_tile[:, :, None, None])
                else:
                    kpos_tile = slice_dim(k_pos_pad, kb_start, bk)
                    kseg_tile = slice_dim(k_seg_pad, kb_start, bk)
                    valid = (
                        valid
                        & (kp_tile[None, None, :, :] <= q_phys_tile[None, :, None, None])
                        & (kpos_tile[:, None, :, :] <= q_pos_tile[:, :, None, None])
                        & (kseg_tile[:, None, :, :] == q_seg_tile[:, :, None, None])
                        & (kseg_tile[:, None, :, :] >= 0)
                        & (q_seg_tile[:, :, None, None] >= 0)
                    )
                return jnp.max(jnp.where(valid[:, None], tok_scores, -jnp.inf), axis=-1)

            blk_scores_q, kv_scanned = run_chunk_scan(num_kv_chunks, _kv_block_step)
            if kv_scanned:
                blk_scores_q = jnp.transpose(blk_scores_q, (1, 2, 3, 0, 4)).reshape(
                    batch, self.num_heads, bq, num_blocks + blk_pad
                )
            blk_scores_q = blk_scores_q[:, :, :, :num_blocks]

            if self.local_blocks > 0:
                base_pos = q_pos_tile[:, :, None] if q_seg_tile is None else q_phys_tile[None, :, None]
                local_idx = jnp.broadcast_to(
                    jnp.clip(base_pos // bs - local_offsets, 0, num_blocks - 1)[:, None],
                    (batch, self.num_heads, bq, self.local_blocks),
                )
                promote = (
                    jnp.inf
                    if q_seg_tile is None
                    else jnp.where(jnp.take_along_axis(blk_scores_q, local_idx, axis=-1) > -jnp.inf, jnp.inf, -jnp.inf)
                )
                blk_scores_q = jnp.put_along_axis(blk_scores_q, local_idx, promote, axis=-1, inplace=False)
            return self.select_candidates(blk_scores_q, k_select, mesh_source=self.mesh_source).indices

        selected_blocks, q_scanned = run_chunk_scan(num_q_chunks, _score_and_pick_q_chunk)
        if q_scanned:
            selected_blocks = jnp.transpose(selected_blocks, (1, 2, 0, 3, 4)).reshape(
                batch, self.num_heads, seq_len + q_pad, k_select
            )
        return IndexerSelection(selected_blocks[:, :, :seq_len, :])

    def select(self, hidden_states, position_ids, frequencies, *, cache_view=None, segment_ids=None) -> IndexerSelection:
        """Return causal token IDs ``[B, index_heads, Q, topk_blocks * block_size]``."""
        selected = self.select_blocks(
            hidden_states, position_ids, frequencies, cache_view=cache_view, segment_ids=segment_ids
        )
        batch, seq_len = hidden_states.shape[:2]
        indices = selected.indices[..., None] * self.block_size + jnp.arange(self.block_size, dtype=jnp.int32)
        valid = (selected.indices[..., None] >= 0) & (indices < seq_len)
        if segment_ids is None:
            valid = valid & (indices <= position_ids[:, None, :, None, None])
        else:
            safe_idx = jnp.clip(indices, 0, seq_len - 1)
            b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None, None, None, None]
            k_pos, k_seg = position_ids[b_idx, safe_idx], segment_ids[b_idx, safe_idx]
            q_phys = jnp.arange(seq_len, dtype=jnp.int32)[None, None, :, None, None]
            q_seg = segment_ids[:, None, :, None, None]
            valid = (
                valid
                & (indices <= q_phys)
                & (k_pos <= position_ids[:, None, :, None, None])
                & (k_seg == q_seg)
                & (k_seg >= 0)
                & (q_seg >= 0)
            )
        return IndexerSelection(jnp.where(valid, indices, -1).reshape(batch, self.num_heads, seq_len, -1))

    def forward(
        self, hidden_states, position_ids, frequencies, *, cache_view=None, segment_ids=None
    ) -> IndexerSelection:
        """Standard selection entry point; see :meth:`select`."""
        return self.select(hidden_states, position_ids, frequencies, cache_view=cache_view, segment_ids=segment_ids)

    def compute_block_bias(
        self,
        hidden_states,
        position_ids,
        frequencies,
        num_attention_heads,
        bias_dtype,
        *,
        segment_ids=None,
    ):
        """Expand grouped selection to GQA heads with the legacy dtype-min bias."""
        if num_attention_heads % self.num_heads:
            raise ValueError("num_attention_heads must be divisible by the indexer head count.")
        selection = self.select(hidden_states, position_ids, frequencies, segment_ids=segment_ids)
        bias = selection.to_bias(hidden_states.shape[1], bias_dtype, mask_value=jnp.finfo(bias_dtype).min)
        return jnp.repeat(bias, num_attention_heads // self.num_heads, axis=1)
