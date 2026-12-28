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

"""XLA reference implementation for QSA block-aligned paged sparse gather attention."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int


def _extract_kv(
    kv_sel: Array,
    *,
    pair_in_head_dim: bool,
    head_dim: int,
    k_headdim: int,
    kv_heads: int,
) -> tuple[Array, Array]:
    """Extract ``(keys, values)`` of shape ``(chunk, width, kv_heads, head_dim)`` from gathered pages."""
    lead_shape = kv_sel.shape[:2]
    if pair_in_head_dim:
        kv_flat = kv_sel.reshape((*lead_shape, kv_heads, kv_sel.shape[-1]))
        return kv_flat[..., :head_dim], kv_flat[..., k_headdim : k_headdim + head_dim]
    if kv_sel.ndim == 5 and kv_sel.shape[3] == 2:
        return kv_sel[:, :, :, 0, :head_dim], kv_sel[:, :, :, 1, :head_dim]
    kv_flat = kv_sel.reshape((*lead_shape, kv_heads * 2, kv_sel.shape[-1]))
    return kv_flat[:, :, 0::2, :head_dim], kv_flat[:, :, 1::2, :head_dim]


def qsa_paged_attention_xla(
    queries: Float[Array, "total_tokens num_q_heads head_dim"],
    kv_pages: Float[Array, "num_pages page_size ... head_dim_padded"],
    block_tables: Int[Array, "num_seqs pages_per_seq"],
    block_ids: Int[Array, "total_tokens num_sel_blocks"],
    req_ids: Int[Array, "total_tokens"],
    logical_positions: Int[Array, "total_tokens"],
    valid: Bool[Array, "total_tokens"],
    *,
    compress_ratio: int,
    softmax_scale: float | None = None,
    pair_in_head_dim: bool = False,
    k_headdim: int | None = None,
    precision: jax.lax.PrecisionLike = None,
    chunk_size: int = 64,
) -> Float[Array, "total_tokens num_q_heads head_dim"]:
    """Attend QSA-selected contiguous KV blocks plus each token's incomplete tail block.

    Args:
        queries: Packed post-RoPE queries ``[total_tokens, num_q_heads, head_dim]``.
        kv_pages: Paged v3 KV cache storage of shape
            ``[num_pages, page_size, kv_groups, kv_packing, head_dim_padded]`` or
            ``[num_pages, page_size, kv_head_slots, head_dim_padded]``.
        block_tables: Request-to-physical-page table ``[num_seqs, pages_per_seq]``.
        block_ids: Top-k complete logical block IDs ``[total_tokens, num_sel_blocks]``,
            ``-1``-padded.
        req_ids: Request index for each packed token ``[total_tokens]``.
        logical_positions: Zero-indexed logical token position ``[total_tokens]``.
        valid: Live-token mask ``[total_tokens]``.
        compress_ratio: Consecutive tokens per QSA block (must divide ``page_size``).
        softmax_scale: Attention logit scale; defaults to ``head_dim ** -0.5``.
        pair_in_head_dim: Whether K and V share the trailing head-dim axis.
        k_headdim: Stored key width when ``pair_in_head_dim`` is ``True``;
            defaults to ``head_dim``.
        precision: Optional JAX matmul precision.
        chunk_size: Maximum query tokens attended per chunk loop iteration.

    Returns:
        Attention outputs ``[total_tokens, num_q_heads, head_dim]`` in ``kv_pages.dtype``.
    """
    total, num_q_heads, head_dim = (int(x) for x in queries.shape)
    if total == 0:
        return jnp.zeros((0, num_q_heads, head_dim), dtype=kv_pages.dtype)

    ratio = int(compress_ratio)
    num_pages = int(kv_pages.shape[0])
    page_size = int(kv_pages.shape[1])
    if ratio <= 0 or page_size % ratio != 0:
        raise ValueError(f"qsa_paged_attention requires page_size ({page_size}) divisible by compress_ratio ({ratio}).")
    if kv_pages.ndim not in (4, 5):
        raise ValueError(f"kv_pages must be 4D or 5D, got shape {kv_pages.shape}.")

    blocks_per_page = page_size // ratio
    flat_head_slots = math.prod(int(d) for d in kv_pages.shape[2:-1])
    kv_heads = flat_head_slots if pair_in_head_dim else flat_head_slots // 2
    if kv_heads <= 0 or num_q_heads % kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be a positive multiple of kv_heads ({kv_heads}).")
    groups = num_q_heads // kv_heads
    stored_k_dim = head_dim if k_headdim is None else int(k_headdim)
    scale = float(head_dim**-0.5 if softmax_scale is None else softmax_scale)

    kv_blocks = kv_pages.reshape((num_pages, blocks_per_page, ratio, *kv_pages.shape[2:]))
    tables = block_tables.astype(jnp.int32)
    req = req_ids.astype(jnp.int32)
    logical = logical_positions.astype(jnp.int32)
    valid_b = valid.astype(jnp.bool_)
    blk_ids = block_ids.astype(jnp.int32)

    tail_len = jnp.where(logical >= 0, (logical + 1) % ratio, 0)
    has_tail = valid_b & (tail_len != 0) & (logical >= 0)
    tail_block = jnp.where(has_tail, (logical + 1) // ratio, -1)
    all_blocks = jnp.concatenate([blk_ids, tail_block[:, None]], axis=1)
    k_blocks = int(blk_ids.shape[1])
    num_sel_blocks = k_blocks + 1
    width = num_sel_blocks * ratio

    chunk = min(max(1, int(chunk_size)), total)
    padded = ((total + chunk - 1) // chunk) * chunk
    num_chunks = padded // chunk
    q = queries.reshape(total, kv_heads, groups, head_dim)
    if padded != total:
        pad = padded - total
        q = jnp.pad(q, ((0, pad), (0, 0), (0, 0), (0, 0)))
        req = jnp.pad(req, (0, pad))
        valid_b = jnp.pad(valid_b, (0, pad), constant_values=False)
        tail_len = jnp.pad(tail_len, (0, pad))
        all_blocks = jnp.pad(all_blocks, ((0, pad), (0, 0)), constant_values=-1)

    output = jnp.zeros((padded, kv_heads, groups, head_dim), dtype=kv_pages.dtype)
    intra_offsets = jnp.arange(ratio, dtype=jnp.int32)[None, :]
    is_gpu = jax.default_backend() in ("gpu", "cuda")

    def _compute_chunk(start: Array, output_buf: Array) -> Array:
        q_chunk = jax.lax.dynamic_slice(q, (start, 0, 0, 0), (chunk, kv_heads, groups, head_dim))
        req_chunk = jax.lax.dynamic_slice(req, (start,), (chunk,))
        valid_chunk = jax.lax.dynamic_slice(valid_b, (start,), (chunk,))
        tail_chunk = jax.lax.dynamic_slice(tail_len, (start,), (chunk,))
        blk_chunk = jax.lax.dynamic_slice(all_blocks, (start, 0), (chunk, num_sel_blocks))

        safe_req = jnp.clip(req_chunk, 0, tables.shape[0] - 1)
        safe_blk = jnp.maximum(blk_chunk, 0)
        logical_page = safe_blk // blocks_per_page
        block_in_page = safe_blk % blocks_per_page
        physical = tables[safe_req[:, None], jnp.clip(logical_page, 0, tables.shape[1] - 1)]
        physical = jnp.clip(physical, 0, num_pages - 1)

        kv_sel = kv_blocks[physical, block_in_page]
        kv_sel = kv_sel.reshape((chunk, width, *kv_pages.shape[2:]))
        key_sel, value_sel = _extract_kv(
            kv_sel,
            pair_in_head_dim=pair_in_head_dim,
            head_dim=head_dim,
            k_headdim=stored_k_dim,
            kv_heads=kv_heads,
        )

        complete_valid = (blk_chunk[:, :k_blocks] >= 0) & valid_chunk[:, None]
        complete_tok_valid = jnp.broadcast_to(complete_valid[:, :, None], (chunk, k_blocks, ratio))
        tail_tok_valid = (blk_chunk[:, k_blocks:] >= 0) & valid_chunk[:, None] & (intra_offsets < tail_chunk[:, None])
        tok_valid = jnp.concatenate([complete_tok_valid.reshape(chunk, k_blocks * ratio), tail_tok_valid], axis=1)

        dot_dtype = key_sel.dtype
        scores = (
            jnp.einsum(
                "thgd,twhd->thgw",
                q_chunk.astype(dot_dtype),
                key_sel,
                precision=precision,
                preferred_element_type=jnp.float32,
            )
            * scale
        )
        keep_mask = tok_valid[:, None, None, :]
        scores = jnp.where(keep_mask, scores, -1e30)
        probs = jnp.where(keep_mask, jax.nn.softmax(scores, axis=-1), 0.0)
        out = jnp.einsum(
            "thgw,twhd->thgd",
            probs.astype(value_sel.dtype),
            value_sel,
            precision=precision,
            preferred_element_type=jnp.float32,
        ).astype(output_buf.dtype)
        return jax.lax.dynamic_update_slice(output_buf, out, (start, 0, 0, 0))

    def _attend_chunk(index: Array, output_buf: Array) -> Array:
        start = index * chunk
        if is_gpu:
            # Avoid per-chunk ConditionalThunk D2H cuStreamSynchronize stalls on GPU.
            return _compute_chunk(start, output_buf)
        valid_chunk = jax.lax.dynamic_slice(valid_b, (start,), (chunk,))
        return jax.lax.cond(
            jnp.any(valid_chunk),
            lambda buf: _compute_chunk(start, buf),
            lambda buf: buf,
            output_buf,
        )

    if num_chunks == 1:
        output = _attend_chunk(jnp.int32(0), output)
    else:
        output = jax.lax.fori_loop(0, num_chunks, _attend_chunk, output)
    return output[:total].reshape(total, num_q_heads, head_dim)
