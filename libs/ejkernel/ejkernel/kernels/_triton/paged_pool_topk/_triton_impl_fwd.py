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

"""Triton GPU paged DSA pool scorer + exact top-k selection.

Fuses page-table lookup, key gather, Tensor Core dot products, optional ReLU,
and per-head weighting into a single Triton kernel launch, followed by one
``jax.lax.top_k`` and ascending sort (``-1`` last) matching the XLA contract.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from ....callib import next_power_of_2, strides_from_shape, triton_call


def _use_ieee_fp32(precision) -> bool:
    """Return True when FP32 dot products should disable TF32 truncation."""
    if precision is None:
        default_prec = getattr(jax.config, "jax_default_matmul_precision", None)
        if default_prec is None:
            return True
        return str(default_prec).lower() in ("highest", "f32_f32_f32")
    if precision == jax.lax.Precision.HIGHEST:
        return True
    if isinstance(precision, tuple):
        return any(_use_ieee_fp32(p) for p in precision)
    return str(precision).lower() in ("highest", "precision.highest", "f32_f32_f32")


@triton.jit
def _paged_pool_score_kernel(
    q_ptr,
    w_ptr,
    pool_pages_ptr,
    block_tables_ptr,
    seq_ids_ptr,
    num_pools_ptr,
    scores_ptr,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_wt: tl.constexpr,
    stride_wh: tl.constexpr,
    stride_pp: tl.constexpr,
    stride_po: tl.constexpr,
    stride_pd: tl.constexpr,
    stride_bts: tl.constexpr,
    stride_btp: tl.constexpr,
    stride_st: tl.constexpr,
    stride_sc: tl.constexpr,
    NUM_SEQS: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    PAGES_PER_SEQ: tl.constexpr,
    POOLS_PER_PAGE: tl.constexpr,
    MAX_POOLS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SM_SCALE: tl.constexpr,
    RELU: tl.constexpr,
    SINGLE_K_TILE: tl.constexpr,
    CAST_FP32: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    """Score one ``[BN]`` pool block for row ``t = program_id(1)``."""
    pid_c = tl.program_id(0)
    t = tl.program_id(1)
    t_i64 = t.to(tl.int64)

    block_start = pid_c * BN
    offs_c = block_start + tl.arange(0, BN)
    in_bounds_c = offs_c < MAX_POOLS

    n_pools = tl.load(num_pools_ptr + t_i64).to(tl.int32)
    if block_start >= n_pools:
        neg_inf = tl.full((BN,), float("-inf"), dtype=tl.float32)
        tl.store(
            scores_ptr + t_i64 * stride_st + offs_c.to(tl.int64) * stride_sc,
            neg_inf,
            mask=in_bounds_c,
        )
        return

    valid = in_bounds_c & (offs_c < n_pools)

    seq_raw = tl.load(seq_ids_ptr + t_i64).to(tl.int32)
    seq = tl.minimum(tl.maximum(seq_raw, 0), NUM_SEQS - 1).to(tl.int64)

    safe_c = tl.where(valid, offs_c, 0)
    logical = tl.minimum(tl.maximum(safe_c // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
    offset_i64 = (safe_c % POOLS_PER_PAGE).to(tl.int64)

    phys_raw = tl.load(
        block_tables_ptr + seq * stride_bts + logical.to(tl.int64) * stride_btp,
        mask=valid,
        other=0,
    ).to(tl.int32)
    phys = tl.minimum(tl.maximum(phys_raw, 0), NUM_PAGES - 1).to(tl.int64)

    score_acc = tl.zeros((BN,), dtype=tl.float32)

    if SINGLE_K_TILE:
        offs_d = tl.arange(0, BK)
        d_mask = offs_d < DIM
        d_i64 = offs_d.to(tl.int64)
        k_ptrs = (
            pool_pages_ptr + phys[:, None] * stride_pp + offset_i64[:, None] * stride_po + d_i64[None, :] * stride_pd
        )
        keys = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        if CAST_FP32:
            keys = keys.to(tl.float32)
        keys_t = tl.trans(keys)

        for h_start in range(0, HEADS, BH):
            h_offs = h_start + tl.arange(0, BH)
            h_mask = h_offs < HEADS
            h_i64 = h_offs.to(tl.int64)
            q_ptrs = q_ptr + t_i64 * stride_qt + h_i64[:, None] * stride_qh + d_i64[None, :] * stride_qd
            q = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)
            if CAST_FP32:
                q = q.to(tl.float32)
                if USE_IEEE:
                    s = tl.dot(q, keys_t, input_precision="ieee", out_dtype=tl.float32)
                else:
                    s = tl.dot(q, keys_t, out_dtype=tl.float32)
            else:
                s = tl.dot(q, keys_t, out_dtype=tl.float32)
            s = s * SM_SCALE
            if RELU:
                s = tl.maximum(s, 0.0)
            w = tl.load(w_ptr + t_i64 * stride_wt + h_i64 * stride_wh, mask=h_mask, other=0.0).to(tl.float32)
            score_acc += tl.sum(w[:, None] * s, axis=0)
    else:
        for h_start in range(0, HEADS, BH):
            h_offs = h_start + tl.arange(0, BH)
            h_mask = h_offs < HEADS
            h_i64 = h_offs.to(tl.int64)
            s = tl.zeros((BH, BN), dtype=tl.float32)
            for d_start in range(0, DIM, BK):
                offs_d = d_start + tl.arange(0, BK)
                d_mask = offs_d < DIM
                d_i64 = offs_d.to(tl.int64)
                q_ptrs = q_ptr + t_i64 * stride_qt + h_i64[:, None] * stride_qh + d_i64[None, :] * stride_qd
                q = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0)
                k_ptrs = (
                    pool_pages_ptr
                    + phys[:, None] * stride_pp
                    + offset_i64[:, None] * stride_po
                    + d_i64[None, :] * stride_pd
                )
                keys = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
                if CAST_FP32:
                    q = q.to(tl.float32)
                    keys = keys.to(tl.float32)
                    if USE_IEEE:
                        s = tl.dot(q, tl.trans(keys), s, input_precision="ieee", out_dtype=tl.float32)
                    else:
                        s = tl.dot(q, tl.trans(keys), s, out_dtype=tl.float32)
                else:
                    s = tl.dot(q, tl.trans(keys), s, out_dtype=tl.float32)
            s = s * SM_SCALE
            if RELU:
                s = tl.maximum(s, 0.0)
            w = tl.load(w_ptr + t_i64 * stride_wt + h_i64 * stride_wh, mask=h_mask, other=0.0).to(tl.float32)
            score_acc += tl.sum(w[:, None] * s, axis=0)

    out_scores = tl.where(valid, score_acc, float("-inf"))
    tl.store(
        scores_ptr + t_i64 * stride_st + offs_c.to(tl.int64) * stride_sc,
        out_scores,
        mask=in_bounds_c,
    )


def paged_pool_topk_triton(
    query: jax.Array,
    head_weights: jax.Array,
    pool_pages: jax.Array,
    block_tables: jax.Array,
    seq_ids: jax.Array,
    num_pools: jax.Array,
    *,
    k: int,
    sm_scale: float,
    relu: bool = True,
    precision=None,
    pool_chunk: int = 1024,
) -> jax.Array:
    """Execute Triton paged pool scoring followed by exact top-k selection.

    Args:
        query: Indexer queries ``[T, H, D]``.
        head_weights: Per-head weights ``[T, H]``.
        pool_pages: Paged pool summaries ``[P, pools_per_page, D]``.
        block_tables: Page table ``[S, pages_per_seq]``.
        seq_ids: Sequence id per row ``[T]``.
        num_pools: Scorable pools per row ``[T]``.
        k: Pools kept per row (static, ``0 < k <= max_pools``).
        sm_scale: Score scale before activation.
        relu: Apply per-head ReLU before weighting.
        precision: Optional matmul precision.
        pool_chunk: Accepted for API compatibility with XLA (unused by Triton).

    Returns:
        ``[T, k]`` int32 pool ids, ascending, ``-1``-padded.
    """
    _ = pool_chunk
    total, heads, dim = (int(x) for x in query.shape)
    num_pages, pools_per_page, _ = (int(x) for x in pool_pages.shape)
    num_seqs, pages_per_seq = (int(x) for x in block_tables.shape)
    max_pools = pages_per_seq * pools_per_page

    bn = 64
    bh = max(16, min(64, next_power_of_2(heads)))
    bk = min(max(16, next_power_of_2(dim)), 128)
    single_k_tile = dim <= 128
    cast_fp32 = (query.dtype != pool_pages.dtype) or (query.dtype == jnp.float32)
    use_ieee = _use_ieee_fp32(precision) if cast_fp32 else False

    num_warps = 8 if (bh >= 64 or cast_fp32) else 4
    num_stages = 2 if (heads > bh or not single_k_tile) else 1

    block_tables_i32 = block_tables.astype(jnp.int32)
    seq_ids_i32 = seq_ids.astype(jnp.int32)
    num_pools_i32 = num_pools.astype(jnp.int32)

    stride_qt, stride_qh, stride_qd = strides_from_shape(query.shape)
    stride_wt, stride_wh = strides_from_shape(head_weights.shape)
    stride_pp, stride_po, stride_pd = strides_from_shape(pool_pages.shape)
    stride_bts, stride_btp = strides_from_shape(block_tables_i32.shape)
    stride_st, stride_sc = strides_from_shape((total, max_pools))

    grid = ((max_pools + bn - 1) // bn, total)
    scores = jax.named_call(triton_call, name="paged_pool_topk_score")(
        query,
        head_weights,
        pool_pages,
        block_tables_i32,
        seq_ids_i32,
        num_pools_i32,
        kernel=_paged_pool_score_kernel,
        name="paged_pool_topk_score",
        out_shape=jax.ShapeDtypeStruct((total, max_pools), jnp.float32),
        grid=grid,
        num_warps=num_warps,
        num_stages=num_stages,
        stride_qt=stride_qt,
        stride_qh=stride_qh,
        stride_qd=stride_qd,
        stride_wt=stride_wt,
        stride_wh=stride_wh,
        stride_pp=stride_pp,
        stride_po=stride_po,
        stride_pd=stride_pd,
        stride_bts=stride_bts,
        stride_btp=stride_btp,
        stride_st=stride_st,
        stride_sc=stride_sc,
        NUM_SEQS=num_seqs,
        NUM_PAGES=num_pages,
        PAGES_PER_SEQ=pages_per_seq,
        POOLS_PER_PAGE=pools_per_page,
        MAX_POOLS=max_pools,
        HEADS=heads,
        DIM=dim,
        BH=bh,
        BN=bn,
        BK=bk,
        SM_SCALE=float(sm_scale),
        RELU=bool(relu),
        SINGLE_K_TILE=single_k_tile,
        CAST_FP32=cast_fp32,
        USE_IEEE=use_ieee,
    )

    top_vals, top_ids = jax.lax.top_k(scores, int(k))
    ids = jnp.where(top_vals > -jnp.inf, top_ids, -1)
    big = jnp.iinfo(jnp.int32).max
    ids = jnp.sort(jnp.where(ids < 0, big, ids), axis=-1)
    return jnp.where(ids == big, -1, ids).astype(jnp.int32)


__all__ = ("paged_pool_topk_triton",)
