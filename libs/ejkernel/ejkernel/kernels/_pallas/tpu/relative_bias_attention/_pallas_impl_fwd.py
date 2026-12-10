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

"""Pallas TPU implementation of Tiled Relative-Position-Bias + Per-Token-Sink Attention.

Decomposes causal attention with bounded backward relative bias of extent ``R``
(``0 <= q - k < R``) and optional per-token sinks into two disjoint regions
merged via an exact fp32 log-sum-exp normalizer and an exact ``@jax.custom_vjp``:

1. **Near region** (``0 <= q - k < W_near`` where ``W_near = min(W, R)``):
   Runs a dedicated ``O(L * W_near)`` TPU Pallas kernel (``128 x 128`` tiles)
   that keeps ``rel_proj`` stationary in VMEM (``[n_steps, d_rel_pad8, 128]``),
   streams compact ``rel_states`` (``[B, Hq, d_rel_pad8, L]``), computes
   ``rel_states @ rel_proj`` per active 128-wide chunk, gathers exact Toeplitz
   relative bias via a single-cycle 128-lane involution permute
   ``(row - col) & 127``, and folds optional per-token sinks directly into the
   online softmax initialization.
2. **Far region** (``W_near <= q - k < W``, present only for full attention or
   ``W > R`` where relative bias is identically zero):
   Runs TPU Pallas SplashAttention (``CausalMask(offset=-R)`` or
   ``LocalMask(window_size=(W - 1 - R, 0), offset=-R)``) with ``1024 x 1024``
   tiles, analytical zero-materialization ``process_mask``, native GQA, and
   exact ``_splash_attention_bwd`` sharing the joint ``(O_tot, lse_tot, D)``.

For sliding-window layers with ``W <= R`` (e.g. Inkling 2 sliding layers where
``W = R = 1024``), the far region is empty and SplashAttention is skipped
completely. Shapes outside TPU Pallas alignment/contiguity constraints (e.g.
cached decode ``q_len != kv_len``, explicit ``q_positions``/``kv_positions``,
explicit ``attention_mask``, or non-causal attention) fall back transparently
to :func:`relative_bias_attention_xla`.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array, Bool, Float, Int

from ejkernel.kernels._xla.relative_bias_attention._xla_impl_fwd import (
    normalize_sinks_bthd,
    normalize_sliding_window,
    relative_bias_attention_xla,
)
from ejkernel.ops import BwdParams, FwdParams

from ..blocksparse_attention import _kernel as splash_k
from ..blocksparse_attention import _masks as splash_m
from ._pallas_impl_bwd import (
    _BLOCK,
    _LN2,
    _LOG2E,
    _NUM_SUBLANES,
    _TRANS_B,
    _gather_wide_rel_bias,
    _select_near_tile_size,
    _toeplitz_rel_bias,
    near_rel_bias_bwd,
    near_rel_bias_bwd_wide,
)

_MASK_MIN = -1e30
_VALID_LSE_THRESH = -1e20
# Cap stationary rel_proj VMEM footprint to 4 MiB (supports up to e.g. d_rel=64, R=16384 in bf16).
_MAX_REL_PROJ_VMEM_BYTES = 4 * 1024 * 1024
# Cap GQA-grouped forward scratch footprint to 10 MiB (fits comfortably inside TPU v5p 64 MiB and v6e 32 MiB VMEM).
_MAX_GQA_FWD_SCRATCH_BYTES = 10 * 1024 * 1024


def _round_up(x: int, mult: int) -> int:
    return ((x + mult - 1) // mult) * mult


def _resolve_matmul_precision(dtype: jnp.dtype, precision: jax.lax.PrecisionLike) -> jax.lax.Precision:
    if isinstance(precision, jax.lax.Precision):
        return precision
    return jax.lax.Precision.HIGHEST if dtype == jnp.float32 else jax.lax.Precision.DEFAULT


def _supports_pallas_tpu(
    query: Array,
    key: Array,
    value: Array,
    rel_states: Array | None,
    rel_proj: Array | None,
    q_positions: Array | None,
    kv_positions: Array | None,
    attention_mask: Array | None,
    *,
    causal: bool,
    sliding_window: int | tuple[int, int] | None,
    q_offset: int = 0,
) -> bool:
    """Return True when inputs can run on the TPU Pallas fast path."""
    if not causal or attention_mask is not None or q_positions is not None or kv_positions is not None:
        return False
    _, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    v_dim = value.shape[3]
    if q_offset < 0 or q_offset % _BLOCK != 0:
        return False
    if kv_len != q_offset + q_len or q_len < _BLOCK or head_dim != v_dim or num_q_heads % num_kv_heads != 0:
        return False
    if (rel_states is None) != (rel_proj is None):
        return False
    if sliding_window is not None:
        w_left, _ = normalize_sliding_window(sliding_window)  # type: ignore[misc]
        if w_left < 0:
            return False
    if rel_proj is not None:
        d_rel = int(rel_proj.shape[0])
        rel_extent = int(rel_proj.shape[1])
        if d_rel <= 0 or rel_extent <= 0:
            return False
        d_rel_pad8 = _round_up(d_rel, 8)
        n_rel_chunks = math.ceil(rel_extent / _BLOCK)
        n_kv_blocks = math.ceil(kv_len / _BLOCK)
        n_steps = min((rel_extent + _BLOCK - 2) // _BLOCK + 1, n_kv_blocks)
        n_alloc = max(n_rel_chunks, n_steps)
        if n_alloc * d_rel_pad8 * _BLOCK * 4 > _MAX_REL_PROJ_VMEM_BYTES:
            return False
    return True


def _near_rel_fwd_kernel(
    q_ref,
    k_ref,
    v_ref,
    rel_states_ref,
    rel_proj_ref,
    sink_ref,
    q_seg_ref,
    kv_seg_ref,
    o_out_ref,
    lse_out_ref,
    m_scr,
    l_scr,
    acc_scr,
    prev_rel_scr,
    *,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Pallas TPU forward kernel for the near-window relative-bias + sink region."""
    qb = pl.program_id(2)
    s = pl.program_id(3)
    d_repeats = acc_scr.shape[1] // _BLOCK

    @pl.when(s == 0)
    def _init_q():
        if sink_ref is not None:
            m_scr[...] = jax.lax.broadcast_in_dim(sink_ref[0].astype(jnp.float32) * _LOG2E, (_BLOCK, _BLOCK), (0,))
            l_scr[...] = jnp.ones((_BLOCK, _BLOCK), jnp.float32)
        else:
            m_scr[...] = jnp.full((_BLOCK, _BLOCK), _MASK_MIN, jnp.float32)
            l_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)
        acc_scr[...] = jnp.zeros(acc_scr.shape, jnp.float32)
        prev_rel_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)

    @pl.when(qb + halo_blocks >= s)
    def _active_step():
        q_blk = q_ref[...]
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        rel_states_blk = rel_states_ref[...]  # [d_rel_pad8, 128]
        rp_cur = rel_proj_ref[s]  # [d_rel_pad8, 128]

        cur_rel = (
            jax.lax.dot_general(
                rel_states_blk,
                rp_cur,
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
                precision=prec,
            )
            * _LOG2E
        )
        rows = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
        cols = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
        lane_idx = (rows - cols) & (_BLOCK - 1)
        r_ge_c = rows >= cols
        bias_s = _toeplitz_rel_bias(prev_rel_scr[...], cur_rel, lane_idx, r_ge_c)
        prev_rel_scr[...] = cur_rel

        logits = (
            jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
            * (softmax_scale * _LOG2E)
            + bias_s
        )
        dist = s * _BLOCK + rows - cols
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (_BLOCK, _BLOCK), (0,))
            kv_seg = kv_seg_ref[:1, :]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        logits = jnp.where(valid, logits, _MASK_MIN)
        m_prev = m_scr[...]
        l_prev = l_scr[...]
        m_curr = jnp.max(logits, axis=-1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        alpha = jnp.exp2(m_prev - m_next)
        p = jnp.where(valid, jnp.exp2(logits - m_next), 0.0)
        l_curr = jax.lax.broadcast_in_dim(jnp.sum(p, axis=-1), (_BLOCK, _BLOCK), (0,))
        l_next = l_prev * alpha + l_curr
        pv = jax.lax.dot_general(
            p.astype(v_blk.dtype),
            v_blk,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        alpha_o = alpha if d_repeats == 1 else jnp.tile(alpha, (1, d_repeats))
        acc_scr[...] = acc_scr[...] * alpha_o + pv
        m_scr[...] = m_next
        l_scr[...] = l_next

    @pl.when(s == n_steps - 1)
    def _finish_q():
        l_fin = l_scr[...]
        m_fin = m_scr[...]
        has_any = l_fin > 0.0
        safe_l = jnp.where(has_any, l_fin, 1.0)
        l_inv_128 = 1.0 / safe_l
        l_inv = l_inv_128 if d_repeats == 1 else jnp.tile(l_inv_128, (1, d_repeats))
        o_out_ref[...] = (acc_scr[...] * l_inv).astype(o_out_ref.dtype)
        lse_1d = (m_fin[:, 0] + jnp.log2(safe_l[:, 0])) * _LN2
        lse_out_ref[0, :] = jnp.where(has_any[:, 0], lse_1d, _MASK_MIN)


def _near_rel_bias_fwd(
    q_p: Array,
    k_p: Array,
    v_p: Array,
    rel_states_t: Array,
    rel_proj_chunks: Array,
    sink_eff_p: Array | None,
    q_seg_p: Array | None,
    kv_seg_p: Array | None,
    *,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    prec: jax.lax.Precision,
    halo_blocks: int = 0,
) -> tuple[Array, Array]:
    """Run the TPU Pallas near-window forward kernel returning ``(o_near, lse_near)``."""
    bsz, num_q_heads, l_q_pad, d_pad = q_p.shape
    num_kv_heads = k_p.shape[1]
    num_groups = num_q_heads // num_kv_heads
    d_rel_pad8 = rel_states_t.shape[2]
    n_q_blocks = l_q_pad // _BLOCK

    def _q_map(b, h, qb, s):
        del s
        return (b, h, qb, 0)

    def _k_map(b, h, qb, s):
        return (b, jax.lax.div(h, num_groups), jnp.maximum(qb + halo_blocks - s, 0), 0)

    def _rs_map(b, h, qb, s):
        del s
        return (b, h, 0, qb)

    def _rp_map(b, h, qb, s):
        del b, h, qb, s
        return (0, 0, 0)

    def _sink_map(b, h, qb, s):
        del s
        return (b, h, 0, qb)

    sink_spec = pl.BlockSpec((None, None, 1, _BLOCK), _sink_map) if sink_eff_p is not None else None
    q_seg_spec = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, h, qb, s: (b, 0, qb)) if q_seg_p is not None else None
    )
    kv_seg_spec = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, h, qb, s: (b, 0, jnp.maximum(qb + halo_blocks - s, 0)))
        if kv_seg_p is not None
        else None
    )

    o_near, lse_near_4d = pl.pallas_call(
        functools.partial(
            _near_rel_fwd_kernel,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_steps=n_steps,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=(bsz, num_q_heads, n_q_blocks, n_steps),
        in_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _q_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _k_map),
            pl.BlockSpec((None, None, d_rel_pad8, _BLOCK), _rs_map),
            pl.BlockSpec((n_steps, d_rel_pad8, _BLOCK), _rp_map),
            sink_spec,
            q_seg_spec,
            kv_seg_spec,
        ],
        out_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _q_map),
            pl.BlockSpec((None, None, 1, _BLOCK), _sink_map),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, num_q_heads, l_q_pad, d_pad), q_p.dtype),
            jax.ShapeDtypeStruct((bsz, num_q_heads, 1, l_q_pad), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, d_pad), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_p, k_p, v_p, rel_states_t, rel_proj_chunks, sink_eff_p, q_seg_p, kv_seg_p)
    return o_near, lse_near_4d[:, :, 0, :]


def _near_rel_fwd_wide_kernel(
    q_ref,
    k_ref,
    v_ref,
    rel_states_ref,
    rel_proj_ref,
    sink_ref,
    q_seg_ref,
    kv_seg_ref,
    o_out_ref,
    lse_out_ref,
    m_scr,
    l_scr,
    acc_scr,
    rel_all_scr,
    *,
    block_size: int,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    groups: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Wide-tile (256/512) GQA-grouped Pallas TPU forward kernel for near-window relative bias + sinks."""
    n_sub = block_size // _BLOCK
    qb = pl.program_id(2)
    s = pl.program_id(3)
    d_repeats = acc_scr.shape[-1] // _BLOCK

    @pl.when(s == 0)
    def _init_q():
        rp_full = rel_proj_ref[...]  # [d_rel_pad8, n_rel_chunks * 128]
        for g in range(groups):
            if sink_ref is not None:
                sk = sink_ref[g, 0, :].astype(jnp.float32) * _LOG2E
                m_scr[g] = jax.lax.broadcast_in_dim(sk, (block_size, _BLOCK), (0,))
                l_scr[g] = jnp.ones((block_size, _BLOCK), jnp.float32)
            else:
                m_scr[g] = jnp.full((block_size, _BLOCK), _MASK_MIN, jnp.float32)
                l_scr[g] = jnp.zeros((block_size, _BLOCK), jnp.float32)
            acc_scr[g] = jnp.zeros((block_size, acc_scr.shape[-1]), jnp.float32)
            rs_blk = rel_states_ref[g]  # [d_rel_pad8, block_size]
            rel_flat = (
                jax.lax.dot_general(
                    rs_blk,
                    rp_full,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                    precision=prec,
                )
                * _LOG2E
            )
            for ci in range(n_rel_chunks):
                rel_all_scr[g, ci] = rel_flat[:, ci * _BLOCK : (ci + 1) * _BLOCK]

    @pl.when(qb + halo_blocks >= s)
    def _active_step():
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        rows_q = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 0)
        cols_k = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 1)
        dist = s * block_size + rows_q - cols_k
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (block_size, block_size), (0,))
            kv_seg = kv_seg_ref[:1, :]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        for g in range(groups):
            q_blk = q_ref[g]
            bias_log2 = _gather_wide_rel_bias(rel_all_scr, s, n_sub=n_sub, n_rel_chunks=n_rel_chunks, group_idx=g)
            logits_log2 = (
                jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
                * (softmax_scale * _LOG2E)
                + bias_log2
            )
            logits_log2 = jnp.where(valid, logits_log2, _MASK_MIN)
            m_prev = m_scr[g]
            l_prev = l_scr[g]
            m_curr = jax.lax.broadcast_in_dim(jnp.max(logits_log2, axis=-1), (block_size, _BLOCK), (0,))
            m_next = jnp.maximum(m_prev, m_curr)
            m_next_k = jax.lax.broadcast_in_dim(m_next[:, 0], (block_size, block_size), (0,))
            alpha = jnp.exp2(m_prev - m_next)
            p = jnp.where(valid, jnp.exp2(logits_log2 - m_next_k), 0.0)
            l_curr = jax.lax.broadcast_in_dim(jnp.sum(p, axis=-1), (block_size, _BLOCK), (0,))
            l_next = l_prev * alpha + l_curr
            pv = jax.lax.dot_general(
                p.astype(v_blk.dtype),
                v_blk,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
                precision=prec,
            )
            alpha_o = alpha if d_repeats == 1 else jnp.tile(alpha, (1, d_repeats))
            acc_scr[g] = acc_scr[g] * alpha_o + pv
            m_scr[g] = m_next
            l_scr[g] = l_next

    @pl.when(s == n_steps - 1)
    def _finish_q():
        for g in range(groups):
            l_fin = l_scr[g]
            m_fin = m_scr[g]
            has_any = l_fin > 0.0
            safe_l = jnp.where(has_any, l_fin, 1.0)
            l_inv_128 = 1.0 / safe_l
            l_inv = l_inv_128 if d_repeats == 1 else jnp.tile(l_inv_128, (1, d_repeats))
            o_out_ref[g] = (acc_scr[g] * l_inv).astype(o_out_ref.dtype)
            lse_1d = (m_fin[:, 0] + jnp.log2(safe_l[:, 0])) * _LN2
            lse_out_ref[g, 0, :] = jnp.where(has_any[:, 0], lse_1d, _MASK_MIN)


def _near_rel_bias_fwd_wide(
    q_p: Array,
    k_p: Array,
    v_p: Array,
    rel_states_t: Array,
    rel_proj_full: Array,
    sink_eff_p: Array | None,
    q_seg_p: Array | None,
    kv_seg_p: Array | None,
    *,
    block_size: int,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    prec: jax.lax.Precision,
    halo_blocks: int = 0,
) -> tuple[Array, Array]:
    """Run the wide-tile (256/512) TPU Pallas near-window forward kernel returning ``(o_near, lse_near)``."""
    bsz, num_q_heads, l_q_pad, d_pad = q_p.shape
    num_kv_heads = k_p.shape[1]
    num_groups = num_q_heads // num_kv_heads
    d_rel_pad8, r_pad = rel_proj_full.shape
    n_q_blocks = l_q_pad // block_size

    # Group Q heads per KV head (reading K/V once per group) when VMEM and Megacore balance allow.
    gqa_scratch_bytes = num_groups * (n_rel_chunks * block_size * _BLOCK + block_size * (d_pad + 2 * _BLOCK)) * 4
    gqa_parallel = bsz * num_kv_heads * n_q_blocks
    use_gqa_group = (
        num_groups > 1
        and gqa_scratch_bytes <= _MAX_GQA_FWD_SCRATCH_BYTES
        and gqa_parallel >= 4
        and gqa_parallel % 2 == 0
    )
    if use_gqa_group:
        grid_heads = num_kv_heads
        groups_eff = num_groups
    else:
        grid_heads = num_q_heads
        groups_eff = 1

    q_g = q_p.reshape(bsz, grid_heads, groups_eff, l_q_pad, d_pad)
    rs_g = rel_states_t.reshape(bsz, grid_heads, groups_eff, d_rel_pad8, l_q_pad)
    sk_g = sink_eff_p.reshape(bsz, grid_heads, groups_eff, 1, l_q_pad) if sink_eff_p is not None else None

    def _q_map(b, hk, qb, s):
        del s
        return (b, hk, 0, qb, 0)

    def _k_map(b, hk, qb, s):
        kv_h = hk if use_gqa_group else jax.lax.div(hk, num_groups)
        return (b, kv_h, jnp.maximum(qb + halo_blocks - s, 0), 0)

    def _rs_map(b, hk, qb, s):
        del s
        return (b, hk, 0, 0, qb)

    def _rp_map(b, hk, qb, s):
        del b, hk, qb, s
        return (0, 0)

    def _sink_map(b, hk, qb, s):
        del s
        return (b, hk, 0, 0, qb)

    sink_spec = pl.BlockSpec((None, None, groups_eff, 1, block_size), _sink_map) if sk_g is not None else None
    q_seg_spec = (
        pl.BlockSpec((None, _NUM_SUBLANES, block_size), lambda b, hk, qb, s: (b, 0, qb)) if q_seg_p is not None else None
    )
    kv_seg_spec = (
        pl.BlockSpec(
            (None, _NUM_SUBLANES, block_size), lambda b, hk, qb, s: (b, 0, jnp.maximum(qb + halo_blocks - s, 0))
        )
        if kv_seg_p is not None
        else None
    )

    o_g, lse_g = pl.pallas_call(
        functools.partial(
            _near_rel_fwd_wide_kernel,
            block_size=block_size,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_steps=n_steps,
            n_rel_chunks=n_rel_chunks,
            groups=groups_eff,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=(bsz, grid_heads, n_q_blocks, n_steps),
        in_specs=[
            pl.BlockSpec((None, None, groups_eff, block_size, d_pad), _q_map),
            pl.BlockSpec((None, None, block_size, d_pad), _k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _k_map),
            pl.BlockSpec((None, None, groups_eff, d_rel_pad8, block_size), _rs_map),
            pl.BlockSpec((d_rel_pad8, r_pad), _rp_map),
            sink_spec,
            q_seg_spec,
            kv_seg_spec,
        ],
        out_specs=[
            pl.BlockSpec((None, None, groups_eff, block_size, d_pad), _q_map),
            pl.BlockSpec((None, None, groups_eff, 1, block_size), _sink_map),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, grid_heads, groups_eff, l_q_pad, d_pad), q_p.dtype),
            jax.ShapeDtypeStruct((bsz, grid_heads, groups_eff, 1, l_q_pad), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((groups_eff, block_size, _BLOCK), jnp.float32),
            pltpu.VMEM((groups_eff, block_size, _BLOCK), jnp.float32),
            pltpu.VMEM((groups_eff, block_size, d_pad), jnp.float32),
            pltpu.VMEM((groups_eff, n_rel_chunks, block_size, _BLOCK), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_g, k_p, v_p, rs_g, rel_proj_full, sk_g, q_seg_p, kv_seg_p)
    return o_g.reshape(bsz, num_q_heads, l_q_pad, d_pad), lse_g.reshape(bsz, num_q_heads, l_q_pad)


def _merge_two_streams(
    o_a: Array,
    lse_a: Array,
    o_b: Array,
    lse_b: Array,
    out_dtype: jnp.dtype,
) -> tuple[Array, Array, Array]:
    """Exact fp32 log-sum-exp merge of two disjoint attention regions ``(o_a, lse_a)`` and ``(o_b, lse_b)``."""
    thresh = jnp.asarray(_VALID_LSE_THRESH, dtype=jnp.float32)
    has_a = jnp.isfinite(lse_a) & (lse_a > thresh)
    has_b = jnp.isfinite(lse_b) & (lse_b > thresh)
    neg_inf = jnp.asarray(-jnp.inf, dtype=jnp.float32)
    la_s = jnp.where(has_a, lse_a, neg_inf)
    lb_s = jnp.where(has_b, lse_b, neg_inf)
    lse_tot = jnp.logaddexp(la_s, lb_s)
    has_any = has_a | has_b
    w_a = jnp.where(has_a, jnp.exp(jnp.where(has_a, la_s - lse_tot, -100.0)), 0.0)
    w_b = jnp.where(has_b, jnp.exp(jnp.where(has_b, lb_s - lse_tot, -100.0)), 0.0)
    # SplashAttention writes 0/0 = NaN on fully masked Q-blocks (e.g. rows 0..w_near-1 of far stream);
    # zero out invalid streams BEFORE multiplying so 0.0 * NaN never leaks into the merged output.
    o_a_safe = jnp.where(has_a[..., None], o_a.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    o_b_safe = jnp.where(has_b[..., None], o_b.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    o_tot = (w_a[..., None] * o_a_safe + w_b[..., None] * o_b_safe).astype(out_dtype)
    lse_safe = jnp.where(has_any, lse_tot, jnp.asarray(_MASK_MIN, dtype=jnp.float32))
    return o_tot, lse_safe, has_any


def _build_far_splash_bundle(
    *,
    num_q_heads: int,
    l_q_pad: int,
    l_kv_pad: int,
    d_pad: int,
    w_left: int | None,
    w_near: int,
    q_offset: int,
    fwd_params: FwdParams | None,
    bwd_params: BwdParams | None,
):
    """Build SplashAttention forward/backward mask-info bundle for the far region ``dist >= w_near``."""
    far_offset = q_offset - w_near
    if w_left is None:
        far_single = splash_m.CausalMask((l_q_pad, l_kv_pad), offset=far_offset)
    else:
        far_single = splash_m.LocalMask(
            (l_q_pad, l_kv_pad),
            window_size=(max(w_left - w_near, 0), 0),
            offset=far_offset,
        )
    far_mask = splash_m.MultiHeadMask([far_single for _ in range(num_q_heads)])

    default_fwd_q = (
        1024 if l_q_pad % 1024 == 0 else (512 if l_q_pad % 512 == 0 else (256 if l_q_pad % 256 == 0 else 128))
    )
    default_fwd_kv = (
        1024 if l_kv_pad % 1024 == 0 else (512 if l_kv_pad % 512 == 0 else (256 if l_kv_pad % 256 == 0 else 128))
    )
    default_bwd_kv = min(default_fwd_kv, 512 if d_pad >= 256 else 1024)
    bq = splash_k._resolve_splash_q_block(getattr(fwd_params, "q_blocksize", None) or default_fwd_q, l_q_pad, l_q_pad)
    bkv = splash_k._resolve_splash_q_block(
        getattr(fwd_params, "kv_blocksize", None) or default_fwd_kv, l_kv_pad, l_kv_pad
    )
    bq_bwd = splash_k._resolve_splash_q_block(
        getattr(bwd_params, "q_blocksize", None) or default_fwd_q, l_q_pad, l_q_pad
    )
    bkv_bwd = splash_k._resolve_splash_q_block(
        getattr(bwd_params, "kv_blocksize", None) or default_bwd_kv, l_kv_pad, l_kv_pad
    )
    # Keep use_fused_bwd_kernel=False: SplashAttention's fused backward allocates an unreduced
    # (kv_len // bkv, Hq, q_len, D) dQ buffer in q.dtype (tens of GiB at long context), disables
    # shrink_grid=True causal/segment block skipping, and reduces dQ across KV blocks in q.dtype
    # rather than accumulating in fp32 VMEM scratch.
    bs = splash_k.BlockSizes(
        block_q=bq,
        block_kv_compute=bkv,
        block_kv=bkv,
        block_q_dkv=bq_bwd,
        block_kv_dkv=bkv_bwd,
        block_kv_dkv_compute=bkv_bwd,
        block_q_dq=bq_bwd,
        block_kv_dq=bkv_bwd,
        use_fused_bwd_kernel=False,
    )
    with jax.ensure_compile_time_eval():
        kern = splash_k.make_splash_mha(
            mask=far_mask,
            block_sizes=bs,
            save_residuals=True,
            head_shards=1,
            q_seq_shards=1,
        )
    return (
        bs,
        kern.kwargs.get("mask_function"),
        (kern.fwd_mask_info, kern.dq_mask_info, kern.dkv_mask_info),
    )


def _run_splash_far_fwd(q_s, k_p, v_p, seg_q, seg_kv, fwd_mi, bs, mf):
    mask_val = splash_k.DEFAULT_MASK_VALUE
    if seg_q is not None and seg_kv is not None:

        def _one(q_b, k_b, v_b, qs_b, kvs_b):
            seg = splash_k.SegmentIds(qs_b, kvs_b)
            o_b, (lse_b,) = splash_k._splash_attention_forward(
                fwd_mi, q_b, k_b, v_b, seg, None, mask_val, False, bs, None, True, mf, None, False
            )
            return o_b, lse_b

        return jax.vmap(_one)(q_s, k_p, v_p, seg_q, seg_kv)

    def _one_noseg(q_b, k_b, v_b):
        o_b, (lse_b,) = splash_k._splash_attention_forward(
            fwd_mi, q_b, k_b, v_b, None, None, mask_val, False, bs, None, True, mf, None, False
        )
        return o_b, lse_b

    return jax.vmap(_one_noseg)(q_s, k_p, v_p)


def _run_splash_far_bwd(q_s, k_p, v_p, seg_q, seg_kv, lse_2d, do_p, di_2d, dq_mi, dkv_mi, bs, mf):
    mask_val = splash_k.DEFAULT_MASK_VALUE

    def _bwd_one(q_b, k_b, v_b, seg, lse_b, do_b, di_b):
        _, dk_b, dv_b = splash_k._splash_attention_bwd_dkv(
            q_b,
            k_b,
            v_b,
            seg,
            None,
            lse_b,
            do_b,
            di_b,
            bq=bs.block_q_dkv,
            bkv=bs.block_kv_dkv,
            bkv_compute=bs.block_kv_dkv_compute,
            is_mqa=False,
            mask_info=dkv_mi,
            mask_value=mask_val,
            logits_soft_cap=None,
            use_fused_bwd_kernel=False,
            q_layout=bs.q_layout,
            k_layout=bs.k_layout,
            v_layout=bs.v_layout,
            mask_function=mf,
            interpret=False,
        )
        dq_b = splash_k._splash_attention_bwd_dq(
            q_b,
            k_b,
            v_b,
            seg,
            None,
            lse_b,
            do_b,
            di_b,
            bq=bs.block_q_dq,
            bkv=bs.block_kv_dq,
            is_mqa=False,
            mask_info=dq_mi,
            mask_value=mask_val,
            logits_soft_cap=None,
            q_layout=bs.q_layout,
            k_layout=bs.k_layout,
            v_layout=bs.v_layout,
            mask_function=mf,
            interpret=False,
        )
        return dq_b, dk_b, dv_b

    if seg_q is not None and seg_kv is not None:
        return jax.vmap(
            lambda q_b, k_b, v_b, qs_b, kvs_b, lse_b, do_b, di_b: _bwd_one(
                q_b, k_b, v_b, splash_k.SegmentIds(qs_b, kvs_b), lse_b, do_b, di_b
            )
        )(q_s, k_p, v_p, seg_q, seg_kv, lse_2d, do_p, di_2d)

    return jax.vmap(lambda q_b, k_b, v_b, lse_b, do_b, di_b: _bwd_one(q_b, k_b, v_b, None, lse_b, do_b, di_b))(
        q_s, k_p, v_p, lse_2d, do_p, di_2d
    )


def relative_bias_attention_tpu(
    query: Float[Array, "batch q_len num_q_heads head_dim"],
    key: Float[Array, "batch kv_len num_kv_heads head_dim"],
    value: Float[Array, "batch kv_len num_kv_heads vhead_dim"],
    rel_states: Float[Array, "batch q_len num_q_heads d_rel"] | None = None,
    rel_proj: Float[Array, "d_rel rel_extent"] | None = None,
    softmax_aux: Array | None = None,
    q_segment_ids: Int[Array, "batch q_len"] | None = None,
    kv_segment_ids: Int[Array, "batch kv_len"] | None = None,
    q_positions: Int[Array, "batch q_len"] | None = None,
    kv_positions: Int[Array, "batch kv_len"] | None = None,
    attention_mask: Bool[Array, "batch mask_heads q_len kv_len"] | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | tuple[int, int] | None = None,
    precision: jax.lax.PrecisionLike = None,
    fwd_params: FwdParams | None = None,
    bwd_params: BwdParams | None = None,
    q_chunk_size: int = 512,
    kv_chunk_size: int = 512,
    q_offset: int = 0,
) -> Float[Array, "batch q_len num_q_heads vhead_dim"]:
    """TPU Pallas implementation of tiled relative-position-bias + per-token-sink attention."""
    q_offset = int(q_offset)
    if q_offset < 0:
        raise ValueError(f"q_offset must be non-negative, got {q_offset}.")
    if not _supports_pallas_tpu(
        query,
        key,
        value,
        rel_states,
        rel_proj,
        q_positions,
        kv_positions,
        attention_mask,
        causal=causal,
        sliding_window=sliding_window,
        q_offset=q_offset,
    ):
        return relative_bias_attention_xla(
            query=query,
            key=key,
            value=value,
            rel_states=rel_states,
            rel_proj=rel_proj,
            softmax_aux=softmax_aux,
            q_segment_ids=q_segment_ids,
            kv_segment_ids=kv_segment_ids,
            q_positions=q_positions,
            kv_positions=kv_positions,
            attention_mask=attention_mask,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=sliding_window,
            precision=precision,
            q_chunk_size=q_chunk_size,
            kv_chunk_size=kv_chunk_size,
            q_offset=q_offset,
        )

    bsz, q_len, num_q_heads, head_dim = query.shape
    kv_len = key.shape[1]
    num_kv_heads = key.shape[2]
    scale = float(head_dim**-0.5) if softmax_scale is None else float(softmax_scale)
    out_dtype = query.dtype
    matmul_dtype = jnp.promote_types(query.dtype, key.dtype)
    prec = _resolve_matmul_precision(matmul_dtype, precision)

    window = normalize_sliding_window(sliding_window)
    w_left = window[0] if window is not None else None
    w_total = (w_left + 1) if w_left is not None else (q_offset + q_len)

    has_rel = rel_states is not None and rel_proj is not None
    rel_extent = int(rel_proj.shape[1]) if has_rel else 0
    w_near = min(w_total, rel_extent) if has_rel else 0
    has_far = (w_total > w_near) and (w_near < q_offset + q_len)

    halo_blocks = q_offset // _BLOCK
    l_q_pad = _round_up(q_len, _BLOCK)
    l_kv_pad = _round_up(kv_len, _BLOCK)
    d_pad = _round_up(head_dim, _BLOCK)
    pad_q = l_q_pad - q_len
    pad_kv = l_kv_pad - kv_len
    pad_d = d_pad - head_dim

    # BTHD -> BHTD padded
    q_bhtd = query.transpose(0, 2, 1, 3).astype(matmul_dtype)
    k_bhtd = key.transpose(0, 2, 1, 3).astype(matmul_dtype)
    v_bhtd = value.transpose(0, 2, 1, 3).astype(matmul_dtype)
    q_p = jnp.pad(q_bhtd, ((0, 0), (0, 0), (0, pad_q), (0, pad_d))) if (pad_q > 0 or pad_d > 0) else q_bhtd
    if pad_kv > 0 or pad_d > 0:
        k_p = jnp.pad(k_bhtd, ((0, 0), (0, 0), (0, pad_kv), (0, pad_d)))
        v_p = jnp.pad(v_bhtd, ((0, 0), (0, 0), (0, pad_kv), (0, pad_d)))
    else:
        k_p, v_p = k_bhtd, v_bhtd

    # Segment IDs (padding tail marked -1 for Q and -2 for Splash KV so padded tokens never match)
    has_seg = (q_segment_ids is not None) or (kv_segment_ids is not None) or (pad_q > 0) or (pad_kv > 0)
    if has_seg:
        qs_raw = jnp.zeros((bsz, q_len), dtype=jnp.int32) if q_segment_ids is None else q_segment_ids.astype(jnp.int32)
        if kv_segment_ids is None:
            kvs_raw = qs_raw if kv_len == q_len else jnp.zeros((bsz, kv_len), dtype=jnp.int32)
        else:
            kvs_raw = kv_segment_ids.astype(jnp.int32)
        qs_pad = jnp.pad(qs_raw, ((0, 0), (0, pad_q)), constant_values=-1) if pad_q > 0 else qs_raw
        kvs_pad = jnp.pad(kvs_raw, ((0, 0), (0, pad_kv)), constant_values=-1) if pad_kv > 0 else kvs_raw
        q_seg_near = jax.lax.broadcast_in_dim(qs_pad, (bsz, _NUM_SUBLANES, l_q_pad), (0, 2))  # [B, 8, L_q_pad]
        kv_seg_near = jax.lax.broadcast_in_dim(kvs_pad, (bsz, _NUM_SUBLANES, l_kv_pad), (0, 2))  # [B, 8, L_kv_pad]
        # SplashAttention checks equality only (not >= 0), so map negative KV IDs to -2 and negative Q IDs to -1.
        q_seg_splash = jnp.where(qs_pad < 0, jnp.asarray(-1, dtype=jnp.int32), qs_pad)
        kv_seg_splash = jnp.where(kvs_pad < 0, jnp.asarray(-2, dtype=jnp.int32), kvs_pad)
    else:
        q_seg_near = kv_seg_near = q_seg_splash = kv_seg_splash = None

    # Normalize sinks outside custom_vjp so autodiff reduces back to any caller rank (1D/2D/3D/4D).
    sinks_5d = normalize_sinks_bthd(softmax_aux, bsz, q_len, num_q_heads, num_kv_heads)
    if sinks_5d is not None:
        num_sinks = sinks_5d.shape[-1]
        sinks_4d = sinks_5d.reshape(bsz, num_q_heads, q_len, num_sinks)
        sinks_4d_p = jnp.pad(sinks_4d, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else sinks_4d
    else:
        sinks_4d_p = None

    # Prepare relative-bias inputs if present
    if has_rel:
        assert rel_states is not None and rel_proj is not None
        d_rel = int(rel_proj.shape[0])
        d_rel_pad8 = _round_up(d_rel, 8)
        n_rel_chunks = math.ceil(rel_extent / _BLOCK)
        near_block = _select_near_tile_size(l_q_pad, l_kv_pad, q_offset, n_rel_chunks, w_near)
        near_halo_blocks = q_offset // near_block
        n_kv_near_blocks = l_kv_pad // near_block
        n_steps = min((w_near + near_block - 2) // near_block + 1, n_kv_near_blocks)
        rel_dtype = rel_states.dtype

        # [B, Q, Hq, d_rel] -> [B, Hq, d_rel_pad8, L_q_pad]
        rs_t = rel_states.transpose(0, 2, 3, 1)
        rs_t = jnp.pad(rs_t, ((0, 0), (0, 0), (0, d_rel_pad8 - d_rel), (0, pad_q)))
        if near_block > _BLOCK:
            r_alloc = n_rel_chunks * _BLOCK
            rp_arg_in = jnp.pad(
                rel_proj.astype(rel_dtype),
                ((0, d_rel_pad8 - d_rel), (0, r_alloc - rel_extent)),
            )
        else:
            n_alloc = max(n_rel_chunks, n_steps)
            r_alloc = n_alloc * _BLOCK
            # [d_rel, R] -> [n_steps, d_rel_pad8, 128] (slice first n_steps chunks; padding cols beyond R are 0)
            rp_pad = jnp.pad(
                rel_proj.astype(rel_dtype),
                ((0, d_rel_pad8 - d_rel), (0, r_alloc - rel_extent)),
            )
            rp_arg_in = rp_pad.reshape(d_rel_pad8, n_alloc, _BLOCK).transpose(1, 0, 2)[:n_steps]
    else:
        d_rel = d_rel_pad8 = n_rel_chunks = n_steps = 0
        near_block = _BLOCK
        near_halo_blocks = halo_blocks
        rs_t = rp_arg_in = None

    far_bundle = (
        _build_far_splash_bundle(
            num_q_heads=num_q_heads,
            l_q_pad=l_q_pad,
            l_kv_pad=l_kv_pad,
            d_pad=d_pad,
            w_left=w_left,
            w_near=w_near,
            q_offset=q_offset,
            fwd_params=fwd_params,
            bwd_params=bwd_params,
        )
        if has_far
        else None
    )

    def _compute_fwd(q_arg, k_arg, v_arg, rs_arg, rp_arg, sinks_arg, qseg_n, kvseg_n, qseg_s, kvseg_s, far_mis):
        if sinks_arg is not None:
            sink_eff_2d = jax.scipy.special.logsumexp(sinks_arg, axis=-1)  # [B, Hq, L_q_pad]
            sink_eff_3d = sink_eff_2d[:, :, None, :]  # [B, Hq, 1, L_q_pad]
        else:
            sink_eff_2d = sink_eff_3d = None

        if has_rel:
            if near_block > _BLOCK:
                o_near, lse_near = _near_rel_bias_fwd_wide(
                    q_arg,
                    k_arg,
                    v_arg,
                    rs_arg,
                    rp_arg,
                    sink_eff_3d,
                    qseg_n,
                    kvseg_n,
                    block_size=near_block,
                    softmax_scale=scale,
                    w_near=w_near,
                    n_steps=n_steps,
                    n_rel_chunks=n_rel_chunks,
                    prec=prec,
                    halo_blocks=near_halo_blocks,
                )
            else:
                o_near, lse_near = _near_rel_bias_fwd(
                    q_arg,
                    k_arg,
                    v_arg,
                    rs_arg,
                    rp_arg,
                    sink_eff_3d,
                    qseg_n,
                    kvseg_n,
                    softmax_scale=scale,
                    w_near=w_near,
                    n_steps=n_steps,
                    prec=prec,
                    halo_blocks=near_halo_blocks,
                )
        else:
            o_near = lse_near = None

        if has_far:
            assert far_bundle is not None and far_mis is not None
            bs, mf, _ = far_bundle
            fwd_mi, _, _ = far_mis
            q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
            o_far, lse_far = _run_splash_far_fwd(q_s, k_arg, v_arg, qseg_s, kvseg_s, fwd_mi, bs, mf)
        else:
            o_far = lse_far = None

        if has_rel and has_far:
            o_tot, lse_safe, has_any = _merge_two_streams(o_far, lse_far, o_near, lse_near, matmul_dtype)
        elif has_rel:
            assert o_near is not None and lse_near is not None
            has_any = lse_near > jnp.asarray(_VALID_LSE_THRESH, dtype=jnp.float32)
            o_tot = o_near
            lse_safe = jnp.where(has_any, lse_near, jnp.asarray(_MASK_MIN, dtype=jnp.float32))
        else:
            assert o_far is not None and lse_far is not None
            if sink_eff_2d is not None:
                o_tot, lse_safe, has_any = _merge_two_streams(
                    o_far,
                    lse_far,
                    jnp.zeros_like(o_far),
                    sink_eff_2d,
                    matmul_dtype,
                )
            else:
                has_any = jnp.isfinite(lse_far) & (lse_far > jnp.asarray(_VALID_LSE_THRESH, dtype=jnp.float32))
                o_tot = jnp.where(has_any[..., None], o_far, jnp.zeros_like(o_far))
                lse_safe = jnp.where(has_any, lse_far, jnp.asarray(_MASK_MIN, dtype=jnp.float32))
        return o_tot, lse_safe, has_any

    @jax.custom_vjp
    def _tpu_vjp(q_arg, k_arg, v_arg, rs_arg, rp_arg, sinks_arg, qseg_n, kvseg_n, qseg_s, kvseg_s, far_mis):
        o_tot, _, _ = _compute_fwd(
            q_arg, k_arg, v_arg, rs_arg, rp_arg, sinks_arg, qseg_n, kvseg_n, qseg_s, kvseg_s, far_mis
        )
        return o_tot

    def _tpu_vjp_fwd(q_arg, k_arg, v_arg, rs_arg, rp_arg, sinks_arg, qseg_n, kvseg_n, qseg_s, kvseg_s, far_mis):
        o_tot, lse_safe, has_any = _compute_fwd(
            q_arg, k_arg, v_arg, rs_arg, rp_arg, sinks_arg, qseg_n, kvseg_n, qseg_s, kvseg_s, far_mis
        )
        return o_tot, (
            q_arg,
            k_arg,
            v_arg,
            rs_arg,
            rp_arg,
            sinks_arg,
            qseg_n,
            kvseg_n,
            qseg_s,
            kvseg_s,
            o_tot,
            lse_safe,
            has_any,
            far_mis,
        )

    def _tpu_vjp_bwd(res, do_arg):
        (
            q_arg,
            k_arg,
            v_arg,
            rs_arg,
            rp_arg,
            sinks_arg,
            qseg_n,
            kvseg_n,
            qseg_s,
            kvseg_s,
            o_tot,
            lse_safe,
            has_any,
            far_mis,
        ) = res
        do_m = do_arg.astype(matmul_dtype)
        di_2d = jnp.sum(o_tot.astype(jnp.float32) * do_arg.astype(jnp.float32), axis=-1)

        dq_acc = jnp.zeros_like(q_arg, dtype=jnp.float32)
        dk_acc = jnp.zeros_like(k_arg, dtype=jnp.float32)
        dv_acc = jnp.zeros_like(v_arg, dtype=jnp.float32)
        d_rs = None
        d_rp = None

        if has_rel:
            if near_block > _BLOCK:
                dq_n, dk_n, dv_n, d_rs, d_rp = near_rel_bias_bwd_wide(
                    q_arg,
                    k_arg,
                    v_arg,
                    rs_arg,
                    rp_arg,
                    qseg_n,
                    kvseg_n,
                    lse_safe[:, :, None, :],
                    do_m,
                    di_2d[:, :, None, :],
                    block_size=near_block,
                    softmax_scale=scale,
                    w_near=w_near,
                    n_steps=n_steps,
                    n_rel_chunks=n_rel_chunks,
                    prec=prec,
                    halo_blocks=near_halo_blocks,
                )
            else:
                dq_n, dk_n, dv_n, d_rs, d_rp = near_rel_bias_bwd(
                    q_arg,
                    k_arg,
                    v_arg,
                    rs_arg,
                    rp_arg,
                    qseg_n,
                    kvseg_n,
                    lse_safe[:, :, None, :],
                    do_m,
                    di_2d[:, :, None, :],
                    softmax_scale=scale,
                    w_near=w_near,
                    n_steps=n_steps,
                    n_rel_chunks=n_rel_chunks,
                    prec=prec,
                    halo_blocks=near_halo_blocks,
                )
            dq_acc = dq_acc + dq_n
            dk_acc = dk_acc + dk_n
            dv_acc = dv_acc + dv_n

        if has_far:
            assert far_bundle is not None and far_mis is not None
            bs, mf, _ = far_bundle
            _, dq_mi, dkv_mi = far_mis
            q_s = (q_arg * jnp.asarray(scale, dtype=q_arg.dtype)).astype(q_arg.dtype)
            lse_splash = jnp.where(has_any, lse_safe, jnp.asarray(0.0, dtype=jnp.float32))
            dq_f_s, dk_f, dv_f = _run_splash_far_bwd(
                q_s, k_arg, v_arg, qseg_s, kvseg_s, lse_splash, do_m, di_2d, dq_mi, dkv_mi, bs, mf
            )
            dq_acc = dq_acc + dq_f_s.astype(jnp.float32) * jnp.asarray(scale, dtype=jnp.float32)
            dk_acc = dk_acc + dk_f.astype(jnp.float32)
            dv_acc = dv_acc + dv_f.astype(jnp.float32)

        if sinks_arg is not None:
            p_sink = jnp.where(
                has_any[..., None],
                jnp.exp(jnp.where(has_any[..., None], sinks_arg - lse_safe[..., None], -100.0)),
                0.0,
            )
            d_sinks = (-p_sink * di_2d[..., None]).astype(sinks_arg.dtype)
        else:
            d_sinks = None

        return (
            dq_acc.astype(q_arg.dtype),
            dk_acc.astype(k_arg.dtype),
            dv_acc.astype(v_arg.dtype),
            d_rs,
            d_rp.astype(rp_arg.dtype) if d_rp is not None else None,
            d_sinks,
            None,
            None,
            None,
            None,
            None,
        )

    _tpu_vjp.defvjp(_tpu_vjp_fwd, _tpu_vjp_bwd)
    far_mis = far_bundle[2] if far_bundle is not None else None
    out_p = _tpu_vjp(
        q_p,
        k_p,
        v_p,
        rs_t,
        rp_arg_in,
        sinks_4d_p,
        q_seg_near,
        kv_seg_near,
        q_seg_splash,
        kv_seg_splash,
        far_mis,
    )
    return out_p[:, :, :q_len, :head_dim].transpose(0, 2, 1, 3).astype(out_dtype)
