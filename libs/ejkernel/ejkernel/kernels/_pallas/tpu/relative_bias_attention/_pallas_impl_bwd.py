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

"""Backward TPU Pallas kernels for the near-window relative-position-bias region.

Given the joint forward statistics ``(lse_tot, D = <O_tot, dO>)`` (including
sinks and any far-stream SplashAttention contribution), computes exact
``(dQ_near, dK_near, dV_near, d_rel_states, d_rel_proj)`` over the
``O(L * W_near)`` near-window region ``0 <= q - k < W_near`` in two TPU Pallas
passes:

1. **dQ + d_rel_states + d_rel_proj pass** (``_near_rel_bwd_dq_kernel``):
   Walks each Q-block's ``n_steps`` near KV blocks (`k_b = q_b - s`),
   recomputes ``(P, dS)`` in VMEM, accumulates ``dQ``, applies the exact
   128-lane involution adjoint ``(r - c) & 127`` to reconstruct completed
   128-wide chunks of ``d_rel_logits``, and contracts them immediately via MXU
   matmuls into ``d_rel_states`` and stationary VMEM ``d_rel_proj_acc``.
2. **dK + dV pass** (``_near_rel_bwd_dkv_kernel``):
   Groups directly by KV head (``B, Hkv, n_kv_blocks``) with stationary
   ``(K, V)`` in VMEM across ``n_steps * G`` steps so GQA requires zero
   ``[B, Hq, L, D]`` HBM intermediate buffers.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jaxtyping import Array

_BLOCK = 128
_NUM_SUBLANES = 8
_TRANS_B = (((1,), (1,)), ((), ()))
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_MAX_WIDE_REL_SCRATCH_BYTES = 4 * 1024 * 1024


def _choose_q_splits(n_blocks: int, max_splits: int = 8) -> int:
    """Pick the largest divisor of ``n_blocks`` not exceeding ``max_splits``."""
    for s in range(min(max_splits, n_blocks), 0, -1):
        if n_blocks % s == 0:
            return s
    return 1


def _select_near_tile_size(
    l_q_pad: int,
    l_kv_pad: int,
    q_offset: int,
    n_rel_chunks: int,
    w_near: int,
) -> int:
    """Pick the largest square near-window Pallas tile (512, 256, or 128) that fits VMEM and alignment."""
    for cand, min_w in ((512, 256), (256, 128)):
        if (
            l_q_pad % cand == 0
            and l_kv_pad % cand == 0
            and q_offset % cand == 0
            and w_near >= min_w
            and n_rel_chunks * cand * _BLOCK * 4 <= _MAX_WIDE_REL_SCRATCH_BYTES
        ):
            return cand
    return _BLOCK


def _toeplitz_rel_bias(
    prev_rel: Array,
    cur_rel: Array,
    lane_idx: Array,
    r_ge_c: Array,
) -> Array:
    """Gather ``[128, 128]`` relative bias from two adjacent 128-wide chunks via single-cycle lane permute."""
    hi = jnp.take_along_axis(cur_rel, lane_idx, axis=1, mode="promise_in_bounds")
    lo = jnp.take_along_axis(prev_rel, lane_idx, axis=1, mode="promise_in_bounds")
    return jnp.where(r_ge_c, hi, lo)


def _gather_wide_rel_bias(
    rel_all_scr,
    s: Array,
    *,
    n_sub: int,
    n_rel_chunks: int,
    group_idx: int | None = None,
) -> Array:
    """Assemble a ``[block_size, block_size]`` Toeplitz bias tile from VMEM-resident 128-wide chunks."""
    rows128 = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
    cols128 = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
    lane_idx = (rows128 - cols128) & (_BLOCK - 1)
    r_ge_c = rows128 >= cols128
    zeros128 = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)

    col_strips = []
    for ck in range(n_sub):
        row_tiles = []
        for rq in range(n_sub):
            db = s * n_sub + rq - ck
            r0, r1 = rq * _BLOCK, (rq + 1) * _BLOCK
            hi_i = jnp.clip(db, 0, n_rel_chunks - 1)
            lo_i = jnp.clip(db - 1, 0, n_rel_chunks - 1)
            if group_idx is None:
                hi_c = rel_all_scr[hi_i, r0:r1, :]
                lo_c = rel_all_scr[lo_i, r0:r1, :]
            else:
                hi_c = rel_all_scr[group_idx, hi_i, r0:r1, :]
                lo_c = rel_all_scr[group_idx, lo_i, r0:r1, :]
            hi_v = jnp.where((db >= 0) & (db < n_rel_chunks), hi_c, zeros128)
            lo_v = jnp.where((db - 1 >= 0) & (db - 1 < n_rel_chunks), lo_c, zeros128)
            row_tiles.append(_toeplitz_rel_bias(lo_v, hi_v, lane_idx, r_ge_c))
        col_strips.append(jnp.concatenate(row_tiles, axis=0) if n_sub > 1 else row_tiles[0])
    return jnp.concatenate(col_strips, axis=1) if n_sub > 1 else col_strips[0]


def _near_rel_bwd_dq_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    lse_ref,
    di_ref,
    rel_states_ref,
    rel_proj_ref,
    q_seg_ref,
    kv_seg_ref,
    dq_out_ref,
    d_rel_states_out_ref,
    d_rel_proj_out_ref,
    dq_scr,
    d_rel_states_scr,
    d_rel_proj_scr,
    prev_rel_scr,
    prev_d_hi_scr,
    d_lo_scr,
    cur_d_hi_scr,
    *,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    n_q_per_split: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Pallas TPU kernel computing ``dQ``, ``d_rel_states``, and partial ``d_rel_proj``."""
    qs = pl.program_id(2)
    step = pl.program_id(3)
    q_local = jax.lax.div(step, n_steps)
    s = jax.lax.rem(step, n_steps)
    qb = qs * n_q_per_split + q_local
    total_steps = n_q_per_split * n_steps

    @pl.when(step == 0)
    def _init_split():
        d_rel_proj_scr[...] = jnp.zeros(d_rel_proj_scr.shape, jnp.float32)

    @pl.when(s == 0)
    def _init_q_block():
        dq_scr[...] = jnp.zeros(dq_scr.shape, jnp.float32)
        d_rel_states_scr[...] = jnp.zeros(d_rel_states_scr.shape, jnp.float32)
        prev_rel_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)
        prev_d_hi_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)

    rel_states_blk = rel_states_ref[...]  # [d_rel_pad8, 128]
    rows = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
    lane_idx = (rows - cols) & (_BLOCK - 1)
    r_ge_c = rows >= cols
    d_le_r = cols <= rows

    @pl.when(qb + halo_blocks < s)
    def _inactive_step():
        d_lo_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)
        cur_d_hi_scr[...] = jnp.zeros((_BLOCK, _BLOCK), jnp.float32)

    @pl.when(qb + halo_blocks >= s)
    def _active_step():
        q_blk = q_ref[...]
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        do_blk = do_ref[...]
        lse_blk = jnp.expand_dims(lse_ref[0], -1)  # [128, 1]
        di_blk = jnp.expand_dims(di_ref[0], -1)  # [128, 1]

        rp_cur = rel_proj_ref[s]  # [d_rel_pad8, 128]
        cur_rel = jax.lax.dot_general(
            rel_states_blk,
            rp_cur,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        bias_s = _toeplitz_rel_bias(prev_rel_scr[...], cur_rel, lane_idx, r_ge_c)
        prev_rel_scr[...] = cur_rel

        logits = (
            jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
            * softmax_scale
            + bias_s
        )
        dist = s * _BLOCK + rows - cols
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (_BLOCK, _BLOCK), (0,))
            kv_seg = kv_seg_ref[:1, :]  # [1, 128]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        p = jnp.where(valid, jnp.exp2(jnp.where(valid, (logits - lse_blk) * _LOG2E, -100.0)), 0.0)
        dp = jax.lax.dot_general(do_blk, v_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
        ds = p * (dp - di_blk)
        ds_scaled = ds * softmax_scale

        dq_scr[...] = dq_scr[...] + jax.lax.dot_general(
            ds_scaled.astype(k_blk.dtype),
            k_blk,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        # Exact involution adjoint: ds_perm[r, d] = ds[r, (r - d) & 127].
        ds_perm = jnp.take_along_axis(ds, lane_idx, axis=1, mode="promise_in_bounds")
        d_lo_scr[...] = jnp.where(d_le_r, 0.0, ds_perm)
        cur_d_hi_scr[...] = jnp.where(d_le_r, ds_perm, 0.0)

    @pl.when(s >= 1)
    def _flush_prev_chunk():
        prev_s = jnp.maximum(s - 1, 0)
        d_chunk = prev_d_hi_scr[...] + d_lo_scr[...]
        rp_prev = rel_proj_ref[prev_s]
        d_rel_states_scr[...] = d_rel_states_scr[...] + jax.lax.dot_general(
            rp_prev,
            d_chunk.astype(rp_prev.dtype),
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        d_rel_proj_scr[prev_s] = d_rel_proj_scr[prev_s] + jax.lax.dot_general(
            rel_states_blk,
            d_chunk.astype(rel_states_blk.dtype),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )

    prev_d_hi_scr[...] = cur_d_hi_scr[...]

    @pl.when(s == n_steps - 1)
    def _finish_q_block():
        if n_steps - 1 < n_rel_chunks:
            last_s = n_steps - 1
            d_chunk_last = prev_d_hi_scr[...]
            rp_last = rel_proj_ref[last_s]
            d_rel_states_scr[...] = d_rel_states_scr[...] + jax.lax.dot_general(
                rp_last,
                d_chunk_last.astype(rp_last.dtype),
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
                precision=prec,
            )
            d_rel_proj_scr[last_s] = d_rel_proj_scr[last_s] + jax.lax.dot_general(
                rel_states_blk,
                d_chunk_last.astype(rel_states_blk.dtype),
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
                precision=prec,
            )
        dq_out_ref[...] = dq_scr[...].astype(dq_out_ref.dtype)
        d_rel_states_out_ref[...] = d_rel_states_scr[...].astype(d_rel_states_out_ref.dtype)

    @pl.when(step == total_steps - 1)
    def _finish_split():
        d_rel_proj_out_ref[...] = d_rel_proj_scr[...]


def _near_rel_bwd_dkv_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    lse_ref,
    di_ref,
    rel_states_ref,
    rel_proj_ref,
    q_seg_ref,
    kv_seg_ref,
    dk_out_ref,
    dv_out_ref,
    dk_scr,
    dv_scr,
    *,
    softmax_scale: float,
    w_near: int,
    n_q_blocks: int,
    n_steps: int,
    num_groups: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Pallas TPU kernel computing ``dK`` and ``dV`` grouped by KV head."""
    kb = pl.program_id(2)
    idx = pl.program_id(3)
    s = jax.lax.div(idx, num_groups)
    total_inner = n_steps * num_groups
    qb = kb - halo_blocks + s

    @pl.when(idx == 0)
    def _init_kv():
        dk_scr[...] = jnp.zeros(dk_scr.shape, jnp.float32)
        dv_scr[...] = jnp.zeros(dv_scr.shape, jnp.float32)

    @pl.when((qb >= 0) & (qb < n_q_blocks))
    def _active_step():
        q_blk = q_ref[...]
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        do_blk = do_ref[...]
        lse_blk = jnp.expand_dims(lse_ref[0], -1)
        di_blk = jnp.expand_dims(di_ref[0], -1)
        rel_states_blk = rel_states_ref[...]

        rows = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
        cols = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
        lane_idx = (rows - cols) & (_BLOCK - 1)
        r_ge_c = rows >= cols

        rp_cur = rel_proj_ref[s]
        rp_prev = rel_proj_ref[jnp.maximum(s - 1, 0)]
        cur_rel = jax.lax.dot_general(
            rel_states_blk,
            rp_cur,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        prev_rel_raw = jax.lax.dot_general(
            rel_states_blk,
            rp_prev,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        prev_rel = jnp.where(s > 0, prev_rel_raw, 0.0)
        bias_s = _toeplitz_rel_bias(prev_rel, cur_rel, lane_idx, r_ge_c)

        logits = (
            jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
            * softmax_scale
            + bias_s
        )
        dist = s * _BLOCK + rows - cols
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (_BLOCK, _BLOCK), (0,))
            kv_seg = kv_seg_ref[:1, :]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        p = jnp.where(valid, jnp.exp2(jnp.where(valid, (logits - lse_blk) * _LOG2E, -100.0)), 0.0)
        dp = jax.lax.dot_general(do_blk, v_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
        ds = p * (dp - di_blk)
        ds_scaled = ds * softmax_scale

        dv_scr[...] = dv_scr[...] + jax.lax.dot_general(
            p.astype(do_blk.dtype),
            do_blk,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        dk_scr[...] = dk_scr[...] + jax.lax.dot_general(
            ds_scaled.astype(q_blk.dtype),
            q_blk,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )

    @pl.when(idx == total_inner - 1)
    def _finish_kv():
        dk_out_ref[...] = dk_scr[...].astype(dk_out_ref.dtype)
        dv_out_ref[...] = dv_scr[...].astype(dv_out_ref.dtype)


def near_rel_bias_bwd(
    q_p: Array,
    k_p: Array,
    v_p: Array,
    rel_states_t: Array,
    rel_proj_chunks: Array,
    q_seg_p: Array | None,
    kv_seg_p: Array | None,
    lse_p: Array,
    do_p: Array,
    di_p: Array,
    *,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    prec: jax.lax.Precision,
    halo_blocks: int = 0,
) -> tuple[Array, Array, Array, Array, Array]:
    """Run the TPU Pallas near-window backward passes for ``dQ, dK, dV, d_rel_states, d_rel_proj``."""
    bsz, num_q_heads, l_q_pad, d_pad = q_p.shape
    num_kv_heads = k_p.shape[1]
    l_kv_pad = k_p.shape[2]
    num_groups = num_q_heads // num_kv_heads
    d_rel_pad8 = rel_states_t.shape[2]
    n_q_blocks = l_q_pad // _BLOCK
    n_kv_blocks = l_kv_pad // _BLOCK

    # --- Pass 1: dQ, d_rel_states, partial d_rel_proj ---
    num_q_splits = _choose_q_splits(n_q_blocks, max_splits=8)
    n_q_per_split = n_q_blocks // num_q_splits
    dq_grid = (bsz, num_q_heads, num_q_splits, n_q_per_split * n_steps)

    def _qb_of(qs, step):
        return qs * n_q_per_split + jax.lax.div(step, n_steps)

    def _kb_of(qs, step):
        return jnp.maximum(_qb_of(qs, step) + halo_blocks - jax.lax.rem(step, n_steps), 0)

    def _q_map(b, h, qs, step):
        return (b, h, _qb_of(qs, step), 0)

    def _k_map(b, h, qs, step):
        return (b, jax.lax.div(h, num_groups), _kb_of(qs, step), 0)

    def _lse_map(b, h, qs, step):
        return (b, h, 0, _qb_of(qs, step))

    def _rs_map(b, h, qs, step):
        return (b, h, 0, _qb_of(qs, step))

    def _rp_map(b, h, qs, step):
        del b, h, qs, step
        return (0, 0, 0)

    q_seg_spec_dq = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, h, qs, step: (b, 0, _qb_of(qs, step)))
        if q_seg_p is not None
        else None
    )
    kv_seg_spec_dq = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, h, qs, step: (b, 0, _kb_of(qs, step)))
        if kv_seg_p is not None
        else None
    )

    dq_p, d_rel_states_t, d_rel_proj_partial = pl.pallas_call(
        functools.partial(
            _near_rel_bwd_dq_kernel,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_steps=n_steps,
            n_rel_chunks=n_rel_chunks,
            n_q_per_split=n_q_per_split,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=dq_grid,
        in_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _q_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _q_map),
            pl.BlockSpec((None, None, 1, _BLOCK), _lse_map),
            pl.BlockSpec((None, None, 1, _BLOCK), _lse_map),
            pl.BlockSpec((None, None, d_rel_pad8, _BLOCK), _rs_map),
            pl.BlockSpec((n_steps, d_rel_pad8, _BLOCK), _rp_map),
            q_seg_spec_dq,
            kv_seg_spec_dq,
        ],
        out_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _q_map),
            pl.BlockSpec((None, None, d_rel_pad8, _BLOCK), _rs_map),
            pl.BlockSpec((None, None, None, n_steps, d_rel_pad8, _BLOCK), lambda b, h, qs, step: (b, h, qs, 0, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, num_q_heads, l_q_pad, d_pad), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_q_heads, d_rel_pad8, l_q_pad), rel_states_t.dtype),
            jax.ShapeDtypeStruct((bsz, num_q_heads, num_q_splits, n_steps, d_rel_pad8, _BLOCK), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((_BLOCK, d_pad), jnp.float32),
            pltpu.VMEM((d_rel_pad8, _BLOCK), jnp.float32),
            pltpu.VMEM((n_steps, d_rel_pad8, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
            pltpu.VMEM((_BLOCK, _BLOCK), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_p, k_p, v_p, do_p, lse_p, di_p, rel_states_t, rel_proj_chunks, q_seg_p, kv_seg_p)

    d_rel_proj_chunks = jnp.sum(d_rel_proj_partial, axis=(0, 1, 2))  # [n_steps, d_rel_pad8, 128]

    # --- Pass 2: dK, dV (grouped by KV head) ---
    dkv_grid = (bsz, num_kv_heads, n_kv_blocks, n_steps * num_groups)

    def _dkv_h(hkv, idx):
        return hkv * num_groups + jax.lax.rem(idx, num_groups)

    def _dkv_qb(kb, idx):
        return jnp.clip(kb - halo_blocks + jax.lax.div(idx, num_groups), 0, n_q_blocks - 1)

    def _dkv_q_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), _dkv_qb(kb, idx), 0)

    def _dkv_k_map(b, hkv, kb, idx):
        del idx
        return (b, hkv, kb, 0)

    def _dkv_lse_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), 0, _dkv_qb(kb, idx))

    def _dkv_rs_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), 0, _dkv_qb(kb, idx))

    q_seg_spec_dkv = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, hkv, kb, idx: (b, 0, _dkv_qb(kb, idx)))
        if q_seg_p is not None
        else None
    )
    kv_seg_spec_dkv = (
        pl.BlockSpec((None, _NUM_SUBLANES, _BLOCK), lambda b, hkv, kb, idx: (b, 0, kb)) if kv_seg_p is not None else None
    )

    dk_p, dv_p = pl.pallas_call(
        functools.partial(
            _near_rel_bwd_dkv_kernel,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_q_blocks=n_q_blocks,
            n_steps=n_steps,
            num_groups=num_groups,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=dkv_grid,
        in_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_q_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_q_map),
            pl.BlockSpec((None, None, 1, _BLOCK), _dkv_lse_map),
            pl.BlockSpec((None, None, 1, _BLOCK), _dkv_lse_map),
            pl.BlockSpec((None, None, d_rel_pad8, _BLOCK), _dkv_rs_map),
            pl.BlockSpec((n_steps, d_rel_pad8, _BLOCK), _rp_map),
            q_seg_spec_dkv,
            kv_seg_spec_dkv,
        ],
        out_specs=[
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, _BLOCK, d_pad), _dkv_k_map),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, num_kv_heads, l_kv_pad, d_pad), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_kv_heads, l_kv_pad, d_pad), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((_BLOCK, d_pad), jnp.float32),
            pltpu.VMEM((_BLOCK, d_pad), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_p, k_p, v_p, do_p, lse_p, di_p, rel_states_t, rel_proj_chunks, q_seg_p, kv_seg_p)

    return dq_p, dk_p, dv_p, d_rel_states_t, d_rel_proj_chunks


def _near_rel_bwd_dq_wide_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    lse_ref,
    di_ref,
    rel_states_ref,
    rel_proj_ref,
    q_seg_ref,
    kv_seg_ref,
    dq_out_ref,
    d_rel_states_out_ref,
    d_rel_proj_out_ref,
    dq_scr,
    d_rel_states_scr,
    d_rel_proj_scr,
    rel_all_scr,
    d_rel_all_scr,
    *,
    block_size: int,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    n_q_per_split: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Wide-tile (256/512) Pallas TPU backward kernel for ``dQ``, ``d_rel_states``, and partial ``d_rel_proj``."""
    n_sub = block_size // _BLOCK
    qs = pl.program_id(2)
    step = pl.program_id(3)
    q_local = jax.lax.div(step, n_steps)
    s = jax.lax.rem(step, n_steps)
    qb = qs * n_q_per_split + q_local
    total_steps = n_q_per_split * n_steps

    @pl.when(step == 0)
    def _init_split():
        d_rel_proj_scr[...] = jnp.zeros(d_rel_proj_scr.shape, jnp.float32)

    @pl.when(s == 0)
    def _init_q_block():
        dq_scr[...] = jnp.zeros(dq_scr.shape, jnp.float32)
        d_rel_states_scr[...] = jnp.zeros(d_rel_states_scr.shape, jnp.float32)
        d_rel_all_scr[...] = jnp.zeros(d_rel_all_scr.shape, jnp.float32)
        rs_blk = rel_states_ref[...]  # [d_rel_pad8, block_size]
        rp_full = rel_proj_ref[...]  # [d_rel_pad8, n_rel_chunks * 128]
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
            rel_all_scr[ci] = rel_flat[:, ci * _BLOCK : (ci + 1) * _BLOCK]

    @pl.when(qb + halo_blocks >= s)
    def _active_step():
        q_blk = q_ref[...]
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        do_blk = do_ref[...]
        lse_log2 = jax.lax.broadcast_in_dim(lse_ref[0] * _LOG2E, (block_size, block_size), (0,))
        di_blk = jax.lax.broadcast_in_dim(di_ref[0], (block_size, block_size), (0,))

        bias_log2 = _gather_wide_rel_bias(rel_all_scr, s, n_sub=n_sub, n_rel_chunks=n_rel_chunks)
        logits_log2 = (
            jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
            * (softmax_scale * _LOG2E)
            + bias_log2
        )
        rows_q = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 0)
        cols_k = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 1)
        dist = s * block_size + rows_q - cols_k
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (block_size, block_size), (0,))
            kv_seg = kv_seg_ref[:1, :]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        p = jnp.where(valid, jnp.exp2(jnp.where(valid, logits_log2 - lse_log2, -100.0)), 0.0)
        dp = jax.lax.dot_general(do_blk, v_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
        ds = p * (dp - di_blk)
        dq_scr[...] = dq_scr[...] + jax.lax.dot_general(
            (ds * softmax_scale).astype(k_blk.dtype),
            k_blk,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )

        rows128 = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 0)
        cols128 = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK, _BLOCK), 1)
        lane_idx = (rows128 - cols128) & (_BLOCK - 1)
        d_le_r = cols128 <= rows128
        for rq in range(n_sub):
            r0, r1 = rq * _BLOCK, (rq + 1) * _BLOCK
            for ck in range(n_sub):
                c0, c1 = ck * _BLOCK, (ck + 1) * _BLOCK
                db = s * n_sub + rq - ck
                ds_perm = jnp.take_along_axis(ds[r0:r1, c0:c1], lane_idx, axis=1, mode="promise_in_bounds")
                hi_idx = jnp.clip(db, 0, n_rel_chunks - 1)
                lo_idx = jnp.clip(db - 1, 0, n_rel_chunks - 1)
                d_hi = jnp.where((db >= 0) & (db < n_rel_chunks) & d_le_r, ds_perm, 0.0)
                d_lo = jnp.where((db - 1 >= 0) & (db - 1 < n_rel_chunks) & (~d_le_r), ds_perm, 0.0)
                d_rel_all_scr[hi_idx, r0:r1, :] = d_rel_all_scr[hi_idx, r0:r1, :] + d_hi
                d_rel_all_scr[lo_idx, r0:r1, :] = d_rel_all_scr[lo_idx, r0:r1, :] + d_lo

    @pl.when(s == n_steps - 1)
    def _finish_q_block():
        rs_blk = rel_states_ref[...]  # [d_rel_pad8, block_size]
        rp_full = rel_proj_ref[...]  # [d_rel_pad8, n_rel_chunks * 128]
        d_flat = (
            jnp.concatenate([d_rel_all_scr[ci] for ci in range(n_rel_chunks)], axis=1)
            if n_rel_chunks > 1
            else d_rel_all_scr[0]
        )
        d_rel_states_scr[...] = jax.lax.dot_general(
            rp_full,
            d_flat.astype(rp_full.dtype),
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        d_rel_proj_scr[...] = d_rel_proj_scr[...] + jax.lax.dot_general(
            rs_blk,
            d_flat.astype(rs_blk.dtype),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        dq_out_ref[...] = dq_scr[...].astype(dq_out_ref.dtype)
        d_rel_states_out_ref[...] = d_rel_states_scr[...].astype(d_rel_states_out_ref.dtype)

    @pl.when(step == total_steps - 1)
    def _finish_split():
        d_rel_proj_out_ref[...] = d_rel_proj_scr[...]


def _near_rel_bwd_dkv_wide_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    lse_ref,
    di_ref,
    rel_states_ref,
    rel_proj_ref,
    q_seg_ref,
    kv_seg_ref,
    dk_out_ref,
    dv_out_ref,
    dk_scr,
    dv_scr,
    rel_all_scr,
    *,
    block_size: int,
    softmax_scale: float,
    w_near: int,
    n_q_blocks: int,
    n_steps: int,
    num_groups: int,
    n_rel_chunks: int,
    halo_blocks: int,
    prec: jax.lax.Precision,
):
    """Wide-tile (256/512) Pallas TPU backward kernel for ``dK`` and ``dV`` grouped by KV head."""
    n_sub = block_size // _BLOCK
    kb = pl.program_id(2)
    idx = pl.program_id(3)
    s = jax.lax.div(idx, num_groups)
    total_inner = n_steps * num_groups
    qb = kb - halo_blocks + s

    @pl.when(idx == 0)
    def _init_kv():
        dk_scr[...] = jnp.zeros(dk_scr.shape, jnp.float32)
        dv_scr[...] = jnp.zeros(dv_scr.shape, jnp.float32)

    @pl.when((qb >= 0) & (qb < n_q_blocks))
    def _active_step():
        q_blk = q_ref[...]
        k_blk = k_ref[...]
        v_blk = v_ref[...]
        do_blk = do_ref[...]
        lse_log2 = jax.lax.broadcast_in_dim(lse_ref[0] * _LOG2E, (block_size, block_size), (0,))
        di_blk = jax.lax.broadcast_in_dim(di_ref[0], (block_size, block_size), (0,))
        rs_blk = rel_states_ref[...]
        rp_full = rel_proj_ref[...]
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
            rel_all_scr[ci] = rel_flat[:, ci * _BLOCK : (ci + 1) * _BLOCK]

        bias_log2 = _gather_wide_rel_bias(rel_all_scr, s, n_sub=n_sub, n_rel_chunks=n_rel_chunks)
        logits_log2 = (
            jax.lax.dot_general(q_blk, k_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
            * (softmax_scale * _LOG2E)
            + bias_log2
        )
        rows_q = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 0)
        cols_k = jax.lax.broadcasted_iota(jnp.int32, (block_size, block_size), 1)
        dist = s * block_size + rows_q - cols_k
        valid = (dist >= 0) & (dist < w_near)
        if q_seg_ref is not None and kv_seg_ref is not None:
            q_seg = jax.lax.broadcast_in_dim(q_seg_ref[0], (block_size, block_size), (0,))
            kv_seg = kv_seg_ref[:1, :]
            valid = valid & (q_seg >= 0) & (kv_seg >= 0) & (q_seg == kv_seg)

        p = jnp.where(valid, jnp.exp2(jnp.where(valid, logits_log2 - lse_log2, -100.0)), 0.0)
        dp = jax.lax.dot_general(do_blk, v_blk, _TRANS_B, preferred_element_type=jnp.float32, precision=prec)
        ds = p * (dp - di_blk)
        dv_scr[...] = dv_scr[...] + jax.lax.dot_general(
            p.astype(do_blk.dtype),
            do_blk,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )
        dk_scr[...] = dk_scr[...] + jax.lax.dot_general(
            (ds * softmax_scale).astype(q_blk.dtype),
            q_blk,
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
            precision=prec,
        )

    @pl.when(idx == total_inner - 1)
    def _finish_kv():
        dk_out_ref[...] = dk_scr[...].astype(dk_out_ref.dtype)
        dv_out_ref[...] = dv_scr[...].astype(dv_out_ref.dtype)


def near_rel_bias_bwd_wide(
    q_p: Array,
    k_p: Array,
    v_p: Array,
    rel_states_t: Array,
    rel_proj_full: Array,
    q_seg_p: Array | None,
    kv_seg_p: Array | None,
    lse_p: Array,
    do_p: Array,
    di_p: Array,
    *,
    block_size: int,
    softmax_scale: float,
    w_near: int,
    n_steps: int,
    n_rel_chunks: int,
    prec: jax.lax.Precision,
    halo_blocks: int = 0,
) -> tuple[Array, Array, Array, Array, Array]:
    """Run wide-tile (256/512) TPU Pallas backward passes for ``dQ, dK, dV, d_rel_states, d_rel_proj``."""
    bsz, num_q_heads, l_q_pad, d_pad = q_p.shape
    num_kv_heads = k_p.shape[1]
    l_kv_pad = k_p.shape[2]
    num_groups = num_q_heads // num_kv_heads
    d_rel_pad8, r_pad = rel_proj_full.shape
    n_q_blocks = l_q_pad // block_size
    n_kv_blocks = l_kv_pad // block_size

    # --- Pass 1: dQ, d_rel_states, partial d_rel_proj ---
    max_splits = 2 if bsz * num_q_heads >= 8 else 4
    num_q_splits = _choose_q_splits(n_q_blocks, max_splits=max_splits)
    n_q_per_split = n_q_blocks // num_q_splits
    dq_grid = (bsz, num_q_heads, num_q_splits, n_q_per_split * n_steps)

    def _qb_of(qs, step):
        return qs * n_q_per_split + jax.lax.div(step, n_steps)

    def _kb_of(qs, step):
        return jnp.maximum(_qb_of(qs, step) + halo_blocks - jax.lax.rem(step, n_steps), 0)

    def _q_map(b, h, qs, step):
        return (b, h, _qb_of(qs, step), 0)

    def _k_map(b, h, qs, step):
        return (b, jax.lax.div(h, num_groups), _kb_of(qs, step), 0)

    def _lse_map(b, h, qs, step):
        return (b, h, 0, _qb_of(qs, step))

    def _rs_map(b, h, qs, step):
        return (b, h, 0, _qb_of(qs, step))

    def _rp_map(b, h, qs, step):
        del b, h, qs, step
        return (0, 0)

    q_seg_spec_dq = (
        pl.BlockSpec((None, _NUM_SUBLANES, block_size), lambda b, h, qs, step: (b, 0, _qb_of(qs, step)))
        if q_seg_p is not None
        else None
    )
    kv_seg_spec_dq = (
        pl.BlockSpec((None, _NUM_SUBLANES, block_size), lambda b, h, qs, step: (b, 0, _kb_of(qs, step)))
        if kv_seg_p is not None
        else None
    )

    dq_p, d_rel_states_t, d_rel_proj_partial = pl.pallas_call(
        functools.partial(
            _near_rel_bwd_dq_wide_kernel,
            block_size=block_size,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_steps=n_steps,
            n_rel_chunks=n_rel_chunks,
            n_q_per_split=n_q_per_split,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=dq_grid,
        in_specs=[
            pl.BlockSpec((None, None, block_size, d_pad), _q_map),
            pl.BlockSpec((None, None, block_size, d_pad), _k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _q_map),
            pl.BlockSpec((None, None, 1, block_size), _lse_map),
            pl.BlockSpec((None, None, 1, block_size), _lse_map),
            pl.BlockSpec((None, None, d_rel_pad8, block_size), _rs_map),
            pl.BlockSpec((d_rel_pad8, r_pad), _rp_map),
            q_seg_spec_dq,
            kv_seg_spec_dq,
        ],
        out_specs=[
            pl.BlockSpec((None, None, block_size, d_pad), _q_map),
            pl.BlockSpec((None, None, d_rel_pad8, block_size), _rs_map),
            pl.BlockSpec((None, None, None, d_rel_pad8, r_pad), lambda b, h, qs, step: (b, h, qs, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, num_q_heads, l_q_pad, d_pad), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_q_heads, d_rel_pad8, l_q_pad), rel_states_t.dtype),
            jax.ShapeDtypeStruct((bsz, num_q_heads, num_q_splits, d_rel_pad8, r_pad), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((block_size, d_pad), jnp.float32),
            pltpu.VMEM((d_rel_pad8, block_size), jnp.float32),
            pltpu.VMEM((d_rel_pad8, r_pad), jnp.float32),
            pltpu.VMEM((n_rel_chunks, block_size, _BLOCK), jnp.float32),
            pltpu.VMEM((n_rel_chunks, block_size, _BLOCK), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_p, k_p, v_p, do_p, lse_p, di_p, rel_states_t, rel_proj_full, q_seg_p, kv_seg_p)

    d_rel_proj_full = jnp.sum(d_rel_proj_partial, axis=(0, 1, 2))

    # --- Pass 2: dK, dV (grouped by KV head) ---
    dkv_grid = (bsz, num_kv_heads, n_kv_blocks, n_steps * num_groups)

    def _dkv_h(hkv, idx):
        return hkv * num_groups + jax.lax.rem(idx, num_groups)

    def _dkv_qb(kb, idx):
        return jnp.clip(kb - halo_blocks + jax.lax.div(idx, num_groups), 0, n_q_blocks - 1)

    def _dkv_q_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), _dkv_qb(kb, idx), 0)

    def _dkv_k_map(b, hkv, kb, idx):
        del idx
        return (b, hkv, kb, 0)

    def _dkv_lse_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), 0, _dkv_qb(kb, idx))

    def _dkv_rs_map(b, hkv, kb, idx):
        return (b, _dkv_h(hkv, idx), 0, _dkv_qb(kb, idx))

    q_seg_spec_dkv = (
        pl.BlockSpec((None, _NUM_SUBLANES, block_size), lambda b, hkv, kb, idx: (b, 0, _dkv_qb(kb, idx)))
        if q_seg_p is not None
        else None
    )
    kv_seg_spec_dkv = (
        pl.BlockSpec((None, _NUM_SUBLANES, block_size), lambda b, hkv, kb, idx: (b, 0, kb))
        if kv_seg_p is not None
        else None
    )

    dk_p, dv_p = pl.pallas_call(
        functools.partial(
            _near_rel_bwd_dkv_wide_kernel,
            block_size=block_size,
            softmax_scale=softmax_scale,
            w_near=w_near,
            n_q_blocks=n_q_blocks,
            n_steps=n_steps,
            num_groups=num_groups,
            n_rel_chunks=n_rel_chunks,
            halo_blocks=halo_blocks,
            prec=prec,
        ),
        grid=dkv_grid,
        in_specs=[
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_q_map),
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_q_map),
            pl.BlockSpec((None, None, 1, block_size), _dkv_lse_map),
            pl.BlockSpec((None, None, 1, block_size), _dkv_lse_map),
            pl.BlockSpec((None, None, d_rel_pad8, block_size), _dkv_rs_map),
            pl.BlockSpec((d_rel_pad8, r_pad), _rp_map),
            q_seg_spec_dkv,
            kv_seg_spec_dkv,
        ],
        out_specs=[
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_k_map),
            pl.BlockSpec((None, None, block_size, d_pad), _dkv_k_map),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((bsz, num_kv_heads, l_kv_pad, d_pad), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_kv_heads, l_kv_pad, d_pad), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((block_size, d_pad), jnp.float32),
            pltpu.VMEM((block_size, d_pad), jnp.float32),
            pltpu.VMEM((n_rel_chunks, block_size, _BLOCK), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        ),
        interpret=False,
    )(q_p, k_p, v_p, do_p, lse_p, di_p, rel_states_t, rel_proj_full, q_seg_p, kv_seg_p)

    return dq_p, dk_p, dv_p, d_rel_states_t, d_rel_proj_full
