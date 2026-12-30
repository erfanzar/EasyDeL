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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 256-thread 1-pass QSA tile-mask builder.

Implements :class:`CuteQsaBuildTileMask128Kernel`, a drop-in SM100 replacement
for ``qsa_build_tile_mask_128`` producing ``(MaskLo, MaskHi, BlockHasMask)``.

Architecture (256 threads = 8 warps, <= 65 KiB SMEM -> 3 CTAs/SM = 24 warps/SM):
- **Single-pass BlockStarts:** Uses ``T_CHUNK = min(256, TILES)`` so ``S <= 32768``
  (``TILES <= 256``) executes in ONE tile-chunk pass (eliminating the 4x
  redundant ``BlockStarts`` reads of the 64-tile TileLang builder).
- **16 threads per query:** Each CTA covers one 64-query block (``qb``) in 4
  sequential 16-query sub-passes (zero global atomics on ``BlockHasMask`` and
  zero pre-zeroing). Within each sub-pass, 16 consecutive threads read
  coalesced ``BlockStarts`` and scatter 32-bit word masks directly into SMEM
  via 1-cycle ``red.relaxed.cta.shared::cta.or.b32`` (zero ``sync_threads``
  inside the ``K_BLOCKS`` loop).
- **128-byte coalesced flush & warp-ballot activity:** 8 warps flush 8 tiles in
  parallel (lanes 0..15 write ``MaskLo``, lanes 16..31 write ``MaskHi`` as
  128-byte full cache lines) while computing the 4-bit ``BlockHasMask`` via a
  single 1-cycle ``vote.sync.ballot.b32`` per tile.
- **Strict upper-triangle causal skip:** When ``fast_causal_skip`` holds,
  tiles ``t_g >= (qb >> 1) + 2`` are guaranteed unread by ``CuteQsaFwd256``,
  ``CuteQsaBwdDQ256``, ``CuteQsaBwdDKV256``, and TileLang ``bwd_dkv_tma``
  (``BlockHasMask`` is still explicitly written as ``0``), halving SMEM
  zeroing and ``MaskLo``/``MaskHi`` HBM writes.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _QSA_BM_64,
    _QSA_INV_TILE_K_128,
    _build_cute_qsa_ffi_call,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _require_cutlass_sm100,
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _bit_mask_u32,
        _bit_span_mask_u32,
        _lds64_nonzero_stg64,
        _red_shared_or_u32,
        _sts128_zero,
        _vote_ballot_u32,
    )

    class CuteQsaBuildTileMask128Kernel:
        """256-thread 1-pass Blackwell SM100 CuTe kernel building ``(MaskLo, MaskHi, BlockHasMask)``."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            kv_len,
            idx_heads,
            k_blocks,
            block_size,
            causal,
            has_q_pos,
            has_kv_pos,
            has_q_phys,
            has_segments,
            has_tails=False,
            tail_width=0,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.kv_len = int(kv_len)
            self.idx_heads = int(idx_heads)
            self.b_idx = self.batch * self.idx_heads
            self.k_blocks = int(k_blocks)
            self.block_size = int(block_size)

            self.causal = bool(causal)
            self.has_q_pos = bool(has_q_pos)
            self.has_kv_pos = bool(has_kv_pos) and self.has_q_pos
            self.has_q_phys = bool(has_q_phys)
            self.has_segments = bool(has_segments)
            self.has_tails = bool(has_tails) and (int(tail_width) > 0)
            self.tail_width = int(tail_width) if self.has_tails else 0
            self.fast_causal_skip = self.causal and (not self.has_q_pos) and (not self.has_q_phys)

            self.tiles = (self.kv_len + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
            self.num_qb = (self.q_len + _QSA_BM_64 - 1) // _QSA_BM_64
            self.t_chunk = min(256, max(1, self.tiles))
            self.num_t_chunks = (self.tiles + self.t_chunk - 1) // self.t_chunk
            self.b_idx_tc = self.b_idx * self.num_t_chunks
            self.swap_grid = self.b_idx_tc > 65535
            self.num_threads = 256

        @_cute.kernel
        def kernel(
            self,
            mBlockStarts: _cute.Tensor,
            mQPos: _cute.Tensor,
            mQPhys: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mTailIndices: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()

            if _cutlass.const_expr(self.swap_grid):
                bi_tc = bidx
                qb_raw = bidy
            else:
                qb_raw = bidx
                bi_tc = bidy

            # Descending qb order under causal masking schedules heaviest lower-triangle CTAs first.
            if _cutlass.const_expr(self.fast_causal_skip):
                qb = _cutlass.Int32(self.num_qb - 1) - qb_raw
            else:
                qb = qb_raw

            if _cutlass.const_expr(self.num_t_chunks == 1):
                bi = bi_tc
                t_chunk = _cutlass.Int32(0)
            else:
                bi = bi_tc // _cutlass.Int32(self.num_t_chunks)
                t_chunk = bi_tc - bi * _cutlass.Int32(self.num_t_chunks)

            if _cutlass.const_expr(self.idx_heads == 1):
                b = bi
                idx_h = _cutlass.Int32(0)
            else:
                b = bi // _cutlass.Int32(self.idx_heads)
                idx_h = bi - b * _cutlass.Int32(self.idx_heads)

            ql_i32 = _cutlass.Int32(self.q_len)
            kv_i32 = _cutlass.Int32(self.kv_len)
            tiles_i32 = _cutlass.Int32(self.tiles)
            kb_i32 = _cutlass.Int32(self.k_blocks)
            bs_i32 = _cutlass.Int32(self.block_size)

            q_base = qb * _cutlass.Int32(64)
            t_base = t_chunk * _cutlass.Int32(self.t_chunk)
            t_end = t_base + _cutlass.Int32(self.t_chunk)
            if t_end > tiles_i32:
                t_end = tiles_i32
            t_cnt_all = t_end - t_base

            # Strict causal write horizon: covers both 256-Q fwd/bwd_dq clusters ((qb|3)>>1)
            # and 256-KV bwd_dkv tile pairs ((qb>>1)+1) while skipping all unread upper tiles.
            if _cutlass.const_expr(self.fast_causal_skip):
                t_write_end = (qb >> _cutlass.Int32(1)) + _cutlass.Int32(2)
                if t_write_end > t_end:
                    t_write_end = t_end
            else:
                t_write_end = t_end
            t_write_cnt = t_write_end - t_base
            if t_write_cnt < _cutlass.Int32(0):
                t_write_cnt = _cutlass.Int32(0)

            smem = _cu_utils.SmemAllocator()
            sMask = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((self.t_chunk * 64,)), byte_alignment=1024)
            sHasMask = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((self.t_chunk,)), byte_alignment=16)

            if tidx < t_cnt_all:
                sHasMask[tidx] = _cutlass.Int32(0)
            _cute.arch.sync_threads()

            sMask_base = _cutlass.Uint32(sMask.iterator.toint())
            mMaskLo_base = _cutlass.Int64(mMaskLo.iterator.toint())
            mMaskHi_base = _cutlass.Int64(mMaskHi.iterator.toint())

            q_loc = tidx >> _cutlass.Int32(4)
            lane16 = tidx & _cutlass.Int32(15)
            warp_id = tidx >> _cutlass.Int32(5)
            lane = tidx & _cutlass.Int32(31)
            fl_lh = lane >> _cutlass.Int32(4)
            fl_q = lane & _cutlass.Int32(15)

            bi_tile_base_i64 = _cutlass.Int64(bi) * _cutlass.Int64(self.tiles)
            ql_i64 = _cutlass.Int64(self.q_len)
            z_total_v4 = t_write_cnt << _cutlass.Int32(4)

            if t_write_cnt > _cutlass.Int32(0):
                for sub in _cutlass.range_constexpr(4):
                    q_sub_base = q_base + _cutlass.Int32(sub * 16)
                    if q_sub_base < ql_i32:
                        # 1. Zero active portion of sMask via 128-bit vector stores (0 bank conflicts).
                        z_i = tidx
                        while z_i < z_total_v4:
                            _sts128_zero(sMask_base + (_cutlass.Uint32(z_i) << _cutlass.Uint32(4)))
                            z_i = z_i + _cutlass.Int32(256)
                        _cute.arch.sync_threads()

                        # 2. 16 threads per query scatter BlockStarts (+ optional Tails) into sMask.
                        if _cutlass.const_expr(self.fast_causal_skip):
                            t_scan_end = ((q_sub_base + _cutlass.Int32(15)) >> _cutlass.Int32(7)) + _cutlass.Int32(1)
                            if t_scan_end > t_write_end:
                                t_scan_end = t_write_end
                        else:
                            t_scan_end = t_write_end

                        if t_scan_end > t_base:
                            q_i = q_sub_base + q_loc
                            q_act = _cutlass.Int32(0)
                            q_lim = kv_i32 - _cutlass.Int32(1)
                            row_i = b * ql_i32 + q_i
                            if q_i < ql_i32:
                                q_act = _cutlass.Int32(1)
                                if _cutlass.const_expr(self.has_segments):
                                    if mQSeg[row_i] < _cutlass.Int32(0):
                                        q_act = _cutlass.Int32(0)
                                if _cutlass.const_expr(self.causal):
                                    if _cutlass.const_expr(self.has_q_phys):
                                        qp_phys = mQPhys[row_i]
                                        if qp_phys < q_lim:
                                            q_lim = qp_phys
                                        if qp_phys < _cutlass.Int32(0):
                                            q_act = _cutlass.Int32(0)
                                    if _cutlass.const_expr(self.has_q_pos and (not self.has_kv_pos)):
                                        qp_pos = mQPos[row_i]
                                        if qp_pos < q_lim:
                                            q_lim = qp_pos
                                        if qp_pos < _cutlass.Int32(0):
                                            q_act = _cutlass.Int32(0)
                                    elif _cutlass.const_expr((not self.has_q_pos) and (not self.has_q_phys)):
                                        if q_i < q_lim:
                                            q_lim = q_i

                            if q_act != _cutlass.Int32(0):
                                w_base_lim = t_base << _cutlass.Int32(2)
                                w_end_lim = (t_scan_end << _cutlass.Int32(2)) - _cutlass.Int32(1)

                                if _cutlass.const_expr(self.k_blocks > 0):
                                    k_i = lane16
                                    while k_i < kb_i32:
                                        st_v = mBlockStarts[row_i, idx_h, k_i]
                                        if (st_v >= _cutlass.Int32(0)) & (st_v <= q_lim):
                                            bend_v = st_v + bs_i32 - _cutlass.Int32(1)
                                            if bend_v > q_lim:
                                                bend_v = q_lim
                                            w0 = st_v >> _cutlass.Int32(5)
                                            w1 = bend_v >> _cutlass.Int32(5)
                                            if w0 == w1:
                                                t0 = w0 >> _cutlass.Int32(2)
                                                if (t0 >= t_base) & (t0 < t_scan_end):
                                                    m32 = _bit_span_mask_u32(
                                                        st_v & _cutlass.Int32(31),
                                                        bend_v - st_v + _cutlass.Int32(1),
                                                    )
                                                    tl0 = t0 - t_base
                                                    lh0 = (w0 >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                                                    w32_0 = w0 & _cutlass.Int32(1)
                                                    s_off0 = (
                                                        (((tl0 << _cutlass.Int32(1)) | lh0) << _cutlass.Int32(4)) | q_loc
                                                    ) << _cutlass.Int32(3)
                                                    _red_shared_or_u32(
                                                        sMask_base
                                                        + _cutlass.Uint32(s_off0 + (w32_0 << _cutlass.Int32(2))),
                                                        m32,
                                                    )
                                            else:
                                                wa = w0
                                                if wa < w_base_lim:
                                                    wa = w_base_lim
                                                wb = w1
                                                if wb > w_end_lim:
                                                    wb = w_end_lim
                                                wc = wa
                                                while wc <= wb:
                                                    w_tok0 = wc << _cutlass.Int32(5)
                                                    lo_b = st_v - w_tok0
                                                    if lo_b < _cutlass.Int32(0):
                                                        lo_b = _cutlass.Int32(0)
                                                    hi_b = bend_v - w_tok0
                                                    if hi_b > _cutlass.Int32(31):
                                                        hi_b = _cutlass.Int32(31)
                                                    m32_c = _bit_span_mask_u32(lo_b, hi_b - lo_b + _cutlass.Int32(1))
                                                    tl_c = (wc >> _cutlass.Int32(2)) - t_base
                                                    lh_c = (wc >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                                                    w32_c = wc & _cutlass.Int32(1)
                                                    s_off_c = (
                                                        (((tl_c << _cutlass.Int32(1)) | lh_c) << _cutlass.Int32(4))
                                                        | q_loc
                                                    ) << _cutlass.Int32(3)
                                                    _red_shared_or_u32(
                                                        sMask_base
                                                        + _cutlass.Uint32(s_off_c + (w32_c << _cutlass.Int32(2))),
                                                        m32_c,
                                                    )
                                                    wc = wc + _cutlass.Int32(1)
                                        k_i = k_i + _cutlass.Int32(16)

                                if _cutlass.const_expr(self.has_tails):
                                    tw_i32 = _cutlass.Int32(self.tail_width)
                                    r_t = lane16
                                    while r_t < tw_i32:
                                        tk = mTailIndices[row_i, idx_h, r_t]
                                        if (tk >= _cutlass.Int32(0)) & (tk <= q_lim):
                                            wt = tk >> _cutlass.Int32(5)
                                            tt = wt >> _cutlass.Int32(2)
                                            if (tt >= t_base) & (tt < t_scan_end):
                                                m32_t = _bit_mask_u32(tk & _cutlass.Int32(31))
                                                tl_t = tt - t_base
                                                lh_t = (wt >> _cutlass.Int32(1)) & _cutlass.Int32(1)
                                                w32_t = wt & _cutlass.Int32(1)
                                                s_off_t = (
                                                    (((tl_t << _cutlass.Int32(1)) | lh_t) << _cutlass.Int32(4)) | q_loc
                                                ) << _cutlass.Int32(3)
                                                _red_shared_or_u32(
                                                    sMask_base + _cutlass.Uint32(s_off_t + (w32_t << _cutlass.Int32(2))),
                                                    m32_t,
                                                )
                                        r_t = r_t + _cutlass.Int32(16)

                        _cute.arch.sync_threads()

                        # 3. Flush MaskLo/MaskHi (128-byte coalesced per half-warp) + warp-ballot BlockHasMask.
                        fl_q_g = q_sub_base + fl_q
                        fl_q_ok = fl_q_g < ql_i32
                        fl_g_base = mMaskLo_base
                        if fl_lh != _cutlass.Int32(0):
                            fl_g_base = mMaskHi_base
                        fl_q_g_i64 = _cutlass.Int64(fl_q_g)
                        sub_bit = _cutlass.Int32(1 << sub)

                        t_loc = warp_id
                        while t_loc < t_write_cnt:
                            s_fl_off = (
                                (((t_loc << _cutlass.Int32(1)) | fl_lh) << _cutlass.Int32(4)) | fl_q
                            ) << _cutlass.Int32(3)
                            nz = _cutlass.Int32(0)
                            if fl_q_ok:
                                t_g = t_base + t_loc
                                g_elem = (bi_tile_base_i64 + _cutlass.Int64(t_g)) * ql_i64 + fl_q_g_i64
                                nz = _lds64_nonzero_stg64(
                                    sMask_base + _cutlass.Uint32(s_fl_off),
                                    fl_g_base + g_elem * _cutlass.Int64(8),
                                )
                            bm = _vote_ballot_u32(nz)
                            if (lane == _cutlass.Int32(0)) & (bm != _cutlass.Uint32(0)):
                                sHasMask[t_loc] = sHasMask[t_loc] | sub_bit
                            t_loc = t_loc + _cutlass.Int32(8)

                        _cute.arch.sync_threads()

            # 4. Write complete 4-bit BlockHasMask for every tile in this chunk (including 0s for upper-tri).
            if tidx < t_cnt_all:
                mBlockHasMask[bi, t_base + tidx, qb] = sHasMask[tidx]

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mBlockStarts: _cute.Tensor,
            mQPos: _cute.Tensor,
            mQPhys: _cute.Tensor,
            mQSeg: _cute.Tensor,
            mTailIndices: _cute.Tensor,
            mMaskLo: _cute.Tensor,
            mMaskHi: _cute.Tensor,
            mBlockHasMask: _cute.Tensor,
        ):
            grid_x = self.b_idx_tc if self.swap_grid else self.num_qb
            grid_y = self.num_qb if self.swap_grid else self.b_idx_tc
            self.kernel(
                mBlockStarts,
                mQPos,
                mQPhys,
                mQSeg,
                mTailIndices,
                mMaskLo,
                mMaskHi,
                mBlockHasMask,
            ).launch(
                grid=(grid_x, grid_y, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaBuildTileMask128Kernel = None


def get_cute_qsa_build_tile_mask_128_ffi(
    *,
    batch,
    q_len,
    kv_len,
    idx_heads,
    k_blocks,
    block_size,
    causal,
    has_q_pos,
    has_kv_pos,
    has_q_phys,
    has_segments,
    has_tails=False,
    tail_width=0,
):
    """Build a cached CuTe SM100 FFI callable matching TileLang's ``build_tile_mask_128`` contract.

    The returned callable accepts:
    ``(BlockStarts_3d, QPos_1d, QPhys_1d, QSeg_1d, TailIndices_3d=None)
    -> (MaskLo, MaskHi, BlockHasMask)``.
    """
    _require_cutlass_sm100()
    b = int(batch)
    ql = int(q_len)
    kv = int(kv_len)
    hidx = int(idx_heads)
    kb = int(k_blocks)
    bs = int(block_size)
    r = b * ql
    b_idx = b * hidx
    tiles = (kv + _QSA_INV_TILE_K_128 - 1) // _QSA_INV_TILE_K_128
    num_qb = (ql + _QSA_BM_64 - 1) // _QSA_BM_64

    has_q_pos_b = bool(has_q_pos)
    has_kv_pos_b = bool(has_kv_pos) and has_q_pos_b
    has_q_phys_b = bool(has_q_phys)
    has_seg_b = bool(has_segments)
    has_tails_b = bool(has_tails) and (int(tail_width) > 0)
    tw_i = int(tail_width) if has_tails_b else 0

    qpos_shape = (r,) if has_q_pos_b else (1,)
    qphys_shape = (r,) if has_q_phys_b else (1,)
    qseg_shape = (r,) if has_seg_b else (1,)
    tail_shape = (r, hidx, tw_i) if has_tails_b else (1, 1, 1)
    blk_shape = (r, hidx, max(1, kb))

    kernel = CuteQsaBuildTileMask128Kernel(
        batch=b,
        q_len=ql,
        kv_len=kv,
        idx_heads=hidx,
        k_blocks=kb,
        block_size=bs,
        causal=bool(causal),
        has_q_pos=has_q_pos_b,
        has_kv_pos=has_kv_pos_b,
        has_q_phys=has_q_phys_b,
        has_segments=has_seg_b,
        has_tails=has_tails_b,
        tail_width=tw_i,
    )
    tag = (
        f"mask128_b{b}_q{ql}_k{kv}_h{hidx}_kb{kb}_bs{bs}"
        f"_c{int(bool(causal))}_qp{int(has_q_pos_b)}_kp{int(has_kv_pos_b)}"
        f"_ph{int(has_q_phys_b)}_sg{int(has_seg_b)}_t{int(has_tails_b)}_tw{tw_i}"
    )

    raw_ffi = _build_cute_qsa_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct(blk_shape, jnp.int32),
            jax.ShapeDtypeStruct(qpos_shape, jnp.int32),
            jax.ShapeDtypeStruct(qphys_shape, jnp.int32),
            jax.ShapeDtypeStruct(qseg_shape, jnp.int32),
            jax.ShapeDtypeStruct(tail_shape, jnp.int32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, ql), np.int64),
            jax.ShapeDtypeStruct((b_idx, tiles, num_qb), jnp.int32),
        ),
        tag=tag,
    )

    def _call(blk_starts_3d, q_pos_1d, q_phys_1d, q_seg_1d, tail_3d=None):
        if tail_3d is None:
            tail_3d = jnp.empty((1, 1, 1), dtype=jnp.int32)
        return raw_ffi(blk_starts_3d, q_pos_1d, q_phys_1d, q_seg_1d, tail_3d)

    return _call
