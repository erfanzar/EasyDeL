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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 3-pass (11+11+10-bit) SMEM radix top-k selector.

Implements :class:`CuteQsaTopkRadixSelectKernel`, Stage 2 of the two-stage
Blackwell SM100 QSA block top-k pipeline:

Architecture (256 threads = 8 warps, ~44.5 KiB SMEM at ``P=8192, K=512`` -> 4–5 CTAs/SM):
- **Single-pass streaming 128-bit HBM load + warp-aggregated 11-bit histogram:**
  Streams ``ScoreKeys`` once via ``ld.global.cs.v4.u32`` into SMEM ``sKeys``
  while coalescing intra-warp bin collisions via ``match.any.sync.b32`` +
  ``clz`` + ``popc`` so only one leader per bin executes
  ``red.relaxed.cta.shared::cta.add.u32`` (eliminating 8x–32x SMEM atomic
  contention on exponent-clustered non-negative QSA scores).
- **3-pass 11+11+10-bit narrowing (vs 8-pass 4-bit):** Parallel 256-thread
  descending prefix scan over 2,048 bins (8 bins/thread, warp ``shfl.up``)
  finds the exact pivot bin with early exit on exact-k matches.
- **4x-wider 1,024-block/tile ascending emit (4 blocks/thread):** Uses warp
  ``shfl.up`` prefix scans with double-buffered 8-warp counts (1 ``sync_threads``
  per 1,024 blocks -> 4x fewer CTA barriers, early exit once ``K`` slots are
  filled, exact lowest-block-id tie-breaking, strictly ascending ``OutIds``),
  staging into ``sOutId``/``sOutSc`` for 128-bit coalesced HBM writeback.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.jit`` and ``@cute.kernel`` inspect live type objects at decoration
    and compilation time.
"""

import jax
import jax.numpy as jnp

from ._sm100_common import (
    _HAS_CUTLASS_SM100,
    _build_cute_topk_ffi_call,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _require_cutlass_sm100,
)

if _HAS_CUTLASS_SM100:
    from ._sm100_common import (
        _SHFL_BFLY_I32_1,
        _SHFL_BFLY_I32_2,
        _SHFL_BFLY_I32_4,
        _SHFL_BFLY_I32_8,
        _SHFL_BFLY_I32_16,
        _WARP_SCAN_UP_1,
        _WARP_SCAN_UP_2,
        _WARP_SCAN_UP_4,
        _WARP_SCAN_UP_8,
        _WARP_SCAN_UP_16,
        _decode_score_key_f32,
        _ld_global_u32,
        _ldg128_cs_sts128_hist11_warp_agg_u32,
        _lds128_hist10_pass2,
        _lds128_hist11_pass1,
        _lds128_stg128,
        _red_shared_add1_u32,
        _stg128_i32_fill,
        _sts128_zero,
    )

    class CuteQsaTopkRadixSelectKernel:
        """256-thread 3-pass (11+11+10-bit) warp-aggregated SMEM radix top-k selector for SM100."""

        def __init__(
            self,
            *,
            batch,
            q_len,
            num_blocks,
            k_pick,
        ):
            self.batch = int(batch)
            self.q_len = int(q_len)
            self.num_blocks = int(num_blocks)
            self.k_pick = int(k_pick)
            if self.num_blocks <= 0 or self.num_blocks > 16384:
                raise ValueError(f"CuteQsaTopkRadixSelectKernel supports 0 < P <= 16384, got {self.num_blocks}.")
            if self.k_pick <= 0 or self.k_pick > 2048:
                raise ValueError(f"CuteQsaTopkRadixSelectKernel supports 0 < K <= 2048, got {self.k_pick}.")

            self.num_threads = 256
            self.p_pad = max(256, ((self.num_blocks + 255) // 256) * 256)
            self.p_vec4 = (self.num_blocks % 4) == 0
            self.k_vec4 = (self.k_pick % 4) == 0
            # Stage outputs in SMEM for 128-bit coalesced stores when K <= 1024 and 4-aligned.
            self.stage_out = self.k_vec4 and (self.k_pick <= 1024)
            self.k_pad = ((self.k_pick + 3) // 4) * 4

        @_cute.kernel
        def kernel(
            self,
            mScoreKeys: _cute.Tensor,
            mQActiveEnd: _cute.Tensor,
            mOutIds: _cute.Tensor,
            mOutScores: _cute.Tensor,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()

            bz = bidy
            q_i = _cutlass.Int32(self.q_len - 1) - bidx
            warp_id = tidx >> _cutlass.Int32(5)
            lane_id = tidx & _cutlass.Int32(31)
            lane_u32 = _cutlass.Uint32(lane_id)

            p_i32 = _cutlass.Int32(self.num_blocks)
            k_i32 = _cutlass.Int32(self.k_pick)

            smem = _cu_utils.SmemAllocator()
            sKeys = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((self.p_pad,)), byte_alignment=1024)
            sHist = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((2048,)), byte_alignment=1024)
            if _cutlass.const_expr(self.stage_out):
                sOutId = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((self.k_pad,)), byte_alignment=16)
                sOutSc = smem.allocate_tensor(_cutlass.Float32, _cute.make_layout((self.k_pad,)), byte_alignment=16)
            # sWarpTot[0..7] & [8..15] alternate across phases to avoid WAR barriers.
            sWarpTot = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((16,)), byte_alignment=16)
            sWarpGt = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((2, 8), stride=(8, 1)), byte_alignment=16)
            sWarpEq = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((2, 8), stride=(8, 1)), byte_alignment=16)
            # sMeta: [1]=done_exact, [2]=done_shift, [3]=rk
            sMeta = smem.allocate_tensor(_cutlass.Int32, _cute.make_layout((8,)), byte_alignment=16)
            # sMetaU: [0]=pref_u32 (kept unsigned to avoid signed/unsigned Int32 bit-31 casts)
            sMetaU = smem.allocate_tensor(_cutlass.Uint32, _cute.make_layout((4,)), byte_alignment=16)

            sKeys_base = _cutlass.Uint32(sKeys.iterator.toint())
            sHist_base = _cutlass.Uint32(sHist.iterator.toint())
            mScore_base = _cutlass.Int64(mScoreKeys.iterator.toint())
            mOutId_base = _cutlass.Int64(mOutIds.iterator.toint())
            mOutSc_base = _cutlass.Int64(mOutScores.iterator.toint())

            row_i64 = _cutlass.Int64(bz) * _cutlass.Int64(self.q_len) + _cutlass.Int64(q_i)
            row_score_base = mScore_base + row_i64 * _cutlass.Int64(self.num_blocks) * _cutlass.Int64(4)
            row_out_id_base = mOutId_base + row_i64 * _cutlass.Int64(self.k_pick) * _cutlass.Int64(4)
            row_out_sc_base = mOutSc_base + row_i64 * _cutlass.Int64(self.k_pick) * _cutlass.Int64(4)

            p_end = mQActiveEnd[bz, q_i]
            if p_end < _cutlass.Int32(0):
                p_end = _cutlass.Int32(0)
            if p_end > p_i32:
                p_end = p_i32
            n_tiles4 = (p_end + _cutlass.Int32(1023)) >> _cutlass.Int32(10)
            p_end_pad4 = (p_end + _cutlass.Int32(3)) & _cutlass.Int32(-4)
            n_v4_pad = p_end_pad4 >> _cutlass.Int32(2)

            # ---- Zero 2,048-bin sHist (2 x 128-bit stores/thread) ----
            _sts128_zero(sHist_base + _cutlass.Uint32(tidx << _cutlass.Int32(4)))
            _sts128_zero(sHist_base + _cutlass.Uint32((tidx + _cutlass.Int32(256)) << _cutlass.Int32(4)))
            _cute.arch.sync_threads()

            # ---- Pass 0: Streaming HBM load into sKeys + warp-aggregated top-11-bit histogram ----
            my_val = _cutlass.Int32(0)
            if _cutlass.const_expr(self.p_vec4):
                p_vec_end = p_end & _cutlass.Int32(-4)
                n_v4_full = p_vec_end >> _cutlass.Int32(2)
                n_v4_tiles = (n_v4_full + _cutlass.Int32(255)) >> _cutlass.Int32(8)
                for t_v4 in _cutlass.range(0, n_v4_tiles):
                    v_idx = (t_v4 << _cutlass.Int32(8)) + tidx
                    in_b = _cutlass.Int32(0)
                    g_p0 = row_score_base
                    s_p0 = sKeys_base
                    if v_idx < n_v4_full:
                        in_b = _cutlass.Int32(1)
                        g_p0 = row_score_base + (_cutlass.Int64(v_idx) << _cutlass.Int64(4))
                        s_p0 = sKeys_base + _cutlass.Uint32(v_idx << _cutlass.Int32(4))
                    my_val = my_val + _ldg128_cs_sts128_hist11_warp_agg_u32(g_p0, s_p0, sHist_base, lane_u32, in_b)
                # Scalar tail (at most 3 elements when p_end % 4 != 0) + zero padding up to p_end_pad4.
                if tidx < _cutlass.Int32(4):
                    p_t = p_vec_end + tidx
                    if p_t < p_end:
                        ku_t = _ld_global_u32(row_score_base + (_cutlass.Int64(p_t) << _cutlass.Int64(2)))
                        sKeys[p_t] = ku_t
                        if ku_t != _cutlass.Uint32(0):
                            my_val = my_val + _cutlass.Int32(1)
                            b_t = ku_t >> _cutlass.Uint32(21)
                            _red_shared_add1_u32(sHist_base + (b_t << _cutlass.Uint32(2)))
                    elif p_t < p_end_pad4:
                        sKeys[p_t] = _cutlass.Uint32(0)
            else:
                p_t = tidx
                while p_t < p_end_pad4:
                    if p_t < p_end:
                        ku_t = _ld_global_u32(row_score_base + (_cutlass.Int64(p_t) << _cutlass.Int64(2)))
                        sKeys[p_t] = ku_t
                        if ku_t != _cutlass.Uint32(0):
                            my_val = my_val + _cutlass.Int32(1)
                            b_t = ku_t >> _cutlass.Uint32(21)
                            _red_shared_add1_u32(sHist_base + (b_t << _cutlass.Uint32(2)))
                    else:
                        sKeys[p_t] = _cutlass.Uint32(0)
                    p_t = p_t + _cutlass.Int32(256)

            # Single-sync reduction of total_valid across all 256 threads (sWarpTot[0..7]).
            my_val = my_val + _SHFL_BFLY_I32_16(my_val)
            my_val = my_val + _SHFL_BFLY_I32_8(my_val)
            my_val = my_val + _SHFL_BFLY_I32_4(my_val)
            my_val = my_val + _SHFL_BFLY_I32_2(my_val)
            my_val = my_val + _SHFL_BFLY_I32_1(my_val)
            if lane_id == _cutlass.Int32(0):
                sWarpTot[warp_id] = my_val
            _cute.arch.sync_threads()

            total_valid = _cutlass.Int32(0)
            for w_i in _cutlass.range_constexpr(8):
                total_valid = total_valid + sWarpTot[w_i]

            # ---- Path 0: Zero valid entries -> emit all -1 / 0.0 ----
            if total_valid == _cutlass.Int32(0):
                if _cutlass.const_expr(self.k_vec4):
                    v_k = tidx
                    n_kv4 = _cutlass.Int32(self.k_pick // 4)
                    neg1 = _cutlass.Int32(-1)
                    zero_i = _cutlass.Int32(0)
                    while v_k < n_kv4:
                        off_b = _cutlass.Int64(v_k) << _cutlass.Int64(4)
                        _stg128_i32_fill(row_out_id_base + off_b, neg1)
                        _stg128_i32_fill(row_out_sc_base + off_b, zero_i)
                        v_k = v_k + _cutlass.Int32(256)
                else:
                    s_k = tidx
                    while s_k < k_i32:
                        mOutIds[bz, q_i, s_k] = _cutlass.Int32(-1)
                        mOutScores[bz, q_i, s_k] = _cutlass.Float32(0.0)
                        s_k = s_k + _cutlass.Int32(256)

            # ---- Path 1: 0 < total_valid <= K -> 4-blocks/thread ascending compaction (0 radix passes) ----
            elif total_valid <= k_i32:
                out_written = _cutlass.Int32(0)
                for pt in _cutlass.range(0, n_tiles4):
                    if out_written < total_valid:
                        buf = pt & _cutlass.Int32(1)
                        p0 = (pt << _cutlass.Int32(10)) + (tidx << _cutlass.Int32(2))
                        k0 = _cutlass.Uint32(0)
                        k1 = _cutlass.Uint32(0)
                        k2 = _cutlass.Uint32(0)
                        k3 = _cutlass.Uint32(0)
                        if p0 < p_end_pad4:
                            k0 = sKeys[p0]
                            k1 = sKeys[p0 + _cutlass.Int32(1)]
                            k2 = sKeys[p0 + _cutlass.Int32(2)]
                            k3 = sKeys[p0 + _cutlass.Int32(3)]
                        s0 = _cutlass.Int32(0)
                        s1 = _cutlass.Int32(0)
                        s2 = _cutlass.Int32(0)
                        s3 = _cutlass.Int32(0)
                        if k0 != _cutlass.Uint32(0):
                            s0 = _cutlass.Int32(1)
                        if k1 != _cutlass.Uint32(0):
                            s1 = _cutlass.Int32(1)
                        if k2 != _cutlass.Uint32(0):
                            s2 = _cutlass.Int32(1)
                        if k3 != _cutlass.Uint32(0):
                            s3 = _cutlass.Int32(1)
                        my_sel = s0 + s1 + s2 + s3
                        w_inc = _WARP_SCAN_UP_1(my_sel)
                        w_inc = _WARP_SCAN_UP_2(w_inc)
                        w_inc = _WARP_SCAN_UP_4(w_inc)
                        w_inc = _WARP_SCAN_UP_8(w_inc)
                        w_inc = _WARP_SCAN_UP_16(w_inc)
                        if lane_id == _cutlass.Int32(31):
                            sWarpGt[buf, warp_id] = w_inc
                        _cute.arch.sync_threads()

                        warp_pre = _cutlass.Int32(0)
                        tile_tot = _cutlass.Int32(0)
                        for w_i in _cutlass.range_constexpr(8):
                            wc = sWarpGt[buf, w_i]
                            if _cutlass.Int32(w_i) < warp_id:
                                warp_pre = warp_pre + wc
                            tile_tot = tile_tot + wc

                        if my_sel > _cutlass.Int32(0):
                            slot = out_written + warp_pre + (w_inc - my_sel)
                            if s0 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k0)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s1 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k1)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(1)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(1)
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s2 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k2)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(2)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(2)
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s3 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k3)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(3)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(3)
                                        mOutScores[bz, q_i, slot] = sc_f
                        out_written = out_written + tile_tot

                if _cutlass.const_expr(self.stage_out):
                    s_k = total_valid + tidx
                    while s_k < k_i32:
                        sOutId[s_k] = _cutlass.Int32(-1)
                        sOutSc[s_k] = _cutlass.Float32(0.0)
                        s_k = s_k + _cutlass.Int32(256)
                    _cute.arch.sync_threads()
                    sOutId_base = _cutlass.Uint32(sOutId.iterator.toint())
                    sOutSc_base = _cutlass.Uint32(sOutSc.iterator.toint())
                    v_k = tidx
                    n_kv4 = _cutlass.Int32(self.k_pick // 4)
                    while v_k < n_kv4:
                        s_off = _cutlass.Uint32(v_k << _cutlass.Int32(4))
                        g_off = _cutlass.Int64(v_k) << _cutlass.Int64(4)
                        _lds128_stg128(sOutId_base + s_off, row_out_id_base + g_off)
                        _lds128_stg128(sOutSc_base + s_off, row_out_sc_base + g_off)
                        v_k = v_k + _cutlass.Int32(256)
                else:
                    s_k = total_valid + tidx
                    while s_k < k_i32:
                        mOutIds[bz, q_i, s_k] = _cutlass.Int32(-1)
                        mOutScores[bz, q_i, s_k] = _cutlass.Float32(0.0)
                        s_k = s_k + _cutlass.Int32(256)

            # ---- Path 2: total_valid > K -> 3-pass (11+11+10-bit) SMEM radix + 4x-wider ascending emit ----
            else:
                # ---- Pass 0 Selection: Parallel descending scan over 2,048 bins (sWarpTot[8..15]) ----
                t_sum0 = _cutlass.Int32(0)
                bin_hi0 = _cutlass.Int32(2047) - (tidx << _cutlass.Int32(3))
                for j_i in _cutlass.range_constexpr(8):
                    t_sum0 = t_sum0 + _cutlass.Int32(sHist[bin_hi0 - _cutlass.Int32(j_i)])

                w_inc0 = _WARP_SCAN_UP_1(t_sum0)
                w_inc0 = _WARP_SCAN_UP_2(w_inc0)
                w_inc0 = _WARP_SCAN_UP_4(w_inc0)
                w_inc0 = _WARP_SCAN_UP_8(w_inc0)
                w_inc0 = _WARP_SCAN_UP_16(w_inc0)
                if lane_id == _cutlass.Int32(31):
                    sWarpTot[_cutlass.Int32(8) + warp_id] = w_inc0
                _cute.arch.sync_threads()

                w_pre0 = _cutlass.Int32(0)
                for w_i in _cutlass.range_constexpr(8):
                    if _cutlass.Int32(w_i) < warp_id:
                        w_pre0 = w_pre0 + sWarpTot[8 + w_i]
                post0 = w_pre0 + w_inc0
                pre0 = post0 - t_sum0
                if (pre0 < k_i32) & (post0 >= k_i32):
                    cur_c0 = pre0
                    found0 = _cutlass.Int32(0)
                    for j_i in _cutlass.range_constexpr(8):
                        if found0 == _cutlass.Int32(0):
                            b_cur0 = bin_hi0 - _cutlass.Int32(j_i)
                            cnt_b0 = _cutlass.Int32(sHist[b_cur0])
                            if cur_c0 + cnt_b0 >= k_i32:
                                rem_k0 = k_i32 - cur_c0
                                sMeta[1] = _cutlass.Int32(1) if cnt_b0 == rem_k0 else _cutlass.Int32(0)
                                sMeta[2] = _cutlass.Int32(21)
                                sMetaU[0] = _cutlass.Uint32(b_cur0)
                                sMeta[3] = rem_k0
                                found0 = _cutlass.Int32(1)
                            cur_c0 = cur_c0 + cnt_b0
                _cute.arch.sync_threads()

                done_exact = sMeta[1]
                done_shift = sMeta[2]
                pref_u = sMetaU[0]
                rk_v = sMeta[3]

                # ---- Pass 1 (bits 20..10, 11-bit = 2,048 bins, sWarpTot[0..7]) ----
                if done_exact == _cutlass.Int32(0):
                    _sts128_zero(sHist_base + _cutlass.Uint32(tidx << _cutlass.Int32(4)))
                    _sts128_zero(sHist_base + _cutlass.Uint32((tidx + _cutlass.Int32(256)) << _cutlass.Int32(4)))
                    _cute.arch.sync_threads()

                    v_idx1 = tidx
                    while v_idx1 < n_v4_pad:
                        _lds128_hist11_pass1(
                            sKeys_base + _cutlass.Uint32(v_idx1 << _cutlass.Int32(4)),
                            sHist_base,
                            pref_u,
                        )
                        v_idx1 = v_idx1 + _cutlass.Int32(256)
                    _cute.arch.sync_threads()

                    t_sum1 = _cutlass.Int32(0)
                    bin_hi1 = _cutlass.Int32(2047) - (tidx << _cutlass.Int32(3))
                    for j_i in _cutlass.range_constexpr(8):
                        t_sum1 = t_sum1 + _cutlass.Int32(sHist[bin_hi1 - _cutlass.Int32(j_i)])

                    w_inc1 = _WARP_SCAN_UP_1(t_sum1)
                    w_inc1 = _WARP_SCAN_UP_2(w_inc1)
                    w_inc1 = _WARP_SCAN_UP_4(w_inc1)
                    w_inc1 = _WARP_SCAN_UP_8(w_inc1)
                    w_inc1 = _WARP_SCAN_UP_16(w_inc1)
                    if lane_id == _cutlass.Int32(31):
                        sWarpTot[warp_id] = w_inc1
                    _cute.arch.sync_threads()

                    w_pre1 = _cutlass.Int32(0)
                    for w_i in _cutlass.range_constexpr(8):
                        if _cutlass.Int32(w_i) < warp_id:
                            w_pre1 = w_pre1 + sWarpTot[w_i]
                    post1 = w_pre1 + w_inc1
                    pre1 = post1 - t_sum1
                    if (pre1 < rk_v) & (post1 >= rk_v):
                        cur_c1 = pre1
                        found1 = _cutlass.Int32(0)
                        for j_i in _cutlass.range_constexpr(8):
                            if found1 == _cutlass.Int32(0):
                                b_cur1 = bin_hi1 - _cutlass.Int32(j_i)
                                cnt_b1 = _cutlass.Int32(sHist[b_cur1])
                                if cur_c1 + cnt_b1 >= rk_v:
                                    rem_k1 = rk_v - cur_c1
                                    next_pref1 = (pref_u << _cutlass.Uint32(11)) | _cutlass.Uint32(b_cur1)
                                    sMeta[1] = _cutlass.Int32(1) if cnt_b1 == rem_k1 else _cutlass.Int32(0)
                                    sMeta[2] = _cutlass.Int32(10)
                                    sMetaU[0] = next_pref1
                                    sMeta[3] = rem_k1
                                    found1 = _cutlass.Int32(1)
                                cur_c1 = cur_c1 + cnt_b1
                    _cute.arch.sync_threads()

                    done_exact = sMeta[1]
                    done_shift = sMeta[2]
                    pref_u = sMetaU[0]
                    rk_v = sMeta[3]

                # ---- Pass 2 (bits 9..0, 10-bit = 1,024 bins, sWarpTot[8..15]) ----
                if done_exact == _cutlass.Int32(0):
                    _sts128_zero(sHist_base + _cutlass.Uint32(tidx << _cutlass.Int32(4)))
                    _cute.arch.sync_threads()

                    v_idx2 = tidx
                    while v_idx2 < n_v4_pad:
                        _lds128_hist10_pass2(
                            sKeys_base + _cutlass.Uint32(v_idx2 << _cutlass.Int32(4)),
                            sHist_base,
                            pref_u,
                        )
                        v_idx2 = v_idx2 + _cutlass.Int32(256)
                    _cute.arch.sync_threads()

                    t_sum2 = _cutlass.Int32(0)
                    bin_hi2 = _cutlass.Int32(1023) - (tidx << _cutlass.Int32(2))
                    for j_i in _cutlass.range_constexpr(4):
                        t_sum2 = t_sum2 + _cutlass.Int32(sHist[bin_hi2 - _cutlass.Int32(j_i)])

                    w_inc2 = _WARP_SCAN_UP_1(t_sum2)
                    w_inc2 = _WARP_SCAN_UP_2(w_inc2)
                    w_inc2 = _WARP_SCAN_UP_4(w_inc2)
                    w_inc2 = _WARP_SCAN_UP_8(w_inc2)
                    w_inc2 = _WARP_SCAN_UP_16(w_inc2)
                    if lane_id == _cutlass.Int32(31):
                        sWarpTot[_cutlass.Int32(8) + warp_id] = w_inc2
                    _cute.arch.sync_threads()

                    w_pre2 = _cutlass.Int32(0)
                    for w_i in _cutlass.range_constexpr(8):
                        if _cutlass.Int32(w_i) < warp_id:
                            w_pre2 = w_pre2 + sWarpTot[8 + w_i]
                    post2 = w_pre2 + w_inc2
                    pre2 = post2 - t_sum2
                    if (pre2 < rk_v) & (post2 >= rk_v):
                        cur_c2 = pre2
                        found2 = _cutlass.Int32(0)
                        for j_i in _cutlass.range_constexpr(4):
                            if found2 == _cutlass.Int32(0):
                                b_cur2 = bin_hi2 - _cutlass.Int32(j_i)
                                cnt_b2 = _cutlass.Int32(sHist[b_cur2])
                                if cur_c2 + cnt_b2 >= rk_v:
                                    rem_k2 = rk_v - cur_c2
                                    next_pref2 = (pref_u << _cutlass.Uint32(10)) | _cutlass.Uint32(b_cur2)
                                    sMeta[1] = _cutlass.Int32(1) if cnt_b2 == rem_k2 else _cutlass.Int32(0)
                                    sMeta[2] = _cutlass.Int32(0)
                                    sMetaU[0] = next_pref2
                                    sMeta[3] = rem_k2
                                    found2 = _cutlass.Int32(1)
                                cur_c2 = cur_c2 + cnt_b2
                    _cute.arch.sync_threads()

                    done_exact = sMeta[1]
                    done_shift = sMeta[2]
                    pref_u = sMetaU[0]
                    rk_v = sMeta[3]

                # ---- 4x-Wider Single-Sync-Per-1024-Blocks Ascending Emit with Exact Tie-Breaking ----
                ds_u = _cutlass.Uint32(done_shift)
                out_written = _cutlass.Int32(0)
                ties_seen = _cutlass.Int32(0)

                for pt in _cutlass.range(0, n_tiles4):
                    if out_written < k_i32:
                        buf = pt & _cutlass.Int32(1)
                        p0 = (pt << _cutlass.Int32(10)) + (tidx << _cutlass.Int32(2))
                        k0 = _cutlass.Uint32(0)
                        k1 = _cutlass.Uint32(0)
                        k2 = _cutlass.Uint32(0)
                        k3 = _cutlass.Uint32(0)
                        if p0 < p_end_pad4:
                            k0 = sKeys[p0]
                            k1 = sKeys[p0 + _cutlass.Int32(1)]
                            k2 = sKeys[p0 + _cutlass.Int32(2)]
                            k3 = sKeys[p0 + _cutlass.Int32(3)]

                        gt0 = _cutlass.Int32(0)
                        gt1 = _cutlass.Int32(0)
                        gt2 = _cutlass.Int32(0)
                        gt3 = _cutlass.Int32(0)
                        eq0 = _cutlass.Int32(0)
                        eq1 = _cutlass.Int32(0)
                        eq2 = _cutlass.Int32(0)
                        eq3 = _cutlass.Int32(0)

                        if done_exact != _cutlass.Int32(0):
                            if (k0 != _cutlass.Uint32(0)) & ((k0 >> ds_u) >= pref_u):
                                gt0 = _cutlass.Int32(1)
                            if (k1 != _cutlass.Uint32(0)) & ((k1 >> ds_u) >= pref_u):
                                gt1 = _cutlass.Int32(1)
                            if (k2 != _cutlass.Uint32(0)) & ((k2 >> ds_u) >= pref_u):
                                gt2 = _cutlass.Int32(1)
                            if (k3 != _cutlass.Uint32(0)) & ((k3 >> ds_u) >= pref_u):
                                gt3 = _cutlass.Int32(1)
                        else:
                            if k0 != _cutlass.Uint32(0):
                                if k0 > pref_u:
                                    gt0 = _cutlass.Int32(1)
                                elif k0 == pref_u:
                                    eq0 = _cutlass.Int32(1)
                            if k1 != _cutlass.Uint32(0):
                                if k1 > pref_u:
                                    gt1 = _cutlass.Int32(1)
                                elif k1 == pref_u:
                                    eq1 = _cutlass.Int32(1)
                            if k2 != _cutlass.Uint32(0):
                                if k2 > pref_u:
                                    gt2 = _cutlass.Int32(1)
                                elif k2 == pref_u:
                                    eq2 = _cutlass.Int32(1)
                            if k3 != _cutlass.Uint32(0):
                                if k3 > pref_u:
                                    gt3 = _cutlass.Int32(1)
                                elif k3 == pref_u:
                                    eq3 = _cutlass.Int32(1)

                        c_gt = gt0 + gt1 + gt2 + gt3
                        c_eq = eq0 + eq1 + eq2 + eq3

                        w_gt_inc = _WARP_SCAN_UP_1(c_gt)
                        w_gt_inc = _WARP_SCAN_UP_2(w_gt_inc)
                        w_gt_inc = _WARP_SCAN_UP_4(w_gt_inc)
                        w_gt_inc = _WARP_SCAN_UP_8(w_gt_inc)
                        w_gt_inc = _WARP_SCAN_UP_16(w_gt_inc)

                        w_eq_inc = _cutlass.Int32(0)
                        if done_exact == _cutlass.Int32(0):
                            w_eq_inc = _WARP_SCAN_UP_1(c_eq)
                            w_eq_inc = _WARP_SCAN_UP_2(w_eq_inc)
                            w_eq_inc = _WARP_SCAN_UP_4(w_eq_inc)
                            w_eq_inc = _WARP_SCAN_UP_8(w_eq_inc)
                            w_eq_inc = _WARP_SCAN_UP_16(w_eq_inc)

                        if lane_id == _cutlass.Int32(31):
                            sWarpGt[buf, warp_id] = w_gt_inc
                            sWarpEq[buf, warp_id] = w_eq_inc
                        _cute.arch.sync_threads()

                        # Compute exact warp prefix counts for both ties and total selected in 1 sync!
                        eq_pre_w = _cutlass.Int32(0)
                        ties_run = ties_seen
                        sel_pre_w = _cutlass.Int32(0)
                        sel_tile_tot = _cutlass.Int32(0)
                        for w_i in _cutlass.range_constexpr(8):
                            wg = sWarpGt[buf, w_i]
                            we = sWarpEq[buf, w_i]
                            eq_take_w = rk_v - ties_run
                            if eq_take_w < _cutlass.Int32(0):
                                eq_take_w = _cutlass.Int32(0)
                            if eq_take_w > we:
                                eq_take_w = we
                            wsel = wg + eq_take_w
                            if _cutlass.Int32(w_i) < warp_id:
                                eq_pre_w = eq_pre_w + we
                                sel_pre_w = sel_pre_w + wsel
                            ties_run = ties_run + we
                            sel_tile_tot = sel_tile_tot + wsel

                        s0 = gt0
                        s1 = gt1
                        s2 = gt2
                        s3 = gt3
                        w_sel_inc = w_gt_inc
                        my_sel = c_gt
                        if done_exact == _cutlass.Int32(0):
                            eq_acc = ties_seen + eq_pre_w + (w_eq_inc - c_eq)
                            if eq0 != _cutlass.Int32(0):
                                if eq_acc < rk_v:
                                    s0 = _cutlass.Int32(1)
                                eq_acc = eq_acc + _cutlass.Int32(1)
                            if eq1 != _cutlass.Int32(0):
                                if eq_acc < rk_v:
                                    s1 = _cutlass.Int32(1)
                                eq_acc = eq_acc + _cutlass.Int32(1)
                            if eq2 != _cutlass.Int32(0):
                                if eq_acc < rk_v:
                                    s2 = _cutlass.Int32(1)
                                eq_acc = eq_acc + _cutlass.Int32(1)
                            if eq3 != _cutlass.Int32(0):
                                if eq_acc < rk_v:
                                    s3 = _cutlass.Int32(1)
                            my_sel = s0 + s1 + s2 + s3
                            w_sel_inc = _WARP_SCAN_UP_1(my_sel)
                            w_sel_inc = _WARP_SCAN_UP_2(w_sel_inc)
                            w_sel_inc = _WARP_SCAN_UP_4(w_sel_inc)
                            w_sel_inc = _WARP_SCAN_UP_8(w_sel_inc)
                            w_sel_inc = _WARP_SCAN_UP_16(w_sel_inc)

                        if my_sel > _cutlass.Int32(0):
                            slot = out_written + sel_pre_w + (w_sel_inc - my_sel)
                            if s0 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k0)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s1 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k1)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(1)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(1)
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s2 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k2)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(2)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(2)
                                        mOutScores[bz, q_i, slot] = sc_f
                                slot = slot + _cutlass.Int32(1)
                            if s3 != _cutlass.Int32(0):
                                if slot < k_i32:
                                    sc_f = _decode_score_key_f32(k3)
                                    if _cutlass.const_expr(self.stage_out):
                                        sOutId[slot] = p0 + _cutlass.Int32(3)
                                        sOutSc[slot] = sc_f
                                    else:
                                        mOutIds[bz, q_i, slot] = p0 + _cutlass.Int32(3)
                                        mOutScores[bz, q_i, slot] = sc_f

                        ties_seen = ties_run
                        out_written = out_written + sel_tile_tot

                if _cutlass.const_expr(self.stage_out):
                    _cute.arch.sync_threads()
                    sOutId_base = _cutlass.Uint32(sOutId.iterator.toint())
                    sOutSc_base = _cutlass.Uint32(sOutSc.iterator.toint())
                    v_k = tidx
                    n_kv4 = _cutlass.Int32(self.k_pick // 4)
                    while v_k < n_kv4:
                        s_off = _cutlass.Uint32(v_k << _cutlass.Int32(4))
                        g_off = _cutlass.Int64(v_k) << _cutlass.Int64(4)
                        _lds128_stg128(sOutId_base + s_off, row_out_id_base + g_off)
                        _lds128_stg128(sOutSc_base + s_off, row_out_sc_base + g_off)
                        v_k = v_k + _cutlass.Int32(256)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mScoreKeys: _cute.Tensor,
            mQActiveEnd: _cute.Tensor,
            mOutIds: _cute.Tensor,
            mOutScores: _cute.Tensor,
        ):
            self.kernel(
                mScoreKeys,
                mQActiveEnd,
                mOutIds,
                mOutScores,
            ).launch(
                grid=(self.q_len, self.batch, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaTopkRadixSelectKernel = None


def get_cute_qsa_topk_radix_select_ffi(
    *,
    batch,
    q_len,
    num_blocks,
    k_pick,
):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k Stage-2 radix selection.

    The returned callable accepts:
    ``(ScoreKeys, QActiveEnd) -> (OutIds, OutScores)``.
    """
    _require_cutlass_sm100()
    b = int(batch)
    ql = int(q_len)
    p = int(num_blocks)
    k = int(k_pick)

    kernel = CuteQsaTopkRadixSelectKernel(
        batch=b,
        q_len=ql,
        num_blocks=p,
        k_pick=k,
    )
    tag = f"radix_v3_b{b}_q{ql}_p{p}_k{k}"
    return _build_cute_topk_ffi_call(
        kernel,
        in_specs=(
            jax.ShapeDtypeStruct((b, ql, p), jnp.int32),
            jax.ShapeDtypeStruct((b, ql), jnp.int32),
        ),
        out_specs=(
            jax.ShapeDtypeStruct((b, ql, k), jnp.int32),
            jax.ShapeDtypeStruct((b, ql, k), jnp.float32),
        ),
        tag=tag,
    )
