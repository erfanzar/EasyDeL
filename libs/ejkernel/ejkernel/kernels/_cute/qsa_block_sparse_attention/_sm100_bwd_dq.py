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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse ``bwd_dq + dSTE`` (``D=256``)."""

import jax
import jax.numpy as jnp

from . import _qsa_helpers as _h
from ._qsa_helpers import F32, I16, I32, I64, U32, _Qsa256Base, ct, cu

if _h.HAS_SM100:
    _b0 = "{{.reg .b32 _p,_mn,_mx; .reg .pred _wm; shfl.sync.bfly.b32 _p,$1,{x},31,0xffffffff; "
    _b1 = "min.s32 _mn,$1,_p; max.s32 _mx,$1,_p; setp.ne.s32 _wm,$2,0; selp.b32 $0,_mx,_mn,_wm;}}"
    _BITONIC_BFLY = {x: _h.asm((_b0 + _b1).format(x=x), "=r,r,r", I32, se=False) for x in (1, 2, 4, 8, 16)}
    _bm = "{.reg .b32 _mn,_mx; .reg .pred _wm; min.s32 _mn,$1,$2; max.s32 _mx,$1,$2; "
    _bitonic_mm = _h.asm(_bm + "setp.ne.s32 _wm,$3,0; selp.b32 $0,_mx,_mn,_wm;}", "=r,r,r,r", I32, se=False)
    _l64 = "{.reg .b32 _lo,_hi; ld.global.nc.v2.b32 {_lo,_hi},[$1]; mov.b64 $0,{_lo,_hi};}"
    _ldg64_i64 = _h.asm(_l64, "=l,l,~{memory}", I64)
    _HLI = "{{.reg .b32 _lo,_hi; mov.b64 {{_lo,_hi}},$1; mov.b32 $0,_{s};}}"
    _lo_i32, _hi_i32 = (_h.asm(_HLI.format(s=s), "=r,l", I32, se=False) for s in ("lo", "hi"))
    _ldg32_i32 = _h.asm("ld.global.nc.b32 $0,[$1];", "=r,l,~{memory}", I32)
    _shfl_idx = _h.asm("shfl.sync.idx.b32 $0,$1,$2,31,0xffffffff;", "=r,r,r", I32, se=False)
    _stg64 = _h.asm("st.global.v2.b32 [$0],{$1,$2};", "l,r,r,~{memory}")
    _red_add_f32 = _h.asm("red.relaxed.gpu.global.add.f32 [$0],$1;", "l,f,~{memory}")
    _st_gf32 = _h.asm("st.global.f32 [$0],$1;", "l,f,~{memory}")
    _md0 = "{.reg .u32 _m; .reg .pred _p; .reg .f32 _x,_pv,_df; and.b32 _m,$6,$7; setp.ne.u32 _p,_m,0; "
    _md1 = "fma.rn.f32 _x,$1,$3,$4; mov.f32 _pv,0f00000000; @_p ex2.approx.ftz.f32 _pv,_x; "
    _masked_ds = _h.asm(_md0 + _md1 + "sub.f32 _df,$2,$5; mul.f32 $0,_pv,_df;}", "=f,f,f,f,f,f,r,r", F32, se=False)
    _s0 = "{.reg .b32 _b; .reg .pred _p0,_p1,_p2; .reg .f32 _a0,_a1,_a2,_a3,_b0,_b1; "
    _s1 = "".join(f"and.b32 _b,$1,{1 << i}; setp.ne.u32 _p{i},_b,0; " for i in range(3))
    _s2 = "selp.f32 _a0,$3,$2,_p0; selp.f32 _a1,$5,$4,_p0; selp.f32 _a2,$7,$6,_p0; selp.f32 _a3,$9,$8,_p0; "
    _s3 = "selp.f32 _b0,_a1,_a0,_p1; selp.f32 _b1,_a3,_a2,_p1; selp.f32 $0,_b1,_b0,_p2;}"
    _select8 = _h.asm(_s0 + _s1 + _s2 + _s3, "=f,r," + "f," * 7 + "f", F32, se=False)
    _mw_dsfull = _h.make_mbar_wait("dq_dsfull", cluster=True)

    def _pack_st(v, idx):
        return ct.select_(v >= I32(0), (v << I32(10)) | idx, I32(0x7FFFFFFF))

    class CuteQsaSortBlockStartsKernel:
        """SMEM Batcher bitonic sorter packing ``BlockStarts[R, HIDX, K]`` into ascending ``(st << 10) | slot``."""

        def __init__(self, *, rows, idx_heads, k_blocks):
            self.rows, self.idx_heads, self.k_blocks = int(rows), int(idx_heads), int(k_blocks)
            if not (1 <= self.k_blocks <= 1024):
                raise ValueError(f"SortBlockStarts supports 1 <= k_blocks <= 1024, got {self.k_blocks}.")
            self.n_pad = 1 << max(6, (self.k_blocks - 1).bit_length())
            self.log2_n, self.num_threads = self.n_pad.bit_length() - 1, self.n_pad // 2

        @cu.kernel
        def kernel(self, mBS: cu.Tensor, mSrt: cu.Tensor):
            tidx, bidx, _, _, _ = _h.tids(False)
            row = bidx
            ih = I32(0)
            if ct.const_expr(self.idx_heads > 1):
                row = bidx // I32(self.idx_heads)
                ih = bidx - row * I32(self.idx_heads)
            smem = _h.utils.SmemAllocator()
            sBuf = _h.stensors(smem, (I32, self.n_pad))[0]
            i0 = tidx << I32(1)
            i1 = i0 + I32(1)
            v0 = I32(0x7FFFFFFF)
            v1 = I32(0x7FFFFFFF)
            r_off = (I64(row) * I64(self.idx_heads) + I64(ih)) * I64(self.k_blocks)
            if ct.const_expr((self.k_blocks % 2) == 0):
                if i1 < I32(self.k_blocks):
                    p01 = _ldg64_i64(I64(mBS.iterator.toint()) + (r_off + I64(i0)) * I64(4))
                    v0 = _pack_st(_lo_i32(p01), i0)
                    v1 = _pack_st(_hi_i32(p01), i1)
            else:
                if i0 < I32(self.k_blocks):
                    v0 = _pack_st(mBS[row, ih, i0], i0)
                if i1 < I32(self.k_blocks):
                    v1 = _pack_st(mBS[row, ih, i1], i1)
            for kl in ct.range_constexpr(1, self.log2_n + 1):
                if ct.const_expr(kl >= 7):
                    sBuf[i0] = v0
                    sBuf[i1] = v1
                    cu.arch.sync_threads()
                    for jl in ct.range_constexpr(kl - 1, 5, -1):
                        lo = ((tidx >> I32(jl)) << I32(jl + 1)) | (tidx & I32((1 << jl) - 1))
                        hi = lo | I32(1 << jl)
                        av = sBuf[lo]
                        bv = sBuf[hi]
                        d0 = I32(1) if (lo & I32(1 << kl)) != I32(0) else I32(0)
                        sBuf[lo] = _bitonic_mm(av, bv, d0)
                        sBuf[hi] = _bitonic_mm(av, bv, I32(1) - d0)
                        cu.arch.sync_threads()
                    v0 = sBuf[i0]
                    v1 = sBuf[i1]
                dd = I32(1) if (i0 & I32(1 << kl)) != I32(0) else I32(0)
                for jr in ct.range_constexpr(min(5, kl - 1), 0, -1):
                    wm = (I32(1) if (tidx & I32(1 << (jr - 1))) != I32(0) else I32(0)) ^ dd
                    v0 = _BITONIC_BFLY[1 << (jr - 1)](v0, wm)
                    v1 = _BITONIC_BFLY[1 << (jr - 1)](v1, wm)
                nv0 = _bitonic_mm(v0, v1, dd)
                v1 = _bitonic_mm(v0, v1, I32(1) - dd)
                v0 = nv0
            if ct.const_expr((self.k_blocks % 2) == 0):
                if i1 < I32(self.k_blocks):
                    _stg64(I64(mSrt.iterator.toint()) + (r_off + I64(i0)) * I64(4), v0, v1)
            else:
                if i0 < I32(self.k_blocks):
                    mSrt[row, ih, i0] = v0
                if i1 < I32(self.k_blocks):
                    mSrt[row, ih, i1] = v1

        @cu.jit
        def __call__(self, stream: _h.drv.CUstream, mBS: cu.Tensor, mSrt: cu.Tensor):
            gd, bk = (self.rows * self.idx_heads, 1, 1), (self.num_threads, 1, 1)
            self.kernel(mBS, mSrt).launch(grid=gd, block=bk, stream=stream)

    class CuteQsaBwdDQ256Kernel(_Qsa256Base):
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA ``dQ + dSTE`` kernel for ``D=256``."""

        def __init__(self, *, k_blocks, block_size, has_ste, is_bshd_kv, **common):
            self._init_common(is_bshd_kv=is_bshd_kv, name="CuteQsaBwdDQ256Kernel", **common)
            self.k_blocks, self.block_size = int(k_blocks), int(block_size)
            self.has_ste = bool(has_ste) and (self.k_blocks > 0)
            # A head pack owns one partial plane. In particular, 24 query
            # heads / 2 KV heads otherwise race six FP32 adds per score.
            self.ste_planes = self.idx_repeat * self.head_subs if self.has_ste else 1

            @cu.struct
            class _S:
                kvk_mbar: cu.struct.MemRange[I64, 8]
                kmn_mbar: cu.struct.MemRange[I64, 8]
                s_mbar: cu.struct.MemRange[I64, 2]
                dp_mbar: cu.struct.MemRange[I64, 2]
                dq_mbar: cu.struct.MemRange[I64, 2]
                ds_done_mbar: cu.struct.MemRange[I64, 2]
                ds_full_mbar: cu.struct.MemRange[I64, 1]
                tmem_dealloc_mbar: I64
                tmem_holding_buf: I32

            self.shared_storage = _S

        @cu.kernel
        def kernel(
            self,
            mk_z: cu.TiledMma,
            mk_a: cu.TiledMma,
            mmn_z: cu.TiledMma,
            mmn_a: cu.TiledMma,
            tma_kk: cu.CopyAtom,
            tKk: cu.Tensor,
            tma_vk: cu.CopyAtom,
            tVk: cu.Tensor,
            tma_kmn: cu.CopyAtom,
            tKmn: cu.Tensor,
            mQ: cu.Tensor,
            mdO: cu.Tensor,
            mLSE: cu.Tensor,
            mDel: cu.Tensor,
            mLo: cu.Tensor,
            mHi: cu.Tensor,
            mBHM: cu.Tensor,
            mSrt: cu.Tensor,
            mQP: cu.Tensor,
            mKVP: cu.Tensor,
            mKV: cu.Tensor,
            mQS: cu.Tensor,
            mKVS: cu.Tensor,
            mdQ: cu.Tensor,
            mdSte: cu.Tensor,
            sQl: cu.ComposedLayout,
            sKVkl: cu.ComposedLayout,
            sKmnl: cu.ComposedLayout,
            sdSl: cu.ComposedLayout,
        ):
            tidx, bidx, wid, rank, leader = _h.tids()
            bz, g_base, idx_h, bi, qcb, my_qb, kt_b, ks_b, kv_sl = self._decode_q_cluster(bidx, rank)
            smem = _h.utils.SmemAllocator()
            dt = self.elem_dtype
            sm_sp = ((dt, sQl), (dt, sQl), (dt, sKVkl), (dt, sKmnl), (dt, sdSl), (I16, 512), (I32, 1))
            sQ, sdO, sKVk, sKmn, sdS, sAct, sNum = _h.stensors(smem, *sm_sp)
            st = smem.allocate(self.shared_storage)
            cl = cu.make_layout((2, 1, 1, 1))
            pkvk, pkmn = _h.pipes(True, cl, (st.kvk_mbar, 4, 16384), (st.kmn_mbar, 4, 16384))
            ms4 = (st.s_mbar, st.dp_mbar, st.dq_mbar, st.ds_done_mbar)
            ps, pdp, pdq, pdsd = _h.pipes(False, cl, *((m, 1, 512) for m in ms4))
            tmem_bar, wg0_bar, wg1_bar, wg2_bar = _h.nbars(384, 128, 128, 128)
            dsf_u = U32(st.ds_full_mbar.data_ptr().toint())
            if tidx == I32(0):
                if leader:
                    _h.mbar_init(dsf_u, U32(4))
                _h.fence_mbar_cluster()
            tmem, tmem_base = _h.alloc_tmem(st, tmem_bar, 9, 512)
            if tidx < I32(256):
                self._load_sq_sw128(tidx, bz, my_qb, g_base, mQ, sQ)
                self._load_sq_sw128(tidx, bz, my_qb, g_base, mdO, sdO)
                cu.arch.fence_view_async_shared()
            else:
                self._find_active_kt(tidx - I32(256), bi, qcb, mBHM, sAct, sNum, wg2_bar)
            tmem_bar.arrive_and_wait()
            cu.arch.cluster_arrive_relaxed()
            cu.arch.cluster_wait()
            n_act = sNum[0]
            tCt_all = _h.init_mma4(tmem_base, mk_z, mk_a, mmn_z, mmn_a)
            if wid >= I32(8):
                _h.set_regs(56, False)
                if n_act > I32(0):
                    if wid == I32(8):
                        sKVkg, sKmng = _h.gmodes(sKVk, sKmn)
                        kvkp, kmnp = _h.pstates(True, 4, 4)
                        tk = mk_z.get_slice(rank)
                        tmn = mmn_z.get_slice(rank)
                        gK = tKk[None, None, kv_sl]
                        gV = tVk[None, None, kv_sl]
                        gKm = tKmn[None, None, kv_sl]
                        kvkp = _h.tma_load(tma_kk, gK, kt_b + I32(sAct[0]), tk, sKVkg, pkvk, kvkp)
                        kvkp = _h.tma_load(tma_vk, gV, kt_b + I32(sAct[0]), tk, sKVkg, pkvk, kvkp)
                        for ti in ct.range(0, n_act):
                            if ti + I32(1) < n_act:
                                kt1 = kt_b + I32(sAct[ti + I32(1)])
                                kvkp = _h.tma_load(tma_kk, gK, kt1, tk, sKVkg, pkvk, kvkp)
                                kvkp = _h.tma_load(tma_vk, gV, kt1, tk, sKVkg, pkvk, kvkp)
                            kmnp = _h.tma_load(tma_kmn, gKm, ks_b + (I32(sAct[ti]) << I32(1)), tmn, sKmng, pkmn, kmnp, 2)
                    elif leader & (wid == I32(9)):
                        kvkc, kmnc = _h.pstates(False, 4, 4)
                        sp, dpp, dqp, dsdp = _h.pstates(True, 1, 1, 1, 1)
                        fs = ((mk_z, 1, sQ), (mk_z, 1, sdO), (mk_z, 0, sKVk), (mmn_z, 1, sdS), (mmn_z, 0, sKmn))
                        tCrQ, tCrdO, tCrKVk, tCrdS, tCrKmn = _h.frags(*fs)
                        n_kb = cu.size(tCrQ, mode=[2])
                        mk = (mk_z, mk_a, pkvk, n_kb)
                        kvkc, sp = _h.mma_k(mk, kvkc, tCt_all[None, None, None, 0], tCrQ, tCrKVk, 4, ps, sp)
                        kvkc, dpp = _h.mma_k(mk, kvkc, tCt_all[None, None, None, 1], tCrdO, tCrKVk, 4, pdp, dpp)
                        pdq.producer_acquire(dqp)
                        for km in ct.range(0, n_act):
                            if km + I32(1) < n_act:
                                kvkc, sp = _h.mma_k(mk, kvkc, tCt_all[None, None, None, 0], tCrQ, tCrKVk, 4, ps, sp)
                                kvkc, dpp = _h.mma_k(mk, kvkc, tCt_all[None, None, None, 1], tCrdO, tCrKVk, 4, pdp, dpp)
                            _mw_dsfull(dsf_u, U32(km & I32(1)))
                            pdsd.producer_acquire(dsdp)
                            if km == I32(0):
                                kmnc = _h.mma_mn2x2(mmn_z, mmn_a, tCt_all, tCrdS, None, tCrKmn, pkmn, kmnc, n_kb)
                            else:
                                kmnc = _h.mma_mn2x2(mmn_a, mmn_a, tCt_all, tCrdS, None, tCrKmn, pkmn, kmnc, n_kb)
                            dsdp = _h.pstep(pdsd, dsdp, True)
                        dqp = _h.pstep(pdq, dqp, True)
            else:
                _h.set_regs(224)
                hid, twg, lane, ch_off = _h.wg_ids(tidx, wid)
                sc, dpc, dqc, dsdc = _h.pstates(False, 1, 1, 1, 1)
                s_2d = _h.sl2d(tCt_all, 0)
                dp_2d = _h.sl2d(tCt_all, 1)
                t2p32, tDc32, rloc = _h.make_t2r(s_2d, (128, 32), _h.tcgen05.Repetition.x32, twg)
                t2p16, tDc16, _ = _h.make_t2r(s_2d, (128, 16), _h.tcgen05.Repetition.x16, twg)
                s0, s1, tmp = _h.rmems((tDc32.shape, F32), (tDc32.shape, F32), (tDc16.shape, F32))
                goff = rloc & I32(self.gp_mask)
                glead = lane & I32(32 - self.g_pack)
                sub_m = U32((1 << self.g_pack) - 1) << U32(glead)
                my_q, my_q_ok, my_row, my_qs, my_qp = self._row_q_meta(my_qb, rloc, bz, mQS, mQP)
                neg_l = F32(0.0)
                dv = F32(0.0)
                lse_ok = I32(0)
                if my_q_ok:
                    lr = mLSE[my_row, g_base + goff]
                    lse_ok = I32(1) if lr > F32(-1.0e29) else I32(0)
                    neg_l = F32(0.0) - lr if lse_ok != I32(0) else neg_l
                    dv = mDel[my_row, g_base + goff] if lse_ok != I32(0) else dv
                sdSb = U32(sdS.iterator.toint())
                sdS_row = sdSb + U32(hid) * U32(16384) + U32(rloc) * U32(128)
                sdS_sw = (sdS_row >> U32(7)) & U32(7)
                sl2 = F32(self.scale_log2e)
                ste_ptr = I32(0)
                srt_b, ste_b, mdQ_b = _h.addrs("i", mSrt, mdSte, mdQ)
                ste_rb = (I64(my_row) * I64(self.idx_heads) + I64(idx_h)) * I64(self.k_blocks)
                if ct.const_expr(self.ste_planes > 1):
                    plane = (g_base >> I32(self.gp_shift)) - idx_h * I32(self.ste_planes)
                    ste_b = ste_b + I64(plane) * I64(self.batch * self.q_len * self.idx_heads * self.k_blocks * 4)
                for kti in ct.range(0, n_act):
                    ktv = I32(sAct[kti])
                    col_lo = ktv * I32(128) + ch_off
                    col_hi = col_lo + I32(64)
                    ps.consumer_wait(sc)
                    _h.t2r(t2p32, s_2d, hid * I32(2), s0)
                    _h.t2r(t2p32, s_2d, hid * I32(2) + I32(1), s1)
                    ps.consumer_release(sc)
                    sc.advance()
                    mlo_r, mhi_r = self._lmask64(bi, bz, ktv, my_q, hid, lane, my_qs, my_qp, mLo, mHi, mKV, mKVS, mKVP)
                    mlo = mlo_r if lse_ok != I32(0) else U32(0)
                    mhi = mhi_r if lse_ok != I32(0) else U32(0)
                    pdp.consumer_wait(dpc)
                    for c16 in ct.range_constexpr(4):
                        m16 = _h.m16_slice(mlo, mhi, c16)
                        a16 = _h.ballot_nz(m16)
                        if a16 != U32(0):
                            _h.t2r(t2p16, dp_2d, hid * I32(4) + I32(c16), tmp)
                        if ct.const_expr(c16 == 3):
                            pdp.consumer_release(dpc)
                            dpc.advance()
                        off16 = (c16 & 1) * 16
                        dst = _h.pick(c16 < 2, s0, s1)
                        if a16 == U32(0):
                            for j in ct.range_constexpr(16):
                                dst[off16 + j] = F32(0.0)
                        elif _h.ballot_nz(m16 ^ U32(0xFFFF)) == U32(0):
                            for j in ct.range_constexpr(16):
                                dst[off16 + j] = _h.exp2_f32(_h.fma_f32(dst[off16 + j], sl2, neg_l)) * (tmp[j] - dv)
                        else:
                            for j in ct.range_constexpr(16):
                                dst[off16 + j] = _masked_ds(dst[off16 + j], tmp[j], sl2, neg_l, dv, m16, U32(1 << j))
                    if kti >= I32(1):
                        dsdc = _h.pstep(pdsd, dsdc)
                    for hw in ct.range_constexpr(2):
                        if _h.ballot_nz(_h.pick(hw == 0, mlo, mhi)) == U32(0):
                            _h.zero_s128_4(sdS_row, hw * 4, sdS_sw)
                        else:
                            src = _h.pick(hw == 0, s0, s1)
                            for cs in ct.range_constexpr(4):
                                _h.cvt8_sts(self.fp16_i, _h.s128_sw(sdS_row, hw * 4 + cs, sdS_sw), src, cs * 8)
                    cu.arch.fence_view_async_shared()
                    self._wg_sync(hid, wg0_bar, wg1_bar)
                    if twg == I32(0):
                        self._arrive_cta0(leader, dsf_u)
                    # Warp-uniform exact FP32 dSTE (preserves P1 masked-half zeroing fix).
                    if ct.const_expr(self.has_ste):
                        if _h.ballot_nz(mlo_r | mhi_r) != U32(0):
                            if ct.const_expr(self.block_size == 4):
                                for hi_i in ct.range_constexpr(2):
                                    if _h.ballot_nz(_h.pick(hi_i == 0, mlo_r, mhi_r)) != U32(0):
                                        src = _h.pick(hi_i == 0, s0, s1)
                                        for pb8 in ct.range_constexpr(8):
                                            p4 = pb8 * 4
                                            bv = (src[p4] + src[p4 + 1]) + (src[p4 + 2] + src[p4 + 3])
                                            tmp[hi_i * 8 + pb8] = _h.gpack_sum_f32(bv, self.g_pack)
                                    else:
                                        for pb8 in ct.range_constexpr(8):
                                            tmp[hi_i * 8 + pb8] = F32(0.0)
                            scan_p = ste_ptr
                            cond_s = my_q_ok & ((mlo_r | mhi_r) != U32(0)) & (scan_p < I32(self.k_blocks))
                            sgo = I32(1) if cond_s else I32(0)
                            while _h.ballot_nz(U32(sgo)) != U32(0):
                                pk = I32(0x7FFFFFFF)
                                if (sgo != I32(0)) & (scan_p + goff < I32(self.k_blocks)):
                                    pk = _ldg32_i32(srt_b + (ste_rb + I64(scan_p + goff)) * I64(4))
                                stc = pk >> I32(10)
                                ste = stc + I32(self.block_size)
                                is_stop = I32(1)
                                is_past = I32(0)
                                is_una = I32(0)
                                if (sgo != I32(0)) & (pk != I32(0x7FFFFFFF)) & (stc < col_hi):
                                    is_stop = I32(0)
                                    is_past = I32(1) if ste <= col_hi else I32(0)
                                    if ste > col_lo:
                                        if ct.const_expr(self.block_size == 4):
                                            if (stc >= col_lo) & (ste <= col_hi) & ((stc & I32(3)) == I32(0)):
                                                b16 = (stc - col_lo) >> I32(2)
                                                bsa = F32(0.0)
                                                if b16 < I32(8):
                                                    bsa = _select8(b16, *(tmp[i] for i in range(8)))
                                                else:
                                                    bsa = _select8(b16 - I32(8), *(tmp[8 + i] for i in range(8)))
                                                sa = ste_b + (ste_rb + I64(pk & I32(1023))) * I64(4)
                                                _st_gf32(sa, bsa)
                                            else:
                                                is_una = I32(1)
                                        else:
                                            is_una = I32(1)
                                if _h.ballot_nz(U32(is_una)) != U32(0):
                                    for uo in ct.range_constexpr(self.g_pack):
                                        au = is_una
                                        pku = pk
                                        if ct.const_expr(self.g_pack > 1):
                                            au = _shfl_idx(is_una, glead + I32(uo))
                                            pku = _shfl_idx(pk, glead + I32(uo))
                                        if _h.ballot_nz(U32(au)) != U32(0):
                                            bsu = F32(0.0)
                                            if au != I32(0):
                                                stu = pku >> I32(10)
                                                enu = stu + I32(self.block_size)
                                                for h2 in ct.range_constexpr(2):
                                                    src = _h.pick(h2 == 0, s0, s1)
                                                    for g4 in ct.range_constexpr(4):
                                                        k0 = col_lo + I32(h2 * 32 + g4 * 8)
                                                        if (enu > k0) & (stu < k0 + I32(8)):
                                                            for g1 in ct.range_constexpr(8):
                                                                if (k0 + I32(g1) >= stu) & (k0 + I32(g1) < enu):
                                                                    bsu = bsu + src[g4 * 8 + g1]
                                            bsu = _h.gpack_sum_f32(bsu, self.g_pack)
                                            if (au != I32(0)) & (goff == I32(0)):
                                                _red_add_f32(ste_b + (ste_rb + I64(pku & I32(1023))) * I64(4), bsu)
                                bp = _h.ballot_u32(is_past)
                                bs_bm = _h.ballot_u32(is_stop)
                                if sgo != I32(0):
                                    np_h = _h.popc_u32(bp & sub_m)
                                    ste_ptr = scan_p + np_h if np_h > I32(0) else ste_ptr
                                    scan_p = scan_p + I32(self.g_pack)
                                    stop_w = ((bs_bm & sub_m) != U32(0)) | (scan_p >= I32(self.k_blocks))
                                    sgo = I32(0) if stop_w else sgo
                sc_f = F32(self.scale_f)
                if n_act == I32(0):
                    if hid == I32(0):
                        self._store_q_out(True, twg, I64(0), bz, my_qb, g_base, U32(0), mdQ_b)
                else:
                    dsdc = _h.pstep(pdsd, dsdc)
                    pdq.consumer_wait(dqc)
                    sEh = sdSb + U32(hid) * U32(16384)
                    for dh in ct.range_constexpr(2):
                        dq_2d = _h.sl2d(tCt_all, 2 + dh)
                        _h.t2r(t2p32, dq_2d, hid * I32(2), s0)
                        _h.t2r(t2p32, dq_2d, hid * I32(2) + I32(1), s1)
                        for c8e in ct.range_constexpr(4):
                            _h.cvt8_sts(self.fp16_i, _h.s128_sw(sdS_row, c8e, sdS_sw), s0, c8e * 8, sc_f)
                            _h.cvt8_sts(self.fp16_i, _h.s128_sw(sdS_row, 4 + c8e, sdS_sw), s1, c8e * 8, sc_f)
                        self._q_epi_dh(dh, hid, twg, ch_off, bz, my_qb, g_base, sEh, mdQ_b, wg0_bar, wg1_bar)
                    pdq.consumer_release(dqc)
                    dqc.advance()
            _h.finish_tmem(tmem, tmem_base)

        @cu.jit
        def __call__(
            self,
            stream: _h.drv.CUstream,
            mQ: cu.Tensor,
            mK: cu.Tensor,
            mV: cu.Tensor,
            mdO: cu.Tensor,
            mLSE: cu.Tensor,
            mDel: cu.Tensor,
            mLo: cu.Tensor,
            mHi: cu.Tensor,
            mBHM: cu.Tensor,
            mSrt: cu.Tensor,
            mQP: cu.Tensor,
            mKVP: cu.Tensor,
            mKV: cu.Tensor,
            mQS: cu.Tensor,
            mKVS: cu.Tensor,
            _mdSte_in: cu.Tensor,
            mdQ: cu.Tensor,
            mdSte: cu.Tensor,
        ):
            mk_z, mk_a, mmn_z, mmn_a = _h.make_mma(self.elem_dtype, (256, 128), self.cta_group, (0, 0, 1, 1))
            mKk, mVk = _h.perms([0, 2, 1] if self.is_bshd_kv else [1, 2, 0], mK, mV)
            mKmn = _h.perm(mK, [2, 0, 1] if self.is_bshd_kv else [2, 1, 0])
            tl, dt = (256, 128, 64), self.elem_dtype
            sQl, sKVkl, sKmnl, sdSl = _h.smem_lays(tl, dt, (mk_z, 1, 4), (mk_z, 0, 4), (mmn_z, 0, 4), (mmn_z, 1, 2))
            tp = ((0, mKk, sKVkl, mk_z), (0, mVk, sKVkl, mk_z), (0, mKmn, sKmnl, mmn_z))
            tma_kk, tKk, tma_vk, tVk, tma_kmn, tKmn = _h.tma_pairs(self.cta_group, tl, *tp)
            gd = (self.num_q_clusters * self.h_total * 2, 1, 1)
            self.kernel(
                mk_z,
                mk_a,
                mmn_z,
                mmn_a,
                tma_kk,
                tKk,
                tma_vk,
                tVk,
                tma_kmn,
                tKmn,
                mQ,
                mdO,
                mLSE,
                mDel,
                mLo,
                mHi,
                mBHM,
                mSrt,
                mQP,
                mKVP,
                mKV,
                mQS,
                mKVS,
                mdQ,
                mdSte,
                sQl,
                sKVkl,
                sKmnl,
                sdSl,
            ).launch(grid=gd, block=(384, 1, 1), cluster=(2, 1, 1), min_blocks_per_mp=1, stream=stream)

else:  # pragma: no cover
    CuteQsaSortBlockStartsKernel = CuteQsaBwdDQ256Kernel = None


def get_cute_qsa_bwd_dq_d256_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable for QSA sparse ``bwd_dq + dSTE`` (``D=256``)."""
    dt, is_fp16, is_bshd = _h.qsa_shapes(kw, "CuteQsaBwdDQ256Kernel")
    k = CuteQsaBwdDQ256Kernel(is_fp16=is_fp16, is_bshd_kv=is_bshd, **kw)
    S, r, f32 = jax.ShapeDtypeStruct, k.batch * k.q_len, jnp.float32
    q_sh, kv_sh = (r, k.num_heads, 256), k.kv_sh3d(is_bshd)
    ste_sh, aux = ((r * k.ste_planes, k.idx_heads, k.k_blocks) if k.has_ste else (1, 1, 1)), k.aux_specs()
    sq, skv, sl = S(q_sh, dt), S(kv_sh, dt), S((r, k.num_heads), f32)
    h6 = (sq, skv, skv, sq, sl, sl)
    in_s = (*h6, *aux[:3], S((r, k.idx_heads, max(1, k.k_blocks)), jnp.int32), *aux[3:], S(ste_sh, f32))
    tag = k.tag("bwddq256v9", is_bshd, f"_kb{k.k_blocks}_bs{k.block_size}_st{int(k.has_ste)}_planes{k.ste_planes}")
    raw = _h.build_ffi(k, in_s, (sq, S(ste_sh, f32)), tag, aliases={15: 1})
    sp = (S((r, k.idx_heads, k.k_blocks), jnp.int32),)
    s_k = CuteQsaSortBlockStartsKernel(rows=r, idx_heads=k.idx_heads, k_blocks=k.k_blocks) if k.has_ste else None
    s_ffi = _h.build_ffi(s_k, sp, sp, f"sortblkv7_r{r}_h{k.idx_heads}_k{k.k_blocks}") if s_k else None

    def _call(q, kk, v, do, lse, dl, mlo, mhi, bhm, blk, *t):
        srt = s_ffi(blk)[0] if s_ffi is not None else blk
        if k.ste_planes > 1:
            t = (*t[:-1], jnp.zeros(ste_sh, f32))
        dq, ds = raw(q, _h.prep3d(kk, kv_sh, is_bshd), _h.prep3d(v, kv_sh, is_bshd), do, lse, dl, mlo, mhi, bhm, srt, *t)
        if k.ste_planes > 1:
            ds = ds.reshape(k.ste_planes, r, k.idx_heads, k.k_blocks).sum(axis=0)
        return dq, ds

    return _call
