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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse ``bwd_dkv`` v13 (``D=256``)."""

import jax
import jax.numpy as jnp

from . import _qsa_helpers as _h
from ._qsa_helpers import F32, I16, I32, I64, U32, _Qsa256Base, ct, cu, has_blackwell_cute_qsa_dkv_support

if _h.HAS_SM100:
    _ldg32_u32 = _h.asm("ld.global.nc.b32 $0,[$1];", "=r,l", U32)
    _ldg32_f32 = _h.asm("ld.global.nc.f32 $0,[$1];", "=f,l", F32)
    _la0 = "{.reg .f32 s0,s1,s2,s3,g0,g1,g2,g3; ld.shared::cta.v4.f32 {s0,s1,s2,s3},[$0]; "
    _la1 = "ld.global.v4.f32 {g0,g1,g2,g3},[$1]; " + "".join(f"add.f32 g{i},g{i},s{i}; " for i in range(4))
    _lds128_add_stg128 = _h.asm(_la0 + _la1 + "st.global.v4.f32 [$1],{g0,g1,g2,g3};}", "r,l,~{memory}")
    _lr = "{.reg .f32 f0,f1,f2,f3; ld.shared::cta.v4.f32 {f0,f1,f2,f3},[$0]; "
    _lds128_red_add = _h.asm(_lr + "red.relaxed.gpu.global.add.v4.f32 [$1],{f0,f1,f2,f3};}", "r,l,~{memory}")
    _pk = "{{.reg .b32 _pk; cvt.rn.{t}x2.f32 _pk,$2,$1; mov.b32 $0,_pk;}}"
    _PACK2 = tuple(_h.asm(_pk.format(t=t), "=f,f,f", F32, se=False) for t in ("bf16", "f16"))
    _dt = "mul.f32 t0,fp0,$2; mul.f32 t1,fp1,$3; cvt.rn.{t}x2.f32 o0,t1,t0; mov.b32 $0,o0;}}"
    _d0 = "{.reg .b32 p0,u0,u1,o0; .reg .f32 fp0,fp1,t0,t1; ld.shared::cta.u32 p0,[$1]; "
    _d0 += "shl.b32 u0,p0,16; and.b32 u1,p0,0xffff0000; mov.b32 fp0,u0; mov.b32 fp1,u1; "
    _d1 = "{.reg .b32 p0,o0; .reg .b16 h0,h1; .reg .f32 fp0,fp1,t0,t1; ld.shared::cta.u32 p0,[$1]; "
    _d1 += "mov.b32 {h0,h1},p0; cvt.f32.f16 fp0,h0; cvt.f32.f16 fp1,h1; "
    _DS2_RO = (_h.asm(_d0 + _dt.format(t="bf16"), "=f,r,f,f", F32), _h.asm(_d1 + _dt.format(t="f16"), "=f,r,f,f", F32))
    _mp0 = "{{.reg .b32 _m0,_m1,_pk; .reg .pred _p0,_p1; .reg .f32 _x0,_x1,_e0,_e1; "
    _mp1 = "and.b32 _m0,$6,{m0}; and.b32 _m1,$6,{m1}; setp.ne.u32 _p0,_m0,0; setp.ne.u32 _p1,_m1,0; "
    _mp2 = "fma.rn.f32 _x0,$1,$3,$4; fma.rn.f32 _x1,$2,$3,$5; mov.f32 _e0,0f00000000; mov.f32 _e1,0f00000000; "
    _mp = _mp0 + _mp1 + _mp2 + "@_p0 ex2.approx.ftz.f32 _e0,_x0; @_p1 ex2.approx.ftz.f32 _e1,_x1; "
    _mp += "cvt.rn.{t}x2.f32 _pk,_e1,_e0; mov.b32 $0,_pk;}}"
    _MS = tuple((hex(1 << (2 * i)), hex(1 << (2 * i + 1))) for i in range(8))
    _M0 = tuple(_h.asm(_mp.format(m0=a, m1=b, t="bf16"), "=f,f,f,f,f,f,r", F32, se=False) for a, b in _MS)
    _M1 = tuple(_h.asm(_mp.format(m0=a, m1=b, t="f16"), "=f,f,f,f,f,f,r", F32, se=False) for a, b in _MS)
    _MASKED_EXP2_PACK2 = (_M0, _M1)
    _bt0 = "shfl.sync.bfly.b32 _y,_x,{s},31,0xffffffff; and.b32 _m,$2,{s}; setp.ne.u32 _p,_m,0; "
    _bt1 = "shr.b32 _ys,_y,{s}; shl.b32 _yl,_y,{s}; selp.b32 _a,_ys,_x,_p; selp.b32 _b,_x,_yl,_p; "
    _bt2 = "mov.b32 _c,{m}; lop3.b32 {o},_a,_b,_c,0xe4; "
    _BS = ((1, "0x55555555"), (2, "0x33333333"), (4, "0x0f0f0f0f"), (8, "0x00ff00ff"), (16, "0x0000ffff"))
    _BTR = "{.reg .b32 _x,_y,_ys,_yl,_a,_b,_c,_m; .reg .pred _p; mov.b32 _x,$1; "
    _BTR += "".join((_bt0 + _bt1 + _bt2).format(s=s, m=m, o="$0" if s == 16 else "_x") for s, m in _BS) + "}"
    _bit_transpose32 = _h.asm(_BTR, "=r,r,r", U32)
    _MWT = ("dkv_pfull", "dkv_dstfull", "dkv_epi_dv2", "dkv_epi_dk")
    _mw_pfull, _mw_dstfull, _mw_epi_dv2, _mw_epi_dk = (_h.make_mbar_wait(t, cluster=True) for t in _MWT)

    def _z8(buf, r: int, off: int):
        for z in range(8):
            buf[r, off + z] = F32(0.0)

    def _add16(acc, r: int, tmp):
        for j in range(16):
            acc[r, j] = acc[r, j] + tmp[j]

    class CuteQsaBwdDKV256Kernel(_Qsa256Base):
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA ``dK/dV`` kernel (v13) for ``D=256``."""

        def __init__(self, *, has_tails, is_bshd, g_splits=1, **common):
            self._init_common(**common)
            self.has_tails, self.is_bshd, self.g_splits = bool(has_tails), bool(is_bshd), int(g_splits)
            if self.q_per_group % self.g_splits != 0:
                raise ValueError(f"g_splits ({self.g_splits}) must divide q_per_group ({self.q_per_group}).")
            self.fast_causal_start = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
            self.g_sub, self.h_grid = self.q_per_group // self.g_splits, self.num_groups * self.g_splits
            self.h_total, self.use_atomic = self.batch * self.h_grid, (self.kv_repeat > 1) or (self.g_splits > 1)
            self.need_zero = (not self.use_atomic) and (not self.has_tails)
            self.num_k_tiles, self.num_qp_total = (self.kv_len + 255) // 256, (self.q_len + 127) // 128
            if self.num_qp_total > 512:
                raise ValueError(f"CuteQsaBwdDKV256Kernel supports num_qp_total <= 512, got {self.num_qp_total}.")
            self.use_k_grp8 = (self.h_total >= 8) and (self.num_k_tiles >= 16) and ((self.num_k_tiles % 8) == 0)

            @cu.struct
            class _S:
                kv_mbar: cu.struct.MemRange[I64, 16]
                qdok_mbar: cu.struct.MemRange[I64, 16]
                st_mbar: cu.struct.MemRange[I64, 2]
                dpt_mbar: cu.struct.MemRange[I64, 2]
                dv_mbar: cu.struct.MemRange[I64, 2]
                dv1_mbar: cu.struct.MemRange[I64, 2]
                dk_mbar: cu.struct.MemRange[I64, 2]
                ptdst_done_mbar: cu.struct.MemRange[I64, 2]
                sdst_done_mbar: cu.struct.MemRange[I64, 2]
                pt_full_mbar: cu.struct.MemRange[I64, 1]
                dst_full_mbar: cu.struct.MemRange[I64, 1]
                epi_mbar0: cu.struct.MemRange[I64, 1]
                epi_mbar1: cu.struct.MemRange[I64, 1]
                tmem_dealloc_mbar: I64
                tmem_holding_buf: I32

            self.shared_storage = _S

        def _decode_dkv(self, bidx, rank):
            cx, ht = bidx >> I32(1), I32(self.h_total)
            if self.use_k_grp8:
                n8 = I32(self.h_total * 8)
                gr = cx - (cx // n8) * n8
                bh, kt = gr >> I32(3), ((cx // n8) << I32(3)) + (gr & I32(7))
            else:
                kt, bh = cx // ht, cx - (cx // ht) * ht
            hg_i = I32(self.h_grid)
            bz, hi = (I32(0), bh) if self.batch == 1 else (bh // hg_i, bh - (bh // hg_i) * hg_i)
            gs, qpg = self.g_splits, I32(self.q_per_group)
            grp = hi if gs == 1 else hi // I32(gs)
            g_base = hi * qpg if gs == 1 else grp * qpg + (hi - grp * I32(gs)) * I32(self.g_sub)
            kvh = grp if self.kv_repeat == 1 else grp // I32(self.kv_repeat)
            ih = grp if self.idx_repeat == 1 else grp // I32(self.idx_repeat)
            bi, kcb, kx0, nqp_t = bz * I32(self.idx_heads) + ih, kt * I32(256), kt << I32(1), I32(self.num_qp_total)
            my_kx = kx0 + rank
            nqp = nqp_t - _h.min_i32(kcb >> I32(7), nqp_t) if self.fast_causal_start else nqp_t
            mxs, mkb = _h.min_i32(my_kx, I32(self.tiles_128 - 1)), kcb + rank * I32(128)
            r0 = (bz, g_base, kvh, bi, kx0, my_kx, mxs, mkb, nqp)
            if self.is_bshd and self.batch > 1:
                t = (bz * I32(self.kv_len // 256) + kt, bz * I32(self.q_len // 128), bz * I32(self.q_len // 64), kvh)
                return r0 + t
            return (*r0, kt, I32(0), I32(0), kvh if self.is_bshd else bz * I32(self.num_kv_heads) + kvh)

        def _store_v4(self, sa, ga):
            fn = _lds128_red_add if self.use_atomic else (_lds128_add_stg128 if self.has_tails else _h.lds128_stg128)
            fn(sa, ga)

        def _q_sl(self, bz, h):
            return h if self.is_bshd else bz * I32(self.num_heads) + h

        @cu.jit
        def _pub_sPT(self, hid, ti, leader, sP_row, sP_sw, dsp, b0, b1, u):
            for w4 in ct.range_constexpr(4):
                for dhi in ct.range_constexpr(2):
                    _h.st_v4_2d(_h.s128_sw(sP_row, dhi * 4 + w4, sP_sw), dsp, dhi, w4 * 4)
            cu.arch.fence_view_async_shared()
            self._wg_sync(hid, b0, b1)
            if ti == I32(0):
                self._arrive_cta0(leader, u)

        @cu.jit
        def _load_q_mask32(self, qi, my_kx, mb_i64, bz, mQS, mQP):
            rm = U32(0)
            qsm = I32(-1)
            qpm = I32(-1)
            if (qi < I32(self.q_len)) & (my_kx < I32(self.tiles_128)):
                qr = bz * I32(self.q_len) + qi
                qok = I32(1)
                if ct.const_expr(self.has_segments):
                    qsm = mQS[qr]
                    qok = I32(0) if qsm < I32(0) else qok
                if ct.const_expr(self.need_kv_pos):
                    qpm = mQP[qr]
                if qok != I32(0):
                    rm = _ldg32_u32(mb_i64 + I64(qi) * I64(8))
            return rm, qsm, qpm

        @cu.jit
        def _epi_store(self, cfg: ct.Constexpr, rl, c4u, my_cnt, sEb, g0):
            n_rb, st_r, sw_m, zero = cfg
            row_b = I64(self.num_kv_heads * 1024)
            for rb in ct.range_constexpr(n_rb):
                r = I32(rb * st_r) + rl
                if r < my_cnt:
                    if ct.const_expr(zero):
                        _h.stg128_zero(g0 + I64(r) * row_b)
                    else:
                        sa = sEb + U32(r) * U32((sw_m + 1) * 16) + (c4u ^ (U32(r) & U32(sw_m))) * U32(16)
                        self._store_v4(sa, g0 + I64(r) * row_b)

        @cu.jit
        def _sync_epi(self, hid, b0, b1, rl, c4u, cnt, sEb, ga):
            self._wg_sync(hid, b0, b1)
            self._epi_store((8, 16, 7, False), rl, c4u, cnt, sEb, ga)
            self._wg_sync(hid, b0, b1)

        @cu.jit
        def _kv_epi_base(self, bz, my_kb, kv_h):
            my_cnt = _h.max_i32(I32(0), _h.min_i32(I32(128), I32(self.kv_len) - my_kb))
            r0 = (I64(bz) * I64(self.kv_len) + I64(my_kb)) * I64(self.num_kv_heads) + I64(kv_h)
            return my_cnt, r0 * I64(256)

        @cu.kernel
        def kernel(
            self,
            mk_z: cu.TiledMma,
            mk_a: cu.TiledMma,
            mmn_z: cu.TiledMma,
            mmn_a: cu.TiledMma,
            tma_k: cu.CopyAtom,
            tK: cu.Tensor,
            tma_v: cu.CopyAtom,
            tV: cu.Tensor,
            tma_qk: cu.CopyAtom,
            tQk: cu.Tensor,
            tma_dok: cu.CopyAtom,
            tdOk: cu.Tensor,
            tma_domn: cu.CopyAtom,
            tdOmn: cu.Tensor,
            tma_qmn: cu.CopyAtom,
            tQmn: cu.Tensor,
            mLSE: cu.Tensor,
            mDel: cu.Tensor,
            mLo: cu.Tensor,
            mHi: cu.Tensor,
            mBHM: cu.Tensor,
            mQP: cu.Tensor,
            mKVP: cu.Tensor,
            mKV: cu.Tensor,
            mQS: cu.Tensor,
            mKVS: cu.Tensor,
            mdK: cu.Tensor,
            mdV: cu.Tensor,
            sKVl: cu.ComposedLayout,
            sQdOkl: cu.ComposedLayout,
            sQdOmnl: cu.ComposedLayout,
            sPTl: cu.ComposedLayout,
        ):
            tidx, bidx, wid, rank, leader = _h.tids()
            bz, g_base, kv_h, bi, kx0, my_kx, mxs, my_kb, nqp_r, kt_t, qt_b, qs_b, kv_sl = self._decode_dkv(bidx, rank)
            smem = _h.utils.SmemAllocator()
            dt = self.elem_dtype
            sm_sp = ((dt, sKVl), (dt, sKVl), (dt, sQdOkl), (dt, sPTl), (I16, 512), (F32, 128), (F32, 128))
            sK, sV, sQdOk, sPT, sAct, sL, sD, sLok, sNum = _h.stensors(smem, *sm_sp, (U32, 4), (I32, 1))
            sQdOmn = cu.make_tensor(sQdOk.iterator, sQdOmnl.outer if hasattr(sQdOmnl, "outer") else sQdOmnl)
            st = smem.allocate(self.shared_storage)
            cl = cu.make_layout((2, 1, 1, 1))
            pkv, pqdo = _h.pipes(True, cl, (st.kv_mbar, 8, 32768), (st.qdok_mbar, 8, 16384))
            ps7 = (st.st_mbar, st.dpt_mbar, st.dv_mbar, st.dv1_mbar, st.dk_mbar, st.ptdst_done_mbar, st.sdst_done_mbar)
            pc7 = ((m, 1, 256 if i == 2 else 512) for i, m in enumerate(ps7))
            pst, pdpt, pdv, pdv1, pdk, pptd, psdsd = _h.pipes(False, cl, *pc7)
            tmem_bar, wg0_bar, wg1_bar, wg2_bar, wg3_bar = _h.nbars(512, 128, 128, 128, 128)
            ptf_u, dstf_u, epi0_u, epi1_u = _h.addrs("p", st.pt_full_mbar, st.dst_full_mbar, st.epi_mbar0, st.epi_mbar1)
            if tidx == I32(0):
                if leader:
                    _h.mbar_init(ptf_u, U32(4))
                    _h.mbar_init(dstf_u, U32(4))
                _h.mbar_init(epi0_u, U32(2))
                _h.mbar_init(epi1_u, U32(1))
                _h.fence_mbar_cluster()
            if tidx >= I32(384):
                pt3 = tidx - I32(384)
                kx1 = _h.min_i32(kx0 + I32(1), I32(self.tiles_128 - 1))
                for pit in ct.range_constexpr(4):
                    pqs = I32(pit * 128) + pt3
                    if pqs < nqp_r:
                        pq0 = (I32(self.num_qp_total - 1) - pqs) << I32(1)
                        pq1 = _h.min_i32(pq0 + I32(1), I32(self.num_qb - 1))
                        pa = mBHM[bi, kx0, pq0] | mBHM[bi, kx0, pq1] | mBHM[bi, kx1, pq0] | mBHM[bi, kx1, pq1]
                        sAct[pqs] = I16(1) if pa != I32(0) else I16(0)
                wg3_bar.arrive_and_wait()
                self._pack_active(pt3, nqp_r, sAct, sNum, self.num_qp_total - 1)
            tmem, tmem_base = _h.alloc_tmem(st, tmem_bar, 13, 512, True, True)
            n_aqp = sNum[0]
            tot_it = n_aqp * I32(self.g_sub)
            tCt_all = _h.init_mma4(tmem_base, mk_z, mk_a, mmn_z, mmn_a)
            if wid >= I32(12):
                _h.set_regs(48, False)
                if tot_it > I32(0):
                    if wid == I32(12):
                        tk = mk_z.get_slice(rank)
                        tmn = mmn_z.get_slice(rank)
                        sKg, sVg, sQkg, sQmng = _h.gmodes(sK, sV, sQdOk, sQdOmn)
                        kvp, qdop = _h.pstates(True, 8, 8)
                        kvp = _h.tma_load(tma_k, tK[None, None, kv_sl], kt_t, tk, sKg, pkv, kvp, 1)
                        kvp = _h.tma_load(tma_v, tV[None, None, kv_sl], kt_t, tk, sVg, pkv, kvp, 1)
                        qs0 = self._q_sl(bz, g_base)
                        qt0 = qt_b + I32(sAct[0])
                        qdop = _h.tma_load(tma_qk, tQk[None, None, qs0], qt0, tk, sQkg, pqdo, qdop)
                        qdop = _h.tma_load(tma_dok, tdOk[None, None, qs0], qt0, tk, sQkg, pqdo, qdop)
                        for qst in ct.range(0, n_aqp):
                            qp = I32(sAct[qst])
                            for gl in ct.range(0, self.g_sub):
                                qsl = self._q_sl(bz, g_base + gl)
                                has_n = I32(0)
                                qt1 = qt_b + qp
                                by1 = g_base + gl + I32(1)
                                if gl + I32(1) < I32(self.g_sub):
                                    has_n = I32(1)
                                elif qst + I32(1) < n_aqp:
                                    has_n = I32(1)
                                    qt1 = qt_b + I32(sAct[qst + I32(1)])
                                    by1 = g_base
                                qs1 = qs_b + (qp << I32(1))
                                qsn = self._q_sl(bz, by1)
                                qdop = _h.tma_load(tma_domn, tdOmn[None, None, qsl], qs1, tmn, sQmng, pqdo, qdop, 2)
                                if has_n != I32(0):
                                    qdop = _h.tma_load(tma_qk, tQk[None, None, qsn], qt1, tk, sQkg, pqdo, qdop)
                                qdop = _h.tma_load(tma_qmn, tQmn[None, None, qsl], qs1, tmn, sQmng, pqdo, qdop, 2)
                                if has_n != I32(0):
                                    qdop = _h.tma_load(tma_dok, tdOk[None, None, qsn], qt1, tk, sQkg, pqdo, qdop)
                    elif leader & (wid == I32(13)):
                        kvc, qdoc = _h.pstates(False, 8, 8)
                        stp, dptp, dvp, dv1p, dkp, ptdp, sdsdp = _h.pstates(True, 1, 1, 1, 1, 1, 1, 1)
                        fs = ((mk_z, 1, sK), (mk_z, 1, sV), (mk_z, 0, sQdOk), (mmn_z, 1, sPT), (mmn_z, 0, sQdOmn))
                        tCrK, tCrV, tCrQk, tCrPT, tCrQmn = _h.frags(*fs)
                        n_kb = cu.size(tCrK, mode=[2])
                        mk = (mk_z, mk_a, pqdo, n_kb)
                        mm = (mmn_z, mmn_a, pqdo, n_kb)
                        tCst = tCt_all[None, None, None, 0]
                        tCdpt = tCt_all[None, None, None, 1]
                        for _s in ct.range_constexpr(8):
                            pkv.consumer_wait(kvc)
                            kvc.advance()
                        pdk.producer_acquire(dkp)
                        pdv.producer_acquire(dvp)
                        pdv1.producer_acquire(dv1p)
                        qdoc, stp = _h.mma_k(mk, qdoc, tCst, tCrK, tCrQk, 4, pst, stp)
                        qdoc, dptp = _h.mma_k(mk, qdoc, tCdpt, tCrV, tCrQk, 4, pdpt, dptp)
                        for mi in ct.range(0, tot_it):
                            _mw_pfull(ptf_u, U32(mi & I32(1)))
                            pptd.producer_acquire(ptdp)
                            qdoc = _h.mma_k(mm, qdoc, tCst, tCrPT, tCrQmn, 2)
                            dvp = _h.pstep(pdv, dvp, True)
                            pdpt.producer_acquire(dptp)
                            qdoc = _h.mma_k(mm, qdoc, tCdpt, tCrPT, tCrQmn, 2)
                            dv1p = _h.pstep(pdv1, dv1p, True)
                            ptdp = _h.pstep(pptd, ptdp, True)
                            if mi + I32(1) < tot_it:
                                pdv.producer_acquire(dvp)
                                qdoc, stp = _h.mma_k(mk, qdoc, tCst, tCrK, tCrQk, 4, pst, stp)
                            _mw_dstfull(dstf_u, U32(mi & I32(1)))
                            psdsd.producer_acquire(sdsdp)
                            if mi == I32(0):
                                qdoc = _h.mma_mn2x2(mmn_z, mmn_a, tCt_all, tCrPT, None, tCrQmn, pqdo, qdoc, n_kb)
                            else:
                                qdoc = _h.mma_mn2x2(mmn_a, mmn_a, tCt_all, tCrPT, None, tCrQmn, pqdo, qdoc, n_kb)
                            sdsdp = _h.pstep(psdsd, sdsdp, True)
                            if mi + I32(1) < tot_it:
                                pdv1.producer_acquire(dv1p)
                                qdoc = _h.mma_k(mk, qdoc, tCdpt, tCrV, tCrQk, 4)
                                dptp = _h.pstep(pdpt, dptp, True)
                        dkp = _h.pstep(pdk, dkp, True)
            elif wid < I32(8):
                _h.set_regs(152)
                hid, ti, lane, ch_off = _h.wg_ids(tidx, wid)
                stc, dptc, ptdc, sdsdc, dv1c, dkc = _h.pstates(False, 1, 1, 1, 1, 1, 1)
                st_2d = _h.sl2d(tCt_all, 0)
                dpt_2d = _h.sl2d(tCt_all, 1)
                t2p, tDc, rloc = _h.make_t2r(st_2d, (128, 16), _h.tcgen05.Repetition.x16, ti)
                tmp, dsp, acc = _h.rmems((tDc.shape, F32), ((2, 16), F32), ((4, 16), F32))
                acc.fill(F32(0.0))
                sEb = U32(sPT.iterator.toint()) + U32(hid) * U32(16384)
                sP_row = sEb + U32(rloc) * U32(128)
                sP_sw = (sP_row >> U32(7)) & U32(7)
                my_k = my_kb + rloc
                sl2 = F32(self.scale_log2e)
                ql = I32(self.q_len)
                m_base = I64(mLo.iterator.toint()) if (rloc >> I32(6)) == I32(0) else I64(mHi.iterator.toint())
                t_off = (I64(bi) * I64(self.tiles_128) + I64(mxs)) * I64(self.q_len * 8)
                mb_i64 = m_base + t_off + I64(((rloc >> I32(5)) & I32(1)) << I32(2))
                lse_b, del_b, mdv_b, mdk_b = _h.addrs("i", mLSE, mDel, mdV, mdK)
                gh_off = I64(bz * I32(self.num_heads) + g_base) * I64(self.q_len * 4)
                my_ks = my_k if my_k < I32(self.kv_len) else I32(0)
                row_ok = my_k < I32(self.kv_len)
                if ct.const_expr(self.has_key_valid):
                    row_ok = row_ok & (mKV[bz, my_ks] != I32(0))
                kv_sg = I32(0)
                if ct.const_expr(self.has_segments):
                    kv_sg = mKVS[bz, my_ks]
                    row_ok = row_ok & (kv_sg >= I32(0))
                kv_ps = I32(0)
                if ct.const_expr(self.need_kv_pos):
                    kv_ps = mKVP[bz, my_ks]
                idx = I32(0)
                for qst in ct.range(0, n_aqp):
                    qb = I32(sAct[qst]) * I32(128)
                    qil = qb + ch_off + lane
                    rl_m, qsl_m, qpl_m = self._load_q_mask32(qil, my_kx, mb_i64, bz, mQS, mQP)
                    rh_m, qsh_m, qph_m = self._load_q_mask32(qil + I32(32), my_kx, mb_i64, bz, mQS, mQP)
                    if ct.const_expr((not self.has_segments) and (not self.need_kv_pos)):
                        qml_qp = _bit_transpose32(rl_m, lane)
                        qmh_qp = _bit_transpose32(rh_m, lane)
                    else:
                        qml_qp = U32(0)
                        qmh_qp = U32(0)
                        for rb in ct.range_constexpr(32):
                            bl = I32(1) if (rl_m & U32(1 << rb)) != U32(0) else I32(0)
                            bh_b = I32(1) if (rh_m & U32(1 << rb)) != U32(0) else I32(0)
                            if ct.const_expr(self.has_segments):
                                ksr = _h.SHFL_I32[rb](kv_sg)
                                bl = I32(0) if qsl_m != ksr else bl
                                bh_b = I32(0) if qsh_m != ksr else bh_b
                            if ct.const_expr(self.need_kv_pos):
                                kpr = _h.SHFL_I32[rb](kv_ps)
                                bl = I32(0) if kpr > qpl_m else bl
                                bh_b = I32(0) if kpr > qph_m else bh_b
                            bml = _h.ballot_u32(bl)
                            bmh = _h.ballot_u32(bh_b)
                            if lane == I32(rb):
                                qml_qp = bml
                                qmh_qp = bmh
                    qml_r = qml_qp if row_ok else U32(0)
                    qmh_r = qmh_qp if row_ok else U32(0)
                    for gl in ct.range(0, self.g_sub):
                        gbo = gh_off + I64(gl) * I64(self.q_len * 4)
                        if ti < I32(64):
                            qil_s = qb + ch_off + ti
                            nl = F32(0.0)
                            lok = I32(0)
                            if qil_s < ql:
                                lr = _ldg32_f32(lse_b + gbo + I64(qil_s) * I64(4))
                                nl = F32(0.0) - lr if lr > F32(-1.0e29) else nl
                                lok = I32(1) if lr > F32(-1.0e29) else lok
                            sL[ch_off + ti] = nl
                            lbm = _h.ballot_u32(lok)
                            if lane == I32(0):
                                sLok[hid * I32(2) + (ti >> I32(5))] = lbm
                        else:
                            qid = qb + ch_off + (ti - I32(64))
                            dv_v = F32(0.0)
                            if qid < ql:
                                dv_v = _ldg32_f32(del_b + gbo + I64(qid) * I64(4))
                            sD[ch_off + ti - I32(64)] = dv_v
                        self._wg_sync(hid, wg0_bar, wg1_bar)
                        qml = qml_r & sLok[hid * I32(2)]
                        qmh = qmh_r & sLok[hid * I32(2) + I32(1)]
                        pst.consumer_wait(stc)
                        abits = I32(0)
                        for c16 in ct.range_constexpr(4):
                            m16 = _h.m16_slice(qml, qmh, c16)
                            a16 = _h.ballot_nz(m16)
                            if a16 != U32(0):
                                abits = abits | I32(1 << c16)
                                _h.t2r(t2p, st_2d, hid * I32(4) + I32(c16), tmp)
                            if ct.const_expr(c16 == 3):
                                pst.consumer_release(stc)
                                stc.advance()
                            if a16 == U32(0):
                                _z8(dsp, c16 >> 1, (c16 & 1) * 8)
                            elif _h.ballot_nz(m16 ^ U32(0xFFFF)) == U32(0):
                                for pf in ct.range_constexpr(8):
                                    cb = ch_off + I32(c16 * 16 + pf * 2)
                                    e0 = _h.exp2_f32(_h.fma_f32(tmp[pf * 2], sl2, sL[cb]))
                                    e1 = _h.exp2_f32(_h.fma_f32(tmp[pf * 2 + 1], sl2, sL[cb + I32(1)]))
                                    dsp[c16 >> 1, (c16 & 1) * 8 + pf] = _PACK2[self.fp16_i](e0, e1)
                            else:
                                for ps_i in ct.range_constexpr(8):
                                    cb = ch_off + I32(c16 * 16 + ps_i * 2)
                                    fn = _MASKED_EXP2_PACK2[self.fp16_i][ps_i]
                                    v = fn(tmp[ps_i * 2], tmp[ps_i * 2 + 1], sl2, sL[cb], sL[cb + I32(1)], m16)
                                    dsp[c16 >> 1, (c16 & 1) * 8 + ps_i] = v
                        if idx >= I32(1):
                            sdsdc = _h.pstep(psdsd, sdsdc)
                        self._pub_sPT(hid, ti, leader, sP_row, sP_sw, dsp, wg0_bar, wg1_bar, ptf_u)
                        pdpt.consumer_wait(dptc)
                        for c16 in ct.range_constexpr(4):
                            if (abits & I32(1 << c16)) != I32(0):
                                _h.t2r(t2p, dpt_2d, hid * I32(4) + I32(c16), tmp)
                            if ct.const_expr(c16 == 3):
                                pdpt.consumer_release(dptc)
                                dptc.advance()
                            if (abits & I32(1 << c16)) == I32(0):
                                _z8(dsp, c16 >> 1, (c16 & 1) * 8)
                            else:
                                for sr in ct.range_constexpr(16):
                                    tmp[sr] = tmp[sr] - sD[ch_off + I32(c16 * 16 + sr)]
                                fn = _DS2_RO[self.fp16_i]
                                for h8 in ct.range_constexpr(2):
                                    pc = _h.s128_sw(sP_row, c16 * 2 + h8, sP_sw)
                                    for p2 in ct.range_constexpr(4):
                                        v = fn(pc + U32(p2 * 4), tmp[h8 * 8 + p2 * 2], tmp[h8 * 8 + p2 * 2 + 1])
                                        dsp[c16 >> 1, (c16 & 1) * 8 + h8 * 4 + p2] = v
                        ptdc = _h.pstep(pptd, ptdc)
                        self._pub_sPT(hid, ti, leader, sP_row, sP_sw, dsp, wg0_bar, wg1_bar, dstf_u)
                        pdv1.consumer_wait(dv1c)
                        for v16 in ct.range_constexpr(4):
                            _h.t2r(t2p, dpt_2d, hid * I32(4) + I32(v16), tmp)
                            if ct.const_expr(v16 == 3):
                                pdv1.consumer_release(dv1c)
                                dv1c.advance()
                            _add16(acc, v16, tmp)
                        idx = idx + I32(1)
                if tot_it > I32(0):
                    sdsdc = _h.pstep(psdsd, sdsdc)
                rl = ti >> I32(3)
                c4u = U32(ti & I32(7))
                my_cnt, r256 = self._kv_epi_base(bz, my_kb, kv_h)
                kvh_off = (r256 + I64(ch_off + ((ti & I32(7)) << I32(2)))) * I64(4)
                if tot_it > I32(0):
                    for spv in ct.range_constexpr(2):
                        for v4 in ct.range_constexpr(4):
                            for sb in ct.range_constexpr(2):
                                _h.st_v4_2d(_h.s128_sw(sP_row, sb * 4 + v4, sP_sw), acc, spv * 2 + sb, v4 * 4)
                        ga = mdv_b + kvh_off + I64((128 + spv * 32) * 4)
                        self._sync_epi(hid, wg0_bar, wg1_bar, rl, c4u, my_cnt, sEb, ga)
                elif ct.const_expr(self.need_zero):
                    for spv in ct.range_constexpr(2):
                        ga = mdv_b + kvh_off + I64((128 + spv * 32) * 4)
                        self._epi_store((8, 16, 7, True), rl, c4u, my_cnt, sEb, ga)
                if ti == I32(0):
                    _h.mbar_arr_cta(epi0_u)
                _mw_epi_dk(epi1_u, U32(0))
                if tot_it > I32(0):
                    pdk.consumer_wait(dkc)
                    sc_f = F32(self.scale_f)
                    for dh in ct.range_constexpr(2):
                        dk_2d = _h.sl2d(tCt_all, I32(2 + dh))
                        for k32 in ct.range_constexpr(2):
                            for q16 in ct.range_constexpr(2):
                                _h.t2r(t2p, dk_2d, hid * I32(4) + I32(k32 * 2 + q16), tmp)
                                for kv4 in ct.range_constexpr(4):
                                    sa = _h.s128_sw(sP_row, q16 * 4 + kv4, sP_sw)
                                    _h.st_sv4_f32(sa, *(tmp[kv4 * 4 + i] * sc_f for i in range(4)))
                            ga = mdk_b + kvh_off + I64((dh * 128 + k32 * 32) * 4)
                            self._sync_epi(hid, wg0_bar, wg1_bar, rl, c4u, my_cnt, sEb, ga)
                    pdk.consumer_release(dkc)
                    dkc.advance()
                elif ct.const_expr(self.need_zero):
                    for dh in ct.range_constexpr(2):
                        for k32 in ct.range_constexpr(2):
                            ga = mdk_b + kvh_off + I64((dh * 128 + k32 * 32) * 4)
                            self._epi_store((8, 16, 7, True), rl, c4u, my_cnt, sEb, ga)
            else:
                _h.set_regs(160)
                w2t = tidx - I32(256)
                dvc = _h.pstates(False, 1)[0]
                dv0_2d = _h.sl2d(tCt_all, 0)
                t2p2, tDc2, rloc2 = _h.make_t2r(dv0_2d, (128, 16), _h.tcgen05.Repetition.x16, w2t)
                tdv, wacc = _h.rmems((tDc2.shape, F32), ((8, 16), F32))
                wacc.fill(F32(0.0))
                for _i in ct.range(0, tot_it):
                    pdv.consumer_wait(dvc)
                    for v16 in ct.range_constexpr(8):
                        _h.t2r(t2p2, dv0_2d, v16, tdv)
                        if ct.const_expr(v16 == 7):
                            pdv.consumer_release(dvc)
                            dvc.advance()
                        _add16(wacc, v16, tdv)
                _mw_epi_dv2(epi0_u, U32(0))
                sPTb = U32(sPT.iterator.toint())
                rlf = w2t >> I32(4)
                c4u2 = U32(w2t & I32(15))
                cnt2, r256_2 = self._kv_epi_base(bz, my_kb, kv_h)
                gv2 = I64(mdV.iterator.toint()) + (r256_2 + I64((w2t & I32(15)) << I32(2))) * I64(4)
                if tot_it > I32(0):
                    sE_r = sPTb + U32(rloc2) * U32(256)
                    sE_sw = U32(rloc2) & U32(15)
                    for sub in ct.range_constexpr(2):
                        for k4 in ct.range_constexpr(4):
                            for q4 in ct.range_constexpr(4):
                                _h.st_v4_2d(_h.s128_sw(sE_r, q4 * 4 + k4, sE_sw), wacc, sub * 4 + q4, k4 * 4)
                        wg2_bar.arrive_and_wait()
                        self._epi_store((16, 8, 15, False), rlf, c4u2, cnt2, sPTb, gv2 + I64(sub * 256))
                        wg2_bar.arrive_and_wait()
                elif ct.const_expr(self.need_zero):
                    for sub in ct.range_constexpr(2):
                        self._epi_store((16, 8, 15, True), rlf, c4u2, cnt2, sPTb, gv2 + I64(sub * 256))
                if w2t == I32(0):
                    _h.mbar_arr_cta(epi1_u)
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
            mQP: cu.Tensor,
            mKVP: cu.Tensor,
            mKV: cu.Tensor,
            mQS: cu.Tensor,
            mKVS: cu.Tensor,
            _mdKi: cu.Tensor,
            _mdVi: cu.Tensor,
            mdK: cu.Tensor,
            mdV: cu.Tensor,
        ):
            mk_z, mk_a, mmn_z, mmn_a = _h.make_mma(self.elem_dtype, (256, 128), self.cta_group, (0, 0, 1, 1))
            mKm, mVm, mQk, mdOk = _h.perms([0, 2, 1] if self.is_bshd else [1, 2, 0], mK, mV, mQ, mdO)
            mdOmn, mQmn = _h.perms([2, 0, 1] if self.is_bshd else [2, 1, 0], mdO, mQ)
            tl, dt = (256, 128, 64), self.elem_dtype
            sKVl, sQkl, sQmnl, sPTl = _h.smem_lays(tl, dt, (mk_z, 1, 4), (mk_z, 0, 8), (mmn_z, 0, 8), (mmn_z, 1, 2))
            tp = ((1, mKm, sKVl, mk_z), (1, mVm, sKVl, mk_z), (0, mQk, sQkl, mk_z))
            tp += ((0, mdOk, sQkl, mk_z), (0, mdOmn, sQmnl, mmn_z), (0, mQmn, sQmnl, mmn_z))
            t_k, tK, t_v, tV, t_qk, tQk, t_dok, tdOk, t_domn, tdOmn, t_qmn, tQmn = _h.tma_pairs(self.cta_group, tl, *tp)
            gd = (self.num_k_tiles * self.h_total * 2, 1, 1)
            self.kernel(
                mk_z,
                mk_a,
                mmn_z,
                mmn_a,
                t_k,
                tK,
                t_v,
                tV,
                t_qk,
                tQk,
                t_dok,
                tdOk,
                t_domn,
                tdOmn,
                t_qmn,
                tQmn,
                mLSE,
                mDel,
                mLo,
                mHi,
                mBHM,
                mQP,
                mKVP,
                mKV,
                mQS,
                mKVS,
                mdK,
                mdV,
                sKVl,
                sQkl,
                sQmnl,
                sPTl,
            ).launch(grid=gd, block=(512, 1, 1), cluster=(2, 1, 1), min_blocks_per_mp=1, stream=stream)

else:  # pragma: no cover
    CuteQsaBwdDKV256Kernel = None


def get_cute_qsa_bwd_dkv_d256_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable for QSA sparse ``bwd_dkv`` (``D=256``)."""
    dt, is_fp16, is_bshd = _h.qsa_shapes(kw, "CuteQsaBwdDKV256Kernel", align_q=True)
    kw.setdefault("g_splits", 1)
    k = CuteQsaBwdDKV256Kernel(is_fp16=is_fp16, is_bshd=is_bshd, **kw)
    S, b, ql, hq, f32 = jax.ShapeDtypeStruct, k.batch, k.q_len, k.num_heads, jnp.float32
    dkv_sh, kv_sh = (b, k.kv_len, k.num_kv_heads, 256), k.kv_sh3d(is_bshd)
    q_sh = (b * ql, hq, 256) if is_bshd else (b * hq, ql, 256)
    h6 = (S(q_sh, dt), S(kv_sh, dt), S(kv_sh, dt), S(q_sh, dt), S((b * hq, ql), f32), S((b * hq, ql), f32))
    sd = S(dkv_sh, f32)
    tag = k.tag("dkv256v13", is_bshd, f"_gs{k.g_splits}_t{int(k.has_tails)}")
    raw = _h.build_ffi(k, (*h6, *k.aux_specs(), sd, sd), (sd, sd), tag, aliases={14: 0, 15: 1})

    def _call(q, kk, v, do, lse, dl, mlo, mhi, bhm, qp, kvp, qph, *rest):
        del qph
        lse_b = jnp.reshape(jnp.transpose(jnp.reshape(lse, (b, ql, hq)), (0, 2, 1)), (b * hq, ql))
        dl_b = jnp.reshape(jnp.transpose(jnp.reshape(dl, (b, ql, hq)), (0, 2, 1)), (b * hq, ql))
        a4 = (_h.prep3d(x, s, is_bshd) for x, s in ((q, q_sh), (kk, kv_sh), (v, kv_sh), (do, q_sh)))
        return raw(*a4, lse_b, dl_b, mlo, mhi, bhm, qp, kvp, *rest)

    return _call


__all__ = ("CuteQsaBwdDKV256Kernel", "get_cute_qsa_bwd_dkv_d256_ffi", "has_blackwell_cute_qsa_dkv_support")
