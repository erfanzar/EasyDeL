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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL warp-specialized ``tcgen05`` QSA block top-k scorer."""

import jax
import jax.numpy as jnp

from ..qsa_block_sparse_attention import _qsa_helpers as _h
from ..qsa_block_sparse_attention._qsa_helpers import F32, I32, I64, U32, S, T, ct, cu

if _h.HAS_SM100:

    def _oz(i: int, f0: str, f1: str) -> str:
        a = f"cvt.rn.bf16x2.f32 h{i},{f1},{f0}; shl.b32 u0,h{i},16; and.b32 u1,h{i},0xffff0000; mov.b32 t0,u0; "
        return a + f"mov.b32 t1,u1; sub.f32 r0,{f0},t0; sub.f32 r1,{f1},t1; cvt.rn.bf16x2.f32 l{i},r1,r0; "

    def _oz4(v: str, s0: str, s1: str) -> str:
        b = "".join(_oz(i, f"{v}{2 * i}", f"{v}{2 * i + 1}") for i in range(4))
        return b + f"st.shared::cta.v4.u32 [{s0}],{{h0,h1,h2,h3}}; st.shared::cta.v4.u32 [{s1}],{{l0,l1,l2,l3}}; "

    _G4 = (("a", "$0"), ("b", "g1"), ("c", "g2"), ("d", "g3"))
    _px0 = "{.reg .u64 g1,g2,g3; .reg .u32 s1,s2,s3," + ",".join(f"{v}{i}" for v in "abcd" for i in range(4)) + "; "
    _px1 = "add.u64 g1,$0,$1; add.u64 g2,g1,$1; add.u64 g3,g2,$1; "
    _px2 = "".join(f"ld.global.nc.v4.u32 {{{v}0,{v}1,{v}2,{v}3}},[{g}]; " for v, g in _G4)
    _px3 = "add.u32 s1,$2,$3; add.u32 s2,s1,$3; add.u32 s3,s2,$3; "
    _S4 = (("a", "$2"), ("b", "s1"), ("c", "s2"), ("d", "s3"))
    _px4 = "".join(f"st.shared::cta.v4.u32 [{s}],{{{v}0,{v}1,{v}2,{v}3}}; " for v, s in _S4)
    _ldg_4x128_sts = _h.asm(_px0 + _px1 + _px2 + _px3 + _px4.rstrip() + "}", "l,l,r,r,~{memory}")
    _pf0 = "{.reg .u64 g1,g2,g3; .reg .u32 s0_1,s0_2,s0_3,s1_1,s1_2,s1_3; "
    _pf0 += "".join(f".reg .f32 {v}0,{v}1,{v}2,{v}3,{v}4,{v}5,{v}6,{v}7; " for v in "abcd")
    _pf0 += ".reg .f32 t0,t1,r0,r1; .reg .b32 h0,h1,h2,h3,l0,l1,l2,l3,u0,u1; " + _px1
    _l4f = "ld.global.nc.v4.f32 {{{v}0,{v}1,{v}2,{v}3}},[{g}]; ld.global.nc.v4.f32 {{{v}4,{v}5,{v}6,{v}7}},[{g}+16]; "
    _pf1 = "".join(_l4f.format(v=v, g=g) for v, g in _G4)
    _pf2 = "add.u32 s0_1,$2,$4; add.u32 s0_2,s0_1,$4; add.u32 s0_3,s0_2,$4; "
    _pf2 += "add.u32 s1_1,$3,$4; add.u32 s1_2,s1_1,$4; add.u32 s1_3,s1_2,$4; "
    _F4 = (("a", "$2", "$3"), ("b", "s0_1", "s1_1"), ("c", "s0_2", "s1_2"), ("d", "s0_3", "s1_3"))
    _ldg_4x256_f32_split = _h.asm(_pf0 + _pf1 + _pf2 + "".join(_oz4(*x) for x in _F4) + "}", "l,l,r,r,r,~{memory}")
    _ldg128_nc_sts = _h.asm_cp4("global.nc", "shared::cta", "l,r")
    _lds128_stg128_cs = _h.asm_cp4("shared::cta", "global.cs", "r,l")
    _p1 = "{.reg .f32 f0,f1,f2,f3,f4,f5,f6,f7,t0,t1,r0,r1; .reg .b32 h0,h1,h2,h3,l0,l1,l2,l3,u0,u1; "
    _p1 += "ld.global.nc.v4.f32 {f0,f1,f2,f3},[$0]; ld.global.nc.v4.f32 {f4,f5,f6,f7},[$1]; "
    _ldg256_f32_split = _h.asm(_p1 + _oz4("f", "$2", "$3") + "}", "l,l,r,r,~{memory}")
    _ph0 = "{.reg .b32 p0,p1,p2,p3,h0,h1,h2,h3,l0,l1,l2,l3,u0,u1; .reg .b16 x0,x1; .reg .f32 f0,f1,t0,t1,r0,r1; "
    _ph1 = "ld.global.nc.v4.b32 {p0,p1,p2,p3},[$0]; "
    _pf = "mov.b32 {x0,x1},p%d; cvt.f32.f16 f0,x0; cvt.f32.f16 f1,x1; "
    _ph2 = "".join((_pf % i) + _oz(i, "f0", "f1") for i in range(4))
    _ph3 = "st.shared::cta.v4.u32 [$1],{h0,h1,h2,h3}; st.shared::cta.v4.u32 [$2],{l0,l1,l2,l3};}"
    _ldg128_f16_split = _h.asm(_ph0 + _ph1 + _ph2 + _ph3, "l,r,r,~{memory}")
    _st_su32 = _h.asm("st.shared::cta.u32 [$0],$1;", "r,r,~{memory}")
    _ld_su32 = _h.asm("ld.shared::cta.u32 $0,[$1];", "=r,r,~{memory}", U32)
    _st_gu32 = _h.asm("st.global.u32 [$0],$1;", "l,r,~{memory}")
    _ek0 = "{.reg .f32 _sf,_sfc; .reg .u32 _u,_abs,_pos,_neg,_enc; .reg .pred _pz,_pnnan,_pnninf,_pok,_pvalid,_pge; "
    _ek1 = "mov.f32 _sf,$1; setp.eq.f32 _pz,_sf,0f00000000; selp.f32 _sfc,0f00000000,_sf,_pz; mov.b32 _u,_sfc; "
    _ek2 = "and.b32 _abs,_u,0x7fffffff; setp.le.u32 _pnnan,_abs,0x7f800000; setp.ne.u32 _pnninf,_u,0xff800000; "
    _ek3 = "setp.ne.s32 _pok,$2,0; and.pred _pvalid,_pnnan,_pnninf; and.pred _pvalid,_pvalid,_pok; "
    _ek4 = "setp.lt.u32 _pge,_u,0x80000000; or.b32 _pos,_u,0x80000000; xor.b32 _neg,_u,0xffffffff; "
    _ek5 = "selp.u32 _enc,_pos,_neg,_pge; selp.u32 $0,_enc,0,_pvalid;}"
    _enc_key = _h.asm(_ek0 + _ek1 + _ek2 + _ek3 + _ek4 + _ek5, "=r,f,r", U32, se=False)
    _mw_kfull = _h.make_mbar_wait("topk_score_kfull", cluster=False)

    class CuteQsaTopkScoreKernel:
        """1-CTA ``tcgen05`` warp-specialized QSA block top-k scorer for Blackwell SM100."""

        def __init__(self, **kw):
            for k in ("batch", "q_len", "num_heads", "head_dim", "num_blocks"):
                setattr(self, k, int(kw[k]))
            self.scale_f, self.has_segments = float(kw["sm_scale"]), bool(kw["has_segments"])
            self.q_dk, self.k_dk = int(kw["q_dtype_kind"]), int(kw["k_dtype_kind"])
            h, d, p = self.num_heads, self.head_dim, self.num_blocks
            if not (1 <= h <= 16 and 8 <= d <= 256 and d % 8 == 0 and p > 0):
                raise ValueError(f"Invalid score dims: H={h}, D={d}, P={p}.")
            hs = 1 << (h - 1).bit_length()
            self.h_stride, self.h_shift, self.h_mask = hs, hs.bit_length() - 1, hs - 1
            self.bq, self.bq_half, self.q_flush = 128 // hs, 64 // hs, min(16, 64 // hs)
            self.n_flush, self.num_qt = self.bq_half // self.q_flush, (self.q_len + self.bq - 1) // self.bq
            self.num_k_slices, self.p_vec4 = (d + 63) // 64, (p % 4) == 0
            exact = (self.q_dk == self.k_dk) and (self.q_dk in (1, 2))
            self.elem_dtype = ct.Float16 if (exact and self.q_dk == 2) else ct.BFloat16
            self.q_sl, self.k_sl = (1 if (exact or self.q_dk == 1) else 2), (1 if (exact or self.k_dk == 1) else 2)
            self.cta_group, self.wide_k = _h.tcgen05.CtaGroup.ONE, (self.k_sl >= 2)
            self.n_kl_thr, self.k_rpt, self.k_rst = (256, 4, 32) if self.wide_k else (128, 8, 16)
            self.n_kst = 3 if (self.wide_k and self.num_k_slices <= 2) else 2
            self.n_obuf, self.obuf_b = (2 if self.wide_k else 1), self.q_flush * 512
            self.num_threads, self.mma_wid = (512, 12) if self.wide_k else (384, 8)
            self.num_warps, self.p_scan_iters = self.num_threads // 32, (p + self.num_threads - 1) // self.num_threads
            kmb, kdmb = self.n_kst, self.n_kst * 2

            @cu.struct
            class _S:
                k_full_mbar: cu.struct.MemRange[I64, kmb]
                k_done_mbar: cu.struct.MemRange[I64, kdmb]
                s_mbar: cu.struct.MemRange[I64, 4]
                tmem_holding_buf: I32

            self.shared_storage = _S

        @cu.jit
        def _load_vec(self, slices: ct.Constexpr, dk: ct.Constexpr, ok, ga, s0, s1):
            if ok:
                if ct.const_expr(slices == 1):
                    _ldg128_nc_sts(ga, s0)
                elif ct.const_expr(dk == 0):
                    _ldg256_f32_split(ga, ga + I64(16), s0, s1)
                else:
                    _ldg128_f16_split(ga, s0, s1)
            else:
                _h.sts128_zero(s0)
                if ct.const_expr(slices >= 2):
                    _h.sts128_zero(s1)

        @cu.kernel
        def kernel(
            self,
            mz: cu.TiledMma,
            ma: cu.TiledMma,
            mQ: cu.Tensor,
            mK: cu.Tensor,
            mComp: cu.Tensor,
            mBEnd: cu.Tensor,
            mQI: cu.Tensor,
            mQV: cu.Tensor,
            mBSeg: cu.Tensor,
            mQSeg: cu.Tensor,
            mSKeys: cu.Tensor,
            mQAE: cu.Tensor,
            sKl: cu.ComposedLayout,
            sQl: cu.ComposedLayout,
        ):
            tidx, bidx, bz, wid, lane = _h.tids(False, True)
            q_base = (I32(self.num_qt - 1) - bidx) * I32(self.bq)
            smem = _h.utils.SmemAllocator()
            sQ0 = _h.alloc_smem(smem, self.elem_dtype, sQl)
            if ct.const_expr(self.q_sl >= 2):
                sQ1 = _h.alloc_smem(smem, self.elem_dtype, sQl)
            sK0 = _h.alloc_smem(smem, self.elem_dtype, sKl)
            if ct.const_expr(self.k_sl >= 2):
                sK1 = _h.alloc_smem(smem, self.elem_dtype, sKl)
            sOut, sWMax, sMeta = _h.stensors(smem, (U32, self.n_obuf * self.q_flush * 128, 1024), (I32, 16), (I32, 8))
            sQMeta = smem.allocate_tensor(I32, cu.make_layout((3, 128), stride=(128, 1)), byte_alignment=16)
            st = smem.allocate(self.shared_storage)
            cl = cu.make_layout((1, 1, 1, 1))
            pkd, ps = _h.pipes(False, cl, (st.k_done_mbar, self.n_kst, self.n_kl_thr), (st.s_mbar, 2, 128))
            tmem_bar, wg0_bar = _h.nbars(self.num_threads, 128)
            kfull_u = U32(st.k_full_mbar.data_ptr().toint())
            if tidx == I32(0):
                for si in ct.range_constexpr(self.n_kst):
                    _h.mbar_init(kfull_u + U32(si * 8), U32(self.n_kl_thr))
                _h.fence_mbar_cluster()
            tmem, tmem_base = _h.alloc_tmem(st, tmem_bar, self.mma_wid, 256, False)
            if tidx < I32(self.bq):
                sQMeta[0, tidx] = I32(-1)
                sQMeta[1, tidx] = I32(0)
                sQMeta[2, tidx] = I32(-1)
                if q_base + tidx < I32(self.q_len):
                    sQMeta[0, tidx] = mQI[bz, q_base + tidx]
                    sQMeta[1, tidx] = I32(1) if mQV[bz, q_base + tidx] != I32(0) else I32(0)
                    sQMeta[2, tidx] = I32(0)
                    if ct.const_expr(self.has_segments):
                        sQMeta[2, tidx] = mQSeg[bz, q_base + tidx]
            cu.arch.sync_threads()
            if tidx == I32(0):
                any_q = I32(0)
                mqi = I32(-0x7FFFFFFF)
                for qs in ct.range_constexpr(self.bq):
                    if sQMeta[1, qs] != I32(0):
                        any_q = I32(1)
                        mqi = _h.max_i32(mqi, sQMeta[0, qs])
                sMeta[0] = mqi
                sMeta[1] = any_q
            cu.arch.sync_threads()
            any_qv = sMeta[1]
            my_mp = I32(0)
            if any_qv != I32(0):
                for sit in ct.range_constexpr(self.p_scan_iters):
                    pg = I32(sit * self.num_threads) + tidx
                    if pg < I32(self.num_blocks):
                        if (mComp[bz, pg] != I32(0)) & (mBEnd[bz, pg] <= sMeta[0]):
                            my_mp = _h.max_i32(my_mp, pg + I32(1))
            my_mp = _h.warp_red(my_mp, True)
            if lane == I32(0):
                sWMax[wid] = my_mp
            cu.arch.sync_threads()
            if tidx == I32(0):
                mpa = I32(0)
                for wi in ct.range_constexpr(self.num_warps):
                    mpa = _h.max_i32(mpa, sWMax[wi])
                sMeta[2] = mpa
            cu.arch.sync_threads()
            if (tidx < I32(self.bq)) & (q_base + tidx < I32(self.q_len)):
                mQAE[bz, q_base + tidx] = sMeta[2] if sQMeta[1, tidx] != I32(0) else I32(0)
            n_pt = (sMeta[2] + I32(127)) >> I32(7)
            if (any_qv != I32(0)) & (n_pt > I32(0)) & (tidx < I32(256)):
                qs0 = U32(sQ0.iterator.toint())
                qs1 = U32(0)
                if ct.const_expr(self.q_sl >= 2):
                    qs1 = U32(sQ1.iterator.toint())
                qmb = I64(mQ.iterator.toint())
                qc8 = tidx & I32(7)
                for qrb in ct.range_constexpr(4):
                    qrs = I32(qrb * 32) + (tidx >> I32(3))
                    qg = q_base + (qrs >> I32(self.h_shift))
                    qh = qrs & I32(self.h_mask)
                    qsro = U32(qrs) * U32(128) + (U32(qc8) ^ (U32(qrs) & U32(7))) * U32(16)
                    qgr = ((I64(bz) * I64(self.q_len) + I64(qg)) * I64(self.num_heads) + I64(qh)) * I64(self.head_dim)
                    for kk in ct.range_constexpr(self.num_k_slices):
                        dc = I32(kk * 64) + (qc8 << I32(3))
                        ok = (qg < I32(self.q_len)) & (qh < I32(self.num_heads)) & (dc < I32(self.head_dim))
                        o = U32(kk * 16384) + qsro
                        ga = qmb + (qgr + I64(dc)) * I64(4 if self.q_dk == 0 else 2)
                        self._load_vec(self.q_sl, self.q_dk, ok, ga, qs0 + o, qs1 + o)
                cu.arch.fence_view_async_shared()
            cu.arch.sync_threads()
            mz.set(_h.tcgen05.Field.ACCUMULATE, False)
            ma.set(_h.tcgen05.Field.ACCUMULATE, True)
            tCt_s = cu.make_tensor(tmem_base, mz.make_fragment_C(cu.append(mz.partition_shape_C((128, 128)), 2)).layout)
            if (any_qv != I32(0)) & (n_pt > I32(0)):
                if wid >= I32(self.mma_wid):
                    if ct.const_expr(self.wide_k):
                        _h.set_regs(48, False)
                    if wid == I32(self.mma_wid):
                        kdp, sp = _h.pstates(True, self.n_kst, 2)
                        tCrK0, tCrQ0 = _h.frags((mz, 1, sK0), (mz, 0, sQ0))
                        if ct.const_expr(self.k_sl >= 2):
                            tCrK1 = mz.make_fragment_A(sK1)
                        if ct.const_expr(self.q_sl >= 2):
                            tCrQ1 = mz.make_fragment_B(sQ1)
                        n_kb = cu.size(tCrK0, mode=[2])
                        sti = I32(0)
                        stph = I32(0)
                        for _pt in ct.range(0, n_pt):
                            ps.producer_acquire(sp)
                            tCs = tCt_s[None, None, None, sp.index]
                            for kk in ct.range_constexpr(self.num_k_slices):
                                _mw_kfull(kfull_u + U32(sti * I32(8)), U32(stph))
                                pkd.producer_acquire(kdp)
                                tK0 = tCrK0[None, None, None, sti]
                                tQ0 = tCrQ0[None, None, None, kk]
                                _h.gemm_sl(_h.pick(kk == 0, mz, ma), ma, tCs, tK0, tQ0, n_kb)
                                if ct.const_expr(self.k_sl >= 2):
                                    _h.gemm_sl(ma, ma, tCs, tCrK1[None, None, None, sti], tQ0, n_kb)
                                if ct.const_expr(self.q_sl >= 2):
                                    _h.gemm_sl(ma, ma, tCs, tK0, tCrQ1[None, None, None, kk], n_kb)
                                kdp = _h.pstep(pkd, kdp, True)
                                last_k = sti == I32(self.n_kst - 1)
                                stph = stph ^ (I32(1) if last_k else I32(0))
                                sti = I32(0) if last_k else (sti + I32(1))
                            sp = _h.pstep(ps, sp, True)
                elif wid >= I32(4):
                    krl = (tidx - I32(128)) >> I32(3)
                    kc8 = (tidx - I32(128)) & I32(7)
                    ks0 = U32(sK0.iterator.toint())
                    ks1 = U32(0)
                    if ct.const_expr(self.k_sl >= 2):
                        ks1 = U32(sK1.iterator.toint())
                    kmb = I64(mK.iterator.toint())
                    kbzo = I64(bz) * I64(self.num_blocks)
                    keb = I64(4 if self.k_dk == 0 else 2)
                    krgb = I64(self.head_dim) * keb
                    ksr0 = U32(krl) * U32(128) + (U32(kc8) ^ (U32(krl) & U32(7))) * U32(16)
                    kdc = _h.pstates(False, self.n_kst)[0]
                    kstp = I32(0)
                    stil = I32(0)
                    for pt in ct.range(0, n_pt):
                        pb = pt << I32(7)
                        for kk in ct.range_constexpr(self.num_k_slices):
                            if kstp >= I32(self.n_kst):
                                kdc = _h.pstep(pkd, kdc)
                            sto = U32(stil * I32(16384))
                            dc = I32(kk * 64) + (kc8 << I32(3))
                            ufast = I32(0)
                            if ct.const_expr((self.k_sl == 1) or (self.k_dk == 0)):
                                uf_c = ((pb + I32(128)) <= I32(self.num_blocks)) & (dc < I32(self.head_dim))
                                ufast = I32(1) if uf_c else I32(0)
                            if ufast != I32(0):
                                gr0 = kmb + ((kbzo + I64(pb + krl)) * I64(self.head_dim) + I64(dc)) * keb
                                s0r = ks0 + sto + ksr0
                                rs_g = I64(self.k_rst) * krgb
                                rs_s = U32(self.k_rst * 128)
                                if ct.const_expr(self.k_sl == 1):
                                    _ldg_4x128_sts(gr0, rs_g, s0r, rs_s)
                                    _ldg_4x128_sts(gr0 + I64(64) * krgb, rs_g, s0r + U32(8192), rs_s)
                                elif ct.const_expr(self.k_dk == 0):
                                    _ldg_4x256_f32_split(gr0, rs_g, s0r, ks1 + sto + ksr0, rs_s)
                            else:
                                for krb in ct.range_constexpr(self.k_rpt):
                                    jl = I32(krb * self.k_rst) + krl
                                    kso = sto + U32(jl) * U32(128) + (U32(kc8) ^ (U32(jl) & U32(7))) * U32(16)
                                    ga = kmb + ((kbzo + I64(pb + jl)) * I64(self.head_dim) + I64(dc)) * keb
                                    ok = (pb + jl < I32(self.num_blocks)) & (dc < I32(self.head_dim))
                                    self._load_vec(self.k_sl, self.k_dk, ok, ga, ks0 + kso, ks1 + kso)
                            cu.arch.fence_view_async_shared()
                            _h.mbar_arr_cta(kfull_u + U32(stil * I32(8)))
                            kstp = kstp + I32(1)
                            stil = I32(0) if stil == I32(self.n_kst - 1) else (stil + I32(1))
                else:
                    if ct.const_expr(self.wide_k):
                        _h.set_regs(168)
                    sc = _h.pstates(False, 2)[0]
                    t2p, tDc, rloc = _h.make_t2r(_h.sl2d(tCt_s, 0), (128, 64), _h.tcgen05.Repetition.x32, tidx)
                    tDr = cu.make_rmem_tensor(tDc.shape, F32)
                    sOb = U32(sOut.iterator.toint())
                    mSb = I64(mSKeys.iterator.toint())
                    bzqo = I64(bz) * I64(self.q_len)
                    obuf = I32(0)
                    for pt in ct.range(0, n_pt):
                        pb = pt << I32(7)
                        bok = I32(0)
                        bend = I32(0x7FFFFFFF)
                        bseg = I32(-1)
                        if pb + rloc < I32(self.num_blocks):
                            bok = I32(1) if mComp[bz, pb + rloc] != I32(0) else I32(0)
                            bend = mBEnd[bz, pb + rloc]
                            if ct.const_expr(self.has_segments):
                                bseg = mBSeg[bz, pb + rloc]
                        ps.consumer_wait(sc)
                        s2d = _h.sl2d(tCt_s, sc.index)
                        for hi in ct.range_constexpr(2):
                            _h.t2r(t2p, s2d, hi, tDr)
                            if ct.const_expr(hi == 1):
                                ps.consumer_release(sc)
                                sc.advance()
                            for ci in ct.range_constexpr(self.n_flush):
                                sOc = sOb + U32(obuf) * U32(self.obuf_b) if self.n_obuf == 2 else sOb
                                qco = hi * self.bq_half + ci * self.q_flush
                                for qs in ct.range_constexpr(self.q_flush):
                                    qi = I32(qco + qs)
                                    acc = F32(0.0)
                                    for h_j in ct.range_constexpr(self.num_heads):
                                        vh = tDr[(ci * self.q_flush + qs) * self.h_stride + h_j]
                                        acc = acc + vh if vh > F32(0.0) else acc
                                    qok = (bok != I32(0)) & (q_base + qi < I32(self.q_len))
                                    qok = qok & (sQMeta[1, qi] != I32(0)) & (bend <= sQMeta[0, qi])
                                    opk = I32(1) if qok else I32(0)
                                    if ct.const_expr(self.has_segments):
                                        sg = sQMeta[2, qi]
                                        opk = opk & (I32(1) if (sg >= I32(0)) & (bseg == sg) else I32(0))
                                    _st_su32(sOc + U32(qs * 512) + U32(rloc * 4), _enc_key(acc * F32(self.scale_f), opk))
                                wg0_bar.arrive_and_wait()
                                if ct.const_expr(self.p_vec4):
                                    if pb + (lane << I32(2)) < I32(self.num_blocks):
                                        for qbs in ct.range_constexpr(self.q_flush // 4):
                                            qsf = I32(qbs * 4) + (tidx >> I32(5))
                                            qg = q_base + I32(qco) + qsf
                                            if qg < I32(self.q_len):
                                                rb = (bzqo + I64(qg)) * I64(self.num_blocks) + I64(pb)
                                                sa = sOc + U32(qsf * I32(512)) + U32(lane << I32(4))
                                                _lds128_stg128_cs(sa, mSb + (rb + I64(lane << I32(2))) * I64(4))
                                else:
                                    if pb + tidx < I32(self.num_blocks):
                                        for qsf in ct.range_constexpr(self.q_flush):
                                            qg = q_base + I32(qco + qsf)
                                            if qg < I32(self.q_len):
                                                rb = (bzqo + I64(qg)) * I64(self.num_blocks) + I64(pb + tidx)
                                                sv = _ld_su32(sOc + U32(qsf * 512) + U32(tidx * 4))
                                                _st_gu32(mSb + rb * I64(4), sv)
                                if ct.const_expr(self.n_obuf == 2):
                                    obuf = obuf ^ I32(1)
                                else:
                                    wg0_bar.arrive_and_wait()
            _h.finish_tmem(tmem, tmem_base, False)

        @cu.jit
        def __call__(self, st: S, mQ: T, mK: T, mC: T, mBE: T, mQI: T, mQV: T, mBS: T, mQS: T, mSK: T, mQAE: T):
            mz, ma = _h.make_mma(self.elem_dtype, (128, 128), self.cta_group, (0, 0))
            sKl, sQl = _h.smem_lays((128, 128, 64), self.elem_dtype, (mz, 1, self.n_kst), (mz, 0, self.num_k_slices))
            gd, bk = (self.num_qt, self.batch, 1), (self.num_threads, 1, 1)
            k = self.kernel(mz, ma, mQ, mK, mC, mBE, mQI, mQV, mBS, mQS, mSK, mQAE, sKl, sQl)
            k.launch(grid=gd, block=bk, min_blocks_per_mp=1, stream=st)

else:  # pragma: no cover
    CuteQsaTopkScoreKernel = None


def get_cute_qsa_topk_score_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k Stage-1 scoring."""
    _h.require_sm100()
    q_dt, k_dt = jnp.dtype(kw.pop("q_dtype")), jnp.dtype(kw.pop("k_dtype"))
    qk, kk = _h.dtype_kind(q_dt), _h.dtype_kind(k_dt)
    k = CuteQsaTopkScoreKernel(q_dtype_kind=qk, k_dtype_kind=kk, **kw)
    DS, b, ql, h, d, p = jax.ShapeDtypeStruct, k.batch, k.q_len, k.num_heads, k.head_dim, k.num_blocks
    sg, i32 = k.has_segments, jnp.int32
    shs = ((b, p), (b, p), (b, ql), (b, ql), (b, p) if sg else (1, 1), (b, ql) if sg else (1, 1))
    in_s = (DS((b, ql, h, d), q_dt), DS((b, p, d), k_dt), *(DS(s, i32) for s in shs))
    out_s = (DS((b, ql, p), i32), DS((b, ql), i32))
    tag = f"score_v3_b{b}_q{ql}_h{h}_d{d}_p{p}_sg{int(sg)}_qk{qk}_kk{kk}_s{round(k.scale_f, 8)}"
    return _h.build_ffi(k, in_s, out_s, tag, prefix="ejkernel_cute_qsa_topk")
