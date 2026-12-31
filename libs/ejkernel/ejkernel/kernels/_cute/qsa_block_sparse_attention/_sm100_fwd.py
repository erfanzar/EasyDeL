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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` QSA sparse forward (``D=256``)."""

import jax
import jax.numpy as jnp

from . import _qsa_helpers as _h
from ._qsa_helpers import F32, I16, I32, I64, U32, S, T, _Qsa256Base, ct, cu

if _h.HAS_SM100:
    _fmax = _h.asm("max.f32 $0,$1,$2;", "=f,f,f", F32, se=False)
    _log2 = _h.asm("lg2.approx.ftz.f32 $0,$1;", "=f,f", F32, se=False)
    _rcp = _h.asm("rcp.approx.ftz.f32 $0,$1;", "=f,f", F32, se=False)
    _st_sf32 = _h.asm("st.shared::cta.f32 [$0],$1;", "r,f,~{memory}")
    _ld_sf32 = _h.asm("ld.shared::cta.f32 $0,[$1];", "=f,r,~{memory}", F32)
    _P8, _X8, _E8 = (",".join(f"_{c}{i}" for i in range(8)) for c in "pxe")
    _m0 = "and.b32 _b,$10,{0}; setp.ne.u32 _p{1},_b,0; selp.f32 _x{1},${2},0fFE967699,_p{1}; "
    _m1 = "max.f32 _a,_x0,_x1; max.f32 _c,_x2,_x3; max.f32 _d,_x4,_x5; max.f32 _e,_x6,_x7; "
    _m2 = "max.f32 _a,_a,_c; max.f32 _d,_d,_e; max.f32 _a,_a,_d; max.f32 $0,$1,_a;}"
    _MF8 = f"{{.reg .u32 _b; .reg .pred {_P8}; .reg .f32 {_X8},_a,_c,_d,_e; "
    _MF8 += "".join(_m0.format(1 << i, i, i + 2) for i in range(8)) + _m1 + _m2
    _masked_fmax8 = _h.asm(_MF8, "=f," + "f," * 9 + "r", F32, se=False)
    _e0 = f"{{.reg .u32 _b; .reg .b32 _q0,_q1,_q2,_q3; .reg .pred {_P8}; .reg .f32 {_X8},{_E8}; "
    _e0 += "".join(f"and.b32 _b,$12,{1 << i}; setp.ne.u32 _p{i},_b,0; " for i in range(8))
    _e0 += "".join(f"fma.rn.f32 _x{i},${i + 2},$10,$11; " for i in range(8))
    _e0 += "".join(f"mov.f32 _e{i},0f00000000; @_p{i} ex2.approx.ftz.f32 _e{i},_x{i}; " for i in range(8))
    _e1 = "st.shared::cta.v4.u32 [$1],{_q0,_q1,_q2,_q3}; add.f32 _e0,_e0,_e1; add.f32 _e2,_e2,_e3; "
    _e2 = "add.f32 _e4,_e4,_e5; add.f32 _e6,_e6,_e7; add.f32 _e0,_e0,_e2; add.f32 _e4,_e4,_e6; "
    _et = _e1 + _e2 + "add.f32 _e0,_e0,_e4; add.f32 $0,$13,_e0;}"
    _ec = ("".join(f"cvt.rn.{t}x2.f32 _q{i},_e{2 * i + 1},_e{2 * i}; " for i in range(4)) for t in ("bf16", "f16"))
    _MASKED_EXP2_CVT8 = tuple(_h.asm(_e0 + c + _et, "=f,r," + "f," * 10 + "r,f,~{memory}", F32) for c in _ec)
    _mw_pfull = _h.make_mbar_wait("fwd_pfull", cluster=True)

    def _fast_e2c(fp16_i, ap, tDr, bf, sl2, nsh, rs):
        ps = [_h.exp2_f32(_h.fma_f32(tDr[bf + i], sl2, nsh)) for i in range(8)]
        for i in range(4):
            rs[i] = rs[i] + (ps[i] + ps[i + 4])
        _h.CVT8_STS128[fp16_i](ap, *ps)

    class CuteQsaFwd256Kernel(_Qsa256Base):
        """2-CTA ``cta_group=2`` warp-specialized sparse QSA forward kernel for ``D=256``."""

        def __init__(self, *, is_bshd_kv, save_lse, **common):
            self._init_common(is_bshd_kv=is_bshd_kv, name="CuteQsaFwd256Kernel", **common)
            self.save_lse = bool(save_lse)

            @cu.struct
            class _S:
                k_mbar: cu.struct.MemRange[I64, 12]
                v_mbar: cu.struct.MemRange[I64, 12]
                s_mbar: cu.struct.MemRange[I64, 4]
                pv_mbar: cu.struct.MemRange[I64, 4]
                p_full_mbar: cu.struct.MemRange[I64, 2]
                s_rm: cu.struct.MemRange[F32, 258]
                tmem_dealloc_mbar: I64
                tmem_holding_buf: I32

            self.shared_storage = _S

        @cu.kernel
        def kernel(
            self,
            qk_z: cu.TiledMma,
            qk_a: cu.TiledMma,
            pv_z: cu.TiledMma,
            pv_a: cu.TiledMma,
            tma_k: cu.CopyAtom,
            tK: cu.Tensor,
            tma_v: cu.CopyAtom,
            tV: cu.Tensor,
            mQ: cu.Tensor,
            mLo: cu.Tensor,
            mHi: cu.Tensor,
            mBHM: cu.Tensor,
            mQP: cu.Tensor,
            mKVP: cu.Tensor,
            mKV: cu.Tensor,
            mQS: cu.Tensor,
            mKVS: cu.Tensor,
            mO: cu.Tensor,
            mLSE: cu.Tensor,
            sQl: cu.ComposedLayout,
            sKl: cu.ComposedLayout,
            sVl: cu.ComposedLayout,
            sPl: cu.ComposedLayout,
        ):
            tidx, bidx, wid, rank, leader = _h.tids()
            bz, g_base, _ih, bi, qcb, my_qb, kt_b, vs_b, kv_sl = self._decode_q_cluster(bidx, rank)
            smem = _h.utils.SmemAllocator()
            dt = self.elem_dtype
            sm_sp = ((dt, sQl), (dt, sKl), (dt, sVl), (dt, sPl), (I16, 512), (I32, 1))
            sQ, sK, sV, sP, sAct, sNum = _h.stensors(smem, *sm_sp)
            st = smem.allocate(self.shared_storage)
            cl = cu.make_layout((2, 1, 1, 1))
            pk, pv = _h.pipes(True, cl, (st.k_mbar, 6, 16384), (st.v_mbar, 6, 16384))
            ps, ppv = _h.pipes(False, cl, (st.s_mbar, 2, 512), (st.pv_mbar, 2, 512))
            tmem_bar, bar_soft, wg0_bar, wg1_bar, wg2_bar = _h.nbars(384, 256, 128, 128, 128)
            pfull_u, srm_u = _h.addrs("p", st.p_full_mbar, st.s_rm)
            if tidx == I32(0):
                if leader:
                    for si in ct.range_constexpr(2):
                        _h.mbar_init(pfull_u + U32(si * 8), U32(2))
                _h.fence_mbar_cluster()
            tmem, tmem_base = _h.alloc_tmem(st, tmem_bar, 9, 512)
            if tidx < I32(256):
                self._load_sq_sw128(tidx, bz, my_qb, g_base, mQ, sQ)
                cu.arch.fence_view_async_shared()
            else:
                self._find_active_kt(tidx - I32(256), bi, qcb, mBHM, sAct, sNum, wg2_bar)
            tmem_bar.arrive_and_wait()
            cu.arch.cluster_arrive_relaxed()
            cu.arch.cluster_wait()
            n_act = sNum[0]
            tCt_all = _h.init_mma4(tmem_base, qk_z, qk_a, pv_z, pv_a)
            if wid >= I32(8):
                _h.set_regs(56, False)
                if n_act > I32(0):
                    if wid == I32(8):
                        sKg, sVg = _h.gmodes(sK, sV)
                        kp, vp = _h.pstates(True, 6, 6)
                        gK = tK[None, None, kv_sl]
                        gV = tV[None, None, kv_sl]
                        tk = qk_z.get_slice(rank)
                        tv = pv_z.get_slice(rank)
                        kp = _h.tma_load(tma_k, gK, kt_b + I32(sAct[0]), tk, sKg, pk, kp)
                        for ki in ct.range(0, n_act):
                            if ki + I32(1) < n_act:
                                kp = _h.tma_load(tma_k, gK, kt_b + I32(sAct[ki + I32(1)]), tk, sKg, pk, kp)
                            vp = _h.tma_load(tma_v, gV, vs_b + (I32(sAct[ki]) << I32(1)), tv, sVg, pv, vp, 2)
                    elif leader & (wid == I32(9)):
                        kc, vc = _h.pstates(False, 6, 6)
                        sp, pvp = _h.pstates(True, 2, 2)
                        tCrQ, tCrK, tCrP, tCrV = _h.frags((qk_z, 1, sQ), (qk_z, 0, sK), (pv_z, 1, sP), (pv_z, 0, sV))
                        n_kb = cu.size(tCrQ, mode=[2])
                        mk = (qk_z, qk_a, pk, n_kb)
                        kc, sp = _h.mma_k(mk, kc, tCt_all[None, None, None, sp.index], tCrQ, tCrK, 4, ps, sp)
                        for km in ct.range(0, n_act):
                            if km + I32(1) < n_act:
                                kc, sp = _h.mma_k(mk, kc, tCt_all[None, None, None, sp.index], tCrQ, tCrK, 4, ps, sp)
                            psl = km & I32(1)
                            _mw_pfull(pfull_u + U32(psl * 8), U32((km >> I32(1)) & I32(1)))
                            ppv.producer_acquire(pvp)
                            if km == I32(0):
                                vc = _h.mma_mn2x2(pv_z, pv_a, tCt_all, tCrP, psl << I32(1), tCrV, pv, vc, n_kb)
                            else:
                                vc = _h.mma_mn2x2(pv_a, pv_a, tCt_all, tCrP, psl << I32(1), tCrV, pv, vc, n_kb)
                            pvp = _h.pstep(ppv, pvp, True)
            else:
                _h.set_regs(224)
                hid, twg, lane, ch_off = _h.wg_ids(tidx, wid)
                sc, pvc = _h.pstates(False, 2, 2)
                pv_done = I32(0)
                s0_2d = _h.sl2d(tCt_all, 0)
                t2p, tDc, rloc = _h.make_t2r(s0_2d, (128, 64), _h.tcgen05.Repetition.x32, twg)
                r2a = cu.make_copy_atom(_h.tcgen05.St32x32bOp(repeat=_h.tcgen05.Repetition.x32), F32)
                r2t = _h.tcgen05.make_tmem_copy(r2a, cu.local_tile(s0_2d, (128, 64), (0, 0)))
                thr_r2t = r2t.get_slice(twg)
                tDr, m_arr, rs_arr, mode_arr = _h.rmems((tDc.shape, F32), (4, F32), (4, F32), (2, I32))
                sPb = U32(sP.iterator.toint())
                sP_row = sPb + U32(hid) * U32(16384) + U32(rloc) * U32(128)
                sP_sw = (sP_row >> U32(7)) & U32(7)
                my_q, my_q_ok, my_row, my_qs, my_qp = self._row_q_meta(my_qb, rloc, bz, mQS, mQP)
                ninf = F32(-1.0e38)
                sl2 = F32(self.scale_log2e)
                m_sc = ninf
                l_h = F32(0.0)
                rm_my = srm_u + U32((hid * I32(128) + rloc) * I32(4))
                rm_ot = srm_u + U32(((I32(1) - hid) * I32(128) + rloc) * I32(4))
                for kti in ct.range(0, n_act):
                    ktv = I32(sAct[kti])
                    mlo, mhi = self._lmask64(bi, bz, ktv, my_q, hid, lane, my_qs, my_qp, mLo, mHi, mKV, mKVS, mKVP)
                    ps.consumer_wait(sc)
                    _h.t2r(t2p, _h.sl2d(tCt_all, sc.index), hid, tDr)
                    ps.consumer_release(sc)
                    sc.advance()
                    rm_h = ninf
                    mode_arr.fill(I32(0))
                    if _h.ballot_nz(mlo | mhi) != U32(0):
                        m_arr.fill(ninf)
                        for hw in ct.range_constexpr(2):
                            mw = _h.pick(hw == 0, mlo, mhi)
                            if _h.ballot_nz(mw ^ U32(0xFFFFFFFF)) == U32(0):
                                mode_arr[hw] = I32(2)
                                for q4 in ct.range_constexpr(8):
                                    for l4 in ct.range_constexpr(4):
                                        m_arr[l4] = _fmax(m_arr[l4], tDr[hw * 32 + q4 * 4 + l4])
                            elif _h.ballot_nz(mw) != U32(0):
                                mode_arr[hw] = I32(1)
                                for b8 in ct.range_constexpr(4):
                                    bm = (mw >> U32(b8 * 8)) & U32(0xFF)
                                    if _h.ballot_nz(bm) != U32(0):
                                        o8 = hw * 32 + b8 * 8
                                        m_arr[b8] = _masked_fmax8(m_arr[b8], *(tDr[o8 + i] for i in range(8)), bm)
                        rm_h = _fmax(_fmax(m_arr[0], m_arr[1]), _fmax(m_arr[2], m_arr[3]))
                    fl_a = srm_u + U32(1024) + U32((kti & I32(1)) * I32(4))
                    _st_sf32(rm_my, rm_h)
                    if tidx == I32(0):
                        _st_sf32(fl_a, F32(0.0))
                    bar_soft.arrive_and_wait()
                    rmax = _fmax(rm_h, _ld_sf32(rm_ot))
                    rm_sc = rmax * sl2 if rmax > F32(-1.0e30) else ninf
                    av = F32(1.0)
                    if rm_sc > F32(-1.0e30):
                        if m_sc <= F32(-1.0e30):
                            m_sc = rm_sc
                        elif rm_sc - m_sc > F32(8.0):
                            av = _h.exp2_f32(m_sc - rm_sc)
                            m_sc = rm_sc
                            _st_sf32(fl_a, F32(1.0))
                    psl = kti & I32(1)
                    if (kti >= I32(2)) & (pv_done < kti - I32(1)):
                        pvc = _h.pstep(ppv, pvc)
                        pv_done = pv_done + I32(1)
                    rs_arr.fill(F32(0.0))
                    nsh = F32(0.0) - (m_sc if m_sc > F32(-1.0e30) else F32(0.0))
                    sP_cur = sP_row + U32(psl) * U32(32768)
                    for hw in ct.range_constexpr(2):
                        mw = _h.pick(hw == 0, mlo, mhi)
                        if mode_arr[hw] == I32(2):
                            for c8 in ct.range_constexpr(4):
                                ap = _h.s128_sw(sP_cur, hw * 4 + c8, sP_sw)
                                _fast_e2c(self.fp16_i, ap, tDr, hw * 32 + c8 * 8, sl2, nsh, rs_arr)
                        elif mode_arr[hw] != I32(0):
                            for c8 in ct.range_constexpr(4):
                                ap = _h.s128_sw(sP_cur, hw * 4 + c8, sP_sw)
                                em = (mw >> U32(c8 * 8)) & U32(0xFF)
                                if _h.ballot_nz(em) == U32(0):
                                    _h.sts128_zero(ap)
                                else:
                                    o8 = hw * 32 + c8 * 8
                                    fn = _MASKED_EXP2_CVT8[self.fp16_i]
                                    rs_arr[c8] = fn(ap, *(tDr[o8 + i] for i in range(8)), sl2, nsh, em, rs_arr[c8])
                        else:
                            _h.zero_s128_4(sP_cur, hw * 4, sP_sw)
                    l_h = l_h * av + ((rs_arr[0] + rs_arr[1]) + (rs_arr[2] + rs_arr[3]))
                    cu.arch.fence_view_async_shared()
                    bar_soft.arrive_and_wait()
                    if _ld_sf32(fl_a) > F32(0.5):
                        if pv_done < kti:
                            pvc = _h.pstep(ppv, pvc)
                            pv_done = pv_done + I32(1)
                        for ost in ct.range_constexpr(2):
                            o_2d = _h.sl2d(tCt_all, 2 + ost)
                            _h.t2r(t2p, o_2d, hid, tDr)
                            for jr in ct.range_constexpr(64):
                                tDr[jr] = tDr[jr] * av
                            cu.copy(r2t, tDr, thr_r2t.partition_D(cu.local_tile(o_2d, (128, 64), (0, hid))))
                            cu.arch.fence_view_async_tmem_store()
                        bar_soft.arrive_and_wait()
                    if tidx == I32(0):
                        self._arrive_cta0(leader, pfull_u + U32(psl * 8))
                _st_sf32(rm_my, l_h)
                bar_soft.arrive_and_wait()
                sl_v = _fmax(l_h + _ld_sf32(rm_ot), F32(1.0e-30))
                has_m = m_sc > F32(-1.0e30)
                inv_l = _rcp(sl_v) if has_m else F32(0.0)
                if ct.const_expr(self.save_lse):
                    if (hid == I32(0)) & my_q_ok:
                        lse_v = (m_sc + _log2(sl_v)) if has_m else F32(-1.0e30)
                        mLSE[my_row, g_base + (rloc & I32(self.gp_mask))] = lse_v
                for _dr in ct.range_constexpr(2):
                    if pv_done < n_act:
                        pvc = _h.pstep(ppv, pvc)
                        pv_done = pv_done + I32(1)
                mO_b = I64(mO.iterator.toint())
                if n_act == I32(0):
                    if hid == I32(0):
                        self._store_q_out(True, twg, I64(0), bz, my_qb, g_base, U32(0), mO_b)
                else:
                    sEh = sPb + U32(hid) * U32(16384)
                    for dh in ct.range_constexpr(2):
                        _h.t2r(t2p, _h.sl2d(tCt_all, 2 + dh), hid, tDr)
                        for c8e in ct.range_constexpr(8):
                            _h.cvt8_sts(self.fp16_i, _h.s128_sw(sP_row, c8e, sP_sw), tDr, c8e * 8, inv_l)
                        self._q_epi_dh(dh, hid, twg, ch_off, bz, my_qb, g_base, sEh, mO_b, wg0_bar, wg1_bar)
            _h.finish_tmem(tmem, tmem_base)

        @cu.jit
        def __call__(self, s: S, q: T, k: T, v: T, ml: T, mh: T, mb: T, qp: T, kp: T, kv: T, qs: T, ks: T, o: T, ls: T):
            qk_z, qk_a, pv_z, pv_a = _h.make_mma(self.elem_dtype, (256, 128), self.cta_group, (0, 0, 1, 1))
            mK_n = _h.perm(k, [0, 2, 1] if self.is_bshd_kv else [1, 2, 0])
            mV_n = _h.perm(v, [2, 0, 1] if self.is_bshd_kv else [2, 1, 0])
            tl, dt = (256, 128, 64), self.elem_dtype
            sQl, sKl, sVl, sPl = _h.smem_lays(tl, dt, (qk_z, 1, 4), (qk_z, 0, 6), (pv_z, 0, 6), (pv_z, 1, 4))
            tma_k, tK, tma_v, tV = _h.tma_pairs(self.cta_group, tl, (0, mK_n, sKl, qk_z), (0, mV_n, sVl, pv_z))
            gd = (self.num_q_clusters * self.h_total * 2, 1, 1)
            self.kernel(
                qk_z,
                qk_a,
                pv_z,
                pv_a,
                tma_k,
                tK,
                tma_v,
                tV,
                q,
                ml,
                mh,
                mb,
                qp,
                kp,
                kv,
                qs,
                ks,
                o,
                ls,
                sQl,
                sKl,
                sVl,
                sPl,
            ).launch(grid=gd, block=(384, 1, 1), cluster=(2, 1, 1), min_blocks_per_mp=1, stream=s)

else:  # pragma: no cover
    CuteQsaFwd256Kernel = None


def get_cute_qsa_fwd_d256_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable for QSA sparse forward ``D=256``."""
    dt, is_fp16, is_bshd = _h.qsa_shapes(kw, "CuteQsaFwd256Kernel")
    kw.setdefault("save_lse", True)
    k = CuteQsaFwd256Kernel(is_fp16=is_fp16, is_bshd_kv=is_bshd, **kw)
    DS, r = jax.ShapeDtypeStruct, k.batch * k.q_len
    q_sh, kv_sh = (r, k.num_heads, 256), k.kv_sh3d(is_bshd)
    skv = DS(kv_sh, dt)
    in_s = (DS(q_sh, dt), skv, skv, *k.aux_specs())
    out_s = (DS(q_sh, dt), DS((r, k.num_heads) if k.save_lse else (1, 1), jnp.float32))
    raw = _h.build_ffi(k, in_s, out_s, k.tag("fwd256v9", is_bshd, f"_l{int(k.save_lse)}"))
    return lambda q, kk, v, *rest: raw(q, _h.prep3d(kk, kv_sh, is_bshd), _h.prep3d(v, kv_sh, is_bshd), *rest)
