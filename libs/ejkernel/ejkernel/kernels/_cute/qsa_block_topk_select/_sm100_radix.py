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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 3-pass (11+11+10-bit) SMEM radix top-k selector."""

import jax
import jax.numpy as jnp

from ..qsa_block_sparse_attention import _qsa_helpers as _h
from ..qsa_block_sparse_attention._qsa_helpers import F32, I32, I64, U32, ct, cu

_PASS_CFG = ((8, 3, 2047, 21, 8, 0), (8, 3, 2047, 10, 0, 11), (4, 2, 1023, 0, 8, 10))

if _h.HAS_SM100:
    _stg128_fill = _h.asm("{.reg .u32 v; mov.u32 v,$1; st.global.v4.u32 [$0],{v,v,v,v};}", "l,r,~{memory}")
    _ld_gu32 = _h.asm("ld.global.cs.u32 $0,[$1];", "=r,l,~{memory}", U32)
    _dk0 = "{.reg .u32 _pos,_neg,_raw; .reg .pred _pge; setp.ge.u32 _pge,$1,0x80000000; "
    _dk1 = "and.b32 _pos,$1,0x7fffffff; xor.b32 _neg,$1,0xffffffff; selp.u32 _raw,_pos,_neg,_pge; mov.b32 $0,_raw;}"
    _dec_key = _h.asm(_dk0 + _dk1, "=f,r", F32, se=False)
    _red_sadd1 = _h.asm("{.reg .u32 _o; mov.u32 _o,1; red.relaxed.cta.shared::cta.add.u32 [$0],_o;}", "r,~{memory}")
    _lh0 = "{.reg .u32 k0,k1,k2,k3,b,lz,lead,pcnt,addr,cnt; .reg .b32 peers; .reg .pred pin,pv,pl,pr; "
    _lh0 += "mov.u32 cnt,0; mov.u32 k0,0; mov.u32 k1,0; mov.u32 k2,0; mov.u32 k3,0; setp.ne.s32 pin,$5,0; "
    _lh0 += "@pin ld.global.cs.v4.u32 {k0,k1,k2,k3},[$1]; @pin st.shared::cta.v4.u32 [$2],{k0,k1,k2,k3}; "
    _lh1 = "setp.ne.u32 pv,k{i},0; @pv add.u32 cnt,cnt,1; shr.u32 b,k{i},21; selp.u32 b,b,0xffffffff,pv; "
    _lh2 = "match.any.sync.b32 peers,b,0xffffffff; clz.b32 lz,peers; sub.u32 lead,31,lz; setp.eq.u32 pl,$4,lead; "
    _lh3 = "and.pred pr,pv,pl; @pr popc.b32 pcnt,peers; @pr mad.lo.u32 addr,b,4,$3; "
    _lh3 += "@pr red.relaxed.cta.shared::cta.add.u32 [addr],pcnt; "
    _lh_p = _lh0 + "".join((_lh1 + _lh2 + _lh3).format(i=i) for i in range(4)) + "mov.u32 $0,cnt;}"
    _ldg128_hist11 = _h.asm(_lh_p, "=r,l,r,r,r,r,~{memory}", I32)

    def _hist_ptx(shr: int, mid: str) -> str:
        h = "{.reg .u32 k0,k1,k2,k3,hi,b,addr,one; .reg .pred pz,pe,pm; mov.u32 one,1; "
        h += "ld.shared::cta.v4.u32 {k0,k1,k2,k3},[$0]; "
        p = "setp.ne.u32 pz,k{i},0; shr.u32 hi,k{i},{s}; setp.eq.u32 pe,hi,$2; and.pred pm,pz,pe; "
        t = "@pm mad.lo.u32 addr,b,4,$1; @pm red.relaxed.cta.shared::cta.add.u32 [addr],one; "
        return h + "".join(p.format(i=i, s=shr) + mid.format(i=i) + t for i in range(4)) + "}"

    _lds128_hist11 = _h.asm(_hist_ptx(21, "@pm shr.u32 b,k{i},10; @pm and.b32 b,b,2047; "), "r,r,r,~{memory}")
    _lds128_hist10 = _h.asm(_hist_ptx(10, "@pm and.b32 b,k{i},1023; "), "r,r,r,~{memory}")
    _sc = "{{.reg .u32 _v; .reg .pred _p; shfl.sync.up.b32 _v|_p,$1,{d},0,0xffffffff; "
    _sc += "@_p add.u32 $0,$1,_v; @!_p mov.u32 $0,$1;}}"
    _SCAN_UP = tuple(_h.asm(_sc.format(d=d), "=r,r", I32, se=False) for d in (1, 2, 4, 8, 16))

    def _wscan(v):
        for op in _SCAN_UP:
            v = op(v)
        return v

    class CuteQsaTopkRadixSelectKernel:
        """256-thread 3-pass (11+11+10-bit) warp-aggregated SMEM radix top-k selector for SM100."""

        def __init__(self, *, batch, q_len, num_blocks, k_pick):
            self.batch, self.q_len, self.num_blocks, self.k_pick = int(batch), int(q_len), int(num_blocks), int(k_pick)
            if not (0 < self.num_blocks <= 16384 and 0 < self.k_pick <= 2048):
                raise ValueError(f"Invalid radix dims: P={self.num_blocks}, K={self.k_pick}.")
            self.p_pad = max(256, ((self.num_blocks + 255) // 256) * 256)
            self.p_vec4, self.k_vec4 = (self.num_blocks % 4) == 0, (self.k_pick % 4) == 0
            self.stage_out, self.k_pad = self.k_vec4 and (self.k_pick <= 1024), ((self.k_pick + 3) // 4) * 4

        @cu.jit
        def _zero_hist(self, tidx, sHb, two: ct.Constexpr):
            _h.sts128_zero(sHb + U32(tidx << I32(4)))
            if ct.const_expr(two):
                _h.sts128_zero(sHb + U32((tidx + I32(256)) << I32(4)))
            cu.arch.sync_threads()

        @cu.jit
        def _load_key_hist(self, pt, rSK, sHb, sKeys):
            ku = _ld_gu32(rSK + (I64(pt) << I64(2)))
            sKeys[pt] = ku
            if ku != U32(0):
                _red_sadd1(sHb + ((ku >> U32(21)) << U32(2)))
            return I32(1) if ku != U32(0) else I32(0)

        @cu.jit
        def _load4(self, p0, pe4, sKeys, ka, gta):
            ka.fill(U32(0))
            gta.fill(I32(0))
            if p0 < pe4:
                for j in ct.range_constexpr(4):
                    ka[j] = sKeys[p0 + I32(j)]

        @cu.jit
        def _wprefix(self, v, lane, wid, off, sBuf):
            wi = _wscan(v)
            if lane == I32(31):
                sBuf[off + wid] = wi
            cu.arch.sync_threads()
            wp = I32(0)
            tt = I32(0)
            for w_j in ct.range_constexpr(8):
                wc = sBuf[off + I32(w_j)]
                wp = wp + wc if I32(w_j) < wid else wp
                tt = tt + wc
            return wi, wp, tt

        @cu.jit
        def _put_out(self, bz, q_i, sl, pid, sc, sOId, sOSc, mOId, mOSc):
            if ct.const_expr(self.stage_out):
                sOId[sl] = pid
                sOSc[sl] = sc
            else:
                mOId[bz, q_i, sl] = pid
                mOSc[bz, q_i, sl] = sc

        @cu.jit
        def _emit4(self, bz, q_i, sl, p0, ka, gta, sOId, sOSc, mOId, mOSc):
            for j in ct.range_constexpr(4):
                if (gta[j] != I32(0)) & (sl < I32(self.k_pick)):
                    self._put_out(bz, q_i, sl, p0 + I32(j), _dec_key(ka[j]), sOId, sOSc, mOId, mOSc)
                    sl = sl + I32(1)

        @cu.jit
        def _flush_staged(self, tidx, sId, sSc, rId, rSc):
            cu.arch.sync_threads()
            sb_i, sb_s = _h.addrs("u", sId, sSc)
            vk = tidx
            while vk < I32(self.k_pick // 4):
                _h.lds128_stg128(sb_i + U32(vk << I32(4)), rId + (I64(vk) << I64(4)))
                _h.lds128_stg128(sb_s + U32(vk << I32(4)), rSc + (I64(vk) << I64(4)))
                vk = vk + I32(256)

        @cu.kernel
        def kernel(self, mSK: cu.Tensor, mQAE: cu.Tensor, mOId: cu.Tensor, mOSc: cu.Tensor):
            tidx, bidx, bz, wid, lane = _h.tids(False)
            q_i = I32(self.q_len - 1) - bidx
            smem = _h.utils.SmemAllocator()
            sz_o = self.k_pad if self.stage_out else 1
            sp = ((U32, self.p_pad, 1024), (U32, 2048, 1024), (I32, sz_o), (F32, sz_o))
            sp += ((I32, 16), (I32, 16), (I32, 16), (I32, 8), (U32, 4))
            sKeys, sHist, sOId, sOSc, sWTot, sWGt, sWEq, sMeta, sMetaU = _h.stensors(smem, *sp)
            sKb, sHb = _h.addrs("u", sKeys, sHist)
            mSK_b, mId_b, mSc_b = _h.addrs("i", mSK, mOId, mOSc)
            r64 = I64(bz) * I64(self.q_len) + I64(q_i)
            rSK = mSK_b + r64 * I64(self.num_blocks * 4)
            rId = mId_b + r64 * I64(self.k_pick * 4)
            rSc = mSc_b + r64 * I64(self.k_pick * 4)
            p_end = _h.min_i32(_h.max_i32(I32(0), mQAE[bz, q_i]), I32(self.num_blocks))
            nt4 = (p_end + I32(1023)) >> I32(10)
            pe4 = (p_end + I32(3)) & I32(-4)
            self._zero_hist(tidx, sHb, True)
            my_v = I32(0)
            if ct.const_expr(self.p_vec4):
                pve = p_end & I32(-4)
                nv4f = pve >> I32(2)
                for tv in ct.range(0, (nv4f + I32(255)) >> I32(8)):
                    vi = (tv << I32(8)) + tidx
                    ib = I32(1) if vi < nv4f else I32(0)
                    gp = rSK + (I64(vi) << I64(4)) if ib != I32(0) else rSK
                    sp_a = sKb + U32(vi << I32(4)) if ib != I32(0) else sKb
                    my_v = my_v + _ldg128_hist11(gp, sp_a, sHb, U32(lane), ib)
                if tidx < I32(4):
                    if pve + tidx < p_end:
                        my_v = my_v + self._load_key_hist(pve + tidx, rSK, sHb, sKeys)
                    elif pve + tidx < pe4:
                        sKeys[pve + tidx] = U32(0)
            else:
                pt = tidx
                while pt < pe4:
                    if pt < p_end:
                        my_v = my_v + self._load_key_hist(pt, rSK, sHb, sKeys)
                    else:
                        sKeys[pt] = U32(0)
                    pt = pt + I32(256)
            my_v = _h.warp_red(my_v, False)
            if lane == I32(0):
                sWTot[wid] = my_v
            cu.arch.sync_threads()
            tot_v = I32(0)
            for warp in ct.range_constexpr(8):
                tot_v = tot_v + sWTot[warp]
            ka, gta, eqa = _h.rmems((4, U32), (4, I32), (4, I32))
            if tot_v == I32(0):
                k_lim = I32(self.k_pick // 4) if self.k_vec4 else I32(self.k_pick)
                vi = tidx
                while vi < k_lim:
                    if ct.const_expr(self.k_vec4):
                        _stg128_fill(rId + (I64(vi) << I64(4)), I32(-1))
                        _stg128_fill(rSc + (I64(vi) << I64(4)), I32(0))
                    else:
                        mOId[bz, q_i, vi] = I32(-1)
                        mOSc[bz, q_i, vi] = F32(0.0)
                    vi = vi + I32(256)
            elif tot_v <= I32(self.k_pick):
                ow = I32(0)
                for small_tile in ct.range(0, nt4):
                    if ow < tot_v:
                        p0 = (small_tile << I32(10)) + (tidx << I32(2))
                        self._load4(p0, pe4, sKeys, ka, gta)
                        for j in ct.range_constexpr(4):
                            gta[j] = I32(1) if ka[j] != U32(0) else I32(0)
                        ms = (gta[0] + gta[1]) + (gta[2] + gta[3])
                        wi, wp, tt = self._wprefix(ms, lane, wid, (small_tile & I32(1)) << I32(3), sWGt)
                        if ms > I32(0):
                            self._emit4(bz, q_i, ow + wp + (wi - ms), p0, ka, gta, sOId, sOSc, mOId, mOSc)
                        ow = ow + tt
                sk = tot_v + tidx
                while sk < I32(self.k_pick):
                    self._put_out(bz, q_i, sk, I32(-1), F32(0.0), sOId, sOSc, mOId, mOSc)
                    sk = sk + I32(256)
                if ct.const_expr(self.stage_out):
                    self._flush_staged(tidx, sOId, sOSc, rId, rSc)
            else:
                done_ex = I32(0)
                done_sh = I32(21)
                pref = U32(0)
                rk = I32(self.k_pick)
                for pp in ct.range_constexpr(3):
                    bpt, bsh, btop, shn, woff, pbits = _PASS_CFG[pp]
                    if done_ex == I32(0):
                        if ct.const_expr(pp > 0):
                            self._zero_hist(tidx, sHb, pp == 1)
                            vi = tidx
                            while vi < (pe4 >> I32(2)):
                                (_lds128_hist11 if pp == 1 else _lds128_hist10)(sKb + U32(vi << I32(4)), sHb, pref)
                                vi = vi + I32(256)
                            cu.arch.sync_threads()
                        ts = I32(0)
                        bhi = I32(btop) - (tidx << I32(bsh))
                        for ji in ct.range_constexpr(bpt):
                            ts = ts + I32(sHist[bhi - I32(ji)])
                        wih, wph, _ = self._wprefix(ts, lane, wid, I32(woff), sWTot)
                        if (wph + wih - ts < rk) & (wph + wih >= rk):
                            cc = wph + wih - ts
                            fnd = I32(0)
                            for ji in ct.range_constexpr(bpt):
                                bc = bhi - I32(ji)
                                cb = I32(sHist[bc])
                                if (fnd == I32(0)) & (cc + cb >= rk):
                                    sMeta[1] = I32(1) if cb == rk - cc else I32(0)
                                    sMeta[2] = I32(shn)
                                    sMetaU[0] = U32(bc) if pp == 0 else ((pref << U32(pbits)) | U32(bc))
                                    sMeta[3] = rk - cc
                                    fnd = I32(1)
                                cc = cc + cb
                        cu.arch.sync_threads()
                        done_ex = sMeta[1]
                        done_sh = sMeta[2]
                        pref = sMetaU[0]
                        rk = sMeta[3]
                ow = I32(0)
                ties = I32(0)
                for tile in ct.range(0, nt4):
                    if ow < I32(self.k_pick):
                        bo = (tile & I32(1)) << I32(3)
                        p0 = (tile << I32(10)) + (tidx << I32(2))
                        self._load4(p0, pe4, sKeys, ka, gta)
                        for j in ct.range_constexpr(4):
                            kj = ka[j]
                            if done_ex != I32(0):
                                gta[j] = I32(1) if (kj != U32(0)) & ((kj >> U32(done_sh)) >= pref) else I32(0)
                                eqa[j] = I32(0)
                            else:
                                gta[j] = I32(1) if kj > pref else I32(0)
                                eqa[j] = I32(1) if (kj != U32(0)) & (kj == pref) else I32(0)
                        cgt = (gta[0] + gta[1]) + (gta[2] + gta[3])
                        ceq = (eqa[0] + eqa[1]) + (eqa[2] + eqa[3])
                        wgi = _wscan(cgt)
                        wei = _wscan(ceq) if done_ex == I32(0) else I32(0)
                        if lane == I32(31):
                            sWGt[bo + wid] = wgi
                            sWEq[bo + wid] = wei
                        cu.arch.sync_threads()
                        eqp = I32(0)
                        trun = ties
                        selp = I32(0)
                        sttl = I32(0)
                        for w_j in ct.range_constexpr(8):
                            we = sWEq[bo + I32(w_j)]
                            ws = sWGt[bo + I32(w_j)] + _h.min_i32(_h.max_i32(I32(0), rk - trun), we)
                            if I32(w_j) < wid:
                                eqp = eqp + we
                                selp = selp + ws
                            trun = trun + we
                            sttl = sttl + ws
                        wsi = wgi
                        ms = cgt
                        if done_ex == I32(0):
                            ea = ties + eqp + (wei - ceq)
                            for j in ct.range_constexpr(4):
                                gta[j] = I32(1) if ((eqa[j] != I32(0)) & (ea < rk)) else gta[j]
                                ea = ea + eqa[j]
                            ms = (gta[0] + gta[1]) + (gta[2] + gta[3])
                            wsi = _wscan(ms)
                        if ms > I32(0):
                            self._emit4(bz, q_i, ow + selp + (wsi - ms), p0, ka, gta, sOId, sOSc, mOId, mOSc)
                        ties = trun
                        ow = ow + sttl
                if ct.const_expr(self.stage_out):
                    self._flush_staged(tidx, sOId, sOSc, rId, rSc)

        @cu.jit
        def __call__(self, stream: _h.drv.CUstream, mSK: cu.Tensor, mQAE: cu.Tensor, mOId: cu.Tensor, mOSc: cu.Tensor):
            self.kernel(mSK, mQAE, mOId, mOSc).launch(grid=(self.q_len, self.batch, 1), block=(256, 1, 1), stream=stream)

else:  # pragma: no cover
    CuteQsaTopkRadixSelectKernel = None


def get_cute_qsa_topk_radix_select_ffi(*, batch, q_len, num_blocks, k_pick):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k Stage-2 radix selection."""
    _h.require_sm100()
    b, ql, p, k, S, i32 = int(batch), int(q_len), int(num_blocks), int(k_pick), jax.ShapeDtypeStruct, jnp.int32
    k_obj = CuteQsaTopkRadixSelectKernel(batch=b, q_len=ql, num_blocks=p, k_pick=k)
    in_s, out_s = (S((b, ql, p), i32), S((b, ql), i32)), (S((b, ql, k), i32), S((b, ql, k), jnp.float32))
    return _h.build_ffi(k_obj, in_s, out_s, f"radix_v3_b{b}_q{ql}_p{p}_k{k}", prefix="ejkernel_cute_qsa_topk")
