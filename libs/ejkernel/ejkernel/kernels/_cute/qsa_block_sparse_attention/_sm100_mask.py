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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 256-thread 1-pass QSA tile-mask builder."""

import jax
import jax.numpy as jnp
import numpy as np

from . import _qsa_helpers as _h
from ._qsa_helpers import I32, I64, U32, S, T, ct, cu

if _h.HAS_SM100:
    _bit_mask = _h.asm("shl.b32 $0,1,$1;", "=r,r", U32, se=False)
    _BS = "{.reg .u32 _sh,_m; sub.u32 _sh,32,$2; shr.u32 _m,0xffffffff,_sh; shl.b32 $0,_m,$1;}"
    _bit_span = _h.asm(_BS, "=r,r,r", U32, se=False)
    _red_or = _h.asm("red.relaxed.cta.shared::cta.or.b32 [$0],$1;", "r,r,~{memory}")
    _LN = "{.reg .u64 _v; .reg .pred _p; ld.shared::cta.u64 _v,[$1]; st.global.u64 [$2],_v; "
    _lds64_nz_stg64 = _h.asm(_LN + "setp.ne.u64 _p,_v,0; selp.s32 $0,1,0,_p;}", "=r,r,l,~{memory}", I32)

    def _saddr(sb, w, tb, ql):
        o = ((((((w >> I32(2)) - tb) << I32(1)) | ((w >> I32(1)) & I32(1))) << I32(4)) | ql) << I32(3)
        return sb + U32(o) + U32((w & I32(1)) << I32(2))

    class CuteQsaBuildTileMask128Kernel:
        """256-thread 1-pass Blackwell SM100 CuTe kernel building ``(MaskLo, MaskHi, BlockHasMask)``."""

        def __init__(self, **kw):
            for k in ("batch", "q_len", "kv_len", "idx_heads", "k_blocks", "block_size"):
                setattr(self, k, int(kw[k]))
            for k in ("causal", "has_q_pos", "has_q_phys", "has_segments"):
                setattr(self, k, bool(kw[k]))
            self.has_kv_pos = bool(kw["has_kv_pos"]) and self.has_q_pos
            tw = int(kw.get("tail_width", 0))
            self.has_tails = bool(kw.get("has_tails", False)) and (tw > 0)
            self.tail_width, self.b_idx = (tw if self.has_tails else 0), self.batch * self.idx_heads
            self.fast_causal_skip = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
            self.tiles, self.num_qb = (self.kv_len + 127) // 128, (self.q_len + 63) // 64
            self.t_chunk = min(256, max(1, self.tiles))
            ntc = (self.tiles + self.t_chunk - 1) // self.t_chunk
            self.num_t_chunks, self.b_idx_tc, self.swap_grid = ntc, self.b_idx * ntc, (self.b_idx * ntc) > 65535

        def _decode_cta(self, bidx, bidy):
            bi_tc, qbr = (bidx, bidy) if self.swap_grid else (bidy, bidx)
            qb = I32(self.num_qb - 1) - qbr if self.fast_causal_skip else qbr
            bi = bi_tc if self.num_t_chunks == 1 else bi_tc // I32(self.num_t_chunks)
            tc = I32(0) if self.num_t_chunks == 1 else bi_tc - bi * I32(self.num_t_chunks)
            b = bi if self.idx_heads == 1 else bi // I32(self.idx_heads)
            return qb, bi, tc, b, (I32(0) if self.idx_heads == 1 else bi - b * I32(self.idx_heads))

        @cu.kernel
        def kernel(self, mBS: T, mQP: T, mQPh: T, mQS: T, mTI: T, mLo: T, mHi: T, mBHM: T):
            tidx, bidx, bidy, wid, lane = _h.tids(False)
            qb, bi, tc, b, ih = self._decode_cta(bidx, bidy)
            tb = tc * I32(self.t_chunk)
            te = _h.min_i32(tb + I32(self.t_chunk), I32(self.tiles))
            tw_end = _h.min_i32((qb >> I32(1)) + I32(2), te) if self.fast_causal_skip else te
            tw_cnt = _h.max_i32(I32(0), tw_end - tb)
            smem = _h.utils.SmemAllocator()
            sMask, sHas = _h.stensors(smem, (U32, self.t_chunk * 64, 1024), (I32, self.t_chunk))
            if tidx < te - tb:
                sHas[tidx] = I32(0)
            cu.arch.sync_threads()
            sb = U32(sMask.iterator.toint())
            q_loc = tidx >> I32(4)
            if tw_cnt > I32(0):
                for sub in ct.range_constexpr(4):
                    qsb = qb * I32(64) + I32(sub * 16)
                    if qsb < I32(self.q_len):
                        zi = tidx
                        while zi < (tw_cnt << I32(4)):
                            _h.sts128_zero(sb + (U32(zi) << U32(4)))
                            zi = zi + I32(256)
                        cu.arch.sync_threads()
                        qhi_t = ((qsb + I32(15)) >> I32(7)) + I32(1)
                        ts_end = _h.min_i32(qhi_t, tw_end) if self.fast_causal_skip else tw_end
                        if ts_end > tb:
                            qi = qsb + q_loc
                            q_act = I32(0)
                            q_lim = I32(self.kv_len - 1)
                            ri = b * I32(self.q_len) + qi
                            if qi < I32(self.q_len):
                                q_act = I32(1)
                                if ct.const_expr(self.has_segments):
                                    q_act = I32(0) if mQS[ri] < I32(0) else q_act
                                if ct.const_expr(self.causal):
                                    if ct.const_expr(self.has_q_phys):
                                        qp = mQPh[ri]
                                        q_lim = _h.min_i32(q_lim, qp)
                                        q_act = I32(0) if qp < I32(0) else q_act
                                    if ct.const_expr(self.has_q_pos and (not self.has_kv_pos)):
                                        qp = mQP[ri]
                                        q_lim = _h.min_i32(q_lim, qp)
                                        q_act = I32(0) if qp < I32(0) else q_act
                                    elif ct.const_expr((not self.has_q_pos) and (not self.has_q_phys)):
                                        q_lim = _h.min_i32(q_lim, qi)
                            if q_act != I32(0):
                                if ct.const_expr(self.k_blocks > 0):
                                    ki = tidx & I32(15)
                                    while ki < I32(self.k_blocks):
                                        stv = mBS[ri, ih, ki]
                                        if (stv >= I32(0)) & (stv <= q_lim):
                                            bev = _h.min_i32(stv + I32(self.block_size - 1), q_lim)
                                            wc = _h.max_i32(stv >> I32(5), tb << I32(2))
                                            wb = _h.min_i32(bev >> I32(5), (ts_end << I32(2)) - I32(1))
                                            while wc <= wb:
                                                lb = _h.max_i32(I32(0), stv - (wc << I32(5)))
                                                cnt = _h.min_i32(I32(31), bev - (wc << I32(5))) - lb + I32(1)
                                                _red_or(_saddr(sb, wc, tb, q_loc), _bit_span(lb, cnt))
                                                wc = wc + I32(1)
                                        ki = ki + I32(16)
                                if ct.const_expr(self.has_tails):
                                    rt = tidx & I32(15)
                                    while rt < I32(self.tail_width):
                                        tk = mTI[ri, ih, rt]
                                        wt = tk >> I32(5)
                                        ok_t = (tk >= I32(0)) & (tk <= q_lim)
                                        if ok_t & ((wt >> I32(2)) >= tb) & ((wt >> I32(2)) < ts_end):
                                            _red_or(_saddr(sb, wt, tb, q_loc), _bit_mask(tk & I32(31)))
                                        rt = rt + I32(16)
                        cu.arch.sync_threads()
                        fl_lh = lane >> I32(4)
                        fl_q = lane & I32(15)
                        fgb = I64(mLo.iterator.toint()) if fl_lh == I32(0) else I64(mHi.iterator.toint())
                        tloc = wid
                        while tloc < tw_cnt:
                            sfo = ((((tloc << I32(1)) | fl_lh) << I32(4)) | fl_q) << I32(3)
                            nz = I32(0)
                            if qsb + fl_q < I32(self.q_len):
                                ti64 = I64(bi) * I64(self.tiles) + I64(tb + tloc)
                                ga = fgb + (ti64 * I64(self.q_len) + I64(qsb + fl_q)) * I64(8)
                                nz = _lds64_nz_stg64(sb + U32(sfo), ga)
                            if (lane == I32(0)) & (_h.ballot_u32(nz) != U32(0)):
                                sHas[tloc] = sHas[tloc] | I32(1 << sub)
                            tloc = tloc + I32(8)
                        cu.arch.sync_threads()
            if tidx < te - tb:
                mBHM[bi, tb + tidx, qb] = sHas[tidx]

        @cu.jit
        def __call__(self, stream: S, mBS: T, mQP: T, mQPh: T, mQS: T, mTI: T, mLo: T, mHi: T, mBHM: T):
            gx, gy = (self.b_idx_tc, self.num_qb) if self.swap_grid else (self.num_qb, self.b_idx_tc)
            k = self.kernel(mBS, mQP, mQPh, mQS, mTI, mLo, mHi, mBHM)
            k.launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)

else:  # pragma: no cover
    CuteQsaBuildTileMask128Kernel = None


def get_cute_qsa_build_tile_mask_128_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable producing ``(MaskLo, MaskHi, BlockHasMask)``."""
    _h.require_sm100()
    k = CuteQsaBuildTileMask128Kernel(**kw)
    DS, r, bi, s1 = jax.ShapeDtypeStruct, k.batch * k.q_len, k.b_idx, (1,)
    f1 = f"c{int(k.causal)}_qp{int(k.has_q_pos)}_kp{int(k.has_kv_pos)}_ph{int(k.has_q_phys)}"
    f2 = f"sg{int(k.has_segments)}_t{int(k.has_tails)}_tw{k.tail_width}"
    shs = ((r, k.idx_heads, max(1, k.k_blocks)), (r,) if k.has_q_pos else s1, (r,) if k.has_q_phys else s1)
    shs += ((r,) if k.has_segments else s1, (r, k.idx_heads, k.tail_width) if k.has_tails else (1, 1, 1))
    m64 = DS((bi, k.tiles, k.q_len), np.int64)
    tag = f"mask128_b{k.batch}_q{k.q_len}_k{k.kv_len}_h{k.idx_heads}_kb{k.k_blocks}_bs{k.block_size}_{f1}_{f2}"
    raw = _h.build_ffi(k, tuple(DS(s, jnp.int32) for s in shs), (m64, m64, DS((bi, k.tiles, k.num_qb), jnp.int32)), tag)
    e1 = jnp.empty((1, 1, 1), jnp.int32)
    return lambda blk, qp, qph, qs, tail=None: raw(blk, qp, qph, qs, e1 if tail is None else tail)
