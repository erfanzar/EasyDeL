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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL exact IEEE-FP32 register-resident QSA top-k backward."""

import jax
import jax.numpy as jnp

from ..qsa_block_sparse_attention import _qsa_helpers as _h
from ..qsa_block_sparse_attention._qsa_helpers import F32, I32, I64, U32, S, T, ct, cu


def _use_query_sums(rows: int, heads: int, dim: int, picks: int, q_kind: int) -> bool:
    # At most 1 GiB of scratch, amortized over at least 512 picks per row.
    return q_kind == 0 and heads == 4 and picks >= 512 and rows * 16 * dim * 4 <= 1 << 30


def _query_sums(query):
    """Index all four-head ReLU subsets by mask, preserving the FP32 head order."""
    sums = [jnp.zeros_like(query[:, 0])]
    for head in range(4):
        x = query[:, head]
        sums += [x, *(part + x for part in sums[1:])]
    return jnp.stack(sums, axis=1)


if _h.HAS_SM100:
    _sb0 = "".join(f"ld.shared::cta.v4.f32 {{{v}0,{v}1,{v}2,{v}3}},[${i}]; " for i, v in enumerate("abcd"))
    _sb1 = "".join(f"add.f32 {d}{i},{d}{i},{s}{i}; " for d, s in (("a", "b"), ("c", "d"), ("a", "c")) for i in range(4))
    _sh = "{.reg .f32 " + ",".join(f"{v}{i}" for v in "abcd" for i in range(4)) + "; "
    _s4p = "cvt.rn.{t}x2.f32 p0,a1,a0; cvt.rn.{t}x2.f32 p1,a3,a2; st.global.v2.b32 [$4],{{p0,p1}};}}"
    _st = [_sh + _sb0 + _sb1 + "st.global.v4.f32 [$4],{a0,a1,a2,a3};}"]
    _st += [f"{_sh}.reg .b32 p0,p1; {_sb0}{_sb1}" + _s4p.format(t=t) for t in ("bf16", "f16")]
    _LDS128_SUM4 = tuple(_h.asm(p, "r,r,r,r,l,~{memory}") for p in _st)

    class CuteQsaTopkBwdKernel:
        """128-thread exact IEEE-FP32 register-resident QSA block top-k backward kernel for SM100."""

        def __init__(self, **kw):
            for k in ("batch", "q_len", "num_heads", "head_dim", "num_blocks", "k_pick"):
                setattr(self, k, int(kw[k]))
            self.rows, self.scale_f = self.batch * self.q_len, float(kw["sm_scale"])
            self.q_dk, self.k_dk = int(kw["q_dtype_kind"]), int(kw["k_dtype_kind"])
            h, d, p, kp = self.num_heads, self.head_dim, self.num_blocks, self.k_pick
            if not (1 <= h <= 4 and d in (128, 256) and p > 0 and 0 < kp <= 1024):
                raise ValueError(f"Invalid bwd dims: H={h}, D={d}, P={p}, K={kp}.")
            self.r_v4, self.n_v4, self.k_pad = d // 128, d // 4, ((kp + 3) // 4) * 4
            self.k_iters, self.epi_tot = (self.k_pad + 127) // 128, h * self.n_v4
            self.epi_iters, self.q_rb = (self.epi_tot + 127) // 128, d * (4 if self.q_dk == 0 else 2)
            self.use_2d = (self.batch <= 65535) and (self.q_len <= 65535)
            self.splits = min(16, (self.q_len + 1023) // 1024)
            self.columns = 4 if self.q_dk == 0 else 1
            self.use_sums = _use_query_sums(self.rows, h, d, kp, self.q_dk)

        @cu.kernel
        def kernel(self, mQ: T, mK: T, mPk: T, mDS: T, mMask: T, mdQ: T):
            tidx, bidx, bidy, wid, lane = _h.tids(False)
            b = bidx
            q_i = I32(self.q_len - 1) - bidy
            if ct.const_expr(not self.use_2d):
                qr = bidx // I32(self.batch)
                b = bidx - qr * I32(self.batch)
                q_i = I32(self.q_len - 1) - qr
            row = b * I32(self.q_len) + q_i
            smem = _h.utils.SmemAllocator()
            sp = ((F32, self.num_heads * 4 * self.head_dim, 1024), (I32, self.k_pad), (F32, self.k_pad), (I32, 4))
            sdQ, sIdx, sDS, sWM = _h.stensors(smem, *sp)
            sdQb = U32(sdQ.iterator.toint())
            mdQ_b = I64(mdQ.iterator.toint())
            dbf = U32(self.head_dim * 4)
            dq_rb = mdQ_b + I64(row) * I64(self.num_heads * self.q_rb)
            hs = (self.num_heads, self.r_v4 * 4)
            Qr, dQr, Kr, sr = _h.rmems((hs, F32), (hs, F32), (self.r_v4 * 4, F32), (self.num_heads, F32))
            dQr.fill(F32(0.0))
            for hi in ct.range_constexpr(self.num_heads):
                qh = (1 << hi) if self.use_sums else hi
                for vi in ct.range_constexpr(self.r_v4):
                    for ci in ct.range_constexpr(4):
                        Qr[hi, vi * 4 + ci] = F32(mQ[row, I32(qh), I32(vi * 128 + ci) + (lane << I32(2))])
            mlk = I32(0)
            for st in ct.range_constexpr(self.k_iters):
                ks = I32(st * 128) + tidx
                if ks < I32(self.k_pad):
                    sIdx[ks] = I32(-1)
                    sDS[ks] = F32(0.0)
                    if ks < I32(self.k_pick):
                        pid = mPk[row, ks]
                        dsv = mDS[row, ks]
                        if (pid >= I32(0)) & (pid < I32(self.num_blocks)) & (dsv != F32(0.0)):
                            sIdx[ks] = pid
                            sDS[ks] = dsv * F32(self.scale_f)
                            mlk = _h.max_i32(mlk, ks + I32(1))
                        else:
                            mMask[row, ks] = I32(0)
            mlk = _h.warp_red(mlk, True)
            if lane == I32(0):
                sWM[wid] = mlk
            cu.arch.sync_threads()
            nt = (_h.max_i32(_h.max_i32(sWM[0], sWM[1]), _h.max_i32(sWM[2], sWM[3])) + I32(3)) >> I32(2)
            if nt > I32(0):
                ph = (row * I32(37)) % nt
                for step in ct.range(0, nt):
                    kt = ph + step
                    kt = kt - nt if kt >= nt else kt
                    pid = sIdx[(kt << I32(2)) + wid]
                    if pid >= I32(0):
                        dsv = sDS[(kt << I32(2)) + wid]
                        for vi in ct.range_constexpr(self.r_v4):
                            for ci in ct.range_constexpr(4):
                                Kr[vi * 4 + ci] = F32(mK[b, pid, I32(vi * 128 + ci) + (lane << I32(2))])
                        sr.fill(F32(0.0))
                        for ri in ct.range_constexpr(self.r_v4 * 4):
                            for hi in ct.range_constexpr(self.num_heads):
                                sr[hi] = sr[hi] + Kr[ri] * Qr[hi, ri]
                        msk = I32(0)
                        for hi in ct.range_constexpr(self.num_heads):
                            v = sr[hi]
                            for si in ct.range_constexpr(5):
                                v = v + _h.SHFL_BFLY_F32[si](v)
                            msk = msk | I32(1 << hi) if v > F32(0.0) else msk
                        if lane == I32(0):
                            mMask[row, (kt << I32(2)) + wid] = msk
                        if msk != I32(0):
                            for vi in ct.range_constexpr(self.r_v4):
                                for hi in ct.range_constexpr(self.num_heads):
                                    if (msk & I32(1 << hi)) != I32(0):
                                        for ci in ct.range_constexpr(4):
                                            dQr[hi, vi * 4 + ci] = dQr[hi, vi * 4 + ci] + dsv * Kr[vi * 4 + ci]
            for hi in ct.range_constexpr(self.num_heads):
                hb = sdQb + (U32(hi * 4) + U32(wid)) * dbf + U32(lane << I32(4))
                for vi in ct.range_constexpr(self.r_v4):
                    _h.st_v4_2d(hb + U32(vi * 512), dQr, hi, vi * 4)
            cu.arch.sync_threads()
            for ei in ct.range_constexpr(self.epi_iters):
                fv = I32(ei * 128) + tidx
                if fv < I32(self.epi_tot):
                    he = fv // I32(self.n_v4)
                    ce = fv - he * I32(self.n_v4)
                    shb = sdQb + U32(he * I32(4)) * dbf + U32(ce << I32(4))
                    go = dq_rb + I64(he) * I64(self.q_rb) + I64(ce) * I64(16 if self.q_dk == 0 else 8)
                    _LDS128_SUM4[self.q_dk](shb, shb + dbf, shb + dbf * U32(2), shb + dbf * U32(3), go)

        @cu.kernel
        def reduce_keys(self, mQ: T, mDS: T, mOrder: T, mBounds: T, mMask: T, mPart: T):
            # Each CTA owns one key and one disjoint subsequence of its
            # selected edges. No unordered cross-query FP32 atomics, and no
            # [queries, picks, heads, features] expansion.
            lane, key, split, _, _ = _h.tids(False)
            begin = mBounds[key]
            end = mBounds[key + I32(1)]
            # A single edge lookup feeds an aligned float4 for FP32 queries.
            # Keep both the head order and the split's edge order unchanged.
            width = self.columns
            total = cu.make_rmem_tensor((width,), F32)
            total.fill(F32(0.0))
            if ct.const_expr(self.use_sums):
                # Issue independent edge -> mask -> float4 loads together, then
                # consume them in the original strided FP32 reduction order.
                # The last group may be short; clamp reads and mask its tail.
                edges, masks, scales, vectors = _h.rmems((4, I32), (4, I32), (4, F32), ((width, 4), F32))
                for i in ct.range(begin + split, end, 4 * self.splits):
                    for j in ct.range_constexpr(4):
                        pos = i + I32(j * self.splits)
                        edges[j] = mOrder[_h.min_i32(pos, end - I32(1))]
                    for j in ct.range_constexpr(4):
                        row = edges[j] // I32(self.k_pick)
                        slot = edges[j] - row * I32(self.k_pick)
                        masks[j] = mMask[row, slot]
                        scales[j] = mDS[row, slot] * F32(self.scale_f)
                    for j in ct.range_constexpr(4):
                        row = edges[j] // I32(self.k_pick)
                        src = cu.local_tile(mQ[row, masks[j], None], (width,), (lane,))
                        cu.autovec_copy(src, vectors[None, j])
                    for j in ct.range_constexpr(4):
                        if (i + I32(j * self.splits) < end) & (masks[j] != I32(0)):
                            for c in ct.range_constexpr(width):
                                total[c] = total[c] + vectors[c, j] * scales[j]
            else:
                s, q = _h.rmems((width, F32), (width, mQ.element_type))
                for i in ct.range(begin + split, end, self.splits):
                    edge = mOrder[i]
                    row = edge // I32(self.k_pick)
                    slot = edge - row * I32(self.k_pick)
                    mask = mMask[row, slot]
                    if mask != I32(0):
                        s.fill(F32(0.0))
                        for hi in ct.range_constexpr(self.num_heads):
                            if (mask & I32(1 << hi)) != I32(0):
                                cu.autovec_copy(cu.local_tile(mQ[row, I32(hi), None], (width,), (lane,)), q)
                                for c in ct.range_constexpr(width):
                                    s[c] = s[c] + F32(q[c])
                        ds = mDS[row, slot] * F32(self.scale_f)
                        for c in ct.range_constexpr(width):
                            total[c] = total[c] + s[c] * ds
            cu.autovec_copy(total, cu.local_tile(mPart[key, split, None], (width,), (lane,)))

        @cu.jit
        def __call__(self, stream: S, mQ: T, mK: T, mPk: T, mDS: T, mOrder: T, mBounds: T, mdQ: T, mPart: T, mMask: T):
            gd = (self.batch, self.q_len, 1) if self.use_2d else (self.rows, 1, 1)
            self.kernel(mQ, mK, mPk, mDS, mMask, mdQ).launch(grid=gd, block=(128, 1, 1), stream=stream)
            self.reduce_keys(mQ, mDS, mOrder, mBounds, mMask, mPart).launch(
                grid=(self.batch * self.num_blocks, self.splits, 1),
                block=(self.head_dim // self.columns, 1, 1),
                stream=stream,
            )

else:  # pragma: no cover
    CuteQsaTopkBwdKernel = None


def get_cute_qsa_topk_bwd_ffi(**kw):
    """Build a cached CuTe SM100 FFI callable for QSA block top-k backward."""
    _h.require_sm100()
    q_dt, k_dt = jnp.dtype(kw.pop("q_dtype")), jnp.dtype(kw.pop("k_dtype"))
    qk, kk = _h.dtype_kind(q_dt), _h.dtype_kind(k_dt)
    k = CuteQsaTopkBwdKernel(q_dtype_kind=qk, k_dtype_kind=kk, **kw)
    DS, b, ql, h, d, p = jax.ShapeDtypeStruct, k.batch, k.q_len, k.num_heads, k.head_dim, k.num_blocks
    kp, r, f32 = k.k_pick, k.rows, jnp.float32
    sq, edges = DS((r, h, d), q_dt), DS((r, kp), jnp.int32)
    source = DS((r, 16, d), f32) if k.use_sums else sq
    in_s = (source, DS((b, p, d), k_dt), edges, DS((r, kp), f32), DS((r * kp,), jnp.int32), DS((b * p + 1,), jnp.int32))
    version = "v7_gather4" if k.use_sums else "v5"
    tag = f"bwd_{version}_b{b}_q{ql}_h{h}_d{d}_p{p}_k{kp}_qk{qk}_kk{kk}_s{round(k.scale_f, 8)}"
    fn = _h.build_ffi(k, in_s, (sq, DS((b * p, k.splits, d), f32), edges), tag, prefix="ejkernel_cute_qsa_topk")
    if not k.use_sums:
        return fn

    def run(query, *args):
        return fn(_query_sums(query), *args)

    return run
