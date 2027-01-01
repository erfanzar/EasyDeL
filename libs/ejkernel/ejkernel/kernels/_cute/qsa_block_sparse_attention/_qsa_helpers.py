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

"""Compact QSA/TopK SM100 CuTe DSL helpers, shared PTX primitives, and base geometry."""

import math
from functools import partial
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np

from ..._registry import Backend, Platform, kernel_registry
from .. import _sm100_utils as _u

HAS_SM100 = _u._HAS_CUTLASS_TCGEN05
cu, ct, pipe, utils, drv = _u._cute, _u._cutlass, _u._cu_pipe, _u._cu_utils, _u._cuda_drv
cpasync, tcgen05, sm100 = _u._cpasync, _u._tcgen05, _u._sm100_helpers
alloc_smem, perm, dtype_kind = _u.alloc_smem_tensor, _u.permute_tensor, _u.dtype_kind
has_blackwell_cute_qsa_support = partial(_u.has_blackwell_cute_support, require_tcgen05=True)
has_blackwell_cute_qsa_dkv_support = has_blackwell_cute_qsa_support
require_sm100 = partial(_u.require_cutlass_sm100, require_tcgen05=True)
_LOG2E = 1.4426950408889634


def sg_i32(x):
    return jax.lax.stop_gradient(x.astype(jnp.int32))


def get_xla_ref(op: str):
    if not any(s.platform == Platform.XLA for s in kernel_registry.list_implementations(op)):
        import_module(f"ejkernel.kernels._xla.{op}")
    return kernel_registry.get(op, platform=Platform.XLA, backend=Backend.ANY)


def qsa_shapes(kw, name: str, align_q: bool = False):
    require_sm100()
    dt = jnp.dtype(kw.pop("dtype"))
    if dt not in (jnp.bfloat16, jnp.float16):
        raise ValueError(f"{name} requires bf16/fp16, got {dt!r}.")
    b, ql, kv = int(kw["batch"]), int(kw["q_len"]), int(kw["kv_len"])
    al = (ql % 128 != 0 or kv % 256 != 0) if align_q else (kv % 128 != 0)
    return dt, dt == jnp.float16, not (b > 1 and al)


def prep3d(arr, shape, is_bshd: bool):
    return jnp.reshape(arr, shape) if is_bshd else jnp.reshape(jnp.transpose(arr, (0, 2, 1, 3)), shape)


def build_ffi(k, in_s, out_s, tag, prefix="ejkernel_cute_qsa", aliases=None):
    require_sm100()
    kw = {"in_specs": in_s, "out_specs": out_s, "tag": tag, "prefix": prefix, "input_output_aliases": aliases}
    return _u.build_cute_tvm_ffi_call(k, **kw)


def pick(c: bool, a, b):
    return a if c else b


if HAS_SM100:
    I16, I32, U32, F32, I64 = ct.Int16, ct.Int32, ct.Uint32, ct.Float32, ct.Int64
    T, S = cu.Tensor, drv.CUstream
    REG_INC, REG_DEC = _u.resolve_reg_alloc_fns()
    MAKE_TMA_A, MAKE_TMA_B = _u.resolve_tma_ab_makers()
    MAJOR_MODE = _u.operand_major_mode()

    def asm(ptx: str, cons: str, ret=None, *, se: bool = True):
        @_u._dsl_user_op
        def _op(*args, loc=None, ip=None):
            ir, ll = _u._mlir_ir, _u._mlir_llvm
            dt = ir.F32Type.get() if ret is F32 else ir.IntegerType.get_signless(64 if ret is I64 else 32)
            ivs = [a.ir_value(loc=loc, ip=ip) for a in args]
            kw = {"has_side_effects": se, "is_align_stack": False, "asm_dialect": ll.AsmDialect.AD_ATT}
            res = ll.inline_asm(None if ret is None else dt, ivs, ptx, cons, **kw, loc=loc, ip=ip)
            return None if ret is None else ret(getattr(res, "res", res))

        return _op

    def asm_cp4(s: str, d: str, c: str):
        p = f"{{.reg .u32 v0,v1,v2,v3; ld.{s}.v4.u32 {{v0,v1,v2,v3}},[$0]; st.{d}.v4.u32 [$1],{{v0,v1,v2,v3}};}}"
        return asm(p, f"{c},~{{memory}}")

    def make_mbar_wait(tag: str, *, cluster: bool = True):
        sc, lbl = ("cluster" if cluster else "cta"), f"L_ejk_qsa_mw_{tag}"
        w = f"mbarrier.try_wait.parity.acquire.{sc}.shared::cta.b64 p_done,[$0],$1,10000000;"
        return asm(f"{{.reg .pred p_done;\n{lbl}: {w} @!p_done bra {lbl};}}", "r,r,~{memory}")

    SHFL_I32 = tuple(asm(f"shfl.sync.idx.b32 $0,$1,{i},31,0xffffffff;", "=r,r", I32, se=False) for i in range(32))
    _BFLY = (16, 8, 4, 2, 1)
    SHFL_BFLY_I32 = tuple(asm(f"shfl.sync.bfly.b32 $0,$1,{x},31,0xffffffff;", "=r,r", I32, se=False) for x in _BFLY)
    _FBF = "{{.reg .b32 _a,_d; mov.b32 _a,$1; shfl.sync.bfly.b32 _d,_a,{x},31,0xffffffff; mov.b32 $0,_d;}}"
    SHFL_BFLY_F32 = tuple(asm(_FBF.format(x=x), "=f,f", F32, se=False) for x in _BFLY)
    _BAL = "{{.reg .pred _p; setp.ne.{t} _p,$1,0; vote.sync.ballot.b32 $0,_p,0xffffffff;}}"
    ballot_u32, ballot_nz = (asm(_BAL.format(t=t), "=r,r", U32, se=False) for t in ("s32", "u32"))
    popc_u32 = asm("popc.b32 $0,$1;", "=r,r", I32, se=False)
    max_i32, min_i32 = (asm(f"{op}.s32 $0,$1,$2;", "=r,r,r", I32, se=False) for op in ("max", "min"))
    _HL = "{{.reg .u32 _lo,_hi; mov.b64 {{_lo,_hi}},$1; mov.u32 $0,_{s};}}"
    i64_lo_u32, i64_hi_u32 = (asm(_HL.format(s=s), "=r,l", U32, se=False) for s in ("lo", "hi"))
    fma_f32 = asm("fma.rn.f32 $0,$1,$2,$3;", "=f,f,f,f", F32, se=False)
    exp2_f32 = asm("ex2.approx.ftz.f32 $0,$1;", "=f,f", F32, se=False)
    _CV = "{{.reg .b32 p0,p1,p2,p3; {c} st.shared::cta.v4.u32 [$0],{{p0,p1,p2,p3}};}}"
    _C8 = (" ".join(f"cvt.rn.{t}x2.f32 p{i},${2 * i + 2},${2 * i + 1};" for i in range(4)) for t in ("bf16", "f16"))
    CVT8_STS128 = tuple(asm(_CV.format(c=c), "r," + "f," * 8 + "~{memory}") for c in _C8)
    st_sv4_f32 = asm("st.shared::cta.v4.f32 [$0],{$1,$2,$3,$4};", "r,f,f,f,f,~{memory}")
    ldg128_sts128 = asm_cp4("global", "shared::cta", "l,r")
    lds128_stg128 = asm_cp4("shared::cta", "global", "r,l")
    _Z4 = "{{.reg .u32 z; mov.u32 z,0; st.{sp}.v4.u32 [$0],{{z,z,z,z}};}}"
    sts128_zero = asm(_Z4.format(sp="shared::cta"), "r,~{memory}")
    stg128_zero = asm(_Z4.format(sp="global"), "l,~{memory}")
    mbar_init = asm("mbarrier.init.shared::cta.b64 [$0],$1;", "r,r,~{memory}")
    fence_mbar_cluster = asm("fence.mbarrier_init.release.cluster;", "~{memory}")
    mbar_arr_cta = asm("{.reg .b64 tok; mbarrier.arrive.release.cta.shared::cta.b64 tok,[$0];}", "r,~{memory}")
    _MA0 = "{.reg .u32 m_c0; mapa.shared::cluster.u32 m_c0,$0,0; "
    mbar_arr_cta0 = asm(_MA0 + "mbarrier.arrive.release.cluster.shared::cluster.b64 _,[m_c0],1;}", "r,~{memory}")

    def set_regs(n: int, inc: bool = True):
        fn = REG_INC if inc else REG_DEC
        if fn is not None:
            fn(n)

    def tids(cl: bool = True, uni: bool = False):
        tx, _, _ = cu.arch.thread_idx()
        bx, by, _ = cu.arch.block_idx()
        w = cu.arch.make_warp_uniform(cu.arch.warp_idx()) if (cl or uni) else (tx >> I32(5))
        if cl:
            rk = cu.arch.make_warp_uniform(cu.arch.block_idx_in_cluster())
            return tx, bx, w, rk, rk == I32(0)
        return tx, bx, by, w, tx & I32(31)

    def wg_ids(tidx, wid):
        hid = wid >> I32(2)
        twg = tidx - (hid << I32(7))
        return hid, twg, twg & I32(31), hid * I32(64)

    def pstates(prod: bool, *ns: int):
        u = pipe.PipelineUserType.Producer if prod else pipe.PipelineUserType.Consumer
        return tuple(pipe.make_pipeline_state(u, n) for n in ns)

    def nbars(*ts: int):
        return tuple(pipe.NamedBarrier(barrier_id=i + 1, num_threads=t) for i, t in enumerate(ts))

    def addrs(m: str, *xs):
        c = U32 if m != "i" else I64
        return tuple(c(x.data_ptr().toint() if m == "p" else x.iterator.toint()) for x in xs)

    def stensors(smem, *specs):
        out = []
        for s in specs:
            if isinstance(s[1], (int, tuple)):
                lay = cu.make_layout((s[1],) if isinstance(s[1], int) else s[1])
                out.append(smem.allocate_tensor(s[0], lay, byte_alignment=s[2] if len(s) > 2 else 16))
            else:
                out.append(alloc_smem(smem, s[0], s[1]))
        return tuple(out)

    def rmems(*specs):
        return tuple(cu.make_rmem_tensor((sh,) if isinstance(sh, int) else sh, dt) for sh, dt in specs)

    def gmodes(*ts):
        return tuple(cu.group_modes(t, 0, 3) for t in ts)

    def perms(mode, *ts):
        return tuple(perm(t, mode) for t in ts)

    def smem_lays(tl, dt, *specs):
        fa, fb = sm100.make_smem_layout_a, sm100.make_smem_layout_b
        return tuple((fa if is_a else fb)(m, tl, dt, n) for m, is_a, n in specs)

    def sl2d(t, i):
        return t[None, None, None, i][(None, None), 0, 0]

    def frags(*specs):
        return tuple((m.make_fragment_A if a else m.make_fragment_B)(s) for m, a, s in specs)

    # CuTe only carries assignments and method receivers through dynamic
    # control flow. Return every advanced state for the kernel to rebind.
    def pstep(p, s, prod: bool = False):
        if prod:
            p.producer_commit(s)
        else:
            p.consumer_wait(s)
            p.consumer_release(s)
        s.advance()
        return s

    def pipes(tma: bool, cl, *specs):
        G, T = pipe.CooperativeGroup, pipe.Agent.Thread
        g, f, out = G(T), (pipe.PipelineTmaUmma.create if tma else pipe.PipelineUmmaAsync.create), []
        for m, s, v in specs:
            kw = {"barrier_storage": m.data_ptr(), "num_stages": s, "producer_group": g, "cta_layout_vmnk": cl}
            out.append(f(**kw, **({"consumer_group": g, "tx_count": v} if tma else {"consumer_group": G(T, v)})))
        return tuple(out)

    def make_mma(dt, mn, cg, bms):
        s, ms, out = tcgen05.OperandSource.SMEM, (MAJOR_MODE.K, MAJOR_MODE.MN), []
        tr = getattr(sm100, "make_trivial_tiled_mma", None)
        for b in bms:
            bm = ms[b]
            op = tr(dt, dt, ms[0], bm, F32, cg, mn, s) if tr else None
            out.append(op or cu.make_tiled_mma(tcgen05.MmaF16BF16Op(dt, F32, (*mn, 16), cg, s, ms[0], bm)))
        return tuple(out)

    def init_mma4(tmem_base, kz, ka, mz, ma):
        for mma, acc in ((kz, False), (ka, True), (mz, False), (ma, True)):
            mma.set(tcgen05.Field.ACCUMULATE, acc)
        return cu.make_tensor(tmem_base, kz.make_fragment_C(cu.append(kz.partition_shape_C((256, 128)), 4)).layout)

    def tma_pairs(cg, tl, *specs):
        cs, g2s, out = cu.make_layout((2, 1, 1, 1)).shape, cpasync.CopyBulkTensorTileG2SOp(cg), []
        for is_a, t, sl, mma in specs:
            out.extend((MAKE_TMA_A if is_a else MAKE_TMA_B)(g2s, t, cu.slice_(sl, (None, None, None, 0)), tl, mma, cs))
        return tuple(out)

    def alloc_tmem(st, bar, wid: int, cols: int, two_cta: bool = True, sync_bar: bool = False):
        kw = {"barrier_for_retrieve": bar, "allocator_warp_id": wid, "is_two_cta": two_cta}
        if two_cta:
            kw["two_cta_tmem_dealloc_mbar_ptr"] = st.tmem_dealloc_mbar.ptr
        tmem = utils.TmemAllocator(st.tmem_holding_buf.ptr, **kw)
        if sync_bar:
            bar.arrive_and_wait()
        (cu.arch.cluster_arrive_relaxed(), cu.arch.cluster_wait()) if two_cta else cu.arch.sync_threads()
        tmem.allocate(cols)
        tmem.wait_for_alloc()
        return tmem, tmem.retrieve_ptr(F32)

    def finish_tmem(tmem, base, two_cta: bool = True):
        (cu.arch.cluster_arrive_relaxed(), cu.arch.cluster_wait()) if two_cta else cu.arch.sync_threads()
        tmem.relinquish_alloc_permit()
        tmem.free(base)

    def make_t2r(s2d, sh, rep, tidx):
        atom = cu.make_copy_atom(tcgen05.Ld32x32bOp(repeat=rep, pack=tcgen05.Pack.NONE), F32)
        tiled = tcgen05.make_tmem_copy(atom, cu.local_tile(s2d, sh, (0, 0)))
        thr = tiled.get_slice(tidx)
        tDc = thr.partition_D(cu.make_identity_tensor(sh))
        return (tiled, thr, sh), tDc, tDc[0][0]

    def t2r(pkg, src2d, col, dst):
        tiled, thr, sh = pkg
        cu.copy(tiled, thr.partition_S(cu.local_tile(src2d, sh, (0, col))), dst)
        cu.arch.fence_view_async_tmem_load()

    def tma_load(atom, g, idx, thr, sg, p, pr, mode: int = 0):
        fn = thr.partition_A if mode == 1 else thr.partition_B
        for h in range(2 if mode == 2 else 1):
            tCg = fn(cu.local_tile(g, (256 if mode == 1 else 128, 64), (h if mode == 2 else idx, None)))
            tSs, tSg = cpasync.tma_partition(atom, 0, cu.make_layout(1), sg, cu.group_modes(tCg, 0, 3))
            for s in range(2 if mode == 2 else 4):
                p.producer_acquire(pr)
                src = tSg[None, idx + I32(s)] if mode == 2 else tSg[None, s]
                cu.copy(atom, src, tSs[None, s if mode == 1 else pr.index], tma_bar_ptr=p.producer_get_barrier(pr))
                pr.advance()
        return pr

    def gemm_sl(m0, m1, tC, tA, tB, n_kb: int):
        for ki in range(n_kb):
            cu.gemm(m0 if ki == 0 else m1, tC, tA[None, None, ki], tB[None, None, ki], tC)

    def mma_k(pkg, c, tC, tCrA, tCrB, n_sl: int, out_p=None, out_pr=None):
        if out_p is not None:
            out_p.producer_acquire(out_pr)
        mz, ma, p, n_kb = pkg
        for kk in range(n_sl):
            p.consumer_wait(c)
            gemm_sl(mz if kk == 0 else ma, ma, tC, tCrA[None, None, None, kk], tCrB[None, None, None, c.index], n_kb)
            p.consumer_release(c)
            c.advance()
        if out_p is not None:
            return c, pstep(out_p, out_pr, True)
        return c

    def mma_mn2x2(m0, m1, tCt_all, tCrA, a_off, tCrB, p, c, n_kb: int):
        for dh in range(2):
            tCo = tCt_all[None, None, None, I32(2 + dh)]
            for ks in range(2):
                p.consumer_wait(c)
                tA = tCrA[None, None, None, ks if a_off is None else (a_off + I32(ks))]
                gemm_sl(m0 if ks == 0 else m1, m1, tCo, tA, tCrB[None, None, None, c.index], n_kb)
                p.consumer_release(c)
                c.advance()
        return c

    def cvt8_sts(fp16_i: int, addr, buf, off: int, sc=None):
        CVT8_STS128[fp16_i](addr, *((buf[off + i] if sc is None else buf[off + i] * sc) for i in range(8)))

    def st_v4_2d(addr, buf, r: int, off: int):
        st_sv4_f32(addr, *(buf[r, off + i] for i in range(4)))

    def s128_sw(rb, ci: int, sw):
        return rb + ((U32(ci) ^ sw) * U32(16))

    def zero_s128_4(rb, c0: int, sw):
        for i in range(4):
            sts128_zero(s128_sw(rb, c0 + i, sw))

    def m16_slice(lo, hi, c16: int):
        w = lo if c16 < 2 else hi
        return (w & U32(0xFFFF)) if (c16 & 1) == 0 else (w >> U32(16))

    def warp_red(v, is_max: bool = False):
        for op in SHFL_BFLY_I32:
            v = max_i32(v, op(v)) if is_max else (v + op(v))
        return v

    def gpack_sum_f32(v, gp: int):
        for thr, idx in ((8, 2), (4, 3), (2, 4)):
            if gp >= thr:
                v = v + SHFL_BFLY_F32[idx](v)
        return v

    class _Qsa256Base:
        """Shared geometry, metadata builders, and ``@cute.jit`` helpers for 2-CTA ``D=256`` QSA kernels."""

        def _init_common(self, *, is_bshd_kv=None, name: str = "", **kw):
            for k in ("batch", "q_len", "kv_len", "num_heads", "num_kv_heads", "idx_heads"):
                setattr(self, k, int(kw[k]))
            for k in ("causal", "has_q_pos", "has_q_phys", "has_key_valid", "has_segments", "is_fp16"):
                setattr(self, k, bool(kw[k]))
            self.has_kv_pos = bool(kw["has_kv_pos"]) and self.has_q_pos
            self.need_kv_pos, sc = self.causal and self.has_kv_pos, float(kw["softmax_scale"])
            self.scale_f, self.scale_log2e = sc, sc * _LOG2E
            self.fp16_i, self.elem_dtype = int(self.is_fp16), (ct.Float16 if self.is_fp16 else ct.BFloat16)
            ng = math.lcm(self.idx_heads, self.num_kv_heads)
            self.num_groups, self.q_per_group = ng, self.num_heads // ng
            self.kv_repeat, self.idx_repeat = ng // self.num_kv_heads, ng // self.idx_heads
            self.cta_group = tcgen05.CtaGroup.TWO
            self.tiles_128, self.num_qb = (self.kv_len + 127) // 128, (self.q_len + 63) // 64
            if is_bshd_kv is not None:
                self.is_bshd_kv = bool(is_bshd_kv)
                self.fast_causal_skip = self.causal and (not self.has_q_pos) and (not self.has_q_phys)
                gp = math.gcd(self.q_per_group, 8)
                self.g_pack, self.gp_shift, self.gp_mask = gp, gp.bit_length() - 1, gp - 1
                hs = self.q_per_group // gp
                self.head_subs, self.h_grid, self.h_total = hs, ng * hs, self.batch * ng * hs
                self.bq_cta, self.bq_cluster = 128 // gp, 256 // gp
                self.num_q_clusters = (self.q_len + self.bq_cluster - 1) // self.bq_cluster
                self.use_bh_outer = self.num_q_clusters >= 128
                if self.tiles_128 > 512:
                    raise ValueError(f"{name} supports tiles_128 <= 512, got {self.tiles_128}.")

        def tag(self, ver: str, is_bshd: bool, extra: str = "") -> str:
            dt_s, lay_s = ("f16" if self.is_fp16 else "bf16"), ("bshd" if is_bshd else "bhtd")
            h = f"h{self.num_heads}_{self.num_kv_heads}_{self.idx_heads}{extra}"
            f = f"c{int(self.causal)}_qp{int(self.has_q_pos)}_kp{int(self.has_kv_pos)}_ph{int(self.has_q_phys)}"
            g = f"kv{int(self.has_key_valid)}_sg{int(self.has_segments)}_s{round(self.scale_f, 8)}"
            return f"{ver}_{dt_s}_{lay_s}_b{self.batch}_q{self.q_len}_k{self.kv_len}_{h}_{f}_{g}"

        def kv_sh3d(self, is_bshd: bool):
            b, kv, hkv = self.batch, self.kv_len, self.num_kv_heads
            return (b * kv, hkv, 256) if is_bshd else (b * hkv, kv, 256)

        def aux_specs(self):
            S, b, ql, kv, t = jax.ShapeDtypeStruct, self.batch, self.q_len, self.kv_len, self.tiles_128
            r, bi, i32, m64 = b * ql, b * self.idx_heads, jnp.int32, S((b * self.idx_heads, t, ql), np.int64)
            s1, s2 = (1,), (1, 1)
            shs = ((bi, t, self.num_qb), (r,) if self.has_q_pos else s1, (b, kv) if self.has_kv_pos else s2)
            shs += ((b, kv) if self.has_key_valid else s2, (r,) if self.has_segments else s1)
            return (m64, m64, *(S(s, i32) for s in (*shs, (b, kv) if self.has_segments else s2)))

        def _decode_q_cluster(self, bidx, rank):
            cx, nqc, ht = bidx >> I32(1), I32(self.num_q_clusters), I32(self.h_total)
            bh, qcr = (cx // nqc, cx - (cx // nqc) * nqc) if self.use_bh_outer else (cx - (cx // ht) * ht, cx // ht)
            hg_i = I32(self.h_grid)
            bz = I32(0) if self.batch == 1 else bh // hg_i
            hg = bh if self.batch == 1 else bh - bz * hg_i
            hs, qpg = self.head_subs, I32(self.q_per_group)
            grp = hg if hs == 1 else hg // I32(hs)
            gb = hg * qpg if hs == 1 else grp * qpg + (hg - grp * I32(hs)) * I32(self.g_pack)
            kvh = grp if self.kv_repeat == 1 else grp // I32(self.kv_repeat)
            ih = grp if self.idx_repeat == 1 else grp // I32(self.idx_repeat)
            qcb = (I32(self.num_q_clusters - 1) - qcr if self.causal else qcr) * I32(self.bq_cluster)
            res = (bz, gb, ih, bz * I32(self.idx_heads) + ih, qcb, qcb + rank * I32(self.bq_cta))
            if self.is_bshd_kv and self.batch > 1:
                return (*res, bz * I32(self.kv_len // 128), bz * I32(self.kv_len // 64), kvh)
            return (*res, I32(0), I32(0), kvh if self.is_bshd_kv else bz * I32(self.num_kv_heads) + kvh)

        @cu.jit
        def _arrive_cta0(self, leader, u):
            if leader:
                mbar_arr_cta(u)
            else:
                mbar_arr_cta0(u)

        @cu.jit
        def _wg_sync(self, hid, b0, b1):
            if hid == I32(0):
                b0.arrive_and_wait()
            else:
                b1.arrive_and_wait()

        @cu.jit
        def _row_q_meta(self, my_qb, rloc, bz, mQS, mQP):
            my_q = my_qb + (rloc >> I32(self.gp_shift))
            my_q_ok = my_q < I32(self.q_len)
            my_row = bz * I32(self.q_len) + my_q
            rs = my_row if my_q_ok else I32(0)
            qs = I32(0)
            if ct.const_expr(self.has_segments):
                qs = mQS[rs]
            qp = I32(0)
            if ct.const_expr(self.need_kv_pos):
                qp = mQP[rs]
            return my_q, my_q_ok, my_row, qs, qp

        @cu.jit
        def _load_sq_sw128(self, tidx, bz, my_qb, g_base, mSrc, sDst):
            sb = U32(sDst.iterator.toint())
            mb = I64(mSrc.iterator.toint())
            rl = tidx >> I32(3)
            c8 = tidx & I32(7)
            for rb in ct.range_constexpr(4):
                rs = I32(rb * 32) + rl
                qg = my_qb + (rs >> I32(self.gp_shift))
                sr = U32(rs) * U32(128) + (U32(c8) ^ (U32(rs) & U32(7))) * U32(16)
                hg = g_base + (rs & I32(self.gp_mask))
                gr = ((I64(bz) * I64(self.q_len) + I64(qg)) * I64(self.num_heads) + I64(hg)) * I64(256)
                for st in ct.range_constexpr(4):
                    sa = sb + U32(st * 16384) + sr
                    if qg < I32(self.q_len):
                        ldg128_sts128(mb + (gr + I64(st * 64) + I64(c8 << I32(3))) * I64(2), sa)
                    else:
                        sts128_zero(sa)

        @cu.jit
        def _find_active_kt(self, pt2, bi, qcb, mBHM, sAct, sNum, wg2_bar):
            tl = I32(self.tiles_128)
            lim = tl
            if ct.const_expr(self.fast_causal_skip):
                qhi = min_i32(qcb + I32(self.bq_cluster - 1), I32(self.q_len - 1))
                lim = max_i32(I32(0), min_i32((qhi >> I32(7)) + I32(1), tl))
            qb0 = qcb >> I32(6)
            sm = (I32(0x3) if ((qcb >> I32(5)) & I32(1)) == I32(0) else I32(0xC)) if self.bq_cluster == 32 else I32(0xF)
            n_chk = 1 if self.bq_cluster <= 64 else (2 if self.bq_cluster == 128 else 4)
            for it in ct.range_constexpr(4):
                kt = I32(it * 128) + pt2
                if kt < lim:
                    act = I32(0)
                    for dq in ct.range_constexpr(n_chk):
                        if qb0 + I32(dq) < I32(self.num_qb):
                            act = I32(1) if (mBHM[bi, kt, qb0 + I32(dq)] & sm) != I32(0) else act
                    sAct[kt] = I16(act)
            wg2_bar.arrive_and_wait()
            self._pack_active(pt2, lim, sAct, sNum)

        @cu.jit
        def _pack_active(self, pt, lim, sAct, sNum, rev_top: ct.Constexpr = 0):
            if pt < I32(32):
                cnt = I32(0)
                base = I32(0)
                pm = (U32(1) << U32(pt)) - U32(1)
                while base < lim:
                    pk = base + pt
                    pv = I32(0)
                    if pk < lim:
                        pv = I32(1) if sAct[pk] != I16(0) else I32(0)
                    bm = ballot_u32(pv)
                    if pv != I32(0):
                        v = I16(I32(rev_top) - pk) if rev_top > 0 else I16(pk)
                        sAct[cnt + popc_u32(bm & pm)] = v
                    cnt = cnt + popc_u32(bm)
                    base = base + I32(32)
                if pt == I32(0):
                    sNum[0] = cnt

        @cu.jit
        def _filt32(self, m32, col0, bz, lane, qs, qp, mKV, mKVS, mKVP):
            k = col0 + lane
            if ct.const_expr(self.has_key_valid):
                ok = I32(0)
                if k < I32(self.kv_len):
                    ok = I32(1) if mKV[bz, k] != I32(0) else I32(0)
                m32 = m32 & ballot_u32(ok)
            if ct.const_expr(self.has_segments or self.need_kv_pos):
                s = I32(-1)
                p = I32(0x7FFFFFFF)
                if k < I32(self.kv_len):
                    if ct.const_expr(self.has_segments):
                        s = mKVS[bz, k]
                    if ct.const_expr(self.need_kv_pos):
                        p = mKVP[bz, k]
                f = U32(0)
                for j in ct.range_constexpr(32):
                    o = I32(1)
                    if ct.const_expr(self.has_segments):
                        o = I32(0) if SHFL_I32[j](s) != qs else o
                    if ct.const_expr(self.need_kv_pos):
                        o = I32(0) if SHFL_I32[j](p) > qp else o
                    f = f | U32(1 << j) if o != I32(0) else f
                m32 = m32 & f
            return m32

        @cu.jit
        def _lmask64(self, bi, bz, kt, q, hid, lane, qs, qp, mLo, mHi, mKV, mKVS, mKVP):
            clo = kt * I32(128) + hid * I32(64)
            ml = U32(0)
            mh = U32(0)
            if q < I32(self.q_len):
                m64 = mLo[bi, kt, q] if hid == I32(0) else mHi[bi, kt, q]
                ml = i64_lo_u32(m64)
                mh = i64_hi_u32(m64)
            ml = self._filt32(ml, clo, bz, lane, qs, qp, mKV, mKVS, mKVP)
            return ml, self._filt32(mh, clo + I32(32), bz, lane, qs, qp, mKV, mKVS, mKVP)

        @cu.jit
        def _store_q_out(self, zero: ct.Constexpr, twg, gc0, bz, my_qb, g_base, sEh, mOut_b):
            rl = twg >> I32(3)
            c8 = twg & I32(7)
            gc = gc0 + I64(c8 * I32(8))
            bzo = I64(bz) * I64(self.q_len)
            for ds in ct.range_constexpr(4 if zero else 1):
                gci = gc + I64(ds * 64)
                for rb in ct.range_constexpr(8):
                    r = I32(rb * 16) + rl
                    qg = my_qb + (r >> I32(self.gp_shift))
                    if qg < I32(self.q_len):
                        hg = g_base + (r & I32(self.gp_mask))
                        ga = mOut_b + (((bzo + I64(qg)) * I64(self.num_heads) + I64(hg)) * I64(256) + gci) * I64(2)
                        if ct.const_expr(zero):
                            stg128_zero(ga)
                        else:
                            lds128_stg128(sEh + U32(r) * U32(128) + (U32(c8) ^ (U32(r) & U32(7))) * U32(16), ga)

        @cu.jit
        def _q_epi_dh(self, dh: ct.Constexpr, hid, twg, ch_off, bz, my_qb, g_base, sEh, mOut_b, b0, b1):
            self._wg_sync(hid, b0, b1)
            self._store_q_out(False, twg, I64(dh * 128) + I64(ch_off), bz, my_qb, g_base, sEh, mOut_b)
            if ct.const_expr(dh == 0):
                self._wg_sync(hid, b0, b1)

else:  # pragma: no cover
    I16 = I32 = U32 = F32 = I64 = T = S = REG_INC = REG_DEC = MAKE_TMA_A = MAKE_TMA_B = MAJOR_MODE = None
    _Qsa256Base = object
