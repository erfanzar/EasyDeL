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

"""Blackwell SM100/SM103 CUTLASS CuTe DSL 2-CTA ``tcgen05`` FlashAttention-4 kernels.

Implements warp-specialized 2-CTA cooperative ``tcgen05.mma`` (``CtaGroup.TWO``,
``cluster=(2, 1, 1)``, ``mma_tiler_mnk=(256, 128, 64)``) attention kernels:

1. :class:`CuteFa4FwdKernel`: 1Q split-col & 2Q staggered ping-pong forward
   with lazy TMEM ``O`` rescaling and saved base-2 ``LSE``.
2. :class:`CuteFa4BwdDQKernel`: zero-atomic persistent-TMEM ``dQ`` backward
   with 1-step lookahead and native 64-col ``dQ1`` for MLA.
3. :class:`CuteFa4BwdDKVKernel` / :class:`CuteFa4BwdDKVAtomicKernel`: GQA-grouped
   ``dK/dV`` backward across Mode 1 (``DK<=128, DV<=128``), Mode 1.5 (``DK>128,
   DV<=128`` MLA), and Mode 2 (``DV>128``, optional ``g_splits`` FP32 atomics).

Supports ``bfloat16`` with ``DK in {64, 128, 192, 256}``, ``DV in {64, 128, 256}``,
GQA/MQA/MHA, causal/non-causal with ``causal_offset``, unaligned sequence lengths,
and native ``BSHD`` / ``BHTD`` layouts.

Note:
    Intentionally omits postponed annotation evaluation (PEP 563) so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live types.
"""

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .._sm100_utils import (
    _HAS_CUTLASS_TCGEN05,
    _cpasync,
    _cu_pipe,
    _cu_utils,
    _cuda_drv,
    _cute,
    _cutlass,
    _dsl_user_op,
    _mlir_ir,
    _mlir_llvm,
    _sm100_helpers,
    _tcgen05,
    alloc_smem_tensor,
    build_cute_tvm_ffi_call,
    has_blackwell_cute_support,
    make_mma_op_bf16,
    operand_major_mode,
    permute_tensor,
    require_cutlass_sm100,
    resolve_reg_alloc_fns,
    resolve_tma_ab_makers,
)

_LOG2E = 1.4426950408889634
_SUPPORTED_DK = frozenset({64, 128, 192, 256})
_SUPPORTED_DV = frozenset({64, 128, 256})


@functools.lru_cache(maxsize=1)
def has_blackwell_cute_fa4_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL ``tcgen05`` FA4 is available."""
    return has_blackwell_cute_support(require_tcgen05=True)


def is_cute_fa4_eligible(
    *,
    dtype,
    head_dim_qk,
    head_dim_v,
    num_heads,
    num_kv_heads,
    attention_mask=None,
    bias=None,
    sliding_window=None,
    logits_soft_cap=None,
    softmax_aux=None,
    block_tables=None,
):
    """Return True when inputs qualify for Blackwell SM100 2-CTA ``tcgen05`` FA4."""
    if not has_blackwell_cute_fa4_support():
        return False
    try:
        if jnp.dtype(dtype) != jnp.dtype(jnp.bfloat16):
            return False
    except Exception:
        return False
    if int(head_dim_qk) not in _SUPPORTED_DK or int(head_dim_v) not in _SUPPORTED_DV:
        return False
    if int(num_kv_heads) <= 0 or int(num_heads) <= 0 or (int(num_heads) % int(num_kv_heads)) != 0:
        return False
    return all(x is None for x in (attention_mask, bias, sliding_window, logits_soft_cap, softmax_aux, block_tables))


def _alias_smem_tensor(base_tensor, layout):
    """Create a tensor view over *base_tensor*'s swizzled SMEM pointer with *layout*."""
    return _cute.make_tensor(base_tensor.iterator, layout.outer if hasattr(layout, "outer") else layout)


if _HAS_CUTLASS_TCGEN05:
    _I32, _U32, _I64 = _cutlass.Int32, _cutlass.Uint32, _cutlass.Int64
    _F32, _BF16 = _cutlass.Float32, _cutlass.BFloat16
    _REG_INC, _REG_DEC = resolve_reg_alloc_fns()
    _MAKE_TMA_A, _MAKE_TMA_B = resolve_tma_ab_makers()
    _MAJOR_MODE = operand_major_mode()

    _PTX = {
        "clamp": "{\n .reg .s32 t;\n max.s32 t, $1, $2; min.s32 $0, t, $3;\n}",
        "lt_i": "{\n .reg .pred p;\n setp.lt.s32 p, $1, $2; selp.s32 $0, $3, $4, p;\n}",
        "lt_f": "{\n .reg .pred p;\n setp.lt.s32 p, $1, $2; selp.f32 $0, $3, $4, p;\n}",
        "gt_f": "{\n .reg .pred p;\n setp.gt.f32 p, $1, $2; selp.f32 $0, $3, $4, p;\n}",
        "gt_i": "{\n .reg .pred p;\n setp.gt.f32 p, $1, $2; selp.s32 $0, $3, $4, p;\n}",
        "valid_f": (
            "{\n .reg .pred p0, p1;\n setp.lt.s32 p0, $1, $2; setp.le.s32 p1, $3, $4;\n"
            " and.pred p0, p0, p1; selp.f32 $0, $5, $6, p0;\n}"
        ),
        "cvt8": (
            "{\n .reg .b32 p0, p1, p2, p3;\n"
            " cvt.rn.bf16x2.f32 p0, $2, $1; cvt.rn.bf16x2.f32 p1, $4, $3;\n"
            " cvt.rn.bf16x2.f32 p2, $6, $5; cvt.rn.bf16x2.f32 p3, $8, $7;\n"
            " st.shared::cta.v4.u32 [$0], {p0, p1, p2, p3};\n}"
        ),
        "ds2": (
            "{\n .reg .b32 p0, u0, u1, o0; .reg .f32 fp0, fp1, t0, t1;\n ld.shared::cta.u32 p0, [$1];\n"
            " shl.b32 u0, p0, 16; and.b32 u1, p0, 0xffff0000; mov.b32 fp0, u0; mov.b32 fp1, u1;\n"
            " mul.f32 t0, fp0, $2; mul.f32 t1, fp1, $3; cvt.rn.bf16x2.f32 o0, t1, t0; mov.b32 $0, o0;\n}"
        ),
        "sl_sd": (
            "{\n .reg .pred p_l, p_d, p_in, p_ld_l, p_ld_d, p_ok; .reg .f32 val, nval;\n"
            " setp.lt.s32 p_l, $0, 64; not.pred p_d, p_l; setp.lt.s32 p_in, $1, $2;\n"
            " and.pred p_ld_l, p_l, p_in; and.pred p_ld_d, p_d, p_in; mov.f32 val, 0f00000000;\n"
            " @p_ld_l ld.global.f32 val, [$3]; @p_ld_d ld.global.f32 val, [$4];\n"
            " setp.gt.f32 p_ok, val, $7; and.pred p_ok, p_ok, p_ld_l; neg.f32 nval, val;\n"
            " @p_l selp.f32 val, nval, 0f00000000, p_ok;\n"
            " @p_l st.shared::cta.f32 [$5], val; @p_d st.shared::cta.f32 [$6], val;\n}"
        ),
        "stg128": (
            "{\n .reg .pred p; .reg .u32 v0, v1, v2, v3;\n setp.lt.s32 p, $0, $1;\n"
            " @p ld.shared::cta.v4.u32 {v0, v1, v2, v3}, [$2]; @p st.global.v4.u32 [$3], {v0, v1, v2, v3};\n}"
        ),
        "red128": (
            "{\n .reg .pred p; .reg .f32 f0, f1, f2, f3;\n setp.lt.s32 p, $0, $1;\n"
            " @p ld.shared::cta.v4.f32 {f0, f1, f2, f3}, [$2];\n"
            " @p red.relaxed.gpu.global.add.v4.f32 [$3], {f0, f1, f2, f3};\n}"
        ),
        "zero128": (
            "{\n .reg .pred p; .reg .u32 z;\n mov.u32 z, 0; setp.lt.s32 p, $0, $1;\n"
            " @p st.global.v4.u32 [$2], {z, z, z, z};\n}"
        ),
        "arr_loc": "{\n .reg .b64 tok;\n mbarrier.arrive.release.cta.shared::cta.b64 tok, [$0];\n}",
        "arr_ldr": (
            "{\n .reg .pred p0; .reg .b64 tok; .reg .u32 m0;\n setp.eq.s32 p0, $1, 0;\n"
            " @p0 mbarrier.arrive.release.cta.shared::cta.b64 tok, [$0];\n"
            " @!p0 mapa.shared::cluster.u32 m0, $0, 0;\n"
            " @!p0 mbarrier.arrive.release.cluster.shared::cluster.b64 _, [m0], 1;\n}"
        ),
    }

    def _asm(ret_ty, asm_str, cons, args, *, side_effects=False, loc=None, ip=None):
        res = _mlir_llvm.inline_asm(
            ret_ty,
            [a.ir_value(loc=loc, ip=ip) for a in args],
            asm_str,
            cons,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=_mlir_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return getattr(res, "res", res)

    def _asm_f32(asm_str, cons, args, *, side_effects=False, loc=None, ip=None):
        return _F32(_asm(_mlir_ir.F32Type.get(), asm_str, cons, args, side_effects=side_effects, loc=loc, ip=ip))

    def _asm_i32(asm_str, cons, args, *, side_effects=False, loc=None, ip=None):
        return _I32(
            _asm(_mlir_ir.IntegerType.get_signless(32), asm_str, cons, args, side_effects=side_effects, loc=loc, ip=ip)
        )

    def _asm_void(asm_str, cons, args, *, side_effects=True, loc=None, ip=None):
        _asm(None, asm_str, cons, args, side_effects=side_effects, loc=loc, ip=ip)

    def _uop_1(asm_str, cons, a_t, fn=_asm_void, rt=None, se=False):
        @_dsl_user_op
        def _fn(x: a_t, *, loc=None, ip=None) -> rt:
            return fn(asm_str, cons, (x,), side_effects=se, loc=loc, ip=ip)

        return _fn

    def _uop_2(asm_str, cons, a_t, b_t, fn=_asm_void, rt=None):
        @_dsl_user_op
        def _fn(a: a_t, b: b_t, *, loc=None, ip=None) -> rt:
            return fn(asm_str, cons, (a, b), loc=loc, ip=ip)

        return _fn

    def _uop_3(asm_str, cons, a_t, b_t, c_t, fn=_asm_void, rt=None, se=False):
        @_dsl_user_op
        def _fn(a: a_t, b: b_t, c: c_t, *, loc=None, ip=None) -> rt:
            return fn(asm_str, cons, (a, b, c), side_effects=se, loc=loc, ip=ip)

        return _fn

    def _uop_4(key, cons, a_t, b_t, c_t, d_t, fn=_asm_void, rt=None):
        asm_str = _PTX[key]

        @_dsl_user_op
        def _fn(a: a_t, b: b_t, c: c_t, d: d_t, *, loc=None, ip=None) -> rt:
            return fn(asm_str, cons, (a, b, c, d), loc=loc, ip=ip)

        return _fn

    _exp2_f32 = _uop_1("ex2.approx.ftz.f32 $0, $1;", "=f,f", _F32, _asm_f32, _F32)
    _log2_f32 = _uop_1("lg2.approx.ftz.f32 $0, $1;", "=f,f", _F32, _asm_f32, _F32)
    _rcp_f32 = _uop_1("rcp.approx.ftz.f32 $0, $1;", "=f,f", _F32, _asm_f32, _F32)
    _ld_shared_f32 = _uop_1("ld.shared::cta.f32 $0, [$1];", "=f,r,~{memory}", _U32, _asm_f32, _F32, se=True)
    _bar_sync_128 = _uop_1("bar.sync $0, 128;", "r,~{memory}", _U32, se=True)
    _mbar_arrive_local = _uop_1(_PTX["arr_loc"], "r,~{memory}", _U32, se=True)
    _fmax_f32 = _uop_2("max.f32 $0, $1, $2;", "=f,f,f", _F32, _F32, _asm_f32, _F32)
    _st_shared_f32 = _uop_2("st.shared::cta.f32 [$0], $1;", "r,f,~{memory}", _U32, _F32)
    _mbar_init_cnt = _uop_2("mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}", _U32, _U32)
    _mbar_arrive_leader = _uop_2(_PTX["arr_ldr"], "r,r,~{memory}", _U32, _I32)
    _fma_f32 = _uop_3("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", _F32, _F32, _F32, _asm_f32, _F32)
    _clamp_s32 = _uop_3(_PTX["clamp"], "=r,r,r,r", _I32, _I32, _I32, _asm_i32, _I32)
    _ds2_pack_f32 = _uop_3(_PTX["ds2"], "=f,r,f,f,~{memory}", _U32, _F32, _F32, _asm_f32, _F32, se=True)
    _stg128_zero_if = _uop_3(_PTX["zero128"], "r,r,l,~{memory}", _I32, _I32, _I64, se=True)
    _sel_lt_s32 = _uop_4("lt_i", "=r,r,r,r,r", _I32, _I32, _I32, _I32, _asm_i32, _I32)
    _sel_lt_f32 = _uop_4("lt_f", "=f,r,r,f,f", _I32, _I32, _F32, _F32, _asm_f32, _F32)
    _sel_gt_f32 = _uop_4("gt_f", "=f,f,f,f,f", _F32, _F32, _F32, _F32, _asm_f32, _F32)
    _sel_gt_s32 = _uop_4("gt_i", "=r,f,f,r,r", _F32, _F32, _I32, _I32, _asm_i32, _I32)
    _lds128_stg128_if = _uop_4("stg128", "r,r,r,l,~{memory}", _I32, _I32, _U32, _I64)
    _lds128_redg128_if = _uop_4("red128", "r,r,r,l,~{memory}", _I32, _I32, _U32, _I64)

    @_dsl_user_op
    def _sel_valid_f32(a: _I32, b: _I32, c: _I32, d: _I32, t: _F32, f: _F32, *, loc=None, ip=None) -> _F32:
        return _asm_f32(_PTX["valid_f"], "=f,r,r,r,r,f,f", (a, b, c, d, t, f), loc=loc, ip=ip)

    @_dsl_user_op
    def _cvt8_sts128(
        a: _U32, f0: _F32, f1: _F32, f2: _F32, f3: _F32, f4: _F32, f5: _F32, f6: _F32, f7: _F32, *, loc=None, ip=None
    ):
        _asm_void(_PTX["cvt8"], "r,f,f,f,f,f,f,f,f,~{memory}", (a, f0, f1, f2, f3, f4, f5, f6, f7), loc=loc, ip=ip)

    @_dsl_user_op
    def _load_sl_sd_ptx(
        tw: _I32, qi: _I32, sq: _I32, gL: _I64, gD: _I64, sL: _U32, sD: _U32, thr: _F32, *, loc=None, ip=None
    ):
        _asm_void(_PTX["sl_sd"], "r,r,r,l,l,r,r,f,~{memory}", (tw, qi, sq, gL, gD, sL, sD, thr), loc=loc, ip=ip)

    @_dsl_user_op
    def _st_shared_v4_f32(addr: _U32, f0: _F32, f1: _F32, f2: _F32, f3: _F32, *, loc=None, ip=None):
        _asm_void(
            "st.shared::cta.v4.f32 [$0], {$1, $2, $3, $4};",
            "r,f,f,f,f,~{memory}",
            (addr, f0, f1, f2, f3),
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _fence_mbar_init_cluster(*, loc=None, ip=None):
        _asm_void("fence.mbarrier_init.release.cluster;", "~{memory}", (), loc=loc, ip=ip)

    def _make_mbar_wait(tag):
        lbl = f"L_ejk_fa4_mw_{tag}"
        asm = (
            f"{{\n .reg .pred p_done;\n{lbl}:\n"
            " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_done, [$0], $1, 10000000;\n"
            f" @!p_done bra {lbl};\n}}"
        )

        @_dsl_user_op
        def _wait(mbar: _U32, phase: _U32, *, loc=None, ip=None):
            _asm_void(asm, "r,r,~{memory}", (mbar, phase), loc=loc, ip=ip)

        return _wait

    _mw_fwd_pfull, _mw_fwd_p0full = _make_mbar_wait("fwd_pfull"), _make_mbar_wait("fwd_p0full")
    _mw_fwd_p1full, _mw_dq_dsfull = _make_mbar_wait("fwd_p1full"), _make_mbar_wait("dq_dsfull")
    _mw_dkv_pfull, _mw_dkv_dstfull = _make_mbar_wait("dkv_pfull"), _make_mbar_wait("dkv_dstfull")
    _mw_dkv_epi_dv2, _mw_dkv_epi_dk = _make_mbar_wait("dkv_epidv2"), _make_mbar_wait("dkv_epidk")

    # =========================================================================
    # Trace-Time Composable Helpers (static control flow only -> identical IR)
    # =========================================================================

    def _reg_inc(n):
        if _REG_INC is not None:
            _REG_INC(n)

    def _reg_dec(n):
        if _REG_DEC is not None:
            _REG_DEC(n)

    def _ps(n):
        return _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, n)

    def _cs(n):
        return _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, n)

    def _commit(pipe, prod):
        pipe.producer_commit(prod)
        prod.advance()
        return prod

    def _rel(pipe, cons):
        pipe.consumer_release(cons)
        cons.advance()
        return cons

    def _wait_rel(pipe, cons):
        pipe.consumer_wait(cons)
        return _rel(pipe, cons)

    def _wait_all(pipe, cons, n):
        for _ in range(n):
            pipe.consumer_wait(cons)
            cons.advance()
        return cons

    def _tmem_recv(pipe, cons, t2r, t2d, col, dst):
        pipe.consumer_wait(cons)
        t2r.load(t2d, col, dst)
        return _rel(pipe, cons)

    def _ts(tCt, s):
        return tCt[None, None, None, s]

    def _t2d(tCt, s):
        return tCt[None, None, None, s][(None, None), 0, 0]

    def _smem_row_ptrs(tensor, wg_idx, row_loc, wg_bytes=16384):
        sE = _U32(tensor.iterator.toint()) + _U32(wg_idx) * _U32(wg_bytes)
        sR = sE + _U32(row_loc) * _U32(128)
        return sE, sR, (sR >> _U32(7)) & _U32(7)

    def _tmem_64_slot(tmem_base, m64_0, m_tile, slot):
        lay = m64_0.make_fragment_C(_cute.append(m64_0.partition_shape_C((m_tile, 64)), 8)).layout
        return _ts(_cute.make_tensor(tmem_base, lay), slot)

    def _make_mma_pair(mn, cta_group, b_major):
        src = _tcgen05.OperandSource.SMEM
        return (
            make_mma_op_bf16(mn, cta_group, src, _MAJOR_MODE.K, b_major),
            make_mma_op_bf16(mn, cta_group, src, _MAJOR_MODE.K, b_major),
        )

    def _tma_pipe(bar_ptr, stages, tx_bytes, cl):
        cg = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread)
        return _cu_pipe.PipelineTmaUmma.create(
            barrier_storage=bar_ptr,
            num_stages=stages,
            producer_group=cg,
            consumer_group=cg,
            tx_count=tx_bytes,
            cta_layout_vmnk=cl,
        )

    def _umma_pipe(bar_ptr, stages, cons_thr, cl):
        p_cg = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread)
        c_cg = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, cons_thr)
        return _cu_pipe.PipelineUmmaAsync.create(
            barrier_storage=bar_ptr, num_stages=stages, producer_group=p_cg, consumer_group=c_cg, cta_layout_vmnk=cl
        )

    def _tma_b(op, g, s_lay, tiler, mma, cl):
        return _MAKE_TMA_B(op, g, _cute.slice_(s_lay, (None, None, None, 0)), tiler, mma, cl)

    def _smem_tma(op, kind, tensor, perm, mma, tiler, stages, cl):
        lay_fn = _sm100_helpers.make_smem_layout_a if kind == "a" else _sm100_helpers.make_smem_layout_b
        lay = lay_fn(mma, tiler, _BF16, stages)
        mk = _MAKE_TMA_A if kind == "a" else _MAKE_TMA_B
        atom, g = mk(op, permute_tensor(tensor, perm), _cute.slice_(lay, (None, None, None, 0)), tiler, mma, cl)
        return lay, atom, g

    def _make_mn64_tma(op, m_mn, m_tile, stages, cta_group, cl):
        m64_0, m64_1 = _make_mma_pair((m_tile, 64), cta_group, _MAJOR_MODE.MN)
        t64 = (m_tile, 64, 64)
        s64_l = _sm100_helpers.make_smem_layout_b(m64_0, t64, _BF16, stages)
        a64, g64 = _tma_b(op, m_mn, s64_l, t64, m64_0, cl)
        return m64_0, m64_1, s64_l, a64, g64

    # CuTe carries assignments and mutable method receivers across dynamic
    # regions. Descriptors are read-only; return every advanced ring cursor
    # separately, including when multiple descriptors use the same pipe.
    @dataclass(frozen=True)
    class _Tma:
        """Trace-time TMA tile partition. The caller owns the producer cursor."""

        thr: _cute.ThrMma
        atom: _cute.CopyAtom
        s: _cute.Tensor
        pipe: _cu_pipe.PipelineTmaUmma
        shape: tuple[int, int]

        @classmethod
        def make(cls, thr, atom, s_t, pipe, shape):
            return cls(thr, atom, _cute.group_modes(s_t, 0, 3), pipe, shape)

        def load_a(self, prod, g_h, tile_m, n, *, direct=False):
            g_part = _cute.group_modes(self.thr.partition_A(_cute.local_tile(g_h, self.shape, (tile_m, None))), 0, 3)
            tAs, tAg = _cpasync.tma_partition(self.atom, 0, _cute.make_layout(1), self.s, g_part)
            for k in range(n):
                self.pipe.producer_acquire(prod)
                dst = k if direct else prod.index
                _cute.copy(self.atom, tAg[None, k], tAs[None, dst], tma_bar_ptr=self.pipe.producer_get_barrier(prod))
                prod.advance()
            return prod

        def load_b(self, prod, g_h, tile_n, n, *, sub=None):
            g_part = _cute.group_modes(self.thr.partition_B(_cute.local_tile(g_h, self.shape, (tile_n, None))), 0, 3)
            tBs, tBg = _cpasync.tma_partition(self.atom, 0, _cute.make_layout(1), self.s, g_part)
            for k in range(n):
                self.pipe.producer_acquire(prod)
                src = k if sub is None else (sub + _I32(k))
                _cute.copy(
                    self.atom,
                    tBg[None, src],
                    tBs[None, prod.index],
                    tma_bar_ptr=self.pipe.producer_get_barrier(prod),
                )
                prod.advance()
            return prod

        def load_q(self, prod, g, dgrid, idx, q_tb, n):
            qt, _, _, sl = dgrid.coords(idx)
            return self.load_b(prod, g[None, None, sl], q_tb + qt, n)

    @dataclass(frozen=True)
    class _Mma:
        """Trace-time tcgen05 MMA runner with pre-bound zero/acc atoms & pipe_b."""

        z: _cute.TiledMma
        a: _cute.TiledMma
        b: _cute.Tensor
        pipe: _cu_pipe.PipelineTmaUmma
        n_kb: int

        @classmethod
        def make(cls, mz, ma, sB, pipe_b, n_kb):
            return cls(mz, ma, mz.make_fragment_B(sB), pipe_b, n_kb)

        def loop(self, c, acc, tCrA, n, *, a_base=0, wait=True, rel=True, zero0=True):
            for kk in range(n):
                if wait:
                    self.pipe.consumer_wait(c)
                a_s = _ts(tCrA, (a_base + _I32(kk)) if not isinstance(a_base, int) else (a_base + kk))
                b_s = _ts(self.b, c.index)
                if zero0 and (kk == 0):
                    _cute.gemm(self.z, acc, a_s[None, None, 0], b_s[None, None, 0], acc)
                    for ki in range(1, self.n_kb):
                        _cute.gemm(self.a, acc, a_s[None, None, ki], b_s[None, None, ki], acc)
                else:
                    for ki in range(self.n_kb):
                        _cute.gemm(self.a, acc, a_s[None, None, ki], b_s[None, None, ki], acc)
                if rel:
                    self.pipe.consumer_release(c)
                c.advance()
            return c

        def stage(self, cons, p_out, prod, acc, tCrA, n, *, a_base=0, wait=True, rel=True, acq=True):
            if acq:
                p_out.producer_acquire(prod)
            cons = self.loop(cons, acc, tCrA, n, a_base=a_base, wait=wait, rel=rel)
            return cons, _commit(p_out, prod)

    @dataclass(frozen=True)
    class _Tmem:
        """Trace-time TMEM Ld/St32x32b helper with pre-bound tiled copy."""

        rows: int
        cols: int
        tiled: _cute.TiledCopy
        thr: _cute.ThrCopy
        tDc: _cute.Tensor
        row_loc: _I32
        r2t_tiled: _cute.TiledCopy | None
        r2t_thr: _cute.ThrCopy | None

        @classmethod
        def make(cls, tCt, rows, cols, rep, t_wg, *, stage=0, r2t=False):
            sub = _cute.local_tile(_t2d(tCt, stage), (rows, cols), (0, 0))
            ld_op = _cute.make_copy_atom(_tcgen05.Ld32x32bOp(repeat=rep, pack=_tcgen05.Pack.NONE), _F32)
            tiled = _tcgen05.make_tmem_copy(ld_op, sub)
            thr = tiled.get_slice(t_wg)
            tDc = thr.partition_D(_cute.make_identity_tensor((rows, cols)))
            if r2t:
                r2t_tiled = _tcgen05.make_tmem_copy(_cute.make_copy_atom(_tcgen05.St32x32bOp(repeat=rep), _F32), sub)
                r2t_thr = r2t_tiled.get_slice(t_wg)
            else:
                r2t_tiled = r2t_thr = None
            return cls(rows, cols, tiled, thr, tDc, tDc[0][0], r2t_tiled, r2t_thr)

        def load(self, tCt_2d, col_idx, dst, *, fence=True):
            _cute.copy(
                self.tiled, self.thr.partition_S(_cute.local_tile(tCt_2d, (self.rows, self.cols), (0, col_idx))), dst
            )
            if fence:
                _cute.arch.fence_view_async_tmem_load()

        def rescale_64(self, tCt_2d, col_idx, buf, alpha):
            if self.r2t_tiled is None or self.r2t_thr is None:
                raise ValueError("TMEM rescaling requires an R2T copy")
            tile = _cute.local_tile(tCt_2d, (self.rows, 64), (0, col_idx))
            _cute.copy(self.tiled, self.thr.partition_S(tile), buf)
            _cute.arch.fence_view_async_tmem_load()
            for i in range(64):
                buf[i] = buf[i] * alpha
            _cute.copy(self.r2t_tiled, buf, self.r2t_thr.partition_D(tile))
            _cute.arch.fence_view_async_tmem_store()

    @dataclass(frozen=True)
    class _Epi:
        """Trace-time coalesced epilogue writer (predicated 8-row SMEM<->GMEM)."""

        sE: _U32
        sR: _U32
        sw: _U32
        bar: _U32
        g: _I64
        hb: _I64
        my: _I32
        st: _I64
        eb: int
        r_loc: _I32
        c8_u32: _U32
        c8_col: _I64
        c4_col: _I64
        cnt: _I32

        def _ga(self, g_col, r):
            return self.g + (self.hb + _I64(self.my + r) * self.st + g_col) * _I64(self.eb)

        def _sa(self, r, sE=None):
            return (self.sE if sE is None else sE) + _U32(r) * _U32(128) + (self.c8_u32 ^ (_U32(r) & _U32(7))) * _U32(16)

        def stg_rows(self, g_col, *, sE=None):
            for rb in range(8):
                r = _I32(rb * 16) + self.r_loc
                _lds128_stg128_if(r, self.cnt, self._sa(r, sE), self._ga(g_col, r))

        def red_rows(self, g_col):
            for rb in range(8):
                r = _I32(rb * 16) + self.r_loc
                _lds128_redg128_if(r, self.cnt, self._sa(r), self._ga(g_col, r))

        def zero_rows(self, g_col):
            for rb in range(8):
                r = _I32(rb * 16) + self.r_loc
                _stg128_zero_if(r, self.cnt, self._ga(g_col, r))

        def zero_dim(self, dim):
            for d_sub in range(dim // 64):
                self.zero_rows(_I64(d_sub * 64) + self.c8_col)

        def drain_bf16(self, t2r, t2d, col, buf, g_col, *, scale=None, post_bar=True):
            t2r.load(t2d, col, buf)
            _sts_bf16(self.sR, self.sw, buf, 8, scale=scale)
            _bar_sync_128(self.bar)
            self.stg_rows(g_col)
            if post_bar:
                _bar_sync_128(self.bar)

        def drain_dk_m2(self, t2r, t2d, c32_b, tmp, dh_base, c_half, sc_f, use_atomic):
            if not use_atomic:
                for k32 in range(2):
                    t2r.load(t2d, c32_b + _I32(k32), tmp)
                    _sts_bf16(self.sR, self.sw, tmp, 4, off=k32 * 4, scale=sc_f)
                _bar_sync_128(self.bar)
                self.stg_rows(_I64(dh_base) + _I64(c_half) + self.c8_col)
                _bar_sync_128(self.bar)
            else:
                for s32 in range(2):
                    t2r.load(t2d, c32_b + _I32(s32), tmp)
                    _sts_f32(self.sR, self.sw, tmp, 8, scale=sc_f)
                    _bar_sync_128(self.bar)
                    self.red_rows(_I64(dh_base + s32 * 32) + _I64(c_half) + self.c4_col)
                    _bar_sync_128(self.bar)

        def flush_m2_v1(self, accs, c_half, use_atomic):
            if not use_atomic:
                _sts_bf16(self.sR, self.sw, accs[0], 4, off=0)
                _sts_bf16(self.sR, self.sw, accs[1], 4, off=4)
                _bar_sync_128(self.bar)
                self.stg_rows(_I64(128) + _I64(c_half) + self.c8_col)
                _bar_sync_128(self.bar)
            else:
                for sp in range(2):
                    _sts_f32(self.sR, self.sw, accs[sp], 8)
                    _bar_sync_128(self.bar)
                    self.red_rows(_I64(128 + sp * 32) + _I64(c_half) + self.c4_col)
                    _bar_sync_128(self.bar)

        def flush_m2_v0(self, accs, use_atomic):
            if not use_atomic:
                for h_i in range(2):
                    _sts_bf16_tuple4(self.sR, self.sw, accs, h_i * 4)
                    _bar_sync_128(self.bar)
                    self.stg_rows(_I64(h_i * 64) + self.c8_col)
                    _bar_sync_128(self.bar)
            else:
                for sp in range(4):
                    _sts_f32_pair(self.sR, self.sw, accs, sp)
                    _bar_sync_128(self.bar)
                    self.red_rows(_I64(sp * 32) + self.c4_col)
                    _bar_sync_128(self.bar)

    @dataclass(frozen=True)
    class _DkvGrid:
        """Trace-time dK/dV iteration -> (qt, by, q_bh, q_sl) decoder."""

        gs: int
        gb: _I32
        nq: int
        bz: _I32
        nh: int
        bshd: bool

        def coords(self, idx):
            if self.gs == 1:
                q_step, by = idx, self.gb
            else:
                q_step = idx // _I32(self.gs)
                by = self.gb + (idx - q_step * _I32(self.gs))
            qt = _I32(self.nq - 1) - q_step
            q_bh = self.bz * _I32(self.nh) + by
            return qt, by, q_bh, (by if self.bshd else q_bh)

    def _make_rmem(shape, count, fill_val=None):
        out = []
        for _ in range(count):
            t = _cute.make_rmem_tensor(shape, _F32)
            if fill_val is not None:
                t.fill(fill_val)
            out.append(t)
        return tuple(out)

    def _rmem_add(acc, src, n):
        for i in range(n):
            acc[i] = acc[i] + src[i]

    def _sts_bf16(s_row, sw, reg, n_chunks, *, off=0, scale=None):
        for c8 in range(n_chunks):
            addr, b = s_row + ((_U32(off + c8) ^ sw) * _U32(16)), c8 * 8
            vals = (reg[b + i] for i in range(8)) if scale is None else (reg[b + i] * scale for i in range(8))
            _cvt8_sts128(addr, *vals)

    def _sts_bf16_tuple4(s_row, sw, accs, base):
        for e in range(2):
            b = e * 8
            for k in range(4):
                a = accs[base + k]
                _cvt8_sts128(s_row + ((_U32(k * 2 + e) ^ sw) * _U32(16)), *(a[b + i] for i in range(8)))

    def _sts_f32(s_row, sw, reg, n_chunks, *, off=0, scale=None):
        for c4 in range(n_chunks):
            addr, b = s_row + ((_U32(off + c4) ^ sw) * _U32(16)), c4 * 4
            vals = (reg[b + i] for i in range(4)) if scale is None else (reg[b + i] * scale for i in range(4))
            _st_shared_v4_f32(addr, *vals)

    def _sts_f32_pair(s_row, sw, accs, p):
        a0, a1 = accs[p * 2], accs[p * 2 + 1]
        for v4 in range(4):
            b4 = v4 * 4
            _st_shared_v4_f32(s_row + ((_U32(v4) ^ sw) * _U32(16)), *(a0[b4 + i] for i in range(4)))
            _st_shared_v4_f32(s_row + ((_U32(4 + v4) ^ sw) * _U32(16)), *(a1[b4 + i] for i in range(4)))

    def _softmax_step(row_max, m_sc, sc_l2):
        thr, zf, eight = _F32(-1.0e30), _F32(0.0), _F32(8.0)
        rm_sc = _sel_gt_f32(row_max, thr, row_max * sc_l2, _F32(-1.0e38))
        m_init = _sel_gt_f32(rm_sc, thr, _sel_gt_f32(m_sc, thr, m_sc, rm_sc), m_sc)
        diff = _sel_gt_f32(rm_sc, thr, rm_sc - m_init, zf)
        alpha = _sel_gt_f32(diff, eight, _exp2_f32(m_init - rm_sc), _F32(1.0))
        m_new = _sel_gt_f32(diff, eight, rm_sc, m_init)
        return m_new, alpha, _sel_gt_f32(m_new, thr, zf - m_new, zf), _sel_gt_s32(diff, eight, _I32(1), _I32(0))

    def _finalize_lse(m_sc, l_val):
        sl, thr = _fmax_f32(l_val, _F32(1.0e-30)), _F32(-1.0e30)
        return _sel_gt_f32(m_sc, thr, _rcp_f32(sl), _F32(0.0)), _sel_gt_f32(
            m_sc, thr, m_sc + _log2_f32(sl), _F32(-1.0e38)
        )

    def _fmax64(tDr, m0, m1, m2, m3):
        for q4 in range(16):
            qb = q4 * 4
            m0, m1 = _fmax_f32(m0, tDr[qb]), _fmax_f32(m1, tDr[qb + 1])
            m2, m3 = _fmax_f32(m2, tDr[qb + 2]), _fmax_f32(m3, tDr[qb + 3])
        return m0, m1, m2, m3

    def _fmax64_masked(tDr, c_base, seq_k, diag_lim, causal, m):
        for j in range(64):
            kj, cand = c_base + _I32(j), _fmax_f32(m, tDr[j])
            m = _sel_valid_f32(kj, seq_k, kj, diag_lim, cand, m) if causal else _sel_lt_f32(kj, seq_k, cand, m)
        return m

    def _exp2_sum64(tDr, sc_l2, neg_sh, rs0, rs1, rs2, rs3):
        for c4 in range(16):
            b = c4 * 4
            p0, p1 = _exp2_f32(_fma_f32(tDr[b], sc_l2, neg_sh)), _exp2_f32(_fma_f32(tDr[b + 1], sc_l2, neg_sh))
            p2, p3 = _exp2_f32(_fma_f32(tDr[b + 2], sc_l2, neg_sh)), _exp2_f32(_fma_f32(tDr[b + 3], sc_l2, neg_sh))
            tDr[b], tDr[b + 1], tDr[b + 2], tDr[b + 3] = p0, p1, p2, p3
            rs0, rs1, rs2, rs3 = rs0 + p0, rs1 + p1, rs2 + p2, rs3 + p3
        return rs0, rs1, rs2, rs3

    def _exp2_sum64_masked(tDr, c_base, seq_k, diag_lim, causal, sc_l2, neg_sh, rs):
        zf = _F32(0.0)
        for j in range(64):
            kj, ev = c_base + _I32(j), _exp2_f32(_fma_f32(tDr[j], sc_l2, neg_sh))
            pv = _sel_valid_f32(kj, seq_k, kj, diag_lim, ev, zf) if causal else _sel_lt_f32(kj, seq_k, ev, zf)
            tDr[j], rs = pv, rs + pv
        return rs

    def _dq_ds64(tDr_s, tDr_dp, sc_l2, neg_l, d_val):
        for i in range(64):
            tDr_s[i] = _exp2_f32(_fma_f32(tDr_s[i], sc_l2, neg_l)) * (tDr_dp[i] - d_val)

    def _dq_ds64_masked(tDr_s, tDr_dp, c_off, sk_eff, diag_lim, causal, sc_l2, neg_l, d_val):
        zf = _F32(0.0)
        for j in range(64):
            kj, ds = c_off + _I32(j), _exp2_f32(_fma_f32(tDr_s[j], sc_l2, neg_l)) * (tDr_dp[j] - d_val)
            tDr_s[j] = _sel_valid_f32(kj, sk_eff, kj, diag_lim, ds, zf) if causal else _sel_lt_f32(kj, sk_eff, ds, zf)

    def _dkv_exp2(tDr, sL, sl_off, sc_l2, r0, count):
        for k in range(count):
            tDr[r0 + k] = _exp2_f32(_fma_f32(tDr[r0 + k], sc_l2, sL[sl_off + _I32(k)]))

    def _dkv_exp2_masked(tDr, sL, q_base, sl_off, sq_eff, k_sub, causal, sc_l2, r0, count):
        zf = _F32(0.0)
        for k in range(count):
            qi, ev = q_base + sl_off + _I32(k), _exp2_f32(_fma_f32(tDr[r0 + k], sc_l2, sL[sl_off + _I32(k)]))
            tDr[r0 + k] = _sel_valid_f32(qi, sq_eff, k_sub, qi, ev, zf) if causal else _sel_lt_f32(qi, sq_eff, ev, zf)

    def _dkv_dst64(tDr_dpt, tDr_st, sD, col_off):
        for i in range(64):
            tDr_dpt[i] = tDr_st[i] * (tDr_dpt[i] - sD[col_off + _I32(i)])

    def _dkv_pack_ds32(ds_pk, tmp, sD, sP_r, sP_sw, dbase, c32b):
        for chb in range(4):
            c8b = c32b * 4 + chb
            p_ch, bb, pk, dl = sP_r + ((_U32(c8b) ^ sP_sw) * _U32(16)), chb * 8, c8b * 4, dbase + _I32(chb * 8)
            for pi in range(4):
                a, j = (p_ch if pi == 0 else p_ch + _U32(pi * 4)), pi * 2
                ds_pk[pk + pi] = _ds2_pack_f32(a, tmp[bb + j] - sD[dl + _I32(j)], tmp[bb + j + 1] - sD[dl + _I32(j + 1)])

    def _dkv_load_sl_sd(t_wg, q_base, c_half, seq_q, q_bh, mL, mDelta, sL, sD):
        col = c_half + (t_wg & _I32(63))
        qi = q_base + col
        gb, sb = (_I64(q_bh) * _I64(seq_q) + _I64(qi)) << _I64(2), _U32(col) << _U32(2)
        gL, gD, sLb, sDb = (
            _I64(mL.iterator.toint()) + gb,
            _I64(mDelta.iterator.toint()) + gb,
            _U32(sL.iterator.toint()) + sb,
            _U32(sD.iterator.toint()) + sb,
        )
        _load_sl_sd_ptx(t_wg, qi, _I32(seq_q), gL, gD, sLb, sDb, _F32(-1.0e30))

    def _grid_q_coords(cx, nq_u, nh, gqa, kvh_outer, causal):
        if kvh_outer:
            per = _I32(nq_u * gqa)
            kvh = cx // per
            rem = cx - kvh * per
            if gqa == 1:
                q_raw, by = rem, kvh
            else:
                q_raw = rem // _I32(gqa)
                by = kvh * _I32(gqa) + (rem - q_raw * _I32(gqa))
        else:
            q_raw = cx // _I32(nh)
            by = cx - q_raw * _I32(nh)
            kvh = by if gqa == 1 else (by // _I32(gqa))
        return (_I32(nq_u - 1) - q_raw) if causal else q_raw, by, kvh

    class _CuteFa4KernelBase:
        """Shared geometry, TMEM allocation, TMA offset, masking, and epilogue helpers."""

        def _init_common(self, **kw):
            self.batch, self.num_heads = int(kw["batch"]), int(kw["num_heads"])
            self.num_kv_heads = int(kw["num_kv_heads"])
            self.gqa = self.num_heads // self.num_kv_heads
            self.seq_len_q, self.seq_len_k = int(kw["seq_len_q"]), int(kw["seq_len_k"])
            self.dk, self.dv = int(kw["head_dim_qk"]), int(kw["head_dim_v"])
            self.scale_f, self.scale_log2e = float(kw["softmax_scale"]), float(kw["softmax_scale"]) * _LOG2E
            self.causal, self.causal_offset = bool(kw["causal"]), int(kw["causal_offset"])
            self.is_bshd = bool(kw["is_bshd"])
            self.pk, self.pm = ([0, 2, 1], [2, 0, 1]) if self.is_bshd else ([1, 2, 0], [2, 1, 0])
            self.cta_group, self.cluster_m, self.bk, self.tmem_alloc_cols = _tcgen05.CtaGroup.TWO, 2, 64, 512
            self.num_k_qk, self.num_k_v = self.dk // 64, self.dv // 64
            self.dk_valid_halves = (min(128, self.dk), max(0, self.dk - 128))
            self.dv_valid_halves = (min(128, self.dv), max(0, self.dv - 128))

        def _alloc_tmem(self, st, mma_ref, mn_shape, mmas_z, mmas_a):
            bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=self.num_threads)
            tmem = _cu_utils.TmemAllocator(
                st.tmem_holding_buf.ptr,
                barrier_for_retrieve=bar,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=st.tmem_dealloc_mbar.ptr,
            )
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()
            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            base = tmem.retrieve_ptr(_F32)
            for m in mmas_z:
                m.set(_tcgen05.Field.ACCUMULATE, False)
            for m in mmas_a:
                m.set(_tcgen05.Field.ACCUMULATE, True)
            lay = mma_ref.make_fragment_C(_cute.append(mma_ref.partition_shape_C(mn_shape), 4)).layout
            return tmem, base, _cute.make_tensor(base, lay)

        def _free_tmem(self, tmem, base):
            _cute.arch.cluster_arrive_relaxed()
            _cute.arch.cluster_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(base)

        def _causal_k_tiles(self, q_cbase_hi):
            if not self.causal:
                return _I32(self.num_k_tiles_total)
            k_hi = _clamp_s32(q_cbase_hi + _I32(self.bm_tile + self.causal_offset), _I32(0), _I32(self.seq_len_k))
            return (k_hi + _I32(self.bn_tile - 1)) // _I32(self.bn_tile)

        def _q_tma_offsets(self, bz, qt, qt1, by, kvh, q_bh, kv_bh):
            if self.is_bshd and self.batch > 1:
                qb = bz * _I32(self.seq_len_q // self.bm_tile)
                kb, sb = bz * _I32(self.seq_len_k // self.bn_tile), bz * _I32(self.seq_len_k // 64)
                return qb + qt, qb + qt1, kb, sb, by, kvh
            sl_q, sl_kv = (by, kvh) if self.is_bshd else (q_bh, kv_bh)
            return qt, qt1, _I32(0), _I32(0), sl_q, sl_kv

        def _needs_mask_q(self, my_qb, k_base, *, check_q=False):
            m = _sel_lt_s32(_I32(self.seq_len_k), k_base + _I32(self.bn_tile), _I32(1), _I32(0))
            if check_q:
                m = m | _sel_lt_s32(_I32(self.seq_len_q), my_qb + _I32(self.bm_cta), _I32(1), _I32(0))
            if self.causal:
                m = m | _sel_lt_s32(my_qb + _I32(self.causal_offset + 1), k_base + _I32(self.bn_tile), _I32(1), _I32(0))
            return m

        def _needs_mask_k(self, my_kb, q_base):
            m = _sel_lt_s32(_I32(self.seq_len_k), my_kb + _I32(self.bn_cta), _I32(1), _I32(0))
            m = m | _sel_lt_s32(_I32(self.seq_len_q), q_base + _I32(self.bm_tile), _I32(1), _I32(0))
            if self.causal:
                m = m | _sel_lt_s32(q_base + _I32(self.causal_offset + 1), my_kb + _I32(self.bn_cta), _I32(1), _I32(0))
            return m

        def _epi(
            self, sE, sR, sw, bar, m_out, bz, head, bh, my_base, t_wg, seq_len, n_heads, cta_rows, dim, eb=2, off=0
        ):
            if self.is_bshd:
                hb = (_I64(bz) * _I64(seq_len) * _I64(n_heads) + _I64(head)) * _I64(dim)
                rst = _I64(n_heads) * _I64(dim)
            else:
                hb, rst = _I64(bh) * _I64(seq_len) * _I64(dim), _I64(dim)
            g = _I64(m_out.iterator.toint()) + (_I64(off) if off else _I64(0))
            r_loc, c8 = t_wg >> _I32(3), t_wg & _I32(7)
            cnt = _clamp_s32(_I32(seq_len) - my_base, _I32(0), _I32(cta_rows))
            return _Epi(sE, sR, sw, bar, g, hb, my_base, rst, eb, r_loc, _U32(c8), _I64(c8 * 8), _I64(c8 * 4), cnt)

        def _epi_q(self, sE, sR, sw, bar, m_out, bz, by, q_bh, my_q, t_wg, dim):
            return self._epi(
                sE, sR, sw, bar, m_out, bz, by, q_bh, my_q, t_wg, self.seq_len_q, self.num_heads, self.bm_cta, dim
            )

        def _epi_kv(self, sE, sR, sw, bar, m_out, bz, kvh, kv_bh, my_k, t_wg, *, is_v=False, eb=2):
            off = self.v_atomic_off if is_v else 0
            return self._epi(
                sE,
                sR,
                sw,
                bar,
                m_out,
                bz,
                kvh,
                kv_bh,
                my_k,
                t_wg,
                self.seq_len_k,
                self.num_kv_heads,
                self.bn_cta,
                self.dv if is_v else self.dk,
                eb,
                off,
            )

        def _init_q_grid(self, q_units, thr_q):
            self.q_units = q_units
            self.use_kvh_outer = self.num_kv_heads >= 2 and (
                (q_units >= thr_q) if self.gqa == 1 else (q_units * self.gqa >= 64)
            )
            self.num_k_tiles_total = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.q_slice_tx_bytes, self.b_slice_tx_bytes = self.bm_tile * 128, self.bn_tile * 128

    # =========================================================================
    # 1. Blackwell SM100 2-CTA tcgen05 FlashAttention-4 Forward Kernel
    # =========================================================================

    class CuteFa4FwdKernel(_CuteFa4KernelBase):
        """2-CTA ``cta_group=2`` Blackwell SM100 FA4 forward kernel (1Q split-col & 2Q ping-pong)."""

        def __init__(self, *, use_2q_pingpong=None, **kw):
            self._init_common(**kw)
            self.bm_tile, self.bm_cta, self.bn_tile = 256, 128, 128
            self.num_v_halves, self.n_ep_h0 = (2 if self.dv > 128 else 1), (2 if self.dv_valid_halves[0] > 64 else 1)
            auto_2q = (self.dk == 192) and (self.dv <= 128) and (self.seq_len_q >= 512)
            req_2q = auto_2q if use_2q_pingpong is None else bool(use_2q_pingpong)
            self.use_2q_pingpong = req_2q and (self.dv <= 128) and (self.seq_len_q >= 512)
            self.q_slices_total = self.num_k_qk * (2 if self.use_2q_pingpong else 1)
            self.num_threads, self.tma_warp_id, self.mma_warp_id = 384, 8, 9
            avail = 224 - 16 * self.q_slices_total - 64
            if self.use_2q_pingpong:
                ks = min(6, max(4, avail // 16))
                vs = min(6, max(4, (avail - ks * 8) // 8))
            else:
                ks = min(8, max(4, (avail // 2 + 7) // 8))
                vs = min(8, max(4, (avail - ks * 8) // 8))
            self.num_k_bufs, self.num_v_bufs, self.num_p_stages = ks, vs, 2
            self.num_q_tiles = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self.num_q_pairs = (self.num_q_tiles + 1) // 2
            self._init_q_grid(
                self.num_q_pairs if self.use_2q_pingpong else self.num_q_tiles, 8 if self.use_2q_pingpong else 16
            )
            self.reg_wg_soft, self.reg_wg_tma = (224, 56) if self.use_2q_pingpong else (192, 64)
            q_mc, k_mc, v_mc = self.q_slices_total * 2, ks * 2, vs * 2

            @_cute.struct
            class _Fa4FwdSharedStorage:
                q_mbar: _cute.struct.MemRange[_cutlass.Int64, q_mc]
                k_mbar: _cute.struct.MemRange[_cutlass.Int64, k_mc]
                v_mbar: _cute.struct.MemRange[_cutlass.Int64, v_mc]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                pv_mbar: _cute.struct.MemRange[_cutlass.Int64, 4]
                s0_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                s1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pv0_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pv1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                p_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                s_rm: _cute.struct.MemRange[_cutlass.Float32, 260]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4FwdSharedStorage

        @_cute.kernel
        def kernel(
            self,
            mma_qk0: _cute.TiledMma,
            mma_qk1: _cute.TiledMma,
            mma_pv0: _cute.TiledMma,
            mma_pv1: _cute.TiledMma,
            tma_q: _cute.CopyAtom,
            gQ_tma: _cute.Tensor,
            tma_k: _cute.CopyAtom,
            gK_tma: _cute.Tensor,
            tma_v: _cute.CopyAtom,
            gV_tma: _cute.Tensor,
            mO: _cute.Tensor,
            mL: _cute.Tensor,
            sQ_lay: _cute.ComposedLayout,
            sK_lay: _cute.ComposedLayout,
            sV_lay: _cute.ComposedLayout,
            sP_lay: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader = cta_rank == _I32(0)
            q_unit, by, kvh = _grid_q_coords(
                bidx >> _I32(1), self.q_units, self.num_heads, self.gqa, self.use_kvh_outer, self.causal
            )
            has_q1 = _I32(0)
            if _cutlass.const_expr(self.use_2q_pingpong):
                q_tile = q_unit << _I32(1)
                q_tile1 = q_tile
                if q_tile + _I32(1) < _I32(self.num_q_tiles):
                    has_q1, q_tile1 = _I32(1), q_tile + _I32(1)
            else:
                q_tile = q_tile1 = q_unit
            my_q_base = q_tile * _I32(self.bm_tile) + cta_rank * _I32(self.bm_cta)
            q_cbase1 = q_tile1 * _I32(self.bm_tile)
            my_q_base1 = q_cbase1 + cta_rank * _I32(self.bm_cta)
            num_k_tiles = self._causal_k_tiles(q_cbase1)
            q_bh, kv_bh = bz * _I32(self.num_heads) + by, bz * _I32(self.num_kv_heads) + kvh
            q_tma, q1_tma, k_tb, v_sb, q_sl, kv_sl = self._q_tma_offsets(bz, q_tile, q_tile1, by, kvh, q_bh, kv_bh)

            smem = _cu_utils.SmemAllocator()
            sQ, sK = alloc_smem_tensor(smem, _BF16, sQ_lay), alloc_smem_tensor(smem, _BF16, sK_lay)
            sV, sP = alloc_smem_tensor(smem, _BF16, sV_lay), alloc_smem_tensor(smem, _BF16, sP_lay)
            st = smem.allocate(self.shared_storage)
            cl = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_q = _tma_pipe(st.q_mbar.data_ptr(), self.q_slices_total, self.q_slice_tx_bytes, cl)
            pipe_k = _tma_pipe(st.k_mbar.data_ptr(), self.num_k_bufs, self.b_slice_tx_bytes, cl)
            pipe_v = _tma_pipe(st.v_mbar.data_ptr(), self.num_v_bufs, self.b_slice_tx_bytes, cl)
            if _cutlass.const_expr(self.use_2q_pingpong):
                pipe_s0 = _umma_pipe(st.s0_mbar.data_ptr(), 1, 256, cl)
                pipe_s1 = _umma_pipe(st.s1_mbar.data_ptr(), 1, 256, cl)
                pipe_pv0 = _umma_pipe(st.pv0_mbar.data_ptr(), 1, 256, cl)
                pipe_pv1 = _umma_pipe(st.pv1_mbar.data_ptr(), 1, 256, cl)
            else:
                pipe_s = _umma_pipe(st.s_mbar.data_ptr(), 2, 512, cl)
                pipe_pv = _umma_pipe(st.pv_mbar.data_ptr(), 2, 512, cl)
            bar_soft = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=256)
            p_full_u32, s_rm_u32 = _U32(st.p_full_mbar.data_ptr().toint()), _U32(st.s_rm.data_ptr().toint())
            s_flag_u32 = s_rm_u32 + _U32(256 * 4)
            if tidx == _I32(0):
                if is_leader:
                    for s_i in _cutlass.range_constexpr(2):
                        _mbar_init_cnt(p_full_u32 + _U32(s_i * 8), _U32(2))
                for f_i in _cutlass.range_constexpr(4):
                    _st_shared_f32(s_flag_u32 + _U32(f_i * 4), _F32(0.0))
                _fence_mbar_init_cluster()
            tmem, tmem_base, tCt = self._alloc_tmem(
                st, mma_qk0, (self.bm_tile, self.bn_tile), (mma_qk0, mma_pv0), (mma_qk1, mma_pv1)
            )

            if warp_idx >= _I32(8):
                _reg_dec(self.reg_wg_tma)
                if warp_idx == _I32(self.tma_warp_id):
                    if num_k_tiles > _I32(0):
                        t_qk, t_pv = mma_qk0.get_slice(cta_rank), mma_pv0.get_slice(cta_rank)
                        q_p, k_p, v_p = _ps(self.q_slices_total), _ps(self.num_k_bufs), _ps(self.num_v_bufs)
                        ld_q = _Tma.make(t_qk, tma_q, sQ, pipe_q, (self.bm_tile, self.bk))
                        ld_k = _Tma.make(t_qk, tma_k, sK, pipe_k, (self.bn_tile, self.bk))
                        ld_v = _Tma.make(t_pv, tma_v, sV, pipe_v, (self.bn_tile, self.bk))
                        gQ_h, gK_h, gV_h = gQ_tma[None, None, q_sl], gK_tma[None, None, kv_sl], gV_tma[None, None, kv_sl]
                        q_p = ld_q.load_a(q_p, gQ_h, q_tma, self.num_k_qk)
                        if _cutlass.const_expr(self.use_2q_pingpong):
                            q_p = ld_q.load_a(q_p, gQ_h, q1_tma, self.num_k_qk)
                        for kt_i in _cutlass.range(0, num_k_tiles):
                            k_p = ld_k.load_b(k_p, gK_h, k_tb + kt_i, self.num_k_qk)
                            v_sub0 = v_sb + (kt_i << _I32(1))
                            for vh in _cutlass.range_constexpr(self.num_v_halves):
                                v_p = ld_v.load_b(v_p, gV_h, vh, 2, sub=v_sub0)

                elif warp_idx == _I32(self.mma_warp_id):
                    if is_leader & (num_k_tiles > _I32(0)):
                        q_cons = _cs(self.q_slices_total)
                        tCrQ, tCrP = mma_qk0.make_fragment_A(sQ), mma_pv0.make_fragment_A(sP)
                        n_kb = _cute.size(tCrQ, mode=[2])
                        k_c, v_c = _cs(self.num_k_bufs), _cs(self.num_v_bufs)
                        m_qk = _Mma.make(mma_qk0, mma_qk1, sK, pipe_k, n_kb)
                        m_pv = _Mma.make(mma_pv0, mma_pv1, sV, pipe_v, n_kb)
                        if _cutlass.const_expr(self.use_2q_pingpong):
                            k_c1, v_c1 = _cs(self.num_k_bufs), _cs(self.num_v_bufs)
                            s0_p, s1_p, pv0_p, pv1_p = _ps(1), _ps(1), _ps(1), _ps(1)
                            tS0, tS1, tO0, tO1 = _ts(tCt, 0), _ts(tCt, 1), _ts(tCt, 2), _ts(tCt, 3)
                            nk = self.num_k_qk
                            q_cons = _wait_all(pipe_q, q_cons, nk)
                            k_c, s0_p = m_qk.stage(k_c, pipe_s0, s0_p, tS0, tCrQ, nk, rel=False)
                            q_cons = _wait_all(pipe_q, q_cons, nk)
                            k_c1, s1_p = m_qk.stage(k_c1, pipe_s1, s1_p, tS1, tCrQ, nk, a_base=nk, wait=False)
                            for kt in _cutlass.range(0, num_k_tiles):
                                ph = _U32(kt & _I32(1))
                                if kt + _I32(1) < num_k_tiles:
                                    k_c, s0_p = m_qk.stage(k_c, pipe_s0, s0_p, tS0, tCrQ, nk, rel=False)
                                _mw_fwd_p0full(p_full_u32, ph)
                                pipe_pv0.producer_acquire(pv0_p)
                                if kt == _I32(0):
                                    v_c = m_pv.loop(v_c, tO0, tCrP, 2, rel=False, zero0=True)
                                else:
                                    v_c = m_pv.loop(v_c, tO0, tCrP, 2, rel=False, zero0=False)
                                pv0_p = _commit(pipe_pv0, pv0_p)
                                if kt + _I32(1) < num_k_tiles:
                                    k_c1, s1_p = m_qk.stage(k_c1, pipe_s1, s1_p, tS1, tCrQ, nk, a_base=nk, wait=False)
                                _mw_fwd_p1full(p_full_u32 + _U32(8), ph)
                                pipe_pv1.producer_acquire(pv1_p)
                                if kt == _I32(0):
                                    v_c1 = m_pv.loop(v_c1, tO1, tCrP, 2, a_base=2, wait=False, zero0=True)
                                else:
                                    v_c1 = m_pv.loop(v_c1, tO1, tCrP, 2, a_base=2, wait=False, zero0=False)
                                pv1_p = _commit(pipe_pv1, pv1_p)
                        else:
                            s_p, pv_p = _ps(2), _ps(2)
                            q_cons = _wait_all(pipe_q, q_cons, self.num_k_qk)
                            k_c, s_p = m_qk.stage(k_c, pipe_s, s_p, _ts(tCt, s_p.index), tCrQ, self.num_k_qk)
                            for kt in _cutlass.range(0, num_k_tiles):
                                if kt + _I32(1) < num_k_tiles:
                                    k_c, s_p = m_qk.stage(k_c, pipe_s, s_p, _ts(tCt, s_p.index), tCrQ, self.num_k_qk)
                                p_sl = kt & _I32(1)
                                _mw_fwd_pfull(p_full_u32 + _U32(p_sl * 8), _U32((kt >> _I32(1)) & _I32(1)))
                                pipe_pv.producer_acquire(pv_p)
                                p_off = p_sl << _I32(1)
                                for vh in _cutlass.range_constexpr(self.num_v_halves):
                                    if kt == _I32(0):
                                        v_c = m_pv.loop(v_c, _ts(tCt, 2 + vh), tCrP, 2, a_base=p_off, zero0=True)
                                    else:
                                        v_c = m_pv.loop(v_c, _ts(tCt, 2 + vh), tCrP, 2, a_base=p_off, zero0=False)
                                pv_p = _commit(pipe_pv, pv_p)

            elif _cutlass.const_expr(self.use_2q_pingpong):
                _reg_inc(self.reg_wg_soft)
                wg = warp_idx >> _I32(2)
                t_wg, my_bar, s_c, pv_c = tidx - (wg << _I32(7)), _U32(3) + _U32(wg), _cs(1), _cs(1)
                t2r = _Tmem.make(tCt, self.bm_cta, 64, _tcgen05.Repetition.x32, t_wg, r2t=True)
                r0, r1 = _make_rmem(t2r.tDc.shape, 2)
                sP_wg, sP_r0, sP_sw = _smem_row_ptrs(sP, wg, t2r.row_loc, 32768)
                sP_r1 = sP_r0 + _U32(16384)
                my_qb = _sel_lt_s32(wg, _I32(1), my_q_base, my_q_base1)
                has_q = _sel_lt_s32(wg, _I32(1), _I32(1), has_q1)
                my_row = my_qb + t2r.row_loc
                m_sc, l_acc, sc_l2, neg_inf = _F32(-1.0e38), _F32(0.0), _F32(self.scale_log2e), _F32(-1.0e38)
                seq_k, diag_lim = _I32(self.seq_len_k), my_row + _I32(self.causal_offset)
                flag_wg, pf_addr = s_flag_u32 + _U32(wg) * _U32(8), p_full_u32 + _U32(wg) * _U32(8)

                for kt in _cutlass.range(0, num_k_tiles):
                    k_base = kt * _I32(self.bn_tile)
                    if wg == _I32(0):
                        pipe_s0.consumer_wait(s_c)
                        t2r.load(_t2d(tCt, 0), 0, r0, fence=False)
                        t2r.load(_t2d(tCt, 0), 1, r1)
                        s_c = _rel(pipe_s0, s_c)
                    else:
                        pipe_s1.consumer_wait(s_c)
                        t2r.load(_t2d(tCt, 1), 0, r0, fence=False)
                        t2r.load(_t2d(tCt, 1), 1, r1)
                        s_c = _rel(pipe_s1, s_c)
                    mask = self._needs_mask_q(my_qb, k_base)
                    m0 = m1 = m2 = m3 = neg_inf
                    if mask == _I32(0):
                        m0, m1, m2, m3 = _fmax64(r0, m0, m1, m2, m3)
                        m0, m1, m2, m3 = _fmax64(r1, m0, m1, m2, m3)
                    else:
                        m0 = _fmax64_masked(r0, k_base, seq_k, diag_lim, self.causal, m0)
                        m1 = _fmax64_masked(r1, k_base + _I32(64), seq_k, diag_lim, self.causal, m1)
                    m_sc, alpha, neg_sh, my_rs = _softmax_step(
                        _fmax_f32(_fmax_f32(m0, m1), _fmax_f32(m2, m3)), m_sc, sc_l2
                    )
                    f_cur = flag_wg + _U32((kt & _I32(1)) * _I32(4))
                    f_nxt = flag_wg + _U32(((kt + _I32(1)) & _I32(1)) * _I32(4))
                    if my_rs == _I32(1):
                        _st_shared_f32(f_cur, _F32(1.0))
                    if t_wg == _I32(0):
                        _st_shared_f32(f_nxt, _F32(0.0))
                    rs0 = rs1 = rs2 = rs3 = _F32(0.0)
                    if mask == _I32(0):
                        rs0, rs1, rs2, rs3 = _exp2_sum64(r0, sc_l2, neg_sh, rs0, rs1, rs2, rs3)
                    else:
                        rs0 = _exp2_sum64_masked(r0, k_base, seq_k, diag_lim, self.causal, sc_l2, neg_sh, rs0)
                    if kt >= _I32(1):
                        if wg == _I32(0):
                            pv_c = _wait_rel(pipe_pv0, pv_c)
                        else:
                            pv_c = _wait_rel(pipe_pv1, pv_c)
                    _sts_bf16(sP_r0, sP_sw, r0, 8)
                    if mask == _I32(0):
                        rs0, rs1, rs2, rs3 = _exp2_sum64(r1, sc_l2, neg_sh, rs0, rs1, rs2, rs3)
                    else:
                        rs1 = _exp2_sum64_masked(r1, k_base + _I32(64), seq_k, diag_lim, self.causal, sc_l2, neg_sh, rs1)
                    _sts_bf16(sP_r1, sP_sw, r1, 8)
                    l_acc = l_acc * alpha + ((rs0 + rs1) + (rs2 + rs3))
                    _cute.arch.fence_view_async_shared()
                    _bar_sync_128(my_bar)
                    if _ld_shared_f32(f_cur) > _F32(0.5):
                        if wg == _I32(0):
                            for ch in _cutlass.range_constexpr(self.n_ep_h0):
                                t2r.rescale_64(_t2d(tCt, 2), ch, r0, alpha)
                        else:
                            for ch in _cutlass.range_constexpr(self.n_ep_h0):
                                t2r.rescale_64(_t2d(tCt, 3), ch, r0, alpha)
                        _bar_sync_128(my_bar)
                    if t_wg == _I32(0):
                        _mbar_arrive_leader(pf_addr, cta_rank)

                if num_k_tiles > _I32(0):
                    if wg == _I32(0):
                        pv_c = _wait_rel(pipe_pv0, pv_c)
                    else:
                        pv_c = _wait_rel(pipe_pv1, pv_c)
                inv_l, lse = _finalize_lse(m_sc, l_acc)
                if has_q == _I32(1):
                    if my_row < _I32(self.seq_len_q):
                        mL[q_bh, my_row] = lse
                    epi = self._epi_q(sP_wg, sP_r0, sP_sw, my_bar, mO, bz, by, q_bh, my_qb, t_wg, self.dv)
                    if num_k_tiles == _I32(0):
                        epi.zero_dim(self.dv)
                    else:
                        for ec in _cutlass.range_constexpr(self.n_ep_h0):
                            if wg == _I32(0):
                                t2r.load(_t2d(tCt, 2), ec, r0)
                            else:
                                t2r.load(_t2d(tCt, 3), ec, r0)
                            _sts_bf16(sP_r0 + _U32(ec * 16384), sP_sw, r0, 8, scale=inv_l)
                        _bar_sync_128(my_bar)
                        for ec in _cutlass.range_constexpr(self.n_ep_h0):
                            epi.stg_rows(_I64(ec * 64) + epi.c8_col, sE=sP_wg + _U32(ec * 16384))

            else:
                _reg_inc(self.reg_wg_soft)
                hid = warp_idx >> _I32(2)
                t_wg, my_bar, s_c, pv_c, pv_done = tidx - (hid << _I32(7)), _U32(3) + _U32(hid), _cs(2), _cs(2), _I32(0)
                t2r = _Tmem.make(tCt, self.bm_cta, 64, _tcgen05.Repetition.x32, t_wg, r2t=True)
                tDr = _cute.make_rmem_tensor(t2r.tDc.shape, _F32)
                sE_h, sP_r, sP_sw = _smem_row_ptrs(sP, hid, t2r.row_loc)
                my_row = my_q_base + t2r.row_loc
                m_sc, l_half, sc_l2, neg_inf = _F32(-1.0e38), _F32(0.0), _F32(self.scale_log2e), _F32(-1.0e38)
                seq_k, diag_lim, c_half = _I32(self.seq_len_k), my_row + _I32(self.causal_offset), hid * _I32(64)
                rm_my = s_rm_u32 + _U32((hid * _I32(128) + t2r.row_loc) * _I32(4))
                rm_oth = s_rm_u32 + _U32(((_I32(1) - hid) * _I32(128) + t2r.row_loc) * _I32(4))

                for kt in _cutlass.range(0, num_k_tiles):
                    k_base = kt * _I32(self.bn_tile)
                    s_c = _tmem_recv(pipe_s, s_c, t2r, _t2d(tCt, s_c.index), hid, tDr)
                    mask = self._needs_mask_q(my_q_base, k_base)
                    m0 = m1 = m2 = m3 = neg_inf
                    if mask == _I32(0):
                        m0, m1, m2, m3 = _fmax64(tDr, m0, m1, m2, m3)
                    else:
                        m0 = _fmax64_masked(tDr, k_base + c_half, seq_k, diag_lim, self.causal, m0)
                    rm_h = _fmax_f32(_fmax_f32(m0, m1), _fmax_f32(m2, m3))
                    f_addr = s_flag_u32 + _U32((kt & _I32(1)) * _I32(4))
                    _st_shared_f32(rm_my, rm_h)
                    if tidx == _I32(0):
                        _st_shared_f32(f_addr, _F32(0.0))
                    bar_soft.arrive_and_wait()
                    m_sc, alpha, neg_sh, my_rs = _softmax_step(_fmax_f32(rm_h, _ld_shared_f32(rm_oth)), m_sc, sc_l2)
                    if my_rs == _I32(1):
                        _st_shared_f32(f_addr, _F32(1.0))
                    p_sl = kt & _I32(1)
                    rs0 = rs1 = rs2 = rs3 = _F32(0.0)
                    if mask == _I32(0):
                        rs0, rs1, rs2, rs3 = _exp2_sum64(tDr, sc_l2, neg_sh, rs0, rs1, rs2, rs3)
                    else:
                        rs0 = _exp2_sum64_masked(tDr, k_base + c_half, seq_k, diag_lim, self.causal, sc_l2, neg_sh, rs0)
                    if (kt >= _I32(2)) & (pv_done < kt - _I32(1)):
                        pv_c = _wait_rel(pipe_pv, pv_c)
                        pv_done = pv_done + _I32(1)
                    _sts_bf16(sP_r + _U32(p_sl) * _U32(32768), sP_sw, tDr, 8)
                    l_half = l_half * alpha + ((rs0 + rs1) + (rs2 + rs3))
                    _cute.arch.fence_view_async_shared()
                    bar_soft.arrive_and_wait()
                    if _ld_shared_f32(f_addr) > _F32(0.5):
                        if pv_done < kt:
                            pv_c = _wait_rel(pipe_pv, pv_c)
                            pv_done = pv_done + _I32(1)
                        for vh_rs in _cutlass.range_constexpr(self.num_v_halves):
                            if (hid == _I32(0)) | _cutlass.const_expr(self.dv_valid_halves[vh_rs] > 64):
                                t2r.rescale_64(_t2d(tCt, 2 + vh_rs), hid, tDr, alpha)
                        bar_soft.arrive_and_wait()
                    if tidx == _I32(0):
                        _mbar_arrive_leader(p_full_u32 + _U32(p_sl * 8), cta_rank)

                _st_shared_f32(rm_my, l_half)
                bar_soft.arrive_and_wait()
                inv_l, lse = _finalize_lse(m_sc, l_half + _ld_shared_f32(rm_oth))
                if (hid == _I32(0)) & (my_row < _I32(self.seq_len_q)):
                    mL[q_bh, my_row] = lse
                for _ in _cutlass.range_constexpr(2):
                    if pv_done < num_k_tiles:
                        pv_c = _wait_rel(pipe_pv, pv_c)
                        pv_done = pv_done + _I32(1)
                epi = self._epi_q(sE_h, sP_r, sP_sw, my_bar, mO, bz, by, q_bh, my_q_base, t_wg, self.dv)
                if num_k_tiles == _I32(0):
                    if hid == _I32(0):
                        epi.zero_dim(self.dv)
                else:
                    for vh_e in _cutlass.range_constexpr(self.num_v_halves):
                        if (hid == _I32(0)) | _cutlass.const_expr(self.dv_valid_halves[vh_e] > 64):
                            g_c = _I64(vh_e * 128) + _I64(c_half) + epi.c8_col
                            epi.drain_bf16(
                                t2r,
                                _t2d(tCt, 2 + vh_e),
                                hid,
                                tDr,
                                g_c,
                                scale=inv_l,
                                post_bar=(vh_e == 0 and self.num_v_halves == 2),
                            )

            self._free_tmem(tmem, tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mO: _cute.Tensor,
            mL: _cute.Tensor,
        ):
            qk0, qk1 = _make_mma_pair((self.bm_tile, self.bn_tile), self.cta_group, _MAJOR_MODE.K)
            pv0, pv1 = _make_mma_pair((self.bm_tile, self.bn_tile), self.cta_group, _MAJOR_MODE.MN)
            tiler, cl = (self.bm_tile, self.bn_tile, self.bk), _cute.make_layout((self.cluster_m, 1, 1, 1)).shape
            op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            sQ_l, aq, gq = _smem_tma(op, "a", mQ, self.pk, qk0, tiler, self.q_slices_total, cl)
            sK_l, ak, gk = _smem_tma(op, "b", mK, self.pk, qk0, tiler, self.num_k_bufs, cl)
            sV_l, av, gv = _smem_tma(op, "b", mV, self.pm, pv0, tiler, self.num_v_bufs, cl)
            sP_l = _sm100_helpers.make_smem_layout_a(pv0, tiler, _BF16, self.num_p_stages * 2)
            self.kernel(qk0, qk1, pv0, pv1, aq, gq, ak, gk, av, gv, mO, mL, sQ_l, sK_l, sV_l, sP_l).launch(
                grid=(self.q_units * self.num_heads * 2, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    # =========================================================================
    # 2. Blackwell SM100 2-CTA tcgen05 Zero-Atomic Backward dQ Kernel
    # =========================================================================

    class CuteFa4BwdDQKernel(_CuteFa4KernelBase):
        """Zero-atomic 2-CTA ``cta_group=2`` Blackwell SM100 FA4 ``dQ`` backward kernel."""

        def __init__(self, **kw):
            self._init_common(**kw)
            self.bm_tile, self.bm_cta, self.bn_tile = 256, 128, 128
            self.num_dk_halves = 2 if self.dk > 128 else 1
            self.num_threads, self.tma_warp_id, self.mma_warp_id = 384, 8, 9
            self.use_mn64 = self.dk_valid_halves[1] == 64
            self.num_ds_stages = 1 if (self.dk + self.dv) >= 512 else 2
            self.num_kv_k_bufs = 6 if self.use_mn64 else (4 if (self.dk + self.dv) >= 512 else 6)
            self.num_k_mn_bufs, self.num_k_mn64_bufs = (3, 2) if self.use_mn64 else (4, 1)
            self.num_q_tiles = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self._init_q_grid(self.num_q_tiles, 16)
            self.b64_slice_tx_bytes, self.reg_wg_ds, self.reg_wg_tma = 64 * 128, 216, 72
            qdo_mc = (self.num_k_qk + self.num_k_v) * 2
            kvk_mc, kmn_mc, kmn64_mc = self.num_kv_k_bufs * 2, self.num_k_mn_bufs * 2, self.num_k_mn64_bufs * 2
            ds_st, ds_done_mc = self.num_ds_stages, self.num_ds_stages * 2

            @_cute.struct
            class _Fa4BwdDQSharedStorage:
                qdo_mbar: _cute.struct.MemRange[_cutlass.Int64, qdo_mc]
                kvk_mbar: _cute.struct.MemRange[_cutlass.Int64, kvk_mc]
                kmn_mbar: _cute.struct.MemRange[_cutlass.Int64, kmn_mc]
                kmn64_mbar: _cute.struct.MemRange[_cutlass.Int64, kmn64_mc]
                s_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dp_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dq_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ds_done_mbar: _cute.struct.MemRange[_cutlass.Int64, ds_done_mc]
                ds_full_mbar: _cute.struct.MemRange[_cutlass.Int64, ds_st]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4BwdDQSharedStorage

        @_cute.kernel
        def kernel(
            self,
            mk0: _cute.TiledMma,
            mk1: _cute.TiledMma,
            mmn0: _cute.TiledMma,
            mmn1: _cute.TiledMma,
            m64_0: _cute.TiledMma,
            m64_1: _cute.TiledMma,
            aq: _cute.CopyAtom,
            gq: _cute.Tensor,
            ado: _cute.CopyAtom,
            gdo: _cute.Tensor,
            akk: _cute.CopyAtom,
            gkk: _cute.Tensor,
            avk: _cute.CopyAtom,
            gvk: _cute.Tensor,
            akm: _cute.CopyAtom,
            gkm: _cute.Tensor,
            ak64: _cute.CopyAtom,
            gk64: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdQ: _cute.Tensor,
            sQ_l: _cute.ComposedLayout,
            sdO_l: _cute.ComposedLayout,
            sKVk_l: _cute.ComposedLayout,
            sKmn_l: _cute.ComposedLayout,
            sK64_l: _cute.ComposedLayout,
            sdS_l: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader = cta_rank == _I32(0)
            q_tile, by, kvh = _grid_q_coords(
                bidx >> _I32(1), self.num_q_tiles, self.num_heads, self.gqa, self.use_kvh_outer, self.causal
            )
            q_cbase = q_tile * _I32(self.bm_tile)
            my_q_base = q_cbase + cta_rank * _I32(self.bm_cta)
            num_k_tiles = self._causal_k_tiles(q_cbase)
            q_bh, kv_bh = bz * _I32(self.num_heads) + by, bz * _I32(self.num_kv_heads) + kvh
            q_tma, _, k_tb, k_sb, q_sl, kv_sl = self._q_tma_offsets(bz, q_tile, q_tile, by, kvh, q_bh, kv_bh)

            smem = _cu_utils.SmemAllocator()
            sQ, sdO = alloc_smem_tensor(smem, _BF16, sQ_l), alloc_smem_tensor(smem, _BF16, sdO_l)
            sKVk, sKmn = alloc_smem_tensor(smem, _BF16, sKVk_l), alloc_smem_tensor(smem, _BF16, sKmn_l)
            if _cutlass.const_expr(self.use_mn64):
                sK64 = alloc_smem_tensor(smem, _BF16, sK64_l)
            else:
                sK64 = sKmn
            sdS = alloc_smem_tensor(smem, _BF16, sdS_l)
            st = smem.allocate(self.shared_storage)
            cl = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_qdo = _tma_pipe(st.qdo_mbar.data_ptr(), self.num_k_qk + self.num_k_v, self.q_slice_tx_bytes, cl)
            pipe_kvk = _tma_pipe(st.kvk_mbar.data_ptr(), self.num_kv_k_bufs, self.b_slice_tx_bytes, cl)
            pipe_kmn = _tma_pipe(st.kmn_mbar.data_ptr(), self.num_k_mn_bufs, self.b_slice_tx_bytes, cl)
            if _cutlass.const_expr(self.use_mn64):
                pipe_k64 = _tma_pipe(st.kmn64_mbar.data_ptr(), self.num_k_mn64_bufs, self.b64_slice_tx_bytes, cl)
            pipe_s = _umma_pipe(st.s_mbar.data_ptr(), 1, 512, cl)
            pipe_dp = _umma_pipe(st.dp_mbar.data_ptr(), 1, 512, cl)
            pipe_dq = _umma_pipe(st.dq_mbar.data_ptr(), 1, 512, cl)
            pipe_ds_done = _umma_pipe(st.ds_done_mbar.data_ptr(), self.num_ds_stages, 512, cl)
            ds_full_u32 = _U32(st.ds_full_mbar.data_ptr().toint())
            if tidx == _I32(0):
                if is_leader:
                    for s_i in _cutlass.range_constexpr(self.num_ds_stages):
                        _mbar_init_cnt(ds_full_u32 + _U32(s_i * 8), _U32(4))
                _fence_mbar_init_cluster()
            tmem, tmem_base, tCt = self._alloc_tmem(st, mk0, (self.bm_tile, self.bn_tile), (mk0, mmn0), (mk1, mmn1))
            if _cutlass.const_expr(self.use_mn64):
                m64_0.set(_tcgen05.Field.ACCUMULATE, False)
                m64_1.set(_tcgen05.Field.ACCUMULATE, True)

            if warp_idx >= _I32(8):
                _reg_dec(self.reg_wg_tma)
                if warp_idx == _I32(self.tma_warp_id):
                    if num_k_tiles > _I32(0):
                        tk, tmn = mk0.get_slice(cta_rank), mmn0.get_slice(cta_rank)
                        qdo_p, kvk_p = _ps(self.num_k_qk + self.num_k_v), _ps(self.num_kv_k_bufs)
                        km_p = _ps(self.num_k_mn_bufs)
                        ld_q = _Tma.make(tk, aq, sQ, pipe_qdo, (self.bm_tile, self.bk))
                        ld_do = _Tma.make(tk, ado, sdO, pipe_qdo, (self.bm_tile, self.bk))
                        ld_kk = _Tma.make(tk, akk, sKVk, pipe_kvk, (self.bn_tile, self.bk))
                        ld_vk = _Tma.make(tk, avk, sKVk, pipe_kvk, (self.bn_tile, self.bk))
                        ld_km = _Tma.make(tmn, akm, sKmn, pipe_kmn, (self.bn_tile, self.bk))
                        if _cutlass.const_expr(self.use_mn64):
                            k64_p = _ps(self.num_k_mn64_bufs)
                            ld_k64 = _Tma.make(m64_0.get_slice(cta_rank), ak64, sK64, pipe_k64, (64, self.bk))
                            gK64_h = gk64[None, None, kv_sl]
                        qdo_p = ld_q.load_a(qdo_p, gq[None, None, q_sl], q_tma, self.num_k_qk, direct=True)
                        qdo_p = ld_do.load_a(qdo_p, gdo[None, None, q_sl], q_tma, self.num_k_v, direct=True)
                        gKk_h, gVk_h, gKm_h = gkk[None, None, kv_sl], gvk[None, None, kv_sl], gkm[None, None, kv_sl]
                        kvk_p = ld_kk.load_b(kvk_p, gKk_h, k_tb, self.num_k_qk)
                        kvk_p = ld_vk.load_b(kvk_p, gVk_h, k_tb, self.num_k_v)
                        for kt in _cutlass.range(0, num_k_tiles):
                            if kt + _I32(1) < num_k_tiles:
                                kt1 = k_tb + kt + _I32(1)
                                kvk_p = ld_kk.load_b(kvk_p, gKk_h, kt1, self.num_k_qk)
                                kvk_p = ld_vk.load_b(kvk_p, gVk_h, kt1, self.num_k_v)
                            k_sub0 = k_sb + (kt << _I32(1))
                            for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                if _cutlass.const_expr((dh == 1) and self.use_mn64):
                                    k64_p = ld_k64.load_b(k64_p, gK64_h, 2, 2, sub=k_sub0)
                                else:
                                    km_p = ld_km.load_b(km_p, gKm_h, dh, 2, sub=k_sub0)

                elif warp_idx == _I32(self.mma_warp_id):
                    if is_leader & (num_k_tiles > _I32(0)):
                        qdo_c = _cs(self.num_k_qk + self.num_k_v)
                        s_p, dp_p, dq_p, ds_p = _ps(1), _ps(1), _ps(1), _ps(self.num_ds_stages)
                        tCrQ, tCrdO, tCrdS = mk0.make_fragment_A(sQ), mk0.make_fragment_A(sdO), mmn0.make_fragment_A(sdS)
                        n_kb = _cute.size(tCrQ, mode=[2])
                        kvk_c, km_c = _cs(self.num_kv_k_bufs), _cs(self.num_k_mn_bufs)
                        m_k = _Mma.make(mk0, mk1, sKVk, pipe_kvk, n_kb)
                        m_mn = _Mma.make(mmn0, mmn1, sKmn, pipe_kmn, n_kb)
                        if _cutlass.const_expr(self.use_mn64):
                            tCrdS64 = m64_0.make_fragment_A(sdS)
                            k64_c = _cs(self.num_k_mn64_bufs)
                            m_64 = _Mma.make(m64_0, m64_1, sK64, pipe_k64, n_kb)
                            tDq1_64 = _tmem_64_slot(tmem_base, m64_0, self.bm_tile, 6)
                        tS, tDP = _ts(tCt, 0), _ts(tCt, 1)
                        qdo_c = _wait_all(pipe_qdo, qdo_c, self.num_k_qk + self.num_k_v)
                        kvk_c, s_p = m_k.stage(kvk_c, pipe_s, s_p, tS, tCrQ, self.num_k_qk)
                        kvk_c, dp_p = m_k.stage(kvk_c, pipe_dp, dp_p, tDP, tCrdO, self.num_k_v)
                        pipe_dq.producer_acquire(dq_p)
                        for kt in _cutlass.range(0, num_k_tiles):
                            if kt + _I32(1) < num_k_tiles:
                                kvk_c, s_p = m_k.stage(kvk_c, pipe_s, s_p, tS, tCrQ, self.num_k_qk)
                                kvk_c, dp_p = m_k.stage(kvk_c, pipe_dp, dp_p, tDP, tCrdO, self.num_k_v)
                            if _cutlass.const_expr(self.num_ds_stages == 2):
                                ds_sl, ds_ph = kt & _I32(1), (kt >> _I32(1)) & _I32(1)
                            else:
                                ds_sl, ds_ph = _I32(0), kt & _I32(1)
                            _mw_dq_dsfull(ds_full_u32 + _U32(ds_sl * 8), _U32(ds_ph))
                            pipe_ds_done.producer_acquire(ds_p)
                            ds_off = ds_sl << _I32(1)
                            for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                if _cutlass.const_expr((dh == 1) and self.use_mn64):
                                    if kt == _I32(0):
                                        k64_c = m_64.loop(k64_c, tDq1_64, tCrdS64, 2, a_base=ds_off, zero0=True)
                                    else:
                                        k64_c = m_64.loop(k64_c, tDq1_64, tCrdS64, 2, a_base=ds_off, zero0=False)
                                else:
                                    if kt == _I32(0):
                                        km_c = m_mn.loop(km_c, _ts(tCt, 2 + dh), tCrdS, 2, a_base=ds_off, zero0=True)
                                    else:
                                        km_c = m_mn.loop(km_c, _ts(tCt, 2 + dh), tCrdS, 2, a_base=ds_off, zero0=False)
                            ds_p = _commit(pipe_ds_done, ds_p)
                        dq_p = _commit(pipe_dq, dq_p)

            else:
                _reg_inc(self.reg_wg_ds)
                hid = warp_idx >> _I32(2)
                t_wg, my_bar = tidx - (hid << _I32(7)), _U32(2) + _U32(hid)
                s_c, dp_c, dq_c, ds_c = _cs(1), _cs(1), _cs(1), _cs(self.num_ds_stages)
                t2r = _Tmem.make(tCt, self.bm_cta, 64, _tcgen05.Repetition.x32, t_wg)
                tDr_s, tDr_dp = _make_rmem(t2r.tDc.shape, 2)
                my_row = my_q_base + t2r.row_loc
                neg_l, d_val = _F32(0.0), _F32(0.0)
                if my_row < _I32(self.seq_len_q):
                    l_raw = mL[q_bh, my_row]
                    neg_l = _sel_gt_f32(l_raw, _F32(-1.0e30), _F32(0.0) - l_raw, _F32(0.0))
                    d_val = mDelta[q_bh, my_row]
                sE_h, sdS_r, sdS_sw = _smem_row_ptrs(sdS, hid, t2r.row_loc)
                sc_l2 = _F32(self.scale_log2e)
                seq_k_eff = _sel_lt_s32(my_row, _I32(self.seq_len_q), _I32(self.seq_len_k), _I32(0))
                diag_lim, c_half = my_row + _I32(self.causal_offset), hid * _I32(64)
                tS_2d, tDP_2d = _t2d(tCt, 0), _t2d(tCt, 1)

                for kt in _cutlass.range(0, num_k_tiles):
                    k_base = kt * _I32(self.bn_tile)
                    s_c = _tmem_recv(pipe_s, s_c, t2r, tS_2d, hid, tDr_s)
                    dp_c = _tmem_recv(pipe_dp, dp_c, t2r, tDP_2d, hid, tDr_dp)
                    mask = self._needs_mask_q(my_q_base, k_base, check_q=True)
                    if mask == _I32(0):
                        _dq_ds64(tDr_s, tDr_dp, sc_l2, neg_l, d_val)
                    else:
                        _dq_ds64_masked(
                            tDr_s, tDr_dp, k_base + c_half, seq_k_eff, diag_lim, self.causal, sc_l2, neg_l, d_val
                        )
                    if _cutlass.const_expr(self.num_ds_stages == 2):
                        ds_sl, sdS_cur = kt & _I32(1), sdS_r + _U32(kt & _I32(1)) * _U32(32768)
                        if kt >= _I32(2):
                            ds_c = _wait_rel(pipe_ds_done, ds_c)
                    else:
                        ds_sl, sdS_cur = _I32(0), sdS_r
                        if kt >= _I32(1):
                            ds_c = _wait_rel(pipe_ds_done, ds_c)
                    _sts_bf16(sdS_cur, sdS_sw, tDr_s, 8)
                    _cute.arch.fence_view_async_shared()
                    _bar_sync_128(my_bar)
                    if t_wg == _I32(0):
                        _mbar_arrive_leader(ds_full_u32 + _U32(ds_sl * 8), cta_rank)

                epi = self._epi_q(sE_h, sdS_r, sdS_sw, my_bar, mdQ, bz, by, q_bh, my_q_base, t_wg, self.dk)
                if num_k_tiles == _I32(0):
                    if hid == _I32(0):
                        epi.zero_dim(self.dk)
                else:
                    ds_c = _wait_rel(pipe_ds_done, ds_c)
                    if _cutlass.const_expr(self.num_ds_stages == 2):
                        if num_k_tiles >= _I32(2):
                            ds_c = _wait_rel(pipe_ds_done, ds_c)
                    pipe_dq.consumer_wait(dq_c)
                    sc_f = _F32(self.scale_f)
                    for dh_e in _cutlass.range_constexpr(self.num_dk_halves):
                        if (hid == _I32(0)) | _cutlass.const_expr(self.dk_valid_halves[dh_e] > 64):
                            g_c = _I64(dh_e * 128) + _I64(c_half) + epi.c8_col
                            epi.drain_bf16(
                                t2r,
                                _t2d(tCt, 2 + dh_e),
                                hid,
                                tDr_s,
                                g_c,
                                scale=sc_f,
                                post_bar=(dh_e == 0 and self.num_dk_halves == 2),
                            )
                    dq_c = _rel(pipe_dq, dq_c)

            self._free_tmem(tmem, tmem_base)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdQ: _cute.Tensor,
        ):
            mk0, mk1 = _make_mma_pair((self.bm_tile, self.bn_tile), self.cta_group, _MAJOR_MODE.K)
            mmn0, mmn1 = _make_mma_pair((self.bm_tile, self.bn_tile), self.cta_group, _MAJOR_MODE.MN)
            tiler, cl = (self.bm_tile, self.bn_tile, self.bk), _cute.make_layout((self.cluster_m, 1, 1, 1)).shape
            op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            sQ_l, aq, gq = _smem_tma(op, "a", mQ, self.pk, mk0, tiler, self.num_k_qk, cl)
            sdO_l, ado, gdo = _smem_tma(op, "a", mdO, self.pk, mk0, tiler, self.num_k_v, cl)
            sKVk_l, akk, gkk = _smem_tma(op, "b", mK, self.pk, mk0, tiler, self.num_kv_k_bufs, cl)
            avk, gvk = _tma_b(op, permute_tensor(mV, self.pk), sKVk_l, tiler, mk0, cl)
            mKmn = permute_tensor(mK, self.pm)
            sKmn_l = _sm100_helpers.make_smem_layout_b(mmn0, tiler, _BF16, self.num_k_mn_bufs)
            akm, gkm = _tma_b(op, mKmn, sKmn_l, tiler, mmn0, cl)
            sdS_l = _sm100_helpers.make_smem_layout_a(mmn0, tiler, _BF16, self.num_ds_stages * 2)
            if _cutlass.const_expr(self.use_mn64):
                m64_0, m64_1, sK64_l, ak64, gk64 = _make_mn64_tma(
                    op, mKmn, self.bm_tile, self.num_k_mn64_bufs, self.cta_group, cl
                )
            else:
                m64_0, m64_1, sK64_l, ak64, gk64 = mmn0, mmn1, sKmn_l, akm, gkm
            self.kernel(
                mk0,
                mk1,
                mmn0,
                mmn1,
                m64_0,
                m64_1,
                aq,
                gq,
                ado,
                gdo,
                akk,
                gkk,
                avk,
                gvk,
                akm,
                gkm,
                ak64,
                gk64,
                mL,
                mDelta,
                mdQ,
                sQ_l,
                sdO_l,
                sKVk_l,
                sKmn_l,
                sK64_l,
                sdS_l,
            ).launch(
                grid=(self.num_q_tiles * self.num_heads * 2, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    # =========================================================================
    # 3. Blackwell SM100 2-CTA tcgen05 GQA Backward dK/dV Kernel (Modes 1/1.5/2)
    # =========================================================================

    class CuteFa4BwdDKVKernel(_CuteFa4KernelBase):
        """GQA-grouped 2-CTA ``cta_group=2`` Blackwell SM100 FA4 ``dK/dV`` kernel."""

        def __init__(self, *, g_splits=1, **kw):
            self._init_common(**kw)
            self.bn_tile, self.bn_cta, self.bm_tile = 256, 128, 128
            self.num_dk_halves, self.num_dv_halves = (2 if self.dk > 128 else 1), (2 if self.dv > 128 else 1)
            self.persistent_dv_d128 = (self.dk <= 128) and (self.dv <= 128)
            self.persistent_dv_mla = (self.dk > 128) and (self.dv <= 128)
            self.persistent_dv_tmem = self.dv <= 128
            self.use_mn64 = self.persistent_dv_mla and (self.dk_valid_halves[1] == 64)
            self.unified_qdo_ring = not self.persistent_dv_d128
            self.dpt_slot, self.dv_slot = (0, 1) if self.persistent_dv_mla else (1, 3)
            self.dv_cons_thr = 512 if self.persistent_dv_tmem else 256
            eff_gs = 1 if self.persistent_dv_tmem else int(g_splits)
            if eff_gs < 1 or (self.gqa % eff_gs) != 0:
                raise ValueError(f"g_splits={eff_gs} must evenly divide gqa={self.gqa}")
            self.g_splits, self.g_sub = eff_gs, self.gqa // eff_gs
            self.h_grid, self.use_atomic = self.num_kv_heads * self.g_splits, self.g_splits > 1
            self.epi_eb = 4 if self.use_atomic else 2
            self.v_atomic_off = (self.batch * self.seq_len_k * self.num_kv_heads * self.dk * 4) if self.use_atomic else 0
            if self.persistent_dv_tmem:
                self.num_threads, self.tma_warp_id, self.mma_warp_id, self.num_dv_wgs = 384, 8, 9, 0
                self.reg_wg0, self.reg_wg2, self.reg_wg_tma, self.separate_pt_dst = 216, 216, 72, True
                if self.persistent_dv_d128:
                    self.num_qdo_k_bufs, self.num_qdo_mn_bufs, self.num_qmn64_bufs = 5, 5, 1
                else:
                    avail = 224 - 16 * (self.num_k_qk + self.num_k_v) - 64 - (16 if self.use_mn64 else 0)
                    self.num_qdo_k_bufs, self.num_qdo_mn_bufs, self.num_qmn64_bufs = (
                        max(4, avail // 8),
                        1,
                        (4 if self.use_mn64 else 1),
                    )
            else:
                self.num_threads, self.tma_warp_id, self.mma_warp_id, self.num_dv_wgs = 512, 12, 13, self.num_dv_halves
                self.separate_pt_dst = False
                avail = 224 - 16 * (self.num_k_qk + self.num_k_v) - 32
                self.num_qdo_k_bufs, self.num_qdo_mn_bufs, self.num_qmn64_bufs = max(4, avail // 8), 1, 1
                self.reg_wg0, self.reg_wg2, self.reg_wg_tma = 152, 160, 48
            self.num_k_tiles = (self.seq_len_k + self.bn_tile - 1) // self.bn_tile
            self.num_q_tiles_total = (self.seq_len_q + self.bm_tile - 1) // self.bm_tile
            self.kv_slice_tx_bytes = self.bn_tile * 128
            self.q_slice_tx_bytes, self.q64_slice_tx_bytes = self.bm_tile * 128, 64 * 128
            self.qdo_mn_stages = self.num_qdo_k_bufs if self.unified_qdo_ring else self.num_qdo_mn_bufs
            kv_mc = (self.num_k_qk + self.num_k_v) * 2
            qk_mc, qmn_mc, q64_mc = self.num_qdo_k_bufs * 2, self.num_qdo_mn_bufs * 2, self.num_qmn64_bufs * 2

            @_cute.struct
            class _Fa4BwdDKVSharedStorage:
                kv_mbar: _cute.struct.MemRange[_cutlass.Int64, kv_mc]
                qdok_mbar: _cute.struct.MemRange[_cutlass.Int64, qk_mc]
                qdomn_mbar: _cute.struct.MemRange[_cutlass.Int64, qmn_mc]
                qmn64_mbar: _cute.struct.MemRange[_cutlass.Int64, q64_mc]
                st_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dpt_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dv1_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                dk_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                ptdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                sdst_done_mbar: _cute.struct.MemRange[_cutlass.Int64, 2]
                pt_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                dst_full_mbar: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar0: _cute.struct.MemRange[_cutlass.Int64, 1]
                epi_mbar1: _cute.struct.MemRange[_cutlass.Int64, 1]
                tmem_dealloc_mbar: _cutlass.Int64
                tmem_holding_buf: _cutlass.Int32

            self.shared_storage = _Fa4BwdDKVSharedStorage

        def _dkv_tile_coords(self, cx, bz, cta_rank):
            if (not self.persistent_dv_d128) or (self.num_k_tiles >= 16):
                h_idx = cx // _I32(self.num_k_tiles)
                k_tile = cx - h_idx * _I32(self.num_k_tiles)
            else:
                k_tile = cx // _I32(self.h_grid)
                h_idx = cx - k_tile * _I32(self.h_grid)
            if self.g_splits == 1:
                kvh, g_base = h_idx, h_idx * _I32(self.gqa)
            else:
                kvh = h_idx // _I32(self.g_splits)
                g_base = kvh * _I32(self.gqa) + (h_idx - kvh * _I32(self.g_splits)) * _I32(self.g_sub)
            k_cbase = k_tile * _I32(self.bn_tile)
            my_k_base = k_cbase + cta_rank * _I32(self.bn_cta)
            num_q = _I32(self.num_q_tiles_total)
            if self.causal:
                q_lo = _clamp_s32(k_cbase - _I32(self.causal_offset), _I32(0), _I32(self.seq_len_q + self.bm_tile))
                num_q = num_q - _clamp_s32(q_lo // _I32(self.bm_tile), _I32(0), _I32(self.num_q_tiles_total))
            kv_bh = bz * _I32(self.num_kv_heads) + kvh
            if self.is_bshd and self.batch > 1:
                kt_o, qtb, qsb, sl = (
                    bz * _I32(self.seq_len_k // self.bn_tile) + k_tile,
                    bz * _I32(self.seq_len_q // self.bm_tile),
                    bz * _I32(self.seq_len_q // 64),
                    kvh,
                )
            else:
                kt_o, qtb, qsb, sl = k_tile, _I32(0), _I32(0), (kvh if self.is_bshd else kv_bh)
            return kvh, kv_bh, g_base, my_k_base, num_q * _I32(self.g_sub), kt_o, qtb, qsb, sl

        @_cute.kernel
        def kernel(
            self,
            mk0: _cute.TiledMma,
            mk1: _cute.TiledMma,
            mmn0: _cute.TiledMma,
            mmn1: _cute.TiledMma,
            m64_0: _cute.TiledMma,
            m64_1: _cute.TiledMma,
            ak: _cute.CopyAtom,
            gk: _cute.Tensor,
            av: _cute.CopyAtom,
            gv: _cute.Tensor,
            aqk: _cute.CopyAtom,
            gqk: _cute.Tensor,
            adok: _cute.CopyAtom,
            gdok: _cute.Tensor,
            adom: _cute.CopyAtom,
            gdom: _cute.Tensor,
            aqm: _cute.CopyAtom,
            gqm: _cute.Tensor,
            aq64: _cute.CopyAtom,
            gq64: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
            sK_l: _cute.ComposedLayout,
            sV_l: _cute.ComposedLayout,
            sQdOk_l: _cute.ComposedLayout,
            sQdOm_l: _cute.ComposedLayout,
            sQ64_l: _cute.ComposedLayout,
            sPT_l: _cute.ComposedLayout,
            sdST_l: _cute.ComposedLayout,
        ):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, bz = _cute.arch.block_idx()
            warp_idx = _cute.arch.make_warp_uniform(_cute.arch.warp_idx())
            cta_rank = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
            is_leader = cta_rank == _I32(0)
            kvh, kv_bh, g_base, my_k_base, total_iters, k_tma, q_tb, q_sb, kv_sl = self._dkv_tile_coords(
                bidx >> _I32(1), bz, cta_rank
            )
            dgrid = _DkvGrid(self.g_sub, g_base, self.num_q_tiles_total, bz, self.num_heads, self.is_bshd)

            smem = _cu_utils.SmemAllocator()
            sK, sV = alloc_smem_tensor(smem, _BF16, sK_l), alloc_smem_tensor(smem, _BF16, sV_l)
            sQdOk = alloc_smem_tensor(smem, _BF16, sQdOk_l)
            if _cutlass.const_expr(self.unified_qdo_ring):
                sQdOm = _alias_smem_tensor(sQdOk, sQdOm_l)
            else:
                sQdOm = alloc_smem_tensor(smem, _BF16, sQdOm_l)
            if _cutlass.const_expr(self.use_mn64):
                sQ64 = alloc_smem_tensor(smem, _BF16, sQ64_l)
            else:
                sQ64 = sQdOm
            sPT = alloc_smem_tensor(smem, _BF16, sPT_l)
            if _cutlass.const_expr(self.separate_pt_dst):
                sdST = alloc_smem_tensor(smem, _BF16, sdST_l)
            else:
                sdST = sPT
            sL = smem.allocate_tensor(_F32, _cute.make_layout((128,)), byte_alignment=16)
            sD = smem.allocate_tensor(_F32, _cute.make_layout((128,)), byte_alignment=16)
            st = smem.allocate(self.shared_storage)
            cl = _cute.make_layout((self.cluster_m, 1, 1, 1))
            pipe_kv = _tma_pipe(st.kv_mbar.data_ptr(), self.num_k_qk + self.num_k_v, self.kv_slice_tx_bytes, cl)
            pipe_qdok = _tma_pipe(st.qdok_mbar.data_ptr(), self.num_qdo_k_bufs, self.q_slice_tx_bytes, cl)
            pipe_qdom = _tma_pipe(st.qdomn_mbar.data_ptr(), self.num_qdo_mn_bufs, self.q_slice_tx_bytes, cl)
            if _cutlass.const_expr(self.use_mn64):
                pipe_q64 = _tma_pipe(st.qmn64_mbar.data_ptr(), self.num_qmn64_bufs, self.q64_slice_tx_bytes, cl)
            pipe_st = _umma_pipe(st.st_mbar.data_ptr(), 1, 512, cl)
            pipe_dpt = _umma_pipe(st.dpt_mbar.data_ptr(), 1, 512, cl)
            pipe_dv = _umma_pipe(st.dv_mbar.data_ptr(), 1, self.dv_cons_thr, cl)
            pipe_dv1 = _umma_pipe(st.dv1_mbar.data_ptr(), 1, 512, cl)
            pipe_dk = _umma_pipe(st.dk_mbar.data_ptr(), 1, 512, cl)
            pipe_pt_done = _umma_pipe(st.ptdst_done_mbar.data_ptr(), 1, 512, cl)
            pipe_ds_done = _umma_pipe(st.sdst_done_mbar.data_ptr(), 1, 512, cl)
            pt_full_u32 = _U32(st.pt_full_mbar.data_ptr().toint())
            dst_full_u32 = _U32(st.dst_full_mbar.data_ptr().toint())
            epi0_u32, epi1_u32 = _U32(st.epi_mbar0.data_ptr().toint()), _U32(st.epi_mbar1.data_ptr().toint())
            if tidx == _I32(0):
                if is_leader:
                    _mbar_init_cnt(pt_full_u32, _U32(4))
                    _mbar_init_cnt(dst_full_u32, _U32(4))
                _mbar_init_cnt(epi0_u32, _U32(2))
                _mbar_init_cnt(epi1_u32, _U32(1))
                _fence_mbar_init_cluster()
            tmem, tmem_base, tCt = self._alloc_tmem(st, mk0, (self.bn_tile, self.bm_tile), (mk0, mmn0), (mk1, mmn1))
            if _cutlass.const_expr(self.use_mn64):
                m64_0.set(_tcgen05.Field.ACCUMULATE, False)
                m64_1.set(_tcgen05.Field.ACCUMULATE, True)

            if warp_idx >= _I32(self.tma_warp_id):
                _reg_dec(self.reg_wg_tma)
                if warp_idx == _I32(self.tma_warp_id):
                    if total_iters > _I32(0):
                        tk, tmn = mk0.get_slice(cta_rank), mmn0.get_slice(cta_rank)
                        kv_p, qk_p = _ps(self.num_k_qk + self.num_k_v), _ps(self.num_qdo_k_bufs)
                        ld_k = _Tma.make(tk, ak, sK, pipe_kv, (self.bn_tile, self.bk))
                        ld_v = _Tma.make(tk, av, sV, pipe_kv, (self.bn_tile, self.bk))
                        ld_qk = _Tma.make(tk, aqk, sQdOk, pipe_qdok, (self.bm_tile, self.bk))
                        ld_dok = _Tma.make(tk, adok, sQdOk, pipe_qdok, (self.bm_tile, self.bk))
                        # Only D128 has a separate MN-major ring. MLA and D256
                        # interleave both views on the very same Q/dO cursor.
                        if _cutlass.const_expr(self.persistent_dv_d128):
                            mn_pipe, mn_prod = pipe_qdom, _ps(self.num_qdo_mn_bufs)
                        else:
                            mn_pipe = pipe_qdok
                        ld_dom = _Tma.make(tmn, adom, sQdOm, mn_pipe, (self.bm_tile, self.bk))
                        ld_qm = _Tma.make(tmn, aqm, sQdOm, mn_pipe, (self.bm_tile, self.bk))
                        if _cutlass.const_expr(self.use_mn64):
                            q64_p = _ps(self.num_qmn64_bufs)
                            ld_q64 = _Tma.make(m64_0.get_slice(cta_rank), aq64, sQ64, pipe_q64, (64, self.bk))
                        kv_p = ld_k.load_a(kv_p, gk[None, None, kv_sl], k_tma, self.num_k_qk, direct=True)
                        kv_p = ld_v.load_a(kv_p, gv[None, None, kv_sl], k_tma, self.num_k_v, direct=True)
                        qk_p = ld_qk.load_q(qk_p, gqk, dgrid, _I32(0), q_tb, self.num_k_qk)
                        qk_p = ld_dok.load_q(qk_p, gdok, dgrid, _I32(0), q_tb, self.num_k_v)
                        if _cutlass.const_expr(self.persistent_dv_d128):
                            for idx in _cutlass.range(0, total_iters):
                                if idx + _I32(1) < total_iters:
                                    qk_p = ld_qk.load_q(qk_p, gqk, dgrid, idx + _I32(1), q_tb, self.num_k_qk)
                                    qk_p = ld_dok.load_q(qk_p, gdok, dgrid, idx + _I32(1), q_tb, self.num_k_v)
                                qt, _, _, sl = dgrid.coords(idx)
                                sub0 = q_sb + (qt << _I32(1))
                                mn_prod = ld_dom.load_b(mn_prod, gdom[None, None, sl], 0, 2, sub=sub0)
                                mn_prod = ld_qm.load_b(mn_prod, gqm[None, None, sl], 0, 2, sub=sub0)
                        elif _cutlass.const_expr(self.persistent_dv_mla):
                            if total_iters > _I32(1):
                                qk_p = ld_qk.load_q(qk_p, gqk, dgrid, _I32(1), q_tb, self.num_k_qk)
                            for idx in _cutlass.range(0, total_iters):
                                qt, _, _, sl = dgrid.coords(idx)
                                sub0 = q_sb + (qt << _I32(1))
                                qk_p = ld_dom.load_b(qk_p, gdom[None, None, sl], 0, 2, sub=sub0)
                                if idx + _I32(1) < total_iters:
                                    qk_p = ld_dok.load_q(qk_p, gdok, dgrid, idx + _I32(1), q_tb, self.num_k_v)
                                gQm_h = gqm[None, None, sl]
                                for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    if _cutlass.const_expr((dh == 1) and self.use_mn64):
                                        q64_p = ld_q64.load_b(q64_p, gq64[None, None, sl], 2, 2, sub=sub0)
                                    else:
                                        qk_p = ld_qm.load_b(qk_p, gQm_h, dh, 2, sub=sub0)
                                if idx + _I32(2) < total_iters:
                                    qk_p = ld_qk.load_q(qk_p, gqk, dgrid, idx + _I32(2), q_tb, self.num_k_qk)
                        else:
                            for idx in _cutlass.range(0, total_iters):
                                qt, _, _, sl = dgrid.coords(idx)
                                sub0 = q_sb + (qt << _I32(1))
                                gDOm_h, gQm_h = gdom[None, None, sl], gqm[None, None, sl]
                                for vh in _cutlass.range_constexpr(self.num_dv_halves):
                                    qk_p = ld_dom.load_b(qk_p, gDOm_h, vh, 2, sub=sub0)
                                if idx + _I32(1) < total_iters:
                                    qk_p = ld_qk.load_q(qk_p, gqk, dgrid, idx + _I32(1), q_tb, self.num_k_qk)
                                for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    qk_p = ld_qm.load_b(qk_p, gQm_h, dh, 2, sub=sub0)
                                if idx + _I32(1) < total_iters:
                                    qk_p = ld_dok.load_q(qk_p, gdok, dgrid, idx + _I32(1), q_tb, self.num_k_v)

                elif warp_idx == _I32(self.mma_warp_id):
                    if is_leader & (total_iters > _I32(0)):
                        kv_c, qk_c = _cs(self.num_k_qk + self.num_k_v), _cs(self.num_qdo_k_bufs)
                        st_p, dpt_p, dv_p, dk_p, ptd_p = _ps(1), _ps(1), _ps(1), _ps(1), _ps(1)
                        tCrK, tCrV = mk0.make_fragment_A(sK), mk0.make_fragment_A(sV)
                        tCrPT, tCrdST = mmn0.make_fragment_A(sPT), mmn0.make_fragment_A(sdST)
                        n_kb = _cute.size(tCrK, mode=[2])
                        m_k = _Mma.make(mk0, mk1, sQdOk, pipe_qdok, n_kb)
                        if _cutlass.const_expr(self.persistent_dv_d128):
                            mn_pipe, mn_cons = pipe_qdom, _cs(self.num_qdo_mn_bufs)
                        else:
                            mn_pipe = pipe_qdok
                        m_mn = _Mma.make(mmn0, mmn1, sQdOm, mn_pipe, n_kb)
                        tST, tDPT = _ts(tCt, 0), _ts(tCt, 1)
                        kv_c = _wait_all(pipe_kv, kv_c, self.num_k_qk + self.num_k_v)
                        pipe_dk.producer_acquire(dk_p)

                        if _cutlass.const_expr(self.persistent_dv_d128):
                            pipe_dv.producer_acquire(dv_p)
                            qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk)
                            qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tDPT, tCrV, self.num_k_v)
                            tDK, tDV = _ts(tCt, 2), _ts(tCt, 3)
                            for idx in _cutlass.range(0, total_iters):
                                if idx + _I32(1) < total_iters:
                                    qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk)
                                    qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tDPT, tCrV, self.num_k_v)
                                _mw_dkv_pfull(pt_full_u32, _U32(idx & _I32(1)))
                                pipe_pt_done.producer_acquire(ptd_p)
                                if idx == _I32(0):
                                    mn_cons = m_mn.loop(mn_cons, tDV, tCrPT, 2, zero0=True)
                                    mn_cons = m_mn.loop(mn_cons, tDK, tCrdST, 2, zero0=True)
                                else:
                                    mn_cons = m_mn.loop(mn_cons, tDV, tCrPT, 2, zero0=False)
                                    mn_cons = m_mn.loop(mn_cons, tDK, tCrdST, 2, zero0=False)
                                ptd_p = _commit(pipe_pt_done, ptd_p)
                            dk_p = _commit(pipe_dk, dk_p)
                            dv_p = _commit(pipe_dv, dv_p)

                        elif _cutlass.const_expr(self.persistent_dv_mla):
                            pipe_dv.producer_acquire(dv_p)
                            tDV = _ts(tCt, 1)
                            if _cutlass.const_expr(self.use_mn64):
                                tCrdST64 = m64_0.make_fragment_A(sdST)
                                q64_c = _cs(self.num_qmn64_bufs)
                                m_64 = _Mma.make(m64_0, m64_1, sQ64, pipe_q64, n_kb)
                                tDK1_64 = _tmem_64_slot(tmem_base, m64_0, self.bn_tile, 6)
                            qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk)
                            pipe_dpt.producer_acquire(dpt_p)
                            pipe_st.producer_acquire(st_p)
                            qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tST, tCrV, self.num_k_v, acq=False)
                            if total_iters > _I32(1):
                                pipe_dpt.producer_acquire(dpt_p)
                                qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk, acq=False)
                            for idx in _cutlass.range(0, total_iters):
                                _mw_dkv_pfull(pt_full_u32, _U32(idx & _I32(1)))
                                pipe_pt_done.producer_acquire(ptd_p)
                                if idx == _I32(0):
                                    qk_c = m_mn.loop(qk_c, tDV, tCrPT, 2, zero0=True)
                                else:
                                    qk_c = m_mn.loop(qk_c, tDV, tCrPT, 2, zero0=False)
                                if idx + _I32(1) < total_iters:
                                    pipe_st.producer_acquire(st_p)
                                    qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tST, tCrV, self.num_k_v, acq=False)
                                for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    if _cutlass.const_expr((dh == 1) and self.use_mn64):
                                        if idx == _I32(0):
                                            q64_c = m_64.loop(q64_c, tDK1_64, tCrdST64, 2, zero0=True)
                                        else:
                                            q64_c = m_64.loop(q64_c, tDK1_64, tCrdST64, 2, zero0=False)
                                    else:
                                        if idx == _I32(0):
                                            qk_c = m_mn.loop(qk_c, _ts(tCt, 2 + dh), tCrdST, 2, zero0=True)
                                        else:
                                            qk_c = m_mn.loop(qk_c, _ts(tCt, 2 + dh), tCrdST, 2, zero0=False)
                                ptd_p = _commit(pipe_pt_done, ptd_p)
                                if idx + _I32(2) < total_iters:
                                    pipe_dpt.producer_acquire(dpt_p)
                                    qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk, acq=False)
                            dk_p = _commit(pipe_dk, dk_p)
                            dv_p = _commit(pipe_dv, dv_p)

                        else:
                            dv1_p, dsd_p = _ps(1), _ps(1)
                            pipe_dv.producer_acquire(dv_p)
                            pipe_dv1.producer_acquire(dv1_p)
                            qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk)
                            qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tDPT, tCrV, self.num_k_v)
                            for idx in _cutlass.range(0, total_iters):
                                _mw_dkv_pfull(pt_full_u32, _U32(idx & _I32(1)))
                                pipe_pt_done.producer_acquire(ptd_p)
                                qk_c, dv_p = m_mn.stage(qk_c, pipe_dv, dv_p, tST, tCrPT, 2, acq=False)
                                pipe_dpt.producer_acquire(dpt_p)
                                qk_c, dv1_p = m_mn.stage(qk_c, pipe_dv1, dv1_p, tDPT, tCrPT, 2, acq=False)
                                ptd_p = _commit(pipe_pt_done, ptd_p)
                                if idx + _I32(1) < total_iters:
                                    pipe_dv.producer_acquire(dv_p)
                                    qk_c, st_p = m_k.stage(qk_c, pipe_st, st_p, tST, tCrK, self.num_k_qk)
                                _mw_dkv_dstfull(dst_full_u32, _U32(idx & _I32(1)))
                                pipe_ds_done.producer_acquire(dsd_p)
                                for dh in _cutlass.range_constexpr(self.num_dk_halves):
                                    if idx == _I32(0):
                                        qk_c = m_mn.loop(qk_c, _ts(tCt, 2 + dh), tCrdST, 2, zero0=True)
                                    else:
                                        qk_c = m_mn.loop(qk_c, _ts(tCt, 2 + dh), tCrdST, 2, zero0=False)
                                dsd_p = _commit(pipe_ds_done, dsd_p)
                                if idx + _I32(1) < total_iters:
                                    pipe_dv1.producer_acquire(dv1_p)
                                    qk_c, dpt_p = m_k.stage(qk_c, pipe_dpt, dpt_p, tDPT, tCrV, self.num_k_v, acq=False)
                            dk_p = _commit(pipe_dk, dk_p)

            elif _cutlass.const_expr(self.persistent_dv_tmem):
                _reg_inc(self.reg_wg0)
                hid = warp_idx >> _I32(2)
                t_wg, my_bar = tidx - (hid << _I32(7)), _U32(2) + _U32(hid)
                st_c, dpt_c, dv_c, dk_c, ptd_c = _cs(1), _cs(1), _cs(1), _cs(1), _cs(1)
                t2r = _Tmem.make(tCt, self.bn_cta, 64, _tcgen05.Repetition.x32, t_wg)
                tDr_st, tDr_dpt = _make_rmem(t2r.tDc.shape, 2)
                sE_h, sPT_r, sPT_sw = _smem_row_ptrs(sPT, hid, t2r.row_loc)
                _, sdST_r, sdST_sw = _smem_row_ptrs(sdST, hid, t2r.row_loc)
                my_k, sc_l2 = my_k_base + t2r.row_loc, _F32(self.scale_log2e)
                seq_q_eff = _sel_lt_s32(my_k, _I32(self.seq_len_k), _I32(self.seq_len_q), _I32(0))
                k_sub, c_half = my_k - _I32(self.causal_offset), hid * _I32(64)
                tST_2d, tDPT_2d = _t2d(tCt, 0), _t2d(tCt, self.dpt_slot)

                for p_idx in _cutlass.range(0, total_iters):
                    p_qt, _, q_bh, _ = dgrid.coords(p_idx)
                    q_base = p_qt * _I32(self.bm_tile)
                    _dkv_load_sl_sd(t_wg, q_base, c_half, self.seq_len_q, q_bh, mL, mDelta, sL, sD)
                    _bar_sync_128(my_bar)
                    st_c = _tmem_recv(pipe_st, st_c, t2r, tST_2d, hid, tDr_st)
                    mask = self._needs_mask_k(my_k_base, q_base)
                    if _cutlass.const_expr(self.persistent_dv_mla):
                        if mask == _I32(0):
                            _dkv_exp2(tDr_st, sL, c_half, sc_l2, 0, 32)
                        else:
                            _dkv_exp2_masked(tDr_st, sL, q_base, c_half, seq_q_eff, k_sub, self.causal, sc_l2, 0, 32)
                        dpt_c = _tmem_recv(pipe_dpt, dpt_c, t2r, tDPT_2d, hid, tDr_dpt)
                        if mask == _I32(0):
                            _dkv_exp2(tDr_st, sL, c_half + _I32(32), sc_l2, 32, 32)
                        else:
                            _dkv_exp2_masked(
                                tDr_st, sL, q_base, c_half + _I32(32), seq_q_eff, k_sub, self.causal, sc_l2, 32, 32
                            )
                    else:
                        if mask == _I32(0):
                            _dkv_exp2(tDr_st, sL, c_half, sc_l2, 0, 64)
                        else:
                            _dkv_exp2_masked(tDr_st, sL, q_base, c_half, seq_q_eff, k_sub, self.causal, sc_l2, 0, 64)
                        dpt_c = _tmem_recv(pipe_dpt, dpt_c, t2r, tDPT_2d, hid, tDr_dpt)
                    _dkv_dst64(tDr_dpt, tDr_st, sD, c_half)
                    if p_idx >= _I32(1):
                        ptd_c = _wait_rel(pipe_pt_done, ptd_c)
                    _sts_bf16(sPT_r, sPT_sw, tDr_st, 8)
                    _sts_bf16(sdST_r, sdST_sw, tDr_dpt, 8)
                    _cute.arch.fence_view_async_shared()
                    _bar_sync_128(my_bar)
                    if t_wg == _I32(0):
                        _mbar_arrive_leader(pt_full_u32, cta_rank)

                epi_k = self._epi_kv(sE_h, sPT_r, sPT_sw, my_bar, mdK, bz, kvh, kv_bh, my_k_base, t_wg)
                epi_v = self._epi_kv(sE_h, sPT_r, sPT_sw, my_bar, mdV, bz, kvh, kv_bh, my_k_base, t_wg, is_v=True)
                if total_iters == _I32(0):
                    if hid == _I32(0):
                        epi_k.zero_dim(self.dk)
                        epi_v.zero_dim(self.dv)
                else:
                    ptd_c = _wait_rel(pipe_pt_done, ptd_c)
                    pipe_dk.consumer_wait(dk_c)
                    pipe_dv.consumer_wait(dv_c)
                    gc_e, sc_f = _I64(c_half) + epi_k.c8_col, _F32(self.scale_f)
                    for dh_e in _cutlass.range_constexpr(self.num_dk_halves):
                        if (hid == _I32(0)) | _cutlass.const_expr(self.dk_valid_halves[dh_e] > 64):
                            epi_k.drain_bf16(t2r, _t2d(tCt, 2 + dh_e), hid, tDr_st, _I64(dh_e * 128) + gc_e, scale=sc_f)
                    if (hid == _I32(0)) | _cutlass.const_expr(self.dv_valid_halves[0] > 64):
                        epi_v.drain_bf16(t2r, _t2d(tCt, self.dv_slot), hid, tDr_st, gc_e, post_bar=False)
                    dk_c = _rel(pipe_dk, dk_c)
                    dv_c = _rel(pipe_dv, dv_c)

            else:
                # CuTe visits both arms of a static if before lowering a nested dynamic
                # region. Give the two D256 consumers their own scope so that their
                # pipeline cursors cannot capture locals from the persistent dV variant.
                self._consume_split_dv(
                    warp_idx,
                    tidx,
                    cta_rank,
                    total_iters,
                    dgrid,
                    tCt,
                    sPT,
                    sL,
                    sD,
                    mL,
                    mDelta,
                    mdK,
                    mdV,
                    bz,
                    kvh,
                    kv_bh,
                    my_k_base,
                    pipe_st,
                    pipe_dpt,
                    pipe_dv,
                    pipe_dv1,
                    pipe_dk,
                    pipe_pt_done,
                    pipe_ds_done,
                    pt_full_u32,
                    dst_full_u32,
                    epi0_u32,
                    epi1_u32,
                )
            self._free_tmem(tmem, tmem_base)

        @_cute.jit
        def _consume_split_dv(
            self,
            warp_idx,
            tidx,
            cta_rank,
            total_iters,
            dgrid,
            tCt,
            sPT,
            sL,
            sD,
            mL,
            mDelta,
            mdK,
            mdV,
            bz,
            kvh,
            kv_bh,
            my_k_base,
            pipe_st,
            pipe_dpt,
            pipe_dv,
            pipe_dv1,
            pipe_dk,
            pipe_pt_done,
            pipe_ds_done,
            pt_full_u32,
            dst_full_u32,
            epi0_u32,
            epi1_u32,
        ):
            if warp_idx < _I32(8):
                _reg_inc(self.reg_wg0)
                hid = warp_idx >> _I32(2)
                t_wg, my_bar = tidx - (hid << _I32(7)), _U32(2) + _U32(hid)
                c_half, c32_b = hid * _I32(64), hid << _I32(1)
                st_c, dpt_c, ptd_c, dsd_c, dv1_c, dk_c = _cs(1), _cs(1), _cs(1), _cs(1), _cs(1), _cs(1)
                t2r = _Tmem.make(tCt, self.bn_cta, 32, _tcgen05.Repetition.x32, t_wg)
                tmp, ds_pk = _make_rmem(t2r.tDc.shape, 2)
                accs = _make_rmem(t2r.tDc.shape, 2, _F32(0.0))
                sE_h, sP_r, sP_sw = _smem_row_ptrs(sPT, hid, t2r.row_loc)
                my_k, sc_l2 = my_k_base + t2r.row_loc, _F32(self.scale_log2e)
                seq_q_eff = _sel_lt_s32(my_k, _I32(self.seq_len_k), _I32(self.seq_len_q), _I32(0))
                k_sub = my_k - _I32(self.causal_offset)
                tST_2d, tDPT_2d = _t2d(tCt, 0), _t2d(tCt, 1)

                for idx in _cutlass.range(0, total_iters):
                    qt, _, q_bh, _ = dgrid.coords(idx)
                    q_base = qt * _I32(self.bm_tile)
                    _dkv_load_sl_sd(t_wg, q_base, c_half, self.seq_len_q, q_bh, mL, mDelta, sL, sD)
                    _bar_sync_128(my_bar)
                    pipe_st.consumer_wait(st_c)
                    mask = self._needs_mask_k(my_k_base, q_base)
                    for c32 in _cutlass.range_constexpr(2):
                        t2r.load(tST_2d, c32_b + _I32(c32), tmp)
                        if _cutlass.const_expr(c32 == 1):
                            st_c = _rel(pipe_st, st_c)
                        c_off = c_half + _I32(c32 * 32)
                        if mask == _I32(0):
                            _dkv_exp2(tmp, sL, c_off, sc_l2, 0, 32)
                        else:
                            _dkv_exp2_masked(tmp, sL, q_base, c_off, seq_q_eff, k_sub, self.causal, sc_l2, 0, 32)
                        if _cutlass.const_expr(c32 == 0):
                            if idx >= _I32(1):
                                dsd_c = _wait_rel(pipe_ds_done, dsd_c)
                        _sts_bf16(sP_r, sP_sw, tmp, 4, off=c32 * 4)
                    _cute.arch.fence_view_async_shared()
                    _bar_sync_128(my_bar)
                    if t_wg == _I32(0):
                        _mbar_arrive_leader(pt_full_u32, cta_rank)
                    pipe_dpt.consumer_wait(dpt_c)
                    for c32b in _cutlass.range_constexpr(2):
                        t2r.load(tDPT_2d, c32_b + _I32(c32b), tmp)
                        if _cutlass.const_expr(c32b == 1):
                            dpt_c = _rel(pipe_dpt, dpt_c)
                        _dkv_pack_ds32(ds_pk, tmp, sD, sP_r, sP_sw, c_half + _I32(c32b * 32), c32b)
                    ptd_c = _wait_rel(pipe_pt_done, ptd_c)
                    _sts_f32(sP_r, sP_sw, ds_pk, 8)
                    _cute.arch.fence_view_async_shared()
                    _bar_sync_128(my_bar)
                    if t_wg == _I32(0):
                        _mbar_arrive_leader(dst_full_u32, cta_rank)
                    pipe_dv1.consumer_wait(dv1_c)
                    for v32 in _cutlass.range_constexpr(2):
                        t2r.load(tDPT_2d, c32_b + _I32(v32), tmp)
                        if _cutlass.const_expr(v32 == 1):
                            dv1_c = _rel(pipe_dv1, dv1_c)
                        _rmem_add(accs[v32], tmp, 32)

                if total_iters > _I32(0):
                    dsd_c = _wait_rel(pipe_ds_done, dsd_c)
                epi_v = self._epi_kv(
                    sE_h, sP_r, sP_sw, my_bar, mdV, bz, kvh, kv_bh, my_k_base, t_wg, is_v=True, eb=self.epi_eb
                )
                if _cutlass.const_expr(not self.use_atomic):
                    epi_v.flush_m2_v1(accs, c_half, False)
                else:
                    if total_iters > _I32(0):
                        epi_v.flush_m2_v1(accs, c_half, True)
                if t_wg == _I32(0):
                    _mbar_arrive_local(epi0_u32)
                _mw_dkv_epi_dk(epi1_u32, _U32(0))
                epi_k = self._epi_kv(sE_h, sP_r, sP_sw, my_bar, mdK, bz, kvh, kv_bh, my_k_base, t_wg, eb=self.epi_eb)
                sc_f = _F32(self.scale_f)
                if total_iters == _I32(0):
                    if _cutlass.const_expr(not self.use_atomic):
                        for dh_z in _cutlass.range_constexpr(self.num_dk_halves):
                            if (hid == _I32(0)) | _cutlass.const_expr(self.dk_valid_halves[dh_z] > 64):
                                epi_k.zero_rows(_I64(dh_z * 128) + _I64(c_half) + epi_k.c8_col)
                else:
                    pipe_dk.consumer_wait(dk_c)
                    for dh in _cutlass.range_constexpr(self.num_dk_halves):
                        if (hid == _I32(0)) | _cutlass.const_expr(self.dk_valid_halves[dh] > 64):
                            epi_k.drain_dk_m2(
                                t2r, _t2d(tCt, 2 + dh), c32_b, tmp, dh * 128, c_half, sc_f, self.use_atomic
                            )
                    dk_c = _rel(pipe_dk, dk_c)

            else:
                if _cutlass.const_expr(self.num_dv_wgs == 2):
                    _reg_inc(self.reg_wg2)
                    w2_t, w2_bar, dv_c = tidx - _I32(256), _U32(4), _cs(1)
                    t2r = _Tmem.make(tCt, self.bn_cta, 16, _tcgen05.Repetition.x16, w2_t, stage=1)
                    dv_tmp = _cute.make_rmem_tensor(t2r.tDc.shape, _F32)
                    accs = _make_rmem(t2r.tDc.shape, 8, _F32(0.0))
                    tDV0_2d = _t2d(tCt, 0)
                    for _ in _cutlass.range(0, total_iters):
                        pipe_dv.consumer_wait(dv_c)
                        for v16 in _cutlass.range_constexpr(8):
                            t2r.load(tDV0_2d, v16, dv_tmp)
                            if _cutlass.const_expr(v16 == 7):
                                dv_c = _rel(pipe_dv, dv_c)
                            _rmem_add(accs[v16], dv_tmp, 16)
                    _mw_dkv_epi_dv2(epi0_u32, _U32(0))
                    sE_b, sE_r, sE_sw = _smem_row_ptrs(sPT, _I32(0), t2r.row_loc)
                    epi_v = self._epi_kv(
                        sE_b, sE_r, sE_sw, w2_bar, mdV, bz, kvh, kv_bh, my_k_base, w2_t, is_v=True, eb=self.epi_eb
                    )
                    if _cutlass.const_expr(not self.use_atomic):
                        epi_v.flush_m2_v0(accs, False)
                    else:
                        if total_iters > _I32(0):
                            epi_v.flush_m2_v0(accs, True)
                    if w2_t == _I32(0):
                        _mbar_arrive_local(epi1_u32)

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            mdK: _cute.Tensor,
            mdV: _cute.Tensor,
        ):
            mk0, mk1 = _make_mma_pair((self.bn_tile, self.bm_tile), self.cta_group, _MAJOR_MODE.K)
            mmn0, mmn1 = _make_mma_pair((self.bn_tile, self.bm_tile), self.cta_group, _MAJOR_MODE.MN)
            tiler, cl = (self.bn_tile, self.bm_tile, self.bk), _cute.make_layout((self.cluster_m, 1, 1, 1)).shape
            op = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            sK_l, ak, gk = _smem_tma(op, "a", mK, self.pk, mk0, tiler, self.num_k_qk, cl)
            sV_l, av, gv = _smem_tma(op, "a", mV, self.pk, mk0, tiler, self.num_k_v, cl)
            sQdOk_l, aqk, gqk = _smem_tma(op, "b", mQ, self.pk, mk0, tiler, self.num_qdo_k_bufs, cl)
            adok, gdok = _tma_b(op, permute_tensor(mdO, self.pk), sQdOk_l, tiler, mk0, cl)
            sQdOm_l, adom, gdom = _smem_tma(op, "b", mdO, self.pm, mmn0, tiler, self.qdo_mn_stages, cl)
            mQm = permute_tensor(mQ, self.pm)
            aqm, gqm = _tma_b(op, mQm, sQdOm_l, tiler, mmn0, cl)
            sPT_l = _sm100_helpers.make_smem_layout_a(mmn0, tiler, _BF16, 2)
            sdST_l = _sm100_helpers.make_smem_layout_a(mmn0, tiler, _BF16, 2)
            if _cutlass.const_expr(self.use_mn64):
                m64_0, m64_1, sQ64_l, aq64, gq64 = _make_mn64_tma(
                    op, mQm, self.bn_tile, self.num_qmn64_bufs, self.cta_group, cl
                )
            else:
                m64_0, m64_1, sQ64_l, aq64, gq64 = mmn0, mmn1, sQdOm_l, aqm, gqm
            self.kernel(
                mk0,
                mk1,
                mmn0,
                mmn1,
                m64_0,
                m64_1,
                ak,
                gk,
                av,
                gv,
                aqk,
                gqk,
                adok,
                gdok,
                adom,
                gdom,
                aqm,
                gqm,
                aq64,
                gq64,
                mL,
                mDelta,
                mdK,
                mdV,
                sK_l,
                sV_l,
                sQdOk_l,
                sQdOm_l,
                sQ64_l,
                sPT_l,
                sdST_l,
            ).launch(
                grid=(self.num_k_tiles * self.h_grid * 2, 1, self.batch),
                block=(self.num_threads, 1, 1),
                cluster=(self.cluster_m, 1, 1),
                min_blocks_per_mp=1,
                stream=stream,
            )

    class CuteFa4BwdDKVAtomicKernel(CuteFa4BwdDKVKernel):
        """``g_splits > 1`` packed FP32-aliased atomic variant of :class:`CuteFa4BwdDKVKernel`."""

        @_cute.jit
        def __call__(
            self,
            stream: _cuda_drv.CUstream,
            mQ: _cute.Tensor,
            mK: _cute.Tensor,
            mV: _cute.Tensor,
            mdO: _cute.Tensor,
            mL: _cute.Tensor,
            mDelta: _cute.Tensor,
            _mdKV_in: _cute.Tensor,
            mdKV: _cute.Tensor,
        ):
            CuteFa4BwdDKVKernel.__call__(self, stream, mQ, mK, mV, mdO, mL, mDelta, mdKV, mdKV)

else:  # pragma: no cover
    CuteFa4FwdKernel = CuteFa4BwdDQKernel = CuteFa4BwdDKVKernel = CuteFa4BwdDKVAtomicKernel = None


# =============================================================================
# Public JAX Entrypoints + Custom VJP (Saves LSE, Zero Forward Recomputation!)
# =============================================================================


_CFG_KEYS = (
    "batch num_heads num_kv_heads seq_len_q seq_len_k head_dim_qk head_dim_v softmax_scale causal causal_offset is_bshd"
).split()


def _fa4_meta(q, k, v, softmax_scale, causal, causal_offset, is_bshd):
    dv = int(v.shape[-1])
    if is_bshd:
        b, sq, h, dk = map(int, q.shape)
        _, sk, hk, _ = map(int, k.shape)
        shapes = ((b * sq, h, dk), (b * sk, hk, dk), (b * sk, hk, dv), (b * sq, h, dv), (b * h, sq))
        o_4d = (b, sq, h, dv)
    else:
        b, h, sq, dk = map(int, q.shape)
        _, hk, sk, _ = map(int, k.shape)
        shapes = ((b * h, sq, dk), (b * hk, sk, dk), (b * hk, sk, dv), (b * h, sq, dv), (b * h, sq))
        o_4d = (b, h, sq, dv)
    vals = (b, h, hk, sq, sk, dk, dv, float(softmax_scale), bool(causal), int(causal_offset), bool(is_bshd))
    return dict(zip(_CFG_KEYS, vals, strict=True)), vals[:7], shapes, o_4d


def _build_fa4_ffi(kind, kernel, cfg, in_specs, out_specs, *, extra="", aliases=None):
    require_cutlass_sm100(require_tcgen05=True)
    tag = (
        f"{kind}_{'bshd' if cfg['is_bshd'] else 'bhtd'}_b{cfg['batch']}_h{cfg['num_heads']}_{cfg['num_kv_heads']}"
        f"_q{cfg['seq_len_q']}_k{cfg['seq_len_k']}_d{cfg['head_dim_qk']}_{cfg['head_dim_v']}"
        f"_c{int(cfg['causal'])}_o{cfg['causal_offset']}{extra}_s{round(float(cfg['softmax_scale']), 8)}"
    )
    return build_cute_tvm_ffi_call(
        kernel, in_specs=in_specs, out_specs=out_specs, tag=tag, prefix="ejkernel_cute_fa4", input_output_aliases=aliases
    )


def _fa4_fwd_raw(q, k, v, *, softmax_scale, causal, causal_offset, is_bshd, use_2q_pingpong=None):
    cfg, _, (q_s, k_s, v_s, o_s, l_s), o_4d = _fa4_meta(q, k, v, softmax_scale, causal, causal_offset, is_bshd)
    kernel, sds = CuteFa4FwdKernel(use_2q_pingpong=use_2q_pingpong, **cfg), jax.ShapeDtypeStruct
    in_sp = tuple(sds(s, q.dtype) for s in (q_s, k_s, v_s))
    out_sp = (sds(o_s, q.dtype), sds(l_s, jnp.float32))
    ffi = _build_fa4_ffi("fwd", kernel, cfg, in_sp, out_sp, extra="_2q" if kernel.use_2q_pingpong else "")
    o_3d, l_2d = ffi(jnp.reshape(q, q_s), jnp.reshape(k, k_s), jnp.reshape(v, v_s))
    return jnp.reshape(o_3d, o_4d), l_2d


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _sm100_fa4_core(
    q: jax.Array, k: jax.Array, v: jax.Array, softmax_scale: float, causal: bool, causal_offset: int, is_bshd: bool
) -> jax.Array:
    o, _ = _fa4_fwd_raw(
        q, k, v, softmax_scale=softmax_scale, causal=causal, causal_offset=causal_offset, is_bshd=is_bshd
    )
    return o


def _sm100_fa4_fwd_vjp(q, k, v, softmax_scale, causal, causal_offset, is_bshd):
    o, lse = _fa4_fwd_raw(
        q, k, v, softmax_scale=softmax_scale, causal=causal, causal_offset=causal_offset, is_bshd=is_bshd
    )
    o = jax.ad_checkpoint.checkpoint_name(o, "attn_fwd_out")
    lse = jax.ad_checkpoint.checkpoint_name(lse, "attn_fwd_lse")
    return o, (q, k, v, o, lse)


def _sm100_fa4_bwd_vjp(softmax_scale, causal, causal_offset, is_bshd, residual, d_out):
    q, k, v, o, lse = residual
    cfg, (b, h, hk, sq, sk, dk, dv), (q_s, k_s, v_s, do_s, l_s), _ = _fa4_meta(
        q, k, v, softmax_scale, causal, causal_offset, is_bshd
    )
    delta_3d = jnp.sum(o.astype(jnp.float32) * d_out.astype(jnp.float32), axis=-1)
    delta_2d = jnp.reshape(jnp.transpose(delta_3d, (0, 2, 1)) if is_bshd else delta_3d, (b * h, sq))
    q_3d, k_3d, v_3d, do_3d = jnp.reshape(q, q_s), jnp.reshape(k, k_s), jnp.reshape(v, v_s), jnp.reshape(d_out, do_s)
    sds = jax.ShapeDtypeStruct
    base_in = (*(sds(s, q.dtype) for s in (q_s, k_s, v_s, do_s)), sds(l_s, jnp.float32), sds(l_s, jnp.float32))
    (dq_3d,) = _build_fa4_ffi("bwd_dq", CuteFa4BwdDQKernel(**cfg), cfg, base_in, (sds(q_s, q.dtype),))(
        q_3d, k_3d, v_3d, do_3d, lse, delta_2d
    )
    gqa, g_splits = h // hk, 1
    if dk == 256 and dv == 256 and b * ((sk + 255) // 256) * hk < 512:
        # Two writers add to a zeroed FP32 slot in either order. With three
        # or more, CTA scheduling changes the rounding of the partial sums.
        g_splits = 2 if gqa % 2 == 0 else 1
    if g_splits > 1:
        k_elems = b * sk * hk * dk
        dkv_sp = sds((k_elems + b * sk * hk * dv,), jnp.float32)
        dkv_k = CuteFa4BwdDKVAtomicKernel(g_splits=g_splits, **cfg)
        (dkv_f32,) = _build_fa4_ffi(
            "bwd_dkv", dkv_k, cfg, (*base_in, dkv_sp), (dkv_sp,), extra=f"_gs{g_splits}", aliases={6: 0}
        )(q_3d, k_3d, v_3d, do_3d, lse, delta_2d, jnp.zeros(dkv_sp.shape, dtype=jnp.float32))
        dk_3d, dv_3d = (
            jnp.reshape(dkv_f32[:k_elems], k_s).astype(q.dtype),
            jnp.reshape(dkv_f32[k_elems:], v_s).astype(q.dtype),
        )
    else:
        dkv_out = (sds(k_s, q.dtype), sds(v_s, q.dtype))
        dk_3d, dv_3d = _build_fa4_ffi("bwd_dkv", CuteFa4BwdDKVKernel(g_splits=1, **cfg), cfg, base_in, dkv_out)(
            q_3d, k_3d, v_3d, do_3d, lse, delta_2d
        )
    return jnp.reshape(dq_3d, q.shape), jnp.reshape(dk_3d, k.shape), jnp.reshape(dv_3d, v.shape)


_sm100_fa4_core.defvjp(_sm100_fa4_fwd_vjp, _sm100_fa4_bwd_vjp)


def sm100_fa4_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    softmax_scale: float | None = None,
    causal: bool = False,
    layout: str = "bshd",
    causal_offset: int | None = None,
) -> jax.Array:
    """Differentiable Blackwell SM100 2-CTA ``tcgen05`` FlashAttention-4 (BSHD or BHTD)."""
    is_bshd = layout.lower() in ("bshd", "bthd")
    _, (b, _, _, sq, sk, dk, _), _, _ = _fa4_meta(query, key, value, 1.0, causal, 0, is_bshd)
    eff_scale = float(softmax_scale) if softmax_scale is not None else float(1.0 / math.sqrt(dk))
    eff_off = (sk - sq if is_bshd else 0) if causal_offset is None else int(causal_offset)
    if is_bshd and b > 1 and ((sq % 256) != 0 or (sk % 256) != 0):
        q_t, k_t, v_t = (jnp.transpose(x, (0, 2, 1, 3)) for x in (query, key, value))
        return jnp.transpose(_sm100_fa4_core(q_t, k_t, v_t, eff_scale, bool(causal), eff_off, False), (0, 2, 1, 3))
    return _sm100_fa4_core(query, key, value, eff_scale, bool(causal), eff_off, is_bshd)


__all__ = (
    "CuteFa4BwdDKVAtomicKernel",
    "CuteFa4BwdDKVKernel",
    "CuteFa4BwdDQKernel",
    "CuteFa4FwdKernel",
    "has_blackwell_cute_fa4_support",
    "is_cute_fa4_eligible",
    "sm100_fa4_attention",
)
