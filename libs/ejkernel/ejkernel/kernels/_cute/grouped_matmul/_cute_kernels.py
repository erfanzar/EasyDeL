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

"""Blackwell SM100+ CUTLASS CuTe DSL persistent grouped GEMM and fused-epilogue kernels.

Note:
    Intentionally omits ``from __future__ import annotations`` so CuTe DSL
    ``@cute.struct``, ``@cute.jit``, and ``@cute.kernel`` inspect live type
    objects at decoration and compilation time.
"""

import functools
import inspect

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
    has_blackwell_cute_support,
    make_mma_op_bf16,
    make_sw128_k_layout,
    operand_major_mode,
    permute_tensor,
    resolve_reg_alloc_fns,
    resolve_tma_ab_makers,
)

_CUTE_EPILOGUE_FUSE_ACTS = {None: 0, "relu2": 1, "silu": 2, "gelu": 3}
_CUTE_SUPPORTED_FUSE_ACTS = {None: 0, "relu2": 1, "silu": 2, "gelu": 3, "swiglu": 4, "geglu": 5}
_ALL_KNOWN_FUSE_ACTS = frozenset({"relu2", "silu", "gelu", "swiglu", "geglu"})
_GATED_FUSE_ACTS = frozenset({"swiglu", "geglu"})
_MAX_PACKED_DIM = 4095 * 128


def _next_pow2(val):
    return 1 if val <= 1 else 1 << (int(val) - 1).bit_length()


def _normalize_cute_fuse_act(fuse_act):
    if fuse_act is None:
        return None, 0, False
    name = str(fuse_act).strip().lower()
    if name not in _ALL_KNOWN_FUSE_ACTS:
        raise ValueError(f"Unsupported fuse_act={fuse_act!r}; expected one of None or {sorted(_ALL_KNOWN_FUSE_ACTS)}.")
    return name, _CUTE_SUPPORTED_FUSE_ACTS.get(name, -1), name in _GATED_FUSE_ACTS


def _normalize_dh_act_bwd(dh_act_bwd):
    if dh_act_bwd is None:
        return None, 0
    if str(dh_act_bwd).strip().lower() == "relu2":
        return "relu2", 1
    raise ValueError(f"Unsupported dh_act_bwd={dh_act_bwd!r}; expected None or 'relu2'.")


def has_blackwell_cute_gmm_support():
    """Return True when Blackwell SM100/SM103 CuTe DSL ``tcgen05`` grouped GEMM is available."""
    return has_blackwell_cute_support(require_tcgen05=True)


def is_cute_grouped_matmul_eligible(m, k, n, num_groups, group_sizes_len, lhs_dtype, rhs_dtype, out_dtype, **opts):
    """Return True when the native Blackwell SM100+ CuTe grouped matmul fast path supports the problem."""
    fuse_act, prec = opts.get("fuse_act"), opts.get("precision", jax.lax.Precision.DEFAULT)
    if (
        not has_blackwell_cute_gmm_support()
        or bool(opts.get("interpret", False))
        or opts.get("existing_out") is not None
        or opts.get("group_offset") is not None
        or prec not in (None, jax.lax.Precision.DEFAULT)
    ):
        return False
    try:
        bf16 = jnp.dtype(jnp.bfloat16)
        if any(jnp.dtype(d) != bf16 for d in (lhs_dtype, rhs_dtype, out_dtype)):
            return False
    except Exception:
        return False
    mi, ki, ni, gi, gl = int(m), int(k), int(n), int(num_groups), int(group_sizes_len)
    if not (128 <= mi < (1 << 31) and 128 <= ki <= _MAX_PACKED_DIM and 128 <= ni <= _MAX_PACKED_DIM):
        return False
    if (ki % 64) or (ni % 64) or not (1 <= gi <= 65535) or gl < gi:
        return False
    # Large routed batches can still have few rows per expert. Falling back to
    # XLA for those can expand a ragged dot to [groups, rows, width] scratch.
    if opts.get("require_large_m", False) and mi < 4096:
        return False
    if fuse_act is not None:
        name = str(fuse_act).strip().lower()
        return name in _CUTE_SUPPORTED_FUSE_ACTS and (name not in _GATED_FUSE_ACTS or (ni % 2) == 0)
    return True


def _act_elem_ptx(act_mode: int, src: str, dst: str) -> str:
    if act_mode == 1:
        return f"  max.f32 {dst},{src},0f00000000; mul.rn.f32 {dst},{dst},{dst};"
    if act_mode == 2:
        return (
            f"  mul.rn.f32 t,{src},0fBFB8AA3B; ex2.approx.ftz.f32 t,t; add.rn.f32 t,t,0f3F800000;"
            f" rcp.approx.ftz.f32 t,t; mul.rn.f32 {dst},{src},t;"
        )
    if act_mode == 3:
        return (
            f"  mul.rn.f32 x2,{src},{src}; fma.rn.f32 u,0f3D372713,x2,0f3F800000; mul.rn.f32 u,u,{src};"
            f" mul.rn.f32 u,u,0f3F4C422A; tanh.approx.f32 u,u; mul.rn.f32 hx,{src},0f3F000000;"
            f" fma.rn.f32 {dst},hx,u,hx;"
        )
    raise ValueError(f"Unsupported act_mode: {act_mode}")


def _build_cvt8_ptx_body(act_mode: int) -> str:
    if act_mode == 0:
        return (
            "{\n  .reg .b32 p0,p1,p2,p3;\n"
            "  cvt.rn.bf16x2.f32 p0,$2,$1; cvt.rn.bf16x2.f32 p1,$4,$3;\n"
            "  cvt.rn.bf16x2.f32 p2,$6,$5; cvt.rn.bf16x2.f32 p3,$8,$7;\n"
            "  st.shared::cta.v4.u32 [$0], {p0,p1,p2,p3};\n}"
        )
    extra = ",t" if act_mode == 2 else (",x2,u,hx" if act_mode == 3 else "")
    lines = [f"{{\n  .reg .f32 a0,a1,a2,a3,a4,a5,a6,a7{extra}; .reg .b32 p0,p1,p2,p3;"]
    lines.extend(_act_elem_ptx(act_mode, f"${i + 1}", f"a{i}") for i in range(8))
    lines.append(
        "  cvt.rn.bf16x2.f32 p0,a1,a0; cvt.rn.bf16x2.f32 p1,a3,a2;\n"
        "  cvt.rn.bf16x2.f32 p2,a5,a4; cvt.rn.bf16x2.f32 p3,a7,a6;\n"
        "  st.shared::cta.v4.u32 [$0], {p0,p1,p2,p3};\n}"
    )
    return "\n".join(lines)


def _build_cvt2_pack_f32_ptx_body(act_mode: int) -> str:
    if act_mode == 0:
        return "{\n  .reg .b32 o0; cvt.rn.bf16x2.f32 o0,$2,$1; mov.b32 $0,o0;\n}"
    extra = ",t" if act_mode == 2 else (",x2,u,hx" if act_mode == 3 else "")
    a0, a1 = _act_elem_ptx(act_mode, "$1", "a0"), _act_elem_ptx(act_mode, "$2", "a1")
    return f"{{\n  .reg .f32 a0,a1{extra}; .reg .b32 o0;\n{a0}\n{a1}\n  cvt.rn.bf16x2.f32 o0,a1,a0; mov.b32 $0,o0;\n}}"


def _build_gated_act_ptx(is_swiglu: bool, is_bwd: bool) -> str:
    if not is_bwd:
        am = 2 if is_swiglu else 3
        lines = [
            "{\n  .reg .b32 g0,g1,g2,g3,u0,u1,u2,u3,t0,t1; .reg .f32 fg,fu,t,x2,u,hx,o0,o1;",
            "  ld.global.nc.v4.b32 {g0,g1,g2,g3},[$0]; ld.global.nc.v4.b32 {u0,u1,u2,u3},[$1];",
        ]
        for i in range(4):
            for oreg, op in (("o0", "shl.b32 {t},{r},16;"), ("o1", "and.b32 {t},{r},0xffff0000;")):
                lines.append(
                    f"  {op.format(t='t0', r=f'g{i}')} mov.b32 fg,t0; {op.format(t='t1', r=f'u{i}')} mov.b32 fu,t1;\n"
                    f"{_act_elem_ptx(am, 'fg', oreg)} mul.rn.f32 {oreg},{oreg},fu;"
                )
            lines.append(f"  cvt.rn.bf16x2.f32 g{i},o1,o0;")
        return "\n".join((*lines, "  st.global.v4.b32 [$2], {g0,g1,g2,g3};\n}"))
    fregs = (
        "fg,fu,fd,s,om_s,sg,dg0,dg1,du0,du1,tmp"
        if is_swiglu
        else "fg,fu,fd,fg2,inner,th,th2,sech2,op_th,h_op_th,gelu_g,d_in,d_gelu,dg0,dg1,du0,du1,tmp"
    )
    lines = [
        f"{{\n  .reg .b32 g0,g1,g2,g3,u0,u1,u2,u3,d0,d1,d2,d3,t0,t1,t2; .reg .f32 {fregs};",
        "  ld.global.nc.v4.b32 {g0,g1,g2,g3},[$0];\n"
        "  ld.global.nc.v4.b32 {u0,u1,u2,u3},[$1]; ld.global.nc.v4.b32 {d0,d1,d2,d3},[$2];",
    ]
    body_s = (
        "  mul.rn.f32 tmp,fg,0fBFB8AA3B; ex2.approx.ftz.f32 tmp,tmp; add.rn.f32 tmp,tmp,0f3F800000;"
        " rcp.approx.ftz.f32 s,tmp; sub.rn.f32 om_s,0f3F800000,s; fma.rn.f32 tmp,fg,om_s,0f3F800000;"
        " mul.rn.f32 tmp,s,tmp; mul.rn.f32 dg{h},fd,fu; mul.rn.f32 dg{h},dg{h},tmp;"
        " mul.rn.f32 sg,fg,s; mul.rn.f32 du{h},fd,sg;"
        if is_swiglu
        else "  mul.rn.f32 fg2,fg,fg; fma.rn.f32 inner,0f3D372713,fg2,0f3F800000; mul.rn.f32 inner,inner,fg;"
        " mul.rn.f32 inner,inner,0f3F4C422A; tanh.approx.f32 th,inner; add.rn.f32 op_th,0f3F800000,th;"
        " mul.rn.f32 h_op_th,0f3F000000,op_th; mul.rn.f32 gelu_g,fg,h_op_th; mul.rn.f32 du{h},fd,gelu_g;"
        " mul.rn.f32 th2,th,th; sub.rn.f32 sech2,0f3F800000,th2; fma.rn.f32 d_in,0f3E095D4F,fg2,0f3F800000;"
        " mul.rn.f32 d_in,d_in,0f3F4C422A; mul.rn.f32 tmp,0f3F000000,fg; mul.rn.f32 tmp,tmp,sech2;"
        " fma.rn.f32 d_gelu,tmp,d_in,h_op_th; mul.rn.f32 dg{h},fd,fu; mul.rn.f32 dg{h},dg{h},d_gelu;"
    )
    for i in range(4):
        for h_i, op in ((0, "shl.b32 {t},{r},16;"), (1, "and.b32 {t},{r},0xffff0000;")):
            lines.append(
                f"  {op.format(t='t0', r=f'g{i}')} mov.b32 fg,t0; {op.format(t='t1', r=f'u{i}')} mov.b32 fu,t1;"
                f" {op.format(t='t2', r=f'd{i}')} mov.b32 fd,t2;\n{body_s.format(h=h_i)}"
            )
        lines.append(f"  cvt.rn.bf16x2.f32 g{i},dg1,dg0; cvt.rn.bf16x2.f32 u{i},du1,du0;")
    return "\n".join((*lines, "  st.global.v4.b32 [$3], {g0,g1,g2,g3}; st.global.v4.b32 [$4], {u0,u1,u2,u3};\n}"))


def _scale_bf16x8_ptx(p: str, w: str) -> list[str]:
    return [
        f"  shl.b32 t0,{p}{j},16; mov.b32 f0,t0; mul.rn.f32 f0,f0,{w};\n"
        f"  and.b32 t1,{p}{j},0xffff0000; mov.b32 f1,t1; mul.rn.f32 f1,f1,{w}; cvt.rn.bf16x2.f32 o{j},f1,f0;"
        for j in range(4)
    ]


def _build_ldg128_sts_scale_stg_ptx(num_rows: int) -> str:
    if num_rows == 1:
        b = [
            "{\n  .reg .b32 h0,h1,h2,h3,t0,t1,o0,o1,o2,o3; .reg .f32 f0,f1;",
            "  ld.global.cs.v4.b32 {h0,h1,h2,h3},[$0]; st.shared::cta.v4.b32 [$1],{h0,h1,h2,h3};",
            *_scale_bf16x8_ptx("h", "$3"),
            "  st.global.cs.v4.b32 [$2], {o0,o1,o2,o3};\n}",
        ]
        return "\n".join(b)
    lines = [
        "{\n  .reg .u64 ha1,ha2,ha3,hsa; .reg .u32 sa; .reg .f32 f0,f1;",
        "  .reg .b32 a0,a1,a2,a3,b0,b1,b2,b3,c0,c1,c2,c3,d0,d1,d2,d3,t0,t1,o0,o1,o2,o3;",
        "  add.u64 ha1,$0,$2; add.u64 ha2,ha1,$2; add.u64 ha3,ha2,$2;",
        "  ld.global.cs.v4.b32 {a0,a1,a2,a3},[$0]; ld.global.cs.v4.b32 {b0,b1,b2,b3},[ha1];",
        "  ld.global.cs.v4.b32 {c0,c1,c2,c3},[ha2]; ld.global.cs.v4.b32 {d0,d1,d2,d3},[ha3];",
        "  mov.u32 sa,$3; mov.u64 hsa,$1;",
    ]
    for row_i, p in enumerate(("a", "b", "c", "d")):
        if row_i > 0:
            lines.append("  add.u32 sa,sa,2048; add.u64 hsa,hsa,$2;")
        lines += [
            f"  st.shared::cta.v4.b32 [sa], {{{p}0,{p}1,{p}2,{p}3}};",
            *_scale_bf16x8_ptx(p, f"${4 + row_i}"),
            "  st.global.cs.v4.b32 [hsa], {o0,o1,o2,o3};",
        ]
    return "\n".join((*lines, "}"))


def _build_fused_down_bwd_8_ptx_body(relu2_bwd: bool) -> str:
    fregs = "fh0,fh1,d0,d1,acc,w2,r0,r1" if relu2_bwd else "fh0,fh1,d0,d1,acc"
    lines = [
        f"{{\n  .reg .b32 h0,h1,h2,h3,t0,t1,o0,o1,o2,o3; .reg .f32 {fregs};",
        "  mov.f32 acc,$2; ld.shared::cta.v4.b32 {h0,h1,h2,h3},[$1];",
    ]
    if relu2_bwd:
        lines.append("  mul.rn.f32 w2,$3,0f40000000;")
    for i in range(4):
        u_lo, u_hi = 4 + 2 * i, 5 + 2 * i
        lines.append(
            f"  shl.b32 t0,h{i},16; mov.b32 fh0,t0; and.b32 t1,h{i},0xffff0000; mov.b32 fh1,t1;"
            f" fma.rn.f32 acc,${u_lo},fh0,acc; fma.rn.f32 acc,${u_hi},fh1,acc;"
        )
        if relu2_bwd:
            lines.append(
                f"  max.f32 r0,fh0,0f00000000; sqrt.approx.ftz.f32 r0,r0; mul.rn.f32 d0,${u_lo},w2; mul.rn.f32 d0,d0,r0;"
                f" max.f32 r1,fh1,0f00000000; sqrt.approx.ftz.f32 r1,r1; mul.rn.f32 d1,${u_hi},w2; mul.rn.f32 d1,d1,r1;"
            )
        else:
            lines.append(f"  mul.rn.f32 d0,${u_lo},$3; mul.rn.f32 d1,${u_hi},$3;")
        lines.append(f"  cvt.rn.bf16x2.f32 o{i},d1,d0;")
    lines.append("  st.shared::cta.v4.b32 [$1], {o0,o1,o2,o3}; mov.f32 $0,acc;\n}")
    return "\n".join(lines)


if _HAS_CUTLASS_TCGEN05:
    I32, U32, I64, F32, BF16 = _cutlass.Int32, _cutlass.Uint32, _cutlass.Int64, _cutlass.Float32, _cutlass.BFloat16
    F, T, CStream = F32, _cute.Tensor, _cuda_drv.CUstream
    _REG_INC, _REG_DEC = resolve_reg_alloc_fns()
    _MAKE_TMA_A, _MAKE_TMA_B = resolve_tma_ab_makers()
    _MAJOR_MODE = operand_major_mode()
    try:
        _PIPE_TMA_UMMA_HAS_MCAST_SIG = (
            "enable_multicast_signaling" in inspect.signature(_cu_pipe.PipelineTmaUmma.create).parameters
        )
    except Exception:
        _PIPE_TMA_UMMA_HAS_MCAST_SIG = False

    def _asm(res_ty, args, ptx, cstr, loc, ip, *, se=True):
        vals, d = [v.ir_value(loc=loc, ip=ip) for v in args], _mlir_llvm.AsmDialect.AD_ATT
        r = _mlir_llvm.inline_asm(
            res_ty, vals, ptx, cstr, has_side_effects=se, is_align_stack=False, asm_dialect=d, loc=loc, ip=ip
        )
        return getattr(r, "res", r)

    def _asm_i32(args, ptx, cstr, loc, ip, *, se=True):
        return I32(_asm(_mlir_ir.IntegerType.get_signless(32), args, ptx, cstr, loc, ip, se=se))

    def _asm_f32(args, ptx, cstr, loc, ip, *, se=True):
        return F(_asm(_mlir_ir.F32Type.get(), args, ptx, cstr, loc, ip, se=se))

    @functools.cache
    def _cvt8_sts128_op(act_mode: int):
        ptx = _build_cvt8_ptx_body(int(act_mode))

        @_dsl_user_op
        def _op(a: U32, f0: F, f1: F, f2: F, f3: F, f4: F, f5: F, f6: F, f7: F, *, loc=None, ip=None):
            _asm(None, (a, f0, f1, f2, f3, f4, f5, f6, f7), ptx, "r,f,f,f,f,f,f,f,f,~{memory}", loc, ip)

        return _op

    @functools.cache
    def _cvt2_pack_f32_op(act_mode: int):
        ptx = _build_cvt2_pack_f32_ptx_body(int(act_mode))

        @_dsl_user_op
        def _op(f0: F, f1: F, *, loc=None, ip=None) -> F:
            return _asm_f32((f0, f1), ptx, "=f,f,f", loc, ip, se=False)

        return _op

    @functools.cache
    def _gated_fwd8_op(is_swiglu: bool):
        ptx = _build_gated_act_ptx(bool(is_swiglu), False)

        @_dsl_user_op
        def _op(g: I64, u: I64, o: I64, *, loc=None, ip=None):
            _asm(None, (g, u, o), ptx, "l,l,l,~{memory}", loc, ip)

        return _op

    @functools.cache
    def _gated_bwd8_op(is_swiglu: bool):
        ptx = _build_gated_act_ptx(bool(is_swiglu), True)

        @_dsl_user_op
        def _op(g: I64, u: I64, d: I64, dg: I64, du: I64, *, loc=None, ip=None):
            _asm(None, (g, u, d, dg, du), ptx, "l,l,l,l,l,~{memory}", loc, ip)

        return _op

    @functools.cache
    def _fused_down_bwd_8_op(relu2_bwd: bool):
        ptx, cstr = _build_fused_down_bwd_8_ptx_body(bool(relu2_bwd)), "=f,r,f,f,f,f,f,f,f,f,f,f,~{memory}"

        @_dsl_user_op
        def _op(a: U32, d: F, w: F, u0: F, u1: F, u2: F, u3: F, u4: F, u5: F, u6: F, u7: F, *, loc=None, ip=None) -> F:
            return _asm_f32((a, d, w, u0, u1, u2, u3, u4, u5, u6, u7), ptx, cstr, loc, ip)

        return _op

    @functools.cache
    def _mbar_wait_op(label_tag: str):
        lbl = f"L_ejk_gmm_mw_{label_tag}"
        ptx = (
            f"{{\n  .reg .pred p_done;\n{lbl}:\n"
            f"  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p_done,[$0],$1,10000000;\n"
            f"  @!p_done bra {lbl};\n}}"
        )

        @_dsl_user_op
        def _op(mbar: U32, phase: U32, *, loc=None, ip=None):
            _asm(None, (mbar, phase), ptx, "r,r,~{memory}", loc, ip)

        return _op

    @functools.cache
    def _sched_bcast_op(cluster_size: int):
        n = int(cluster_size)
        if n == 1:
            ptx = (
                "{\n  .reg .b64 tok; st.shared::cta.s32 [$0],$2;\n"
                "  mbarrier.arrive.release.cta.shared::cta.b64 tok,[$1];\n}"
            )
        else:
            st_r = [f"  mapa.shared::cluster.u32 wp,$0,{r}; st.shared::cluster.s32 [wp],$2;" for r in range(1, n)]
            ar_r = [
                f"  mapa.shared::cluster.u32 mp,$1,{r};\n  mbarrier.arrive.release.cluster.shared::cluster.b64 _,[mp],1;"
                for r in range(1, n)
            ]
            body = [
                "{\n  .reg .u32 wp,mp; .reg .b64 tok; st.shared::cta.s32 [$0],$2;",
                *st_r,
                "  mbarrier.arrive.release.cluster.shared::cta.b64 tok,[$1];",
                *ar_r,
                "}",
            ]
            ptx = "\n".join(body)

        @_dsl_user_op
        def _op(sw: U32, fm: U32, wk: I32, *, loc=None, ip=None):
            _asm(None, (sw, fm, wk), ptx, "r,r,r,~{memory}", loc, ip)

        return _op

    @functools.cache
    def _mbar_arrive_op(mode: str):
        sem, rank = {
            "cta_relaxed": ("relaxed", None),
            "cta_release": ("release", None),
            "cta0_relaxed": ("relaxed", 0),
            "cta0_release": ("release", 0),
            "peer1_release": ("release", 1),
        }[mode]
        if rank is None:
            ptx = f"{{\n  .reg .b64 tok; mbarrier.arrive.{sem}.cta.shared::cta.b64 tok,[$0];\n}}"
        else:
            ptx = (
                f"{{\n  .reg .u32 m; mapa.shared::cluster.u32 m,$0,{rank};\n"
                f"  mbarrier.arrive.{sem}.cluster.shared::cluster.b64 _,[m],1;\n}}"
            )

        @_dsl_user_op
        def _op(mbar: U32, *, loc=None, ip=None):
            _asm(None, (mbar,), ptx, "r,~{memory}", loc, ip)

        return _op

    _PTX_LDG128_X1, _PTX_LDG128_X4 = _build_ldg128_sts_scale_stg_ptx(1), _build_ldg128_sts_scale_stg_ptx(4)
    _PTX_LDS_STG = (
        "{\n  .reg .u32 v0,v1,v2,v3; ld.shared::cta.v4.u32 {v0,v1,v2,v3},[$0];\n"
        "  st.global.v4.u32 [$1],{v0,v1,v2,v3};\n}"
    )
    _PTX_ARR_RANK = (
        "{\n  .reg .u32 p; mapa.shared::cluster.u32 p,$0,$1;\n"
        "  mbarrier.arrive.release.cluster.shared::cluster.b64 _,[p],1;\n}"
    )

    @_dsl_user_op
    def _min_i32(a: I32, b: I32, *, loc=None, ip=None) -> I32:
        return _asm_i32((a, b), "min.s32 $0,$1,$2;", "=r,r,r", loc, ip, se=False)

    @_dsl_user_op
    def _max_i32(a: I32, b: I32, *, loc=None, ip=None) -> I32:
        return _asm_i32((a, b), "max.s32 $0,$1,$2;", "=r,r,r", loc, ip, se=False)

    @_dsl_user_op
    def _st_shared_v4_f32(a: U32, p0: F, p1: F, p2: F, p3: F, *, loc=None, ip=None):
        _asm(None, (a, p0, p1, p2, p3), "st.shared::cta.v4.f32 [$0],{$1,$2,$3,$4};", "r,f,f,f,f,~{memory}", loc, ip)

    @_dsl_user_op
    def _lds128_stg128(s: U32, g: I64, *, loc=None, ip=None):
        _asm(None, (s, g), _PTX_LDS_STG, "r,l,~{memory}", loc, ip)

    @_dsl_user_op
    def _stg128_zero(g: I64, *, loc=None, ip=None):
        _asm(None, (g,), "{\n  .reg .u32 z; mov.u32 z,0; st.global.cs.v4.u32 [$0],{z,z,z,z};\n}", "l,~{memory}", loc, ip)

    @_dsl_user_op
    def _sts128_zero(s: U32, *, loc=None, ip=None):
        _asm(
            None, (s,), "{\n  .reg .u32 z; mov.u32 z,0; st.shared::cta.v4.u32 [$0],{z,z,z,z};\n}", "r,~{memory}", loc, ip
        )

    @_dsl_user_op
    def _atomic_add_u32(g: I64, *, loc=None, ip=None) -> I32:
        return _asm_i32((g,), "atom.global.add.u32 $0,[$1],1;", "=r,l,~{memory}", loc, ip)

    @_dsl_user_op
    def _ld_shared_s32(s: U32, *, loc=None, ip=None) -> I32:
        return _asm_i32((s,), "ld.shared::cta.s32 $0,[$1];", "=r,r,~{memory}", loc, ip)

    @_dsl_user_op
    def _mbar_init_cnt(m: U32, c: U32, *, loc=None, ip=None):
        _asm(None, (m, c), "mbarrier.init.shared::cta.b64 [$0],$1;", "r,r,~{memory}", loc, ip)

    @_dsl_user_op
    def _fence_mbar_init_cluster(*, loc=None, ip=None):
        _asm(None, (), "fence.mbarrier_init.release.cluster;", "~{memory}", loc, ip)

    @_dsl_user_op
    def _mbar_arrive_rank_release(m: U32, pr: U32, *, loc=None, ip=None):
        _asm(None, (m, pr), _PTX_ARR_RANK, "r,r,~{memory}", loc, ip)

    @_dsl_user_op
    def _ldg128_x1_sts_scale_stg(h: I64, s: U32, hs: I64, w: F, *, loc=None, ip=None):
        _asm(None, (h, s, hs, w), _PTX_LDG128_X1, "l,r,l,f,~{memory}", loc, ip)

    @_dsl_user_op
    def _ldg128_x4_sts_scale_stg(h: I64, hs: I64, st: I64, s: U32, w0: F, w1: F, w2: F, w3: F, *, loc=None, ip=None):
        _asm(None, (h, hs, st, s, w0, w1, w2, w3), _PTX_LDG128_X4, "l,l,l,r,f,f,f,f,~{memory}", loc, ip)

    class _CuteGmmBase:
        """Shared SM100+ tile config, prefix-sum scheduler, and persistent ``tcgen05`` kernel."""

        def __init__(self, *, is_drhs=False, is_down_bwd=False, **cfg):
            self.is_two_cta, self.cluster_n = bool(cfg.get("use_2cta", True)), int(cfg.get("cluster_n", 1))
            if self.cluster_n not in (1, 2) or (self.cluster_n > 1 and not self.is_two_cta):
                raise ValueError(f"Invalid cluster config: use_2cta={self.is_two_cta}, cluster_n={self.cluster_n}.")
            self.is_drhs, self.is_down_bwd = bool(is_drhs), bool(is_down_bwd)
            self.transpose_rhs = bool(cfg.get("transpose_rhs", False))
            self.dynamic_sched = bool(cfg.get("dynamic_sched", True))
            self.use_reg_reconfig = bool(cfg.get("use_reg_reconfig", False))
            self.prepack_epi = bool(cfg.get("prepack_epi", False)) and not self.is_down_bwd
            self.cta_group = _tcgen05.CtaGroup.TWO if self.is_two_cta else _tcgen05.CtaGroup.ONE
            self.cluster_m = 2 if self.is_two_cta else 1
            self.cluster_size = self.cluster_m * self.cluster_n
            self.num_clusters = max(1, int(cfg.get("num_sms", 148)) // self.cluster_size)
            self.grid_ctas, self.bm_cta = self.num_clusters * self.cluster_size, 128
            self.bm_tile, self.bn_tile, self.bk = (
                int(cfg.get("bm_tile", 256)),
                int(cfg.get("bn_tile", 192)),
                int(cfg.get("bk", 64)),
            )
            self.num_ab_stages, self.num_acc_stages = int(cfg.get("ab_stages", 6)), int(cfg.get("acc_stages", 2))
            self.panel_m, self.sched_stages, self.epi_n, self.epi_stages = int(cfg.get("panel_m", 8)), 8, 64, 2
            self.num_epi_sub, self.tmem_cols_used = self.bn_tile // self.epi_n, self.bn_tile * self.num_acc_stages
            self.tmem_alloc_cols = _next_pow2(self.tmem_cols_used)
            if self.tmem_alloc_cols > 512:
                raise ValueError(f"tmem_alloc_cols={self.tmem_alloc_cols} exceeds SM100 512-column TMEM limit.")
            self.epi_threads_cluster = 256 if self.is_two_cta else 128
            # The scheduler acquires the empty barrier before reusing a work-ID
            # slot. Release each consumer's reads, including those on peer CTAs.
            self.sched_empty_mode = "cta0_release" if self.is_two_cta else "cta_release"
            self.ab_tx_bytes, self.reg_wg0, self.reg_wg1 = (self.bm_tile * self.bk + self.bn_tile * self.bk) * 2, 232, 64
            fuse_act, dh_act_bwd = cfg.get("fuse_act"), cfg.get("dh_act_bwd")
            self.act_mode = int(_CUTE_EPILOGUE_FUSE_ACTS[fuse_act]) if not (self.is_drhs or self.is_down_bwd) else 0
            _, self.dh_act_bwd_mode = _normalize_dh_act_bwd(dh_act_bwd) if self.is_down_bwd else (None, 0)
            if self.is_drhs:
                self.bk_red, self.bn_cta = self.bk, self.bn_tile // self.cluster_m
                if self.bn_cta not in (64, 96, 128, 256) or self.num_ab_stages > 15:
                    raise ValueError(f"Unsupported drhs config: bn_cta={self.bn_cta}, ab_stages={self.num_ab_stages}.")
                self.empty_cnt_host = (7 * self.cluster_n) if self.is_two_cta else 4
                self.a_major, self.b_major = _MAJOR_MODE.MN, _MAJOR_MODE.MN
            else:
                self.empty_cnt_host = (5 * self.cluster_n) if self.is_two_cta else 3
                self.a_major, self.b_major = _MAJOR_MODE.K, (_MAJOR_MODE.K if self.transpose_rhs else _MAJOR_MODE.MN)

            ab_cnt, acc_cnt, ss = self.num_ab_stages * 2, self.num_acc_stages * 2, self.sched_stages
            if self.is_drhs:

                @_cute.struct
                class _DrhsSharedStorage:
                    ab_mbar: _cute.struct.MemRange[I64, ab_cnt]
                    acc_mbar: _cute.struct.MemRange[I64, acc_cnt]
                    tail_issued_mbar: _cute.struct.MemRange[I64, 16]
                    tail_ready_mbar: _cute.struct.MemRange[I64, 16]
                    tail_sync_mbar: _cute.struct.MemRange[I64, 2]
                    sched_full_mbar: _cute.struct.MemRange[I64, ss]
                    sched_empty_mbar: _cute.struct.MemRange[I64, ss]
                    s_work: _cute.struct.MemRange[I32, ss]
                    tmem_dealloc_mbar: I64
                    tmem_holding_buf: I32

                self.shared_storage = _DrhsSharedStorage
            else:

                @_cute.struct
                class _FwdSharedStorage:
                    ab_mbar: _cute.struct.MemRange[I64, ab_cnt]
                    acc_mbar: _cute.struct.MemRange[I64, acc_cnt]
                    sched_full_mbar: _cute.struct.MemRange[I64, ss]
                    sched_empty_mbar: _cute.struct.MemRange[I64, ss]
                    s_work: _cute.struct.MemRange[I32, ss]
                    tmem_dealloc_mbar: I64
                    tmem_holding_buf: I32

                self.shared_storage = _FwdSharedStorage

        def _launch_gmm(self, stream, views, scheds, aux, dims):
            mA_v, mB_v, mC_v = views
            mGS, mS0, mS1, mS2, mS3, mMeta = scheds
            mOut, mH, mW, mHS, mDW = aux
            m_rows, num_m_tiles, n_dim = dims
            mn, tiler = (self.bm_tile, self.bn_tile), (self.bm_tile, self.bn_tile, self.bk)
            mm0 = make_mma_op_bf16(mn, self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major)
            mma = make_mma_op_bf16(mn, self.cta_group, _tcgen05.OperandSource.SMEM, self.a_major, self.b_major)
            sA_l = _sm100_helpers.make_smem_layout_a(mm0, tiler, BF16, self.num_ab_stages)
            sB_l = _sm100_helpers.make_smem_layout_b(mm0, tiler, BF16, self.num_ab_stages)
            sC_l = make_sw128_k_layout(self.bm_cta, self.epi_n, stages=self.epi_stages)
            cshape = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1)).shape
            g2s_b = _cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            g2s_a = _cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group) if self.cluster_n > 1 else g2s_b
            ta, tta = _MAKE_TMA_A(g2s_a, mA_v, _cute.slice_(sA_l, (None, None, None, 0)), tiler, mm0, cshape)
            tb, ttb = _MAKE_TMA_B(g2s_b, mB_v, _cute.slice_(sB_l, (None, None, None, 0)), tiler, mm0, cshape)
            c_lay, c_tile = make_sw128_k_layout(self.bm_cta, self.epi_n), (self.bm_cta, self.epi_n)
            tc, gc = _cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(), mC_v, c_lay, c_tile)
            nt_c = (n_dim + I32(self.bn_tile - 1)) // I32(self.bn_tile)
            nnw = (nt_c + I32(self.cluster_n - 1)) // I32(self.cluster_n)
            g_dim, c_dim = (self.num_clusters * self.cluster_m, self.cluster_n, 1), (self.cluster_m, self.cluster_n, 1)
            self.schedule_kernel(mGS, mS0, mS1, mS2, mS3, mMeta, m_rows, num_m_tiles, nnw).launch(
                grid=(1, 1, 1), block=(256, 1, 1), stream=stream
            )
            self.persistent_kernel(
                mm0, mma, ta, tta, tb, ttb, tc, gc, mOut, mH, mW, mHS, mDW, mS0, mS1, mS2, mS3, mMeta, sA_l, sB_l, sC_l
            ).launch(grid=g_dim, block=(256, 1, 1), cluster=c_dim, min_blocks_per_mp=1, stream=stream)

        @_cute.kernel
        def schedule_kernel(self, mGS: T, mO0: T, mO1: T, mO2: T, mO3: T, mMeta: T, m_rows: I32, nm: I32, nn: I32):
            """Shared 256-thread prefix-sum schedule builder for FWD, DownBwd, and dRHS."""
            tidx, _, _ = _cute.arch.thread_idx()
            num_e = mGS.shape[0]
            num_e_i32, bm_i32, bm_m1 = I32(num_e), I32(self.bm_tile), I32(self.bm_tile - 1)
            bm_p2, bm_sh = (self.bm_tile & (self.bm_tile - 1)) == 0, self.bm_tile.bit_length() - 1
            pm_i32, p_work = I32(self.panel_m), I32(self.panel_m) * nn
            pm_p2, pm_sh = (self.panel_m & (self.panel_m - 1)) == 0, self.panel_m.bit_length() - 1

            if _cutlass.const_expr(isinstance(num_e, int) and num_e <= 1024):
                bs_steps, sort_n = (num_e - 1).bit_length(), _next_pow2(num_e)
                log2_sn, num_chunks = sort_n.bit_length() - 1, I32(1)
            else:
                bs_steps, sort_n, log2_sn, num_chunks = 10, 1024, 10, (num_e_i32 + I32(1023)) >> I32(10)

            smem, l1024, l256 = _cu_utils.SmemAllocator(), _cute.make_layout((1024,)), _cute.make_layout((256,))
            sa = smem.allocate_tensor(I32, l1024, byte_alignment=16)
            sb = smem.allocate_tensor(I32, l1024, byte_alignment=16)
            s_ts = smem.allocate_tensor(I32, _cute.make_layout((1028,)), byte_alignment=16)
            sca = smem.allocate_tensor(I32, l256, byte_alignment=16)
            scb = smem.allocate_tensor(I32, l256, byte_alignment=16)

            if _cutlass.const_expr(self.is_drhs):
                wi, li = tidx >> I32(5), tidx & I32(31)
                for mt_it in _cutlass.range(0, (nm + I32(7)) >> I32(3)):
                    mt_s = (mt_it << I32(3)) + wi
                    if mt_s < nm:
                        if _cutlass.const_expr(pm_p2):
                            pi_d, ps_d = mt_s >> I32(pm_sh), (mt_s >> I32(pm_sh)) << I32(pm_sh)
                        else:
                            pi_d = mt_s // pm_i32
                            ps_d = pi_d * pm_i32
                        pm_d = _min_i32(nm - ps_d, pm_i32)
                        wb_d, msh = pi_d * p_work + (mt_s - ps_d), mt_s << I32(12)
                        odd_d, nl_d = pi_d & I32(1), nn - I32(1)
                        for nt_it in _cutlass.range(0, (nn + I32(31)) >> I32(5)):
                            nt_s = (nt_it << I32(5)) + li
                            if nt_s < nn:
                                np_s = nt_s
                                if odd_d != I32(0):
                                    np_s = nl_d - nt_s
                                mO3[wb_d + np_s * pm_d] = msh | nt_s
                _cute.arch.sync_threads()

            rc, tc, t4 = I32(0), I32(0), tidx << I32(2)
            for c_idx in _cutlass.range(0, num_chunks):
                be = c_idx << I32(10)
                ce, rm = _min_i32(num_e_i32 - be, I32(1024)), m_rows - rc

                for k_ld in _cutlass.range_constexpr(4):
                    loc_i, vg = I32(k_ld * 256) + tidx, I32(0)
                    if loc_i < ce:
                        vg = _min_i32(_max_i32(mGS[be + loc_i], I32(0)), rm)
                    sa[loc_i] = vg
                _cute.arch.sync_threads()

                v0, v1, v2, v3 = sa[t4], sa[t4 + I32(1)], sa[t4 + I32(2)], sa[t4 + I32(3)]
                p1 = v0
                p2 = p1 + _min_i32(v1, rm - p1)
                p3 = p2 + _min_i32(v2, rm - p2)
                tsum = p3 + _min_i32(v3, rm - p3)
                sca[tidx] = tsum
                _cute.arch.sync_threads()

                for pair in _cutlass.range_constexpr(4):
                    o0, o1 = I32(1 << (2 * pair)), I32(1 << (2 * pair + 1))
                    va = sca[tidx]
                    if tidx >= o0:
                        ot = sca[tidx - o0]
                        va = ot + _min_i32(va, rm - ot)
                    scb[tidx] = va
                    _cute.arch.sync_threads()
                    vb = scb[tidx]
                    if tidx >= o1:
                        ot = scb[tidx - o1]
                        vb = ot + _min_i32(vb, rm - ot)
                    sca[tidx] = vb
                    _cute.arch.sync_threads()

                c_rows, b_base = sca[255], I32(0)
                if tidx > I32(0):
                    b_base = sca[tidx - I32(1)]
                rm0 = rm - b_base
                d1, d2, d3, d4 = _min_i32(p1, rm0), _min_i32(p2, rm0), _min_i32(p3, rm0), _min_i32(tsum, rm0)
                s0, s1, s2, s3, s4 = b_base, b_base + d1, b_base + d2, b_base + d3, b_base + d4
                g0, g1, g2, g3 = s1 - s0, s2 - s1, s3 - s2, s4 - s3
                sb[t4] = rc + s0
                sb[t4 + I32(1)] = rc + s1
                sb[t4 + I32(2)] = rc + s2
                sb[t4 + I32(3)] = rc + s3
                sa[t4] = g0
                sa[t4 + I32(1)] = g1
                sa[t4 + I32(2)] = g2
                sa[t4 + I32(3)] = g3

                if _cutlass.const_expr(self.is_drhs):
                    for kw in _cutlass.range_constexpr(4):
                        loc = t4 + I32(kw)
                        if loc < ce:
                            mO0[be + loc] = sb[loc]
                            mO1[be + loc] = sa[loc]
                        else:
                            sa[loc] = I32(-1)
                        sb[loc] = be + loc
                    _cute.arch.sync_threads()

                    if _cutlass.const_expr(log2_sn > 0):
                        hn, p_its = sort_n // 2, (sort_n // 2 + 255) // 256
                        for kb in _cutlass.range_constexpr(0, log2_sn):
                            ks = 2 << kb
                            for jr in _cutlass.range_constexpr(0, kb + 1):
                                jb, jd = kb - jr, 1 << (kb - jr)
                                for pit in _cutlass.range_constexpr(0, p_its):
                                    p = I32(pit * 256) + tidx
                                    if p < I32(hn):
                                        ilo = ((p >> I32(jb)) << I32(jb + 1)) | (p & I32(jd - 1))
                                        ihi = ilo | I32(jd)
                                        ka, kbv, ea, eb = sa[ilo], sa[ihi], sb[ilo], sb[ihi]
                                        desc = I32(1)
                                        if _cutlass.const_expr(ks != sort_n):
                                            if (ilo & I32(ks)) != I32(0):
                                                desc = I32(0)
                                        lt = (ka > kbv) | ((ka == kbv) & (ea < eb))
                                        gt = (kbv > ka) | ((kbv == ka) & (eb < ea))
                                        if ((desc != I32(0)) & gt) | ((desc == I32(0)) & lt):
                                            sa[ilo] = kbv
                                            sa[ihi] = ka
                                            sb[ilo] = eb
                                            sb[ihi] = ea
                                _cute.arch.sync_threads()

                    for ks_i in _cutlass.range_constexpr(4):
                        rl = I32(ks_i * 256) + tidx
                        if rl < ce:
                            mO2[be + rl] = sb[rl]
                else:
                    if _cutlass.const_expr(bm_p2):
                        n0, n1 = (g0 + bm_m1) >> I32(bm_sh), (g1 + bm_m1) >> I32(bm_sh)
                        n2, n3 = (g2 + bm_m1) >> I32(bm_sh), (g3 + bm_m1) >> I32(bm_sh)
                    else:
                        n0, n1 = (g0 + bm_m1) // bm_i32, (g1 + bm_m1) // bm_i32
                        n2, n3 = (g2 + bm_m1) // bm_i32, (g3 + bm_m1) // bm_i32
                    _cute.arch.sync_threads()
                    sca[tidx] = n0 + n1 + n2 + n3
                    _cute.arch.sync_threads()

                    for pair_t in _cutlass.range_constexpr(4):
                        t0, t1 = I32(1 << (2 * pair_t)), I32(1 << (2 * pair_t + 1))
                        ta_v = sca[tidx]
                        if tidx >= t0:
                            ta_v = sca[tidx - t0] + ta_v
                        scb[tidx] = ta_v
                        _cute.arch.sync_threads()
                        tb_v = scb[tidx]
                        if tidx >= t1:
                            tb_v = scb[tidx - t1] + tb_v
                        sca[tidx] = tb_v
                        _cute.arch.sync_threads()

                    c_tiles, mt_b = sca[255], I32(0)
                    if tidx > I32(0):
                        mt_b = sca[tidx - I32(1)]
                    s_ts[t4] = mt_b
                    s_ts[t4 + I32(1)] = mt_b + n0
                    s_ts[t4 + I32(2)] = mt_b + n0 + n1
                    s_ts[t4 + I32(3)] = mt_b + n0 + n1 + n2
                    if tidx == I32(255):
                        s_ts[1024] = c_tiles
                    _cute.arch.sync_threads()

                    for it in _cutlass.range(0, (c_tiles + I32(255)) >> I32(8)):
                        t = (it << I32(8)) + tidx
                        if t < c_tiles:
                            lo, hi = I32(0), ce - I32(1)
                            if _cutlass.const_expr(bs_steps > 0):
                                for _bs in _cutlass.range_constexpr(bs_steps):
                                    mid = (lo + hi) >> I32(1)
                                    if s_ts[mid + I32(1)] <= t:
                                        lo = mid + I32(1)
                                    else:
                                        hi = mid
                            ets = s_ts[lo]
                            nmt, ge, mt = s_ts[lo + I32(1)] - ets, sa[lo], t - ets
                            if _cutlass.const_expr(bm_p2):
                                off = mt << I32(bm_sh)
                            else:
                                off = mt * bm_i32
                            tg = tc + t
                            mO0[tg] = be + lo
                            mO1[tg] = sb[lo] + off
                            mO2[tg] = _min_i32(ge - off, bm_i32)
                            if _cutlass.const_expr(pm_p2):
                                pi_f, ps_f = mt >> I32(pm_sh), (mt >> I32(pm_sh)) << I32(pm_sh)
                            else:
                                pi_f = mt // pm_i32
                                ps_f = pi_f * pm_i32
                            pm_f = _min_i32(nmt - ps_f, pm_i32)
                            wb_f, tsh = (tc + ets) * nn + pi_f * p_work + (mt - ps_f), tg << I32(12)
                            odd_f, nl_f = pi_f & I32(1), nn - I32(1)
                            for nt in _cutlass.range(0, nn):
                                np_i = nt
                                if odd_f != I32(0):
                                    np_i = nl_f - nt
                                mO3[wb_f + np_i * pm_f] = tsh | nt
                    tc = tc + c_tiles

                rc = rc + c_rows
                _cute.arch.sync_threads()

            if tidx == I32(0):
                mMeta[1] = rc
                mMeta[2] = I32(0)
                if _cutlass.const_expr(self.is_drhs):
                    mMeta[0] = num_e_i32
                    mMeta[3] = num_e_i32 * (nm * nn)
                else:
                    mMeta[0] = tc
                    mMeta[3] = tc * nn

        @_cute.kernel
        def persistent_kernel(
            self,
            mm0: _cute.TiledMma,
            mma: _cute.TiledMma,
            ta: _cute.CopyAtom,
            tta: T,
            tb: _cute.CopyAtom,
            ttb: T,
            tc: _cute.CopyAtom,
            gc: T,
            mOut: T,
            mH: T,
            mW: T,
            mHS: T,
            mDW: T,
            mS0: T,
            mS1: T,
            mS2: T,
            mS3: T,
            mMeta: T,
            sA_l: _cute.ComposedLayout,
            sB_l: _cute.ComposedLayout,
            sC_l: _cute.ComposedLayout,
        ):
            """Unified warp-specialized persistent SM100+ ``tcgen05`` kernel (FWD, DownBwd, dRHS)."""
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, bidy, _ = _cute.arch.block_idx()
            widx, lid = _cute.arch.make_warp_uniform(_cute.arch.warp_idx()), tidx & I32(31)

            c_vmnk = _cute.make_layout((self.cluster_m, 1, self.cluster_n, 1))
            if _cutlass.const_expr(self.is_two_cta):
                cr = _cute.arch.make_warp_uniform(_cute.arch.block_idx_in_cluster())
                if _cutlass.const_expr(self.cluster_n > 1):
                    cc = c_vmnk.get_flat_coord(cr)
                    vr, nr, is_ldr, is_cldr = cc[0], cc[2], cc[0] == I32(0), cr == I32(0)
                    p_ldr, p_peer = U32((cr >> I32(1)) << I32(1)), U32(cr | I32(1))
                    cid, lcid = bidx // I32(2), bidx * I32(self.cluster_n) + bidy
                else:
                    vr, nr, is_ldr = cr, I32(0), cr == I32(0)
                    is_cldr, p_ldr, p_peer, cid, lcid = is_ldr, U32(0), U32(1), bidx // I32(2), bidx
            else:
                vr, nr, is_ldr, is_cldr = I32(0), I32(0), True, True
                p_ldr, p_peer, cid, lcid = U32(0), U32(0), bidx, bidx

            if _cutlass.const_expr(self.is_drhs):
                dm_c, nc, ew_c = mOut.shape[1], mOut.shape[2], mS3.shape[0]
                ew_p2, ew_i32 = isinstance(ew_c, int) and (ew_c & (ew_c - 1)) == 0, I32(ew_c)
                if _cutlass.const_expr(ew_p2):
                    ew_sh = ew_c.bit_length() - 1
                else:
                    ew_sh = 0
            else:
                mr, nc, nk_fwd = mOut.shape[0], mOut.shape[1], (tta.shape[1] + I32(self.bk - 1)) // I32(self.bk)

            nnt, tot_w, ncl = (nc + I32(self.bn_tile - 1)) // I32(self.bn_tile), mMeta[3], I32(self.num_clusters)
            smem = _cu_utils.SmemAllocator()
            sA = alloc_smem_tensor(smem, BF16, sA_l, byte_alignment=1024)
            sB = alloc_smem_tensor(smem, BF16, sB_l, byte_alignment=1024)
            sC = alloc_smem_tensor(smem, BF16, sC_l, byte_alignment=1024)
            if _cutlass.const_expr(self.is_down_bwd):
                sW = smem.allocate_tensor(F, _cute.make_layout((128,)), byte_alignment=16)
            st = smem.allocate(self.shared_storage)

            cg_thr = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread)
            cg_cn = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.cluster_n)
            cg_ep = _cu_pipe.CooperativeGroup(_cu_pipe.Agent.Thread, self.epi_threads_cluster)
            pab_kw = dict(
                barrier_storage=st.ab_mbar.data_ptr(),
                num_stages=self.num_ab_stages,
                producer_group=cg_thr,
                consumer_group=cg_cn,
                tx_count=self.ab_tx_bytes,
                cta_layout_vmnk=c_vmnk,
            )
            if _cutlass.const_expr(self.cluster_n > 1 and _PIPE_TMA_UMMA_HAS_MCAST_SIG):
                pab_kw["enable_multicast_signaling"] = True
            pab = _cu_pipe.PipelineTmaUmma.create(**pab_kw)
            pacc = _cu_pipe.PipelineUmmaAsync.create(
                barrier_storage=st.acc_mbar.data_ptr(),
                num_stages=self.num_acc_stages,
                producer_group=cg_thr,
                consumer_group=cg_ep,
                cta_layout_vmnk=c_vmnk,
            )

            tmem_bar = _cu_pipe.NamedBarrier(barrier_id=1, num_threads=256)
            epi_bar = _cu_pipe.NamedBarrier(barrier_id=2, num_threads=128)
            se_arr, sbcast = _mbar_arrive_op(self.sched_empty_mode), _sched_bcast_op(self.cluster_size)
            mw4, mw5, mwse, mwg0 = _mbar_wait_op("w4"), _mbar_wait_op("w5"), _mbar_wait_op("se"), _mbar_wait_op("wg0")

            if _cutlass.const_expr(self.dynamic_sched or self.is_drhs):
                w4_bar = _cu_pipe.NamedBarrier(barrier_id=3, num_threads=32)
            if _cutlass.const_expr(self.dynamic_sched):
                w5_bar = _cu_pipe.NamedBarrier(barrier_id=4, num_threads=32)
                sf_u, se_u = U32(st.sched_full_mbar.data_ptr().toint()), U32(st.sched_empty_mbar.data_ptr().toint())
                sw_u = U32(st.s_work.data_ptr().toint())
            if _cutlass.const_expr(self.is_drhs):
                w7_bar = _cu_pipe.NamedBarrier(barrier_id=5, num_threads=32)
                ti_u, tr_u = U32(st.tail_issued_mbar.data_ptr().toint()), U32(st.tail_ready_mbar.data_ptr().toint())
                tw_u = U32(st.tail_sync_mbar.data_ptr().toint())
                td_u = tw_u + U32(8)
                arr_loc, arr_p1 = _mbar_arrive_op("cta_release"), _mbar_arrive_op("peer1_release")
                arr_c0 = _mbar_arrive_op("cta0_release")
                mw5tl, mw7, mwtis = _mbar_wait_op("w5tl"), _mbar_wait_op("w7"), _mbar_wait_op("tis")
                mwtw, mwtd = _mbar_wait_op("twk"), _mbar_wait_op("tdn")

            if _cutlass.const_expr(self.dynamic_sched or self.is_drhs):
                if tidx == I32(0):
                    if _cutlass.const_expr(self.is_drhs):
                        for si_d in _cutlass.range_constexpr(16):
                            _mbar_init_cnt(ti_u + U32(si_d * 8), U32(1))
                            _mbar_init_cnt(tr_u + U32(si_d * 8), U32(1))
                        if _cutlass.const_expr(self.is_two_cta):
                            _mbar_init_cnt(tw_u, U32(1))
                            _mbar_init_cnt(td_u, U32(1))
                    if _cutlass.const_expr(self.dynamic_sched):
                        ec_u = U32(self.empty_cnt_host)
                        for si_s in _cutlass.range_constexpr(self.sched_stages):
                            _mbar_init_cnt(sf_u + U32(si_s * 8), U32(1))
                            if is_cldr:
                                _mbar_init_cnt(se_u + U32(si_s * 8), ec_u)
                    if _cutlass.const_expr(self.is_two_cta):
                        _fence_mbar_init_cluster()

            if _cutlass.const_expr(self.is_two_cta):
                tm_kw = dict(barrier_for_retrieve=tmem_bar, allocator_warp_id=5, is_two_cta=True)
                tm_kw["two_cta_tmem_dealloc_mbar_ptr"] = st.tmem_dealloc_mbar.ptr
                tmem = _cu_utils.TmemAllocator(st.tmem_holding_buf.ptr, **tm_kw)
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                tmem = _cu_utils.TmemAllocator(
                    st.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_bar, allocator_warp_id=5, is_two_cta=False
                )
                _cute.arch.sync_threads()

            tmem.allocate(self.tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_base = tmem.retrieve_ptr(F)
            mm0.set(_tcgen05.Field.ACCUMULATE, False)
            mma.set(_tcgen05.Field.ACCUMULATE, True)
            acc_sh = _cute.append(mm0.partition_shape_C((self.bm_tile, self.bn_tile)), self.num_acc_stages)
            tCt_st = _cute.make_tensor(tmem_base, mm0.make_fragment_C(acc_sh).layout)

            if widx >= 4:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_DEC is not None):
                    _REG_DEC(self.reg_wg1)

                if widx == 4:
                    ab_p = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_ab_stages)
                    tmma, sA_g, sB_g = mm0.get_slice(vr), _cute.group_modes(sA, 0, 3), _cute.group_modes(sB, 0, 3)
                    if _cutlass.const_expr(self.cluster_n > 1):
                        amask = _cpasync.create_tma_multicast_mask(c_vmnk, cc, mcast_mode=2)
                    tseq4, stp4, act4 = I32(0), I32(0), I32(1)
                    while act4 != I32(0):
                        if _cutlass.const_expr(self.dynamic_sched):
                            sl4, ph4 = stp4 & I32(7), (stp4 >> I32(3)) & I32(1)
                            mw4(sf_u + U32(sl4 * 8), U32(ph4))
                            wk4 = _ld_shared_s32(sw_u + U32(sl4 * 4))
                            w4_bar.arrive_and_wait()
                            if lid == I32(0):
                                se_arr(se_u + U32(sl4 * 8))
                        else:
                            wk4 = cid + stp4 * ncl
                        stp4 = stp4 + I32(1)

                        if wk4 >= tot_w:
                            act4 = I32(0)
                        else:
                            if _cutlass.const_expr(self.is_drhs):
                                if _cutlass.const_expr(ew_p2):
                                    rk4, wl4 = wk4 >> I32(ew_sh), wk4 & I32(ew_c - 1)
                                else:
                                    rk4 = wk4 // ew_i32
                                    wl4 = wk4 - rk4 * ew_i32
                                ee4 = mS2[rk4]
                                gs4, gst4, mn4 = mS1[ee4], mS0[ee4], mS3[wl4]
                                mt4, nw4 = mn4 >> I32(12), mn4 & I32(4095)
                                nk4, rem4 = (gs4 + I32(63)) >> I32(6), gs4 & I32(63)
                            else:
                                pk4 = mS3[wk4]
                                mt4, nw4, nk4, rem4 = pk4 >> I32(12), pk4 & I32(4095), nk_fwd, I32(0)
                            if nk4 > I32(0):
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    nt4 = _min_i32(nw4 * I32(self.cluster_n) + nr, nnt - I32(1))
                                else:
                                    nt4 = nw4
                                t_mk, t_nk = (self.bm_tile, self.bk), (self.bn_tile, self.bk)
                                if _cutlass.const_expr(self.is_drhs):
                                    gA_mk = _cute.local_tile(_cute.domain_offset((0, gst4), tta), t_mk, (mt4, None))
                                    gB_nk = _cute.local_tile(_cute.domain_offset((0, gst4), ttb), t_nk, (nt4, None))
                                else:
                                    gA_mk = _cute.local_tile(_cute.domain_offset((mS1[mt4], 0), tta), t_mk, (0, None))
                                    gB_nk = _cute.local_tile(ttb[None, None, mS0[mt4]], t_nk, (nt4, None))

                                tCgA = _cute.group_modes(tmma.partition_A(gA_mk), 0, 3)
                                if _cutlass.const_expr(self.cluster_n > 1):
                                    tAsA, tAgA = _cpasync.tma_partition(
                                        ta, nr, _cute.make_layout(self.cluster_n), sA_g, tCgA
                                    )
                                else:
                                    tAsA, tAgA = _cpasync.tma_partition(ta, 0, _cute.make_layout(1), sA_g, tCgA)
                                tCgB = _cute.group_modes(tmma.partition_B(gB_nk), 0, 3)
                                tBsB, tBgB = _cpasync.tma_partition(tb, 0, _cute.make_layout(1), sB_g, tCgB)
                                for kt in _cutlass.range(0, nk4):
                                    pab.producer_acquire(ab_p)
                                    bar, idx = pab.producer_get_barrier(ab_p), ab_p.index
                                    if _cutlass.const_expr(self.cluster_n > 1):
                                        _cute.copy(
                                            ta, tAgA[None, kt], tAsA[None, idx], tma_bar_ptr=bar, mcast_mask=amask
                                        )
                                    else:
                                        _cute.copy(ta, tAgA[None, kt], tAsA[None, idx], tma_bar_ptr=bar)
                                    _cute.copy(tb, tBgB[None, kt], tBsB[None, idx], tma_bar_ptr=bar)
                                    ab_p.advance()
                                if _cutlass.const_expr(self.is_drhs):
                                    if rem4 > I32(0):
                                        if is_ldr:
                                            w4_bar.arrive_and_wait()
                                            if lid == I32(0):
                                                arr_loc(ti_u + U32((tseq4 & I32(15)) * 8))
                                            tseq4 = tseq4 + I32(1)

                elif widx == 5:
                    if is_ldr:
                        ab_c = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_ab_stages)
                        acc_p = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Producer, self.num_acc_stages)
                        tCrA, tCrB = mm0.make_fragment_A(sA), mm0.make_fragment_B(sB)
                        nkb, tseq5, stp5, act5 = _cute.size(tCrA, mode=[2]), I32(0), I32(0), I32(1)
                        while act5 != I32(0):
                            if _cutlass.const_expr(self.dynamic_sched):
                                sl5, ph5 = stp5 & I32(7), (stp5 >> I32(3)) & I32(1)
                                mw5(sf_u + U32(sl5 * 8), U32(ph5))
                                wk5 = _ld_shared_s32(sw_u + U32(sl5 * 4))
                                w5_bar.arrive_and_wait()
                                if lid == I32(0):
                                    se_arr(se_u + U32(sl5 * 8))
                            else:
                                wk5 = cid + stp5 * ncl
                            stp5 = stp5 + I32(1)

                            if wk5 >= tot_w:
                                act5 = I32(0)
                            else:
                                if _cutlass.const_expr(self.is_drhs):
                                    if _cutlass.const_expr(ew_p2):
                                        rk5 = wk5 >> I32(ew_sh)
                                    else:
                                        rk5 = wk5 // ew_i32
                                    gs5 = mS1[mS2[rk5]]
                                    nfull, ntot5, do_m = gs5 >> I32(6), (gs5 + I32(63)) >> I32(6), gs5 > I32(0)
                                else:
                                    nfull, ntot5, do_m = nk_fwd, nk_fwd, True

                                if do_m:
                                    pacc.producer_acquire(acc_p)
                                    tAcc = tCt_st[None, None, None, acc_p.index]
                                    for kt in _cutlass.range(0, ntot5):
                                        if _cutlass.const_expr(self.is_drhs):
                                            if kt == nfull:
                                                mw5tl(tr_u + U32((tseq5 & I32(15)) * 8), U32((tseq5 >> I32(4)) & I32(1)))
                                                tseq5 = tseq5 + I32(1)
                                            else:
                                                pab.consumer_wait(ab_c)
                                        else:
                                            pab.consumer_wait(ab_c)
                                        tAl, tBl = tCrA[None, None, None, ab_c.index], tCrB[None, None, None, ab_c.index]
                                        if kt == I32(0):
                                            _cute.gemm(mm0, tAcc, tAl[None, None, 0], tBl[None, None, 0], tAcc)
                                        else:
                                            _cute.gemm(mma, tAcc, tAl[None, None, 0], tBl[None, None, 0], tAcc)
                                        for ki in _cutlass.range_constexpr(1, nkb):
                                            _cute.gemm(mma, tAcc, tAl[None, None, ki], tBl[None, None, ki], tAcc)
                                        pab.consumer_release(ab_c)
                                        ab_c.advance()
                                    pacc.producer_commit(acc_p)
                                    acc_p.advance()

                elif widx == 6:
                    if _cutlass.const_expr(self.dynamic_sched):
                        if is_cldr & (lid == I32(0)):
                            wctr, st6, act6 = I64(mMeta.iterator.toint()) + I64(8), I32(0), I32(1)
                            while act6 != I32(0):
                                sl6 = st6 & I32(7)
                                if st6 >= I32(8):
                                    mwse(se_u + U32(sl6 * 8), U32(((st6 - I32(8)) >> I32(3)) & I32(1)))
                                wn = _atomic_add_u32(wctr)
                                sbcast(sw_u + U32(sl6 * 4), sf_u + U32(sl6 * 8), wn)
                                st6 = st6 + I32(1)
                                if wn >= tot_w:
                                    act6 = I32(0)

                elif widx == 7:
                    if _cutlass.const_expr(self.is_drhs):
                        ab_m, tseq7, tph = I32(0), I32(0), U32(0)
                        sA_u, sB_u = U32(sA.iterator.toint()), U32(sB.iterator.toint())
                        ab_p2, two_s = (self.num_ab_stages & (self.num_ab_stages - 1)) == 0, self.num_ab_stages * 2
                        stp7, act7 = I32(0), I32(1)
                        while act7 != I32(0):
                            if _cutlass.const_expr(self.dynamic_sched):
                                sl7, ph7 = stp7 & I32(7), (stp7 >> I32(3)) & I32(1)
                                mw7(sf_u + U32(sl7 * 8), U32(ph7))
                                wk7 = _ld_shared_s32(sw_u + U32(sl7 * 4))
                                w7_bar.arrive_and_wait()
                                if lid == I32(0):
                                    se_arr(se_u + U32(sl7 * 8))
                            else:
                                wk7 = cid + stp7 * ncl
                            stp7 = stp7 + I32(1)

                            if wk7 >= tot_w:
                                act7 = I32(0)
                            else:
                                if _cutlass.const_expr(ew_p2):
                                    rk7 = wk7 >> I32(ew_sh)
                                else:
                                    rk7 = wk7 // ew_i32
                                gs7 = mS1[mS2[rk7]]
                                if gs7 > I32(0):
                                    abt, rem7 = ab_m + (gs7 >> I32(6)), gs7 & I32(63)
                                    if _cutlass.const_expr(ab_p2):
                                        ab_m = abt & I32(two_s - 1)
                                    else:
                                        ab_m = abt - (abt // I32(two_s)) * I32(two_s)
                                    if rem7 > I32(0):
                                        abi, abp = ab_m, I32(0)
                                        if abi >= I32(self.num_ab_stages):
                                            abi, abp = abi - I32(self.num_ab_stages), I32(1)
                                        tsl, tph_s = tseq7 & I32(15), (tseq7 >> I32(4)) & I32(1)
                                        if is_ldr:
                                            mwtis(ti_u + U32(tsl * 8), U32(tph_s))
                                            p_st = _cu_pipe.PipelineState(self.num_ab_stages, I32(0), abi, abp)
                                            pab.consumer_wait(p_st)
                                            if _cutlass.const_expr(self.is_two_cta):
                                                if lid == I32(0):
                                                    if _cutlass.const_expr(self.cluster_n > 1):
                                                        _mbar_arrive_rank_release(tw_u, p_peer)
                                                    else:
                                                        arr_p1(tw_u)
                                        else:
                                            if _cutlass.const_expr(self.is_two_cta):
                                                mwtw(tw_u, tph)

                                        abi_u, rem_u, ntr = U32(abi), U32(rem7), I32(64) - rem7
                                        nc128, sA0 = ntr << I32(3), sA_u + abi_u * U32(16384) + (rem_u << U32(7))
                                        if _cutlass.const_expr(self.bn_cta in (64, 128, 256)):
                                            sB0 = sB_u + abi_u * U32(self.bn_cta * 128) + (rem_u << U32(7))
                                        for it in _cutlass.range(0, (nc128 + I32(31)) >> I32(5)):
                                            c = (it << I32(5)) + lid
                                            if c < nc128:
                                                bo = U32(c << I32(4))
                                                _sts128_zero(sA0 + bo)
                                                _sts128_zero(sA0 + U32(8192) + bo)
                                                if _cutlass.const_expr(self.bn_cta in (64, 128, 256)):
                                                    for sbi in _cutlass.range_constexpr(self.bn_cta // 64):
                                                        _sts128_zero(sB0 + U32(sbi * 8192) + bo)
                                        if _cutlass.const_expr(self.bn_cta == 96):
                                            nc64, sB96 = ntr << I32(2), sB_u + abi_u * U32(12288) + (rem_u << U32(6))
                                            for it96 in _cutlass.range(0, (nc64 + I32(31)) >> I32(5)):
                                                c96 = (it96 << I32(5)) + lid
                                                if c96 < nc64:
                                                    bo96 = U32(c96 << I32(4))
                                                    for sbi96 in _cutlass.range_constexpr(3):
                                                        _sts128_zero(sB96 + U32(sbi96 * 4096) + bo96)

                                        _cute.arch.fence_view_async_shared()
                                        w7_bar.arrive_and_wait()
                                        if _cutlass.const_expr(self.is_two_cta):
                                            if is_ldr:
                                                mwtd(td_u, tph)
                                                if lid == I32(0):
                                                    arr_loc(tr_u + U32(tsl * 8))
                                            elif lid == I32(0):
                                                if _cutlass.const_expr(self.cluster_n > 1):
                                                    _mbar_arrive_rank_release(td_u, p_ldr)
                                                else:
                                                    arr_c0(td_u)
                                            tph = tph ^ U32(1)
                                        else:
                                            if lid == I32(0):
                                                arr_loc(tr_u + U32(tsl * 8))
                                        tseq7, ab_m = tseq7 + I32(1), ab_m + I32(1)
                                        if ab_m == I32(two_s):
                                            ab_m = I32(0)
                    else:
                        ta7 = mMeta[1]
                        if (ta7 > I32(0)) & (ta7 < mr):
                            tr7, gc7, nt7 = mr - ta7, I32(self.grid_ctas), I32(0)
                            if lcid < tr7:
                                nt7 = (tr7 - lcid + gc7 - I32(1)) // gc7
                            mO_7, nc_64, nv8_7 = I64(mOut.iterator.toint()), I64(nc), I32(nc // 8)
                            if _cutlass.const_expr(self.is_down_bwd):
                                mHS_7 = I64(mHS.iterator.toint())
                            for rs7 in _cutlass.range(0, nt7):
                                rbo7 = (I64(ta7 + lcid + rs7 * gc7) * nc_64) * I64(2)
                                for vs7 in _cutlass.range(0, (nv8_7 + I32(31)) >> I32(5)):
                                    vi7 = (vs7 << I32(5)) + lid
                                    if vi7 < nv8_7:
                                        vbo7 = I64(vi7) << I64(4)
                                        _stg128_zero(mO_7 + rbo7 + vbo7)
                                        if _cutlass.const_expr(self.is_down_bwd):
                                            _stg128_zero(mHS_7 + rbo7 + vbo7)

            else:
                if _cutlass.const_expr(self.use_reg_reconfig and _REG_INC is not None):
                    _REG_INC(self.reg_wg0)

                acc_c = _cu_pipe.make_pipeline_state(_cu_pipe.PipelineUserType.Consumer, self.num_acc_stages)
                e_tile = (self.bm_cta, self.epi_n)
                tSub0 = _cute.local_tile(tCt_st[None, None, None, 0][(None, None), 0, 0], e_tile, (0, 0))
                ld_op = _tcgen05.Ld32x32bOp(repeat=_tcgen05.Repetition.x32, pack=_tcgen05.Pack.NONE)
                t2r = _tcgen05.make_tmem_copy(_cute.make_copy_atom(ld_op, F), tSub0)
                tt2r = t2r.get_slice(tidx)
                tDc = tt2r.partition_D(_cute.make_identity_tensor(e_tile))
                rloc, r = tDc[0][0], _cute.make_rmem_tensor(tDc.shape, F)
                sC_u, mO_b, nc64 = U32(sC.iterator.toint()), I64(mOut.iterator.toint()), I64(nc)
                sC_r0, rl, c8v = sC_u + U32(rloc) * U32(128), tidx >> I32(3), tidx & I32(7)
                swb, c8c = (sC_r0 >> U32(7)) & U32(7), c8v * I32(8)
                sC_co = U32(rl) * U32(128) + (U32(c8v) ^ (U32(rl) & U32(7))) * U32(16)
                if _cutlass.const_expr(self.is_drhs):
                    es64 = I64(dm_c) * nc64
                if _cutlass.const_expr(self.is_down_bwd):
                    mHS_b, mH_b = I64(mHS.iterator.toint()), I64(mH.iterator.toint())
                    r16, r64, dbwd = nc64 * I64(32), nc64 * I64(128), _fused_down_bwd_8_op(self.dh_act_bwd_mode == 1)
                else:
                    cvt8, cvt2 = _cvt8_sts128_op(self.act_mode), _cvt2_pack_f32_op(self.act_mode)

                estg, stpe, acte = I32(0), I32(0), I32(1)
                while acte != I32(0):
                    if _cutlass.const_expr(self.dynamic_sched):
                        sle, phe = stpe & I32(7), (stpe >> I32(3)) & I32(1)
                        mwg0(sf_u + U32(sle * 8), U32(phe))
                        wke = _ld_shared_s32(sw_u + U32(sle * 4))
                        epi_bar.arrive_and_wait()
                        if tidx == I32(0):
                            se_arr(se_u + U32(sle * 8))
                    else:
                        wke = cid + stpe * ncl
                    stpe = stpe + I32(1)

                    if wke >= tot_w:
                        acte = I32(0)
                    else:
                        if _cutlass.const_expr(self.is_drhs):
                            if _cutlass.const_expr(ew_p2):
                                rke, wle = wke >> I32(ew_sh), wke & I32(ew_c - 1)
                            else:
                                rke = wke // ew_i32
                                wle = wke - rke * ew_i32
                            ee = mS2[rke]
                            gse, mne = mS1[ee], mS3[wle]
                            mte, nwe = mne >> I32(12), mne & I32(4095)
                            mb = mte * I32(self.cluster_m) + vr
                            mrow, mcnt, eoff = mb * I32(self.bm_cta), dm_c - mb * I32(self.bm_cta), I64(ee) * es64
                        else:
                            pke = mS3[wke]
                            mte, nwe = pke >> I32(12), pke & I32(4095)
                            mrow, mcnt = mS1[mte] + vr * I32(self.bm_cta), mS2[mte] - vr * I32(self.bm_cta)
                            gse, eoff, ee, mb = I32(1), I64(0), I32(0), I32(0)

                        if _cutlass.const_expr(self.cluster_n > 1):
                            nte = nwe * I32(self.cluster_n) + nr
                        else:
                            nte = nwe
                        mcnt = _min_i32(_max_i32(mcnt, I32(0)), I32(self.bm_cta))
                        nb = nte * I32(self.bn_tile)

                        if gse == I32(0):
                            if _cutlass.const_expr(self.is_drhs):
                                if mcnt > I32(0):
                                    for sub0 in _cutlass.range_constexpr(self.num_epi_sub):
                                        gcol0 = nb + I32(sub0 * self.epi_n) + c8c
                                        if gcol0 < nc:
                                            gcol0_64 = I64(gcol0)
                                            for rb0 in _cutlass.range_constexpr(8):
                                                rr0 = I32(rb0 * 16) + rl
                                                if rr0 < mcnt:
                                                    _stg128_zero(
                                                        mO_b + (eoff + I64(mrow + rr0) * nc64 + gcol0_64) * I64(2)
                                                    )
                        else:
                            pacc.consumer_wait(acc_c)
                            if (mcnt == I32(0)) | (nb >= nc):
                                pacc.consumer_release(acc_c)
                                acc_c.advance()
                            else:
                                rdot = F(0.0)
                                if _cutlass.const_expr(self.is_down_bwd):
                                    wld = F(0.0)
                                    if tidx < mcnt:
                                        wld = mW[mrow + tidx]
                                    sW[tidx] = wld
                                    epi_bar.arrive_and_wait()
                                    wrow = sW[rloc]
                                    w0, w1, w2, w3 = sW[rl], sW[rl + I32(16)], sW[rl + I32(32)], sW[rl + I32(48)]
                                    w4, w5 = sW[rl + I32(64)], sW[rl + I32(80)]
                                    w6, w7 = sW[rl + I32(96)], sW[rl + I32(112)]

                                tCur = tCt_st[None, None, None, acc_c.index][(None, None), 0, 0]
                                last_c0 = nb + I32((self.num_epi_sub - 1) * self.epi_n)
                                for sub in _cutlass.range_constexpr(self.num_epi_sub):
                                    c0 = nb + I32(sub * self.epi_n)
                                    if c0 < nc:
                                        tSub = tt2r.partition_S(_cute.local_tile(tCur, e_tile, (0, sub)))
                                        _cute.copy(t2r, tSub, r)
                                        _cute.arch.fence_view_async_tmem_load()
                                        if _cutlass.const_expr(sub == self.num_epi_sub - 1):
                                            pacc.consumer_release(acc_c)
                                            acc_c.advance()

                                        if _cutlass.const_expr((not self.is_down_bwd) and self.prepack_epi):
                                            for c8q in _cutlass.range_constexpr(8):
                                                bq, p4q = c8q * 8, c8q * 4
                                                r[p4q + 0] = cvt2(r[bq + 0], r[bq + 1])
                                                r[p4q + 1] = cvt2(r[bq + 2], r[bq + 3])
                                                r[p4q + 2] = cvt2(r[bq + 4], r[bq + 5])
                                                r[p4q + 3] = cvt2(r[bq + 6], r[bq + 7])

                                        if widx == 0:
                                            _cute.arch.cp_async_bulk_wait_group(1, read=True)
                                        epi_bar.arrive_and_wait()

                                        soff = U32(estg) * U32(16384)
                                        sCb, sCr, gcol = sC_u + soff, sC_r0 + soff, c0 + c8c
                                        gcol64 = I64(gcol)

                                        if _cutlass.const_expr(self.is_down_bwd):
                                            if (mcnt == I32(self.bm_cta)) & (c0 + I32(self.epi_n) <= nc):
                                                bo0, sa0 = (I64(mrow + rl) * nc64 + gcol64) * I64(2), sCb + sC_co
                                                _ldg128_x4_sts_scale_stg(
                                                    mH_b + bo0, mHS_b + bo0, r16, sa0, w0, w1, w2, w3
                                                )
                                                bo4 = bo0 + r64
                                                _ldg128_x4_sts_scale_stg(
                                                    mH_b + bo4, mHS_b + bo4, r16, sa0 + U32(8192), w4, w5, w6, w7
                                                )
                                            elif gcol < nc:
                                                for rbd in _cutlass.range_constexpr(8):
                                                    rrd = I32(rbd * 16) + rl
                                                    if rrd < mcnt:
                                                        bo = (I64(mrow + rrd) * nc64 + gcol64) * I64(2)
                                                        sa1 = sCb + sC_co + U32(rbd * 2048)
                                                        _ldg128_x1_sts_scale_stg(mH_b + bo, sa1, mHS_b + bo, sW[rrd])
                                            epi_bar.arrive_and_wait()
                                            if rloc < mcnt:
                                                for c8d in _cutlass.range_constexpr(8):
                                                    add, bd = sCr + ((U32(c8d) ^ swb) * U32(16)), c8d * 8
                                                    u0, u1, u2, u3 = r[bd], r[bd + 1], r[bd + 2], r[bd + 3]
                                                    u4, u5, u6, u7 = r[bd + 4], r[bd + 5], r[bd + 6], r[bd + 7]
                                                    rdot = dbwd(add, rdot, wrow, u0, u1, u2, u3, u4, u5, u6, u7)
                                        elif _cutlass.const_expr(self.prepack_epi):
                                            for c8p in _cutlass.range_constexpr(8):
                                                adp, p4p = sCr + ((U32(c8p) ^ swb) * U32(16)), c8p * 4
                                                _st_shared_v4_f32(adp, r[p4p], r[p4p + 1], r[p4p + 2], r[p4p + 3])
                                        else:
                                            for c8 in _cutlass.range_constexpr(8):
                                                ad, b = sCr + ((U32(c8) ^ swb) * U32(16)), c8 * 8
                                                v0, v1, v2, v3 = r[b], r[b + 1], r[b + 2], r[b + 3]
                                                v4, v5, v6, v7 = r[b + 4], r[b + 5], r[b + 6], r[b + 7]
                                                cvt8(ad, v0, v1, v2, v3, v4, v5, v6, v7)
                                        _cute.arch.fence_view_async_shared()
                                        epi_bar.arrive_and_wait()

                                        if (mcnt == I32(self.bm_cta)) & (c0 + I32(self.epi_n) <= nc):
                                            if widx == 0:
                                                csub = c0 // I32(self.epi_n)
                                                if _cutlass.const_expr(self.is_drhs):
                                                    gCt = _cute.local_tile(gc[None, None, ee], e_tile, (mb, csub))
                                                else:
                                                    gCt = _cute.local_tile(
                                                        _cute.domain_offset((mrow, 0), gc), e_tile, (0, csub)
                                                    )
                                                sCg = _cute.group_modes(sC[None, None, estg], 0, 2)
                                                gCg = _cute.group_modes(gCt, 0, 2)
                                                tCs, tCg = _cpasync.tma_partition(tc, 0, _cute.make_layout(1), sCg, gCg)
                                                _cute.copy(tc, tCs, tCg)
                                                _cute.arch.cp_async_bulk_commit_group()
                                            estg = estg ^ I32(1)
                                        else:
                                            if gcol < nc:
                                                for rb in _cutlass.range_constexpr(8):
                                                    rr = I32(rb * 16) + rl
                                                    if rr < mcnt:
                                                        ga = mO_b + (eoff + I64(mrow + rr) * nc64 + gcol64) * I64(2)
                                                        _lds128_stg128(sCb + sC_co + U32(rb * 2048), ga)
                                            epi_bar.arrive_and_wait()

                                if last_c0 >= nc:
                                    pacc.consumer_release(acc_c)
                                    acc_c.advance()
                                if _cutlass.const_expr(self.is_down_bwd):
                                    if (nb < nc) & (rloc < mcnt):
                                        mDW[nte * mr + mrow + rloc] = rdot

                if widx == 0:
                    _cute.arch.cp_async_bulk_wait_group(0, read=True)
                epi_bar.arrive_and_wait()

                if _cutlass.const_expr(not self.is_drhs):
                    if (mMeta[1] == I32(0)) & (mr > I32(0)):
                        gc_i, nt_r = I32(self.grid_ctas), I32(0)
                        if lcid < mr:
                            nt_r = (mr - lcid + gc_i - I32(1)) // gc_i
                        nv8 = I32(nc // 8)
                        for rs in _cutlass.range(0, nt_r):
                            rbo = (I64(lcid + rs * gc_i) * nc64) * I64(2)
                            for vs in _cutlass.range(0, (nv8 + I32(127)) >> I32(7)):
                                vi = (vs << I32(7)) + tidx
                                if vi < nv8:
                                    vbo = I64(vi) << I64(4)
                                    _stg128_zero(mO_b + rbo + vbo)
                                    if _cutlass.const_expr(self.is_down_bwd):
                                        _stg128_zero(mHS_b + rbo + vbo)

            if _cutlass.const_expr(self.is_two_cta):
                _cute.arch.cluster_arrive_relaxed()
                _cute.arch.cluster_wait()
            else:
                _cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_base)

    class CuteGmmFwdKernel(_CuteGmmBase):
        """Warp-specialized persistent Blackwell SM100+ grouped GEMM forward/``dlhs`` kernel."""

        def __init__(self, **kwargs):
            super().__init__(is_drhs=False, is_down_bwd=False, **kwargs)

        @_cute.jit
        def __call__(self, s: CStream, mA: T, mB: T, mGS: T, mTG: T, mRS: T, mRC: T, mWP: T, mM: T, mC: T):
            if _cutlass.const_expr(self.transpose_rhs):
                mBv = permute_tensor(mB, [1, 2, 0])
            else:
                mBv = permute_tensor(mB, [2, 1, 0])
            sc, ax, dm = (mGS, mTG, mRS, mRC, mWP, mM), (mC, mC, mM, mC, mM), (mA.shape[0], I32(0), mC.shape[1])
            self._launch_gmm(s, (mA, mBv, mC), sc, ax, dm)

    class CuteGmmDownBwdFusedKernel(_CuteGmmBase):
        """Fused MoE down-projection backward kernel reusing :class:`_CuteGmmBase`'s persistent pipeline."""

        def __init__(self, *, transpose_rhs=True, bn_tile=256, **kwargs):
            super().__init__(is_drhs=False, is_down_bwd=True, transpose_rhs=transpose_rhs, bn_tile=bn_tile, **kwargs)

        @_cute.kernel
        def zero_dw_kernel(self, mDW: T, m_rows: I32):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            tot, tid, n_it = I32(self.grid_ctas * 256), bidx * I32(256) + tidx, I32(0)
            if tid < m_rows:
                n_it = (m_rows - tid + tot - I32(1)) // tot
            for it in _cutlass.range(0, n_it):
                mDW[tid + it * tot] = F(0.0)

        @_cute.jit
        def __call__(
            self, s: CStream, A: T, B: T, GS: T, H: T, W: T, TG: T, RS: T, RC: T, WP: T, M: T, DH: T, HS: T, DW: T
        ):
            if _cutlass.const_expr(self.transpose_rhs):
                mBv = permute_tensor(B, [1, 2, 0])
            else:
                mBv = permute_tensor(B, [2, 1, 0])
            self.zero_dw_kernel(DW, DW.shape[0]).launch(grid=(self.grid_ctas, 1, 1), block=(256, 1, 1), stream=s)
            sc, ax, dm = (GS, TG, RS, RC, WP, M), (DH, H, W, HS, DW), (A.shape[0], I32(0), DH.shape[1])
            self._launch_gmm(s, (A, mBv, DH), sc, ax, dm)

    class CuteGmmDrhsKernel(_CuteGmmBase):
        """Async Warp-7 128-bit ``STS.128`` TailZero persistent Blackwell SM100+ ``drhs`` kernel."""

        def __init__(self, **kwargs):
            if "bk_red" in kwargs:
                kwargs["bk"] = kwargs.pop("bk_red")
            defs = {"bn_tile": 256, "bk": 64, "ab_stages": 5, "prepack_epi": True}
            super().__init__(is_drhs=True, is_down_bwd=False, **{**defs, **kwargs})

        @_cute.jit
        def __call__(self, s: CStream, mX: T, mY: T, mGS: T, mSt: T, mSz: T, mSE: T, mTMN: T, mM: T, mW: T):
            nm = (mW.shape[1] + I32(self.bm_tile - 1)) // I32(self.bm_tile)
            views = (permute_tensor(mX, [1, 0]), permute_tensor(mY, [1, 0]), permute_tensor(mW, [1, 2, 0]))
            sc, ax, dm = (mGS, mSt, mSz, mSE, mTMN, mM), (mW, mW, mM, mW, mM), (mX.shape[0], nm, mW.shape[2])
            self._launch_gmm(s, views, sc, ax, dm)

    class _CuteGatedActBase:
        """Shared persistent 128-bit SwiGLU/GeGLU forward/backward kernel with ``masked`` const_expr."""

        def __init__(self, *, fuse_act: str, is_bwd: bool, masked: bool = False, num_sms: int = 148):
            if fuse_act not in ("swiglu", "geglu"):
                raise ValueError(f"Unsupported gated act: {fuse_act!r}")
            self.is_swiglu, self.is_bwd, self.masked = fuse_act == "swiglu", bool(is_bwd), bool(masked)
            self.max_grid_ctas = max(1, int(num_sms) * 8)

        @_cute.kernel
        def kernel(self, mPre: T, mDout: T, mGS: T, mOut: T, gctas: I32):
            tidx, _, _ = _cute.arch.thread_idx()
            bidx, _, _ = _cute.arch.block_idx()
            mr, ic = mDout.shape[0], mDout.shape[1]
            iv = ic // 8
            iv_p2 = isinstance(iv, int) and (iv & (iv - 1)) == 0
            if _cutlass.const_expr(iv_p2):
                iv_sh = iv.bit_length() - 1
            else:
                iv_sh = 0
            if _cutlass.const_expr(self.is_bwd):
                bwd8 = _gated_bwd8_op(self.is_swiglu)
            else:
                fwd8 = _gated_fwd8_op(self.is_swiglu)

            ta64 = I64(mr)
            if _cutlass.const_expr(self.masked):
                sred = _cu_utils.SmemAllocator().allocate_tensor(I64, _cute.make_layout((256,)), byte_alignment=16)
                ne, lsum = I32(mGS.shape[0]), I64(0)
                for eit in _cutlass.range(0, (ne + I32(255)) >> I32(8)):
                    ei = (eit << I32(8)) + tidx
                    if ei < ne:
                        lsum = lsum + I64(_max_i32(mGS[ei], I32(0)))
                sred[tidx] = lsum
                _cute.arch.sync_threads()
                for ss in _cutlass.range_constexpr(8):
                    st = 128 >> ss
                    if tidx < I32(st):
                        sred[tidx] = sred[tidx] + sred[tidx + I32(st)]
                    _cute.arch.sync_threads()
                ta64 = sred[0]
                if ta64 > I64(mr):
                    ta64 = I64(mr)

            pb, ob, hrb = I64(mPre.iterator.toint()), I64(mOut.iterator.toint()), I64(iv * 16)
            if _cutlass.const_expr(self.is_bwd):
                db = I64(mDout.iterator.toint())
            gt64, gid, tot64 = I64(gctas) << I64(8), (I64(bidx) << I64(8)) + I64(tidx), I64(mr * iv)
            if _cutlass.const_expr(self.masked):
                act64 = ta64 * I64(iv)
            else:
                act64 = tot64
            # CuTe's dynamic range requires i32 trip counts. The grid-stride
            # products and byte addresses can still exceed 32 bits.
            na = I32(0)
            if gid < act64:
                na = I32((act64 - gid + gt64 - I64(1)) // gt64)
            for ita in _cutlass.range(0, na):
                idx = gid + I64(ita) * gt64
                if _cutlass.const_expr(iv_p2):
                    row = idx >> I64(iv_sh)
                else:
                    row = idx // I64(iv)
                go = (idx + row * I64(iv)) << I64(4)
                if _cutlass.const_expr(self.is_bwd):
                    bwd8(pb + go, pb + go + hrb, db + (idx << I64(4)), ob + go, ob + go + hrb)
                else:
                    fwd8(pb + go, pb + go + hrb, ob + (idx << I64(4)))
            if _cutlass.const_expr(self.masked):
                tail = tot64 - act64
                if tail > I64(0):
                    nt = I32(0)
                    if gid < tail:
                        nt = I32((tail - gid + gt64 - I64(1)) // gt64)
                    for itt in _cutlass.range(0, nt):
                        ti = act64 + gid + I64(itt) * gt64
                        if _cutlass.const_expr(self.is_bwd):
                            if _cutlass.const_expr(iv_p2):
                                tr = ti >> I64(iv_sh)
                            else:
                                tr = ti // I64(iv)
                            to = (ti + tr * I64(iv)) << I64(4)
                            _stg128_zero(ob + to)
                            _stg128_zero(ob + to + hrb)
                        else:
                            _stg128_zero(ob + (ti << I64(4)))

        def _launch_gated(self, s, mPre, mDout, mGS, mOut, mRef):
            gx = max(1, min(self.max_grid_ctas, (mRef.shape[0] * (mRef.shape[1] // 8) + 255) // 256))
            self.kernel(mPre, mDout, mGS, mOut, I32(gx)).launch(grid=(gx, 1, 1), block=(256, 1, 1), stream=s)

    class CuteGatedActFwdKernel(_CuteGatedActBase):
        """Persistent 128-bit SwiGLU/GeGLU forward kernel with compile-time ``masked`` option."""

        def __init__(self, *, fuse_act: str, masked: bool = False, num_sms: int = 148):
            super().__init__(fuse_act=fuse_act, is_bwd=False, masked=masked, num_sms=num_sms)

        @_cute.jit
        def __call__(self, s: CStream, mPre: T, mGS: T, mOut: T):
            self._launch_gated(s, mPre, mOut, mGS, mOut, mOut)

    class CuteGatedActBwdKernel(_CuteGatedActBase):
        """Persistent 128-bit single-pass SwiGLU/GeGLU backward kernel with compile-time ``masked`` option."""

        def __init__(self, *, fuse_act: str, masked: bool = False, num_sms: int = 148):
            super().__init__(fuse_act=fuse_act, is_bwd=True, masked=masked, num_sms=num_sms)

        @_cute.jit
        def __call__(self, s: CStream, mPre: T, mDout: T, mGS: T, mDpre: T):
            self._launch_gated(s, mPre, mDout, mGS, mDpre, mDout)

else:  # pragma: no cover
    CuteGmmFwdKernel = CuteGmmDownBwdFusedKernel = CuteGmmDrhsKernel = None
    CuteGatedActFwdKernel = CuteGatedActBwdKernel = None


__all__ = (
    "CuteGatedActBwdKernel",
    "CuteGatedActFwdKernel",
    "CuteGmmDownBwdFusedKernel",
    "CuteGmmDrhsKernel",
    "CuteGmmFwdKernel",
    "_normalize_cute_fuse_act",
    "_normalize_dh_act_bwd",
    "has_blackwell_cute_gmm_support",
    "is_cute_grouped_matmul_eligible",
)
