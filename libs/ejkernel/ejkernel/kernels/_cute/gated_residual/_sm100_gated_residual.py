# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Unified Blackwell SM100/SM103 CuTe DSL ``gated_residual`` kernels.

Note:
    Omits ``from __future__ import annotations`` for CuTe DSL live type inspection.
"""

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import _sm100_utils as u

_WARP_OFF, _BWD_DW_OFF = 128, 512
_InFwd = namedtuple("_InFwd", "hc h hw eps off direct save xk yk wk nwk uk ck ok")
_InBwd = namedtuple("_InBwd", "hc h hw off xk yk wk nwk uk dsk dnk")
_Mm = namedtuple("_Mm", "hc h uk nk ok bwd")
_IjFwd = namedtuple("_IjFwd", "hc h xk yk wk ok")
_IjBwd = namedtuple("_IjBwd", "hc h yk wk gk")


def resolve_cute_inject_norm_tiling(hidden: int, hc_count: int) -> tuple[str, int]:
    """Return ``(mode, bv)`` for 16-bit CuTe SM100 ``inject_rms_norm``/``inject``, or ``("none", 0)``."""
    h, hc = int(hidden), int(hc_count)
    if hc < 1 or hc > 16 or h < 64 or h > 4096 or (h % 8) != 0:
        return "none", 0
    return ("cta_hc4" if hc == 4 else "cta_gen"), max(32, (((h // 8) + 31) // 32) * 32)


def _elem_tiling(hidden: int, hc_count: int) -> tuple[int, int, int]:
    h, hc = int(hidden), int(hc_count)
    if hc < 1 or hc > 16 or h < 64 or h > 4096 or (h % 8) != 0:
        return 0, 0, 0
    gv = h // 8
    bv = 192 if (gv % 192 == 0) else (160 if (gv % 160 == 0) else min(256, max(32, ((gv + 31) // 32) * 32)))
    return gv, bv, (gv + bv - 1) // bv


def _bwd_ctas(h: int, hc: int, hw: bool, f32e: bool) -> int:
    mode, bv = resolve_cute_inject_norm_tiling(h, hc)
    if mode == "none":
        return 4
    tbl = (6, 4, 2, 2, 2) if f32e else (8, 6, 4, 3, 2)
    ctas = tbl[0 if bv <= 64 else (1 if bv <= 128 else (2 if bv <= 256 else (3 if bv <= 384 else 4)))]
    return max(1, min(ctas, max(1, (200 * 1024) // max(1024, _BWD_DW_OFF + (hc * 8 * bv * 4 if hw else 0)))))


def resolve_cute_inject_norm_bwd_blocks(n: int, h: int, hc: int, hw: bool, f32e: bool = False) -> int:
    """Choose tail-wave-free 1.00-wave persistent ``PB`` across active GPU SMs."""
    return max(1, min(u.get_num_sms() * _bwd_ctas(int(h), int(hc), True, bool(f32e)), int(n))) if hw else 1


def _w1(ld: bool, ptr: str, reg: str, wk: int) -> str:
    if wk == 0:
        return f"  {'ld.global.nc.f32' if ld else 'st.global.f32'} {f'{reg},[{ptr}]' if ld else f'[{ptr}],{reg}'};"
    if ld and wk == 1:
        a = f"  ld.global.nc.b16 _h0,[{ptr}]; mov.b32 _t0,{{_h0,_h0}};"
        return f"{a}\n  and.b32 _t0,_t0,0xffff0000; mov.b32 {reg},_t0;"
    if ld:
        return f"  ld.global.nc.b16 _h0,[{ptr}]; cvt.f32.f16 {reg},_h0;"
    op = "cvt.rn.bf16x2.f32" if wk == 1 else "cvt.rn.f16x2.f32"
    return f"  {op} _t0,{reg},{reg}; mov.b32 {{_h0,_h1}},_t0; st.global.b16 [{ptr}],_h0;"


def _ptr(sl: int, rb: int = 0, cb: int = 0, col: int = 0, dst: str = "p0", ci: bool = False) -> str:
    a, r = (f"$0+{sl}" if sl else "$0"), ("pbase" if rb else dst)
    s = f"  ld.shared::cta.u64 {r},[{a}];" + (f" mad.lo.u64 {dst},r64,{rb},pbase;" if rb else "")
    if cb:
        s += f"\n  {'cvt.u64.u32 pbase,c_idx; ' if ci else ''}mad.lo.u64 {dst},{'pbase' if ci else 'c64'},{cb},{dst};"
    if col in (1, 2):
        return s + f" add.u64 {dst},{dst},col16;" * col
    return s + (f"\n  cvt.u64.u32 pbase,$2; shl.b64 pbase,pbase,{col}; add.u64 {dst},{dst},pbase;" if col else "")


def _v4(op: str, sl: int, rb: int, cb: int, col: int, px: str, p: str = "", ci: bool = False) -> str:
    rg = f"{{{px}0,{px}1,{px}2,{px}3}}"
    ins = f"ld.global.cs.v4.b32 {rg},[p0];" if op == "ld" else f"st.global.cs.v4.b32 [p0],{rg};"
    return f"{_ptr(sl, rb, cb, col, ci=ci)}\n  {p}{ins}"


def _nw_ld(ptr: str, nwk: int, off: int = 0, mp: str = "") -> str:
    p, a0 = (f"@{mp} " if mp else ""), (f"{ptr}+{off}" if off else ptr)
    if nwk != 0:
        return f"  {p}ld.global.nc.v4.b32 {{nw0,nw1,nw2,nw3}},[{a0}];"
    c = f"  {p}ld.global.nc.v4.f32"
    return f"{c} {{nwf0,nwf1,nwf2,nwf3}},[{a0}];\n{c} {{nwf4,nwf5,nwf6,nwf7}},[{ptr}+{off + 16}];"


def _wred(L: list[str], regs: list[str], nw: int, ps: int, load_all: bool = True) -> None:
    L.extend(x for r in regs for x in u.shfl_reduce_sum_ptx(r, width=32))
    if nw <= 1:
        return
    L.append(f"  add.u32 sw_ping,$0,{_WARP_OFF}; add.u32 sw_ping,sw_ping,ping; shr.u32 _t0,$2,5;")
    L.append("  shl.b32 _t0,_t0,2; add.u32 sw_slot,sw_ping,_t0;")
    L.extend(f"  @pl0 st.shared::cta.f32 [sw_slot{f'+{i * 64}' if i else ''}],{r};" for i, r in enumerate(regs))
    L.append("  bar.sync 0;")
    for i, r in enumerate(regs):
        q = "@pt0 " if (i > 0 and not load_all) else ""
        L.append(f"  {q}ld.shared::cta.f32 {r},[sw_ping{f'+{i * 64}' if i else ''}];")
        for wi in range(1, nw):
            L.append(f"  {q}ld.shared::cta.f32 tmp,[sw_ping+{i * 64 + wi * 4}]; {q}add.rn.f32 {r},{r},tmp;")
    L.append(f"  xor.b32 ping,ping,{ps};")


def _hdr(gv: int, uid: str, red: bool = False) -> list[str]:
    c16 = "cvt.u64.u32 col16,$2; shl.b64 col16,col16,4; mov.u32 step,0;"
    lp = f"L_rl_{uid}: setp.lt.u32 p_lt,step,$1; @!p_lt bra L_dn_{uid}; cvt.u64.u32 r64,step;"
    if red:
        a = f"  setp.lt.u32 pa,$2,{gv}; and.b32 _t0,$2,31; setp.eq.u32 pl0,_t0,0; setp.eq.u32 pt0,$2,0;"
        return [a, f"  {c16} mov.u32 ping,0;", lp]
    return [f"  setp.lt.u32 pa,$2,{gv}; @!pa bra L_dn_{uid}; {c16}", lp]


def _cl(u: str, hc: int, x: str = "c", t: str = "") -> str:
    return f"  mov.u32 c_idx,0;\nL_{x}l_{u}: setp.lt.u32 p_clt,c_idx,{hc}; @!p_clt bra L_{x}d_{u};{t}"


def _ce(u: str, x: str = "c") -> str:
    return f"  add.u32 c_idx,c_idx,1; bra L_{x}l_{u}; L_{x}d_{u}:"


def _z(px: str, n: int = 8) -> str:
    return "  " + " ".join(f"mov.f32 {px}{i},0f00000000;" for i in range(n))


def _build_in_fwd_ptx(s: _InFwd, nw: int) -> str:
    up, pk, rp = u.unpack_pair_ptx, u.pack_pair_ptx, u.round_pair_ptx
    gv, mp = s.h // 8, ("" if s.h // 8 == nw * 32 else "pa")
    p, hb, xrb, wrb = (f"@{mp} " if mp else ""), s.h * 2, 8 * s.h, (16 if s.wk == 0 else 8)
    nwsb, invh, epsh = s.h * (4 if s.nwk == 0 else 2), u.f32_hex(1.0 / s.h), u.f32_hex(s.eps)
    uid, rnd = f"inf_{abs(hash((s, nw))) & 0xFFFFFFFF:08x}", (not s.direct) and s.ck != 0
    dt = np.dtype(jnp.bfloat16 if s.ck == 1 else jnp.float16)
    oh = "" if s.off == 0.0 else u.f32_hex(float(np.asarray(s.off, dt).astype(np.float32)) if rnd else s.off)
    h16 = 2 in (s.xk, s.yk, s.uk, s.ok, s.wk) or (s.hw and s.nwk == 2) or (rnd and s.ck == 2)
    nwd = "  .reg .f32 nwf0,nwf1,nwf2,nwf3,nwf4,nwf5,nwf6,nwf7;" if s.nwk == 0 else "  .reg .b32 nw0,nw1,nw2,nw3;"
    L = [
        "{ .reg .u64 pbase,p0,pnw,r64,col16; .reg .u32 step,ping,sw_ping,sw_slot; .reg .pred pa,pl0,pt0,p_lt;",
        "  .reg .b32 _t0,_t1,_sa,_sb,y0,y1,y2,y3; .reg .f32 f0,f1,g0,g1,_sf,tmp,w0,w1,w2,w3,sq0,sq1,sq2,sq3;",
        "  .reg .b32 u0_0,u0_1,u0_2,u0_3,u1_0,u1_1,u1_2,u1_3,u2_0,u2_1,u2_2,u2_3,u3_0,u3_1,u3_2,u3_3;",
        *(["  .reg .b16 _h0,_h1;"] if h16 else []),
        *([nwd] if s.hw else []),
        *_hdr(gv, uid, True),
        _ptr(16, wrb),
    ]
    A, E = L.append, L.extend
    if s.wk == 0:
        A("  ld.global.nc.v4.f32 {w0,w1,w2,w3},[p0];")
    else:
        E(["  ld.global.nc.v2.b32 {y0,y1},[p0];", *up("y0", "w0", "w1", s.wk), *up("y1", "w2", "w3", s.wk)])
    A(f"{_v4('ld', 8, hb, 0, 1, 'y', p)}\n{_ptr(0, xrb, col=1)}")
    E(f"  {p}ld.global.cs.v4.b32 {{u{c}_0,u{c}_1,u{c}_2,u{c}_3}},[p0{f'+{c * hb}' if c else ''}];" for c in range(4))
    A(_z("sq", 4))
    for w in range(4):
        E(up(f"y{w}", "g0", "g1", s.yk))
        for c in range(4):
            E(up(f"u{c}_{w}", "f0", "f1", s.xk))
            A(f"  fma.rn.f32 f0,g0,w{c},f0; fma.rn.f32 f1,g1,w{c},f1;\n{pk(f'u{c}_{w}', 'f0', 'f1', s.uk)}")
            E(up(f"u{c}_{w}", "f0", "f1", s.uk))
            A(f"  {p}fma.rn.f32 sq{c},f0,f0,sq{c}; {p}fma.rn.f32 sq{c},f1,f1,sq{c};")
    A(_ptr(32, xrb, col=1))
    E(f"  {p}st.global.cs.v4.b32 [p0{f'+{c * hb}' if c else ''}],{{u{c}_0,u{c}_1,u{c}_2,u{c}_3}};" for c in range(4))
    _wred(L, ["sq0", "sq1", "sq2", "sq3"], nw, 256)
    for c in range(4):
        E([f"  fma.rn.f32 sq{c},sq{c},{invh},{epsh};", *u.rsqrt_ieee_ptx(f"sq{c}", "f0", "f1")])
    if s.save:
        A("  @pt0 ld.shared::cta.u64 pbase,[$0+48]; @pt0 mad.lo.u64 p0,r64,16,pbase;")
        A("  @pt0 st.global.v4.f32 [p0],{sq0,sq1,sq2,sq3};")
    A(_ptr(40, xrb, col=1) + (f"\n{_ptr(24, col=2 if s.nwk == 0 else 1, dst='pnw')}" if s.hw else ""))
    for c in range(4):
        if s.hw:
            A(_nw_ld("pnw", s.nwk, c * nwsb, mp))
        for w in range(4):
            E([*up(f"u{c}_{w}", "f0", "f1", s.uk), f"  mul.rn.f32 f0,f0,sq{c}; mul.rn.f32 f1,f1,sq{c};"])
            E(rp("f0", "f1", s.ck) if rnd else ())
            if s.hw:
                nv = [f"  mov.f32 g0,nwf{2 * w}; mov.f32 g1,nwf{2 * w + 1};"]
                E(nv if s.nwk == 0 else up(f"nw{w}", "g0", "g1", s.nwk))
                E(rp("g0", "g1", s.ck) if (rnd and s.nwk != s.ck) else ())
                if oh:
                    A(f"  add.rn.f32 g0,g0,{oh}; add.rn.f32 g1,g1,{oh};")
                    E(rp("g0", "g1", s.ck) if rnd else ())
                A("  mul.rn.f32 f0,f0,g0; mul.rn.f32 f1,f1,g1;")
                E(rp("f0", "f1", s.ck) if (rnd and s.ok != s.ck) else ())
            A(pk(f"u{c}_{w}", "f0", "f1", s.ok))
        A(f"  {p}st.global.cs.v4.b32 [p0{f'+{c * hb}' if c else ''}],{{u{c}_0,u{c}_1,u{c}_2,u{c}_3}};")
    A(f"  add.u32 step,step,1; bra L_rl_{uid}; L_dn_{uid}: }}")
    return "\n".join(L)


def _build_in_bwd_ptx(s: _InBwd, bv: int) -> str:
    up, pk = u.unpack_pair_ptx, u.pack_pair_ptx
    gv, nw, mp = s.h // 8, bv // 32, ("" if s.h // 8 == bv else "pa")
    p, bvb, hb, xrb = (f"@{mp} " if mp else ""), bv * 4, s.h * 2, s.hc * s.h * 2
    web, nwsb, rrb = (4 if s.wk == 0 else 2), s.h * (4 if s.nwk == 0 else 2), s.hc * 4
    wrb, invh, oh = s.hc * web, u.f32_hex(1.0 / s.h), u.f32_hex(s.off)
    uid = f"inb_{abs(hash((s, bv))) & 0xFFFFFFFF:08x}"
    h16 = 2 in (s.xk, s.yk, s.uk, s.dsk, s.dnk) or s.wk in (1, 2) or (s.hw and s.nwk == 2)
    nwd = "  .reg .f32 nwf0,nwf1,nwf2,nwf3,nwf4,nwf5,nwf6,nwf7;" if s.nwk == 0 else "  .reg .b32 nw0,nw1,nw2,nw3;"
    L = [
        "{ .reg .u64 pbase,p0,r64; .reg .u32 step,c_idx,ping,sw_ping,sw_slot,sdw0,sdw_c;",
        "  .reg .pred pa,pl0,pt0,p_lt,p_clt; .reg .b32 _t0,_t1,_sa,_sb,y0,y1,y2,y3,u0,u1,u2,u3;",
        "  .reg .b32 ds0,ds1,ds2,ds3,dn0,dn1,dn2,dn3; .reg .f32 rstd0,winj0,dot0,asum0,bsum0;",
        "  .reg .f32 dsub0,dsub1,dsub2,dsub3,dsub4,dsub5,dsub6,dsub7,f0,f1,g0,g1,wv0,wv1,_sf,tmp;",
        *(["  .reg .b16 _h0,_h1;"] if h16 else []),
        *([nwd] if s.hw else []),
    ]
    A, E = L.append, L.extend
    sdw_c = f"  mad.lo.u32 sdw_c,c_idx,{8 * bvb},sdw0;"
    nw_rd = f"{_ptr(24, cb=nwsb, col=5 if s.nwk == 0 else 4, ci=True)}\n{_nw_ld('p0', s.nwk, mp=mp)}"

    def _prep_w(w: int, acc: bool):
        a0, a1 = ("sdw_c" if w == 0 else f"sdw_c+{2 * w * bvb}"), f"sdw_c+{(2 * w + 1) * bvb}"
        if acc and s.hw:
            A(f"  {p}ld.shared::cta.f32 wv0,[{a0}]; {p}ld.shared::cta.f32 wv1,[{a1}];")
        E([*up(f"u{w}", "f0", "f1", s.uk), "  mul.rn.f32 f0,f0,rstd0; mul.rn.f32 f1,f1,rstd0;"])
        E(up(f"dn{w}", "g0", "g1", s.dnk))
        if s.hw:
            if acc:
                A("  fma.rn.f32 wv0,g0,f0,wv0; fma.rn.f32 wv1,g1,f1,wv1;")
                A(f"  {p}st.shared::cta.f32 [{a0}],wv0; {p}st.shared::cta.f32 [{a1}],wv1;")
            nv = [f"  mov.f32 wv0,nwf{2 * w}; mov.f32 wv1,nwf{2 * w + 1};"]
            E(nv if s.nwk == 0 else up(f"nw{w}", "wv0", "wv1", s.nwk))
            if s.off != 0.0:
                A(f"  add.rn.f32 wv0,wv0,{oh}; add.rn.f32 wv1,wv1,{oh};")
            A("  mul.rn.f32 g0,g0,wv0; mul.rn.f32 g1,g1,wv1;")

    A(f"  setp.lt.u32 pa,$2,{gv}; and.b32 _t0,$2,31; setp.eq.u32 pl0,_t0,0; setp.eq.u32 pt0,$2,0;")
    if s.hw:
        A(f"  shl.b32 sdw0,$2,2; add.u32 sdw0,sdw0,$0; add.u32 sdw0,sdw0,{_BWD_DW_OFF}; mov.f32 tmp,0f00000000;")
        A(f"{_cl(uid, s.hc, 'z')}\n{sdw_c}")
        E(f"  st.shared::cta.f32 [sdw_c{f'+{e * bvb}' if e else ''}],tmp;" for e in range(8))
        A(_ce(uid, "z"))
    A(f"  mov.u32 step,0; mov.u32 ping,0;\nL_rl_{uid}: setp.lt.u32 p_lt,step,$1;")
    A(f"  @!p_lt bra L_rd_{uid}; cvt.u64.u32 r64,step;\n{_v4('ld', 8, hb, 0, 4, 'y', p)}\n{_z('dsub')}")
    A(f"{_cl(uid, s.hc, 'c', ' cvt.u64.u32 r64,step;')}\n{_ptr(32, rrb, 4, ci=True)}\n  ld.global.nc.f32 rstd0,[p0];")
    E(_v4("ld", sl, xrb, hb, 4, px, p, True) for sl, px in ((0, "u"), (40, "ds"), (48, "dn")))
    A(f"{nw_rd}\n{sdw_c}" if s.hw else "")
    A("  mov.f32 dot0,0f00000000; mov.f32 asum0,0f00000000; mov.f32 bsum0,0f00000000;")
    for w in range(4):
        _prep_w(w, True)
        A(f"  {p}fma.rn.f32 dot0,g0,f0,dot0; {p}fma.rn.f32 dot0,g1,f1,dot0;")
        E([*up(f"ds{w}", "wv0", "wv1", s.dsk), "  fma.rn.f32 wv0,g0,rstd0,wv0; fma.rn.f32 wv1,g1,rstd0,wv1;"])
        E(up(f"y{w}", "g0", "g1", s.yk))
        A(f"  {p}fma.rn.f32 asum0,wv0,g0,asum0; {p}fma.rn.f32 asum0,wv1,g1,asum0;")
        A(f"  {p}fma.rn.f32 bsum0,f0,g0,bsum0; {p}fma.rn.f32 bsum0,f1,g1,bsum0;")
    _wred(L, ["dot0", "asum0", "bsum0"], nw, 192, load_all=False)
    A(f"  mul.rn.f32 dot0,dot0,{invh}; cvt.u64.u32 r64,step; @!pt0 bra L_sdw_{uid};")
    A("  mul.rn.f32 tmp,rstd0,dot0; neg.f32 tmp,tmp; fma.rn.f32 asum0,tmp,bsum0,asum0;")
    A(f"{_ptr(72, wrb, web, ci=True)}\n{_w1(False, 'p0', 'asum0', s.wk)}")
    A(f"L_sdw_{uid}:\n{_ptr(16, wrb, web, ci=True)}\n{_w1(True, 'p0', 'winj0', s.wk)}" + (f"\n{nw_rd}" if s.hw else ""))
    for w in range(4):
        _prep_w(w, False)
        E(up(f"ds{w}", "wv0", "wv1", s.dsk))
        A("  neg.f32 f0,f0; neg.f32 f1,f1; fma.rn.f32 f0,f0,dot0,g0; fma.rn.f32 f1,f1,dot0,g1;")
        A("  fma.rn.f32 f0,f0,rstd0,wv0; fma.rn.f32 f1,f1,rstd0,wv1;")
        A(f"  fma.rn.f32 dsub{2 * w},f0,winj0,dsub{2 * w}; fma.rn.f32 dsub{2 * w + 1},f1,winj0,dsub{2 * w + 1};")
        A(pk(f"u{w}", "f0", "f1", s.xk))
    A(f"{_v4('st', 56, xrb, hb, 4, 'u', p, True)}\n{_ce(uid, 'c')}")
    E(pk(f"u{w}", f"dsub{2 * w}", f"dsub{2 * w + 1}", s.yk) for w in range(4))
    A(f"  cvt.u64.u32 r64,step;\n{_v4('st', 64, hb, 0, 4, 'u', p)}\n  add.u32 step,step,1; bra L_rl_{uid}; L_rd_{uid}:")
    if s.hw:
        A("  ld.shared::cta.u64 r64,[$0+80]; cvt.u64.u32 pbase,$2; shl.b64 pbase,pbase,5; add.u64 r64,r64,pbase;")
        A(f"{_cl(uid, s.hc, 'f')}\n{sdw_c}")
        E(f"  {p}ld.shared::cta.f32 dsub{e},[sdw_c{f'+{e * bvb}' if e else ''}];" for e in range(8))
        A(f"  cvt.u64.u32 pbase,c_idx; mad.lo.u64 p0,pbase,{s.h * 4},r64;")
        A(f"  {p}st.global.v4.f32 [p0],{{dsub0,dsub1,dsub2,dsub3}};")
        A(f"  {p}st.global.v4.f32 [p0+16],{{dsub4,dsub5,dsub6,dsub7}};\n{_ce(uid, 'f')}")
    A("}")
    return "\n".join(x for x in L if x)


def _build_mm_ptx(s: _Mm) -> str:
    up, pk = u.unpack_pair_ptx, u.pack_pair_ptx
    gv, hb, xrb, ihc = s.h // 8, s.h * 2, s.hc * s.h * 2, u.f32_hex(1.0 / s.hc)
    uid = f"mm_{abs(hash(s)) & 0xFFFFFFFF:08x}"
    sig = "  mul.rn.f32 tmp,{x},0f3F000000; tanh.approx.f32 tmp,tmp; fma.rn.f32 {d},tmp,0f3F000000,0f3F000000;"
    L = [
        "{ .reg .u64 pbase,p0,r64,c64,col16; .reg .u32 step,c_idx; .reg .b32 _t0,_t1,u0,u1,u2,u3,n0,n1,n2,n3;",
        "  .reg .f32 f0,f1,g0,g1,s0,s1,tmp,a0,a1,a2,a3,a4,a5,a6,a7; .reg .pred pa,p_lt,p_clt;",
        *(["  .reg .b16 _h0,_h1;"] if 2 in (s.uk, s.nk, s.ok) else []),
        *_hdr(gv, uid),
    ]
    A, E = L.append, L.extend
    if not s.bwd:
        A(_z("a"))
    else:
        A(_v4("ld", 16, hb, 0, 1, "u"))
        for w in range(4):
            E(up(f"u{w}", f"a{2 * w}", f"a{2 * w + 1}", s.ok))
            A(f"  mul.rn.f32 a{2 * w},a{2 * w},{ihc}; mul.rn.f32 a{2 * w + 1},a{2 * w + 1},{ihc};")
    A(_cl(uid, s.hc, "c", " cvt.u64.u32 c64,c_idx;"))
    A(f"{_v4('ld', 0, xrb, hb, 1, 'u')}\n{_v4('ld', 8, xrb, hb, 1, 'n')}")
    for w in range(4):
        E([*up(f"u{w}", "f0", "f1", s.uk), sig.format(d="s0", x="f0"), sig.format(d="s1", x="f1")])
        E(up(f"n{w}", "g0", "g1", s.nk))
        if not s.bwd:
            A(f"  fma.rn.f32 a{2 * w},s0,g0,a{2 * w}; fma.rn.f32 a{2 * w + 1},s1,g1,a{2 * w + 1};")
        else:
            A(f"  mul.rn.f32 f0,a{2 * w},s0; mul.rn.f32 f1,a{2 * w + 1},s1;\n{pk(f'n{w}', 'f0', 'f1', s.nk)}")
            A("  sub.rn.f32 tmp,0f3F800000,s0; mul.rn.f32 f0,f0,tmp; mul.rn.f32 f0,f0,g0;")
            A("  sub.rn.f32 tmp,0f3F800000,s1; mul.rn.f32 f1,f1,tmp; mul.rn.f32 f1,f1,g1;")
            A(pk(f"u{w}", "f0", "f1", s.uk))
    if s.bwd:
        A(f"{_v4('st', 32, xrb, hb, 1, 'u')}\n{_v4('st', 40, xrb, hb, 1, 'n')}")
    A(_ce(uid, "c"))
    if not s.bwd:
        for w in range(4):
            A(f"  mul.rn.f32 f0,a{2 * w},{ihc}; mul.rn.f32 f1,a{2 * w + 1},{ihc};\n{pk(f'u{w}', 'f0', 'f1', s.ok)}")
        A(_v4("st", 32, hb, 0, 1, "u"))
    A(f"  add.u32 step,step,1; bra L_rl_{uid}; L_dn_{uid}: }}")
    return "\n".join(L)


def _build_ij_fwd_ptx(s: _IjFwd) -> str:
    gv, hb, xrb, web = s.h // 8, s.h * 2, s.hc * s.h * 2, (4 if s.wk == 0 else 2)
    uid, up, pk = f"ijf_{abs(hash(s)) & 0xFFFFFFFF:08x}", u.unpack_pair_ptx, u.pack_pair_ptx
    L = [
        "{ .reg .u64 pbase,p0,r64,c64,col16; .reg .u32 step,c_idx; .reg .b32 _t0,_t1,y0,y1,y2,y3,u0,u1,u2,u3;",
        "  .reg .f32 f0,f1,g0,g1,winj; .reg .pred pa,p_lt,p_clt;",
        *(["  .reg .b16 _h0,_h1;"] if (2 in (s.xk, s.yk, s.ok) or s.wk in (1, 2)) else []),
        *_hdr(gv, uid),
        f"{_v4('ld', 8, hb, 0, 1, 'y')}\n{_cl(uid, s.hc, 'c', ' cvt.u64.u32 c64,c_idx;')}",
        f"{_ptr(16, s.hc * web, web)}\n{_w1(True, 'p0', 'winj', s.wk)}\n{_v4('ld', 0, xrb, hb, 1, 'u')}",
    ]
    for w in range(4):
        L.extend([*up(f"y{w}", "g0", "g1", s.yk), *up(f"u{w}", "f0", "f1", s.xk)])
        L.append(f"  fma.rn.f32 f0,g0,winj,f0; fma.rn.f32 f1,g1,winj,f1;\n{pk(f'u{w}', 'f0', 'f1', s.ok)}")
    L.append(f"{_v4('st', 32, xrb, hb, 1, 'u')}\n{_ce(uid, 'c')} add.u32 step,step,1; bra L_rl_{uid}; L_dn_{uid}: }}")
    return "\n".join(L)


def _build_ij_bwd_ptx(s: _IjBwd, bv: int) -> str:
    up, pk = u.unpack_pair_ptx, u.pack_pair_ptx
    gv, nw, mp = s.h // 8, bv // 32, ("" if s.h // 8 == bv else "pa")
    p, hb, xrb, web = (f"@{mp} " if mp else ""), s.h * 2, s.hc * s.h * 2, (4 if s.wk == 0 else 2)
    wrb, uid = s.hc * web, f"ijb_{abs(hash((s, bv))) & 0xFFFFFFFF:08x}"
    L = [
        "{ .reg .u64 pbase,p0,r64,c64,col16; .reg .u32 step,c_idx,ping,sw_ping,sw_slot;",
        "  .reg .pred pa,pl0,pt0,p_lt,p_clt; .reg .b32 _t0,_t1,_sa,_sb,y0,y1,y2,y3,gb0,gb1,gb2,gb3;",
        "  .reg .f32 f0,f1,g0,g1,winj,aw,_sf,tmp,d0,d1,d2,d3,d4,d5,d6,d7;",
        *(["  .reg .b16 _h0,_h1;"] if (2 in (s.yk, s.gk) or s.wk in (1, 2)) else []),
        *_hdr(gv, uid, True),
        f"{_v4('ld', 0, hb, 0, 1, 'y', p)}\n{_z('d')}\n{_cl(uid, s.hc, 'c', ' cvt.u64.u32 c64,c_idx;')}",
        f"{_ptr(8, wrb, web)}\n{_w1(True, 'p0', 'winj', s.wk)}",
        f"{_v4('ld', 16, xrb, hb, 1, 'gb', p)}\n  mov.f32 aw,0f00000000;",
    ]
    for w in range(4):
        L.extend([*up(f"y{w}", "f0", "f1", s.yk), *up(f"gb{w}", "g0", "g1", s.gk)])
        L.append(f"  {p}fma.rn.f32 aw,g0,f0,aw; {p}fma.rn.f32 aw,g1,f1,aw;")
        L.append(f"  fma.rn.f32 d{2 * w},g0,winj,d{2 * w}; fma.rn.f32 d{2 * w + 1},g1,winj,d{2 * w + 1};")
    _wred(L, ["aw"], nw, 64)
    L.append(f"  @!pt0 bra L_nw_{uid};\n{_ptr(40, wrb, web)}\n{_w1(False, 'p0', 'aw', s.wk)}")
    L.append(f"L_nw_{uid}:\n{_ce(uid, 'c')}")
    L.extend(pk(f"y{w}", f"d{2 * w}", f"d{2 * w + 1}", s.yk) for w in range(4))
    L.append(f"{_v4('st', 32, hb, 0, 1, 'y', p)}\n  add.u32 step,step,1; bra L_rl_{uid}; L_dn_{uid}: }}")
    return "\n".join(L)


if u._HAS_CUTLASS_SM100:
    _T, _S, _Smem, _lay = u._cute.Tensor, u._cuda_drv.CUstream, u._cu_utils.SmemAllocator, u._cute.make_layout
    _tidx, _bidx, _sync = u._cute.arch.thread_idx, u._cute.arch.block_idx, u._cute.arch.sync_threads
    _I32, _I64, _U32, _F32 = u._cutlass.Int32, u._cutlass.Int64, u._cutlass.Uint32, u._cutlass.Float32
    # CuTe recognizes static conditions by the literal name const_expr, not aliases.
    const_expr, _su64, _OP_CACHE = u._cutlass.const_expr, u.store_u64_smem, {}

    def _get_3op(key, ptx_fn):
        if key not in _OP_CACHE:
            ptx = ptx_fn()

            @u._dsl_user_op
            def _op(sb: _U32, rc: _I32, idx: _I32, *, loc=None, ip=None):
                args = [a.ir_value(loc=loc, ip=ip) for a in (sb, rc, idx)]
                kw = {"has_side_effects": True, "is_align_stack": False, "asm_dialect": u._mlir_llvm.AsmDialect.AD_ATT}
                u._mlir_llvm.inline_asm(None, args, ptx, "r,r,r,~{memory}", **kw, loc=loc, ip=ip)

            _OP_CACHE[key] = _op
        return _OP_CACHE[key]

    class CuteGr7Kernel:
        """Unified 7-slot SM100 CuTe kernel for ``inject_rms_norm`` fwd, ``mix_mean``, and ``inject``."""

        def __init__(self, key, ptx_fn, cfg, rbs):
            self.key, self.ptx_fn = key, ptx_fn
            self.bv, self.ht, self.rpc, self.smem_u32, self.use_2d, self.mb, self.zf, self.zg = cfg
            self.rb0, self.rb1, self.rb2, self.rb3, self.rb4, self.rb5, self.rb6 = rbs

        @u._cute.kernel
        def kernel(self, a: _T, b: _T, c: _T, d: _T, e: _T, f: _T, g: _T):
            tidx, _, _ = _tidx()
            bidx, bidy, _ = _bidx()
            r0, I6 = bidx * _I32(self.rpc), _I64
            if (bidx == _I32(0)) & (bidy == _I32(0)) & (tidx == _I32(0)):
                if const_expr(self.zf):
                    f[0, 0] = _F32(0.0)
                if const_expr(self.zg):
                    g[0, 0] = _F32(0.0)
            rc = _I32(a.shape[0]) - r0
            if rc > _I32(self.rpc):
                rc = _I32(self.rpc)
            sb = _U32(_Smem().allocate_tensor(_U32, _lay((self.smem_u32,)), byte_alignment=128).iterator.toint())
            rs = I6(r0)
            if tidx == _I32(0):
                _su64(sb, I6(a.iterator.toint()) + rs * I6(self.rb0))
                _su64(sb + _U32(8), I6(b.iterator.toint()) + rs * I6(self.rb1))
                _su64(sb + _U32(16), I6(c.iterator.toint()) + rs * I6(self.rb2))
                _su64(sb + _U32(24), I6(d.iterator.toint()) + rs * I6(self.rb3))
                _su64(sb + _U32(32), I6(e.iterator.toint()) + rs * I6(self.rb4))
                _su64(sb + _U32(40), I6(f.iterator.toint()) + rs * I6(self.rb5))
                _su64(sb + _U32(48), I6(g.iterator.toint()) + rs * I6(self.rb6))
            _sync()
            idx = tidx
            if const_expr(self.use_2d):
                idx = bidy * _I32(self.bv) + tidx
            _get_3op(self.key, self.ptx_fn)(sb, rc, idx)

        @u._cute.jit
        def __call__(self, stream: _S, a: _T, b: _T, c: _T, d: _T, e: _T, f: _T, g: _T):
            gx = (_I32(a.shape[0]) + _I32(self.rpc - 1)) // _I32(self.rpc)
            kn = self.kernel(a, b, c, d, e, f, g)
            if const_expr(self.mb > 0):
                kn.launch(grid=(gx, self.ht, 1), block=(self.bv, 1, 1), min_blocks_per_mp=self.mb, stream=stream)
            else:
                kn.launch(grid=(gx, self.ht, 1), block=(self.bv, 1, 1), stream=stream)

    class CuteInjectRmsNormBwdKernel:
        """Blackwell SM100 ultra-lean (``<= 48 regs/thr``) 1.00-wave persistent Stage-1 backward kernel."""

        def __init__(self, s: _InBwd):
            self.s = s
            mode, self.bv = resolve_cute_inject_norm_tiling(s.h, s.hc)
            if mode == "none" or (s.hw and s.hc * 8 * self.bv * 4 > 65536):
                raise ValueError(f"Unsupported inject_rms_norm bwd tiling: hc={s.hc}, h={s.h}.")
            self.mb = _bwd_ctas(s.h, s.hc, s.hw, s.hw and s.nwk == 0)
            self.smem_u32 = (_BWD_DW_OFF + (s.hc * 8 * self.bv * 4 if s.hw else 0)) // 4

        @u._cute.kernel
        def kernel(self, a: _T, b: _T, c: _T, d: _T, e: _T, f: _T, g: _T, h: _T, i: _T, j: _T, k: _T):
            tidx, _, _ = _tidx()
            bidx, _, _ = _bidx()
            s, n, I6 = self.s, _I32(a.shape[0]), _I64
            if const_expr(not s.hw):
                if (bidx == _I32(0)) & (tidx == _I32(0)):
                    k[0, 0] = _F32(0.0)
                r0 = bidx * _I32(4)
                rc = n - r0
                if rc > _I32(4):
                    rc = _I32(4)
            else:
                pb = _I32(k.shape[0])
                br = n // pb
                rr, ex, bm = n - br * pb, _I32(0), n - br * pb
                if bidx < rr:
                    ex, bm = _I32(1), bidx
                r0, rc = bidx * br + bm, br + ex
            sb = _U32(_Smem().allocate_tensor(_U32, _lay((self.smem_u32,)), byte_alignment=128).iterator.toint())
            rs, xrb, hb, wrb = I6(r0), I6(s.hc * s.h * 2), I6(s.h * 2), I6(s.hc * (4 if s.wk == 0 else 2))
            if tidx == _I32(0):
                _su64(sb, I6(a.iterator.toint()) + rs * xrb)
                _su64(sb + _U32(8), I6(b.iterator.toint()) + rs * hb)
                _su64(sb + _U32(16), I6(c.iterator.toint()) + rs * wrb)
                _su64(sb + _U32(24), I6(d.iterator.toint()))
                _su64(sb + _U32(32), I6(e.iterator.toint()) + rs * I6(s.hc * 4))
                _su64(sb + _U32(40), I6(f.iterator.toint()) + rs * xrb)
                _su64(sb + _U32(48), I6(g.iterator.toint()) + rs * xrb)
                _su64(sb + _U32(56), I6(h.iterator.toint()) + rs * xrb)
                _su64(sb + _U32(64), I6(i.iterator.toint()) + rs * hb)
                _su64(sb + _U32(72), I6(j.iterator.toint()) + rs * wrb)
                _su64(sb + _U32(80), I6(k.iterator.toint()) + I6(bidx) * I6(s.hc * s.h * 4))
            _sync()
            _get_3op(("inb", s, self.bv), lambda: _build_in_bwd_ptx(s, self.bv))(sb, rc, tidx)

        @u._cute.jit
        def __call__(self, stream: _S, a: _T, b: _T, c: _T, d: _T, e: _T, f: _T, g: _T, h: _T, i: _T, j: _T, k: _T):
            if const_expr(self.s.hw):
                gx = _I32(k.shape[0])
            else:
                gx = (_I32(a.shape[0]) + _I32(3)) // _I32(4)
            lc = {"grid": (gx, 1, 1), "block": (self.bv, 1, 1), "min_blocks_per_mp": self.mb}
            self.kernel(a, b, c, d, e, f, g, h, i, j, k).launch(**lc, stream=stream)
else:  # pragma: no cover

    def _missing(*_, **__):
        u.require_cutlass_sm100()

    CuteGr7Kernel = CuteInjectRmsNormBwdKernel = _missing


def _ffi_prep(n: int, hc: int, h: int, dts):
    u.require_cutlass_sm100()
    n, hc, h, dts = int(n), int(hc), int(h), tuple(jnp.dtype(t) for t in dts)
    return n, hc, h, hc * h, dts, tuple(u.dtype_kind(t) for t in dts), jax.ShapeDtypeStruct, jnp.float32


def _gr_ffi(kobj, ins, outs, it, ot, tag: str):
    kw = {"in_specs": ins, "out_specs": outs, "in_sym_tags": it, "out_sym_tags": ot, "tag": tag}
    return u.build_cute_tvm_ffi_call(kobj, **kw, prefix="ejkernel_cute_gr")


def get_cute_inject_rms_norm_fwd_ffi(n: int, hc: int, h: int, hw: bool, eps: float, off: float, f32s, sv, dts):
    """Return cached symbolic-``N`` CuTe SM100 ``inject_rms_norm`` forward FFI."""
    n, hc, h, d, dts, ks, S, f32 = _ffi_prep(n, hc, h, dts)
    mode, bv = resolve_cute_inject_norm_tiling(h, hc)
    if mode != "cta_hc4":
        raise ValueError(f"Unsupported inject_rms_norm tiling: hc={hc}, h={h}.")
    s = _InFwd(hc, h, bool(hw), float(eps), float(off), bool(f32s) or ks[5] == 0, bool(sv), *ks)
    mb = 4 if bv <= 128 else (2 if (s.hw and s.nwk == 0) else (4 if bv <= 256 else (3 if bv <= 384 else 2)))
    cfg = (bv, 1, 4, 160, False, mb, False, not sv)
    rbs = (8 * h, h * 2, 16 if s.wk == 0 else 8, 0, 8 * h, 8 * h, 16 * bool(sv))
    k = CuteGr7Kernel(("inf", s, bv), lambda: _build_in_fwd_ptx(s, bv // 32), cfg, rbs)
    kt = "".join(str(x) for x in ks)
    tag = f"inf_{hc}_{h}_{int(s.hw)}_{int(s.direct)}_{int(s.save)}_{kt}_{u.f32_hex(s.eps)}_{u.f32_hex(s.off)}"
    ins = (S((n, d), dts[0]), S((n, h), dts[1]), S((n, hc), dts[2]), S((d if hw else 1,), dts[3]))
    outs = (S((n, d), dts[4]), S((n, d), dts[6]), S((n, hc) if sv else (1, 1), f32))
    return _gr_ffi(k, ins, outs, ("N", "N", "N", None), ("N", "N", "N" if sv else None), tag)


def get_cute_inject_rms_norm_bwd_ffi(n: int, pb: int, hc: int, h: int, hw: bool, off: float, dts):
    """Return cached symbolic-``(N, PB)`` CuTe SM100 ``inject_rms_norm`` Stage-1 backward FFI."""
    n, hc, h, d, dts, ks, S, f32 = _ffi_prep(n, hc, h, dts)
    pb, s = int(pb), _InBwd(hc, h, bool(hw), float(off), *ks)
    tag = f"inb_{hc}_{h}_{int(s.hw)}_{''.join(str(x) for x in ks)}_{u.f32_hex(s.off)}"
    sd, sh, sc = S((n, d), dts[4]), S((n, h), dts[1]), S((n, hc), dts[2])
    ins = (sd, sh, sc, S((d if hw else 1,), dts[3]), S((n, hc), f32), S((n, d), dts[5]), S((n, d), dts[6]))
    outs = (S((n, d), dts[0]), sh, sc, S((pb, d) if hw else (1, 1), f32))
    it, ot = ("N", "N", "N", None, "N", "N", "N"), ("N", "N", "N", "PB" if hw else None)
    return _gr_ffi(CuteInjectRmsNormBwdKernel(s), ins, outs, it, ot, tag)


def get_cute_gr5_ffi(kind: str, n: int, hc: int, h: int, dts):
    """Return cached symbolic-``N`` CuTe SM100 FFI for ``mmf``, ``mmb``, ``ijf``, or ``ijb``."""
    n, hc, h, d, dts, ks, S, f32 = _ffi_prep(n, hc, h, dts)
    hb, rb, dm, dmf = h * 2, hc * h * 2, S((1, 1), dts[0]), S((1, 1), f32)
    tag = f"{kind}_{hc}_{h}_{''.join(str(x) for x in ks)}"
    if kind in ("mmf", "mmb"):
        _, bv, ht = _elem_tiling(h, hc)
        s, b = _Mm(hc, h, ks[0], ks[1], ks[2], kind == "mmb"), kind == "mmb"
        rbs = (rb, rb, hb, 0, rb, rb, 0) if b else (rb, rb, 0, 0, hb, 0, 0)
        k = CuteGr7Kernel(("mm", s), lambda: _build_mm_ptx(s), (bv, ht, 2 if b else 4, 16, True, 0, not b, True), rbs)
        ins = (S((n, d), dts[0]), S((n, d), dts[1]), S((n, h), dts[2]) if b else dm, dm)
        outs = (ins[0], ins[1], dmf) if b else (S((n, h), dts[2]), dmf, dmf)
        it, ot = ("N", "N", "N" if b else None, None), ("N", "N" if b else None, None)
    elif kind == "ijf":
        _, bv, ht = _elem_tiling(h, hc)
        s, rbs = _IjFwd(hc, h, *ks), (rb, hb, hc * (4 if ks[2] == 0 else 2), 0, rb, 0, 0)
        k = CuteGr7Kernel(("ijf", s), lambda: _build_ij_fwd_ptx(s), (bv, ht, 4, 16, True, 0, True, True), rbs)
        ins, outs = (S((n, d), dts[0]), S((n, h), dts[1]), S((n, hc), dts[2]), dm), (S((n, d), dts[3]), dmf, dmf)
        it, ot = ("N", "N", "N", None), ("N", None, None)
    else:
        mode, bv = resolve_cute_inject_norm_tiling(h, hc)
        if mode == "none":
            raise ValueError(f"Unsupported inject bwd tiling: hc={hc}, h={h}.")
        s, wrb = _IjBwd(hc, h, *ks), hc * (4 if ks[1] == 0 else 2)
        cfg, rbs = (bv, 1, 4, 64, False, 0, False, True), (hb, wrb, rb, 0, hb, wrb, 0)
        k = CuteGr7Kernel(("ijb", s, bv), lambda: _build_ij_bwd_ptx(s, bv), cfg, rbs)
        ins = (S((n, h), dts[0]), S((n, hc), dts[1]), S((n, d), dts[2]), dm)
        outs, it, ot = (ins[0], ins[1], dmf), ("N", "N", "N", None), ("N", "N", None)
    return _gr_ffi(k, ins, outs, it, ot, tag)
