# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Unified Blackwell SM100/SM103 CuTe DSL 16-bit ``RMSNorm`` & ``RMSNormGated`` kernels.

Note:
    Omits ``from __future__ import annotations`` for CuTe DSL live type inspection.
"""

from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import _sm100_utils as u

_WARP_OFF, _DW_OFF = 128, 640
_RmsSpec = namedtuple("_RmsSpec", "dim g gated hw hg silu nbg eps off direct save xk gk wk ck ok dyk", defaults=(1,))


def resolve_cute_rms_tiling(group_size: int, n_groups: int = 1, *, is_gated: bool = False):
    """Return ``(mode, bv, ht, shfl_width)`` for 16-bit CuTe SM100 RMSNorm/RMSNormGated."""
    g, ng, gv = int(group_size), int(n_groups), int(group_size) // 8
    if g <= 0 or ng <= 0 or (g % 8) != 0 or gv < 1 or gv > (512 if is_gated else 1024):
        return "none", 0, 0, 0
    if gv == 16 and (ng == 1 or (ng % 2) == 0):
        return "warp", 128, 1, 16
    if gv in (32, 64):
        return "warp", 128, (1 if gv == 32 else 2), 32
    if gv <= 512:
        return "cta", max(32, ((gv + 31) // 32) * 32), 1, 32
    return "cta", max(128, (((gv + 1) // 2 + 31) // 32) * 32), 2, 32


def _layout(g: int, ng: int, gated: bool):
    mode, bv, ht, sw = resolve_cute_rms_tiling(g, ng, is_gated=gated)
    if mode == "none":
        raise ValueError(f"Unsupported CuTe RMSNorm tiling: g={g}, ng={ng}.")
    if mode == "cta":
        return mode, bv, ht, sw, False, 1, 1, ng
    gr = 128 // sw
    if ng == 1:
        return mode, 128, ht, sw, True, gr, 1, 1
    while gr > 1 and (ng % gr) != 0:
        gr //= 2
    return mode, gr * sw, ht, sw, False, 1, gr, ng // gr


def resolve_cute_rms_bwd_blocks(num_rows: int, dim: int, group_size: int, *, is_gated: bool = False) -> int:
    """Choose tail-wave-free persistent ``PB`` across active GPU SMs."""
    nr, ng, sms = int(num_rows), max(1, int(dim) // int(group_size)), u.get_num_sms()
    mode, bv, ht, _, mr, wr, _, ngp = _layout(int(group_size), ng, bool(is_gated))
    if mode == "warp":
        t = sms * (8 if ht == 1 else 6)
        return max(1, min(t, (nr + wr - 1) // wr)) if mr else max(1, min(nr, (t + ngp - 1) // ngp))
    mid = (3 if is_gated else 4) if bv <= 256 else (2 if is_gated else 3)
    t = sms * (2 if (ht == 2 or bv > 320) else (6 if bv <= 128 else mid))
    return max(1, min(nr, max(1, min(t, (t + ng - 1) // ng))))


def _act(p: str, silu: bool = False) -> str:
    a = f"  {p}mul.rn.f32 th0,gv0,0f3F000000; {p}tanh.approx.f32 th0,th0; {p}fma.rn.f32 sg0,th0,0f3F000000,0f3F000000;"
    b = f"  {p}mul.rn.f32 th1,gv1,0f3F000000; {p}tanh.approx.f32 th1,th1; {p}fma.rn.f32 sg1,th1,0f3F000000,0f3F000000;"
    return f"{a}\n{b}" + (f"\n  {p}mul.rn.f32 sg0,gv0,sg0; {p}mul.rn.f32 sg1,gv1,sg1;" if silu else "")


def _io(op: str, sl: int, rb: int, eb: int, px: str, f32: bool, off: int, mp: str, m: str = "cs") -> str:
    p, md, a = (f"@{mp} " if mp else ""), (f".{m}" if m else ""), (f"$0+{sl}" if sl else "$0")
    hd = f"  {p}ld.shared::cta.u64 pbase,[{a}];" + (f" {p}mad.lo.u64 p0,r64,{rb},pbase;" if rb else "")
    hd += f" {p}mad.lo.u64 p0,col_e,{eb},{'p0' if rb else 'pbase'};"
    a0, r0 = (f"p0+{off}" if off else "p0"), f"{{{px}0,{px}1,{px}2,{px}3}}"
    if not f32:
        return f"{hd}\n  {p}{op}.global{md}.v4.b32 {f'{r0},[{a0}]' if op == 'ld' else f'[{a0}],{r0}'};"
    r1, a1, c = f"{{{px}4,{px}5,{px}6,{px}7}}", f"p0+{off + 16}", f"{op}.global{md}.v4.f32"
    x = f"{r0},[{a0}]; {p}{c} {r1},[{a1}];" if op == "ld" else f"[{a0}],{r0}; {p}{c} [{a1}],{r1};"
    return f"{hd}\n  {p}{c} {x}"


def _load_wf(L: list[str], s: _RmsSpec, direct: bool, off: int = 0, mp: str = "") -> None:
    p, rnd, up, rp = (f"@{mp} " if mp else ""), (not direct) and s.ck != 0, u.unpack_pair_ptx, u.round_pair_ptx
    L.append(_io("ld", 16, 0, 4 if s.wk == 0 else 2, "wf" if s.wk == 0 else "_wp", s.wk == 0, off, mp, "nc"))
    if s.wk != 0:
        L.extend(x for w in range(4) for x in up(f"_wp{w}", f"wf{2 * w}", f"wf{2 * w + 1}", s.wk, pred=mp))
    if rnd and s.wk != s.ck:
        L.extend(x for w in range(4) for x in rp(f"wf{2 * w}", f"wf{2 * w + 1}", s.ck, pred=mp))
    if s.off != 0.0:
        v = float(np.asarray(s.off, np.dtype(jnp.bfloat16 if s.ck == 1 else jnp.float16)).astype(np.float32))
        oh = u.f32_hex(v if rnd else s.off)
        for w in range(4):
            L.append(f"  {p}add.rn.f32 wf{2 * w},wf{2 * w},{oh}; {p}add.rn.f32 wf{2 * w + 1},wf{2 * w + 1},{oh};")
        if rnd:
            L.extend(x for w in range(4) for x in rp(f"wf{2 * w}", f"wf{2 * w + 1}", s.ck, pred=mp))


def _reduce(L: list[str], regs: list[str], sw: int, nw: int, bar: bool, ps: int) -> None:
    L.extend(x for r in regs for x in u.shfl_reduce_sum_ptx(r, width=sw))
    if not bar:
        return
    L.append(f"  add.u32 sw_ping,$0,{_WARP_OFF}; add.u32 sw_ping,sw_ping,ping; add.u32 sw_slot,sw_ping,warp_off;")
    L.extend(f"  @pl0 st.shared::cta.f32 [sw_slot{f'+{i * 64}' if i else ''}],{r};" for i, r in enumerate(regs))
    L.append("  bar.sync 0;")
    for i, r in enumerate(regs):
        L.append(f"  ld.shared::cta.f32 {r},[sw_ping{f'+{i * 64}' if i else ''}];")
        L.extend(f"  ld.shared::cta.f32 tmp,[sw_ping+{i * 64 + wi * 4}]; add.rn.f32 {r},{r},tmp;" for wi in range(1, nw))
    L.append(f"  xor.b32 ping,ping,{ps};")


def _col_setup(L: list[str], mode: str, g: int, gv: int, bv: int, ht: int, sw: int, mr: bool):
    if mode == "warp":
        L.append(f"  shr.u32 slot,$4,{4 if sw == 16 else 5}; and.b32 lane_g,$4,{sw - 1}; setp.eq.u32 pl0,lane_g,0;")
        L.append(f"  mul.lo.u32 _t0,lane_g,8;{'' if mr else f' mad.lo.u32 _t0,slot,{g},_t0;'} cvt.u64.u32 col_e,_t0;")
        return "", ""
    L.append("  and.b32 _t0,$4,31; setp.eq.u32 pl0,_t0,0; setp.eq.u32 pt0,$4,0; shr.u32 warp_off,$4,5;")
    L.append("  shl.b32 warp_off,warp_off,2; mul.lo.u32 _t0,$4,8; cvt.u64.u32 col_e,_t0;")
    pa0, pa1 = ("" if (ht == 2 or gv == bv) else "pa0"), ("" if (ht != 2 or gv == 2 * bv) else "pa1")
    L.extend([f"  setp.lt.u32 pa0,$4,{gv};"] if pa0 else [])
    L.extend([f"  add.u32 _t0,$4,{bv}; setp.lt.u32 pa1,_t0,{gv};"] if pa1 else [])
    return pa0, pa1


def _build_fwd_ptx(s: _RmsSpec, n_rb: int) -> str:
    ng, up, pk, rp = s.dim // s.g, u.unpack_pair_ptx, u.pack_pair_ptx, u.round_pair_ptx
    mode, bv, ht, sw, mr, wr, _, _ = _layout(s.g, ng, s.gated)
    gv, nw, bar, gb, ga = s.g // 8, bv // 32, mode == "cta" and bv > 32, s.hg and (not s.nbg), s.hg and s.nbg
    te, w_eb, rnd = (32 if mode == "warp" else bv) * 8, (4 if s.wk == 0 else 2), (not s.direct) and s.ck != 0
    inv_g, eps_h, uid = u.f32_hex(1.0 / s.g), u.f32_hex(s.eps), f"rf_{abs(hash((s, n_rb))) & 0xFFFFFFFF:08x}"
    h16 = 2 in (s.xk, s.ok) or (s.hw and s.wk == 2) or (s.hg and s.gk == 2) or (rnd and s.ck == 2)
    f32s = ",".join(f"s{r}" for r in range(n_rb)) + (",wf0,wf1,wf2,wf3,wf4,wf5,wf6,wf7" if s.hw else "")
    wp = ",_wp0,_wp1,_wp2,_wp3" if (s.hw and s.wk in (1, 2)) else ""
    io16 = lambda op, sl, px, t, mp: _io(op, sl, s.dim * 2, 2, px, False, t * te * 2, mp)  # noqa: E731
    rc_n = lambda r: f"  mad.lo.u32 r_cur,step,{n_rb},$1; add.u32 r_cur,r_cur,{r};"  # noqa: E731
    L = [
        "{ .reg .u64 pbase,p0,col_e,r64; .reg .u32 step,r_cur,sr,nm1,slot,lane_g,warp_off,ping,sw_ping,sw_slot;",
        f"  .reg .b32 _t0,_t1,_sa,_sb,ob0,ob1,ob2,ob3{wp}; .reg .pred pa0,pa1,pl0,pt0,pv,pr,p_lt;",
        f"  .reg .f32 f0,f1,gv0,gv1,sg0,sg1,th0,th1,_sf,tmp,{f32s};",
        *(["  .reg .b16 _h0,_h1;"] if h16 else []),
        *(f"  .reg .b32 x{t}_{r}_0,x{t}_{r}_1,x{t}_{r}_2,x{t}_{r}_3;" for r in range(n_rb) for t in range(ht)),
        *(f"  .reg .b32 g{t}_0,g{t}_1,g{t}_2,g{t}_3;" for t in (range(ht) if s.hg else ())),
        *(["  .reg .f32 " + ",".join(f"u{k}" for k in range(ht * 8)) + ";"] if gb else []),
    ]
    A, E = L.append, L.extend
    pa_t = _col_setup(L, mode, s.g, gv, bv, ht, sw, mr)
    if s.hw and ht == 1:
        _load_wf(L, s, s.direct, mp=pa_t[0])
    A(f"  sub.u32 nm1,$3,1; mov.u32 step,0; mov.u32 ping,0;\nL_lp_{uid}: setp.lt.u32 p_lt,step,$2;")
    A(f"  @!p_lt bra L_dn_{uid};")
    if n_rb == 1:
        rc = f"add.u32 r_cur,$1,step; mad.lo.u32 r_cur,r_cur,{wr},slot;" if mr else "add.u32 r_cur,$1,step;"
        A(f"  {rc} setp.lt.u32 pv,r_cur,$3;" + (f" @!pv bra L_dn_{uid};" if mode == "cta" else ""))
        A("  cvt.u64.u32 r64,r_cur; mov.f32 s0,0f00000000;")
    else:
        A("  " + " ".join(f"mov.f32 s{r},0f00000000;" for r in range(n_rb)))
    for t in range(ht):
        mp = "pv" if mode == "warp" else pa_t[t]
        p = f"@{mp} " if mp else ""
        for r in range(n_rb):
            if n_rb > 1:
                A(f"{rc_n(r)} min.u32 sr,r_cur,nm1; cvt.u64.u32 r64,sr;")
            A(io16("ld", 0, f"x{t}_{r}_", t, mp) + (f"\n{io16('ld', 8, f'g{t}_', t, mp)}" if s.hg else ""))
        for r in range(n_rb):
            for w in range(4):
                e0, e1 = t * 8 + 2 * w, t * 8 + 2 * w + 1
                E(up(f"x{t}_{r}_{w}", "f0", "f1", s.xk, pred=mp))
                if gb:
                    E(up(f"g{t}_{w}", "gv0", "gv1", s.gk, pred=mp))
                    A(f"{_act(p, s.silu)}\n  {p}mul.rn.f32 u{e0},f0,sg0; {p}mul.rn.f32 u{e1},f1,sg1;")
                v0, v1 = (f"u{e0}", f"u{e1}") if gb else ("f0", "f1")
                A(f"  {p}fma.rn.f32 s{r},{v0},{v0},s{r}; {p}fma.rn.f32 s{r},{v1},{v1},s{r};")
    _reduce(L, [f"s{r}" for r in range(n_rb)], sw, nw, bar, n_rb * 64)
    sp = "pr" if (mode == "warp" or n_rb > 1) else "pt0"
    for r in range(n_rb):
        E([f"  fma.rn.f32 s{r},s{r},{inv_g},{eps_h};", *u.rsqrt_ieee_ptx(f"s{r}", "f0", "f1")])
        if s.save:
            if n_rb > 1:
                A(f"{rc_n(r)} setp.lt.u32 pr,r_cur,$3; and.pred pr,pr,pt0; @pr cvt.u64.u32 r64,r_cur;")
            elif mode == "warp":
                A("  and.pred pr,pl0,pv;")
            A(f"  @{sp} ld.shared::cta.u64 pbase,[$0+32]; @{sp} mad.lo.u64 p0,r64,{ng * 4},pbase;")
            if mode == "warp" and not mr:
                A(f"  @{sp} cvt.u64.u32 pbase,slot; @{sp} mad.lo.u64 p0,pbase,4,p0;")
            A(f"  @{sp} st.global.f32 [p0],s{r};")
    for t in range(ht):
        mp_b = "pv" if mode == "warp" else pa_t[t]
        if s.hw and ht == 2:
            _load_wf(L, s, s.direct, off=t * te * w_eb, mp=mp_b)
        for r in range(n_rb):
            if n_rb > 1:
                A(f"{rc_n(r)} setp.lt.u32 pr,r_cur,$3;")
                A((f"  and.pred pr,pr,{mp_b}; " if mp_b else "  ") + "@pr cvt.u64.u32 r64,r_cur;")
            mp = "pr" if n_rb > 1 else mp_b
            p = f"@{mp} " if mp else ""
            for w in range(4):
                e0, e1, xi = t * 8 + 2 * w, t * 8 + 2 * w + 1, f"x{t}_{r}_{w}"
                mv = [f"  {p}mov.f32 f0,u{e0}; {p}mov.f32 f1,u{e1};"]
                E(mv if gb else up(xi, "f0", "f1", s.xk, pred=mp))
                A(f"  {p}mul.rn.f32 f0,f0,s{r}; {p}mul.rn.f32 f1,f1,s{r};")
                E(rp("f0", "f1", s.ck, pred=mp) if rnd else ())
                if s.hw:
                    A(f"  {p}mul.rn.f32 f0,f0,wf{2 * w}; {p}mul.rn.f32 f1,f1,wf{2 * w + 1};")
                    E(rp("f0", "f1", s.ck, pred=mp) if (rnd and s.ok != s.ck) else ())
                if ga:
                    E(up(f"g{t}_{w}", "gv0", "gv1", s.gk, pred=mp))
                    A(f"{_act(p, s.silu)}\n  {p}mul.rn.f32 f0,f0,sg0; {p}mul.rn.f32 f1,f1,sg1;")
                A(pk(f"ob{w}", "f0", "f1", s.ok, pred=mp))
            A(io16("st", 24, "ob", t, mp))
    A(f"  add.u32 step,step,1; bra L_lp_{uid}; L_dn_{uid}: }}")
    return "\n".join(L)


def _build_bwd_ptx(s: _RmsSpec) -> str:
    ng, up, pk = s.dim // s.g, u.unpack_pair_ptx, u.pack_pair_ptx
    mode, bv, ht, sw, mr, wr, _, _ = _layout(s.g, ng, s.gated)
    gv, nw, bar, gb, ga = s.g // 8, bv // 32, mode == "cta" and bv > 32, s.hg and (not s.nbg), s.hg and s.nbg
    dw_reg, bvb, te, w_eb = s.hw and ht == 1, bv * 4, (32 if mode == "warp" else bv) * 8, (4 if s.wk == 0 else 2)
    inv_g, uid = u.f32_hex(1.0 / s.g), f"rb_{abs(hash(s)) & 0xFFFFFFFF:08x}"
    h16 = 2 in (s.xk, s.dyk) or (s.hw and s.wk == 2) or (s.hg and s.gk == 2)
    pxs, dwr = (("x", "y", "g") if s.hg else ("x", "y")), ("dw0,dw1,dw2,dw3,dw4,dw5,dw6,dw7" if dw_reg else "dwt0,dwt1")
    wp = ",_wp0,_wp1,_wp2,_wp3" if (s.hw and s.wk in (1, 2)) else ""
    io16 = lambda op, sl, px, t, mp: _io(op, sl, s.dim * 2, 2, px, False, t * te * 2, mp)  # noqa: E731
    L = [
        "{ .reg .u64 pbase,p0,col_e,r64; .reg .u32 step,r_cur,slot,lane_g,warp_off,ping,sw_ping,sw_slot,sdw;",
        f"  .reg .b32 _t0,_t1,_sa,_sb{wp}; .reg .pred pa0,pa1,pl0,pt0,pv,p_lt;",
        "  .reg .f32 fx0,fx1,fdy0,fdy1,gv0,gv1,sg0,sg1,th0,th1,ga0,ga1,gp0,gp1,xh0,xh1,dx0,dx1,dg0,dg1;",
        "  .reg .f32 rstd,dot,c1,_sf,tmp;",
        *(["  .reg .b16 _h0,_h1;"] if h16 else []),
        *([f"  .reg .f32 wf0,wf1,wf2,wf3,wf4,wf5,wf6,wf7,{dwr};"] if s.hw else []),
        *(f"  .reg .b32 {px}{t}_0,{px}{t}_1,{px}{t}_2,{px}{t}_3;" for t in range(ht) for px in pxs),
        *(["  .reg .f32 " + ",".join(f"{'cs' if gb else 'dz'}{k}" for k in range(ht * 8)) + ";"] if (gb or ga) else []),
    ]
    A, E = L.append, L.extend

    def _gb(p: str):
        A(f"  {p}sub.rn.f32 th0,0f3F800000,sg0; {p}sub.rn.f32 th1,0f3F800000,sg1;")
        if s.silu:
            A(f"  {p}mul.rn.f32 ga0,gv0,sg0; {p}mul.rn.f32 ga1,gv1,sg1;")
            A(f"  {p}fma.rn.f32 gp0,gv0,th0,0f3F800000; {p}mul.rn.f32 gp0,sg0,gp0;")
            A(f"  {p}fma.rn.f32 gp1,gv1,th1,0f3F800000; {p}mul.rn.f32 gp1,sg1,gp1;")
        else:
            A(f"  {p}mov.f32 ga0,sg0; {p}mov.f32 ga1,sg1; {p}mul.rn.f32 gp0,sg0,th0; {p}mul.rn.f32 gp1,sg1,th1;")

    def _xh(t: int, w: int, mp: str, p: str, p1: bool):
        e0, e1, yi = t * 8 + 2 * w, t * 8 + 2 * w + 1, f"y{t}_{w}"
        E(up(f"x{t}_{w}", "fx0", "fx1", s.xk, pred=mp))
        dz_mv = [f"  {p}mov.f32 fdy0,dz{e0}; {p}mov.f32 fdy1,dz{e1};"]
        E(up(yi, "fdy0", "fdy1", s.dyk, pred=mp) if (p1 or not ga) else dz_mv)
        if gb:
            E(up(f"g{t}_{w}", "gv0", "gv1", s.gk, pred=mp))
            if p1:
                gm = f"{'mul.rn.f32 ga0,gv0,sg0' if s.silu else 'mov.f32 ga0,sg0'};"
                gm += f" {p}{'mul.rn.f32 ga1,gv1,sg1' if s.silu else 'mov.f32 ga1,sg1'};"
                A(f"{_act(p)}\n  {p}mov.f32 cs{e0},sg0; {p}mov.f32 cs{e1},sg1;\n  {p}{gm}")
            else:
                A(f"  {p}mov.f32 sg0,cs{e0}; {p}mov.f32 sg1,cs{e1};")
                _gb(p)
            A(f"  {p}mul.rn.f32 xh0,fx0,ga0; {p}mul.rn.f32 xh1,fx1,ga1;")
        else:
            A(f"  {p}mov.f32 xh0,fx0; {p}mov.f32 xh1,fx1;")
        A(f"  {p}mul.rn.f32 xh0,xh0,rstd; {p}mul.rn.f32 xh1,xh1,rstd;")
        return e0, e1

    pa_t = _col_setup(L, mode, s.g, gv, bv, ht, sw, mr)
    if s.hw:
        if dw_reg:
            A("  " + " ".join(f"mov.f32 dw{k},0f00000000;" for k in range(8)))
        else:
            A(f"  shl.b32 sdw,$4,2; add.u32 sdw,sdw,$0; add.u32 sdw,sdw,{_DW_OFF}; mov.f32 tmp,0f00000000;")
            E(f"  st.shared::cta.f32 [sdw{f'+{k * bvb}' if k else ''}],tmp;" for k in range(ht * 8))
        if ht == 1:
            _load_wf(L, s, True, mp=pa_t[0])
    rc = f"add.u32 r_cur,$1,step; mad.lo.u32 r_cur,r_cur,{wr},slot; setp.lt.u32 pv,r_cur,$3;"
    rp = "@pv " if mr else ""
    A(f"  mov.u32 step,0; mov.u32 ping,0; L_lp_{uid}: setp.lt.u32 p_lt,step,$2; @!p_lt bra L_ep_{uid};")
    A((f"  {rc}" if mr else "  add.u32 r_cur,$1,step;") + "\n  cvt.u64.u32 r64,r_cur; mov.f32 dot,0f00000000;")
    A(f"  {rp}ld.shared::cta.u64 pbase,[$0+32]; {rp}mad.lo.u64 p0,r64,{ng * 4},pbase;")
    A("  cvt.u64.u32 pbase,slot; mad.lo.u64 p0,pbase,4,p0;" if (mode == "warp" and not mr) else "")
    A(f"  {rp}ld.global.nc.f32 rstd,[p0];")
    for t in range(ht):
        mp = "pv" if mr else pa_t[t]
        p = f"@{mp} " if mp else ""
        A(io16("ld", 0, f"x{t}_", t, mp) + "\n" + io16("ld", 24, f"y{t}_", t, mp))
        A(io16("ld", 8, f"g{t}_", t, mp) if s.hg else "")
        if s.hw and ht == 2:
            _load_wf(L, s, True, off=t * te * w_eb, mp=mp)
        for w in range(4):
            e0, e1 = _xh(t, w, mp, p, True)
            if ga:
                E(up(f"g{t}_{w}", "gv0", "gv1", s.gk, pred=mp))
                A(_act(p))
                _gb(p)
                A(f"  {p}mul.rn.f32 dg0,wf{2 * w},xh0; {p}mul.rn.f32 dg0,dg0,fdy0; {p}mul.rn.f32 dg0,dg0,gp0;")
                A(f"  {p}mul.rn.f32 dg1,wf{2 * w + 1},xh1; {p}mul.rn.f32 dg1,dg1,fdy1; {p}mul.rn.f32 dg1,dg1,gp1;")
                A(f"  {p}mul.rn.f32 fdy0,fdy0,ga0; {p}mul.rn.f32 fdy1,fdy1,ga1;")
                A(f"  {p}mov.f32 dz{e0},fdy0; {p}mov.f32 dz{e1},fdy1;\n{pk(f'g{t}_{w}', 'dg0', 'dg1', s.gk, pred=mp)}")
            if s.hw:
                if dw_reg:
                    d0, d1 = f"dw{2 * w}", f"dw{2 * w + 1}"
                    A(f"  {p}fma.rn.f32 {d0},fdy0,xh0,{d0}; {p}fma.rn.f32 {d1},fdy1,xh1,{d1};")
                else:
                    a0, a1 = (f"sdw+{e0 * bvb}" if e0 else "sdw"), f"sdw+{e1 * bvb}"
                    A(f"  {p}ld.shared::cta.f32 dwt0,[{a0}]; {p}ld.shared::cta.f32 dwt1,[{a1}];")
                    A(f"  {p}fma.rn.f32 dwt0,fdy0,xh0,dwt0; {p}fma.rn.f32 dwt1,fdy1,xh1,dwt1;")
                    A(f"  {p}st.shared::cta.f32 [{a0}],dwt0; {p}st.shared::cta.f32 [{a1}],dwt1;")
                A(f"  {p}mul.rn.f32 fdy0,fdy0,wf{2 * w}; {p}mul.rn.f32 fdy1,fdy1,wf{2 * w + 1};")
            A(f"  {p}fma.rn.f32 dot,fdy0,xh0,dot; {p}fma.rn.f32 dot,fdy1,xh1,dot;")
        A(io16("st", 48, f"g{t}_", t, mp) if ga else "")
    _reduce(L, ["dot"], sw, nw, bar, 64)
    A(f"  mul.rn.f32 c1,dot,{inv_g};")
    for t in range(ht):
        mp = "pv" if mr else pa_t[t]
        p = f"@{mp} " if mp else ""
        if s.hw and ht == 2:
            _load_wf(L, s, True, off=t * te * w_eb, mp=mp)
        for w in range(4):
            _xh(t, w, mp, p, False)
            A(f"  {p}mul.rn.f32 fdy0,fdy0,wf{2 * w}; {p}mul.rn.f32 fdy1,fdy1,wf{2 * w + 1};" if s.hw else "")
            A(f"  {p}neg.f32 xh0,xh0; {p}neg.f32 xh1,xh1; {p}fma.rn.f32 dx0,xh0,c1,fdy0; {p}fma.rn.f32 dx1,xh1,c1,fdy1;")
            A(f"  {p}mul.rn.f32 dx0,dx0,rstd; {p}mul.rn.f32 dx1,dx1,rstd;")
            if gb:
                A(f"  {p}mul.rn.f32 dg0,dx0,fx0; {p}mul.rn.f32 dg0,dg0,gp0; {p}mul.rn.f32 dx0,dx0,ga0;")
                A(f"  {p}mul.rn.f32 dg1,dx1,fx1; {p}mul.rn.f32 dg1,dg1,gp1; {p}mul.rn.f32 dx1,dx1,ga1;")
                A(pk(f"g{t}_{w}", "dg0", "dg1", s.gk, pred=mp))
            A(pk(f"x{t}_{w}", "dx0", "dx1", s.xk, pred=mp))
        A(io16("st", 40, f"x{t}_", t, mp) + (f"\n{io16('st', 48, f'g{t}_', t, mp)}" if gb else ""))
    A(f"  add.u32 step,step,1; bra L_lp_{uid}; L_ep_{uid}:")
    if s.hw:
        if mr:
            if dw_reg:
                A(f"  shl.b32 sdw,$4,2; add.u32 sdw,sdw,$0; add.u32 sdw,sdw,{_DW_OFF};")
                E(f"  st.shared::cta.f32 [sdw{f'+{k * bvb}' if k else ''}],dw{k};" for k in range(8))
            A(f"  bar.sync 0; setp.lt.u32 p_lt,$4,{sw}; @!p_lt bra L_dn_{uid};")
        for t in range(ht):
            mp, p = ("" if mr else pa_t[t]), ("" if (mr or not pa_t[t]) else f"@{pa_t[t]} ")
            if not mr and dw_reg:
                A(_io("st", 56, 0, 4, "dw", True, 0, mp, ""))
                continue
            for k in range(8):
                o0, rg = (t * 8 + k) * bvb, (range(1, wr) if mr else ())
                A(f"  {p}ld.shared::cta.f32 wf{k},[sdw{f'+{o0}' if o0 else ''}];")
                E(f"  ld.shared::cta.f32 tmp,[sdw+{o0 + ri * sw * 4}]; add.rn.f32 wf{k},wf{k},tmp;" for ri in rg)
            A(_io("st", 56, 0, 4, "wf", True, t * te * 4, mp, ""))
    A(f"L_dn_{uid}: }}")
    return "\n".join(x for x in L if x)


if u._HAS_CUTLASS_SM100:
    _T, _S, _Smem, _lay = u._cute.Tensor, u._cuda_drv.CUstream, u._cu_utils.SmemAllocator, u._cute.make_layout
    _tidx, _bidx, _sync = u._cute.arch.thread_idx, u._cute.arch.block_idx, u._cute.arch.sync_threads
    _I32, _I64, _U32, _F32 = u._cutlass.Int32, u._cutlass.Int64, u._cutlass.Uint32, u._cutlass.Float32
    # The CuTe AST preprocessor recognizes static branches by the literal name const_expr.
    const_expr, _su64, _OP_CACHE = u._cutlass.const_expr, u.store_u64_smem, {}

    def _get_5op(key, ptx_fn):
        if key not in _OP_CACHE:
            ptx = ptx_fn()

            @u._dsl_user_op
            def _op(sb: _U32, r0: _I32, r1: _I32, n: _I32, tid: _I32, *, loc=None, ip=None):
                args = [a.ir_value(loc=loc, ip=ip) for a in (sb, r0, r1, n, tid)]
                kw = {"has_side_effects": True, "is_align_stack": False, "asm_dialect": u._mlir_llvm.AsmDialect.AD_ATT}
                u._mlir_llvm.inline_asm(None, args, ptx, "r,r,r,r,r,~{memory}", **kw, loc=loc, ip=ip)

            _OP_CACHE[key] = _op
        return _OP_CACHE[key]

    class CuteRmsNormKernel:
        """Unified 8-slot Blackwell SM100 CuTe ``RMSNorm`` & ``RMSNormGated`` fwd/bwd kernel."""

        def __init__(self, s: _RmsSpec, bwd: bool):
            self.s, self.bwd = s, bool(bwd)
            self.mode, self.bv, self.ht, _, self.mr, self.wr, self.gr, self.gg = _layout(s.g, s.dim // s.g, s.gated)
            w = self.mode == "warp"
            if not self.bwd:
                self.n_rb = 1 if (w or s.gated) else (4 if self.ht == 1 else 2)
                self.n_steps, self.r_stride = (4 if (w or s.gated) else 2), (4 if w else self.n_rb * 2)
                self.rpc = self.wr * 4 if w else self.r_stride
                self.smem_u32 = (_WARP_OFF + max(128, 128 * self.n_rb)) // 4
            else:
                self.n_rb, self.r_stride, (self.n_steps, self.rpc) = 1, 1, ((4, 4 * self.wr) if w else (2, 2))
                need = s.hw and (self.ht == 2 or self.mr)
                self.smem_u32 = ((_DW_OFF + self.ht * 32 * self.bv) if need else 256) // 4

        @u._cute.kernel
        def kernel(self, x: _T, g: _T, w: _T, dy: _T, r: _T, o0: _T, o1: _T, o2: _T):
            tidx, _, _ = _tidx()
            bidx, _, _ = _bidx()
            n_rows, pb, s, I6 = _I32(x.shape[0]), _I32(o2.shape[0]), self.s, _I64
            if (bidx == _I32(0)) & (tidx == _I32(0)):
                if const_expr(not self.bwd or not s.hw):
                    o2[0, 0] = _F32(0.0)
                if const_expr((not self.bwd) and (not s.save)):
                    o1[0, 0] = _F32(0.0)
                if const_expr(self.bwd and (not s.hg)):
                    o1[0, 0] = g[0, 0]
            sb = _U32(_Smem().allocate_tensor(_U32, _lay((self.smem_u32,)), byte_alignment=128).iterator.toint())
            if const_expr(self.mr):
                gb, bx = _I32(0), bidx
            else:
                gb, bx = (bidx % _I32(self.gg)) * _I32(self.gr), bidx // _I32(self.gg)
            cb = I6(gb) * I6(s.g)
            cb2 = cb * I6(2)
            if tidx == _I32(0):
                _su64(sb, I6(x.iterator.toint()) + cb2)
                _su64(sb + _U32(8), I6(g.iterator.toint()) + cb2)
                _su64(sb + _U32(16), I6(w.iterator.toint()) + cb * I6(4 if s.wk == 0 else 2))
                if const_expr(not self.bwd):
                    _su64(sb + _U32(24), I6(o0.iterator.toint()) + cb2)
                    _su64(sb + _U32(32), I6(o1.iterator.toint()) + I6(gb) * I6(4))
                else:
                    _su64(sb + _U32(24), I6(dy.iterator.toint()) + cb2)
                    _su64(sb + _U32(32), I6(r.iterator.toint()) + I6(gb) * I6(4))
                    _su64(sb + _U32(40), I6(o0.iterator.toint()) + cb2)
                    _su64(sb + _U32(48), I6(o1.iterator.toint()) + cb2)
                    _su64(sb + _U32(56), I6(o2.iterator.toint()) + I6(bx) * I6(s.dim * 4) + cb * I6(4))
            _sync()
            if const_expr(not self.bwd):
                op = _get_5op(("rf", s, self.n_rb), lambda: _build_fwd_ptx(s, self.n_rb))
                op(sb, bx * _I32(self.r_stride), _I32(self.n_steps), n_rows, tidx)
            else:
                if const_expr(s.hw):
                    tot = n_rows
                    if const_expr(self.mr):
                        tot = (n_rows + _I32(self.wr - 1)) // _I32(self.wr)
                    bu = tot // pb
                    ru, ex, bxm = tot - bu * pb, _I32(0), tot - bu * pb
                    if bx < ru:
                        ex, bxm = _I32(1), bx
                    r_start, r_cnt = bx * bu + bxm, bu + ex
                else:
                    su = _I32(self.n_steps)
                    r_start, r_cnt = bx * su, su
                    if const_expr(not self.mr):
                        r_cnt = n_rows - r_start
                        if r_cnt > su:
                            r_cnt = su
                _get_5op(("rb", s), lambda: _build_bwd_ptx(s))(sb, r_start, r_cnt, n_rows, tidx)

        @u._cute.jit
        def __call__(self, stream: _S, x: _T, g: _T, w: _T, dy: _T, r: _T, o0: _T, o1: _T, o2: _T):
            if const_expr(self.bwd and self.s.hw):
                gx = _I32(o2.shape[0]) * _I32(self.gg)
            else:
                gx = ((_I32(x.shape[0]) + _I32(self.rpc - 1)) // _I32(self.rpc)) * _I32(self.gg)
            self.kernel(x, g, w, dy, r, o0, o1, o2).launch(grid=(gx, 1, 1), block=(self.bv, 1, 1), stream=stream)

    CuteRmsNormFwdKernel = CuteRmsNormBwdKernel = CuteRmsNormKernel
else:  # pragma: no cover

    def _missing(*_, **__):
        u.require_cutlass_sm100()

    CuteRmsNormKernel = CuteRmsNormFwdKernel = CuteRmsNormBwdKernel = _missing


def _rms_ffi(bwd: bool, n: int, d: int, g: int, x_dt, pb: int, kw: dict):
    u.require_cutlass_sm100()
    n, d, g, pb, x_dt = int(n), int(d), int(g), int(pb), jnp.dtype(x_dt)
    kn = ("gate_dtype", "w_dtype", "compute_dtype", "out_dtype", "dy_dtype")
    g_dt, w_dt, c_dt, o_dt, dy_dt = (x_dt if kw.get(k) is None else jnp.dtype(kw[k]) for k in kn)
    hw, hg, ss = bool(kw.get("has_weight", True)), bool(kw.get("has_gate", False)), bool(kw.get("save_stats", False))
    direct = True if bwd else (bool(kw.get("fp32_scale", True)) or u.dtype_kind(c_dt) == 0)
    ks = [u.dtype_kind(t) for t in (x_dt, g_dt, w_dt, c_dt, x_dt if bwd else o_dt, dy_dt)]
    eps, off = float(kw.get("eps", 1e-6)), float(kw.get("scale_offset", 0.0))
    fl = (bool(kw.get("is_gated", False)), hw, hg, str(kw.get("activation", "silu")) == "silu")
    fl += (bool(kw.get("norm_before_gate", False)), eps, off, direct, False if bwd else ss)
    s = _RmsSpec(d, g, *fl, ks[0], ks[1], ks[2], 0 if bwd else ks[3], ks[4], ks[5] if bwd else 1)
    S, ng, f32 = jax.ShapeDtypeStruct, d // g, jnp.float32
    bits = "_".join(str(int(v)) for v in (*s[2:7], s.direct, s.save, *s[11:]))
    tag = f"{'b' if bwd else 'f'}_{d}_{g}_{bits}_{u.f32_hex(eps)}_{u.f32_hex(off)}"
    gs, ws, gt = (n, d) if hg else (1, 1), (d if hw else 1,), ("N" if hg else None)
    x_s, g_s, w_s = S((n, d), x_dt), S(gs, g_dt), S(ws, w_dt)
    if not bwd:
        ins = (x_s, g_s, w_s, S((1, 1), x_dt), S((1, 1), f32))
        outs = (S((n, d), o_dt), S((n, ng) if ss else (1, 1), f32), S((1, 1), f32))
        it, ot = ("N", gt, None, None, None), ("N", "N" if ss else None, None)
    else:
        ins, outs = (x_s, g_s, w_s, S((n, d), dy_dt), S((n, ng), f32)), (x_s, g_s, S((pb, d) if hw else (1, 1), f32))
        it, ot = ("N", gt, None, "N", "N"), ("N", gt, "PB" if hw else None)
    ckw = {"in_specs": ins, "out_specs": outs, "in_sym_tags": it, "out_sym_tags": ot, "tag": tag}
    return u.build_cute_tvm_ffi_call(CuteRmsNormKernel(s, bwd), **ckw, prefix="ejkernel_cute_rms")


def get_cute_rms_norm_fwd_ffi(num_rows: int, dim: int, group_size: int, x_dtype, **kw):
    """Return cached symbolic-``N`` CuTe SM100 unified forward FFI callable."""
    return _rms_ffi(False, num_rows, dim, group_size, x_dtype, 1, kw)


def get_cute_rms_norm_bwd_ffi(num_rows: int, num_blocks: int, dim: int, group_size: int, x_dtype, **kw):
    """Return cached symbolic-``(N, PB)`` CuTe SM100 unified Stage-1 backward FFI callable."""
    return _rms_ffi(True, num_rows, dim, group_size, x_dtype, num_blocks, kw)
