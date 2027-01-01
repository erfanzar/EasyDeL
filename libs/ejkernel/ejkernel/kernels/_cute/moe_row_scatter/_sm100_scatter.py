# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100/SM103 CUTLASS CuTe DSL token-stationary ``moe_row_scatter`` & ``scatter_dot`` kernels (v2)."""

import hashlib

import jax
import jax.numpy as jnp

from .. import _sm100_utils as _u

_SCATTER_BV, _DOT_SMEM_CHUNK = 128, 16
_ksz = lambda k: 4 if k == 0 else 2  # noqa: E731
_a = lambda b, o: f"{b} + {o}" if o else b  # noqa: E731
_uid = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()[:10]  # noqa: E731


def resolve_cute_scatter_tiling(hidden: int, x_dtype) -> tuple[int, int, int]:
    """Return ``(vec, bv, h_tiles)`` for Blackwell CuTe ``moe_row_scatter`` (no dot), or ``(0, 0, 0)``."""
    h, v = int(hidden), 8 if int(jnp.dtype(x_dtype).itemsize) == 2 else 4
    return (v, _SCATTER_BV, 1) if (h >= 2 * v and h % v == 0 and h // v <= 2048) else (0, 0, 0)


def resolve_cute_scatter_dot_tiling(hidden: int, x_dtype) -> tuple[int, int]:
    """Return ``(vec, bv)`` for Blackwell CuTe ``moe_row_scatter`` (with ``dot_with``), or ``(0, 0)``."""
    h, v = int(hidden), 8 if int(jnp.dtype(x_dtype).itemsize) == 2 else 4
    return (v, max(32, ((h // v + 31) // 32) * 32)) if (h >= 2 * v and h % v == 0 and h // v <= 512) else (0, 0)


def _ldv(E, ptr: str, pr: str, k: int, vec: int = 0, c: str = "nc", pred: str = ""):
    p, v = f"@{pred} " if pred else "", vec or (4 if k == 0 else 8)
    if k == 0:
        for i in range(v // 4):
            E(f"  {p}ld.global.{c}.v4.f32 {{{', '.join(f'{pr}{4 * i + j}' for j in range(4))}}}, [{_a(ptr, 16 * i)}];")
    else:
        E(f"  {p}ld.global.{c}.v{v // 2}.b32 {{{', '.join(f'{pr}{i}' for i in range(v // 2))}}}, [{ptr}];")


def _stcs(E, ptr: str, off: int, src: str, k: int, vec: int, pred: str = "", z: bool = False):
    p = f"@{pred} " if pred else ""
    if k == 0:
        for i in range(vec // 4):
            rg = "{zf, zf, zf, zf}" if z else f"{{{', '.join(f'{src}{4 * i + j}' for j in range(4))}}}"
            E(f"  {p}st.global.cs.v4.f32 [{_a(ptr, off + 16 * i)}], {rg};")
    else:
        n = vec // 2
        rg = f"{{{', '.join(['zb'] * n if z else [f'{src}{i}' for i in range(n)])}}}"
        E(f"  {p}st.global.cs.v{n}.b32 [{_a(ptr, off)}], {rg};")


def _scpack(E, X, ptr: str, wr: str, ok: int, vec: int, hs: bool, pbf: bool, pred: str = ""):
    p = f"@{pred} " if pred else ""
    if pbf and not hs and ok == 1:
        return _stcs(E, ptr, 0, "x", 1, 8, pred)
    if not pbf and ok == 0:
        if hs:
            X(f"  {p}mul.rn.f32 f{e}, xf{e}, {wr};" for e in range(vec))
        return _stcs(E, ptr, 0, "f" if hs else "xf", 0, vec, pred)
    for w in range(4 if pbf else vec // 2):
        if pbf:
            X(_u.unpack_pair_ptx(f"x{w}", "xf0", "xf1", 1, pred=pred))
        a0, a1 = ("xf0", "xf1") if pbf else (f"xf{2 * w}", f"xf{2 * w + 1}")
        if ok == 0:
            op = f"mul.rn.f32 f{{i}}, {{a}}, {wr}" if hs else "mov.f32 f{i}, {a}"
            E(f"  {p}{op.format(i=2 * w, a=a0)};\n  {p}{op.format(i=2 * w + 1, a=a1)};")
        else:
            if hs:
                E(f"  {p}mul.rn.f32 f0, {a0}, {wr};\n  {p}mul.rn.f32 f1, {a1}, {wr};")
            E(_u.pack_pair_ptx(f"o{w}", "f0" if hs else a0, "f1" if hs else a1, ok, pred=pred))
    _stcs(E, ptr, 0, "f" if ok == 0 else "o", ok, 8 if pbf else vec, pred)


def _ld_ds(E, X, pd: str, ps: str, j0: int, cnt: int, al: int, hs: bool, sk: int):
    step = 4 if cnt == 4 and al >= 4 else (2 if cnt >= 2 and al >= 2 else 1)
    for ptr, ty, pr in ((pd, "s32", "i"), *((ps, "f32", "w") for _ in (0,) if hs and sk == 0)):
        for m in range(0, cnt, step):
            rg = f"{{{', '.join(f'{pr}{m + r}' for r in range(step))}}}" if step > 1 else f"{pr}{m}"
            E(f"  ld.global.nc{f'.v{step}' if step > 1 else ''}.{ty} {rg}, [{_a(ptr, (j0 + m) * 4)}];")
    if not hs or sk == 0:
        return
    wo = j0 * 2
    if step >= 2:
        if step == 4:
            E(f"  ld.global.nc.v2.b32 {{wb0, wb1}}, [{_a(ps, wo)}];")
        else:
            X(f"  ld.global.nc.b32 wb{i}, [{_a(ps, wo + 4 * i)}];" for i in range(cnt // 2))
        for i in range(cnt // 2):
            X(_u.unpack_pair_ptx(f"wb{i}", f"w{2 * i}", f"w{2 * i + 1}", sk))
    else:
        for m in range(cnt):
            a = _a(ps, wo + m * 2)
            if sk == 1:
                E(f"  ld.global.nc.u16 _hu0, [{a}];\n  cvt.u32.u16 _u0, _hu0;\n  mov.b32 _t0, _u0;")
                E(f"  shl.b32 _t0, _t0, 16;\n  mov.b32 w{m}, _t0;")
            else:
                E(f"  ld.global.nc.b16 _h0, [{a}];\n  cvt.f32.f16 w{m}, _h0;")


def _mzero(E, orb: int, ok: int, vec: int, u: str):
    E(f"L_zero_{u}:\nL_zqloop_{u}:\n  setp.lt.s32 p_zquad, z_rem, 4;\n  @p_zquad bra L_ztloop_{u};")
    E(f"  ld.global.nc.u32 m4, [pmask];\n  setp.eq.u32 p_zskip, m4, 16843009;\n  @p_zskip bra L_zqnext_{u};")
    E(f"  setp.eq.u32 p_zall, m4, 0;\n  @!p_zall bra L_zqmix_{u};")
    for m in range(4):
        _stcs(E, "pout", m * orb, "", ok, vec, z=True)
    E(f"  bra L_zqnext_{u};\nL_zqmix_{u}:\n  mov.b32 _t0, m4;")
    for m, mk in enumerate(("255", "65280", "16711680", "0xff000000")):
        E(f"  and.b32 _t1, _t0, {mk};\n  setp.eq.b32 pz, _t1, 0;")
        _stcs(E, "pout", m * orb, "", ok, vec, "pz", z=True)
    E(f"L_zqnext_{u}:\n  add.u64 pmask, pmask, 4;\n  add.u64 pout, pout, {4 * orb};\n  sub.s32 z_rem, z_rem, 4;")
    E(f"  bra L_zqloop_{u};\nL_ztloop_{u}:\n  setp.le.s32 p_zquad, z_rem, 0;\n  @p_zquad bra L_done_{u};")
    E("  ld.global.nc.u8 _u0, [pmask];\n  setp.eq.u32 pz, _u0, 0;")
    _stcs(E, "pout", 0, "", ok, vec, "pz", z=True)
    E(f"  add.u64 pmask, pmask, 1;\n  add.u64 pout, pout, {orb};\n  sub.s32 z_rem, z_rem, 1;\n  bra L_ztloop_{u};")


def _build_scatter_ptx(cfg: tuple) -> str:
    h, k, vec, xk, sck, ok, hs, sn, vm = cfg
    u = _uid(f"sc2_{h}_{k}_{vec}_{xk}_{sck}_{ok}_{int(hs)}_{int(sn)}_{int(vm)}")
    xrb, orb, drb, srb = h * _ksz(xk), h * _ksz(ok), k * 4, k * _ksz(sck) if hs else 0
    direct, al = (not hs) and xk == ok, 4 if k % 4 == 0 else (2 if k % 2 == 0 else 1)
    preload, rty = direct and 2 <= k <= 12, ".f32" if xk == 0 else ".b32"
    lines: list[str] = []
    E, X = lines.append, lines.extend
    is_l = ", ".join(f"i{m}" for m in range(k if preload else 4))
    E(f"{{\n  .reg .u64 px, pdst, psc, pout, pmask, p0, r64;\n  .reg .s32 t_rem, z_rem, max_out, {is_l};")
    E(f"  .reg .b32 _t0, _t1, zb;\n  .reg .f32 zf;\n  .reg {rty} x0, x1, x2, x3;\n  .reg .pred p_loop;")
    if direct and k >= 2:
        E(f"  .reg {rty} y0, y1, y2, y3;\n  .reg .pred p_pair;")
    if not direct:
        f_r = ("\n  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;" if ok == 0 else "\n  .reg .f32 f0, f1;") if hs else ""
        E(f"  .reg .f32 xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;{f_r}" + ("\n  .reg .b32 o0, o1, o2, o3;" if ok else ""))
    if hs:
        s_ex = "" if sck == 0 else "\n  .reg .b32 wb0, wb1;\n  .reg .u32 _u0;\n  .reg .u16 _hu0;"
        E(f"  .reg .f32 w0, w1, w2, w3;{s_ex}")
    if xk == 2 or ok == 2 or (hs and sck == 2):
        E("  .reg .b16 _h0, _h1;")
    if sn:
        E("  .reg .pred pl0;")
    if k > 16:
        E("  .reg .u64 pdst_k, psc_k;\n  .reg .s32 k_rem;\n  .reg .pred p_kloop;")
    if vm:
        u0 = "" if (hs and sck in (1, 2)) else "\n  .reg .u32 _u0;"
        E(f"  .reg .u32 m4;{u0}\n  .reg .pred p_zmode, p_zquad, p_zskip, p_zall, pz;")
    E("  mov.u64 px, $0;\n  mov.u64 pdst, $1;\n  mov.u64 psc, $2;\n  mov.u64 pout, $3;\n  mov.u64 pmask, $4;")
    E("  mov.s32 t_rem, $5;\n  mov.s32 z_rem, $6;\n  mov.s32 max_out, $7;\n  mov.b32 zb, 0;\n  mov.f32 zf, 0f00000000;")
    if vm:
        E(f"  setp.gt.s32 p_zmode, z_rem, 0;\n  @p_zmode bra L_zero_{u};")

    def _st(cnt: int, src: str, usc: bool):
        for m in range(cnt):
            p, pr = ("@pl0 ", "pl0") if sn else ("", "")
            cl = f"  setp.ge.s32 pl0, i{m}, 0;\n  " if sn else f"  max.s32 i{m}, i{m}, 0; "
            E(f"{cl}{p}min.s32 i{m}, i{m}, max_out;\n  {p}cvt.u64.s32 r64, i{m};\n  {p}mad.lo.u64 p0, r64, {orb}, pout;")
            _scpack(E, X, "p0", f"w{m}", ok, vec, True, False, pr) if usc else _stcs(E, "p0", 0, src, ok, vec, pr)

    def _ek(src: str, usc: bool, sk: int, sfx: str):
        nq, rem = k // 4, k % 4
        tail = [c for c, cond in ((2, rem >= 2), (1, rem % 2 == 1)) if cond]

        def _run(pd: str, ps: str, cnts):
            j = 0
            for c in cnts:
                _ld_ds(E, X, pd, ps, j, c, al, usc, sk)
                _st(c, src, usc)
                j += c

        if k <= 16:
            return _run("pdst", "psc", [4] * nq + tail)
        E(f"  mov.u64 pdst_k, pdst;\n  mov.u64 psc_k, psc;\n  mov.s32 k_rem, {nq};\nL_kloop_{u}_{sfx}:")
        E(f"  setp.le.s32 p_kloop, k_rem, 0;\n  @p_kloop bra L_ktail_{u}_{sfx};")
        _run("pdst_k", "psc_k", (4,))
        sa = f"\n  add.u64 psc_k, psc_k, {4 * _ksz(sk)};" if usc else ""
        E(f"  add.u64 pdst_k, pdst_k, 16;{sa}\n  sub.s32 k_rem, k_rem, 1;\n  bra L_kloop_{u}_{sfx};\nL_ktail_{u}_{sfx}:")
        _run("pdst_k", "psc_k", tail)

    def _ldall():
        pos = 0
        for step in (4, 2, 1):
            while pos + step <= k and al >= step:
                rg = ", ".join(f"i{pos + m}" for m in range(step))
                op = f"ld.global.nc.v{step}.s32 {{{rg}}}" if step > 1 else f"ld.global.nc.s32 {rg}"
                E(f"  {op}, [{_a('pdst', pos * 4)}];")
                pos += step

    if direct and k >= 2:
        E(f"L_ploop_{u}:\n  setp.lt.s32 p_pair, t_rem, 2;\n  @p_pair bra L_tloop_{u};")
        _ldv(E, "px", "x", xk)
        _ldv(E, f"px + {xrb}", "y", xk)
        for sp, sfx in (("x", "p0"), ("y", "p1")):
            (_ldall(), _st(k, sp, False)) if preload else _ek(sp, False, 0, sfx)
            E(f"  add.u64 pdst, pdst, {drb};")
        E(f"  add.u64 px, px, {2 * xrb};\n  sub.s32 t_rem, t_rem, 2;\n  bra L_ploop_{u};")

    E(f"L_tloop_{u}:\n  setp.le.s32 p_loop, t_rem, 0;\n  @p_loop bra L_done_{u};")
    _ldv(E, "px", "x", xk)
    if preload:
        _ldall()
        _st(k, "x", False)
    else:
        sp = "x"
        if not direct:
            if xk == 0:
                X(f"  mov.f32 xf{e}, x{e};" for e in range(4))
            else:
                for w in range(4):
                    X(_u.unpack_pair_ptx(f"x{w}", f"xf{2 * w}", f"xf{2 * w + 1}", xk))
            if not hs and ok != 0:
                X(_u.pack_pair_ptx(f"o{w}", f"xf{2 * w}", f"xf{2 * w + 1}", ok) for w in range(vec // 2))
                sp = "o"
            else:
                sp = "xf"
        _ek(sp, hs, sck, "t")
    si = f"\n  add.u64 psc, psc, {srb};" if hs else ""
    E(f"  add.u64 px, px, {xrb};\n  add.u64 pdst, pdst, {drb};{si}\n  sub.s32 t_rem, t_rem, 1;\n  bra L_tloop_{u};")
    if vm:
        _mzero(E, orb, ok, vec, u)
    E(f"L_done_{u}:\n}}")
    return "\n".join(lines)


def _build_scatter_dot_ptx(cfg: tuple) -> str:
    h, k, bv, vec, xk, sck, dwk, ok, hs, sn, vm = cfg
    u = _uid(f"sd2_{h}_{k}_{bv}_{vec}_{xk}_{sck}_{dwk}_{ok}_{int(hs)}_{int(sn)}_{int(vm)}")
    hv, nw, ex, pbf = h // vec, bv // 32, h // vec == bv, xk == 1
    dwrb, orb, al = h * _ksz(dwk), h * _ksz(ok), 4 if k % 4 == 0 else (2 if k % 2 == 0 else 1)
    lines: list[str] = []
    E, X = lines.append, lines.extend
    drt, dn = (".f32" if dwk == 0 else ".b32"), (8 if dwk == 0 and vec == 8 else 4)
    xfr = "  .reg .f32 xf0, xf1;" if pbf else "  .reg .f32 xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;"
    E("{\n  .reg .u64 pdst, psc, pdw, pout, pdot, p0, r64;\n  .reg .s32 z_rem, max_out, i0, i1, i2, i3;")
    E("  .reg .u32 sbase, tid_u, sw_warp, sw_row, _u0;\n  .reg .b32 _t0, _t1, _sa, _sb, zb;")
    E(f"  .reg .f32 g0, g1, dot0, _sf, tmp, zf;\n  .reg .pred p_lane0, p_w0;\n{xfr}")
    if ok == 0 and (hs or pbf):
        E("  .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;")
    elif ok != 0 and hs:
        E("  .reg .f32 f0, f1;")
    if ok != 0:
        E("  .reg .b32 o0, o1, o2, o3;")
    if not ex:
        E("  .reg .pred pa;")
    E("  .reg .f32 x0, x1, x2, x3;" if xk == 0 else "  .reg .b32 x0, x1, x2, x3;")
    X(f"  .reg {drt} {', '.join(f'{p}{e}' for e in range(dn))};" for p in "abc")
    if hs:
        s_ex = "" if sck == 0 else "\n  .reg .b32 wb0, wb1;\n  .reg .u16 _hu0;"
        E(f"  .reg .f32 w0, w1, w2, w3;{s_ex}")
    if xk == 2 or dwk == 2 or ok == 2 or (hs and sck == 2):
        E("  .reg .b16 _h0, _h1;")
    if sn:
        pm_s = "" if ex else ", pm"
        E(f"  .reg .s32 mn0, mn1, mx0, mx1;\n  .reg .pred p_all_live, p_all_dead, pl0, pl1, pl2, pl3{pm_s};")
    if vm:
        E("  .reg .u64 pmask;\n  .reg .u32 m4;\n  .reg .pred p_zmode, p_zquad, p_zskip, p_zall, pz;")
    E("  mov.u32 sbase, $0;\n  mov.u64 pout, $5;\n  mov.s32 z_rem, $8;\n  mov.u32 tid_u, $10;")
    E("  mov.b32 zb, 0;\n  mov.f32 zf, 0f00000000;")
    if not ex:
        E(f"  setp.lt.u32 pa, tid_u, {hv};")
    if vm:
        E(f"  setp.gt.s32 p_zmode, z_rem, 0;\n  @p_zmode bra L_zchk_{u};")
    E("  mov.u64 pdst, $2;\n  mov.u64 psc, $3;\n  mov.u64 pdw, $4;\n  mov.u64 pdot, $6;\n  mov.s32 max_out, $9;")
    E("  mov.b32 _t0, tid_u;\n  and.b32 _t0, _t0, 31;\n  setp.eq.b32 p_lane0, _t0, 0;")
    E("  shr.u32 _u0, tid_u, 5;\n  mul.lo.u32 _u0, _u0, 4;\n  add.u32 sw_warp, sbase, _u0;")
    if not ex:
        E(f"  @!pa bra L_xskip_{u};")
    E("  mov.u64 p0, $1;")
    _ldv(E, "p0", "x", xk)
    if xk == 0:
        X(f"  mov.f32 xf{e}, x{e};" for e in range(4))
    elif xk == 2:
        for w in range(4):
            X(_u.unpack_pair_ptx(f"x{w}", f"xf{2 * w}", f"xf{2 * w + 1}", 2))
    if not ex:
        E(f"L_xskip_{u}:")

    def _fma(pr: str):
        E("  mov.f32 dot0, 0f00000000;")
        if not pbf and dwk == 0:
            return X(f"  fma.rn.f32 dot0, xf{e}, {pr}{e}, dot0;" for e in range(vec))
        for w in range(4 if pbf else vec // 2):
            if pbf:
                X(_u.unpack_pair_ptx(f"x{w}", "xf0", "xf1", 1))
            a0, a1 = ("xf0", "xf1") if pbf else (f"xf{2 * w}", f"xf{2 * w + 1}")
            if dwk == 0:
                b0, b1 = f"{pr}{2 * w}", f"{pr}{2 * w + 1}"
            else:
                X(_u.unpack_pair_ptx(f"{pr}{w}", "g0", "g1", dwk))
                b0, b1 = "g0", "g1"
            E(f"  fma.rn.f32 dot0, {a0}, {b0}, dot0;\n  fma.rn.f32 dot0, {a1}, {b1}, dot0;")

    def _grp(j0: int, s0: int, cnt: int, tag: str):
        _ld_ds(E, X, "pdst", "psc", j0, cnt, al, hs, sck)

        def _pipe(sub: str, mx: bool):
            def _mp(m: int) -> str:
                if not mx:
                    return "" if ex else "pa"
                if ex:
                    return f"pl{m}"
                E(f"  and.pred pm, pl{m}, pa;")
                return "pm"

            seq = {4: "l0a l1b s0 l2c s1 r0a l3a s2 r1b s3 r2c r3a", 2: "l0a l1b s0 s1 r0a r1b", 1: "l0a s0 r0a"}[cnt]
            for tok in seq.split():
                m, ch = int(tok[1]), tok[0]
                if ch in ("l", "s"):
                    pred = _mp(m)
                    p = f"@{pred} " if pred else ""
                    if ch == "l":
                        cl = f"  {p}max.s32 i{m}, i{m}, 0; " if not sn else "  "
                        E(f"{cl}{p}min.s32 i{m}, i{m}, max_out;\n  {p}cvt.u64.s32 r64, i{m};")
                        E(f"  {p}mad.lo.u64 p0, r64, {dwrb}, pdw;")
                        _ldv(E, "p0", tok[2], dwk, vec, "cs", pred)
                    else:
                        E(f"  {p}cvt.u64.s32 r64, i{m};\n  {p}mad.lo.u64 p0, r64, {orb}, pout;")
                        _scpack(E, X, "p0", f"w{m}" if hs else "", ok, vec, hs, pbf, pred)
                else:
                    a, lp = _a("sw_warp", (s0 + m) * 64), f"pl{m}" if mx else ""
                    if lp:
                        E(f"  @!{lp} bra L_dzs{m}_{sub};")
                    if ex:
                        _fma(tok[2])
                    else:
                        E(f"  mov.f32 dot0, 0f00000000;\n  @!pa bra L_fs{m}_{sub};")
                        _fma(tok[2])
                        E(f"L_fs{m}_{sub}:")
                    X(_u.shfl_reduce_sum_ptx("dot0", width=32))
                    E(f"  @p_lane0 st.shared::cta.f32 [{a}], dot0;")
                    if lp:
                        E(f"  bra L_dze{m}_{sub};\nL_dzs{m}_{sub}:\n  @p_lane0 st.shared::cta.f32 [{a}], zf;")
                        E(f"L_dze{m}_{sub}:")

        if not sn:
            return _pipe(tag, False)
        if cnt == 1:
            a = _a("sw_warp", s0 * 64)
            E(f"  setp.lt.s32 p_all_dead, i0, 0;\n  @!p_all_dead bra L_dlv_{tag};")
            E(f"  @p_lane0 st.shared::cta.f32 [{a}], zf;\n  bra L_dend_{tag};\nL_dlv_{tag}:")
            _pipe(f"{tag}_s", False)
            return E(f"L_dend_{tag}:")
        q_mn = "  min.s32 mn0, i0, i1; min.s32 mn1, i2, i3; min.s32 mn0, mn0, mn1;\n  setp.ge.s32 p_all_live, mn0, 0;"
        q_mx = "  max.s32 mx0, i0, i1; max.s32 mx1, i2, i3; max.s32 mx0, mx0, mx1;\n  setp.lt.s32 p_all_dead, mx0, 0;"
        mn = q_mn if cnt == 4 else "  min.s32 mn0, i0, i1; setp.ge.s32 p_all_live, mn0, 0;"
        mx = q_mx if cnt == 4 else "  max.s32 mx0, i0, i1; setp.lt.s32 p_all_dead, mx0, 0;"
        E(f"{mn}\n  @!p_all_live bra L_dnl_{tag};")
        _pipe(f"{tag}_al", False)
        E(f"  bra L_dend_{tag};\nL_dnl_{tag}:\n{mx}\n  @!p_all_dead bra L_dmx_{tag};")
        X(f"  @p_lane0 st.shared::cta.f32 [{_a('sw_warp', (s0 + m) * 64)}], zf;" for m in range(cnt))
        p23 = "\n  setp.ge.s32 pl2, i2, 0; setp.ge.s32 pl3, i3, 0;" if cnt == 4 else ""
        E(f"  bra L_dend_{tag};\nL_dmx_{tag}:\n  setp.ge.s32 pl0, i0, 0; setp.ge.s32 pl1, i1, 0;{p23}")
        _pipe(f"{tag}_mx", True)
        E(f"L_dend_{tag}:")

    nc = (k + _DOT_SMEM_CHUNK - 1) // _DOT_SMEM_CHUNK
    for ci in range(nc):
        c0, clen, pos = ci * _DOT_SMEM_CHUNK, min(_DOT_SMEM_CHUNK, k - ci * _DOT_SMEM_CHUNK), 0
        while pos < clen:
            cnt, ch = (4, "q") if pos + 4 <= clen else ((2, "p") if pos + 2 <= clen else (1, "s"))
            _grp(c0 + pos, pos, cnt, f"{u}_c{ci}_{ch}{pos}")
            pos += cnt
        ct = f"{u}_c{ci}"
        E(f"  bar.sync 0;\n  setp.lt.u32 p_w0, tid_u, {clen};\n  @!p_w0 bra L_crend_{ct};")
        E("  mul.lo.u32 _u0, tid_u, 64;\n  add.u32 sw_row, sbase, _u0;\n  ld.shared::cta.f32 dot0, [sw_row];")
        X(f"  ld.shared::cta.f32 tmp, [sw_row + {wi * 4}];\n  add.rn.f32 dot0, dot0, tmp;" for wi in range(1, nw))
        pu = (
            "  mad.lo.u64 p0, r64, 4, pdot;"
            if c0 == 0
            else f"  add.u64 p0, pdot, {c0 * 4};\n  mad.lo.u64 p0, r64, 4, p0;"
        )
        ps = "\n  bar.sync 0;" if ci + 1 < nc else ""
        E(f"  cvt.u64.u32 r64, tid_u;\n{pu}\n  st.global.f32 [p0], dot0;\nL_crend_{ct}:{ps}")
    E(f"  bra L_done_{u};")
    if vm:
        ps = "" if ex else f"\n  @!pa bra L_done_{u};"
        E(f"L_zchk_{u}:{ps}\n  mov.u64 pmask, $7;")
        _mzero(E, orb, ok, vec, u)
    E(f"L_done_{u}:\n}}")
    return "\n".join(lines)


if _u._HAS_CUTLASS_SM100:
    _OP_CACHE = {}
    _I, _L, _U, _T, _S = _u._cutlass.Int32, _u._cutlass.Int64, _u._cutlass.Uint32, _u._cute.Tensor, _u._cuda_drv.CUstream

    def _asm(vals, ptx: str, cs: str, loc, ip):
        args = [a.ir_value(loc=loc, ip=ip) for a in vals]
        kw = dict(
            has_side_effects=True, is_align_stack=False, asm_dialect=_u._mlir_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip
        )
        _u._mlir_llvm.inline_asm(None, args, ptx, cs, **kw)

    def _sc_op(cfg: tuple):
        if (op := _OP_CACHE.get(("sc", cfg))) is None:
            ptx = _build_scatter_ptx(cfg)

            @_u._dsl_user_op
            def _op(x: _L, d: _L, c: _L, o: _L, m: _L, t: _I, z: _I, e: _I, *, loc=None, ip=None):
                _asm((x, d, c, o, m, t, z, e), ptx, "l,l,l,l,l,r,r,r,~{memory}", loc, ip)

            _OP_CACHE[("sc", cfg)] = op = _op
        return op

    def _sd_op(cfg: tuple):
        if (op := _OP_CACHE.get(("sd", cfg))) is None:
            ptx = _build_scatter_dot_ptx(cfg)

            @_u._dsl_user_op
            def _op(s: _U, x: _L, d: _L, c: _L, w: _L, o: _L, r: _L, m: _L, z: _I, e: _I, t: _I, *, loc=None, ip=None):
                _asm((s, x, d, c, w, o, r, m, z, e, t), ptx, "r,l,l,l,l,l,l,l,r,r,r,~{memory}", loc, ip)

            _OP_CACHE[("sd", cfg)] = op = _op
        return op

    class CuteMoeRowScatterKernel:
        """Blackwell SM100 zero-SMEM 4-warp flat-grid token-stationary ``moe_row_scatter`` kernel."""

        def __init__(self, cfg: tuple):
            h, k, vec, xk, sck, ok, hs, _sn, vm = cfg
            self.cfg, self.bv, self.hv, self.has_scale, self.has_mask = cfg, _SCATTER_BV, h // vec, hs, vm
            self.min_blocks = (12 if k <= 12 else 10) if ((not hs) and xk == ok) else 8
            self.x_rb, self.dst_rb, self.sc_rb = h * _ksz(xk), k * 4, k * _ksz(sck)
            self.out_vb, self.out_rb = vec * _ksz(ok), h * _ksz(ok)

        @_u._cute.kernel
        def kernel(self, mX: _T, mDst: _T, mSc: _T, mM: _T, mOut: _T, rpc: _I, g_tok: _I):
            tidx, _, _ = _u._cute.arch.thread_idx()
            bidx, _, _ = _u._cute.arch.block_idx()
            n_tok, n_out, hv = _I(mDst.shape[0]), _I(mOut.shape[0]), _I(self.hv)
            max_out = n_out - _I(1)
            if max_out < _I(0):
                max_out = _I(0)
            p_x, p_d, p_s = _L(mX.iterator.toint()), _L(mDst.iterator.toint()), _L(mSc.iterator.toint())
            p_o, p_m, t_cnt, z_cnt = _L(mOut.iterator.toint()), _L(mM.iterator.toint()), _I(0), _I(0)
            if bidx < g_tok:
                gid = bidx * _I(self.bv) + tidx
                if gid < ((n_tok + rpc - _I(1)) // rpc) * hv:
                    grp = gid // hv
                    col, ts = gid - grp * hv, grp * rpc
                    rem = n_tok - ts
                    if rem >= rpc:
                        t_cnt = rpc
                    elif rem > _I(0):
                        t_cnt = rem
                    p_x = p_x + _L(ts) * _L(self.x_rb) + _L(col) * _L(16)
                    p_d, p_o = p_d + _L(ts) * _L(self.dst_rb), p_o + _L(col) * _L(self.out_vb)
                    if _u._cutlass.const_expr(self.has_scale):
                        p_s = p_s + _L(ts) * _L(self.sc_rb)
            elif _u._cutlass.const_expr(self.has_mask):
                z_rpc, zgid = _I(8), (bidx - g_tok) * _I(self.bv) + tidx
                if zgid < ((n_out + z_rpc - _I(1)) // z_rpc) * hv:
                    zgrp = zgid // hv
                    zcol, zs = zgid - zgrp * hv, zgrp * z_rpc
                    zrem = n_out - zs
                    if zrem >= z_rpc:
                        z_cnt = z_rpc
                    elif zrem > _I(0):
                        z_cnt = zrem
                    p_o, p_m = p_o + _L(zs) * _L(self.out_rb) + _L(zcol) * _L(self.out_vb), p_m + _L(zs)
            _sc_op(self.cfg)(p_x, p_d, p_s, p_o, p_m, t_cnt, z_cnt, max_out)

        @_u._cute.jit
        def __call__(self, stream: _S, mX: _T, mDst: _T, mSc: _T, mM: _T, mOut: _T):
            n_tok, n_out, hv, bv = _I(mDst.shape[0]), _I(mOut.shape[0]), _I(self.hv), _I(self.bv)
            rpc = _I(4)
            if n_tok <= _I(256):
                rpc = _I(1)
            elif n_tok <= _I(4096):
                rpc = _I(2)
            g_tok = (((n_tok + rpc - _I(1)) // rpc) * hv + bv - _I(1)) // bv
            gx = g_tok
            if _u._cutlass.const_expr(self.has_mask):
                gx = g_tok + ((((n_out + _I(7)) // _I(8)) * hv + bv - _I(1)) // bv)
            self.kernel(mX, mDst, mSc, mM, mOut, rpc, g_tok).launch(
                grid=(gx, 1, 1), block=(self.bv, 1, 1), min_blocks_per_mp=self.min_blocks, stream=stream
            )

    class CuteMoeRowScatterDotKernel:
        """Blackwell SM100 zero-spill 1-barrier-total ``moe_row_scatter`` + ``dot_with`` kernel."""

        def __init__(self, cfg: tuple):
            h, k, bv, vec, xk, sck, dwk, ok, hs, _sn, vm = cfg
            self.cfg, self.bv, self.has_scale, self.has_mask = cfg, bv, hs, vm
            self.min_blocks = 6 if bv <= 128 else (4 if bv <= 256 else (3 if bv <= 384 else 2))
            self.x_rb, self.dst_rb, self.sc_rb = h * _ksz(xk), k * 4, k * _ksz(sck)
            self.dw_vb, self.out_vb, self.out_rb = vec * _ksz(dwk), vec * _ksz(ok), h * _ksz(ok)

        @_u._cute.kernel
        def kernel(self, mX: _T, mDst: _T, mSc: _T, mDW: _T, mM: _T, mOut: _T, mDot: _T, g_tok: _I):
            tidx, _, _ = _u._cute.arch.thread_idx()
            bidx, _, _ = _u._cute.arch.block_idx()
            n_out = _I(mOut.shape[0])
            max_out = n_out - _I(1)
            if max_out < _I(0):
                max_out = _I(0)
            z_cnt, zs = _I(0), _I(0)
            if _u._cutlass.const_expr(self.has_mask):
                if bidx >= g_tok:
                    z_rpc, zs = _I(8), (bidx - g_tok) * _I(8)
                    zrem = n_out - zs
                    if zrem >= z_rpc:
                        z_cnt = z_rpc
                    elif zrem > _I(0):
                        z_cnt = zrem
            sMem = _u._cu_utils.SmemAllocator().allocate_tensor(_U, _u._cute.make_layout((256,)), byte_alignment=128)
            s_base, b64, t64, z64 = _U(sMem.iterator.toint()), _L(bidx), _L(tidx), _L(zs)
            p_x = _L(mX.iterator.toint()) + b64 * _L(self.x_rb) + t64 * _L(16)
            p_d, p_s = _L(mDst.iterator.toint()) + b64 * _L(self.dst_rb), _L(mSc.iterator.toint())
            if _u._cutlass.const_expr(self.has_scale):
                p_s = p_s + b64 * _L(self.sc_rb)
            p_dw, p_o = (
                _L(mDW.iterator.toint()) + t64 * _L(self.dw_vb),
                _L(mOut.iterator.toint()) + t64 * _L(self.out_vb),
            )
            if _u._cutlass.const_expr(self.has_mask):
                if bidx >= g_tok:
                    p_o = p_o + z64 * _L(self.out_rb)
            p_dot, p_m = _L(mDot.iterator.toint()) + b64 * _L(self.dst_rb), _L(mM.iterator.toint()) + z64
            _sd_op(self.cfg)(s_base, p_x, p_d, p_s, p_dw, p_o, p_dot, p_m, z_cnt, max_out, tidx)

        @_u._cute.jit
        def __call__(self, stream: _S, mX: _T, mDst: _T, mSc: _T, mDW: _T, mM: _T, mOut: _T, mDot: _T):
            g_tok = _I(mDst.shape[0])
            gx = g_tok
            if _u._cutlass.const_expr(self.has_mask):
                gx = g_tok + ((_I(mOut.shape[0]) + _I(7)) // _I(8))
            self.kernel(mX, mDst, mSc, mDW, mM, mOut, mDot, g_tok).launch(
                grid=(gx, 1, 1), block=(self.bv, 1, 1), min_blocks_per_mp=self.min_blocks, stream=stream
            )


def _get_ffi(tok, k, n_out, hidden, x_dt, sc_dt, out_dt, hs, sn, vm, dw_dt=None):
    _u.require_cutlass_sm100()
    h, kk, x_d, sc_d, o_d = int(hidden), int(k), jnp.dtype(x_dt), jnp.dtype(sc_dt), jnp.dtype(out_dt)
    xk, sck, ok, sd = _u.dtype_kind(x_d), _u.dtype_kind(sc_d), _u.dtype_kind(o_d), jax.ShapeDtypeStruct
    t_i, o_i, st = int(tok), int(n_out), ("TOK", "TOK", "TOK" if hs else None)
    base_in = (sd((t_i, h), x_d), sd((t_i, kk), jnp.int32), sd((t_i, kk) if hs else (1, kk), sc_d))
    m_spec, ms = sd((o_i if vm else 1,), jnp.uint8), ("OUT" if vm else None,)
    if dw_dt is None:
        vec = resolve_cute_scatter_tiling(h, x_d)[0]
        if vec == 0:
            raise ValueError(f"CuteMoeRowScatterKernel unsupported hidden={h}, x_dtype={x_d}.")
        cfg = (h, kk, vec, xk, sck, ok, bool(hs), bool(sn), bool(vm))
        kern, ins, outs = CuteMoeRowScatterKernel(cfg), (*base_in, m_spec), (sd((o_i, h), o_d),)
        ist, ost, uw = (*st, *ms), ("OUT",), True
        tag = f"scatter2_h{h}_k{kk}_x{xk}_sc{sck}_o{ok}_hs{int(hs)}_sn{int(sn)}_m{int(vm)}"
    else:
        d_d = jnp.dtype(dw_dt)
        dwk, (vec, bv) = _u.dtype_kind(d_d), resolve_cute_scatter_dot_tiling(h, x_d)
        if vec == 0:
            raise ValueError(f"CuteMoeRowScatterDotKernel unsupported hidden={h}, x_dtype={x_d}.")
        cfg = (h, kk, bv, vec, xk, sck, dwk, ok, bool(hs), bool(sn), bool(vm))
        kern, ins = CuteMoeRowScatterDotKernel(cfg), (*base_in, sd((o_i, h), d_d), m_spec)
        outs, ist, ost, uw = (sd((o_i, h), o_d), sd((t_i, kk), jnp.float32)), (*st, "OUT", *ms), ("OUT", "TOK"), False
        tag = f"sdot2_h{h}_k{kk}_x{xk}_sc{sck}_d{dwk}_o{ok}_hs{int(hs)}_sn{int(sn)}_m{int(vm)}"
    kw = dict(in_specs=ins, out_specs=outs, in_sym_tags=ist, out_sym_tags=ost, tag=tag, prefix="ejkernel_cute_mrs")
    return _u.build_cute_tvm_ffi_call(kern, unwrap_single_output=uw, **kw)


def get_cute_moe_row_scatter_ffi(tok, k, n_out, hidden, x_dt, sc_dt, out_dt, hs, sn, vm):
    return _get_ffi(tok, k, n_out, hidden, x_dt, sc_dt, out_dt, hs, sn, vm)


def get_cute_moe_row_scatter_dot_ffi(tok, k, n_out, hidden, x_dt, sc_dt, dw_dt, out_dt, hs, sn, vm):
    return _get_ffi(tok, k, n_out, hidden, x_dt, sc_dt, out_dt, hs, sn, vm, dw_dt=dw_dt)
