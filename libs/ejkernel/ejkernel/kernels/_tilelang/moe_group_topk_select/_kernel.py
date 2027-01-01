# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Single-launch vectorized TileLang GPU forward & backward kernels for MoE group top-k routing."""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

TILELANG_MAX_EXPERTS, TILELANG_MAX_K, TILELANG_MAX_GROUPS = 512, 16, 32
_FLT_MIN_NEG = -3.4028234663852886e38
_DMAP = {jnp.dtype(jnp.float16): "float16", jnp.dtype(jnp.bfloat16): "bfloat16", jnp.dtype(jnp.float32): "float32"}


def _dts(dtype) -> str:
    dt = jnp.dtype(dtype)
    if dt not in _DMAP:
        raise TypeError(f"Unsupported dtype for tile-lang moe_group_topk_select: {dtype}")
    return _DMAP[dt]


def select_vec_width(experts: int, logits_dtype) -> int:
    e, ts = int(experts), _dts(logits_dtype)
    return 8 if (ts in ("bfloat16", "float16") and e % 256 == 0) else (4 if e % 128 == 0 else (2 if e % 64 == 0 else 1))


def make_moe_group_topk_select_fwd_prim_func(*args):
    """Build single-launch vectorized fused MoE group top-k forward ``@T.prim_func``."""
    E, K_, sfn, bm, NG, tg, gk, gs, norm, sc, eps, ldt, bdt, WARPS, save_aux = args
    lts, bts, acc = _dts(ldt), _dts(bdt), "float32"
    T_, E, K_, NG, WARPS = tilelang_dynamic("T", "int32"), int(E), int(K_), int(NG), int(WARPS)
    GS, KEPT_G = E // NG, min(int(tg), NG)
    USE_GRP = (NG > 1) and (KEPT_G < NG)
    USE_GTOP2 = USE_GRP and not ((gs == "max") or (min(int(gk), GS) == 1))
    USE_SIG, USE_SM = (sfn == "sigmoid"), (sfn == "softmax")
    HB1, HB2, DO_NORM, SAVE_AUX = (int(bm) == 1), (int(bm) == 2), bool(norm), bool(save_aux)
    SCALE_F, EPS_F, VEC = float(sc), float(eps), select_vec_width(E, ldt)
    NUM_VBLKS, EPL = E // (32 * VEC), E // 32
    B_ROWS, B_COLS = (T_ if HB2 else 1), (E if (HB1 or HB2) else 1)
    AUX_T, AUX_K, NG_A, RVAL_A = (
        (T_ if SAVE_AUX else 1),
        (K_ if SAVE_AUX else 1),
        (NG if USE_GRP else 1),
        (EPL if USE_SM else 1),
    )
    E_PAD, NG_PAD = ((E + 3) // 4) * 4, ((NG_A + 3) // 4) * 4 + 4
    NG_PAD += 4 if (NG_PAD & (NG_PAD - 1)) == 0 else 0
    NG_PAD += 4 if (USE_GRP and GS > 0 and (32 % GS == 0) and NG_PAD == (32 // GS)) else 0

    @T.prim_func
    def moe_group_topk_select_fwd_vec(
        GateLogits: T.Tensor((T_, E), lts),
        Bias: T.Tensor((B_ROWS, B_COLS), bts),
        OutWeights: T.Tensor((T_, K_), acc),
        OutIndices: T.Tensor((T_, K_), "int32"),
        AuxRaw: T.Tensor((AUX_T, AUX_K), acc),
        AuxElig: T.Tensor((AUX_T,), "int32"),
    ):
        with T.Kernel(T.ceildiv(T_, WARPS), threads=WARPS * 32) as bx:
            tid = T.get_thread_binding(0)
            w = tid // 32
            lane = tid - w * 32
            t_idx = bx * WARPS + w
            valid_t = t_idx < T_
            safe_t = T.min(t_idx, T_ - 1)
            s_score = T.alloc_shared((WARPS, E_PAD), acc)
            s_choice = T.alloc_shared((WARPS, E_PAD), acc)
            s_red = T.alloc_shared((WARPS, 36), acc)
            s_red_p = T.alloc_shared((WARPS, 2, 34), "int64")
            s_win = T.alloc_shared((WARPS, 2), "int32")
            s_gsc = T.alloc_shared((WARPS, NG_PAD), acc)
            s_gel = T.alloc_shared((WARPS, NG_PAD), "int32")
            r_pack = T.alloc_local((EPL,), "int64")
            r_val = T.alloc_local((RVAL_A,), acc)
            r_ow = T.alloc_local((K_,), acc)
            r_oi = T.alloc_local((K_,), "int32")
            x_vec = T.alloc_local((VEC,), lts)
            sf = T.alloc_local((4,), acc)
            si = T.alloc_local((2,), "int32")
            sp = T.alloc_local((2,), "int64")
            flt_min = T.Cast(acc, _FLT_MIN_NEG)
            pack_min = T.Cast("int64", -2147483647) * T.Cast("int64", 4294967296)
            if USE_SM:
                sf[0] = -T.infinity(acc)
                for vb in T.unroll(NUM_VBLKS):
                    be = (vb * 32 + lane) * VEC
                    for vi in T.vectorized(VEC):
                        x_vec[vi] = GateLogits[safe_t, be + vi]
                    for vi in T.unroll(VEC):
                        xv = T.Cast(acc, x_vec[vi])
                        r_val[vb * VEC + vi] = xv
                        sf[0] = T.max(sf[0], xv)
                s_red[w, lane] = sf[0]
                T.sync_threads()
                if lane == 0:
                    sf[1] = s_red[w, 0]
                    for rk in T.unroll(31):
                        sf[1] = T.max(sf[1], s_red[w, rk + 1])
                    s_red[w, 0] = sf[1]
                T.sync_threads()
                rmax = s_red[w, 0]
                sf[1] = 0.0
                for u in T.unroll(EPL):
                    ev = T.exp(r_val[u] - rmax)
                    r_val[u] = ev
                    sf[1] = sf[1] + ev
                s_red[w, lane] = sf[1]
                T.sync_threads()
                if lane == 0:
                    sf[1] = 0.0
                    for rk in T.unroll(32):
                        sf[1] = sf[1] + s_red[w, rk]
                    s_red[w, 0] = sf[1]
                T.sync_threads()
                inv_s = 1.0 / s_red[w, 0]
            for vb in T.unroll(NUM_VBLKS):
                be = (vb * 32 + lane) * VEC
                if not USE_SM:
                    for vi in T.vectorized(VEC):
                        x_vec[vi] = GateLogits[safe_t, be + vi]
                for vi in T.unroll(VEC):
                    e = be + vi
                    if USE_SM:
                        sv = r_val[vb * VEC + vi] * inv_s
                    elif USE_SIG:
                        sv = 1.0 / (1.0 + T.exp(0.0 - T.Cast(acc, x_vec[vi])))
                    else:
                        sv = T.Cast(acc, x_vec[vi])
                    cv = sv
                    if HB1:
                        cv = sv + T.Cast(acc, Bias[0, e])
                    if HB2:
                        cv = sv + T.Cast(acc, Bias[safe_t, e])
                    s_score[w, e] = sv
                    s_choice[w, e] = cv
            T.sync_threads()
            if USE_GRP:
                if lane < NG:
                    s_gel[w, lane] = 0
                    sf[2] = -T.infinity(acc)
                    sf[3] = -T.infinity(acc)
                    for j in T.serial(GS):
                        gv = s_choice[w, lane * GS + j]
                        if gv >= sf[2]:
                            if USE_GTOP2:
                                sf[3] = sf[2]
                            sf[2] = gv
                        elif USE_GTOP2:
                            sf[3] = T.max(sf[3], gv)
                    if USE_GTOP2:
                        s_gsc[w, lane] = sf[2] + sf[3]
                    else:
                        s_gsc[w, lane] = sf[2]
                T.sync_threads()
                if lane == 0:
                    for _pg in T.serial(KEPT_G):
                        sf[2] = -T.infinity(acc)
                        si[1] = -1
                        for gi in T.serial(NG):
                            if s_gel[w, gi] == 0:
                                gv = s_gsc[w, gi]
                                if (si[1] < 0) | (gv > sf[2]):
                                    sf[2] = gv
                                    si[1] = gi
                        s_gel[w, T.min(T.max(si[1], 0), NG_A - 1)] = 1
                T.sync_threads()
            sp[0] = pack_min
            for vb in T.unroll(NUM_VBLKS):
                be = (vb * 32 + lane) * VEC
                for vi in T.unroll(VEC):
                    e = be + vi
                    cv = s_choice[w, e]
                    ccl = T.if_then_else(cv < flt_min, flt_min, cv)
                    if USE_GRP:
                        if s_gel[w, e // GS] == 0:
                            ccl = flt_min
                            s_score[w, e] = 0.0
                    bits = T.reinterpret(ccl, "int32")
                    key = T.if_then_else(bits >= 0, bits, -1 - (bits & 2147483647))
                    pk = T.Cast("int64", key) * T.Cast("int64", 4294967296) + T.Cast("int64", (E - 1) - e)
                    r_pack[vb * VEC + vi] = pk
                    sp[0] = T.max(sp[0], pk)
            if USE_GRP:
                T.sync_threads()
            sf[2] = 0.0
            si[0] = 0
            for step in T.serial(K_):
                bslot = step & 1
                s_red_p[w, bslot, lane] = sp[0]
                T.sync_threads()
                if lane == 0:
                    sp[1] = s_red_p[w, bslot, 0]
                    for rk in T.unroll(31):
                        sp[1] = T.max(sp[1], s_red_p[w, bslot, rk + 1])
                    raw_i = (E - 1) - T.Cast("int32", T.Cast("uint64", sp[1]) & T.Cast("uint64", 1023))
                    wi = T.min(T.max(raw_i, 0), E - 1)
                    s_win[w, bslot] = wi
                    wr = s_score[w, wi]
                    r_oi[step] = wi
                    r_ow[step] = wr
                    sf[2] = sf[2] + wr
                    if SAVE_AUX:
                        if USE_GRP:
                            if s_gel[w, T.min(T.max(wi // GS, 0), NG_A - 1)] != 0:
                                si[0] = si[0] | (1 << step)
                        else:
                            si[0] = si[0] | (1 << step)
                T.sync_threads()
                wi = s_win[w, bslot]
                sp[0] = pack_min
                for vb in T.unroll(NUM_VBLKS):
                    be = (vb * 32 + lane) * VEC
                    for vi in T.unroll(VEC):
                        if (be + vi) == wi:
                            r_pack[vb * VEC + vi] = pack_min
                        sp[0] = T.max(sp[0], r_pack[vb * VEC + vi])
            if valid_t & (lane == 0):
                den = T.if_then_else(sf[2] == 0.0, 1.0, sf[2] + T.Cast(acc, EPS_F))
                if SAVE_AUX:
                    AuxElig[safe_t] = si[0]
                for j in T.unroll(K_):
                    wr = r_ow[j]
                    if SAVE_AUX:
                        AuxRaw[safe_t, j] = wr
                    if DO_NORM:
                        OutWeights[safe_t, j] = (wr / den) * T.Cast(acc, SCALE_F)
                    else:
                        OutWeights[safe_t, j] = wr * T.Cast(acc, SCALE_F)
                    OutIndices[safe_t, j] = r_oi[j]

    return moe_group_topk_select_fwd_vec


def make_moe_group_topk_select_bwd_prim_func(*args):
    """Build single-launch vectorized exact backward ``@T.prim_func`` for MoE group top-k routing."""
    E, K_, sfn, norm, sc, eps, ldt, WARPS = args
    lts, acc = _dts(ldt), "float32"
    T_, E, K_, WARPS = tilelang_dynamic("T", "int32"), int(E), int(K_), int(WARPS)
    USE_SIG, USE_SM = (sfn == "sigmoid"), (sfn == "softmax")
    DO_NORM, SCALE_F, EPS_F, VEC = bool(norm), float(sc), float(eps), select_vec_width(E, ldt)
    NUM_VBLKS, EPL = E // (32 * VEC), E // 32
    LT, LE, RVAL_A, E_PAD = (T_ if USE_SM else 1), (E if USE_SM else 1), (EPL if USE_SM else 1), ((E + 3) // 4) * 4

    @T.prim_func
    def moe_group_topk_select_bwd_vec(
        GateLogits: T.Tensor((LT, LE), lts),
        CtWeights: T.Tensor((T_, K_), acc),
        TopkIndices: T.Tensor((T_, K_), "int32"),
        RawWeights: T.Tensor((T_, K_), acc),
        EligBits: T.Tensor((T_,), "int32"),
        dGateLogits: T.Tensor((T_, E), lts),
    ):
        with T.Kernel(T.ceildiv(T_, WARPS), threads=WARPS * 32) as bx:
            tid = T.get_thread_binding(0)
            w = tid // 32
            lane = tid - w * 32
            t_idx = bx * WARPS + w
            valid_t = t_idx < T_
            safe_t = T.min(t_idx, T_ - 1)
            s_gs = T.alloc_shared((WARPS, E_PAD), acc)
            s_red = T.alloc_shared((WARPS, 36), acc)
            r_raw = T.alloc_local((K_,), acc)
            r_ub = T.alloc_local((K_,), acc)
            r_val = T.alloc_local((RVAL_A,), acc)
            x_vec = T.alloc_local((VEC,), lts)
            out_vec = T.alloc_local((VEC,), lts)
            sf = T.alloc_local((4,), acc)
            for vb in T.unroll(NUM_VBLKS):
                be = (vb * 32 + lane) * VEC
                for vi in T.unroll(VEC):
                    s_gs[w, be + vi] = 0.0
            T.sync_threads()
            if lane == 0:
                eb = T.Cast("int32", EligBits[safe_t])
                sf[0] = 0.0
                sf[1] = 1.0
                sf[2] = 0.0
                for j in T.unroll(K_):
                    r_raw[j] = RawWeights[safe_t, j]
                    r_ub[j] = CtWeights[safe_t, j] * T.Cast(acc, SCALE_F)
                    sf[0] = sf[0] + r_raw[j]
                if DO_NORM:
                    sf[1] = T.if_then_else(sf[0] == 0.0, 1.0, sf[0] + T.Cast(acc, EPS_F))
                    for j in T.unroll(K_):
                        sf[2] = sf[2] + r_ub[j] * (r_raw[j] / sf[1])
                sf[3] = 0.0
                for j in T.unroll(K_):
                    ij = T.Cast("int32", TopkIndices[safe_t, j])
                    rj = r_raw[j]
                    uj = r_ub[j]
                    if DO_NORM:
                        gr = T.if_then_else(sf[0] == 0.0, uj, (uj - sf[2]) / sf[1])
                    else:
                        gr = uj
                    gs = T.if_then_else(((eb >> j) & 1) != 0, gr, 0.0)
                    if (ij >= 0) & (ij < E):
                        si = T.min(T.max(ij, 0), E - 1)
                        if USE_SIG:
                            s_gs[w, si] = s_gs[w, si] + gs * rj * (1.0 - rj)
                        elif USE_SM:
                            s_gs[w, si] = s_gs[w, si] + gs
                            sf[3] = sf[3] + gs * rj
                        else:
                            s_gs[w, si] = s_gs[w, si] + gs
                if USE_SM:
                    s_red[w, 32] = sf[3]
            T.sync_threads()
            if USE_SM:
                sf[0] = -T.infinity(acc)
                for vb in T.unroll(NUM_VBLKS):
                    be = (vb * 32 + lane) * VEC
                    for vi in T.vectorized(VEC):
                        x_vec[vi] = GateLogits[safe_t, be + vi]
                    for vi in T.unroll(VEC):
                        xv = T.Cast(acc, x_vec[vi])
                        r_val[vb * VEC + vi] = xv
                        sf[0] = T.max(sf[0], xv)
                s_red[w, lane] = sf[0]
                T.sync_threads()
                if lane == 0:
                    sf[1] = s_red[w, 0]
                    for rk in T.unroll(31):
                        sf[1] = T.max(sf[1], s_red[w, rk + 1])
                    s_red[w, 0] = sf[1]
                T.sync_threads()
                rmax = s_red[w, 0]
                sf[1] = 0.0
                for u in T.unroll(EPL):
                    ev = T.exp(r_val[u] - rmax)
                    r_val[u] = ev
                    sf[1] = sf[1] + ev
                s_red[w, lane] = sf[1]
                T.sync_threads()
                if lane == 0:
                    sf[1] = 0.0
                    for rk in T.unroll(32):
                        sf[1] = sf[1] + s_red[w, rk]
                    s_red[w, 0] = sf[1]
                T.sync_threads()
                inv_s = 1.0 / s_red[w, 0]
                ds = s_red[w, 32]
            if valid_t:
                for vb in T.unroll(NUM_VBLKS):
                    be = (vb * 32 + lane) * VEC
                    for vi in T.unroll(VEC):
                        if USE_SM:
                            out_vec[vi] = T.Cast(lts, (r_val[vb * VEC + vi] * inv_s) * (s_gs[w, be + vi] - ds))
                        else:
                            out_vec[vi] = T.Cast(lts, s_gs[w, be + vi])
                    for vi in T.vectorized(VEC):
                        dGateLogits[safe_t, be + vi] = out_vec[vi]

    return moe_group_topk_select_bwd_vec
