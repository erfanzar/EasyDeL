# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Pure TileLang Blackwell SM100/SM103 GPU kernels for vectorized ``moe_row_gather`` and ``moe_row_gather_sum``."""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_FMAP = {jnp.dtype(jnp.float16): "float16", jnp.dtype(jnp.bfloat16): "bfloat16", jnp.dtype(jnp.float32): "float32"}
_OMAP = {**_FMAP, jnp.dtype(jnp.int8): "int8"}


def _dts(dtype, allow_int8: bool = False) -> str:
    dt, mp = jnp.dtype(dtype), (_OMAP if allow_int8 else _FMAP)
    if dt not in mp:
        raise TypeError(f"Unsupported dtype for tile-lang moe_row_gather: {dtype}")
    return mp[dt]


def vec_width_for_dtype(dtype) -> int:
    return 8 if int(jnp.dtype(dtype).itemsize) == 2 else 4


def can_vectorize_hidden(hidden: int, dtype) -> bool:
    vec = vec_width_for_dtype(dtype)
    return (int(hidden) % vec == 0) and (int(hidden) >= 2 * vec)


def make_moe_row_gather_vec_prim_func(hidden, x_dtype, out_dtype, has_scale, has_valid_rows, skip_negative, bv, rpc):
    """Build 128-bit vectorized ``moe_row_gather`` (no ``dot_with``) ``@T.prim_func``."""
    x_ts, out_ts, accum = _dts(x_dtype), _dts(out_dtype, True), "float32"
    SRC_ROWS, ROWS = tilelang_dynamic("SRC_ROWS", "int32"), tilelang_dynamic("ROWS", "int32")
    VEC, BV, RPC = vec_width_for_dtype(x_dtype), int(bv), int(rpc)
    HV, SKIP_NEG, SCALE_LEN = int(hidden) // VEC, bool(skip_negative), (ROWS if has_scale else 1)
    H_TILES, out_is_i8, direct = (HV + BV - 1) // BV, (out_ts == "int8"), ((not has_scale) and (out_ts == x_ts))
    SVEC, SN = (4, 2) if ((out_ts == accum) and (VEC == 8)) else (VEC, 1)
    QUAD_ROWS, RPC_QUADS, ZERO_LIT = (direct and (RPC >= 4) and ((RPC % 4) == 0)), RPC // 4, (0 if out_is_i8 else 0.0)

    @T.prim_func
    def moe_row_gather_vec(
        X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(ROWS, RPC), H_TILES, threads=BV) as (bx, hy):
            v_col = hy * BV + T.get_thread_binding(0)
            x_loc = T.alloc_local((VEC,), x_ts)
            if QUAD_ROWS:
                x_q = T.alloc_local((4, VEC), x_ts)
                idx_loc = T.alloc_local((RPC,), "int32")
                q_raw = T.alloc_local((4,), "int32")
                q_src = T.alloc_local((4,), "int32")
            if not direct:
                out_loc = T.alloc_local((VEC,), out_ts)
            if SKIP_NEG:
                z_loc = T.alloc_local((VEC,), out_ts)
                for e in T.unroll(VEC):
                    z_loc[e] = T.Cast(out_ts, ZERO_LIT)
            si = T.alloc_local((5,), "int32")
            r_base = bx * RPC
            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                si[0] = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                si[1] = T.min(ROWS, vr_v)
            else:
                si[0] = SRC_ROWS - 1
                si[1] = ROWS
            n_rows = T.max(T.min(si[1] - r_base, RPC), 0)
            si[4] = 0
            if v_col < HV:
                if QUAD_ROWS:
                    if n_rows == RPC:
                        si[4] = 1
                        for r_o in T.unroll(RPC):
                            idx_loc[r_o] = T.Cast("int32", Indices[r_base + r_o])
                        for q_o in T.unroll(RPC_QUADS):
                            r0 = r_base + q_o * 4
                            for m in T.unroll(4):
                                q_raw[m] = idx_loc[q_o * 4 + m]
                            if SKIP_NEG:
                                si[3] = T.if_then_else(
                                    (q_raw[0] >= 0) & (q_raw[1] >= 0) & (q_raw[2] >= 0) & (q_raw[3] >= 0), 1, 0
                                )
                            else:
                                si[3] = 1
                            if si[3] != 0:
                                for m in T.unroll(4):
                                    q_src[m] = T.min(T.max(q_raw[m], 0), si[0])
                                for m in T.unroll(4):
                                    for e in T.vectorized(VEC):
                                        x_q[m, e] = X[q_src[m], v_col, e]
                                for m in T.unroll(4):
                                    for e in T.vectorized(VEC):
                                        Out[r0 + m, v_col, e] = x_q[m, e]
                            else:
                                for m in T.unroll(4):
                                    if q_raw[m] >= 0:
                                        s0 = T.min(q_raw[m], si[0])
                                        for e in T.vectorized(VEC):
                                            x_loc[e] = X[s0, v_col, e]
                                        for e in T.vectorized(VEC):
                                            Out[r0 + m, v_col, e] = x_loc[e]
                                    else:
                                        for e in T.vectorized(VEC):
                                            Out[r0 + m, v_col, e] = z_loc[e]
                if si[4] == 0:
                    for r_o in T.serial(n_rows):
                        r_v = r_base + r_o
                        raw_v = T.Cast("int32", Indices[r_v])
                        si[2] = 0
                        if SKIP_NEG:
                            si[2] = T.if_then_else(raw_v < 0, 1, 0)
                        if si[2] != 0:
                            for s in T.unroll(SN):
                                for e in T.vectorized(SVEC):
                                    Out[r_v, v_col, s * 4 + e] = z_loc[s * 4 + e]
                        else:
                            src_v = T.min(T.max(raw_v, 0), si[0])
                            for e in T.vectorized(VEC):
                                x_loc[e] = X[src_v, v_col, e]
                            if direct:
                                for e in T.vectorized(VEC):
                                    Out[r_v, v_col, e] = x_loc[e]
                            else:
                                if has_scale:
                                    sv = Scale[r_v]
                                for e in T.unroll(VEC):
                                    if has_scale:
                                        out_loc[e] = T.Cast(out_ts, T.Cast(accum, x_loc[e]) * sv)
                                    elif out_is_i8:
                                        out_loc[e] = T.Cast(out_ts, T.Cast(accum, x_loc[e]))
                                    else:
                                        out_loc[e] = T.Cast(out_ts, x_loc[e])
                                for s in T.unroll(SN):
                                    for e in T.vectorized(SVEC):
                                        Out[r_v, v_col, s * 4 + e] = out_loc[s * 4 + e]

    return moe_row_gather_vec


def make_moe_row_gather_dot_vec_prim_func(
    hidden, x_dtype, dot_dtype, out_dtype, has_scale, has_valid_rows, skip_negative, bv, rpc=1
):
    """Build 128-bit vectorized ``moe_row_gather`` with fused 2-barrier warp-strided fp32 row dot."""
    x_ts, dw_ts, out_ts, accum = _dts(x_dtype), _dts(dot_dtype), _dts(out_dtype, True), "float32"
    SRC_ROWS, ROWS = tilelang_dynamic("SRC_ROWS", "int32"), tilelang_dynamic("ROWS", "int32")
    VEC, BV, RPC = vec_width_for_dtype(x_dtype), int(bv), max(1, int(rpc))
    HV = int(hidden) // VEC
    NUM_TILES, NUM_WARPS, SKIP_NEG, SCALE_LEN = (
        (HV + BV - 1) // BV,
        max(1, BV // 32),
        bool(skip_negative),
        (ROWS if has_scale else 1),
    )
    out_is_i8, direct = (out_ts == "int8"), ((not has_scale) and (out_ts == x_ts))
    SVEC_O, SN_O = (4, 2) if ((out_ts == accum) and (VEC == 8)) else (VEC, 1)
    SVEC_D, SN_D, ZERO_LIT = (4, 2) if ((dw_ts == accum) and (VEC == 8)) else (VEC, 1), 0 if out_is_i8 else 0.0

    @T.prim_func
    def moe_row_gather_dot_vec(
        X: T.Tensor((SRC_ROWS, HV, VEC), x_ts),
        Indices: T.Tensor((ROWS,), "int32"),
        Scale: T.Tensor((SCALE_LEN,), accum),
        DotWith: T.Tensor((ROWS, HV, VEC), dw_ts),
        ValidRows: T.Tensor((1,), "int32"),
        Out: T.Tensor((ROWS, HV, VEC), out_ts),
        DotOut: T.Tensor((ROWS,), accum),
    ):
        with T.Kernel(T.ceildiv(ROWS, RPC), threads=BV) as bx:
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((RPC, BV), accum)
            if NUM_WARPS > 1:
                s_w0 = T.alloc_shared((RPC, 33), accum)
            x_loc = T.alloc_local((VEC,), x_ts)
            dw_loc = T.alloc_local((VEC,), dw_ts)
            out_loc = T.alloc_local((VEC,), out_ts)
            if SKIP_NEG:
                z_loc = T.alloc_local((VEC,), out_ts)
                for e in T.unroll(VEC):
                    z_loc[e] = T.Cast(out_ts, ZERO_LIT)
            si = T.alloc_local((5,), "int32")
            sf = T.alloc_local((3,), accum)
            r_base = bx * RPC
            if has_valid_rows:
                vr_v = T.Cast("int32", ValidRows[0])
                si[0] = T.max(T.min(vr_v, SRC_ROWS) - 1, 0)
                si[1] = T.min(ROWS, vr_v)
            else:
                si[0] = SRC_ROWS - 1
                si[1] = ROWS
            for r_o in T.unroll(RPC):
                r_v = r_base + r_o
                sf[0] = 0.0
                si[2] = 0
                si[3] = 0
                si[4] = 0
                if r_v < si[1]:
                    raw_v = T.Cast("int32", Indices[r_v])
                    if SKIP_NEG:
                        si[3] = T.if_then_else(raw_v >= 0, 1, 0)
                        si[4] = T.if_then_else(raw_v < 0, 1, 0)
                    else:
                        si[3] = 1
                    si[2] = T.min(T.max(raw_v, 0), si[0])
                if has_scale:
                    if si[3] != 0:
                        sf[2] = Scale[r_v]
                for ti in T.serial(NUM_TILES):
                    v_col = ti * BV + tid
                    if v_col < HV:
                        if SKIP_NEG:
                            if si[4] != 0:
                                for s in T.unroll(SN_O):
                                    for e in T.vectorized(SVEC_O):
                                        Out[r_v, v_col, s * 4 + e] = z_loc[s * 4 + e]
                        if si[3] != 0:
                            for e in T.vectorized(VEC):
                                x_loc[e] = X[si[2], v_col, e]
                            for s in T.unroll(SN_D):
                                for e in T.vectorized(SVEC_D):
                                    dw_loc[s * 4 + e] = DotWith[r_v, v_col, s * 4 + e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x_loc[e])
                                sf[0] = sf[0] + xv * T.Cast(accum, dw_loc[e])
                                if has_scale:
                                    out_loc[e] = T.Cast(out_ts, xv * sf[2])
                                elif out_is_i8:
                                    out_loc[e] = T.Cast(out_ts, xv)
                                elif not direct:
                                    out_loc[e] = T.Cast(out_ts, x_loc[e])
                                else:
                                    out_loc[e] = x_loc[e]
                            for s in T.unroll(SN_O):
                                for e in T.vectorized(SVEC_O):
                                    Out[r_v, v_col, s * 4 + e] = out_loc[s * 4 + e]
                s_red[r_o, tid] = sf[0]
            T.sync_threads()
            if NUM_WARPS == 1:
                if tid == 0:
                    sf[1] = 0.0
                    for ki in T.unroll(32):
                        sf[1] = sf[1] + s_red[0, ki]
                    if r_base < ROWS:
                        DotOut[r_base] = sf[1]
            else:
                if tid < RPC * 32:
                    rw = tid // 32
                    ll = tid - rw * 32
                    sf[1] = 0.0
                    for wi in T.unroll(NUM_WARPS):
                        sf[1] = sf[1] + s_red[rw, wi * 32 + ll]
                    s_w0[rw, ll] = sf[1]
                T.sync_threads()
                if tid < RPC:
                    sf[1] = 0.0
                    for ki in T.unroll(32):
                        sf[1] = sf[1] + s_w0[tid, ki]
                    if (r_base + tid) < ROWS:
                        DotOut[r_base + tid] = sf[1]

    return moe_row_gather_dot_vec


def make_moe_row_gather_sum_vec_prim_func(k, hidden, y_dtype, w_dtype, out_dtype, skip_negative, bv, rpc):
    """Build 128-bit vectorized quad-K fused ``moe_row_gather_sum`` ``@T.prim_func``."""
    y_ts, w_ts, out_ts, accum = _dts(y_dtype), _dts(w_dtype), _dts(out_dtype), "float32"
    SRC_ROWS, TOKENS = tilelang_dynamic("SRC_ROWS", "int32"), tilelang_dynamic("TOKENS", "int32")
    K_, VEC, BV, RPC = int(k), vec_width_for_dtype(y_dtype), int(bv), int(rpc)
    HV, SKIP_NEG = int(hidden) // VEC, bool(skip_negative)
    H_TILES, out_is_f32, K_QUADS, K_REM = (HV + BV - 1) // BV, (out_ts == accum), K_ // 4, K_ % 4
    SVEC_O, SN_O = (4, 2) if ((out_ts == accum) and (VEC == 8)) else (VEC, 1)

    @T.prim_func
    def moe_row_gather_sum_vec(
        Y: T.Tensor((SRC_ROWS, HV, VEC), y_ts),
        Indices: T.Tensor((TOKENS, K_), "int32"),
        Weights: T.Tensor((TOKENS, K_), w_ts),
        Out: T.Tensor((TOKENS, HV, VEC), out_ts),
    ):
        with T.Kernel(T.ceildiv(TOKENS, RPC), H_TILES, threads=BV) as (bx, hy):
            v_col = hy * BV + T.get_thread_binding(0)
            y_q = T.alloc_local((4, VEC), y_ts)
            acc0 = T.alloc_local((VEC,), accum)
            if not out_is_f32:
                out_loc = T.alloc_local((VEC,), out_ts)
            if K_QUADS > 0:
                w_q = T.alloc_local((4,), accum)
                r_q = T.alloc_local((4,), "int32")
                s_q = T.alloc_local((4,), "int32")
            si = T.alloc_local((2,), "int32")
            t_base = bx * RPC
            n_tok = T.max(T.min(TOKENS - t_base, RPC), 0)
            if v_col < HV:
                for r_o in T.serial(n_tok):
                    t_v = t_base + r_o
                    for e in T.unroll(VEC):
                        acc0[e] = 0.0
                    if K_QUADS > 0:
                        for q in T.serial(K_QUADS):
                            j0 = q * 4
                            for m in T.unroll(4):
                                w_q[m] = T.Cast(accum, Weights[t_v, j0 + m])
                                r_q[m] = T.Cast("int32", Indices[t_v, j0 + m])
                            if SKIP_NEG:
                                si[0] = T.if_then_else(
                                    (r_q[0] >= 0) & (r_q[1] >= 0) & (r_q[2] >= 0) & (r_q[3] >= 0), 1, 0
                                )
                            else:
                                si[0] = 1
                            if si[0] != 0:
                                for m in T.unroll(4):
                                    s_q[m] = T.min(T.max(r_q[m], 0), SRC_ROWS - 1)
                                for m in T.unroll(4):
                                    for e in T.vectorized(VEC):
                                        y_q[m, e] = Y[s_q[m], v_col, e]
                                for m in T.unroll(4):
                                    for e in T.unroll(VEC):
                                        acc0[e] = acc0[e] + w_q[m] * T.Cast(accum, y_q[m, e])
                            else:
                                for m in T.unroll(4):
                                    if r_q[m] >= 0:
                                        sr = T.min(r_q[m], SRC_ROWS - 1)
                                        for e in T.vectorized(VEC):
                                            y_q[0, e] = Y[sr, v_col, e]
                                        for e in T.unroll(VEC):
                                            acc0[e] = acc0[e] + w_q[m] * T.Cast(accum, y_q[0, e])
                    if K_REM > 0:
                        for rem_i in T.unroll(K_REM):
                            jr = K_QUADS * 4 + rem_i
                            wr = T.Cast(accum, Weights[t_v, jr])
                            rr = T.Cast("int32", Indices[t_v, jr])
                            if SKIP_NEG:
                                si[1] = T.if_then_else(rr >= 0, 1, 0)
                            else:
                                si[1] = 1
                            if si[1] != 0:
                                sr = T.min(T.max(rr, 0), SRC_ROWS - 1)
                                for e in T.vectorized(VEC):
                                    y_q[0, e] = Y[sr, v_col, e]
                                for e in T.unroll(VEC):
                                    acc0[e] = acc0[e] + wr * T.Cast(accum, y_q[0, e])
                    if out_is_f32:
                        for s in T.unroll(SN_O):
                            for e in T.vectorized(SVEC_O):
                                Out[t_v, v_col, s * 4 + e] = acc0[s * 4 + e]
                    else:
                        for e in T.unroll(VEC):
                            out_loc[e] = T.Cast(out_ts, acc0[e])
                        for e in T.vectorized(VEC):
                            Out[t_v, v_col, e] = out_loc[e]

    return moe_row_gather_sum_vec
