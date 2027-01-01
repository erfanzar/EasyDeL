# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Native TileLang ``@T.prim_func`` streaming vectorized forward & fused backward kernels for ``causal_conv1d``."""

import jax.numpy as jnp
import tilelang.language as T

_LOG2E: float = 1.4426950408889634
_DMAP = {jnp.dtype(jnp.float16): "float16", jnp.dtype(jnp.bfloat16): "bfloat16", jnp.dtype(jnp.float32): "float32"}


def _dts(dtype) -> str:
    dt = jnp.dtype(dtype)
    if dt not in _DMAP:
        raise TypeError(f"Unsupported dtype for tile-lang causal_conv1d: {dtype}")
    return _DMAP[dt]


def make_causal_conv1d_fwd_vec_stream_prim_func(*args):
    """Build zero-SMEM, zero-barrier 4-step vectorized streaming forward ``@T.prim_func``."""
    B, S, D, W, has_bias, has_seg, use_silu, x_dt, w_dt, b_dt, sp_s, vec, th = args
    x_ts, w_ts, b_ts, accum = _dts(x_dt), _dts(w_dt), _dts(b_dt), "float32"
    B, S, D, W, VEC, THREADS = int(B), int(S), int(D), int(W), int(vec), int(th)
    BC, MAX_LAG, MAX_LAG_A, SPLIT_S = THREADS * VEC, W - 1, max(1, W - 1), max(1, int(sp_s))
    BASE_CHUNK, REM_SPLITS = S // SPLIT_S, S % SPLIT_S
    w_reg_ts, b_reg_ts = (accum if W <= 4 else w_ts), (accum if W <= 4 else b_ts)
    B_LEN, SEG_B, SEG_S = (D if has_bias else 1), (B if has_seg else 1), (S if has_seg else 1)

    @T.prim_func
    def causal_conv1d_fwd_vec_stream(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        Out: T.Tensor((B, S, D), x_ts),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            c_base = cx * BC + T.get_thread_binding(0) * VEC
            w_reg = T.alloc_local((W, VEC), w_reg_ts)
            if MAX_LAG > 0:
                xh = T.alloc_local((MAX_LAG_A, VEC), x_ts)
            if has_bias:
                b_reg = T.alloc_local((VEC,), b_reg_ts)
            xb = T.alloc_local((4, VEC), x_ts)
            yb = T.alloc_local((4, VEC), x_ts)
            x_cur = T.alloc_local((VEC,), x_ts)
            if has_seg:
                if MAX_LAG > 0:
                    sh = T.alloc_local((MAX_LAG_A,), "int32")
                segb = T.alloc_local((4,), "int32")
                cur_seg = T.alloc_var("int32")
            st = T.alloc_local((2,), accum)
            s_start = sp * BASE_CHUNK + T.min(sp, REM_SPLITS)
            s_len = BASE_CHUNK + T.if_then_else(sp < REM_SPLITS, 1, 0)
            s_end = s_start + s_len
            if (c_base < D) & (s_len > 0):
                for u in T.unroll(VEC):
                    for l in T.unroll(W):
                        w_reg[l, u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 1 - l])
                    if MAX_LAG > 0:
                        for l in T.unroll(MAX_LAG):
                            xh[l, u] = T.Cast(x_ts, 0.0)
                    if has_bias:
                        b_reg[u] = T.Cast(b_reg_ts, Bias[c_base + u])
                if has_seg and MAX_LAG > 0:
                    for l in T.unroll(MAX_LAG):
                        sh[l] = -2
                if MAX_LAG > 0:
                    for h_i in T.unroll(MAX_LAG):
                        g_h = s_start - MAX_LAG + h_i
                        if (g_h >= 0) & (g_h < S):
                            for u in T.vectorized(VEC):
                                x_cur[u] = X[b, g_h, c_base + u]
                            if has_seg:
                                cur_seg = SegIds[b, g_h]
                        else:
                            for u in T.unroll(VEC):
                                x_cur[u] = T.Cast(x_ts, 0.0)
                            if has_seg:
                                cur_seg = -2
                        for u in T.unroll(VEC):
                            if MAX_LAG > 1:
                                for k in T.unroll(MAX_LAG - 1):
                                    xh[MAX_LAG - 1 - k, u] = xh[MAX_LAG - 2 - k, u]
                            xh[0, u] = x_cur[u]
                        if has_seg:
                            if MAX_LAG > 1:
                                for k in T.unroll(MAX_LAG - 1):
                                    sh[MAX_LAG - 1 - k] = sh[MAX_LAG - 2 - k]
                            sh[0] = cur_seg
                for blk in T.serial(T.ceildiv(s_len, 4)):
                    tb = s_start + blk * 4
                    for qs in T.unroll(4):
                        if tb + qs < s_end:
                            for u in T.vectorized(VEC):
                                xb[qs, u] = X[b, tb + qs, c_base + u]
                            if has_seg:
                                segb[qs] = SegIds[b, tb + qs]
                    for qs in T.unroll(4):
                        if tb + qs < s_end:
                            if has_seg:
                                cur_seg = segb[qs]
                            for u in T.unroll(VEC):
                                if has_bias:
                                    st[0] = T.Cast(accum, b_reg[u])
                                else:
                                    st[0] = 0.0
                                t0 = T.Cast(accum, xb[qs, u]) * T.Cast(accum, w_reg[0, u])
                                if has_seg:
                                    st[0] = st[0] + T.if_then_else(cur_seg >= 0, t0, 0.0)
                                else:
                                    st[0] = st[0] + t0
                                if MAX_LAG > 0:
                                    for l in T.unroll(MAX_LAG):
                                        tl = T.Cast(accum, xh[l, u]) * T.Cast(accum, w_reg[l + 1, u])
                                        if has_seg:
                                            st[0] = st[0] + T.if_then_else((cur_seg >= 0) & (sh[l] == cur_seg), tl, 0.0)
                                        else:
                                            st[0] = st[0] + tl
                                if use_silu:
                                    st[1] = st[0] / (1.0 + T.exp2(-st[0] * _LOG2E))
                                else:
                                    st[1] = st[0]
                                if has_seg:
                                    st[1] = T.if_then_else(cur_seg >= 0, st[1], 0.0)
                                yb[qs, u] = T.Cast(x_ts, st[1])
                                if MAX_LAG > 0:
                                    if MAX_LAG > 1:
                                        for k in T.unroll(MAX_LAG - 1):
                                            xh[MAX_LAG - 1 - k, u] = xh[MAX_LAG - 2 - k, u]
                                    xh[0, u] = xb[qs, u]
                            if has_seg and MAX_LAG > 0:
                                if MAX_LAG > 1:
                                    for k in T.unroll(MAX_LAG - 1):
                                        sh[MAX_LAG - 1 - k] = sh[MAX_LAG - 2 - k]
                                sh[0] = cur_seg
                    for qs in T.unroll(4):
                        if tb + qs < s_end:
                            for u in T.vectorized(VEC):
                                Out[b, tb + qs, c_base + u] = yb[qs, u]

    return causal_conv1d_fwd_vec_stream


def make_causal_conv1d_bwd_dx_dwb_vec_fused_prim_func(*args):
    """Build zero-SMEM, zero-barrier forward-walking 4-step vectorized fused ``dX + dW/dB`` ``@T.prim_func``."""
    B, S, D, W, has_bias, has_seg, use_silu, x_dt, w_dt, b_dt, dy_dt, sp_s, vec, th = args
    x_ts, w_ts, b_ts, dy_ts, accum = _dts(x_dt), _dts(w_dt), _dts(b_dt), _dts(dy_dt), "float32"
    B, S, D, W, VEC, THREADS = int(B), int(S), int(D), int(W), int(vec), int(th)
    BC, MAX_LAG, MAX_LAG_A, SPLIT_S = THREADS * VEC, W - 1, max(1, W - 1), max(1, int(sp_s))
    TOTAL_SPLITS, BASE_CHUNK, REM_SPLITS = B * SPLIT_S, S // SPLIT_S, S % SPLIT_S
    B_LEN, SEG_B, SEG_S = (D if has_bias else 1), (B if has_seg else 1), (S if has_seg else 1)
    W_OUT, need_bias_reg = (W + 1 if has_bias else W), bool(use_silu and has_bias)
    w_reg_ts, b_reg_ts = (accum if W <= 4 else w_ts), (accum if W <= 4 else b_ts)

    @T.prim_func
    def causal_conv1d_bwd_dx_dwb_vec_fused(
        X: T.Tensor((B, S, D), x_ts),
        Weight: T.Tensor((D, W), w_ts),
        Bias: T.Tensor((B_LEN,), b_ts),
        SegIds: T.Tensor((SEG_B, SEG_S), "int32"),
        dY: T.Tensor((B, S, D), dy_ts),
        dX: T.Tensor((B, S, D), x_ts),
        Partials: T.Tensor((TOTAL_SPLITS, W_OUT, D), accum),
    ):
        with T.Kernel(T.ceildiv(D, BC), SPLIT_S, B, threads=THREADS) as (cx, sp, b):
            c_base = cx * BC + T.get_thread_binding(0) * VEC
            w_reg = T.alloc_local((W, VEC), w_reg_ts)
            acc_w = T.alloc_local((W, VEC), accum)
            if MAX_LAG > 0:
                xh = T.alloc_local((MAX_LAG_A, VEC), x_ts)
                dz_h = T.alloc_local((MAX_LAG_A, VEC), accum)
            if has_bias:
                acc_b = T.alloc_local((VEC,), accum)
            if need_bias_reg:
                b_reg = T.alloc_local((VEC,), b_reg_ts)
            xb = T.alloc_local((4, VEC), x_ts)
            dyb = T.alloc_local((4, VEC), dy_ts)
            dxb = T.alloc_local((4, VEC), x_ts)
            x_cur = T.alloc_local((VEC,), x_ts)
            if has_seg:
                if MAX_LAG > 0:
                    sh = T.alloc_local((MAX_LAG_A,), "int32")
                    sdz = T.alloc_local((MAX_LAG_A,), "int32")
                segb = T.alloc_local((4,), "int32")
                cur_seg = T.alloc_var("int32")
            st = T.alloc_local((4,), accum)
            s_start = sp * BASE_CHUNK + T.min(sp, REM_SPLITS)
            s_len = BASE_CHUNK + T.if_then_else(sp < REM_SPLITS, 1, 0)
            s_end = s_start + s_len
            t_load_end = T.min(S, s_end + MAX_LAG)
            if c_base < D:
                for u in T.unroll(VEC):
                    for l in T.unroll(W):
                        w_reg[l, u] = T.Cast(w_reg_ts, Weight[c_base + u, W - 1 - l])
                        acc_w[l, u] = 0.0
                    if MAX_LAG > 0:
                        for l in T.unroll(MAX_LAG):
                            xh[l, u] = T.Cast(x_ts, 0.0)
                            dz_h[l, u] = 0.0
                    if has_bias:
                        acc_b[u] = 0.0
                    if need_bias_reg:
                        b_reg[u] = T.Cast(b_reg_ts, Bias[c_base + u])
                if has_seg and MAX_LAG > 0:
                    for l in T.unroll(MAX_LAG):
                        sh[l] = -2
                        sdz[l] = -2
                if s_len > 0:
                    if MAX_LAG > 0:
                        for h_i in T.unroll(MAX_LAG):
                            g_h = s_start - MAX_LAG + h_i
                            if (g_h >= 0) & (g_h < S):
                                for u in T.vectorized(VEC):
                                    x_cur[u] = X[b, g_h, c_base + u]
                                if has_seg:
                                    cur_seg = SegIds[b, g_h]
                            else:
                                for u in T.unroll(VEC):
                                    x_cur[u] = T.Cast(x_ts, 0.0)
                                if has_seg:
                                    cur_seg = -2
                            for u in T.unroll(VEC):
                                for k in T.unroll(MAX_LAG - 1):
                                    xh[MAX_LAG - 1 - k, u] = xh[MAX_LAG - 2 - k, u]
                                xh[0, u] = x_cur[u]
                            if has_seg:
                                for k in T.unroll(MAX_LAG - 1):
                                    sh[MAX_LAG - 1 - k] = sh[MAX_LAG - 2 - k]
                                sh[0] = cur_seg
                    for blk in T.serial(T.ceildiv(s_len + MAX_LAG, 4)):
                        tb = s_start + blk * 4
                        for qs in T.unroll(4):
                            t = tb + qs
                            if t < t_load_end:
                                for u in T.vectorized(VEC):
                                    xb[qs, u] = X[b, t, c_base + u]
                                for u in T.vectorized(VEC):
                                    dyb[qs, u] = dY[b, t, c_base + u]
                                if has_seg:
                                    segb[qs] = SegIds[b, t]
                            elif has_seg:
                                segb[qs] = -2
                        for qs in T.unroll(4):
                            t = tb + qs
                            u_out = t - MAX_LAG
                            if t < s_end + MAX_LAG:
                                if has_seg:
                                    cur_seg = segb[qs]
                                for u in T.unroll(VEC):
                                    if t < S:
                                        st[0] = T.Cast(accum, xb[qs, u])
                                        dy_c = T.Cast(accum, dyb[qs, u])
                                        if use_silu:
                                            if need_bias_reg:
                                                st[1] = T.Cast(accum, b_reg[u])
                                            else:
                                                st[1] = 0.0
                                            t0 = st[0] * T.Cast(accum, w_reg[0, u])
                                            if has_seg:
                                                st[1] = st[1] + T.if_then_else(cur_seg >= 0, t0, 0.0)
                                            else:
                                                st[1] = st[1] + t0
                                            if MAX_LAG > 0:
                                                for l in T.unroll(MAX_LAG):
                                                    tl = T.Cast(accum, xh[l, u]) * T.Cast(accum, w_reg[l + 1, u])
                                                    if has_seg:
                                                        st[1] = st[1] + T.if_then_else(
                                                            (cur_seg >= 0) & (sh[l] == cur_seg), tl, 0.0
                                                        )
                                                    else:
                                                        st[1] = st[1] + tl
                                            sg = 1.0 / (1.0 + T.exp2(-st[1] * _LOG2E))
                                            dz_r = dy_c * sg * (1.0 + st[1] * (1.0 - sg))
                                        else:
                                            dz_r = dy_c
                                        if has_seg:
                                            st[2] = T.if_then_else(cur_seg >= 0, dz_r, 0.0)
                                        else:
                                            st[2] = dz_r
                                    else:
                                        st[2] = 0.0
                                    if t < s_end:
                                        acc_w[0, u] = acc_w[0, u] + st[2] * st[0]
                                        if MAX_LAG > 0:
                                            for l in T.unroll(MAX_LAG):
                                                dw_l = st[2] * T.Cast(accum, xh[l, u])
                                                if has_seg:
                                                    acc_w[l + 1, u] = acc_w[l + 1, u] + T.if_then_else(
                                                        (cur_seg >= 0) & (sh[l] == cur_seg), dw_l, 0.0
                                                    )
                                                else:
                                                    acc_w[l + 1, u] = acc_w[l + 1, u] + dw_l
                                        if has_bias:
                                            acc_b[u] = acc_b[u] + st[2]
                                    if (u_out >= s_start) & (u_out < s_end):
                                        if MAX_LAG == 0:
                                            st[3] = st[2] * T.Cast(accum, w_reg[0, u])
                                        else:
                                            st[3] = dz_h[0, u] * T.Cast(accum, w_reg[0, u])
                                            if MAX_LAG > 1:
                                                for k in T.unroll(MAX_LAG - 1):
                                                    dk = dz_h[k + 1, u] * T.Cast(accum, w_reg[k + 1, u])
                                                    if has_seg:
                                                        st[3] = st[3] + T.if_then_else(
                                                            (sdz[0] >= 0) & (sdz[k + 1] == sdz[0]), dk, 0.0
                                                        )
                                                    else:
                                                        st[3] = st[3] + dk
                                            dl = st[2] * T.Cast(accum, w_reg[MAX_LAG, u])
                                            if has_seg:
                                                st[3] = st[3] + T.if_then_else(
                                                    (sdz[0] >= 0) & (cur_seg == sdz[0]), dl, 0.0
                                                )
                                            else:
                                                st[3] = st[3] + dl
                                        dxb[qs, u] = T.Cast(x_ts, st[3])
                                    if MAX_LAG > 0:
                                        if MAX_LAG > 1:
                                            for k in T.unroll(MAX_LAG - 1):
                                                xh[MAX_LAG - 1 - k, u] = xh[MAX_LAG - 2 - k, u]
                                                dz_h[k, u] = dz_h[k + 1, u]
                                        xh[0, u] = xb[qs, u]
                                        dz_h[MAX_LAG - 1, u] = st[2]
                                if has_seg and MAX_LAG > 0:
                                    if MAX_LAG > 1:
                                        for k in T.unroll(MAX_LAG - 1):
                                            sh[MAX_LAG - 1 - k] = sh[MAX_LAG - 2 - k]
                                            sdz[k] = sdz[k + 1]
                                    sh[0] = cur_seg
                                    sdz[MAX_LAG - 1] = cur_seg
                        for qs in T.unroll(4):
                            u_out = tb + qs - MAX_LAG
                            if (u_out >= s_start) & (u_out < s_end):
                                for u in T.vectorized(VEC):
                                    dX[b, u_out, c_base + u] = dxb[qs, u]
                p_idx = b * SPLIT_S + sp
                for u in T.unroll(VEC):
                    for l in T.unroll(W):
                        Partials[p_idx, W - 1 - l, c_base + u] = acc_w[l, u]
                    if has_bias:
                        Partials[p_idx, W, c_base + u] = acc_b[u]

    return causal_conv1d_bwd_dx_dwb_vec_fused


def make_causal_conv1d_bwd_dwb_reduce_prim_func(
    dim, width, split_s, has_bias, w_dtype, b_dtype, block_c=64, reduce_threads=1
):
    """Reduce split-``S`` float32 partials into final ``dWeight`` and optional ``dBias``."""
    w_ts, b_ts, accum = _dts(w_dtype), _dts(b_dtype), "float32"
    D, W, SPLIT_S, BC, RT = int(dim), int(width), max(1, int(split_s)), int(block_c), max(1, int(reduce_threads))
    W_OUT, DB_LEN = (W + 1 if has_bias else W), (D if has_bias else 1)

    @T.prim_func
    def causal_conv1d_bwd_dwb_reduce(
        Partials: T.Tensor((SPLIT_S, W_OUT, D), accum), dWeight: T.Tensor((D, W), w_ts), dBias: T.Tensor((DB_LEN,), b_ts)
    ):
        with T.Kernel(T.ceildiv(D, BC), W_OUT, threads=BC * RT) as (cx, kx):
            tid = T.get_thread_binding(0)
            c_loc = tid % BC
            rt = tid // BC
            g_c = cx * BC + c_loc
            acc_v = T.alloc_var(accum)
            if RT > 1:
                red_sh = T.alloc_shared((RT, BC), accum)
            acc_v = 0.0
            if g_c < D:
                for sp_step in T.serial(T.ceildiv(SPLIT_S, RT)):
                    sp = sp_step * RT + rt
                    if sp < SPLIT_S:
                        acc_v = acc_v + Partials[sp, kx, g_c]
            if RT > 1:
                red_sh[rt, c_loc] = acc_v
                T.sync_threads()
            if (rt == 0) & (g_c < D):
                if RT > 1:
                    acc_v = 0.0
                    for r_i in T.unroll(RT):
                        acc_v = acc_v + red_sh[r_i, c_loc]
                if has_bias:
                    if kx < W:
                        dWeight[g_c, kx] = T.Cast(w_ts, acc_v)
                    else:
                        dBias[g_c] = T.Cast(b_ts, acc_v)
                else:
                    dWeight[g_c, kx] = T.Cast(w_ts, acc_v)
            if not has_bias:
                if (cx == 0) & (kx == 0) & (tid == 0):
                    dBias[0] = T.Cast(b_ts, 0.0)

    return causal_conv1d_bwd_dwb_reduce
