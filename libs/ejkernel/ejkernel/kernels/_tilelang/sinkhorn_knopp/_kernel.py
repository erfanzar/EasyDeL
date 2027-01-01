# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang ``@T.prim_func`` forward & checkpointed backward kernels for Sinkhorn-Knopp projection."""

import math

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_SMEM_BUDGET = 44 * 1024
_DMAP = {jnp.dtype(jnp.float16): "float16", jnp.dtype(jnp.bfloat16): "bfloat16", jnp.dtype(jnp.float32): "float32"}


def _dts(dtype) -> str:
    dt = jnp.dtype(dtype)
    if dt not in _DMAP:
        raise TypeError(f"Unsupported dtype for tile-lang sinkhorn_knopp: {dtype}")
    return _DMAP[dt]


def _choose_bwd_ckpt_config(rows: int, cols: int, n_iters: int) -> tuple[int, bool, int, int]:
    """Select ``(threads, use_smem, seg_k, num_segs)`` keeping checkpoint tape under 44 KiB SMEM."""
    n_inner = max(0, int(n_iters) - 1)
    if n_inner == 0:
        return 128, False, 1, 0
    seg_k = max(1, math.isqrt(n_inner))
    num_segs = (n_inner + seg_k - 1) // seg_k
    per_t = ((num_segs + 2 * seg_k) * int(rows) * int(cols) + seg_k * (int(rows) + int(cols))) * 4
    for th in (128, 64, 32):
        if th * per_t <= _SMEM_BUDGET:
            return th, True, seg_k, num_segs
    return 64, False, seg_k, num_segs


def make_sinkhorn_knopp_fwd_prim_func(rows: int, cols: int, n_iters: int, eps: float, dtype, threads: int = 128):
    """Build single-launch register-resident Sinkhorn-Knopp forward ``@T.prim_func``."""
    ts, acc, R, C, ITERS, eps_f = _dts(dtype), "float32", int(rows), int(cols), int(n_iters), float(eps)
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def sinkhorn_knopp_fwd(X: T.Tensor((N, R, C), ts), Out: T.Tensor((N, R, C), ts)):
        with T.Kernel(T.ceildiv(N, threads), threads=threads) as (bx,):
            idx = bx * threads + T.get_thread_binding(0)
            m = T.alloc_local((R, C), acc)
            s_acc = T.alloc_var(acc)
            if idx < N:
                for i in T.unroll(R):
                    for j in T.unroll(C):
                        m[i, j] = T.Cast(acc, X[idx, i, j])
                for it in T.serial(ITERS):
                    if it > 0:
                        for i in T.unroll(R):
                            s_acc = 0.0
                            for j in T.unroll(C):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.unroll(C):
                                m[i, j] = m[i, j] / den
                    for j in T.unroll(C):
                        s_acc = 0.0
                        for i in T.unroll(R):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for i in T.unroll(R):
                            m[i, j] = m[i, j] / den
                for i in T.unroll(R):
                    for j in T.unroll(C):
                        Out[idx, i, j] = T.Cast(ts, m[i, j])

    return sinkhorn_knopp_fwd


def make_sinkhorn_knopp_bwd_prim_func(rows: int, cols: int, n_iters: int, eps: float, dtype):
    """Build single-launch sqrt-checkpointed zero-drift SMEM backward ``@T.prim_func``."""
    ts, acc = _dts(dtype), "float32"
    R, C, N_INNER, eps_f = int(rows), int(cols), max(1, int(n_iters) - 1), float(eps)
    THREADS, _, K, NUM_SEGS = _choose_bwd_ckpt_config(R, C, int(n_iters))
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def sinkhorn_knopp_bwd_smem(X: T.Tensor((N, R, C), ts), dOut: T.Tensor((N, R, C), ts), dX: T.Tensor((N, R, C), ts)):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            idx = bx * THREADS + tid
            s_ckpt = T.alloc_shared((NUM_SEGS, R, C, THREADS), acc)
            s_xr = T.alloc_shared((K, R, C, THREADS), acc)
            s_xc = T.alloc_shared((K, R, C, THREADS), acc)
            s_dr = T.alloc_shared((K, R, THREADS), acc)
            s_dc = T.alloc_shared((K, C, THREADS), acc)
            m = T.alloc_local((R, C), acc)
            gm = T.alloc_local((R, C), acc)
            s_acc = T.alloc_var(acc)
            if idx < N:
                for i in T.unroll(R):
                    for j in T.unroll(C):
                        m[i, j] = T.Cast(acc, X[idx, i, j])
                        gm[i, j] = T.Cast(acc, dOut[idx, i, j])
                for j in T.unroll(C):
                    s_acc = 0.0
                    for i in T.unroll(R):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.unroll(R):
                        m[i, j] = m[i, j] / den
                for seg in T.serial(NUM_SEGS):
                    for i in T.unroll(R):
                        for j in T.unroll(C):
                            s_ckpt[seg, i, j, tid] = m[i, j]
                    for _s in T.serial(T.min(K, N_INNER - seg * K)):
                        for i in T.unroll(R):
                            s_acc = 0.0
                            for j in T.unroll(C):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.unroll(C):
                                m[i, j] = m[i, j] / den
                        for j in T.unroll(C):
                            s_acc = 0.0
                            for i in T.unroll(R):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for i in T.unroll(R):
                                m[i, j] = m[i, j] / den
                for seg_rev in T.serial(NUM_SEGS):
                    seg = (NUM_SEGS - 1) - seg_rev
                    bwd_len = T.min(K, N_INNER - seg * K)
                    for i in T.unroll(R):
                        for j in T.unroll(C):
                            m[i, j] = s_ckpt[seg, i, j, tid]
                    for s in T.serial(bwd_len):
                        for i in T.unroll(R):
                            s_acc = 0.0
                            for j in T.unroll(C):
                                s_xr[s, i, j, tid] = m[i, j]
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            s_dr[s, i, tid] = den
                            for j in T.unroll(C):
                                m[i, j] = m[i, j] / den
                        for j in T.unroll(C):
                            s_acc = 0.0
                            for i in T.unroll(R):
                                s_xc[s, i, j, tid] = m[i, j]
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            s_dc[s, j, tid] = den
                            for i in T.unroll(R):
                                m[i, j] = m[i, j] / den
                    for s_rev in T.serial(bwd_len):
                        s = (bwd_len - 1) - s_rev
                        for j in T.unroll(C):
                            den = s_dc[s, j, tid]
                            inv_d2 = 1.0 / (den * den)
                            s_acc = 0.0
                            for i in T.unroll(R):
                                s_acc = s_acc + (gm[i, j] * s_xc[s, i, j, tid]) * inv_d2
                            for i in T.unroll(R):
                                gm[i, j] = gm[i, j] / den - s_acc
                        for i in T.unroll(R):
                            den = s_dr[s, i, tid]
                            inv_d2 = 1.0 / (den * den)
                            s_acc = 0.0
                            for j in T.unroll(C):
                                s_acc = s_acc + (gm[i, j] * s_xr[s, i, j, tid]) * inv_d2
                            for j in T.unroll(C):
                                gm[i, j] = gm[i, j] / den - s_acc
                for j in T.unroll(C):
                    s_acc = 0.0
                    for i in T.unroll(R):
                        m[i, j] = T.Cast(acc, X[idx, i, j])
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    inv_d2 = 1.0 / (den * den)
                    s_acc = 0.0
                    for i in T.unroll(R):
                        s_acc = s_acc + (gm[i, j] * m[i, j]) * inv_d2
                    for i in T.unroll(R):
                        dX[idx, i, j] = T.Cast(ts, gm[i, j] / den - s_acc)

    return sinkhorn_knopp_bwd_smem
