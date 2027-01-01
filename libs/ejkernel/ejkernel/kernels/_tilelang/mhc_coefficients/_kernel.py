# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""TileLang ``@T.prim_func`` forward & backward kernels for manifold hyper-connection coefficients."""

import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

BWD_NUM_CTAS, _SMEM_BUDGET = 296, 44 * 1024


def _choose_bwd_smem_config(hc: int, n_iters: int) -> tuple[int, bool]:
    per_t = (int(n_iters) * int(hc) + max(1, int(n_iters) - 1) * int(hc) + 1) * 4
    for th in (128, 64, 32):
        if th * per_t <= _SMEM_BUDGET:
            return th, True
    return 64, False


def make_mhc_fwd_prim_func(hc_mult: int, n_iters: int, eps: float, threads: int = 128):
    """Build single-launch register-resident ``mhc_coefficients`` forward ``@T.prim_func``."""
    acc, HC, ITERS, eps_f = "float32", int(hc_mult), int(n_iters), float(eps)
    MIX, N = HC * (HC + 2), tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_fwd(
        Logits: T.Tensor((N, MIX), acc),
        Base: T.Tensor((MIX,), acc),
        Scale: T.Tensor((3,), acc),
        Pre: T.Tensor((N, HC), acc),
        Post: T.Tensor((N, HC), acc),
        Comb: T.Tensor((N, HC, HC), acc),
    ):
        with T.Kernel(T.ceildiv(N, threads), threads=threads) as (bx,):
            idx = bx * threads + T.get_thread_binding(0)
            m = T.alloc_local((HC, HC), acc)
            rmax = T.alloc_var(acc)
            s_acc = T.alloc_var(acc)
            if idx < N:
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]
                for i in T.unroll(HC):
                    Pre[idx, i] = 1.0 / (1.0 + T.exp(-(Logits[idx, i] * s0 + Base[i]))) + eps_f
                    Post[idx, i] = 2.0 / (1.0 + T.exp(-(Logits[idx, HC + i] * s1 + Base[HC + i])))
                for i in T.unroll(HC):
                    rmax = -T.infinity(acc)
                    for j in T.unroll(HC):
                        zv = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = zv
                        rmax = T.max(rmax, zv)
                    s_acc = 0.0
                    for j in T.unroll(HC):
                        ev = T.exp(m[i, j] - rmax)
                        m[i, j] = ev
                        s_acc = s_acc + ev
                    for j in T.unroll(HC):
                        m[i, j] = (m[i, j] / s_acc) + eps_f
                for it in T.serial(ITERS):
                    if it > 0:
                        for i in T.unroll(HC):
                            s_acc = 0.0
                            for j in T.unroll(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.unroll(HC):
                                m[i, j] = m[i, j] / den
                    for j in T.unroll(HC):
                        s_acc = 0.0
                        for i in T.unroll(HC):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for i in T.unroll(HC):
                            m[i, j] = m[i, j] / den
                for i in T.unroll(HC):
                    for j in T.unroll(HC):
                        Comb[idx, i, j] = m[i, j]

    return mhc_fwd


def make_mhc_bwd_prim_func(hc_mult: int, n_iters: int, eps: float, num_ctas: int = BWD_NUM_CTAS):
    """Build Stage-1 deterministic SMEM-tape backward ``@T.prim_func`` for ``mhc_coefficients``."""
    acc, HC, ITERS, eps_f = "float32", int(hc_mult), int(n_iters), float(eps)
    MIX, DR, NUM_CTAS, OUT_C = HC * (HC + 2), max(1, ITERS - 1), int(num_ctas), HC * (HC + 2) + 3
    THREADS = _choose_bwd_smem_config(HC, ITERS)[0]
    STRIDE, RED_STEPS, HALF_T = NUM_CTAS * THREADS, THREADS.bit_length() - 1, THREADS // 2
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_bwd(
        Logits: T.Tensor((N, MIX), acc),
        Base: T.Tensor((MIX,), acc),
        Scale: T.Tensor((3,), acc),
        dPre: T.Tensor((N, HC), acc),
        dPost: T.Tensor((N, HC), acc),
        dComb: T.Tensor((N, HC, HC), acc),
        dLogits: T.Tensor((N, MIX), acc),
        PartialOut: T.Tensor((NUM_CTAS, OUT_C), acc),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            s_dc = T.alloc_shared((ITERS, HC, THREADS), acc)
            s_dr = T.alloc_shared((DR, HC, THREADS), acc)
            s_red = T.alloc_shared((THREADS,), acc)
            p = T.alloc_local((HC, HC), acc)
            m = T.alloc_local((HC, HC), acc)
            gm = T.alloc_local((HC, HC), acc)
            acc_o = T.alloc_local((OUT_C,), acc)
            rmax = T.alloc_var(acc)
            s_acc = T.alloc_var(acc)
            s0 = Scale[0]
            s1 = Scale[1]
            s2 = Scale[2]
            for k_i in T.unroll(OUT_C):
                acc_o[k_i] = 0.0
            for step in T.serial(T.ceildiv(N, STRIDE)):
                idx = step * STRIDE + bx * THREADS + tid
                if idx < N:
                    for i in T.unroll(HC):
                        l0 = Logits[idx, i]
                        sg0 = 1.0 / (1.0 + T.exp(-(l0 * s0 + Base[i])))
                        dz0 = dPre[idx, i] * sg0 * (1.0 - sg0)
                        dLogits[idx, i] = dz0 * s0
                        acc_o[i] = acc_o[i] + dz0
                        acc_o[MIX] = acc_o[MIX] + dz0 * l0
                        l1 = Logits[idx, HC + i]
                        sg1 = 1.0 / (1.0 + T.exp(-(l1 * s1 + Base[HC + i])))
                        dz1 = 2.0 * dPost[idx, i] * sg1 * (1.0 - sg1)
                        dLogits[idx, HC + i] = dz1 * s1
                        acc_o[HC + i] = acc_o[HC + i] + dz1
                        acc_o[MIX + 1] = acc_o[MIX + 1] + dz1 * l1
                    for i in T.unroll(HC):
                        rmax = -T.infinity(acc)
                        for j in T.unroll(HC):
                            zv = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
                            p[i, j] = zv
                            rmax = T.max(rmax, zv)
                        s_acc = 0.0
                        for j in T.unroll(HC):
                            ev = T.exp(p[i, j] - rmax)
                            p[i, j] = ev
                            s_acc = s_acc + ev
                        for j in T.unroll(HC):
                            pv = p[i, j] / s_acc
                            p[i, j] = pv
                            m[i, j] = pv + eps_f
                            gm[i, j] = dComb[idx, i, j]
                    for it in T.serial(ITERS):
                        if it > 0:
                            for i in T.unroll(HC):
                                s_acc = 0.0
                                for j in T.unroll(HC):
                                    s_acc = s_acc + m[i, j]
                                den = s_acc + eps_f
                                s_dr[it - 1, i, tid] = den
                                for j in T.unroll(HC):
                                    m[i, j] = m[i, j] / den
                        for j in T.unroll(HC):
                            s_acc = 0.0
                            for i in T.unroll(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            s_dc[it, j, tid] = den
                            for i in T.unroll(HC):
                                m[i, j] = m[i, j] / den
                    for rev in T.serial(ITERS):
                        it = (ITERS - 1) - rev
                        for j in T.unroll(HC):
                            den = s_dc[it, j, tid]
                            s_acc = 0.0
                            for i in T.unroll(HC):
                                s_acc = s_acc + gm[i, j] * m[i, j]
                            for i in T.unroll(HC):
                                gm[i, j] = (gm[i, j] - s_acc) / den
                                m[i, j] = m[i, j] * den
                        if it > 0:
                            for i in T.unroll(HC):
                                den = s_dr[it - 1, i, tid]
                                s_acc = 0.0
                                for j in T.unroll(HC):
                                    s_acc = s_acc + gm[i, j] * m[i, j]
                                for j in T.unroll(HC):
                                    gm[i, j] = (gm[i, j] - s_acc) / den
                                    m[i, j] = m[i, j] * den
                    for i in T.unroll(HC):
                        s_acc = 0.0
                        for j in T.unroll(HC):
                            s_acc = s_acc + gm[i, j] * p[i, j]
                        for j in T.unroll(HC):
                            ch = 2 * HC + i * HC + j
                            dzv = p[i, j] * (gm[i, j] - s_acc)
                            dLogits[idx, ch] = dzv * s2
                            acc_o[ch] = acc_o[ch] + dzv
                            acc_o[MIX + 2] = acc_o[MIX + 2] + dzv * Logits[idx, ch]
            for k_i in T.unroll(OUT_C):
                s_red[tid] = acc_o[k_i]
                T.sync_threads()
                for sh in T.unroll(RED_STEPS):
                    if tid < (HALF_T >> sh):
                        s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> sh)]
                    T.sync_threads()
                if tid == 0:
                    PartialOut[bx, k_i] = s_red[0]
                T.sync_threads()

    return mhc_bwd


def make_mhc_bwd_reduce_prim_func(hc_mult: int, num_ctas: int = BWD_NUM_CTAS):
    """Build Stage-2 1-CTA reducer summing ``PartialOut`` into ``[dBase, dScale]``."""
    acc, OUT_C, NUM_CTAS = "float32", int(hc_mult) * (int(hc_mult) + 2) + 3, int(num_ctas)
    THREADS = 32 if OUT_C <= 32 else (64 if OUT_C <= 64 else 128)

    @T.prim_func
    def mhc_bwd_reduce(PartialOut: T.Tensor((NUM_CTAS, OUT_C), acc), dOut: T.Tensor((OUT_C,), acc)):
        with T.Kernel(1, threads=THREADS) as (_bx,):
            tid = T.get_thread_binding(0)
            acc_v = T.alloc_var(acc)
            if tid < OUT_C:
                acc_v = 0.0
                for c in T.serial(NUM_CTAS):
                    acc_v = acc_v + PartialOut[c, tid]
                dOut[tid] = acc_v

    return mhc_bwd_reduce
