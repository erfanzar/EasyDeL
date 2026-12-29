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

"""TileLang ``@T.prim_func`` forward & backward kernels for Sinkhorn-Knopp projection.

Replaces 39+ sequential un-fusible XLA reductions in both forward AND reverse-mode
backward (for ``n_iters=20`` on small ``4x4`` mHC matrices, called twice per layer)
with single-launch register-resident GPU kernels using ``tilelang_dynamic`` on
the flattened token/batch axis ``N`` so one compiled cubin serves all shapes.

Backward uses sqrt-checkpointed exact forward replay (``K = isqrt(n_iters - 1)``)
in bank-conflict-free SMEM (or thread-local storage for oversized ``(R, C, ITERS)``),
eliminating all backward ``x = y * d`` reconstruction drift across 20+ iterations
and evaluating the exact JAX/XLA division VJP ``gx = gy / d - sum(gy * x / d^2)``
for < 1e-6 FP32 parity against XLA autodiff.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import math

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_SMEM_BUDGET_BYTES = 44 * 1024


def _dtype_str(dtype) -> str:
    """Convert a supported NumPy/JAX floating dtype to its TileLang string name."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang sinkhorn_knopp: {dtype}")
    return mapping[canonical]


def _choose_bwd_ckpt_config(rows: int, cols: int, n_iters: int) -> tuple[int, bool, int, int]:
    """Select ``(threads, use_smem, seg_k, num_segs)`` keeping checkpoint tape under 44 KiB SMEM."""
    n_inner = max(0, int(n_iters) - 1)
    if n_inner == 0:
        return 128, False, 1, 0
    seg_k = max(1, math.isqrt(n_inner))
    num_segs = (n_inner + seg_k - 1) // seg_k
    r_i, c_i = int(rows), int(cols)
    per_thread_bytes = ((num_segs + 2 * seg_k) * r_i * c_i + seg_k * (r_i + c_i)) * 4
    for th in (128, 64, 32):
        if th * per_thread_bytes <= _SMEM_BUDGET_BYTES:
            return th, True, seg_k, num_segs
    return 64, False, seg_k, num_segs


def make_sinkhorn_knopp_fwd_prim_func(
    *,
    rows: int,
    cols: int,
    n_iters: int,
    eps: float,
    dtype,
    threads: int = 128,
):
    """Build single-launch register-resident Sinkhorn-Knopp forward ``@T.prim_func``.

    Grid: ``T.Kernel(T.ceildiv(N, threads), threads=threads)``.
    Each thread owns one ``[rows, cols]`` matrix in local registers (zero SMEM,
    zero barriers) and runs all ``n_iters`` alternating column/row normalizations
    matching ``_xla/sinkhorn_knopp`` verbatim.

    Buffer contract (``out_idx=None``):
        Input (0): ``X [N, R, C]``
        Output (1): ``Out [N, R, C]``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    R = int(rows)
    C = int(cols)
    ITERS = int(n_iters)
    eps_f = float(eps)
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def sinkhorn_knopp_fwd(
        X: T.Tensor((N, R, C), ts),
        Out: T.Tensor((N, R, C), ts),
    ):
        with T.Kernel(T.ceildiv(N, threads), threads=threads) as (bx,):
            tid = T.get_thread_binding(0)
            idx = bx * threads + tid
            m = T.alloc_local((R, C), accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)

            if idx < N:
                for i in T.unroll(R):
                    for j in T.unroll(C):
                        m[i, j] = T.Cast(accum, X[idx, i, j])

                # Initial column normalization (axis -2)
                for j in T.unroll(C):
                    s_acc = 0.0
                    for i in T.unroll(R):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.unroll(R):
                        m[i, j] = m[i, j] / den

                # n_iters - 1 alternating row (axis -1) then column (axis -2) normalizations
                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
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


def make_sinkhorn_knopp_bwd_prim_func(
    *,
    rows: int,
    cols: int,
    n_iters: int,
    eps: float,
    dtype,
):
    """Build single-launch zero-drift checkpointed Sinkhorn-Knopp backward ``@T.prim_func``.

    Saves ``NUM_SEGS`` exact forward checkpoints (every ``K = isqrt(ITERS - 1)``
    iterations) in bank-conflict-free SMEM (or local storage for large ``R * C``),
    replays each ``<= K``-step segment forward in reverse segment order to recover
    every exact pre-normalization matrix ``x`` with zero ``x = y * d`` drift, and
    evaluates the exact JAX/XLA division VJP ``gx = gy / d - sum(gy * x / d^2)``.

    Grid: ``T.Kernel(T.ceildiv(N, THREADS), threads=THREADS)`` with zero barriers.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``X [N, R, C]``, ``dOut [N, R, C]``
        Output (2): ``dX [N, R, C]``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    R = int(rows)
    C = int(cols)
    ITERS = int(n_iters)
    N_INNER = max(0, ITERS - 1)
    eps_f = float(eps)
    THREADS, USE_SMEM, K, NUM_SEGS = _choose_bwd_ckpt_config(R, C, ITERS)
    N = tilelang_dynamic("N", "int32")

    if N_INNER == 0:

        @T.prim_func
        def sinkhorn_knopp_bwd_one_iter(
            X: T.Tensor((N, R, C), ts),
            dOut: T.Tensor((N, R, C), ts),
            dX: T.Tensor((N, R, C), ts),
        ):
            with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
                tid = T.get_thread_binding(0)
                idx = bx * THREADS + tid
                m = T.alloc_local((R, C), accum)
                gm = T.alloc_local((R, C), accum)
                s_acc = T.alloc_var(accum)
                den = T.alloc_var(accum)
                inv_d = T.alloc_var(accum)
                inv_d2 = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)

                if idx < N:
                    for i in T.unroll(R):
                        for j in T.unroll(C):
                            m[i, j] = T.Cast(accum, X[idx, i, j])
                            gm[i, j] = T.Cast(accum, dOut[idx, i, j])

                    for j in T.unroll(C):
                        s_acc = 0.0
                        for i in T.unroll(R):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        inv_d = 1.0 / den
                        inv_d2 = inv_d * inv_d
                        dot_v = 0.0
                        for i in T.unroll(R):
                            dot_v = dot_v + (gm[i, j] * m[i, j]) * inv_d2
                        for i in T.unroll(R):
                            dX[idx, i, j] = T.Cast(ts, gm[i, j] / den - dot_v)

        return sinkhorn_knopp_bwd_one_iter

    if USE_SMEM:

        @T.prim_func
        def sinkhorn_knopp_bwd_smem(
            X: T.Tensor((N, R, C), ts),
            dOut: T.Tensor((N, R, C), ts),
            dX: T.Tensor((N, R, C), ts),
        ):
            with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
                tid = T.get_thread_binding(0)
                idx = bx * THREADS + tid

                # Thread index last -> 32 consecutive lanes hit 32 distinct SMEM banks (zero conflicts).
                s_ckpt = T.alloc_shared((NUM_SEGS, R, C, THREADS), accum)
                s_xr = T.alloc_shared((K, R, C, THREADS), accum)
                s_xc = T.alloc_shared((K, R, C, THREADS), accum)
                s_dr = T.alloc_shared((K, R, THREADS), accum)
                s_dc = T.alloc_shared((K, C, THREADS), accum)
                m = T.alloc_local((R, C), accum)
                gm = T.alloc_local((R, C), accum)
                s_acc = T.alloc_var(accum)
                den = T.alloc_var(accum)
                inv_d = T.alloc_var(accum)
                inv_d2 = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)

                if idx < N:
                    for i in T.unroll(R):
                        for j in T.unroll(C):
                            m[i, j] = T.Cast(accum, X[idx, i, j])
                            gm[i, j] = T.Cast(accum, dOut[idx, i, j])

                    # Initial column normalization (step 0).
                    for j in T.unroll(C):
                        s_acc = 0.0
                        for i in T.unroll(R):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for i in T.unroll(R):
                            m[i, j] = m[i, j] / den

                    # Forward pass saving exact segment-start checkpoints in SMEM.
                    for seg in T.serial(NUM_SEGS):
                        for i in T.unroll(R):
                            for j in T.unroll(C):
                                s_ckpt[seg, i, j, tid] = m[i, j]
                        fwd_len = T.min(K, N_INNER - seg * K)
                        for _s in T.serial(fwd_len):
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

                    # Reverse segment traversal: replay each <= K segment forward, then exact VJP backward.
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
                                inv_d = 1.0 / den
                                inv_d2 = inv_d * inv_d
                                dot_v = 0.0
                                for i in T.unroll(R):
                                    dot_v = dot_v + (gm[i, j] * s_xc[s, i, j, tid]) * inv_d2
                                for i in T.unroll(R):
                                    gm[i, j] = gm[i, j] / den - dot_v
                            for i in T.unroll(R):
                                den = s_dr[s, i, tid]
                                inv_d = 1.0 / den
                                inv_d2 = inv_d * inv_d
                                dot_v = 0.0
                                for j in T.unroll(C):
                                    dot_v = dot_v + (gm[i, j] * s_xr[s, i, j, tid]) * inv_d2
                                for j in T.unroll(C):
                                    gm[i, j] = gm[i, j] / den - dot_v

                    # Exact adjoint of initial column normalization (step 0) directly on X.
                    for j in T.unroll(C):
                        s_acc = 0.0
                        for i in T.unroll(R):
                            m[i, j] = T.Cast(accum, X[idx, i, j])
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        inv_d = 1.0 / den
                        inv_d2 = inv_d * inv_d
                        dot_v = 0.0
                        for i in T.unroll(R):
                            dot_v = dot_v + (gm[i, j] * m[i, j]) * inv_d2
                        for i in T.unroll(R):
                            dX[idx, i, j] = T.Cast(ts, gm[i, j] / den - dot_v)

        return sinkhorn_knopp_bwd_smem

    @T.prim_func
    def sinkhorn_knopp_bwd_local(
        X: T.Tensor((N, R, C), ts),
        dOut: T.Tensor((N, R, C), ts),
        dX: T.Tensor((N, R, C), ts),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            idx = bx * THREADS + tid

            l_ckpt = T.alloc_local((NUM_SEGS, R, C), accum)
            l_xr = T.alloc_local((K, R, C), accum)
            l_xc = T.alloc_local((K, R, C), accum)
            l_dr = T.alloc_local((K, R), accum)
            l_dc = T.alloc_local((K, C), accum)
            m = T.alloc_local((R, C), accum)
            gm = T.alloc_local((R, C), accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)
            inv_d = T.alloc_var(accum)
            inv_d2 = T.alloc_var(accum)
            dot_v = T.alloc_var(accum)

            if idx < N:
                for i in T.unroll(R):
                    for j in T.unroll(C):
                        m[i, j] = T.Cast(accum, X[idx, i, j])
                        gm[i, j] = T.Cast(accum, dOut[idx, i, j])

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
                            l_ckpt[seg, i, j] = m[i, j]
                    fwd_len = T.min(K, N_INNER - seg * K)
                    for _s in T.serial(fwd_len):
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
                            m[i, j] = l_ckpt[seg, i, j]
                    for s in T.serial(bwd_len):
                        for i in T.unroll(R):
                            s_acc = 0.0
                            for j in T.unroll(C):
                                l_xr[s, i, j] = m[i, j]
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            l_dr[s, i] = den
                            for j in T.unroll(C):
                                m[i, j] = m[i, j] / den
                        for j in T.unroll(C):
                            s_acc = 0.0
                            for i in T.unroll(R):
                                l_xc[s, i, j] = m[i, j]
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            l_dc[s, j] = den
                            for i in T.unroll(R):
                                m[i, j] = m[i, j] / den

                    for s_rev in T.serial(bwd_len):
                        s = (bwd_len - 1) - s_rev
                        for j in T.unroll(C):
                            den = l_dc[s, j]
                            inv_d = 1.0 / den
                            inv_d2 = inv_d * inv_d
                            dot_v = 0.0
                            for i in T.unroll(R):
                                dot_v = dot_v + (gm[i, j] * l_xc[s, i, j]) * inv_d2
                            for i in T.unroll(R):
                                gm[i, j] = gm[i, j] / den - dot_v
                        for i in T.unroll(R):
                            den = l_dr[s, i]
                            inv_d = 1.0 / den
                            inv_d2 = inv_d * inv_d
                            dot_v = 0.0
                            for j in T.unroll(C):
                                dot_v = dot_v + (gm[i, j] * l_xr[s, i, j]) * inv_d2
                            for j in T.unroll(C):
                                gm[i, j] = gm[i, j] / den - dot_v

                for j in T.unroll(C):
                    s_acc = 0.0
                    for i in T.unroll(R):
                        m[i, j] = T.Cast(accum, X[idx, i, j])
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    inv_d = 1.0 / den
                    inv_d2 = inv_d * inv_d
                    dot_v = 0.0
                    for i in T.unroll(R):
                        dot_v = dot_v + (gm[i, j] * m[i, j]) * inv_d2
                    for i in T.unroll(R):
                        dX[idx, i, j] = T.Cast(ts, gm[i, j] / den - dot_v)

    return sinkhorn_knopp_bwd_local


__all__ = ("make_sinkhorn_knopp_bwd_prim_func", "make_sinkhorn_knopp_fwd_prim_func")
