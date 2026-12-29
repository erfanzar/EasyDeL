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

"""Blackwell SM100/SM103 128-bit TileLang fwd & bwd ``@T.prim_func`` factories for ``mhc_collapse`` & ``mhc_expand``.

Forward kernels:
1. :func:`make_mhc_expand_prim_func`:
   Single-launch 128-bit ``LDG.E.128`` / ``STG.E.128`` residual write
   ``post * out + comb^T @ streams`` matching the XLA quantization boundary.
2. :func:`make_mhc_collapse_project_single_read_prim_func` (``N >= 64, HC <= 4``)
   and :func:`make_mhc_collapse_project_prim_func` (decode / ``HC > 4``):
   Single-read 128-bit fused projection + sum-of-squares emitting ``Stats [N, MIX + 1]``
   in exact FP32 (eliminates 25x redundant re-reads of ``X`` during training/prefill).
3. :func:`make_mhc_collapse_gates_fwd_prim_func` + :func:`make_mhc_collapse_apply_fwd_prim_func`:
   Splits 1-thread-per-token RMS + gates + Sinkhorn-Knopp (killing the 256x redundant
   Sinkhorn recompute across width CTAs/threads) from pure 128-bit stream collapse.

Backward kernels (100% native TileLang — zero XLA ``jax.vjp`` unrolled Sinkhorn):
4. :func:`make_mhc_expand_bwd_prim_func`:
   Single-launch 128-bit backward emitting ``(dX, dOut, dPost, dComb)`` in one sweep
   over ``(X, Out, G)`` with bank-conflict-free CTA gate reduction.
5. :func:`make_mhc_collapse_bwd_dpre_prim_func`:
   Single-launch 128-bit dot ``dPre[t, h] = <dCol[t], X[t, h]>``.
6. :func:`make_mhc_collapse_bwd_gates_prim_func` + :func:`make_mhc_collapse_bwd_reduce_prim_func`:
   Exact reverse-mode through RMS + scale/base + sigmoids + softmax + all ``n_iters``
   Sinkhorn steps in bank-conflict-free SMEM/registers, emitting ``dStats [N, MIX + 1]``,
   ``dBase [MIX]``, and ``dScale [3]`` deterministically with zero atomics.
7. :func:`make_mhc_collapse_bwd_dx_prim_func`:
   Single-launch 128-bit fused ``dX = Pre * dCol + dStats @ Fn + 2 * dsumsq * X``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``,
    zero ``T.reduce_sum(..., clear=False)``, zero ``float16`` ``T.if_then_else``,
    and zero runtime ``if`` wrapping ``T.sync_threads()`` / ``T.copy`` / ``T.Parallel``.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

BWD_GATES_NUM_CTAS = 296
_SMEM_BUDGET_BYTES = 44 * 1024
_LOG2E_F = 1.4426950408889634


def _dtype_str(dtype) -> str:
    """Convert a supported JAX/NumPy floating dtype to its TileLang string."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang mhc_fused: {dtype}")
    return mapping[canonical]


def _vec_width(length: int, *dtypes) -> int:
    """Choose a 128-bit-aligned inner vector width with at least one full warp."""
    n = int(length)
    max_itemsize = max(int(jnp.dtype(dt).itemsize) for dt in dtypes)
    if max_itemsize == 2 and (n % 8 == 0) and n >= 256:
        return 8
    if (n % 4 == 0) and n >= 128:
        return 4
    if (n % 2 == 0) and n >= 64:
        return 2
    return 1


def _vec_width_any(length: int, *dtypes) -> int:
    """Choose a 128-bit-aligned inner vector width for predicated ``v_idx < WV`` loops."""
    n = int(length)
    max_itemsize = max(int(jnp.dtype(dt).itemsize) for dt in dtypes)
    if max_itemsize == 2 and (n % 8 == 0) and n >= 64:
        return 8
    if (n % 4 == 0) and n >= 32:
        return 4
    return 1


def _choose_reduce_threads(kv: int) -> int:
    """Choose a power-of-two CTA width ``BV`` for streaming dot/sumsq reductions."""
    if kv >= 512:
        return 256
    if kv >= 128:
        return 128
    if kv >= 64:
        return 64
    return 32


def _log2_pow2(n: int) -> int:
    steps = 0
    v = int(n)
    while v > 1:
        v >>= 1
        steps += 1
    return steps


def _stream_vec_layout(width: int, hc: int, dtype) -> tuple[int, int, int]:
    """Return ``(vec, wv, bv)`` for an exact-divisible 128-bit stream kernel, or ``(1, width, 0)``."""
    hc_i = int(hc)
    w_i = int(width)
    if not (1 <= hc_i <= 4):
        return 1, w_i, 0
    vec = _vec_width(w_i, dtype)
    if vec < 2:
        return 1, w_i, 0
    wv = w_i // vec
    for bv in (64, 32):
        if wv >= bv and (wv % bv) == 0:
            return vec, wv, bv
    return 1, w_i, 0


def _pred_vec_layout(width: int, *dtypes, max_bv: int = 128) -> tuple[int, int, int]:
    """Return ``(vec, wv, bv)`` for predicated 128-bit ``T.vectorized`` kernels, or ``(1, width, 0)``."""
    w_i = int(width)
    vec = _vec_width_any(w_i, *dtypes)
    if vec < 2:
        return 1, w_i, 0
    wv = w_i // vec
    if wv >= max_bv:
        bv = max_bv
    elif wv >= 64:
        bv = 64
    else:
        bv = 32
    return vec, wv, bv


def _reduce_vec_layout(length: int, *dtypes) -> tuple[int, int, int]:
    """Return ``(vec, kv, bv)`` for an exact-divisible 128-bit reduction kernel, or ``(1, length, 0)``."""
    k_i = int(length)
    vec = _vec_width(k_i, *dtypes)
    if vec < 2:
        return 1, k_i, 0
    kv = k_i // vec
    for bv in (256, 128, 64, 32):
        if kv >= bv and (kv % bv) == 0:
            return vec, kv, bv
    return 1, k_i, 0


def _choose_bwd_gates_smem_config(hc: int, n_iters: int) -> tuple[int, bool]:
    """Select ``(threads, use_smem)`` keeping Sinkhorn tape + reduction buffer under 44 KiB SMEM."""
    hc_i = int(hc)
    dr_iters = max(1, int(n_iters) - 1)
    per_thread_bytes = (int(n_iters) * hc_i + dr_iters * hc_i + 1) * 4
    for th in (128, 64, 32):
        if th * per_thread_bytes <= _SMEM_BUDGET_BYTES:
            return th, True
    return 64, False


def make_mhc_expand_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build single-launch 128-bit ``mhc_expand`` forward ``@T.prim_func``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    IS_F32 = ts == accum
    HC = int(hc)
    W = int(width)
    VEC, WV, BV = _stream_vec_layout(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_expand_vec(
            X: T.Tensor((N, HC, WV, VEC), ts),
            Out: T.Tensor((N, WV, VEC), ts),
            Post: T.Tensor((N, HC), accum),
            Comb: T.Tensor((N, HC, HC), accum),
            NewX: T.Tensor((N, HC, WV, VEC), ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                v0 = bx * BV
                o_f = T.alloc_fragment((BV, VEC), ts)
                x0_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 2:
                    x1_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 3:
                    x2_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 4:
                    x3_f = T.alloc_fragment((BV, VEC), ts)
                out_f = T.alloc_fragment((BV, VEC), ts)

                p_q = T.alloc_var(accum)
                c0_q = T.alloc_var(accum)
                c1_q = T.alloc_var(accum)
                c2_q = T.alloc_var(accum)
                c3_q = T.alloc_var(accum)

                T.copy(Out[t, v0 : v0 + BV, :], o_f)
                T.copy(X[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(X[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(X[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(X[t, 3, v0 : v0 + BV, :], x3_f)

                for target_i in T.serial(HC):
                    if IS_F32:
                        p_q = Post[t, target_i]
                        c0_q = Comb[t, 0, target_i]
                        if HC >= 2:
                            c1_q = Comb[t, 1, target_i]
                        if HC >= 3:
                            c2_q = Comb[t, 2, target_i]
                        if HC >= 4:
                            c3_q = Comb[t, 3, target_i]
                    else:
                        p_q = T.Cast(accum, T.Cast(ts, Post[t, target_i]))
                        c0_q = T.Cast(accum, T.Cast(ts, Comb[t, 0, target_i]))
                        if HC >= 2:
                            c1_q = T.Cast(accum, T.Cast(ts, Comb[t, 1, target_i]))
                        if HC >= 3:
                            c2_q = T.Cast(accum, T.Cast(ts, Comb[t, 2, target_i]))
                        if HC >= 4:
                            c3_q = T.Cast(accum, T.Cast(ts, Comb[t, 3, target_i]))

                    if HC == 1:
                        for r, e in T.Parallel(BV, VEC):
                            mix_v = c0_q * T.Cast(accum, x0_f[r, e])
                            out_v = p_q * T.Cast(accum, o_f[r, e])
                            if IS_F32:
                                out_f[r, e] = out_v + mix_v
                            else:
                                out_f[r, e] = T.Cast(
                                    ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, mix_v))
                                )
                    elif HC == 2:
                        for r, e in T.Parallel(BV, VEC):
                            mix_v = c0_q * T.Cast(accum, x0_f[r, e]) + c1_q * T.Cast(accum, x1_f[r, e])
                            out_v = p_q * T.Cast(accum, o_f[r, e])
                            if IS_F32:
                                out_f[r, e] = out_v + mix_v
                            else:
                                out_f[r, e] = T.Cast(
                                    ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, mix_v))
                                )
                    elif HC == 3:
                        for r, e in T.Parallel(BV, VEC):
                            mix_v = (
                                c0_q * T.Cast(accum, x0_f[r, e])
                                + c1_q * T.Cast(accum, x1_f[r, e])
                                + c2_q * T.Cast(accum, x2_f[r, e])
                            )
                            out_v = p_q * T.Cast(accum, o_f[r, e])
                            if IS_F32:
                                out_f[r, e] = out_v + mix_v
                            else:
                                out_f[r, e] = T.Cast(
                                    ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, mix_v))
                                )
                    else:
                        for r, e in T.Parallel(BV, VEC):
                            mix_v = (
                                c0_q * T.Cast(accum, x0_f[r, e])
                                + c1_q * T.Cast(accum, x1_f[r, e])
                                + c2_q * T.Cast(accum, x2_f[r, e])
                                + c3_q * T.Cast(accum, x3_f[r, e])
                            )
                            out_v = p_q * T.Cast(accum, o_f[r, e])
                            if IS_F32:
                                out_f[r, e] = out_v + mix_v
                            else:
                                out_f[r, e] = T.Cast(
                                    ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, mix_v))
                                )

                    T.copy(out_f, NewX[t, target_i, v0 : v0 + BV, :])

        return mhc_expand_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_expand_gen(
        X: T.Tensor((N, HC, W), ts),
        Out: T.Tensor((N, W), ts),
        Post: T.Tensor((N, HC), accum),
        Comb: T.Tensor((N, HC, HC), accum),
        NewX: T.Tensor((N, HC, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            x_loc = T.alloc_local((HC,), accum)
            o_val = T.alloc_var(accum)
            p_q = T.alloc_var(accum)
            c_q = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            out_v = T.alloc_var(accum)

            if col < W:
                o_val = T.Cast(accum, Out[t, col])
                for j in T.unroll(HC):
                    x_loc[j] = T.Cast(accum, X[t, j, col])
                for target_i in T.unroll(HC):
                    if IS_F32:
                        p_q = Post[t, target_i]
                    else:
                        p_q = T.Cast(accum, T.Cast(ts, Post[t, target_i]))
                    acc_v = 0.0
                    for j in T.unroll(HC):
                        if IS_F32:
                            c_q = Comb[t, j, target_i]
                        else:
                            c_q = T.Cast(accum, T.Cast(ts, Comb[t, j, target_i]))
                        acc_v = acc_v + c_q * x_loc[j]
                    out_v = p_q * o_val
                    if IS_F32:
                        NewX[t, target_i, col] = out_v + acc_v
                    else:
                        NewX[t, target_i, col] = T.Cast(
                            ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, acc_v))
                        )

    return mhc_expand_gen


def make_mhc_expand_bwd_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build single-launch 128-bit ``mhc_expand`` backward ``@T.prim_func``.

    Emits ``(dX, dOut, dPost, dComb)`` in one sweep over ``(X, Out, G)``:
    - ``dOut[t, d] = sum_i post_q[t, i] * G[t, i, d]``
    - ``dX[t, j, d] = sum_i comb_q[t, j, i] * G[t, i, d]``
    - ``dPost[t, i] = sum_d G[t, i, d] * Out[t, d]`` (fp32)
    - ``dComb[t, j, i] = sum_d X[t, j, d] * G[t, i, d]`` (fp32)

    Grid: ``(N,)``, ``threads = BV`` (1 CTA per token; reduces all ``HC + HC^2``
    gate dot products in bank-conflict-free ``s_red[HC + HC^2, BV]`` with zero
    atomics and zero Stage-2 kernel).
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    IS_F32 = ts == accum
    HC = int(hc)
    W = int(width)
    NUM_GATES = HC + HC * HC
    VEC, WV, BV = _pred_vec_layout(W, dtype, max_bv=128)
    USE_VEC = (BV > 0) and (1 <= HC <= 4)
    N = tilelang_dynamic("N", "int32")

    if USE_VEC:
        NUM_TILES = (WV + BV - 1) // BV
        RED_STEPS = _log2_pow2(BV)
        HALF_BV = BV // 2

        @T.prim_func
        def mhc_expand_bwd_vec(
            X: T.Tensor((N, HC, WV, VEC), ts),
            Out: T.Tensor((N, WV, VEC), ts),
            Post: T.Tensor((N, HC), accum),
            Comb: T.Tensor((N, HC, HC), accum),
            G: T.Tensor((N, HC, WV, VEC), ts),
            dX: T.Tensor((N, HC, WV, VEC), ts),
            dOut: T.Tensor((N, WV, VEC), ts),
            dPost: T.Tensor((N, HC), accum),
            dComb: T.Tensor((N, HC, HC), accum),
        ):
            with T.Kernel(N, threads=BV) as (t,):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((NUM_GATES, BV), accum)

                p_q = T.alloc_local((HC,), accum)
                c_q = T.alloc_local((HC, HC), accum)
                acc_post = T.alloc_local((HC,), accum)
                acc_comb = T.alloc_local((HC, HC), accum)

                o_loc = T.alloc_local((VEC,), ts)
                x_loc = T.alloc_local((VEC,), ts)
                out_loc = T.alloc_local((VEC,), ts)
                g0_loc = T.alloc_local((VEC,), ts)
                if HC >= 2:
                    g1_loc = T.alloc_local((VEC,), ts)
                if HC >= 3:
                    g2_loc = T.alloc_local((VEC,), ts)
                if HC >= 4:
                    g3_loc = T.alloc_local((VEC,), ts)

                gv0 = T.alloc_var(accum)
                gv1 = T.alloc_var(accum)
                gv2 = T.alloc_var(accum)
                gv3 = T.alloc_var(accum)
                ov = T.alloc_var(accum)
                xv = T.alloc_var(accum)
                sum_v = T.alloc_var(accum)

                for i in T.unroll(HC):
                    if IS_F32:
                        p_q[i] = Post[t, i]
                    else:
                        p_q[i] = T.Cast(accum, T.Cast(ts, Post[t, i]))
                    acc_post[i] = 0.0
                    for j in T.unroll(HC):
                        if IS_F32:
                            c_q[j, i] = Comb[t, j, i]
                        else:
                            c_q[j, i] = T.Cast(accum, T.Cast(ts, Comb[t, j, i]))
                        acc_comb[j, i] = 0.0

                for ht in T.serial(NUM_TILES):
                    v_idx = ht * BV + tid
                    if v_idx < WV:
                        for e in T.vectorized(VEC):
                            o_loc[e] = Out[t, v_idx, e]
                        for e in T.vectorized(VEC):
                            g0_loc[e] = G[t, 0, v_idx, e]
                        if HC >= 2:
                            for e in T.vectorized(VEC):
                                g1_loc[e] = G[t, 1, v_idx, e]
                        if HC >= 3:
                            for e in T.vectorized(VEC):
                                g2_loc[e] = G[t, 2, v_idx, e]
                        if HC >= 4:
                            for e in T.vectorized(VEC):
                                g3_loc[e] = G[t, 3, v_idx, e]

                        # dOut + dPost accumulation.
                        for e in T.unroll(VEC):
                            ov = T.Cast(accum, o_loc[e])
                            gv0 = T.Cast(accum, g0_loc[e])
                            sum_v = p_q[0] * gv0
                            acc_post[0] = acc_post[0] + gv0 * ov
                            if HC >= 2:
                                gv1 = T.Cast(accum, g1_loc[e])
                                sum_v = sum_v + p_q[1] * gv1
                                acc_post[1] = acc_post[1] + gv1 * ov
                            if HC >= 3:
                                gv2 = T.Cast(accum, g2_loc[e])
                                sum_v = sum_v + p_q[2] * gv2
                                acc_post[2] = acc_post[2] + gv2 * ov
                            if HC >= 4:
                                gv3 = T.Cast(accum, g3_loc[e])
                                sum_v = sum_v + p_q[3] * gv3
                                acc_post[3] = acc_post[3] + gv3 * ov
                            out_loc[e] = T.Cast(ts, sum_v)
                        for e in T.vectorized(VEC):
                            dOut[t, v_idx, e] = out_loc[e]

                        # Stream-by-stream dX + dComb accumulation (reuses single x_loc buffer).
                        for j in T.unroll(HC):
                            for e in T.vectorized(VEC):
                                x_loc[e] = X[t, j, v_idx, e]
                            for e in T.unroll(VEC):
                                xv = T.Cast(accum, x_loc[e])
                                gv0 = T.Cast(accum, g0_loc[e])
                                sum_v = c_q[j, 0] * gv0
                                acc_comb[j, 0] = acc_comb[j, 0] + xv * gv0
                                if HC >= 2:
                                    gv1 = T.Cast(accum, g1_loc[e])
                                    sum_v = sum_v + c_q[j, 1] * gv1
                                    acc_comb[j, 1] = acc_comb[j, 1] + xv * gv1
                                if HC >= 3:
                                    gv2 = T.Cast(accum, g2_loc[e])
                                    sum_v = sum_v + c_q[j, 2] * gv2
                                    acc_comb[j, 2] = acc_comb[j, 2] + xv * gv2
                                if HC >= 4:
                                    gv3 = T.Cast(accum, g3_loc[e])
                                    sum_v = sum_v + c_q[j, 3] * gv3
                                    acc_comb[j, 3] = acc_comb[j, 3] + xv * gv3
                                out_loc[e] = T.Cast(ts, sum_v)
                            for e in T.vectorized(VEC):
                                dX[t, j, v_idx, e] = out_loc[e]

                # Bank-conflict-free CTA reduction of all HC + HC^2 gate cotangents.
                for i in T.unroll(HC):
                    s_red[i, tid] = acc_post[i]
                for j in T.unroll(HC):
                    for i in T.unroll(HC):
                        s_red[HC + j * HC + i, tid] = acc_comb[j, i]
                T.sync_threads()

                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_BV >> shift):
                        for c in T.unroll(NUM_GATES):
                            s_red[c, tid] = s_red[c, tid] + s_red[c, tid + (HALF_BV >> shift)]
                    T.sync_threads()

                if tid < HC:
                    dPost[t, tid] = s_red[tid, 0]
                if tid < HC * HC:
                    dComb[t, tid // HC, tid % HC] = s_red[HC + tid, 0]

        return mhc_expand_bwd_vec

    BV = 128 if W >= 128 else (64 if W >= 64 else 32)
    NUM_TILES = (W + BV - 1) // BV
    RED_STEPS = _log2_pow2(BV)
    HALF_BV = BV // 2
    COMB_STEPS = (HC * HC + BV - 1) // BV

    @T.prim_func
    def mhc_expand_bwd_gen(
        X: T.Tensor((N, HC, W), ts),
        Out: T.Tensor((N, W), ts),
        Post: T.Tensor((N, HC), accum),
        Comb: T.Tensor((N, HC, HC), accum),
        G: T.Tensor((N, HC, W), ts),
        dX: T.Tensor((N, HC, W), ts),
        dOut: T.Tensor((N, W), ts),
        dPost: T.Tensor((N, HC), accum),
        dComb: T.Tensor((N, HC, HC), accum),
    ):
        with T.Kernel(N, threads=BV) as (t,):
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((NUM_GATES, BV), accum)

            p_q = T.alloc_local((HC,), accum)
            c_q = T.alloc_local((HC, HC), accum)
            g_loc = T.alloc_local((HC,), accum)
            acc_post = T.alloc_local((HC,), accum)
            acc_comb = T.alloc_local((HC, HC), accum)
            ov = T.alloc_var(accum)
            xv = T.alloc_var(accum)
            sum_v = T.alloc_var(accum)

            for i in T.unroll(HC):
                if IS_F32:
                    p_q[i] = Post[t, i]
                else:
                    p_q[i] = T.Cast(accum, T.Cast(ts, Post[t, i]))
                acc_post[i] = 0.0
                for j in T.unroll(HC):
                    if IS_F32:
                        c_q[j, i] = Comb[t, j, i]
                    else:
                        c_q[j, i] = T.Cast(accum, T.Cast(ts, Comb[t, j, i]))
                    acc_comb[j, i] = 0.0

            for ht in T.serial(NUM_TILES):
                col = ht * BV + tid
                if col < W:
                    ov = T.Cast(accum, Out[t, col])
                    sum_v = 0.0
                    for i in T.unroll(HC):
                        g_loc[i] = T.Cast(accum, G[t, i, col])
                        sum_v = sum_v + p_q[i] * g_loc[i]
                        acc_post[i] = acc_post[i] + g_loc[i] * ov
                    dOut[t, col] = T.Cast(ts, sum_v)

                    for j in T.unroll(HC):
                        xv = T.Cast(accum, X[t, j, col])
                        sum_v = 0.0
                        for i in T.unroll(HC):
                            sum_v = sum_v + c_q[j, i] * g_loc[i]
                            acc_comb[j, i] = acc_comb[j, i] + xv * g_loc[i]
                        dX[t, j, col] = T.Cast(ts, sum_v)

            for i in T.unroll(HC):
                s_red[i, tid] = acc_post[i]
            for j in T.unroll(HC):
                for i in T.unroll(HC):
                    s_red[HC + j * HC + i, tid] = acc_comb[j, i]
            T.sync_threads()

            for shift in T.unroll(RED_STEPS):
                if tid < (HALF_BV >> shift):
                    for c in T.unroll(NUM_GATES):
                        s_red[c, tid] = s_red[c, tid] + s_red[c, tid + (HALF_BV >> shift)]
                T.sync_threads()

            if tid < HC:
                dPost[t, tid] = s_red[tid, 0]
            for cs in T.unroll(COMB_STEPS):
                ci = cs * BV + tid
                if ci < HC * HC:
                    dComb[t, ci // HC, ci % HC] = s_red[HC + ci, 0]

    return mhc_expand_bwd_gen


def make_mhc_collapse_project_prim_func(
    *,
    hc: int,
    width: int,
    x_dtype,
    fn_dtype,
):
    """Build Stage-1 ``mhc_collapse`` high-CTA projection + sumsq ``@T.prim_func`` (decode / ``HC > 4``)."""
    x_ts = _dtype_str(x_dtype)
    fn_ts = _dtype_str(fn_dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    K = HC * int(width)
    VEC, KV, BV = _reduce_vec_layout(K, x_dtype, fn_dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        NUM_TILES = KV // BV

        @T.prim_func
        def mhc_collapse_project_vec(
            X: T.Tensor((N, KV, VEC), x_ts),
            Fn: T.Tensor((MIX, KV, VEC), fn_ts),
            Stats: T.Tensor((N, MIX + 1), accum),
        ):
            with T.Kernel(N, MIX + 1, threads=BV) as (t, m):
                tid = T.get_thread_binding(0)
                safe_m = T.min(m, MIX - 1)

                x_f = T.alloc_fragment((BV, VEC), x_ts)
                w_f = T.alloc_fragment((BV, VEC), fn_ts)
                acc_f = T.alloc_fragment((BV, VEC), accum)
                row_red_f = T.alloc_fragment((BV,), accum)
                cta_sum_f = T.alloc_fragment((1,), accum)

                T.fill(acc_f, 0.0)
                for ht in T.serial(NUM_TILES):
                    v0 = ht * BV
                    T.copy(X[t, v0 : v0 + BV, :], x_f)
                    T.copy(Fn[safe_m, v0 : v0 + BV, :], w_f)
                    for r, e in T.Parallel(BV, VEC):
                        xv = T.Cast(accum, x_f[r, e])
                        wv = T.if_then_else(m < MIX, T.Cast(accum, w_f[r, e]), xv)
                        acc_f[r, e] = acc_f[r, e] + xv * wv

                T.reduce_sum(acc_f, row_red_f, dim=1, clear=True)
                T.reduce_sum(row_red_f, cta_sum_f, dim=0, clear=True)
                if tid == 0:
                    Stats[t, m] = cta_sum_f[0]

        return mhc_collapse_project_vec

    BV = _choose_reduce_threads(K)
    NUM_TILES = (K + BV - 1) // BV

    @T.prim_func
    def mhc_collapse_project_gen(
        X: T.Tensor((N, K), x_ts),
        Fn: T.Tensor((MIX, K), fn_ts),
        Stats: T.Tensor((N, MIX + 1), accum),
    ):
        with T.Kernel(N, MIX + 1, threads=BV) as (t, m):
            tid = T.get_thread_binding(0)
            safe_m = T.min(m, MIX - 1)
            acc_f = T.alloc_fragment((BV,), accum)
            cta_sum_f = T.alloc_fragment((1,), accum)

            T.fill(acc_f, 0.0)
            for ht in T.serial(NUM_TILES):
                c0 = ht * BV
                for r in T.Parallel(BV):
                    col = c0 + r
                    safe_c = T.min(col, K - 1)
                    xv = T.if_then_else(col < K, T.Cast(accum, X[t, safe_c]), 0.0)
                    wv = T.if_then_else(
                        m < MIX,
                        T.if_then_else(col < K, T.Cast(accum, Fn[safe_m, safe_c]), 0.0),
                        xv,
                    )
                    acc_f[r] = acc_f[r] + xv * wv

            T.reduce_sum(acc_f, cta_sum_f, dim=0, clear=True)
            if tid == 0:
                Stats[t, m] = cta_sum_f[0]

    return mhc_collapse_project_gen


def make_mhc_collapse_project_single_read_prim_func(
    *,
    hc: int,
    width: int,
    x_dtype,
    fn_dtype,
):
    """Build single-read Stage-1 ``mhc_collapse`` projection + sumsq ``@T.prim_func`` (``N >= 64, HC <= 4``).

    Reads ``X[t, :]`` exactly ONCE per token via 128-bit ``T.vectorized`` loads
    while streaming the tiny L2-hot weight matrix ``Fn[0..MIX-1, :]``, cutting
    L2/HBM read traffic by ``MIX + 1 = 25x`` vs the ``(N, MIX + 1)`` grid.
    """
    x_ts = _dtype_str(x_dtype)
    fn_ts = _dtype_str(fn_dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    STAT_COLS = MIX + 1
    K = HC * int(width)
    VEC, KV, BV = _pred_vec_layout(K, x_dtype, fn_dtype, max_bv=128)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        NUM_TILES = (KV + BV - 1) // BV
        RED_STEPS = _log2_pow2(BV)
        HALF_BV = BV // 2

        @T.prim_func
        def mhc_collapse_project_single_read_vec(
            X: T.Tensor((N, KV, VEC), x_ts),
            Fn: T.Tensor((MIX, KV, VEC), fn_ts),
            Stats: T.Tensor((N, STAT_COLS), accum),
        ):
            with T.Kernel(N, threads=BV) as (t,):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((STAT_COLS, BV), accum)
                acc = T.alloc_local((STAT_COLS,), accum)
                x_loc = T.alloc_local((VEC,), x_ts)
                w_loc = T.alloc_local((VEC,), fn_ts)
                xv = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)

                for c in T.unroll(STAT_COLS):
                    acc[c] = 0.0

                for ht in T.serial(NUM_TILES):
                    v_idx = ht * BV + tid
                    if v_idx < KV:
                        for e in T.vectorized(VEC):
                            x_loc[e] = X[t, v_idx, e]
                        dot_v = 0.0
                        for e in T.unroll(VEC):
                            xv = T.Cast(accum, x_loc[e])
                            dot_v = dot_v + xv * xv
                        acc[MIX] = acc[MIX] + dot_v
                        for m in T.unroll(MIX):
                            for e in T.vectorized(VEC):
                                w_loc[e] = Fn[m, v_idx, e]
                            dot_v = 0.0
                            for e in T.unroll(VEC):
                                dot_v = dot_v + T.Cast(accum, x_loc[e]) * T.Cast(accum, w_loc[e])
                            acc[m] = acc[m] + dot_v

                for c in T.unroll(STAT_COLS):
                    s_red[c, tid] = acc[c]
                T.sync_threads()

                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_BV >> shift):
                        for c in T.unroll(STAT_COLS):
                            s_red[c, tid] = s_red[c, tid] + s_red[c, tid + (HALF_BV >> shift)]
                    T.sync_threads()

                if tid < STAT_COLS:
                    Stats[t, tid] = s_red[tid, 0]

        return mhc_collapse_project_single_read_vec

    return make_mhc_collapse_project_prim_func(hc=HC, width=width, x_dtype=x_dtype, fn_dtype=fn_dtype)


def make_mhc_collapse_gates_fwd_prim_func(
    *,
    hc: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    use_fast_exp: bool = False,
    threads: int = 128,
):
    """Build Stage-2a 1-thread-per-token RMS + gates + Sinkhorn ``@T.prim_func``.

    Computes ``(Pre, Post, Comb)`` ONCE per token in registers (zero SMEM, zero
    barriers), eliminating the 256x redundant Sinkhorn recompute across width CTAs.
    """
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    ITERS = int(sinkhorn_iters)
    eps_f = float(eps)
    rms_eps_f = float(rms_eps)
    denom_f = float(HC * int(hidden_size))
    USE_FAST_EXP = bool(use_fast_exp)
    LOG2E_F = float(_LOG2E_F)
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_collapse_gates_fwd(
        Stats: T.Tensor((N, MIX + 1), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        Pre: T.Tensor((N, HC), accum),
        Post: T.Tensor((N, HC), accum),
        Comb: T.Tensor((N, HC, HC), accum),
    ):
        with T.Kernel(T.ceildiv(N, threads), threads=threads) as (bx,):
            tid = T.get_thread_binding(0)
            idx = bx * threads + tid

            m = T.alloc_local((HC, HC), accum)
            inv_rms = T.alloc_var(accum)
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            s2 = T.alloc_var(accum)
            z_val = T.alloc_var(accum)
            ez = T.alloc_var(accum)
            sig = T.alloc_var(accum)
            rmax = T.alloc_var(accum)
            rsum = T.alloc_var(accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)

            if idx < N:
                inv_rms = 1.0 / T.sqrt(Stats[idx, MIX] / denom_f + rms_eps_f)
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.unroll(HC):
                    z_val = (Stats[idx, i] * inv_rms) * s0 + Base[i]
                    if USE_FAST_EXP:
                        ez = T.exp2(-T.abs(z_val) * LOG2E_F)
                    else:
                        ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Pre[idx, i] = sig + eps_f

                for i in T.unroll(HC):
                    z_val = (Stats[idx, HC + i] * inv_rms) * s1 + Base[HC + i]
                    if USE_FAST_EXP:
                        ez = T.exp2(-T.abs(z_val) * LOG2E_F)
                    else:
                        ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Post[idx, i] = 2.0 * sig

                for i in T.unroll(HC):
                    rmax = -T.infinity(accum)
                    for j in T.unroll(HC):
                        z_val = (Stats[idx, 2 * HC + i * HC + j] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.unroll(HC):
                        if USE_FAST_EXP:
                            z_val = T.exp2((m[i, j] - rmax) * LOG2E_F)
                        else:
                            z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.unroll(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                for j in T.unroll(HC):
                    s_acc = 0.0
                    for i in T.unroll(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.unroll(HC):
                        m[i, j] = m[i, j] / den

                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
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

    return mhc_collapse_gates_fwd


def make_mhc_collapse_apply_fwd_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build Stage-2b pure 128-bit stream collapse ``Collapsed = sum_h Pre[t, h] * X[t, h, :]``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    W = int(width)
    VEC, WV, BV = _stream_vec_layout(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_collapse_apply_vec(
            Pre: T.Tensor((N, HC), accum),
            X: T.Tensor((N, HC, WV, VEC), ts),
            Collapsed: T.Tensor((N, WV, VEC), ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                v0 = bx * BV
                pre0 = T.alloc_var(accum)
                pre1 = T.alloc_var(accum)
                pre2 = T.alloc_var(accum)
                pre3 = T.alloc_var(accum)

                x0_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 2:
                    x1_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 3:
                    x2_f = T.alloc_fragment((BV, VEC), ts)
                if HC >= 4:
                    x3_f = T.alloc_fragment((BV, VEC), ts)
                out_f = T.alloc_fragment((BV, VEC), ts)

                pre0 = Pre[t, 0]
                if HC >= 2:
                    pre1 = Pre[t, 1]
                if HC >= 3:
                    pre2 = Pre[t, 2]
                if HC >= 4:
                    pre3 = Pre[t, 3]

                T.copy(X[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(X[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(X[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(X[t, 3, v0 : v0 + BV, :], x3_f)

                if HC == 1:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(ts, pre0 * T.Cast(accum, x0_f[r, e]))
                elif HC == 2:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(ts, pre0 * T.Cast(accum, x0_f[r, e]) + pre1 * T.Cast(accum, x1_f[r, e]))
                elif HC == 3:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(
                            ts,
                            pre0 * T.Cast(accum, x0_f[r, e])
                            + pre1 * T.Cast(accum, x1_f[r, e])
                            + pre2 * T.Cast(accum, x2_f[r, e]),
                        )
                else:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(
                            ts,
                            pre0 * T.Cast(accum, x0_f[r, e])
                            + pre1 * T.Cast(accum, x1_f[r, e])
                            + pre2 * T.Cast(accum, x2_f[r, e])
                            + pre3 * T.Cast(accum, x3_f[r, e]),
                        )

                T.copy(out_f, Collapsed[t, v0 : v0 + BV, :])

        return mhc_collapse_apply_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_collapse_apply_gen(
        Pre: T.Tensor((N, HC), accum),
        X: T.Tensor((N, HC, W), ts),
        Collapsed: T.Tensor((N, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            c_acc = T.alloc_var(accum)
            if col < W:
                c_acc = 0.0
                for i in T.unroll(HC):
                    c_acc = c_acc + Pre[t, i] * T.Cast(accum, X[t, i, col])
                Collapsed[t, col] = T.Cast(ts, c_acc)

    return mhc_collapse_apply_gen


def make_mhc_collapse_bwd_dpre_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build Stage-B1 ``mhc_collapse`` backward ``dPre[t, h] = <dCol[t], X[t, h]>``."""
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    W = int(width)
    VEC, WV, BV = _pred_vec_layout(W, dtype, max_bv=128)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:
        NUM_TILES = (WV + BV - 1) // BV
        RED_STEPS = _log2_pow2(BV)
        HALF_BV = BV // 2

        @T.prim_func
        def mhc_collapse_bwd_dpre_vec(
            X: T.Tensor((N, HC, WV, VEC), ts),
            dCol: T.Tensor((N, WV, VEC), ts),
            dPre: T.Tensor((N, HC), accum),
        ):
            with T.Kernel(N, threads=BV) as (t,):
                tid = T.get_thread_binding(0)
                s_red = T.alloc_shared((HC, BV), accum)
                acc = T.alloc_local((HC,), accum)
                g_loc = T.alloc_local((VEC,), ts)
                x_loc = T.alloc_local((VEC,), ts)
                dot_v = T.alloc_var(accum)

                for h in T.unroll(HC):
                    acc[h] = 0.0

                for ht in T.serial(NUM_TILES):
                    v_idx = ht * BV + tid
                    if v_idx < WV:
                        for e in T.vectorized(VEC):
                            g_loc[e] = dCol[t, v_idx, e]
                        for h in T.unroll(HC):
                            for e in T.vectorized(VEC):
                                x_loc[e] = X[t, h, v_idx, e]
                            dot_v = 0.0
                            for e in T.unroll(VEC):
                                dot_v = dot_v + T.Cast(accum, g_loc[e]) * T.Cast(accum, x_loc[e])
                            acc[h] = acc[h] + dot_v

                for h in T.unroll(HC):
                    s_red[h, tid] = acc[h]
                T.sync_threads()

                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_BV >> shift):
                        for h in T.unroll(HC):
                            s_red[h, tid] = s_red[h, tid] + s_red[h, tid + (HALF_BV >> shift)]
                    T.sync_threads()

                if tid < HC:
                    dPre[t, tid] = s_red[tid, 0]

        return mhc_collapse_bwd_dpre_vec

    BV = 128 if W >= 128 else (64 if W >= 64 else 32)
    NUM_TILES = (W + BV - 1) // BV
    RED_STEPS = _log2_pow2(BV)
    HALF_BV = BV // 2

    @T.prim_func
    def mhc_collapse_bwd_dpre_gen(
        X: T.Tensor((N, HC, W), ts),
        dCol: T.Tensor((N, W), ts),
        dPre: T.Tensor((N, HC), accum),
    ):
        with T.Kernel(N, threads=BV) as (t,):
            tid = T.get_thread_binding(0)
            s_red = T.alloc_shared((HC, BV), accum)
            acc = T.alloc_local((HC,), accum)
            gv = T.alloc_var(accum)

            for h in T.unroll(HC):
                acc[h] = 0.0

            for ht in T.serial(NUM_TILES):
                col = ht * BV + tid
                if col < W:
                    gv = T.Cast(accum, dCol[t, col])
                    for h in T.unroll(HC):
                        acc[h] = acc[h] + gv * T.Cast(accum, X[t, h, col])

            for h in T.unroll(HC):
                s_red[h, tid] = acc[h]
            T.sync_threads()

            for shift in T.unroll(RED_STEPS):
                if tid < (HALF_BV >> shift):
                    for h in T.unroll(HC):
                        s_red[h, tid] = s_red[h, tid] + s_red[h, tid + (HALF_BV >> shift)]
                T.sync_threads()

            if tid < HC:
                dPre[t, tid] = s_red[tid, 0]

    return mhc_collapse_bwd_dpre_gen


def make_mhc_collapse_bwd_gates_prim_func(
    *,
    hc: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    num_ctas: int = BWD_GATES_NUM_CTAS,
):
    """Build Stage-B2 analytic RMS + gates + Sinkhorn backward ``@T.prim_func``.

    Emits ``dStats [N, MIX + 1]`` (``d_mixp`` in cols ``0..MIX-1``, ``d_sumsq`` in
    col ``MIX``), ``PartialBase [NUM_CTAS, MIX]``, and ``PartialScale [NUM_CTAS, 3]``.
    """
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    ITERS = int(sinkhorn_iters)
    DR_ITERS = max(1, ITERS - 1)
    eps_f = float(eps)
    rms_eps_f = float(rms_eps)
    denom_f = float(HC * int(hidden_size))
    NUM_CTAS = int(num_ctas)
    THREADS, USE_SMEM = _choose_bwd_gates_smem_config(HC, ITERS)
    STRIDE = NUM_CTAS * THREADS
    RED_STEPS = _log2_pow2(THREADS)
    HALF_T = THREADS // 2
    N = tilelang_dynamic("N", "int32")

    if USE_SMEM:

        @T.prim_func
        def mhc_collapse_bwd_gates_smem(
            Stats: T.Tensor((N, MIX + 1), accum),
            Base: T.Tensor((MIX,), accum),
            Scale: T.Tensor((3,), accum),
            dPre: T.Tensor((N, HC), accum),
            dPost: T.Tensor((N, HC), accum),
            dComb: T.Tensor((N, HC, HC), accum),
            dStats: T.Tensor((N, MIX + 1), accum),
            PartialBase: T.Tensor((NUM_CTAS, MIX), accum),
            PartialScale: T.Tensor((NUM_CTAS, 3), accum),
        ):
            with T.Kernel(NUM_CTAS, threads=THREADS) as (bx,):
                tid = T.get_thread_binding(0)

                s_dc = T.alloc_shared((ITERS, HC, THREADS), accum)
                s_dr = T.alloc_shared((DR_ITERS, HC, THREADS), accum)
                s_red = T.alloc_shared((THREADS,), accum)

                p = T.alloc_local((HC, HC), accum)
                m = T.alloc_local((HC, HC), accum)
                gm = T.alloc_local((HC, HC), accum)
                acc_base = T.alloc_local((MIX,), accum)
                acc_s0 = T.alloc_var(accum)
                acc_s1 = T.alloc_var(accum)
                acc_s2 = T.alloc_var(accum)

                inv_rms = T.alloc_var(accum)
                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                s2 = T.alloc_var(accum)
                l_val = T.alloc_var(accum)
                z_val = T.alloc_var(accum)
                ez = T.alloc_var(accum)
                sig = T.alloc_var(accum)
                dz_val = T.alloc_var(accum)
                dl_val = T.alloc_var(accum)
                dot_dl_l = T.alloc_var(accum)
                rmax = T.alloc_var(accum)
                rsum = T.alloc_var(accum)
                s_acc = T.alloc_var(accum)
                den = T.alloc_var(accum)
                dot_v = T.alloc_var(accum)

                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]
                for k_i in T.unroll(MIX):
                    acc_base[k_i] = 0.0
                acc_s0 = 0.0
                acc_s1 = 0.0
                acc_s2 = 0.0

                n_steps = T.ceildiv(N, STRIDE)
                for step in T.serial(n_steps):
                    idx = step * STRIDE + bx * THREADS + tid
                    if idx < N:
                        inv_rms = 1.0 / T.sqrt(Stats[idx, MIX] / denom_f + rms_eps_f)
                        dot_dl_l = 0.0

                        for i in T.unroll(HC):
                            l_val = Stats[idx, i] * inv_rms
                            z_val = l_val * s0 + Base[i]
                            ez = T.exp(-T.abs(z_val))
                            sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                            dz_val = dPre[idx, i] * sig * (1.0 - sig)
                            dl_val = dz_val * s0
                            dStats[idx, i] = dl_val * inv_rms
                            dot_dl_l = dot_dl_l + dl_val * l_val
                            acc_base[i] = acc_base[i] + dz_val
                            acc_s0 = acc_s0 + dz_val * l_val

                        for i in T.unroll(HC):
                            l_val = Stats[idx, HC + i] * inv_rms
                            z_val = l_val * s1 + Base[HC + i]
                            ez = T.exp(-T.abs(z_val))
                            sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                            dz_val = 2.0 * dPost[idx, i] * sig * (1.0 - sig)
                            dl_val = dz_val * s1
                            dStats[idx, HC + i] = dl_val * inv_rms
                            dot_dl_l = dot_dl_l + dl_val * l_val
                            acc_base[HC + i] = acc_base[HC + i] + dz_val
                            acc_s1 = acc_s1 + dz_val * l_val

                        for i in T.unroll(HC):
                            rmax = -T.infinity(accum)
                            for j in T.unroll(HC):
                                z_val = (Stats[idx, 2 * HC + i * HC + j] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                                p[i, j] = z_val
                                rmax = T.max(rmax, z_val)
                            rsum = 0.0
                            for j in T.unroll(HC):
                                z_val = T.exp(p[i, j] - rmax)
                                p[i, j] = z_val
                                rsum = rsum + z_val
                            for j in T.unroll(HC):
                                z_val = p[i, j] / rsum
                                p[i, j] = z_val
                                m[i, j] = z_val + eps_f
                                gm[i, j] = dComb[idx, i, j]

                        for j in T.unroll(HC):
                            s_acc = 0.0
                            for i in T.unroll(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            s_dc[0, j, tid] = den
                            for i in T.unroll(HC):
                                m[i, j] = m[i, j] / den

                        if ITERS > 1:
                            for it in T.serial(ITERS - 1):
                                for i in T.unroll(HC):
                                    s_acc = 0.0
                                    for j in T.unroll(HC):
                                        s_acc = s_acc + m[i, j]
                                    den = s_acc + eps_f
                                    s_dr[it, i, tid] = den
                                    for j in T.unroll(HC):
                                        m[i, j] = m[i, j] / den
                                for j in T.unroll(HC):
                                    s_acc = 0.0
                                    for i in T.unroll(HC):
                                        s_acc = s_acc + m[i, j]
                                    den = s_acc + eps_f
                                    s_dc[it + 1, j, tid] = den
                                    for i in T.unroll(HC):
                                        m[i, j] = m[i, j] / den

                            for rev in T.serial(ITERS - 1):
                                it = (ITERS - 2) - rev
                                for j in T.unroll(HC):
                                    den = s_dc[it + 1, j, tid]
                                    dot_v = 0.0
                                    for i in T.unroll(HC):
                                        dot_v = dot_v + gm[i, j] * m[i, j]
                                    for i in T.unroll(HC):
                                        gm[i, j] = (gm[i, j] - dot_v) / den
                                        m[i, j] = m[i, j] * den
                                for i in T.unroll(HC):
                                    den = s_dr[it, i, tid]
                                    dot_v = 0.0
                                    for j in T.unroll(HC):
                                        dot_v = dot_v + gm[i, j] * m[i, j]
                                    for j in T.unroll(HC):
                                        gm[i, j] = (gm[i, j] - dot_v) / den
                                        m[i, j] = m[i, j] * den

                        for j in T.unroll(HC):
                            den = s_dc[0, j, tid]
                            dot_v = 0.0
                            for i in T.unroll(HC):
                                dot_v = dot_v + gm[i, j] * m[i, j]
                            for i in T.unroll(HC):
                                gm[i, j] = (gm[i, j] - dot_v) / den

                        for i in T.unroll(HC):
                            dot_v = 0.0
                            for j in T.unroll(HC):
                                dot_v = dot_v + gm[i, j] * p[i, j]
                            for j in T.unroll(HC):
                                ch = 2 * HC + i * HC + j
                                l_val = Stats[idx, ch] * inv_rms
                                dz_val = p[i, j] * (gm[i, j] - dot_v)
                                dl_val = dz_val * s2
                                dStats[idx, ch] = dl_val * inv_rms
                                dot_dl_l = dot_dl_l + dl_val * l_val
                                acc_base[ch] = acc_base[ch] + dz_val
                                acc_s2 = acc_s2 + dz_val * l_val

                        dStats[idx, MIX] = (-0.5 * inv_rms * inv_rms / denom_f) * dot_dl_l

                for k_i in T.unroll(MIX):
                    s_red[tid] = acc_base[k_i]
                    T.sync_threads()
                    for shift in T.unroll(RED_STEPS):
                        if tid < (HALF_T >> shift):
                            s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                        T.sync_threads()
                    if tid == 0:
                        PartialBase[bx, k_i] = s_red[0]
                    T.sync_threads()

                s_red[tid] = acc_s0
                T.sync_threads()
                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_T >> shift):
                        s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                    T.sync_threads()
                if tid == 0:
                    PartialScale[bx, 0] = s_red[0]
                T.sync_threads()

                s_red[tid] = acc_s1
                T.sync_threads()
                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_T >> shift):
                        s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                    T.sync_threads()
                if tid == 0:
                    PartialScale[bx, 1] = s_red[0]
                T.sync_threads()

                s_red[tid] = acc_s2
                T.sync_threads()
                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_T >> shift):
                        s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                    T.sync_threads()
                if tid == 0:
                    PartialScale[bx, 2] = s_red[0]

        return mhc_collapse_bwd_gates_smem

    @T.prim_func
    def mhc_collapse_bwd_gates_local(
        Stats: T.Tensor((N, MIX + 1), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        dPre: T.Tensor((N, HC), accum),
        dPost: T.Tensor((N, HC), accum),
        dComb: T.Tensor((N, HC, HC), accum),
        dStats: T.Tensor((N, MIX + 1), accum),
        PartialBase: T.Tensor((NUM_CTAS, MIX), accum),
        PartialScale: T.Tensor((NUM_CTAS, 3), accum),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)

            s_red = T.alloc_shared((THREADS,), accum)
            l_dc = T.alloc_local((ITERS, HC), accum)
            l_dr = T.alloc_local((DR_ITERS, HC), accum)
            p = T.alloc_local((HC, HC), accum)
            m = T.alloc_local((HC, HC), accum)
            gm = T.alloc_local((HC, HC), accum)
            acc_base = T.alloc_local((MIX,), accum)
            acc_s0 = T.alloc_var(accum)
            acc_s1 = T.alloc_var(accum)
            acc_s2 = T.alloc_var(accum)

            inv_rms = T.alloc_var(accum)
            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            s2 = T.alloc_var(accum)
            l_val = T.alloc_var(accum)
            z_val = T.alloc_var(accum)
            ez = T.alloc_var(accum)
            sig = T.alloc_var(accum)
            dz_val = T.alloc_var(accum)
            dl_val = T.alloc_var(accum)
            dot_dl_l = T.alloc_var(accum)
            rmax = T.alloc_var(accum)
            rsum = T.alloc_var(accum)
            s_acc = T.alloc_var(accum)
            den = T.alloc_var(accum)
            dot_v = T.alloc_var(accum)

            s0 = Scale[0]
            s1 = Scale[1]
            s2 = Scale[2]
            for k_i in T.unroll(MIX):
                acc_base[k_i] = 0.0
            acc_s0 = 0.0
            acc_s1 = 0.0
            acc_s2 = 0.0

            n_steps = T.ceildiv(N, STRIDE)
            for step in T.serial(n_steps):
                idx = step * STRIDE + bx * THREADS + tid
                if idx < N:
                    inv_rms = 1.0 / T.sqrt(Stats[idx, MIX] / denom_f + rms_eps_f)
                    dot_dl_l = 0.0

                    for i in T.unroll(HC):
                        l_val = Stats[idx, i] * inv_rms
                        z_val = l_val * s0 + Base[i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        dz_val = dPre[idx, i] * sig * (1.0 - sig)
                        dl_val = dz_val * s0
                        dStats[idx, i] = dl_val * inv_rms
                        dot_dl_l = dot_dl_l + dl_val * l_val
                        acc_base[i] = acc_base[i] + dz_val
                        acc_s0 = acc_s0 + dz_val * l_val

                    for i in T.unroll(HC):
                        l_val = Stats[idx, HC + i] * inv_rms
                        z_val = l_val * s1 + Base[HC + i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        dz_val = 2.0 * dPost[idx, i] * sig * (1.0 - sig)
                        dl_val = dz_val * s1
                        dStats[idx, HC + i] = dl_val * inv_rms
                        dot_dl_l = dot_dl_l + dl_val * l_val
                        acc_base[HC + i] = acc_base[HC + i] + dz_val
                        acc_s1 = acc_s1 + dz_val * l_val

                    for i in T.unroll(HC):
                        rmax = -T.infinity(accum)
                        for j in T.unroll(HC):
                            z_val = (Stats[idx, 2 * HC + i * HC + j] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                            p[i, j] = z_val
                            rmax = T.max(rmax, z_val)
                        rsum = 0.0
                        for j in T.unroll(HC):
                            z_val = T.exp(p[i, j] - rmax)
                            p[i, j] = z_val
                            rsum = rsum + z_val
                        for j in T.unroll(HC):
                            z_val = p[i, j] / rsum
                            p[i, j] = z_val
                            m[i, j] = z_val + eps_f
                            gm[i, j] = dComb[idx, i, j]

                    for j in T.unroll(HC):
                        s_acc = 0.0
                        for i in T.unroll(HC):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        l_dc[0, j] = den
                        for i in T.unroll(HC):
                            m[i, j] = m[i, j] / den

                    if ITERS > 1:
                        for it in T.serial(ITERS - 1):
                            for i in T.unroll(HC):
                                s_acc = 0.0
                                for j in T.unroll(HC):
                                    s_acc = s_acc + m[i, j]
                                den = s_acc + eps_f
                                l_dr[it, i] = den
                                for j in T.unroll(HC):
                                    m[i, j] = m[i, j] / den
                            for j in T.unroll(HC):
                                s_acc = 0.0
                                for i in T.unroll(HC):
                                    s_acc = s_acc + m[i, j]
                                den = s_acc + eps_f
                                l_dc[it + 1, j] = den
                                for i in T.unroll(HC):
                                    m[i, j] = m[i, j] / den

                        for rev in T.serial(ITERS - 1):
                            it = (ITERS - 2) - rev
                            for j in T.unroll(HC):
                                den = l_dc[it + 1, j]
                                dot_v = 0.0
                                for i in T.unroll(HC):
                                    dot_v = dot_v + gm[i, j] * m[i, j]
                                for i in T.unroll(HC):
                                    gm[i, j] = (gm[i, j] - dot_v) / den
                                    m[i, j] = m[i, j] * den
                            for i in T.unroll(HC):
                                den = l_dr[it, i]
                                dot_v = 0.0
                                for j in T.unroll(HC):
                                    dot_v = dot_v + gm[i, j] * m[i, j]
                                for j in T.unroll(HC):
                                    gm[i, j] = (gm[i, j] - dot_v) / den
                                    m[i, j] = m[i, j] * den

                    for j in T.unroll(HC):
                        den = l_dc[0, j]
                        dot_v = 0.0
                        for i in T.unroll(HC):
                            dot_v = dot_v + gm[i, j] * m[i, j]
                        for i in T.unroll(HC):
                            gm[i, j] = (gm[i, j] - dot_v) / den

                    for i in T.unroll(HC):
                        dot_v = 0.0
                        for j in T.unroll(HC):
                            dot_v = dot_v + gm[i, j] * p[i, j]
                        for j in T.unroll(HC):
                            ch = 2 * HC + i * HC + j
                            l_val = Stats[idx, ch] * inv_rms
                            dz_val = p[i, j] * (gm[i, j] - dot_v)
                            dl_val = dz_val * s2
                            dStats[idx, ch] = dl_val * inv_rms
                            dot_dl_l = dot_dl_l + dl_val * l_val
                            acc_base[ch] = acc_base[ch] + dz_val
                            acc_s2 = acc_s2 + dz_val * l_val

                    dStats[idx, MIX] = (-0.5 * inv_rms * inv_rms / denom_f) * dot_dl_l

            for k_i in T.unroll(MIX):
                s_red[tid] = acc_base[k_i]
                T.sync_threads()
                for shift in T.unroll(RED_STEPS):
                    if tid < (HALF_T >> shift):
                        s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                    T.sync_threads()
                if tid == 0:
                    PartialBase[bx, k_i] = s_red[0]
                T.sync_threads()

            s_red[tid] = acc_s0
            T.sync_threads()
            for shift in T.unroll(RED_STEPS):
                if tid < (HALF_T >> shift):
                    s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                T.sync_threads()
            if tid == 0:
                PartialScale[bx, 0] = s_red[0]
            T.sync_threads()

            s_red[tid] = acc_s1
            T.sync_threads()
            for shift in T.unroll(RED_STEPS):
                if tid < (HALF_T >> shift):
                    s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                T.sync_threads()
            if tid == 0:
                PartialScale[bx, 1] = s_red[0]
            T.sync_threads()

            s_red[tid] = acc_s2
            T.sync_threads()
            for shift in T.unroll(RED_STEPS):
                if tid < (HALF_T >> shift):
                    s_red[tid] = s_red[tid] + s_red[tid + (HALF_T >> shift)]
                T.sync_threads()
            if tid == 0:
                PartialScale[bx, 2] = s_red[0]

    return mhc_collapse_bwd_gates_local


def make_mhc_collapse_bwd_reduce_prim_func(
    *,
    hc: int,
    num_ctas: int = BWD_GATES_NUM_CTAS,
):
    """Build Stage-B2b 1-CTA reducer summing ``PartialBase`` & ``PartialScale``."""
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    NUM_CTAS = int(num_ctas)
    TOTAL_COLS = MIX + 3
    THREADS = 32 if TOTAL_COLS <= 32 else (64 if TOTAL_COLS <= 64 else 128)
    QUADS = NUM_CTAS // 4
    REM = NUM_CTAS % 4

    @T.prim_func
    def mhc_collapse_bwd_reduce(
        PartialBase: T.Tensor((NUM_CTAS, MIX), accum),
        PartialScale: T.Tensor((NUM_CTAS, 3), accum),
        dBase: T.Tensor((MIX,), accum),
        dScale: T.Tensor((3,), accum),
    ):
        with T.Kernel(1, threads=THREADS) as (_bx,):
            tid = T.get_thread_binding(0)
            acc_v = T.alloc_var(accum)

            if tid < MIX:
                acc_v = 0.0
                for q in T.serial(QUADS):
                    c0 = q * 4
                    acc_v = (
                        acc_v
                        + (PartialBase[c0, tid] + PartialBase[c0 + 1, tid])
                        + (PartialBase[c0 + 2, tid] + PartialBase[c0 + 3, tid])
                    )
                if REM > 0:
                    for r in T.unroll(REM):
                        acc_v = acc_v + PartialBase[QUADS * 4 + r, tid]
                dBase[tid] = acc_v
            elif tid < TOTAL_COLS:
                sc_i = tid - MIX
                acc_v = 0.0
                for q in T.serial(QUADS):
                    c0 = q * 4
                    acc_v = (
                        acc_v
                        + (PartialScale[c0, sc_i] + PartialScale[c0 + 1, sc_i])
                        + (PartialScale[c0 + 2, sc_i] + PartialScale[c0 + 3, sc_i])
                    )
                if REM > 0:
                    for r in T.unroll(REM):
                        acc_v = acc_v + PartialScale[QUADS * 4 + r, sc_i]
                dScale[sc_i] = acc_v

    return mhc_collapse_bwd_reduce


def make_mhc_collapse_bwd_dx_prim_func(
    *,
    hc: int,
    width: int,
    x_dtype,
    fn_dtype,
):
    """Build Stage-B3 single-launch 128-bit ``dX = Pre * dCol + dStats @ Fn + 2 * dsumsq * X``."""
    x_ts = _dtype_str(x_dtype)
    fn_ts = _dtype_str(fn_dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    W = int(width)
    VEC, WV, BV = _pred_vec_layout(W, x_dtype, fn_dtype, max_bv=128)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_collapse_bwd_dx_vec(
            X: T.Tensor((N, HC, WV, VEC), x_ts),
            Fn: T.Tensor((MIX, HC, WV, VEC), fn_ts),
            Pre: T.Tensor((N, HC), accum),
            dCol: T.Tensor((N, WV, VEC), x_ts),
            dStats: T.Tensor((N, MIX + 1), accum),
            dX: T.Tensor((N, HC, WV, VEC), x_ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                tid = T.get_thread_binding(0)
                v_idx = bx * BV + tid

                g_loc = T.alloc_local((VEC,), x_ts)
                x_loc = T.alloc_local((VEC,), x_ts)
                w_loc = T.alloc_local((VEC,), fn_ts)
                acc_loc = T.alloc_local((VEC,), accum)
                out_loc = T.alloc_local((VEC,), x_ts)
                pre_h = T.alloc_var(accum)
                two_dsq = T.alloc_var(accum)
                dsm = T.alloc_var(accum)

                if v_idx < WV:
                    two_dsq = 2.0 * dStats[t, MIX]
                    for e in T.vectorized(VEC):
                        g_loc[e] = dCol[t, v_idx, e]

                    for h in T.unroll(HC):
                        pre_h = Pre[t, h]
                        for e in T.vectorized(VEC):
                            x_loc[e] = X[t, h, v_idx, e]
                        for e in T.unroll(VEC):
                            acc_loc[e] = pre_h * T.Cast(accum, g_loc[e]) + two_dsq * T.Cast(accum, x_loc[e])
                        for m in T.serial(MIX):
                            dsm = dStats[t, m]
                            for e in T.vectorized(VEC):
                                w_loc[e] = Fn[m, h, v_idx, e]
                            for e in T.unroll(VEC):
                                acc_loc[e] = acc_loc[e] + dsm * T.Cast(accum, w_loc[e])
                        for e in T.unroll(VEC):
                            out_loc[e] = T.Cast(x_ts, acc_loc[e])
                        for e in T.vectorized(VEC):
                            dX[t, h, v_idx, e] = out_loc[e]

        return mhc_collapse_bwd_dx_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_collapse_bwd_dx_gen(
        X: T.Tensor((N, HC, W), x_ts),
        Fn: T.Tensor((MIX, HC, W), fn_ts),
        Pre: T.Tensor((N, HC), accum),
        dCol: T.Tensor((N, W), x_ts),
        dStats: T.Tensor((N, MIX + 1), accum),
        dX: T.Tensor((N, HC, W), x_ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            gv = T.alloc_var(accum)
            two_dsq = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)

            if col < W:
                gv = T.Cast(accum, dCol[t, col])
                two_dsq = 2.0 * dStats[t, MIX]
                for h in T.unroll(HC):
                    acc_v = Pre[t, h] * gv + two_dsq * T.Cast(accum, X[t, h, col])
                    for m in T.serial(MIX):
                        acc_v = acc_v + dStats[t, m] * T.Cast(accum, Fn[m, h, col])
                    dX[t, h, col] = T.Cast(x_ts, acc_v)

    return mhc_collapse_bwd_dx_gen


__all__ = (
    "BWD_GATES_NUM_CTAS",
    "_choose_reduce_threads",
    "_dtype_str",
    "_pred_vec_layout",
    "_reduce_vec_layout",
    "_stream_vec_layout",
    "_vec_width",
    "make_mhc_collapse_apply_fwd_prim_func",
    "make_mhc_collapse_bwd_dpre_prim_func",
    "make_mhc_collapse_bwd_dx_prim_func",
    "make_mhc_collapse_bwd_gates_prim_func",
    "make_mhc_collapse_bwd_reduce_prim_func",
    "make_mhc_collapse_gates_fwd_prim_func",
    "make_mhc_collapse_project_prim_func",
    "make_mhc_collapse_project_single_read_prim_func",
    "make_mhc_expand_bwd_prim_func",
    "make_mhc_expand_prim_func",
)
