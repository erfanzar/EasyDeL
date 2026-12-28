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

"""Blackwell SM100/SM103 128-bit TileLang ``@T.prim_func`` factories for ``mhc_collapse`` & ``mhc_expand``.

Implements three bandwidth-saturating dynamic-``N`` GPU kernels:

1. :func:`make_mhc_expand_prim_func`:
   Single-launch 128-bit ``LDG.E.128`` / ``STG.E.128`` residual write
   ``post * out + comb^T @ streams`` matching the XLA quantization boundary
   (``post`` and ``comb`` rounded to ``x.dtype`` before multiplication) with
   zero SMEM and zero barriers.
2. :func:`make_mhc_collapse_project_prim_func`:
   High-parallelism ``(N, MIX + 1)`` 128-bit ``LDG.E.128`` fused projection and
   sum-of-squares kernel emitting ``Stats [N, MIX + 1]`` in exact FP32 (so an
   optional TP ``jax.lax.psum`` reduces all stats in one tiny collective).
3. :func:`make_mhc_collapse_read_prim_func`:
   Single-launch fused RMS scale + gates + Sinkhorn-Knopp + 128-bit
   ``LDG.E.128`` / ``STG.E.128`` stream collapse emitting ``(post, comb, collapsed)``
   with zero SMEM and zero barriers.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly. Contains zero ``ast.IfExp``,
    zero ``T.reduce_sum(..., clear=False)``, zero ``float16`` ``T.if_then_else``,
    and zero runtime ``if`` wrapping ``T.copy`` / ``T.Parallel`` / ``T.reduce_sum``.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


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


def _choose_reduce_threads(kv: int) -> int:
    """Choose a power-of-two CTA width ``BV`` for streaming dot/sumsq reductions."""
    if kv >= 512:
        return 256
    if kv >= 128:
        return 128
    if kv >= 64:
        return 64
    return 32


def _stream_vec_layout(width: int, hc: int, dtype) -> tuple[int, int, int]:
    """Return ``(vec, wv, bv)`` for an exact-divisible 128-bit stream kernel, or ``(1, width, 0)``.

    Ensures ``(width // vec) % bv == 0`` with a full-warp ``bv`` (64 or 32) so
    vectorized ``T.copy(..., v0 : v0 + bv, ...)`` tiles never read or write past
    ``wv`` into adjacent streams or tokens.
    """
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


def _reduce_vec_layout(length: int, *dtypes) -> tuple[int, int, int]:
    """Return ``(vec, kv, bv)`` for an exact-divisible 128-bit reduction kernel, or ``(1, length, 0)``.

    Ensures ``(length // vec) % bv == 0`` with a full-warp ``bv`` (256, 128, 64,
    or 32) so vectorized ``T.copy(..., v0 : v0 + bv, ...)`` loads never cross the
    end of a token row or weight matrix.
    """
    k_i = int(length)
    vec = _vec_width(k_i, *dtypes)
    if vec < 2:
        return 1, k_i, 0
    kv = k_i // vec
    for bv in (256, 128, 64, 32):
        if kv >= bv and (kv % bv) == 0:
            return vec, kv, bv
    return 1, k_i, 0


def make_mhc_expand_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build single-launch 128-bit ``mhc_expand`` ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``_stream_vec_layout(W, HC, dtype)[2] > 0``):
            Inputs: ``X [N, HC, WV, VEC]``, ``Out [N, WV, VEC]``,
                ``Post [N, HC]`` (f32), ``Comb [N, HC, HC]`` (f32).
            Output: ``NewX [N, HC, WV, VEC]``.
        General scalar path:
            Inputs: ``X [N, HC, W]``, ``Out [N, W]``,
                ``Post [N, HC]`` (f32), ``Comb [N, HC, HC]`` (f32).
            Output: ``NewX [N, HC, W]``.
    """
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

                # Back-to-back LDG.E.128 loads of Out and all HC streams.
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
                for j in T.serial(HC):
                    x_loc[j] = T.Cast(accum, X[t, j, col])
                for target_i in T.serial(HC):
                    if IS_F32:
                        p_q = Post[t, target_i]
                    else:
                        p_q = T.Cast(accum, T.Cast(ts, Post[t, target_i]))
                    acc_v = 0.0
                    for j in T.serial(HC):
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


def make_mhc_collapse_project_prim_func(
    *,
    hc: int,
    width: int,
    x_dtype,
    fn_dtype,
):
    """Build Stage-1 ``mhc_collapse`` fused projection + sum-of-squares ``@T.prim_func``.

    Grid: ``(N, MIX + 1)`` so all ``MIX`` gate projections plus ``sumsq`` run in
    parallel across SMs, sharing ``X[t, :]`` in Blackwell's L2 cache.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2``):
            Inputs: ``X [N, KV, VEC]``, ``Fn [MIX, KV, VEC]``.
            Output: ``Stats [N, MIX + 1]`` (float32; cols ``0..MIX-1`` = logits, col ``MIX`` = sumsq).
        General scalar path:
            Inputs: ``X [N, K]``, ``Fn [MIX, K]``.
            Output: ``Stats [N, MIX + 1]`` (float32).
    """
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


def make_mhc_collapse_read_prim_func(
    *,
    hc: int,
    width: int,
    hidden_size: int,
    sinkhorn_iters: int,
    eps: float,
    rms_eps: float,
    dtype,
):
    """Build Stage-2 ``mhc_collapse`` fused RMS + gates + Sinkhorn + 128-bit collapse ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2`` and ``1 <= HC <= 4``):
            Inputs: ``Stats [N, MIX + 1]`` (f32), ``Base [MIX]`` (f32),
                ``Scale [3]`` (f32), ``X [N, HC, WV, VEC]`` (dtype).
            Outputs: ``Post [N, HC]`` (f32), ``Comb [N, HC, HC]`` (f32),
                ``Collapsed [N, WV, VEC]`` (dtype).
        General scalar path:
            Inputs: ``Stats [N, MIX + 1]``, ``Base [MIX]``, ``Scale [3]``, ``X [N, HC, W]``.
            Outputs: ``Post [N, HC]``, ``Comb [N, HC, HC]``, ``Collapsed [N, W]``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    W = int(width)
    ITERS = int(sinkhorn_iters)
    eps_f = float(eps)
    rms_eps_f = float(rms_eps)
    denom_f = float(HC * int(hidden_size))
    VEC, WV, BV = _stream_vec_layout(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_collapse_read_vec(
            Stats: T.Tensor((N, MIX + 1), accum),
            Base: T.Tensor((MIX,), accum),
            Scale: T.Tensor((3,), accum),
            X: T.Tensor((N, HC, WV, VEC), ts),
            Post: T.Tensor((N, HC), accum),
            Comb: T.Tensor((N, HC, HC), accum),
            Collapsed: T.Tensor((N, WV, VEC), ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                tid = T.get_thread_binding(0)
                v0 = bx * BV

                pre_loc = T.alloc_local((HC,), accum)
                post_loc = T.alloc_local((HC,), accum)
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

                inv_rms = 1.0 / T.sqrt(Stats[t, MIX] / denom_f + rms_eps_f)
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = (Stats[t, i] * inv_rms) * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = (Stats[t, HC + i] * inv_rms) * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = (Stats[t, 2 * HC + i * HC + j] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.serial(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.serial(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                for j in T.serial(HC):
                    s_acc = 0.0
                    for i in T.serial(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(HC):
                        m[i, j] = m[i, j] / den

                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
                        for i in T.serial(HC):
                            s_acc = 0.0
                            for j in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.serial(HC):
                                m[i, j] = m[i, j] / den
                        for j in T.serial(HC):
                            s_acc = 0.0
                            for i in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for i in T.serial(HC):
                                m[i, j] = m[i, j] / den

                if (bx == 0) & (tid == 0):
                    for i in T.serial(HC):
                        Post[t, i] = post_loc[i]
                    for j in T.serial(HC):
                        for i in T.serial(HC):
                            Comb[t, j, i] = m[j, i]

                pre0 = pre_loc[0]
                if HC >= 2:
                    pre1 = pre_loc[1]
                if HC >= 3:
                    pre2 = pre_loc[2]
                if HC >= 4:
                    pre3 = pre_loc[3]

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

        return mhc_collapse_read_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_collapse_read_gen(
        Stats: T.Tensor((N, MIX + 1), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        X: T.Tensor((N, HC, W), ts),
        Post: T.Tensor((N, HC), accum),
        Comb: T.Tensor((N, HC, HC), accum),
        Collapsed: T.Tensor((N, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid

            pre_loc = T.alloc_local((HC,), accum)
            post_loc = T.alloc_local((HC,), accum)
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
            c_acc = T.alloc_var(accum)

            if (col < W) | ((bx == 0) & (tid == 0)):
                inv_rms = 1.0 / T.sqrt(Stats[t, MIX] / denom_f + rms_eps_f)
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = (Stats[t, i] * inv_rms) * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = (Stats[t, HC + i] * inv_rms) * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = (Stats[t, 2 * HC + i * HC + j] * inv_rms) * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.serial(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.serial(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                for j in T.serial(HC):
                    s_acc = 0.0
                    for i in T.serial(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(HC):
                        m[i, j] = m[i, j] / den

                if ITERS > 1:
                    for _it in T.serial(ITERS - 1):
                        for i in T.serial(HC):
                            s_acc = 0.0
                            for j in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for j in T.serial(HC):
                                m[i, j] = m[i, j] / den
                        for j in T.serial(HC):
                            s_acc = 0.0
                            for i in T.serial(HC):
                                s_acc = s_acc + m[i, j]
                            den = s_acc + eps_f
                            for i in T.serial(HC):
                                m[i, j] = m[i, j] / den

                if (bx == 0) & (tid == 0):
                    for i in T.serial(HC):
                        Post[t, i] = post_loc[i]
                    for j in T.serial(HC):
                        for i in T.serial(HC):
                            Comb[t, j, i] = m[j, i]

                if col < W:
                    c_acc = 0.0
                    for i in T.serial(HC):
                        c_acc = c_acc + pre_loc[i] * T.Cast(accum, X[t, i, col])
                    Collapsed[t, col] = T.Cast(ts, c_acc)

    return mhc_collapse_read_gen


__all__ = (
    "_choose_reduce_threads",
    "_dtype_str",
    "_reduce_vec_layout",
    "_stream_vec_layout",
    "_vec_width",
    "make_mhc_collapse_project_prim_func",
    "make_mhc_collapse_read_prim_func",
    "make_mhc_expand_prim_func",
)
