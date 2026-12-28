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

"""Blackwell SM100/SM103 128-bit TileLang ``@T.prim_func`` factories for ``mhc_decode_read`` & ``mhc_decode_write``.

Implements two single-launch dynamic-``N`` GPU kernels with zero SMEM and zero barriers:

1. :func:`make_mhc_decode_read_prim_func`:
   Fuses gate scaling, sigmoid, softmax, Sinkhorn-Knopp, race-free gate-table
   packing (matching ``gate_table_layout(hc)``), and 128-bit ``LDG.E.128`` /
   ``STG.E.128`` stream collapse into ONE kernel launch for any token count ``N``.
2. :func:`make_mhc_decode_write_prim_func`:
   Fuses 128-bit ``LDG.E.128`` / ``STG.E.128`` stream mixing and sublayer output
   write ``post * out + comb^T @ streams`` from the packed gate table into ONE
   kernel launch (also reused by ``mhc_prefill_write``).

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic
from ejkernel.kernels._xla.mhc_decode_fused._xla_impl import gate_table_layout

from ..mhc_fused._kernel import _dtype_str


def _stream_vec_layout_local(width: int, hc: int, dtype) -> tuple[int, int, int]:
    """Return ``(vec, wv, bv)`` for an exact-divisible vectorized stream kernel, or ``(1, width, 0)``.

    Prefers 128-bit ``vec=8`` (bf16/fp16) or ``vec=4`` (fp32), then falls back to
    64-bit / 32-bit vector widths when ``width // vec`` is not a multiple of a full
    warp (e.g. ``width=640`` or ``width=2688`` in bf16 -> ``vec=4, bv=32``) so every
    real model width avoids scalar 16-bit fallback without out-of-bounds tile reads.
    """
    hc_i = int(hc)
    w_i = int(width)
    if not (1 <= hc_i <= 4):
        return 1, w_i, 0
    itemsize = int(jnp.dtype(dtype).itemsize)
    max_vec = 16 // max(1, itemsize)
    for vec in (8, 4, 2):
        if vec > max_vec or (w_i % vec) != 0:
            continue
        wv = w_i // vec
        for bv in (64, 32):
            if wv >= bv and (wv % bv) == 0:
                return vec, wv, bv
    return 1, w_i, 0


def make_mhc_decode_read_prim_func(
    *,
    hc: int,
    width: int,
    n_iters: int,
    eps: float,
    dtype,
):
    """Build single-launch fused gates + Sinkhorn + 128-bit collapse ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2`` and ``1 <= HC <= 4``):
            Inputs: ``Logits [N, MIX]`` (f32), ``Base [MIX]`` (f32),
                ``Scale [3]`` (f32), ``Streams [N, HC, WV, VEC]`` (dtype).
            Outputs: ``Table [1, N, LANES]`` (f32), ``Collapsed [N, WV, VEC]`` (dtype).
        General scalar path:
            Inputs: ``Logits [N, MIX]``, ``Base [MIX]``, ``Scale [3]``, ``Streams [N, HC, W]``.
            Outputs: ``Table [1, N, LANES]``, ``Collapsed [N, W]``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    W = int(width)
    ITERS = int(n_iters)
    eps_f = float(eps)
    SLAB, LANES = gate_table_layout(HC)
    VEC, WV, BV = _stream_vec_layout_local(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_decode_read_vec(
            Logits: T.Tensor((N, MIX), accum),
            Base: T.Tensor((MIX,), accum),
            Scale: T.Tensor((3,), accum),
            Streams: T.Tensor((N, HC, WV, VEC), ts),
            Table: T.Tensor((1, N, LANES), accum),
            Collapsed: T.Tensor((N, WV, VEC), ts),
        ):
            with T.Kernel(N, T.ceildiv(WV, BV), threads=BV) as (t, bx):
                tid = T.get_thread_binding(0)
                v0 = bx * BV

                tab_sh = T.alloc_shared((LANES,), accum)
                pre_loc = T.alloc_local((HC,), accum)
                post_loc = T.alloc_local((HC,), accum)
                m = T.alloc_local((HC, HC), accum)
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

                for l_step in T.serial(T.ceildiv(LANES, BV)):
                    if l_step * BV + tid < LANES:
                        tab_sh[l_step * BV + tid] = 0.0
                T.sync_threads()

                # Compute Sinkhorn-Knopp ONCE per CTA on tid==0 (256x less ALU at large N).
                if tid == 0:
                    s0 = Scale[0]
                    s1 = Scale[1]
                    s2 = Scale[2]

                    for i in T.serial(HC):
                        z_val = Logits[t, i] * s0 + Base[i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        pre_loc[i] = sig + eps_f

                    for i in T.serial(HC):
                        z_val = Logits[t, HC + i] * s1 + Base[HC + i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        post_loc[i] = 2.0 * sig

                    for i in T.serial(HC):
                        rmax = -T.infinity(accum)
                        for j in T.serial(HC):
                            z_val = Logits[t, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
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

                    for i in T.serial(HC):
                        tab_sh[i] = pre_loc[i]
                        tab_sh[SLAB + i] = post_loc[i]
                        for j in T.serial(HC):
                            tab_sh[(2 + i) * SLAB + j] = m[i, j]
                T.sync_threads()

                # Race-free coalesced gate-table store on bx == 0.
                if bx == 0:
                    for l_step in T.serial(T.ceildiv(LANES, BV)):
                        l_idx = l_step * BV + tid
                        if l_idx < LANES:
                            Table[0, t, l_idx] = tab_sh[l_idx]

                pre0 = tab_sh[0]
                if HC >= 2:
                    pre1 = tab_sh[1]
                if HC >= 3:
                    pre2 = tab_sh[2]
                if HC >= 4:
                    pre3 = tab_sh[3]

                T.copy(Streams[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(Streams[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(Streams[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(Streams[t, 3, v0 : v0 + BV, :], x3_f)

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

        return mhc_decode_read_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_decode_read_gen(
        Logits: T.Tensor((N, MIX), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        Streams: T.Tensor((N, HC, W), ts),
        Table: T.Tensor((1, N, LANES), accum),
        Collapsed: T.Tensor((N, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid

            tab_sh = T.alloc_shared((LANES,), accum)
            pre_loc = T.alloc_local((HC,), accum)
            post_loc = T.alloc_local((HC,), accum)
            m = T.alloc_local((HC, HC), accum)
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
            l_idx = T.alloc_var("int32")
            c_acc = T.alloc_var(accum)

            for l_step in T.serial(T.ceildiv(LANES, BV)):
                l_idx = l_step * BV + tid
                if l_idx < LANES:
                    tab_sh[l_idx] = 0.0
            T.sync_threads()

            if tid == 0:
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = Logits[t, i] * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = Logits[t, HC + i] * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = Logits[t, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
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

                for i in T.serial(HC):
                    tab_sh[i] = pre_loc[i]
                    tab_sh[SLAB + i] = post_loc[i]
                    for j in T.serial(HC):
                        tab_sh[(2 + i) * SLAB + j] = m[i, j]
            T.sync_threads()

            if bx == 0:
                for l_step in T.serial(T.ceildiv(LANES, BV)):
                    l_idx = l_step * BV + tid
                    if l_idx < LANES:
                        Table[0, t, l_idx] = tab_sh[l_idx]

            if col < W:
                c_acc = 0.0
                for i in T.serial(HC):
                    c_acc = c_acc + tab_sh[i] * T.Cast(accum, Streams[t, i, col])
                Collapsed[t, col] = T.Cast(ts, c_acc)

    return mhc_decode_read_gen


def make_mhc_decode_sinkhorn_prim_func(
    *,
    hc: int,
    n_iters: int,
    eps: float,
):
    """Build 1-thread-per-token Sinkhorn-Knopp gate-table ``@T.prim_func`` for large decode batches.

    Launches ``ceildiv(N, 128)`` CTAs with 128 active threads per CTA (zero SMEM,
    zero barriers), paired with ``make_mhc_prefill_collapse_prim_func`` for ``N >= 64``.
    """
    accum = "float32"
    HC = int(hc)
    MIX = HC * (HC + 2)
    ITERS = int(n_iters)
    eps_f = float(eps)
    SLAB, LANES = gate_table_layout(HC)
    THREADS = 128
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_decode_sinkhorn(
        Logits: T.Tensor((N, MIX), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        Table: T.Tensor((1, N, LANES), accum),
    ):
        with T.Kernel(T.ceildiv(N, THREADS), threads=THREADS) as (bx,):
            tid = T.get_thread_binding(0)
            t = bx * THREADS + tid

            pre_loc = T.alloc_local((HC,), accum)
            post_loc = T.alloc_local((HC,), accum)
            m = T.alloc_local((HC, HC), accum)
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

            if t < N:
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.serial(HC):
                    z_val = Logits[t, i] * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    pre_loc[i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = Logits[t, HC + i] * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    post_loc[i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = Logits[t, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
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

                if LANES != MIX:
                    for l_i in T.serial(LANES):
                        Table[0, t, l_i] = 0.0

                for i in T.serial(HC):
                    Table[0, t, i] = pre_loc[i]
                    Table[0, t, SLAB + i] = post_loc[i]
                    for j in T.serial(HC):
                        Table[0, t, (2 + i) * SLAB + j] = m[i, j]

    return mhc_decode_sinkhorn


def make_mhc_collapse_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build pure zero-barrier 128-bit streaming stream-collapse ``@T.prim_func`` (shared by decode & prefill).

    Reads pre-computed ``pre`` gates directly from ``Table[t, 0..HC-1]`` (L1 broadcast),
    performs 128-bit ``LDG.E.128``/``STG.E.128`` collapse with zero shared memory and zero
    ``T.sync_threads()`` barriers.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HC = int(hc)
    W = int(width)
    _, LANES = gate_table_layout(HC)
    VEC, WV, BV = _stream_vec_layout_local(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_collapse_vec(
            Table: T.Tensor((N, LANES), accum),
            Streams: T.Tensor((N, HC, WV, VEC), ts),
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

                pre0 = Table[t, 0]
                if HC >= 2:
                    pre1 = Table[t, 1]
                if HC >= 3:
                    pre2 = Table[t, 2]
                if HC >= 4:
                    pre3 = Table[t, 3]

                T.copy(Streams[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(Streams[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(Streams[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(Streams[t, 3, v0 : v0 + BV, :], x3_f)

                if HC == 1:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(ts, pre0 * T.Cast(accum, x0_f[r, e]))
                elif HC == 2:
                    for r, e in T.Parallel(BV, VEC):
                        out_f[r, e] = T.Cast(
                            ts,
                            pre0 * T.Cast(accum, x0_f[r, e]) + pre1 * T.Cast(accum, x1_f[r, e]),
                        )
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

        return mhc_collapse_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_collapse_gen(
        Table: T.Tensor((N, LANES), accum),
        Streams: T.Tensor((N, HC, W), ts),
        Collapsed: T.Tensor((N, W), ts),
    ):
        with T.Kernel(N, T.ceildiv(W, BV), threads=BV) as (t, bx):
            tid = T.get_thread_binding(0)
            col = bx * BV + tid
            c_acc = T.alloc_var(accum)
            if col < W:
                c_acc = 0.0
                for i in T.serial(HC):
                    c_acc = c_acc + Table[t, i] * T.Cast(accum, Streams[t, i, col])
                Collapsed[t, col] = T.Cast(ts, c_acc)

    return mhc_collapse_gen


def make_mhc_decode_write_prim_func(
    *,
    hc: int,
    width: int,
    dtype,
):
    """Build single-launch 128-bit gate-table residual write ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        Vectorized path (``VEC >= 2`` and ``1 <= HC <= 4``):
            Inputs: ``Streams [N, HC, WV, VEC]``, ``Out [N, WV, VEC]``,
                ``Table [S_SPLITS, N, LANES]`` (f32).
            Output: ``NewStreams [N, HC, WV, VEC]``.
        General scalar path:
            Inputs: ``Streams [N, HC, W]``, ``Out [N, W]``, ``Table [S_SPLITS, N, LANES]``.
            Output: ``NewStreams [N, HC, W]``.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    IS_F32 = ts == accum
    HC = int(hc)
    W = int(width)
    SLAB, LANES = gate_table_layout(HC)
    VEC, WV, BV = _stream_vec_layout_local(W, HC, dtype)
    N = tilelang_dynamic("N", "int32")
    S_SPLITS = tilelang_dynamic("S_SPLITS", "int32")

    if BV > 0:

        @T.prim_func
        def mhc_decode_write_vec(
            Streams: T.Tensor((N, HC, WV, VEC), ts),
            Out: T.Tensor((N, WV, VEC), ts),
            Table: T.Tensor((S_SPLITS, N, LANES), accum),
            NewStreams: T.Tensor((N, HC, WV, VEC), ts),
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
                T.copy(Streams[t, 0, v0 : v0 + BV, :], x0_f)
                if HC >= 2:
                    T.copy(Streams[t, 1, v0 : v0 + BV, :], x1_f)
                if HC >= 3:
                    T.copy(Streams[t, 2, v0 : v0 + BV, :], x2_f)
                if HC >= 4:
                    T.copy(Streams[t, 3, v0 : v0 + BV, :], x3_f)

                for target_i in T.serial(HC):
                    if IS_F32:
                        p_q = Table[0, t, SLAB + target_i]
                        c0_q = Table[0, t, 2 * SLAB + target_i]
                        if HC >= 2:
                            c1_q = Table[0, t, 3 * SLAB + target_i]
                        if HC >= 3:
                            c2_q = Table[0, t, 4 * SLAB + target_i]
                        if HC >= 4:
                            c3_q = Table[0, t, 5 * SLAB + target_i]
                    else:
                        p_q = T.Cast(accum, T.Cast(ts, Table[0, t, SLAB + target_i]))
                        c0_q = T.Cast(accum, T.Cast(ts, Table[0, t, 2 * SLAB + target_i]))
                        if HC >= 2:
                            c1_q = T.Cast(accum, T.Cast(ts, Table[0, t, 3 * SLAB + target_i]))
                        if HC >= 3:
                            c2_q = T.Cast(accum, T.Cast(ts, Table[0, t, 4 * SLAB + target_i]))
                        if HC >= 4:
                            c3_q = T.Cast(accum, T.Cast(ts, Table[0, t, 5 * SLAB + target_i]))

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

                    T.copy(out_f, NewStreams[t, target_i, v0 : v0 + BV, :])

        return mhc_decode_write_vec

    BV = 128 if W >= 128 else 64

    @T.prim_func
    def mhc_decode_write_gen(
        Streams: T.Tensor((N, HC, W), ts),
        Out: T.Tensor((N, W), ts),
        Table: T.Tensor((S_SPLITS, N, LANES), accum),
        NewStreams: T.Tensor((N, HC, W), ts),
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
                    x_loc[j] = T.Cast(accum, Streams[t, j, col])
                for target_i in T.serial(HC):
                    if IS_F32:
                        p_q = Table[0, t, SLAB + target_i]
                    else:
                        p_q = T.Cast(accum, T.Cast(ts, Table[0, t, SLAB + target_i]))
                    acc_v = 0.0
                    for j in T.serial(HC):
                        if IS_F32:
                            c_q = Table[0, t, (2 + j) * SLAB + target_i]
                        else:
                            c_q = T.Cast(accum, T.Cast(ts, Table[0, t, (2 + j) * SLAB + target_i]))
                        acc_v = acc_v + c_q * x_loc[j]
                    out_v = p_q * o_val
                    if IS_F32:
                        NewStreams[t, target_i, col] = out_v + acc_v
                    else:
                        NewStreams[t, target_i, col] = T.Cast(
                            ts, T.Cast(accum, T.Cast(ts, out_v)) + T.Cast(accum, T.Cast(ts, acc_v))
                        )

    return mhc_decode_write_gen


__all__ = (
    "_stream_vec_layout_local",
    "make_mhc_collapse_prim_func",
    "make_mhc_decode_read_prim_func",
    "make_mhc_decode_sinkhorn_prim_func",
    "make_mhc_decode_write_prim_func",
)
