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

"""TileLang ``@T.prim_func`` forward & backward kernels for manifold hyper-connection coefficients.

Replaces separate gate scaling, sigmoid, softmax, and 20-iteration Sinkhorn-Knopp
launches in both forward AND reverse-mode backward with register-resident GPU
kernels using ``tilelang_dynamic`` on the flattened token axis ``N`` so one
compiled cubin serves all batch/sequence buckets.

Backward runs in two tiny deterministic kernels with zero atomics and zero
``dZ [N, MIX]`` HBM materialization:
1. :func:`make_mhc_coefficients_bwd_prim_func`: grid-strided ``NUM_CTAS = 296``
   CTAs compute exact reverse-mode through sigmoid, softmax, and all ``n_iters``
   Sinkhorn steps in bank-conflict-free SMEM/registers, write ``dLogits [N, MIX]``
   directly, and reduce CTA-local ``PartialBase [NUM_CTAS, MIX]`` and
   ``PartialScale [NUM_CTAS, 3]``.
2. :func:`make_mhc_coefficients_bwd_reduce_prim_func`: 1-CTA final reduction
   summing ``PartialBase`` and ``PartialScale`` into ``dBase [MIX]`` and
   ``dScale [3]``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

BWD_NUM_CTAS = 296
_SMEM_BUDGET_BYTES = 44 * 1024


def _choose_bwd_smem_config(hc_mult: int, n_iters: int) -> tuple[int, bool]:
    """Select ``(threads, use_smem)`` keeping Sinkhorn tape + reduction buffer under 44 KiB SMEM."""
    hc = int(hc_mult)
    dr_iters = max(1, int(n_iters) - 1)
    per_thread_bytes = (int(n_iters) * hc + dr_iters * hc + 1) * 4
    for th in (128, 64, 32):
        if th * per_thread_bytes <= _SMEM_BUDGET_BYTES:
            return th, True
    return 64, False


def _log2_pow2(n: int) -> int:
    steps = 0
    v = int(n)
    while v > 1:
        v >>= 1
        steps += 1
    return steps


def make_mhc_coefficients_fwd_prim_func(
    *,
    hc_mult: int,
    n_iters: int,
    eps: float,
    threads: int = 128,
):
    """Build single-launch register-resident ``mhc_coefficients`` forward ``@T.prim_func``.

    Grid: ``T.Kernel(T.ceildiv(N, threads), threads=threads)``.
    Each thread owns one token's ``[hc_mult, hc_mult]`` mixer in local registers
    (zero SMEM, zero barriers) and computes ``(pre, post, comb)`` in exact IEEE
    FP32 matching ``_xla/mhc_coefficients``.

    Buffer contract (``out_idx=None``):
        Inputs: ``Logits [N, MIX]``, ``Base [MIX]``, ``Scale [3]`` (float32).
        Outputs: ``Pre [N, HC]``, ``Post [N, HC]``, ``Comb [N, HC, HC]`` (float32).
    """
    accum = "float32"
    HC = int(hc_mult)
    MIX = HC * (HC + 2)
    ITERS = int(n_iters)
    eps_f = float(eps)
    N = tilelang_dynamic("N", "int32")

    @T.prim_func
    def mhc_coefficients_fwd(
        Logits: T.Tensor((N, MIX), accum),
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
                s0 = Scale[0]
                s1 = Scale[1]
                s2 = Scale[2]

                for i in T.unroll(HC):
                    z_val = Logits[idx, i] * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Pre[idx, i] = sig + eps_f

                for i in T.unroll(HC):
                    z_val = Logits[idx, HC + i] * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Post[idx, i] = 2.0 * sig

                for i in T.unroll(HC):
                    rmax = -T.infinity(accum)
                    for j in T.unroll(HC):
                        z_val = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.unroll(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.unroll(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                # Initial column normalization (axis -2)
                for j in T.unroll(HC):
                    s_acc = 0.0
                    for i in T.unroll(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.unroll(HC):
                        m[i, j] = m[i, j] / den

                # n_iters - 1 alternating row (axis -1) then column (axis -2) normalizations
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

    return mhc_coefficients_fwd


def make_mhc_coefficients_bwd_prim_func(
    *,
    hc_mult: int,
    n_iters: int,
    eps: float,
    num_ctas: int = BWD_NUM_CTAS,
):
    """Build Stage-1 analytic backward ``@T.prim_func`` for ``mhc_coefficients``.

    Uses a grid-strided loop over ``NUM_CTAS`` CTAs, computing exact FP32
    reverse-mode through sigmoid, softmax, and all ``n_iters`` Sinkhorn-Knopp
    iterations inside each thread, writing ``dLogits [N, MIX]`` directly and
    reducing CTA-local partial sums into ``PartialBase [NUM_CTAS, MIX]`` and
    ``PartialScale [NUM_CTAS, 3]`` with zero atomics.

    Buffer contract (``out_idx=None``):
        Inputs (0..5): ``Logits [N, MIX]``, ``Base [MIX]``, ``Scale [3]``,
            ``dPre [N, HC]``, ``dPost [N, HC]``, ``dComb [N, HC, HC]`` (float32).
        Outputs (6..8): ``dLogits [N, MIX]``, ``PartialBase [NUM_CTAS, MIX]``,
            ``PartialScale [NUM_CTAS, 3]`` (float32).
    """
    accum = "float32"
    HC = int(hc_mult)
    MIX = HC * (HC + 2)
    ITERS = int(n_iters)
    DR_ITERS = max(1, ITERS - 1)
    eps_f = float(eps)
    NUM_CTAS = int(num_ctas)
    THREADS, USE_SMEM = _choose_bwd_smem_config(HC, ITERS)
    STRIDE = NUM_CTAS * THREADS
    RED_STEPS = _log2_pow2(THREADS)
    HALF_T = THREADS // 2
    N = tilelang_dynamic("N", "int32")

    if USE_SMEM:

        @T.prim_func
        def mhc_coefficients_bwd_smem(
            Logits: T.Tensor((N, MIX), accum),
            Base: T.Tensor((MIX,), accum),
            Scale: T.Tensor((3,), accum),
            dPre: T.Tensor((N, HC), accum),
            dPost: T.Tensor((N, HC), accum),
            dComb: T.Tensor((N, HC, HC), accum),
            dLogits: T.Tensor((N, MIX), accum),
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

                s0 = T.alloc_var(accum)
                s1 = T.alloc_var(accum)
                s2 = T.alloc_var(accum)
                l_val = T.alloc_var(accum)
                z_val = T.alloc_var(accum)
                ez = T.alloc_var(accum)
                sig = T.alloc_var(accum)
                dz_val = T.alloc_var(accum)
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
                        # 1. Pre-gate sigmoid backward.
                        for i in T.unroll(HC):
                            l_val = Logits[idx, i]
                            z_val = l_val * s0 + Base[i]
                            ez = T.exp(-T.abs(z_val))
                            sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                            dz_val = dPre[idx, i] * sig * (1.0 - sig)
                            dLogits[idx, i] = dz_val * s0
                            acc_base[i] = acc_base[i] + dz_val
                            acc_s0 = acc_s0 + dz_val * l_val

                        # 2. Post-gate 2*sigmoid backward.
                        for i in T.unroll(HC):
                            l_val = Logits[idx, HC + i]
                            z_val = l_val * s1 + Base[HC + i]
                            ez = T.exp(-T.abs(z_val))
                            sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                            dz_val = 2.0 * dPost[idx, i] * sig * (1.0 - sig)
                            dLogits[idx, HC + i] = dz_val * s1
                            acc_base[HC + i] = acc_base[HC + i] + dz_val
                            acc_s1 = acc_s1 + dz_val * l_val

                        # 3. Comb softmax forward (keep exact p in registers) + Sinkhorn replay.
                        for i in T.unroll(HC):
                            rmax = -T.infinity(accum)
                            for j in T.unroll(HC):
                                z_val = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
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

                        # 4. Softmax backward + dLogits/dBase/dScale accumulation.
                        for i in T.unroll(HC):
                            dot_v = 0.0
                            for j in T.unroll(HC):
                                dot_v = dot_v + gm[i, j] * p[i, j]
                            for j in T.unroll(HC):
                                ch = 2 * HC + i * HC + j
                                l_val = Logits[idx, ch]
                                dz_val = p[i, j] * (gm[i, j] - dot_v)
                                dLogits[idx, ch] = dz_val * s2
                                acc_base[ch] = acc_base[ch] + dz_val
                                acc_s2 = acc_s2 + dz_val * l_val

                # CTA-wide deterministic reduction of PartialBase[bx, 0..MIX-1] and PartialScale[bx, 0..2].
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

        return mhc_coefficients_bwd_smem

    @T.prim_func
    def mhc_coefficients_bwd_local(
        Logits: T.Tensor((N, MIX), accum),
        Base: T.Tensor((MIX,), accum),
        Scale: T.Tensor((3,), accum),
        dPre: T.Tensor((N, HC), accum),
        dPost: T.Tensor((N, HC), accum),
        dComb: T.Tensor((N, HC, HC), accum),
        dLogits: T.Tensor((N, MIX), accum),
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

            s0 = T.alloc_var(accum)
            s1 = T.alloc_var(accum)
            s2 = T.alloc_var(accum)
            l_val = T.alloc_var(accum)
            z_val = T.alloc_var(accum)
            ez = T.alloc_var(accum)
            sig = T.alloc_var(accum)
            dz_val = T.alloc_var(accum)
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
                    for i in T.unroll(HC):
                        l_val = Logits[idx, i]
                        z_val = l_val * s0 + Base[i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        dz_val = dPre[idx, i] * sig * (1.0 - sig)
                        dLogits[idx, i] = dz_val * s0
                        acc_base[i] = acc_base[i] + dz_val
                        acc_s0 = acc_s0 + dz_val * l_val

                    for i in T.unroll(HC):
                        l_val = Logits[idx, HC + i]
                        z_val = l_val * s1 + Base[HC + i]
                        ez = T.exp(-T.abs(z_val))
                        sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                        dz_val = 2.0 * dPost[idx, i] * sig * (1.0 - sig)
                        dLogits[idx, HC + i] = dz_val * s1
                        acc_base[HC + i] = acc_base[HC + i] + dz_val
                        acc_s1 = acc_s1 + dz_val * l_val

                    for i in T.unroll(HC):
                        rmax = -T.infinity(accum)
                        for j in T.unroll(HC):
                            z_val = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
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
                            l_val = Logits[idx, ch]
                            dz_val = p[i, j] * (gm[i, j] - dot_v)
                            dLogits[idx, ch] = dz_val * s2
                            acc_base[ch] = acc_base[ch] + dz_val
                            acc_s2 = acc_s2 + dz_val * l_val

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

    return mhc_coefficients_bwd_local


def make_mhc_coefficients_bwd_reduce_prim_func(
    *,
    hc_mult: int,
    num_ctas: int = BWD_NUM_CTAS,
):
    """Build Stage-2 1-CTA reducer summing ``PartialBase`` & ``PartialScale`` into ``dBase`` & ``dScale``.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``PartialBase [NUM_CTAS, MIX]``, ``PartialScale [NUM_CTAS, 3]`` (float32).
        Outputs (2..3): ``dBase [MIX]``, ``dScale [3]`` (float32).
    """
    accum = "float32"
    HC = int(hc_mult)
    MIX = HC * (HC + 2)
    NUM_CTAS = int(num_ctas)
    TOTAL_COLS = MIX + 3
    THREADS = 32 if TOTAL_COLS <= 32 else (64 if TOTAL_COLS <= 64 else 128)
    QUADS = NUM_CTAS // 4
    REM = NUM_CTAS % 4

    @T.prim_func
    def mhc_coefficients_bwd_reduce(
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

    return mhc_coefficients_bwd_reduce


__all__ = (
    "BWD_NUM_CTAS",
    "make_mhc_coefficients_bwd_prim_func",
    "make_mhc_coefficients_bwd_reduce_prim_func",
    "make_mhc_coefficients_fwd_prim_func",
)
