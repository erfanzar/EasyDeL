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

"""TileLang ``@T.prim_func`` kernel for manifold hyper-connection coefficients.

Replaces separate gate scaling, sigmoid, softmax, and 20-iteration Sinkhorn-Knopp
launches with a single register-resident GPU kernel using ``tilelang_dynamic`` on
the flattened token axis ``N`` so one compiled cubin serves all eSurge buckets.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def make_mhc_coefficients_fwd_prim_func(
    *,
    hc_mult: int,
    n_iters: int,
    eps: float,
    threads: int = 128,
):
    """Build single-launch register-resident ``mhc_coefficients`` ``@T.prim_func``.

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

                for i in T.serial(HC):
                    z_val = Logits[idx, i] * s0 + Base[i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Pre[idx, i] = sig + eps_f

                for i in T.serial(HC):
                    z_val = Logits[idx, HC + i] * s1 + Base[HC + i]
                    ez = T.exp(-T.abs(z_val))
                    sig = T.if_then_else(z_val >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
                    Post[idx, i] = 2.0 * sig

                for i in T.serial(HC):
                    rmax = -T.infinity(accum)
                    for j in T.serial(HC):
                        z_val = Logits[idx, 2 * HC + i * HC + j] * s2 + Base[2 * HC + i * HC + j]
                        m[i, j] = z_val
                        rmax = T.max(rmax, z_val)
                    rsum = 0.0
                    for j in T.serial(HC):
                        z_val = T.exp(m[i, j] - rmax)
                        m[i, j] = z_val
                        rsum = rsum + z_val
                    for j in T.serial(HC):
                        m[i, j] = (m[i, j] / rsum) + eps_f

                # Initial column normalization (axis -2)
                for j in T.serial(HC):
                    s_acc = 0.0
                    for i in T.serial(HC):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(HC):
                        m[i, j] = m[i, j] / den

                # n_iters - 1 alternating row (axis -1) then column (axis -2) normalizations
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
                    for j in T.serial(HC):
                        Comb[idx, i, j] = m[i, j]

    return mhc_coefficients_fwd


__all__ = ("make_mhc_coefficients_fwd_prim_func",)
