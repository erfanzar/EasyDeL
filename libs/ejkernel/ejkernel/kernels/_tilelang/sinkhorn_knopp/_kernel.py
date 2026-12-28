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

"""TileLang ``@T.prim_func`` kernel for Sinkhorn-Knopp doubly-stochastic projection.

Replaces 39+ sequential un-fusible XLA reductions (for ``n_iters=20`` on small
``4x4`` mHC matrices, called twice per layer) with a single register-resident GPU
kernel launch using ``tilelang_dynamic`` on the flattened token/batch axis ``N``
so one compiled cubin serves all eSurge token buckets.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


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


def make_sinkhorn_knopp_fwd_prim_func(
    *,
    rows: int,
    cols: int,
    n_iters: int,
    eps: float,
    dtype,
    threads: int = 128,
):
    """Build single-launch register-resident Sinkhorn-Knopp ``@T.prim_func``.

    Grid: ``T.Kernel(T.ceildiv(N, threads), threads=threads)``.
    Each thread owns one ``[rows, cols]`` matrix in local registers (zero SMEM,
    zero barriers) and runs all ``n_iters`` alternating column/row normalizations
    matching ``_xla/sinkhorn_knopp`` verbatim.

    Buffer contract (``out_idx=None``):
        Inputs (0..0): ``(X [N, R, C],)``
        Output (0): ``Out [N, R, C]``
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
                for i in T.serial(R):
                    for j in T.serial(C):
                        m[i, j] = T.Cast(accum, X[idx, i, j])

                # Initial column normalization (axis -2)
                for j in T.serial(C):
                    s_acc = 0.0
                    for i in T.serial(R):
                        s_acc = s_acc + m[i, j]
                    den = s_acc + eps_f
                    for i in T.serial(R):
                        m[i, j] = m[i, j] / den

                # n_iters - 1 alternating row (axis -1) then column (axis -2) normalizations
                for _it in T.serial(ITERS - 1):
                    for i in T.serial(R):
                        s_acc = 0.0
                        for j in T.serial(C):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for j in T.serial(C):
                            m[i, j] = m[i, j] / den
                    for j in T.serial(C):
                        s_acc = 0.0
                        for i in T.serial(R):
                            s_acc = s_acc + m[i, j]
                        den = s_acc + eps_f
                        for i in T.serial(R):
                            m[i, j] = m[i, j] / den

                for i in T.serial(R):
                    for j in T.serial(C):
                        Out[idx, i, j] = T.Cast(ts, m[i, j])

    return sinkhorn_knopp_fwd


__all__ = ("make_sinkhorn_knopp_fwd_prim_func",)
