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

"""Active-tile Tensor-Core TileLang prim_funcs for grouped matmul v3.

Extends the shared active-tile grouped GEMM in :mod:`.._grouped_matmul_kernel`
with optional per-block weight scaling (``rhs_scale``) and per-group output bias
(``rhs_bias``). All five kernels consume the compact schedule buffers produced
by :func:`~ejkernel.kernels._tilelang._grouped_matmul_kernel.make_schedule_prim_func`:

* :func:`make_fwd_prim_func` — active-tile forward GEMM with optional scale,
  bias, and existing-output accumulation.
* :func:`make_lhs_bwd_prim_func` — active-tile Tensor-Core ``dLhs`` with
  ``rhs_scale`` support.
* :func:`make_rhs_bwd_prim_func` — Tensor-Core ``dRhs`` with epilogue
  ``rhs_scale`` multiplication (zero overhead inside the pipelined M-loop).
* :func:`make_scale_bwd_prim_func` — active-range ``dScale`` over
  ``[GroupStarts[g], GroupEnds[g])``.
* :func:`make_bias_bwd_prim_func` — active-range ``dBias`` over
  ``[GroupStarts[g], GroupEnds[g])``.
"""

import tilelang.language as T

from .._grouped_matmul_kernel import _dtype_str, _max_m_tiles


def make_fwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    block_m: int,
    block_n: int,
    block_k: int,
    transpose_rhs: bool,
    has_scale: bool,
    has_bias: bool,
    has_existing_out: bool,
    dtype,
    out_dtype,
    scale_dtype,
    bias_dtype,
    existing_dtype,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build the active-tile grouped matmul v3 forward ``@T.prim_func``.

    Grid: ``(MAX_TILES, ceildiv(n, block_n))`` with ``T.use_swizzle(10)``.
    When ``has_scale=False``, both ``Lhs`` and ``Rhs`` stage via hardware
    ``T.copy`` into swizzled SMEM with ``T.gemm(..., transpose_B=transpose_rhs)``.
    When ``has_scale=True``, ``Lhs`` stages via ``T.copy`` while ``Ws`` applies
    per-block ``RhsScale`` before ``T.gemm(Xs, Ws, C)``.
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    out_ts = _dtype_str(out_dtype)
    scale_ts = _dtype_str(scale_dtype)
    bias_ts = _dtype_str(bias_dtype)
    existing_ts = _dtype_str(existing_dtype)
    accum = "float32"
    M, N, K = int(m), int(n), int(k)
    G, NB = int(num_groups), int(num_scale_blocks)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    scale_block = K // NB
    k_tiles = (K + BK - 1) // BK

    if not has_scale:
        if transpose_rhs:

            @T.prim_func
            def gmmv3_fwd_noscale_t(
                Lhs: T.Tensor((M, K), ts),
                Rhs: T.Tensor((G, N, K), ts),
                TileGroup: T.Tensor((MAX_TILES,), "int32"),
                TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
                RhsBias: T.Tensor((G, 1, N), bias_ts),
                ExistingOut: T.Tensor((M, N), existing_ts),
                Y: T.Tensor((M, N), out_ts),
            ):
                with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                    T.use_swizzle(panel_size=10)
                    Xs = T.alloc_shared((BM, BK), ts)
                    Ws = T.alloc_shared((BN, BK), ts)
                    C = T.alloc_fragment((BM, BN), accum)
                    _scale_ref = T.alloc_fragment((1,), scale_ts)
                    _bias_ref = T.alloc_fragment((1,), bias_ts)
                    _ext_ref = T.alloc_fragment((1,), existing_ts)
                    _scale_ref[0] = RhsScale[0, 0, 0, 0]
                    _bias_ref[0] = RhsBias[0, 0, 0]
                    _ext_ref[0] = ExistingOut[0, 0]
                    T.annotate_layout({Xs: make_swizzled_layout(Xs), Ws: make_swizzled_layout(Ws)})

                    g = TileGroup[bx]
                    row_start = TileRowStart[bx]
                    row_cnt = TileRowCount[bx]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    num_k_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), k_tiles, 0)

                    T.clear(C)
                    for k_iter in T.serial(num_k_tiles):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, k_iter * BK : (k_iter + 1) * BK], Ws)
                        T.gemm(Xs, Ws, C, transpose_B=True)

                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                            if g >= 0:
                                val = C[i, j]
                                if has_bias:
                                    val = val + T.Cast(accum, RhsBias[safe_g, 0, n_idx])
                                if has_existing_out:
                                    val = val + T.Cast(accum, ExistingOut[m_idx, n_idx])
                                Y[m_idx, n_idx] = T.Cast(out_ts, val)
                            elif g == -2:
                                if has_existing_out:
                                    Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])
                                else:
                                    Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

            return gmmv3_fwd_noscale_t

        @T.prim_func
        def gmmv3_fwd_noscale(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, K, N), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
            RhsBias: T.Tensor((G, 1, N), bias_ts),
            ExistingOut: T.Tensor((M, N), existing_ts),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((BK, BN), ts)
                C = T.alloc_fragment((BM, BN), accum)
                _scale_ref = T.alloc_fragment((1,), scale_ts)
                _bias_ref = T.alloc_fragment((1,), bias_ts)
                _ext_ref = T.alloc_fragment((1,), existing_ts)
                _scale_ref[0] = RhsScale[0, 0, 0, 0]
                _bias_ref[0] = RhsBias[0, 0, 0]
                _ext_ref[0] = ExistingOut[0, 0]
                T.annotate_layout({Xs: make_swizzled_layout(Xs), Ws: make_swizzled_layout(Ws)})

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                num_k_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), k_tiles, 0)

                T.clear(C)
                for k_iter in T.serial(num_k_tiles):
                    T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                    T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, by * BN : (by + 1) * BN], Ws)
                    T.gemm(Xs, Ws, C)

                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                        if g >= 0:
                            val = C[i, j]
                            if has_bias:
                                val = val + T.Cast(accum, RhsBias[safe_g, 0, n_idx])
                            if has_existing_out:
                                val = val + T.Cast(accum, ExistingOut[m_idx, n_idx])
                            Y[m_idx, n_idx] = T.Cast(out_ts, val)
                        elif g == -2:
                            if has_existing_out:
                                Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])
                            else:
                                Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

        return gmmv3_fwd_noscale

    if transpose_rhs:

        @T.prim_func
        def gmmv3_fwd_scale_t(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, N, K), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
            RhsBias: T.Tensor((G, 1, N), bias_ts),
            ExistingOut: T.Tensor((M, N), existing_ts),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((BK, BN), ts)
                C = T.alloc_fragment((BM, BN), accum)
                _bias_ref = T.alloc_fragment((1,), bias_ts)
                _ext_ref = T.alloc_fragment((1,), existing_ts)
                _bias_ref[0] = RhsBias[0, 0, 0]
                _ext_ref[0] = ExistingOut[0, 0]
                T.annotate_layout({Xs: make_swizzled_layout(Xs), Ws: make_swizzled_layout(Ws)})

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                num_k_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), k_tiles, 0)

                T.clear(C)
                for k_iter in T.serial(num_k_tiles):
                    T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                    for kk, j in T.Parallel(BK, BN):
                        k_idx = k_iter * BK + kk
                        n_idx = by * BN + j
                        safe_k = T.min(k_idx, K - 1)
                        safe_n = T.min(n_idx, N - 1)
                        scale_idx = safe_k // scale_block
                        w_val = T.Cast(accum, Rhs[safe_g, safe_n, safe_k]) * T.Cast(
                            accum, RhsScale[safe_g, scale_idx, 0, safe_n]
                        )
                        Ws[kk, j] = T.if_then_else((k_idx < K) & (n_idx < N), T.Cast(ts, w_val), T.Cast(ts, 0.0))
                    T.gemm(Xs, Ws, C)

                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                        if g >= 0:
                            val = C[i, j]
                            if has_bias:
                                val = val + T.Cast(accum, RhsBias[safe_g, 0, n_idx])
                            if has_existing_out:
                                val = val + T.Cast(accum, ExistingOut[m_idx, n_idx])
                            Y[m_idx, n_idx] = T.Cast(out_ts, val)
                        elif g == -2:
                            if has_existing_out:
                                Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])
                            else:
                                Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

        return gmmv3_fwd_scale_t

    @T.prim_func
    def gmmv3_fwd_scale(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, K, N), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
        RhsBias: T.Tensor((G, 1, N), bias_ts),
        ExistingOut: T.Tensor((M, N), existing_ts),
        Y: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=10)
            Xs = T.alloc_shared((BM, BK), ts)
            Ws = T.alloc_shared((BK, BN), ts)
            C = T.alloc_fragment((BM, BN), accum)
            _bias_ref = T.alloc_fragment((1,), bias_ts)
            _ext_ref = T.alloc_fragment((1,), existing_ts)
            _bias_ref[0] = RhsBias[0, 0, 0]
            _ext_ref[0] = ExistingOut[0, 0]
            T.annotate_layout({Xs: make_swizzled_layout(Xs), Ws: make_swizzled_layout(Ws)})

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            safe_g = T.if_then_else(g >= 0, g, 0)
            safe_row = T.if_then_else(g >= 0, row_start, 0)
            num_k_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), k_tiles, 0)

            T.clear(C)
            for k_iter in T.serial(num_k_tiles):
                T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                for kk, j in T.Parallel(BK, BN):
                    k_idx = k_iter * BK + kk
                    n_idx = by * BN + j
                    safe_k = T.min(k_idx, K - 1)
                    safe_n = T.min(n_idx, N - 1)
                    scale_idx = safe_k // scale_block
                    w_val = T.Cast(accum, Rhs[safe_g, safe_k, safe_n]) * T.Cast(
                        accum, RhsScale[safe_g, scale_idx, 0, safe_n]
                    )
                    Ws[kk, j] = T.if_then_else((k_idx < K) & (n_idx < N), T.Cast(ts, w_val), T.Cast(ts, 0.0))
                T.gemm(Xs, Ws, C)

            for i, j in T.Parallel(BM, BN):
                m_idx = row_start + i
                n_idx = by * BN + j
                if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                    if g >= 0:
                        val = C[i, j]
                        if has_bias:
                            val = val + T.Cast(accum, RhsBias[safe_g, 0, n_idx])
                        if has_existing_out:
                            val = val + T.Cast(accum, ExistingOut[m_idx, n_idx])
                        Y[m_idx, n_idx] = T.Cast(out_ts, val)
                    elif g == -2:
                        if has_existing_out:
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])
                        else:
                            Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmmv3_fwd_scale


def make_lhs_bwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    block_m: int,
    block_k: int,
    block_n: int,
    transpose_rhs: bool,
    dtype,
    scale_dtype,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build the active-tile Tensor-Core scaled ``dLhs`` backward ``@T.prim_func``.

    Computes ``dLhs[g_rows] = dY[g_rows] @ (Rhs[g] * Scale[g])^T`` over grid
    ``(MAX_TILES, ceildiv(k, block_k))`` with ``T.use_swizzle(10)`` and
    Tensor-Core ``T.gemm(dYs, Ws, C)``.
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    scale_ts = _dtype_str(scale_dtype)
    accum = "float32"
    M, N, K = int(m), int(n), int(k)
    G, NB = int(num_groups), int(num_scale_blocks)
    BM, BK, BN = int(block_m), int(block_k), int(block_n)
    MAX_TILES = _max_m_tiles(M, BM, G)
    scale_block = K // NB
    n_tiles = (N + BN - 1) // BN

    if transpose_rhs:

        @T.prim_func
        def gmmv3_lhs_bwd_t(
            dY: T.Tensor((M, N), ts),
            Rhs: T.Tensor((G, N, K), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
            dLhs: T.Tensor((M, K), ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(K, BK), threads=threads) as (bx, kx):
                T.use_swizzle(panel_size=10)
                dYs = T.alloc_shared((BM, BN), ts)
                Ws = T.alloc_shared((BN, BK), ts)
                C = T.alloc_fragment((BM, BK), accum)
                T.annotate_layout({dYs: make_swizzled_layout(dYs), Ws: make_swizzled_layout(Ws)})

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                num_n_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), n_tiles, 0)

                T.clear(C)
                for n_iter in T.serial(num_n_tiles):
                    T.copy(dY[safe_row : safe_row + BM, n_iter * BN : (n_iter + 1) * BN], dYs)
                    for nj, kk in T.Parallel(BN, BK):
                        n_idx = n_iter * BN + nj
                        k_idx = kx * BK + kk
                        safe_n = T.min(n_idx, N - 1)
                        safe_k = T.min(k_idx, K - 1)
                        scale_idx = safe_k // scale_block
                        w_val = T.Cast(accum, Rhs[safe_g, safe_n, safe_k]) * T.Cast(
                            accum, RhsScale[safe_g, scale_idx, 0, safe_n]
                        )
                        Ws[nj, kk] = T.if_then_else((n_idx < N) & (k_idx < K), T.Cast(ts, w_val), T.Cast(ts, 0.0))
                    T.gemm(dYs, Ws, C)

                for i, kk in T.Parallel(BM, BK):
                    m_idx = row_start + i
                    k_idx = kx * BK + kk
                    if (i < row_cnt) & (m_idx < M) & (k_idx < K):
                        if g >= 0:
                            dLhs[m_idx, k_idx] = T.Cast(ts, C[i, kk])
                        elif g == -2:
                            dLhs[m_idx, k_idx] = T.Cast(ts, 0.0)

        return gmmv3_lhs_bwd_t

    @T.prim_func
    def gmmv3_lhs_bwd(
        dY: T.Tensor((M, N), ts),
        Rhs: T.Tensor((G, K, N), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
        dLhs: T.Tensor((M, K), ts),
    ):
        with T.Kernel(MAX_TILES, T.ceildiv(K, BK), threads=threads) as (bx, kx):
            T.use_swizzle(panel_size=10)
            dYs = T.alloc_shared((BM, BN), ts)
            Ws = T.alloc_shared((BN, BK), ts)
            C = T.alloc_fragment((BM, BK), accum)
            T.annotate_layout({dYs: make_swizzled_layout(dYs), Ws: make_swizzled_layout(Ws)})

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            safe_g = T.if_then_else(g >= 0, g, 0)
            safe_row = T.if_then_else(g >= 0, row_start, 0)
            num_n_tiles = T.if_then_else((g >= 0) & (row_cnt > 0), n_tiles, 0)

            T.clear(C)
            for n_iter in T.serial(num_n_tiles):
                T.copy(dY[safe_row : safe_row + BM, n_iter * BN : (n_iter + 1) * BN], dYs)
                for nj, kk in T.Parallel(BN, BK):
                    n_idx = n_iter * BN + nj
                    k_idx = kx * BK + kk
                    safe_n = T.min(n_idx, N - 1)
                    safe_k = T.min(k_idx, K - 1)
                    scale_idx = safe_k // scale_block
                    w_val = T.Cast(accum, Rhs[safe_g, safe_k, safe_n]) * T.Cast(
                        accum, RhsScale[safe_g, scale_idx, 0, safe_n]
                    )
                    Ws[nj, kk] = T.if_then_else((n_idx < N) & (k_idx < K), T.Cast(ts, w_val), T.Cast(ts, 0.0))
                T.gemm(dYs, Ws, C)

            for i, kk in T.Parallel(BM, BK):
                m_idx = row_start + i
                k_idx = kx * BK + kk
                if (i < row_cnt) & (m_idx < M) & (k_idx < K):
                    if g >= 0:
                        dLhs[m_idx, k_idx] = T.Cast(ts, C[i, kk])
                    elif g == -2:
                        dLhs[m_idx, k_idx] = T.Cast(ts, 0.0)

    return gmmv3_lhs_bwd


def make_rhs_bwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    block_m: int,
    block_k: int,
    block_n: int,
    transpose_rhs: bool,
    dtype,
    out_dtype,
    scale_dtype,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build the Tensor-Core scaled ``dRhs`` backward ``@T.prim_func``.

    Factors ``RhsScale[g, k // scale_block, 0, n]`` out of the M-reduction so
    the entire inner reduction runs as unscaled pipelined Tensor-Core
    ``T.gemm(..., transpose_A=True)``, multiplying by ``RhsScale`` once in the
    epilogue.
    """
    from tilelang.layout import make_swizzled_layout

    ts = _dtype_str(dtype)
    out_ts = _dtype_str(out_dtype)
    scale_ts = _dtype_str(scale_dtype)
    accum = "float32"
    M, N, K = int(m), int(n), int(k)
    G, NB = int(num_groups), int(num_scale_blocks)
    BM, BK, BN = int(block_m), int(block_k), int(block_n)
    scale_block = K // NB
    max_full_tiles = M // BM
    has_full_tiles = max_full_tiles > 0

    if transpose_rhs:
        if has_full_tiles:

            @T.prim_func
            def gmmv3_rhs_bwd_t(
                Lhs: T.Tensor((M, K), ts),
                dY: T.Tensor((M, N), ts),
                GroupStarts: T.Tensor((G,), "int32"),
                GroupEnds: T.Tensor((G,), "int32"),
                RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
                dRhs: T.Tensor((G, N, K), out_ts),
            ):
                with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=threads) as (nx, kx, gx):
                    T.use_swizzle(panel_size=10)
                    A_sh = T.alloc_shared((BM, BK), ts)
                    B_sh = T.alloc_shared((BM, BN), ts)
                    A_tail = T.alloc_shared((BM, BK), ts)
                    B_tail = T.alloc_shared((BM, BN), ts)
                    C_acc = T.alloc_fragment((BN, BK), accum)
                    T.annotate_layout(
                        {
                            A_sh: make_swizzled_layout(A_sh),
                            B_sh: make_swizzled_layout(B_sh),
                            A_tail: make_swizzled_layout(A_tail),
                            B_tail: make_swizzled_layout(B_tail),
                        }
                    )

                    g_start = GroupStarts[gx]
                    g_end = GroupEnds[gx]
                    g_len = T.max(0, g_end - g_start)
                    safe_g_start = T.min(g_start, M - 1)
                    full_m_tiles = g_len // BM
                    rem = g_len - full_m_tiles * BM

                    T.clear(C_acc)
                    for m_iter in T.serial(full_m_tiles):
                        T.copy(
                            Lhs[safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM, kx * BK : (kx + 1) * BK],
                            A_sh,
                        )
                        T.copy(
                            dY[safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM, nx * BN : (nx + 1) * BN],
                            B_sh,
                        )
                        T.gemm(B_sh, A_sh, C_acc, transpose_A=True)

                    for _t in T.serial(T.if_then_else(rem > 0, 1, 0)):
                        tail_row = safe_g_start + full_m_tiles * BM
                        for i, kk in T.Parallel(BM, BK):
                            r_idx = tail_row + i
                            k_idx = kx * BK + kk
                            A_tail[i, kk] = T.if_then_else(
                                (i < rem) & (r_idx < M) & (k_idx < K),
                                Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                                T.Cast(ts, 0.0),
                            )
                        for i, j in T.Parallel(BM, BN):
                            r_idx = tail_row + i
                            n_idx = nx * BN + j
                            B_tail[i, j] = T.if_then_else(
                                (i < rem) & (r_idx < M) & (n_idx < N),
                                dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                                T.Cast(ts, 0.0),
                            )
                        T.sync_threads()
                        T.gemm(B_tail, A_tail, C_acc, transpose_A=True)

                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        k_idx = kx * BK + ki
                        if (n_idx < N) & (k_idx < K):
                            s_val = T.Cast(accum, RhsScale[gx, k_idx // scale_block, 0, n_idx])
                            dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, C_acc[ni, ki] * s_val)

            return gmmv3_rhs_bwd_t

        @T.prim_func
        def gmmv3_rhs_bwd_t_small(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
            dRhs: T.Tensor((G, N, K), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=threads) as (nx, kx, gx):
                T.use_swizzle(panel_size=10)
                A_tail = T.alloc_shared((BM, BK), ts)
                B_tail = T.alloc_shared((BM, BN), ts)
                C_acc = T.alloc_fragment((BN, BK), accum)
                T.annotate_layout(
                    {
                        A_tail: make_swizzled_layout(A_tail),
                        B_tail: make_swizzled_layout(B_tail),
                    }
                )

                g_start = GroupStarts[gx]
                g_end = GroupEnds[gx]
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)

                T.clear(C_acc)
                for _t in T.serial(T.if_then_else(g_len > 0, 1, 0)):
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = safe_g_start + i
                        k_idx = kx * BK + kk
                        A_tail[i, kk] = T.if_then_else(
                            (i < g_len) & (r_idx < M) & (k_idx < K),
                            Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                            T.Cast(ts, 0.0),
                        )
                    for i, j in T.Parallel(BM, BN):
                        r_idx = safe_g_start + i
                        n_idx = nx * BN + j
                        B_tail[i, j] = T.if_then_else(
                            (i < g_len) & (r_idx < M) & (n_idx < N),
                            dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                            T.Cast(ts, 0.0),
                        )
                    T.sync_threads()
                    T.gemm(B_tail, A_tail, C_acc, transpose_A=True)

                for ni, ki in T.Parallel(BN, BK):
                    n_idx = nx * BN + ni
                    k_idx = kx * BK + ki
                    if (n_idx < N) & (k_idx < K):
                        s_val = T.Cast(accum, RhsScale[gx, k_idx // scale_block, 0, n_idx])
                        dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, C_acc[ni, ki] * s_val)

        return gmmv3_rhs_bwd_t_small

    if has_full_tiles:

        @T.prim_func
        def gmmv3_rhs_bwd(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
            dRhs: T.Tensor((G, K, N), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=threads) as (nx, kx, gx):
                T.use_swizzle(panel_size=10)
                A_sh = T.alloc_shared((BM, BK), ts)
                B_sh = T.alloc_shared((BM, BN), ts)
                A_tail = T.alloc_shared((BM, BK), ts)
                B_tail = T.alloc_shared((BM, BN), ts)
                C_acc = T.alloc_fragment((BK, BN), accum)
                T.annotate_layout(
                    {
                        A_sh: make_swizzled_layout(A_sh),
                        B_sh: make_swizzled_layout(B_sh),
                        A_tail: make_swizzled_layout(A_tail),
                        B_tail: make_swizzled_layout(B_tail),
                    }
                )

                g_start = GroupStarts[gx]
                g_end = GroupEnds[gx]
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)
                full_m_tiles = g_len // BM
                rem = g_len - full_m_tiles * BM

                T.clear(C_acc)
                for m_iter in T.serial(full_m_tiles):
                    T.copy(
                        Lhs[safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM, kx * BK : (kx + 1) * BK],
                        A_sh,
                    )
                    T.copy(
                        dY[safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM, nx * BN : (nx + 1) * BN],
                        B_sh,
                    )
                    T.gemm(A_sh, B_sh, C_acc, transpose_A=True)

                for _t in T.serial(T.if_then_else(rem > 0, 1, 0)):
                    tail_row = safe_g_start + full_m_tiles * BM
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = tail_row + i
                        k_idx = kx * BK + kk
                        A_tail[i, kk] = T.if_then_else(
                            (i < rem) & (r_idx < M) & (k_idx < K),
                            Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                            T.Cast(ts, 0.0),
                        )
                    for i, j in T.Parallel(BM, BN):
                        r_idx = tail_row + i
                        n_idx = nx * BN + j
                        B_tail[i, j] = T.if_then_else(
                            (i < rem) & (r_idx < M) & (n_idx < N),
                            dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                            T.Cast(ts, 0.0),
                        )
                    T.sync_threads()
                    T.gemm(A_tail, B_tail, C_acc, transpose_A=True)

                for ki, ni in T.Parallel(BK, BN):
                    k_idx = kx * BK + ki
                    n_idx = nx * BN + ni
                    if (k_idx < K) & (n_idx < N):
                        s_val = T.Cast(accum, RhsScale[gx, k_idx // scale_block, 0, n_idx])
                        dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, C_acc[ki, ni] * s_val)

        return gmmv3_rhs_bwd

    @T.prim_func
    def gmmv3_rhs_bwd_small(
        Lhs: T.Tensor((M, K), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        RhsScale: T.Tensor((G, NB, 1, N), scale_ts),
        dRhs: T.Tensor((G, K, N), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=threads) as (nx, kx, gx):
            T.use_swizzle(panel_size=10)
            A_tail = T.alloc_shared((BM, BK), ts)
            B_tail = T.alloc_shared((BM, BN), ts)
            C_acc = T.alloc_fragment((BK, BN), accum)
            T.annotate_layout(
                {
                    A_tail: make_swizzled_layout(A_tail),
                    B_tail: make_swizzled_layout(B_tail),
                }
            )

            g_start = GroupStarts[gx]
            g_end = GroupEnds[gx]
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)

            T.clear(C_acc)
            for _t in T.serial(T.if_then_else(g_len > 0, 1, 0)):
                for i, kk in T.Parallel(BM, BK):
                    r_idx = safe_g_start + i
                    k_idx = kx * BK + kk
                    A_tail[i, kk] = T.if_then_else(
                        (i < g_len) & (r_idx < M) & (k_idx < K),
                        Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                        T.Cast(ts, 0.0),
                    )
                for i, j in T.Parallel(BM, BN):
                    r_idx = safe_g_start + i
                    n_idx = nx * BN + j
                    B_tail[i, j] = T.if_then_else(
                        (i < g_len) & (r_idx < M) & (n_idx < N),
                        dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                        T.Cast(ts, 0.0),
                    )
                T.sync_threads()
                T.gemm(A_tail, B_tail, C_acc, transpose_A=True)

            for ki, ni in T.Parallel(BK, BN):
                k_idx = kx * BK + ki
                n_idx = nx * BN + ni
                if (k_idx < K) & (n_idx < N):
                    s_val = T.Cast(accum, RhsScale[gx, k_idx // scale_block, 0, n_idx])
                    dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, C_acc[ki, ni] * s_val)

    return gmmv3_rhs_bwd_small


def make_scale_bwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_scale_blocks: int,
    block_n: int,
    transpose_rhs: bool,
    dtype,
    scale_dtype,
    threads: int = 128,
):
    """Build the active-range ``rhs_scale`` gradient ``@T.prim_func``."""
    ts = _dtype_str(dtype)
    scale_ts = _dtype_str(scale_dtype)
    accum = "float32"
    M, N, K = int(m), int(n), int(k)
    G, NB, BN = int(num_groups), int(num_scale_blocks), int(block_n)
    scale_block = K // NB

    if transpose_rhs:

        @T.prim_func
        def gmmv3_scale_bwd_t(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, N, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            dScale: T.Tensor((G, NB, 1, N), scale_ts),
        ):
            with T.Kernel(G, NB, T.ceildiv(N, BN), threads=threads) as (gx, sb, nx):
                acc = T.alloc_fragment((BN,), accum)
                g_start = GroupStarts[gx]
                g_end = GroupEnds[gx]
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)

                for j in T.Parallel(BN):
                    acc[j] = 0.0

                for k_local in T.serial(scale_block):
                    k_idx = sb * scale_block + k_local
                    for mi in T.serial(g_len):
                        r_idx = safe_g_start + mi
                        for j in T.Parallel(BN):
                            n_idx = nx * BN + j
                            if (r_idx < M) & (k_idx < K) & (n_idx < N):
                                acc[j] = acc[j] + T.Cast(accum, Lhs[r_idx, k_idx]) * T.Cast(
                                    accum, dY[r_idx, n_idx]
                                ) * T.Cast(accum, Rhs[gx, n_idx, k_idx])

                for j in T.Parallel(BN):
                    n_idx = nx * BN + j
                    if n_idx < N:
                        dScale[gx, sb, 0, n_idx] = T.Cast(scale_ts, acc[j])

        return gmmv3_scale_bwd_t

    @T.prim_func
    def gmmv3_scale_bwd(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, K, N), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dScale: T.Tensor((G, NB, 1, N), scale_ts),
    ):
        with T.Kernel(G, NB, T.ceildiv(N, BN), threads=threads) as (gx, sb, nx):
            acc = T.alloc_fragment((BN,), accum)
            g_start = GroupStarts[gx]
            g_end = GroupEnds[gx]
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)

            for j in T.Parallel(BN):
                acc[j] = 0.0

            for k_local in T.serial(scale_block):
                k_idx = sb * scale_block + k_local
                for mi in T.serial(g_len):
                    r_idx = safe_g_start + mi
                    for j in T.Parallel(BN):
                        n_idx = nx * BN + j
                        if (r_idx < M) & (k_idx < K) & (n_idx < N):
                            acc[j] = acc[j] + T.Cast(accum, Lhs[r_idx, k_idx]) * T.Cast(
                                accum, dY[r_idx, n_idx]
                            ) * T.Cast(accum, Rhs[gx, k_idx, n_idx])

            for j in T.Parallel(BN):
                n_idx = nx * BN + j
                if n_idx < N:
                    dScale[gx, sb, 0, n_idx] = T.Cast(scale_ts, acc[j])

    return gmmv3_scale_bwd


def make_bias_bwd_prim_func(
    *,
    m: int,
    n: int,
    num_groups: int,
    block_n: int,
    dtype,
    bias_dtype,
    threads: int = 128,
):
    """Build the active-range ``rhs_bias`` gradient ``@T.prim_func``."""
    ts = _dtype_str(dtype)
    bias_ts = _dtype_str(bias_dtype)
    accum = "float32"
    M, N, G, BN = int(m), int(n), int(num_groups), int(block_n)

    @T.prim_func
    def gmmv3_bias_bwd(
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dBias: T.Tensor((G, 1, N), bias_ts),
    ):
        with T.Kernel(G, T.ceildiv(N, BN), threads=threads) as (gx, nx):
            acc = T.alloc_fragment((BN,), accum)
            g_start = GroupStarts[gx]
            g_end = GroupEnds[gx]
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)

            for j in T.Parallel(BN):
                acc[j] = 0.0

            for mi in T.serial(g_len):
                r_idx = safe_g_start + mi
                for j in T.Parallel(BN):
                    n_idx = nx * BN + j
                    if (r_idx < M) & (n_idx < N):
                        acc[j] = acc[j] + T.Cast(accum, dY[r_idx, n_idx])

            for j in T.Parallel(BN):
                n_idx = nx * BN + j
                if n_idx < N:
                    dBias[gx, 0, n_idx] = T.Cast(bias_ts, acc[j])

    return gmmv3_bias_bwd


__all__ = [
    "_dtype_str",
    "make_bias_bwd_prim_func",
    "make_fwd_prim_func",
    "make_lhs_bwd_prim_func",
    "make_rhs_bwd_prim_func",
    "make_scale_bwd_prim_func",
]
