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

"""Blackwell SM100/SM103 TMEM + tcgen05 TileLang kernels for grouped matmul.

Targets NVIDIA Blackwell (``sm_100`` .. ``sm_110``, including B200/GB200/B300)
using TileLang 0.1.9's native Tensor Memory (``T.alloc_tmem`` -> ``shared.tmem``)
and 5th-generation Tensor Core MMA (``GemmInst::kTCGEN5MMA``) with hardware
``mbarrier`` synchronization (``T.alloc_barrier(1)``, ``mbar=mbar[0]``) and
pure 2D/3D hardware TMA ``T.copy`` pipelines.

Why dedicated SM100 TMEM factories are required:
    In TileLang 0.1.9 (``src/op/gemm.cc``), ``GemmNode::allowTcgen5Mma`` requires
    the accumulator buffer to reside in ``shared.tmem`` (``T.alloc_tmem``), and
    ``TargetIsHopper`` is false on ``sm_100+``. Allocating ``C`` in
    ``local.fragment`` (``T.alloc_fragment``) silently falls back to Ampere SM80
    ``mma.sync.m16n8k16`` (~275 TF ceiling on B300). Exposing a single top-level
    pure-TMA ``T.Pipelined`` loop with ``C_tmem = T.alloc_tmem((BM, BN), "float32")``
    and ``T.gemm(..., clear_accum=(ko == 0), mbar=mbar[0])`` unlocks native
    ``tcgen05.mma`` (e.g. ``128x256x16``), ``ProducerConsumerWarpSpecialized``
    TMA overlap, zero K-loop register pressure, and L2 CTA swizzling.

Three ``@T.prim_func`` factories are provided:

* :func:`make_fwd_sm100_tmem_prim_func` - forward & ``dlhs`` grouped GEMM with
  top-level compile-time-constant pure-TMA ``T.Pipelined``, ``T.alloc_tmem``
  accumulator, ``T.use_swizzle(panel_size=16)`` L2 super-grouping, ``C_shared``
  hardware TMA store / coalesced epilogue, native ``transpose_rhs``, optional
  ``ExistingOut`` accumulation, and optional unary FP32 activation epilogues
  (``"relu2"``, ``"silu"``, ``"gelu"``).
* :func:`make_fwd_gated_sm100_tmem_prim_func` - fused dual-projection
  (``"swiglu"`` / ``"geglu"``) forward grouped GEMM keeping both gate and up
  accumulators in TMEM (``Cg_tmem`` + ``Cu_tmem``, 256 of 512 TMEM columns) with
  dedicated ``mbar_g`` / ``mbar_u`` barriers, ``T.use_swizzle(panel_size=16)``,
  spill-free single-fragment TMEM drain through bank-conflict-free swizzled FP32
  ``G_shared``, and 128-bit coalesced epilogue stores.
* :func:`make_rhs_bwd_sm100_tmem_prim_func` - weight-gradient (``drhs``) grouped
  GEMM over static 3D grid ``(cdiv(N, BN), cdiv(K, BK), G)`` with
  ``T.use_swizzle(panel_size=16)``, 3-4 stage pure-TMA ``T.Pipelined`` over full
  M-tiles, ``T.alloc_tmem`` ``128x256`` ``tcgen05.mma`` (`transpose_A=True`),
  native ``T.tcgen05_gemm`` tail accumulation directly into ``C_tmem``,
  ``C_shared`` hardware TMA store epilogue, and exact zero-write for empty
  experts.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local tensor shapes and dtypes at function-definition time.
    Contains zero ``ast.IfExp`` expressions anywhere in the module and never
    calls ``T.clear`` on ``shared.tmem`` buffers.
"""

import tilelang.language as T

from .._grouped_matmul_kernel import (
    _GATED_FUSE_ACTS,
    _GELU_A,
    _GELU_C,
    _NEG_LOG2E,
    _NEG_TWO_LOG2E,
    _dtype_str,
    _max_m_tiles,
    _normalize_fuse_act,
    _parse_fuse_act,
)


def _resolve_sm100_threads(tile_m: int, tile_n: int, *, num_accums: int = 1, requested: int = 128) -> int:
    """Return a warp-aligned SM100 consumer thread count (128 or 256).

    Defaults to ``128`` consumer threads (``__launch_bounds__(256, 1)`` with
    TileLang's 128-thread Blackwell TMA producer warpgroup), which beats
    ``256`` consumer threads on B300 ``128x256x64`` ``tcgen05`` GEMMs because
    the accumulator resides in TMEM throughout the K-loop and a single
    consumer warpgroup avoids cross-warpgroup epilogue synchronization.
    """
    _ = tile_m, tile_n, num_accums
    if int(requested) >= 256:
        return 256
    return 128


def make_fwd_sm100_tmem_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int = 128,
    block_n: int = 256,
    block_k: int = 64,
    dtype,
    out_dtype=None,
    existing_dtype=None,
    transpose_rhs: bool = False,
    has_existing_out: bool = False,
    fuse_act=None,
    threads: int = 128,
    num_stages: int = 4,
):
    """Build a Blackwell SM100 TMEM + ``tcgen05`` forward/``dlhs`` grouped GEMM ``@T.prim_func``.

    Uses a 2D grid ``(ceildiv(n, block_n), MAX_TILES)`` with
    ``T.use_swizzle(panel_size=16)`` so 16 consecutive M-tiles of the same
    expert share ``Rhs[g]`` and ``Lhs`` tiles in B300 L2 cache, exposes a
    single top-level compile-time-constant ``T.Pipelined(k_tiles, num_stages=stages)``
    loop on dense MoE workloads (``M >= 2 * G * BM``) with pure 2D/3D TMA
    ``T.copy`` and ``T.gemm(..., C_tmem, clear_accum=(ko == 0), mbar=mbar[0])``
    so ``ProducerConsumerWarpSpecialized`` and ``GemmInst::kTCGEN5MMA`` fire
    with zero runtime K-loop predication, and stages TMEM outputs through
    ``C_shared`` for hardware TMA stores on full tiles and 128-bit coalesced
    stores on partial boundary tiles.

    Args:
        m: Total number of input rows in ``Lhs``.
        n: Output feature width (columns of ``Y``).
        k: Contraction dimension (must be divisible by 16 for ``tcgen05``).
        num_groups: Number of expert groups in ``Rhs``.
        block_m: M tile size (64 or 128).
        block_n: N tile size (64, 128, or 256).
        block_k: K tile size (32 or 64; divisible by 16).
        dtype: Input activation/weight dtype (bfloat16 or float16).
        out_dtype: Output dtype (defaults to ``dtype``).
        existing_dtype: Dtype of ``ExistingOut`` when ``has_existing_out=True``.
        transpose_rhs: If ``True``, ``Rhs`` has shape ``(G, N, K)`` and uses
            ``transpose_B=True`` in ``T.gemm``.
        has_existing_out: If ``True``, accumulates ``ExistingOut`` in FP32.
        fuse_act: Optional unary activation (``None``, ``"relu2"``, ``"silu"``,
            or ``"gelu"``).
        threads: CTA thread count (normalized to 128 or 256).
        num_stages: TMA software pipeline depth (clamped to ``[1, k_tiles]``).

    Returns:
        Compiled-ready TileLang ``@T.prim_func`` with explicit input and output
        buffers (``out_idx=None`` TVM-FFI contract).
    """
    canonical_act = _normalize_fuse_act(fuse_act)
    if canonical_act in _GATED_FUSE_ACTS:
        return make_fwd_gated_sm100_tmem_prim_func(
            m=m,
            n_rhs=n,
            k=k,
            num_groups=num_groups,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            dtype=dtype,
            out_dtype=out_dtype,
            existing_dtype=existing_dtype,
            transpose_rhs=transpose_rhs,
            has_existing_out=has_existing_out,
            fuse_act=canonical_act,
            threads=threads,
            num_stages=num_stages,
        )

    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    resolved_ext_dtype = resolved_out_dtype
    if existing_dtype is not None:
        resolved_ext_dtype = existing_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    ext_ts = _dtype_str(resolved_ext_dtype)
    accum = "float32"

    M, N, K = int(m), int(n), int(k)
    G = int(num_groups)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    NUM_PID_N = (N + BN - 1) // BN
    k_tiles = (K + BK - 1) // BK
    stages = max(1, min(int(num_stages), k_tiles))
    in_bytes = 2
    if ts == "float32":
        in_bytes = 4
    out_bytes = 2
    if out_ts == "float32":
        out_bytes = 4
    cs_n_min = 64
    if out_bytes == 4:
        cs_n_min = 32
    if BN < cs_n_min:
        cs_n_min = BN
    min_c_sh_bytes = BM * cs_n_min * out_bytes
    while (BM * BK + BK * BN) * in_bytes * stages + min_c_sh_bytes > 208 * 1024 and stages > 1:
        stages -= 1
    pipe_bytes = (BM * BK + BK * BN) * in_bytes * stages
    cs_n = cs_n_min
    if pipe_bytes + BM * BN * out_bytes <= 208 * 1024:
        cs_n = BN
    elif BN >= 128 and pipe_bytes + BM * 128 * out_bytes <= 208 * 1024:
        cs_n = 128
    num_c_chunks = BN // cs_n
    eff_threads = _resolve_sm100_threads(BM, BN, num_accums=1, requested=threads)
    even_n = (N % BN) == 0
    use_const_k_tiles = (k_tiles == 1) or (M >= G * BM * 2)

    rhs_d1 = K
    rhs_d2 = N
    ws_d1 = BK
    ws_d2 = BN
    if transpose_rhs:
        rhs_d1 = N
        rhs_d2 = K
        ws_d1 = BN
        ws_d2 = BK

    use_relu2 = canonical_act == "relu2"
    use_silu = canonical_act == "silu"
    use_gelu = canonical_act == "gelu"
    has_unary_act = use_relu2 or use_silu or use_gelu
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if has_existing_out:

        @T.prim_func
        def gmm_fwd_sm100_tmem_ext(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, rhs_d1, rhs_d2), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            ExistingOut: T.Tensor((M, N), ext_ts),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
                T.use_swizzle(panel_size=16)
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((ws_d1, ws_d2), ts)
                C_shared = T.alloc_shared((BM, cs_n), out_ts)
                C_tmem = T.alloc_tmem((BM, BN), accum)
                C_local = T.alloc_fragment((BM, BN), accum)
                mbar = T.alloc_barrier(1)

                g_pre = TileGroup[bx]
                row_pre = TileRowStart[bx]
                safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
                safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

                if use_const_k_tiles:
                    for ko in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Ws)
                            T.gemm(Xs, Ws, C_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar[0])
                        else:
                            T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Ws)
                            T.gemm(Xs, Ws, C_tmem, clear_accum=(ko == 0), mbar=mbar[0])
                else:
                    eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                    for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Ws)
                            T.gemm(Xs, Ws, C_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar[0])
                        else:
                            T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Ws)
                            T.gemm(Xs, Ws, C_tmem, clear_accum=(ko == 0), mbar=mbar[0])

                T.copy(C_tmem, C_local)

                is_active_exact_v = T.alloc_var("int32")
                is_active_part_m_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
                is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N), 1, 0)
                is_active_part_m_v = T.if_then_else(
                    (g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N), 1, 0
                )
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                for _ae in T.serial(is_active_exact_v):
                    for cs in range(num_c_chunks):
                        col_lo = cs * cs_n
                        col_hi = col_lo + cs_n
                        if num_c_chunks == 1:
                            for i, j in T.Parallel(BM, BN):
                                m_idx = ep_row + i
                                n_idx = by * BN + j
                                raw_v = C_local[i, j]
                                if use_relu2:
                                    r = T.max(raw_v, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(raw_v))
                                    sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = raw_v * sig
                                elif use_gelu:
                                    inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                else:
                                    act_v = raw_v
                                C_shared[i, j] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))
                        else:
                            for i, j in T.Parallel(BM, BN):
                                if (j >= col_lo) & (j < col_hi):
                                    m_idx = ep_row + i
                                    n_idx = by * BN + j
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j - col_lo] = T.Cast(
                                        out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx])
                                    )
                        T.sync_threads()
                        T.copy(C_shared, Y[ep_row : ep_row + BM, by * BN + col_lo : by * BN + col_hi])
                        T.sync_threads()

                for _af in T.serial(is_active_part_m_v):
                    for cs in range(num_c_chunks):
                        col_lo = cs * cs_n
                        col_hi = col_lo + cs_n
                        if num_c_chunks == 1:
                            for i, j in T.Parallel(BM, BN):
                                if i < row_cnt:
                                    m_idx = ep_row + i
                                    n_idx = by * BN + j
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))
                        else:
                            for i, j in T.Parallel(BM, BN):
                                if (i < row_cnt) & (j >= col_lo) & (j < col_hi):
                                    m_idx = ep_row + i
                                    n_idx = by * BN + j
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j - col_lo] = T.Cast(
                                        out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx])
                                    )
                        T.sync_threads()
                        for i, j in T.Parallel(BM, cs_n):
                            if i < row_cnt:
                                Y[ep_row + i, by * BN + col_lo + j] = C_shared[i, j]
                        T.sync_threads()

                if not even_n:
                    for _ap in T.serial(is_active_part_v):
                        for cs in range(num_c_chunks):
                            col_lo = cs * cs_n
                            col_hi = col_lo + cs_n
                            if num_c_chunks == 1:
                                for i, j in T.Parallel(BM, BN):
                                    n_idx = by * BN + j
                                    if (i < row_cnt) & (n_idx < N):
                                        m_idx = ep_row + i
                                        raw_v = C_local[i, j]
                                        if use_relu2:
                                            r = T.max(raw_v, 0.0)
                                            act_v = r * r
                                        elif use_silu:
                                            e = T.exp2(neg_log2e * T.abs(raw_v))
                                            sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                            act_v = raw_v * sig
                                        elif use_gelu:
                                            inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                            z = T.exp2(neg_two_log2e * T.abs(inner))
                                            t = (1.0 - z) / (1.0 + z)
                                            tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                            act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                        else:
                                            act_v = raw_v
                                        C_shared[i, j] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    n_idx = by * BN + j
                                    if (i < row_cnt) & (n_idx < N) & (j >= col_lo) & (j < col_hi):
                                        m_idx = ep_row + i
                                        raw_v = C_local[i, j]
                                        if use_relu2:
                                            r = T.max(raw_v, 0.0)
                                            act_v = r * r
                                        elif use_silu:
                                            e = T.exp2(neg_log2e * T.abs(raw_v))
                                            sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                            act_v = raw_v * sig
                                        elif use_gelu:
                                            inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                            z = T.exp2(neg_two_log2e * T.abs(inner))
                                            t = (1.0 - z) / (1.0 + z)
                                            tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                            act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                        else:
                                            act_v = raw_v
                                        C_shared[i, j - col_lo] = T.Cast(
                                            out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx])
                                        )
                            T.sync_threads()
                            for i, j in T.Parallel(BM, cs_n):
                                n_idx = by * BN + col_lo + j
                                if (i < row_cnt) & (n_idx < N):
                                    Y[ep_row + i, n_idx] = C_shared[i, j]
                            T.sync_threads()

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

        return gmm_fwd_sm100_tmem_ext

    @T.prim_func
    def gmm_fwd_sm100_tmem(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, rhs_d1, rhs_d2), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        Y: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
            T.use_swizzle(panel_size=16)
            Xs = T.alloc_shared((BM, BK), ts)
            Ws = T.alloc_shared((ws_d1, ws_d2), ts)
            C_shared = T.alloc_shared((BM, cs_n), out_ts)
            C_tmem = T.alloc_tmem((BM, BN), accum)
            C_local = T.alloc_fragment((BM, BN), accum)
            mbar = T.alloc_barrier(1)

            g_pre = TileGroup[bx]
            row_pre = TileRowStart[bx]
            safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
            safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

            if use_const_k_tiles:
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Ws)
                        T.gemm(Xs, Ws, C_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar[0])
                    else:
                        T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Ws)
                        T.gemm(Xs, Ws, C_tmem, clear_accum=(ko == 0), mbar=mbar[0])
            else:
                eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Ws)
                        T.gemm(Xs, Ws, C_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar[0])
                    else:
                        T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Ws)
                        T.gemm(Xs, Ws, C_tmem, clear_accum=(ko == 0), mbar=mbar[0])

            T.copy(C_tmem, C_local)

            is_active_exact_v = T.alloc_var("int32")
            is_active_part_m_v = T.alloc_var("int32")
            is_active_part_v = T.alloc_var("int32")
            is_tail_v = T.alloc_var("int32")

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
            is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N), 1, 0)
            is_active_part_m_v = T.if_then_else((g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N), 1, 0)
            is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
            is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

            for _ae in T.serial(is_active_exact_v):
                if num_c_chunks == 1 and not has_unary_act:
                    for i, j in T.Parallel(BM, BN):
                        C_shared[i, j] = T.Cast(out_ts, C_local[i, j])
                    T.sync_threads()
                    T.copy(C_shared, Y[ep_row : ep_row + BM, by * BN : (by + 1) * BN])
                    T.sync_threads()
                else:
                    for cs in range(num_c_chunks):
                        col_lo = cs * cs_n
                        col_hi = col_lo + cs_n
                        if num_c_chunks == 1:
                            for i, j in T.Parallel(BM, BN):
                                raw_v = C_local[i, j]
                                if use_relu2:
                                    r = T.max(raw_v, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(raw_v))
                                    sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = raw_v * sig
                                elif use_gelu:
                                    inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                else:
                                    act_v = raw_v
                                C_shared[i, j] = T.Cast(out_ts, act_v)
                        else:
                            for i, j in T.Parallel(BM, BN):
                                if (j >= col_lo) & (j < col_hi):
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j - col_lo] = T.Cast(out_ts, act_v)
                        T.sync_threads()
                        T.copy(C_shared, Y[ep_row : ep_row + BM, by * BN + col_lo : by * BN + col_hi])
                        T.sync_threads()

            for _af in T.serial(is_active_part_m_v):
                for cs in range(num_c_chunks):
                    col_lo = cs * cs_n
                    col_hi = col_lo + cs_n
                    if num_c_chunks == 1:
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                raw_v = C_local[i, j]
                                if use_relu2:
                                    r = T.max(raw_v, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(raw_v))
                                    sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = raw_v * sig
                                elif use_gelu:
                                    inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                else:
                                    act_v = raw_v
                                C_shared[i, j] = T.Cast(out_ts, act_v)
                    else:
                        for i, j in T.Parallel(BM, BN):
                            if (i < row_cnt) & (j >= col_lo) & (j < col_hi):
                                raw_v = C_local[i, j]
                                if use_relu2:
                                    r = T.max(raw_v, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(raw_v))
                                    sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = raw_v * sig
                                elif use_gelu:
                                    inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                else:
                                    act_v = raw_v
                                C_shared[i, j - col_lo] = T.Cast(out_ts, act_v)
                    T.sync_threads()
                    for i, j in T.Parallel(BM, cs_n):
                        if i < row_cnt:
                            Y[ep_row + i, by * BN + col_lo + j] = C_shared[i, j]
                    T.sync_threads()

            if not even_n:
                for _ap in T.serial(is_active_part_v):
                    for cs in range(num_c_chunks):
                        col_lo = cs * cs_n
                        col_hi = col_lo + cs_n
                        if num_c_chunks == 1:
                            for i, j in T.Parallel(BM, BN):
                                n_idx = by * BN + j
                                if (i < row_cnt) & (n_idx < N):
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j] = T.Cast(out_ts, act_v)
                        else:
                            for i, j in T.Parallel(BM, BN):
                                n_idx = by * BN + j
                                if (i < row_cnt) & (n_idx < N) & (j >= col_lo) & (j < col_hi):
                                    raw_v = C_local[i, j]
                                    if use_relu2:
                                        r = T.max(raw_v, 0.0)
                                        act_v = r * r
                                    elif use_silu:
                                        e = T.exp2(neg_log2e * T.abs(raw_v))
                                        sig = T.if_then_else(raw_v >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = raw_v * sig
                                    elif use_gelu:
                                        inner = gelu_c * (raw_v + gelu_a * raw_v * raw_v * raw_v)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = 0.5 * raw_v * (1.0 + tanh_v)
                                    else:
                                        act_v = raw_v
                                    C_shared[i, j - col_lo] = T.Cast(out_ts, act_v)
                        T.sync_threads()
                        for i, j in T.Parallel(BM, cs_n):
                            n_idx = by * BN + col_lo + j
                            if (i < row_cnt) & (n_idx < N):
                                Y[ep_row + i, n_idx] = C_shared[i, j]
                        T.sync_threads()

            for _tail in T.serial(is_tail_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                        Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmm_fwd_sm100_tmem


def make_fwd_gated_sm100_tmem_prim_func(
    *,
    m: int,
    n_rhs: int,
    k: int,
    num_groups: int,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 64,
    dtype,
    out_dtype=None,
    existing_dtype=None,
    transpose_rhs: bool = False,
    has_existing_out: bool = False,
    fuse_act: str = "swiglu",
    threads: int = 128,
    num_stages: int = 3,
):
    """Build a Blackwell SM100 dual-TMEM fused SwiGLU/GeGLU forward grouped GEMM ``@T.prim_func``.

    Allocates ``Cg_tmem`` and ``Cu_tmem`` (``2 * BN <= 256`` TMEM columns = 50%
    TMEM) with independent ``mbar_g`` and ``mbar_u`` barriers so both gate and
    up projections execute via pure-TMA ``tcgen05.mma`` inside a single
    top-level ``T.Pipelined`` loop (compile-time ``k_tiles`` when
    ``M >= 2 * G * BM``) with ``T.use_swizzle(panel_size=16)``. Drains
    ``Cg_tmem`` and ``Cu_tmem`` sequentially through a SINGLE ``C_local (BM, BN)``
    fragment (128 regs/thr -> zero register spills!) bridged by bank-conflict-free
    swizzled FP32 ``G_shared`` for exact FP32 SwiGLU/GeGLU fusion and 128-bit
    coalesced global stores.

    Args:
        m: Total number of input rows in ``Lhs``.
        n_rhs: Full RHS feature width (``2 * n_out``; must be even with
            ``n_out % 8 == 0`` for 16-byte TMA alignment).
        k: Contraction dimension (divisible by 16).
        num_groups: Number of expert groups in ``Rhs``.
        block_m: M tile size (64 or 128).
        block_n: Output half-width N tile size (64 or 128).
        block_k: K tile size (32 or 64; divisible by 16).
        dtype: Input activation/weight dtype (bfloat16 or float16).
        out_dtype: Output dtype (defaults to ``dtype``).
        existing_dtype: Dtype of ``ExistingOut`` when ``has_existing_out=True``.
        transpose_rhs: If ``True``, ``Rhs`` has shape ``(G, 2 * n_out, K)``.
        has_existing_out: If ``True``, adds ``ExistingOut`` in FP32.
        fuse_act: Gated activation name (``"swiglu"`` or ``"geglu"``).
        threads: CTA thread count (normalized to 128 or 256).
        num_stages: TMA software pipeline depth (clamped to ``[1, k_tiles]``).

    Returns:
        Compiled-ready TileLang ``@T.prim_func``.
    """
    canonical_act, base_act, act_limit = _parse_fuse_act(fuse_act)
    if canonical_act not in _GATED_FUSE_ACTS:
        raise ValueError(
            f"make_fwd_gated_sm100_tmem_prim_func requires swiglu, geglu, or clamped_swiglu:<limit>, got {fuse_act!r}."
        )
    M, N_RHS, K = int(m), int(n_rhs), int(k)
    if (N_RHS % 2) != 0:
        raise ValueError(f"Gated fuse_act={canonical_act!r} requires even rhs width, got {N_RHS}.")
    N_OUT = N_RHS // 2

    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    resolved_ext_dtype = resolved_out_dtype
    if existing_dtype is not None:
        resolved_ext_dtype = existing_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    ext_ts = _dtype_str(resolved_ext_dtype)
    accum = "float32"

    G = int(num_groups)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    NUM_PID_N = (N_OUT + BN - 1) // BN
    k_tiles = (K + BK - 1) // BK
    in_bytes = 2
    if ts == "float32":
        in_bytes = 4
    g_sh_bytes = BM * BN * 4
    stages = max(1, min(int(num_stages), k_tiles))
    while (BM * BK + 2 * BK * BN) * in_bytes * stages + g_sh_bytes > 208 * 1024 and stages > 1:
        stages -= 1
    eff_threads = _resolve_sm100_threads(BM, BN, num_accums=2, requested=threads)
    even_n = (N_OUT % BN) == 0
    use_const_k_tiles = (k_tiles == 1) or (M >= G * BM * 2)

    rhs_d1 = K
    rhs_d2 = N_RHS
    ws_d1 = BK
    ws_d2 = BN
    if transpose_rhs:
        rhs_d1 = N_RHS
        rhs_d2 = K
        ws_d1 = BN
        ws_d2 = BK

    use_swiglu = base_act == "swiglu"
    use_clamped_swiglu = base_act == "clamped_swiglu"
    act_lim = 0.0
    if act_limit is not None:
        act_lim = float(act_limit)
    neg_act_lim = 0.0 - act_lim
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if has_existing_out:

        @T.prim_func
        def gmm_fwd_gated_sm100_tmem_ext(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, rhs_d1, rhs_d2), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            ExistingOut: T.Tensor((M, N_OUT), ext_ts),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
                T.use_swizzle(panel_size=16)
                Xs = T.alloc_shared((BM, BK), ts)
                Wg = T.alloc_shared((ws_d1, ws_d2), ts)
                Wu = T.alloc_shared((ws_d1, ws_d2), ts)
                G_shared = T.alloc_shared((BM, BN), accum)
                Cg_tmem = T.alloc_tmem((BM, BN), accum)
                Cu_tmem = T.alloc_tmem((BM, BN), accum)
                C_local = T.alloc_fragment((BM, BN), accum)
                mbar_g = T.alloc_barrier(1)
                mbar_u = T.alloc_barrier(1)

                g_pre = TileGroup[bx]
                row_pre = TileRowStart[bx]
                safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
                safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

                if use_const_k_tiles:
                    for ko in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                            T.copy(
                                Rhs[safe_g, N_OUT + by * BN : N_OUT + (by + 1) * BN, ko * BK : (ko + 1) * BK],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                        else:
                            T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                            T.copy(
                                Rhs[safe_g, ko * BK : (ko + 1) * BK, N_OUT + by * BN : N_OUT + (by + 1) * BN],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])
                else:
                    eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                    for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                            T.copy(
                                Rhs[safe_g, N_OUT + by * BN : N_OUT + (by + 1) * BN, ko * BK : (ko + 1) * BK],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                        else:
                            T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                            T.copy(
                                Rhs[safe_g, ko * BK : (ko + 1) * BK, N_OUT + by * BN : N_OUT + (by + 1) * BN],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])

                # Sequential single-fragment drain (128 regs/thr -> zero register spills)
                T.copy(Cg_tmem, C_local)
                for i, j in T.Parallel(BM, BN):
                    gv = C_local[i, j]
                    if use_swiglu:
                        e = T.exp2(neg_log2e * T.abs(gv))
                        sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                        act_g = gv * sig
                    elif use_clamped_swiglu:
                        gc = T.min(gv, act_lim)
                        e = T.exp2(neg_log2e * T.abs(gc))
                        sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                        act_g = gc * sig
                    else:
                        inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                        z = T.exp2(neg_two_log2e * T.abs(inner))
                        t = (1.0 - z) / (1.0 + z)
                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                        act_g = 0.5 * gv * (1.0 + tanh_v)
                    G_shared[i, (j + i) % BN] = act_g
                T.sync_threads()

                T.copy(Cu_tmem, C_local)
                for i, j in T.Parallel(BM, BN):
                    if use_clamped_swiglu:
                        uv = T.max(T.min(C_local[i, j], act_lim), neg_act_lim)
                        G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * uv
                    else:
                        G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * C_local[i, j]
                T.sync_threads()

                is_active_exact_v = T.alloc_var("int32")
                is_active_part_m_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
                is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N_OUT), 1, 0)
                is_active_part_m_v = T.if_then_else(
                    (g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N_OUT), 1, 0
                )
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                for _ae in T.serial(is_active_exact_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = ep_row + i
                        n_idx = by * BN + j
                        Y[m_idx, n_idx] = T.Cast(
                            out_ts,
                            G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                        )

                for _af in T.serial(is_active_part_m_v):
                    for i, j in T.Parallel(BM, BN):
                        if i < row_cnt:
                            m_idx = ep_row + i
                            n_idx = by * BN + j
                            Y[m_idx, n_idx] = T.Cast(
                                out_ts,
                                G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                            )

                if not even_n:
                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N_OUT):
                                m_idx = ep_row + i
                                Y[m_idx, n_idx] = T.Cast(
                                    out_ts,
                                    G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                                )

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

        return gmm_fwd_gated_sm100_tmem_ext

    @T.prim_func
    def gmm_fwd_gated_sm100_tmem(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, rhs_d1, rhs_d2), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        Y: T.Tensor((M, N_OUT), out_ts),
    ):
        with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
            T.use_swizzle(panel_size=16)
            Xs = T.alloc_shared((BM, BK), ts)
            Wg = T.alloc_shared((ws_d1, ws_d2), ts)
            Wu = T.alloc_shared((ws_d1, ws_d2), ts)
            G_shared = T.alloc_shared((BM, BN), accum)
            Cg_tmem = T.alloc_tmem((BM, BN), accum)
            Cu_tmem = T.alloc_tmem((BM, BN), accum)
            C_local = T.alloc_fragment((BM, BN), accum)
            mbar_g = T.alloc_barrier(1)
            mbar_u = T.alloc_barrier(1)

            g_pre = TileGroup[bx]
            row_pre = TileRowStart[bx]
            safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
            safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

            if use_const_k_tiles:
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                        T.copy(
                            Rhs[safe_g, N_OUT + by * BN : N_OUT + (by + 1) * BN, ko * BK : (ko + 1) * BK],
                            Wu,
                        )
                        T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                    else:
                        T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                        T.copy(
                            Rhs[safe_g, ko * BK : (ko + 1) * BK, N_OUT + by * BN : N_OUT + (by + 1) * BN],
                            Wu,
                        )
                        T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])
            else:
                eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                        T.copy(
                            Rhs[safe_g, N_OUT + by * BN : N_OUT + (by + 1) * BN, ko * BK : (ko + 1) * BK],
                            Wu,
                        )
                        T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                    else:
                        T.copy(Rhs[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                        T.copy(
                            Rhs[safe_g, ko * BK : (ko + 1) * BK, N_OUT + by * BN : N_OUT + (by + 1) * BN],
                            Wu,
                        )
                        T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])

            # Sequential single-fragment drain (128 regs/thr -> zero register spills)
            T.copy(Cg_tmem, C_local)
            for i, j in T.Parallel(BM, BN):
                gv = C_local[i, j]
                if use_swiglu:
                    e = T.exp2(neg_log2e * T.abs(gv))
                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    act_g = gv * sig
                elif use_clamped_swiglu:
                    gc = T.min(gv, act_lim)
                    e = T.exp2(neg_log2e * T.abs(gc))
                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    act_g = gc * sig
                else:
                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                    z = T.exp2(neg_two_log2e * T.abs(inner))
                    t = (1.0 - z) / (1.0 + z)
                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                    act_g = 0.5 * gv * (1.0 + tanh_v)
                G_shared[i, (j + i) % BN] = act_g
            T.sync_threads()

            T.copy(Cu_tmem, C_local)
            for i, j in T.Parallel(BM, BN):
                if use_clamped_swiglu:
                    uv = T.max(T.min(C_local[i, j], act_lim), neg_act_lim)
                    G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * uv
                else:
                    G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * C_local[i, j]
            T.sync_threads()

            is_active_exact_v = T.alloc_var("int32")
            is_active_part_m_v = T.alloc_var("int32")
            is_active_part_v = T.alloc_var("int32")
            is_tail_v = T.alloc_var("int32")

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
            is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N_OUT), 1, 0)
            is_active_part_m_v = T.if_then_else(
                (g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N_OUT), 1, 0
            )
            is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
            is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

            for _ae in T.serial(is_active_exact_v):
                for i, j in T.Parallel(BM, BN):
                    Y[ep_row + i, by * BN + j] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            for _af in T.serial(is_active_part_m_v):
                for i, j in T.Parallel(BM, BN):
                    if i < row_cnt:
                        Y[ep_row + i, by * BN + j] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            if not even_n:
                for _ap in T.serial(is_active_part_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N_OUT):
                            Y[ep_row + i, n_idx] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            for _tail in T.serial(is_tail_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                        Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmm_fwd_gated_sm100_tmem


def make_fwd_dual_gated_sm100_tmem_prim_func(
    *,
    m: int,
    n_out: int,
    k: int,
    num_groups: int,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 64,
    dtype,
    out_dtype=None,
    existing_dtype=None,
    transpose_rhs: bool = False,
    has_existing_out: bool = False,
    fuse_act: str = "swiglu",
    threads: int = 128,
    num_stages: int = 3,
):
    """Build Blackwell SM100 dual-TMEM fused gated grouped GEMM over separate ``(RhsGate, RhsUp)`` weights.

    Identical pure-TMA ``tcgen05.mma`` + single-fragment drain architecture as
    :func:`make_fwd_gated_sm100_tmem_prim_func`, but reads ``RhsGate [G, K, N_OUT]``
    and ``RhsUp [G, K, N_OUT]`` directly without concatenating weights in HBM.
    Supports ``"swiglu"``, ``"geglu"``, and ``"clamped_swiglu:<limit>"``.
    """
    canonical_act, base_act, act_limit = _parse_fuse_act(fuse_act)
    if canonical_act not in _GATED_FUSE_ACTS:
        raise ValueError(
            "make_fwd_dual_gated_sm100_tmem_prim_func requires swiglu, geglu, or clamped_swiglu:<limit>, "
            f"got {fuse_act!r}."
        )
    M, N_OUT, K = int(m), int(n_out), int(k)

    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    resolved_ext_dtype = resolved_out_dtype
    if existing_dtype is not None:
        resolved_ext_dtype = existing_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    ext_ts = _dtype_str(resolved_ext_dtype)
    accum = "float32"

    G = int(num_groups)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    NUM_PID_N = (N_OUT + BN - 1) // BN
    k_tiles = (K + BK - 1) // BK
    in_bytes = 2
    if ts == "float32":
        in_bytes = 4
    g_sh_bytes = BM * BN * 4
    stages = max(1, min(int(num_stages), k_tiles))
    while (BM * BK + 2 * BK * BN) * in_bytes * stages + g_sh_bytes > 208 * 1024 and stages > 1:
        stages -= 1
    eff_threads = _resolve_sm100_threads(BM, BN, num_accums=2, requested=threads)
    even_n = (N_OUT % BN) == 0
    use_const_k_tiles = (k_tiles == 1) or (M >= G * BM * 2)

    rhs_d1 = K
    rhs_d2 = N_OUT
    ws_d1 = BK
    ws_d2 = BN
    if transpose_rhs:
        rhs_d1 = N_OUT
        rhs_d2 = K
        ws_d1 = BN
        ws_d2 = BK

    use_swiglu = base_act == "swiglu"
    use_clamped_swiglu = base_act == "clamped_swiglu"
    act_lim = 0.0
    if act_limit is not None:
        act_lim = float(act_limit)
    neg_act_lim = 0.0 - act_lim
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if has_existing_out:

        @T.prim_func
        def gmm_fwd_dual_gated_sm100_tmem_ext(
            Lhs: T.Tensor((M, K), ts),
            RhsGate: T.Tensor((G, rhs_d1, rhs_d2), ts),
            RhsUp: T.Tensor((G, rhs_d1, rhs_d2), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            ExistingOut: T.Tensor((M, N_OUT), ext_ts),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
                T.use_swizzle(panel_size=16)
                Xs = T.alloc_shared((BM, BK), ts)
                Wg = T.alloc_shared((ws_d1, ws_d2), ts)
                Wu = T.alloc_shared((ws_d1, ws_d2), ts)
                G_shared = T.alloc_shared((BM, BN), accum)
                Cg_tmem = T.alloc_tmem((BM, BN), accum)
                Cu_tmem = T.alloc_tmem((BM, BN), accum)
                C_local = T.alloc_fragment((BM, BN), accum)
                mbar_g = T.alloc_barrier(1)
                mbar_u = T.alloc_barrier(1)

                g_pre = TileGroup[bx]
                row_pre = TileRowStart[bx]
                safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
                safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

                if use_const_k_tiles:
                    for ko in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(RhsGate[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                            T.copy(RhsUp[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wu)
                            T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                        else:
                            T.copy(RhsGate[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                            T.copy(RhsUp[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wu)
                            T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])
                else:
                    eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                    for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                        if transpose_rhs:
                            T.copy(RhsGate[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                            T.copy(RhsUp[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wu)
                            T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                        else:
                            T.copy(RhsGate[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                            T.copy(RhsUp[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wu)
                            T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                            T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])

                T.copy(Cg_tmem, C_local)
                for i, j in T.Parallel(BM, BN):
                    gv = C_local[i, j]
                    if use_swiglu:
                        e = T.exp2(neg_log2e * T.abs(gv))
                        sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                        act_g = gv * sig
                    elif use_clamped_swiglu:
                        gc = T.min(gv, act_lim)
                        e = T.exp2(neg_log2e * T.abs(gc))
                        sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                        act_g = gc * sig
                    else:
                        inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                        z = T.exp2(neg_two_log2e * T.abs(inner))
                        t = (1.0 - z) / (1.0 + z)
                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                        act_g = 0.5 * gv * (1.0 + tanh_v)
                    G_shared[i, (j + i) % BN] = act_g
                T.sync_threads()

                T.copy(Cu_tmem, C_local)
                for i, j in T.Parallel(BM, BN):
                    if use_clamped_swiglu:
                        uv = T.max(T.min(C_local[i, j], act_lim), neg_act_lim)
                        G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * uv
                    else:
                        G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * C_local[i, j]
                T.sync_threads()

                is_active_exact_v = T.alloc_var("int32")
                is_active_part_m_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
                is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N_OUT), 1, 0)
                is_active_part_m_v = T.if_then_else(
                    (g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N_OUT), 1, 0
                )
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                for _ae in T.serial(is_active_exact_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = ep_row + i
                        n_idx = by * BN + j
                        Y[m_idx, n_idx] = T.Cast(
                            out_ts,
                            G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                        )

                for _af in T.serial(is_active_part_m_v):
                    for i, j in T.Parallel(BM, BN):
                        if i < row_cnt:
                            m_idx = ep_row + i
                            n_idx = by * BN + j
                            Y[m_idx, n_idx] = T.Cast(
                                out_ts,
                                G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                            )

                if not even_n:
                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N_OUT):
                                m_idx = ep_row + i
                                Y[m_idx, n_idx] = T.Cast(
                                    out_ts,
                                    G_shared[i, (j + i) % BN] + T.Cast(accum, ExistingOut[m_idx, n_idx]),
                                )

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

        return gmm_fwd_dual_gated_sm100_tmem_ext

    @T.prim_func
    def gmm_fwd_dual_gated_sm100_tmem(
        Lhs: T.Tensor((M, K), ts),
        RhsGate: T.Tensor((G, rhs_d1, rhs_d2), ts),
        RhsUp: T.Tensor((G, rhs_d1, rhs_d2), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        Y: T.Tensor((M, N_OUT), out_ts),
    ):
        with T.Kernel(NUM_PID_N, MAX_TILES, threads=eff_threads) as (by, bx):
            T.use_swizzle(panel_size=16)
            Xs = T.alloc_shared((BM, BK), ts)
            Wg = T.alloc_shared((ws_d1, ws_d2), ts)
            Wu = T.alloc_shared((ws_d1, ws_d2), ts)
            G_shared = T.alloc_shared((BM, BN), accum)
            Cg_tmem = T.alloc_tmem((BM, BN), accum)
            Cu_tmem = T.alloc_tmem((BM, BN), accum)
            C_local = T.alloc_fragment((BM, BN), accum)
            mbar_g = T.alloc_barrier(1)
            mbar_u = T.alloc_barrier(1)

            g_pre = TileGroup[bx]
            row_pre = TileRowStart[bx]
            safe_g = T.if_then_else(g_pre >= 0, g_pre, 0)
            safe_row = T.if_then_else(g_pre >= 0, T.min(row_pre, M - 1), 0)

            if use_const_k_tiles:
                for ko in T.Pipelined(k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(RhsGate[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                        T.copy(RhsUp[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wu)
                        T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                    else:
                        T.copy(RhsGate[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                        T.copy(RhsUp[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wu)
                        T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])
            else:
                eff_k_tiles = T.if_then_else(g_pre >= 0, k_tiles, 1)
                for ko in T.Pipelined(eff_k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, ko * BK : (ko + 1) * BK], Xs)
                    if transpose_rhs:
                        T.copy(RhsGate[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wg)
                        T.copy(RhsUp[safe_g, by * BN : (by + 1) * BN, ko * BK : (ko + 1) * BK], Wu)
                        T.gemm(Xs, Wg, Cg_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, transpose_B=True, clear_accum=(ko == 0), mbar=mbar_u[0])
                    else:
                        T.copy(RhsGate[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wg)
                        T.copy(RhsUp[safe_g, ko * BK : (ko + 1) * BK, by * BN : (by + 1) * BN], Wu)
                        T.gemm(Xs, Wg, Cg_tmem, clear_accum=(ko == 0), mbar=mbar_g[0])
                        T.gemm(Xs, Wu, Cu_tmem, clear_accum=(ko == 0), mbar=mbar_u[0])

            T.copy(Cg_tmem, C_local)
            for i, j in T.Parallel(BM, BN):
                gv = C_local[i, j]
                if use_swiglu:
                    e = T.exp2(neg_log2e * T.abs(gv))
                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    act_g = gv * sig
                elif use_clamped_swiglu:
                    gc = T.min(gv, act_lim)
                    e = T.exp2(neg_log2e * T.abs(gc))
                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                    act_g = gc * sig
                else:
                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                    z = T.exp2(neg_two_log2e * T.abs(inner))
                    t = (1.0 - z) / (1.0 + z)
                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                    act_g = 0.5 * gv * (1.0 + tanh_v)
                G_shared[i, (j + i) % BN] = act_g
            T.sync_threads()

            T.copy(Cu_tmem, C_local)
            for i, j in T.Parallel(BM, BN):
                if use_clamped_swiglu:
                    uv = T.max(T.min(C_local[i, j], act_lim), neg_act_lim)
                    G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * uv
                else:
                    G_shared[i, (j + i) % BN] = G_shared[i, (j + i) % BN] * C_local[i, j]
            T.sync_threads()

            is_active_exact_v = T.alloc_var("int32")
            is_active_part_m_v = T.alloc_var("int32")
            is_active_part_v = T.alloc_var("int32")
            is_tail_v = T.alloc_var("int32")

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            ep_row = T.if_then_else(g >= 0, T.min(row_start, M - 1), 0)
            is_active_exact_v = T.if_then_else((g >= 0) & (row_cnt == BM) & ((by + 1) * BN <= N_OUT), 1, 0)
            is_active_part_m_v = T.if_then_else(
                (g >= 0) & (row_cnt > 0) & (row_cnt < BM) & ((by + 1) * BN <= N_OUT), 1, 0
            )
            is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
            is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

            for _ae in T.serial(is_active_exact_v):
                for i, j in T.Parallel(BM, BN):
                    Y[ep_row + i, by * BN + j] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            for _af in T.serial(is_active_part_m_v):
                for i, j in T.Parallel(BM, BN):
                    if i < row_cnt:
                        Y[ep_row + i, by * BN + j] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            if not even_n:
                for _ap in T.serial(is_active_part_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N_OUT):
                            Y[ep_row + i, n_idx] = T.Cast(out_ts, G_shared[i, (j + i) % BN])

            for _tail in T.serial(is_tail_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                        Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmm_fwd_dual_gated_sm100_tmem


def make_rhs_bwd_sm100_tmem_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 256,
    transpose_rhs: bool = False,
    dtype,
    out_dtype=None,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build a Blackwell SM100 TMEM + ``tcgen05`` weight-gradient (``drhs``) ``@T.prim_func``.

    Computes ``dRhs[g] = Lhs[g_start:g_end].T @ dY[g_start:g_end]`` (or
    ``dY[g_start:g_end].T @ Lhs[g_start:g_end]`` when ``transpose_rhs=True``)
    over the static 3D grid ``(ceildiv(N, BN), ceildiv(K, BK), G)`` with
    ``T.use_swizzle(panel_size=16)`` L2 locality.

    Every full ``BM``-row M-tile (``full_m_tiles = g_len // BM``) streams
    through a top-level multi-stage pure-TMA ``T.Pipelined`` loop issuing
    native ``tcgen05.mma`` (e.g. ``128x256x64``, ``transpose_A=True``) into
    ``C_tmem`` with 128 consumer threads (``__launch_bounds__(256, 1)``).
    Any partial trailing rows (``0 < g_len % BM < BM``) accumulate BEFORE
    ``T.copy(C_tmem, C_local)`` via a single native ``T.tcgen05_gemm`` directly
    into ``C_tmem`` with ``clear_accum=(pipe_m_tiles == 0)`` and phase-tracked
    ``mbar_tail`` (zero ``S_tail``, zero ``C_tail_local``, zero SM80 fallback,
    zero 320-reg spills). Epilogue writes stage ``C_local`` through ``C_shared``
    for hardware TMA stores on full tiles and 128-bit coalesced stores on
    boundary tiles (eliminating 16x 32-way row-strided TMEM scatter write
    amplification on 8.5-9.7 GB ``dRhs`` tensors). Empty experts (``g_len == 0``)
    write coalesced exact zeros directly.

    Args:
        m: Total number of rows in ``Lhs`` and ``dY``.
        n: Column dimension of ``dY``.
        k: Column dimension of ``Lhs``.
        num_groups: Number of expert groups ``G``.
        block_m: M reduction tile size (32 or 64; divisible by 16).
        block_k: K output tile size (64, 128, or 256).
        block_n: N output tile size (64, 128, or 256).
        transpose_rhs: If ``True``, writes ``dRhs`` with shape ``(G, N, K)``.
        dtype: Input dtype of ``Lhs`` and ``dY`` (bfloat16 or float16).
        out_dtype: Output dtype of ``dRhs`` (defaults to ``dtype``).
        threads: CTA consumer thread count (normalized to 128 or 256).
        num_stages: TMA pipeline depth for full M-tiles.

    Returns:
        Compiled-ready TileLang ``@T.prim_func``.
    """
    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    accum = "float32"

    M, N, K = int(m), int(n), int(k)
    G = int(num_groups)
    BM, BK, BN = int(block_m), int(block_k), int(block_n)
    NUM_PID_N = (N + BN - 1) // BN
    NUM_PID_K = (K + BK - 1) // BK
    max_full_tiles = M // BM
    has_full_tiles = max_full_tiles > 0
    stages = 1
    if has_full_tiles:
        stages = max(1, min(int(num_stages), max_full_tiles))

    out_m = BK
    out_n = BN
    out_d1 = K
    out_d2 = N
    if transpose_rhs:
        out_m = BN
        out_n = BK
        out_d1 = N
        out_d2 = K

    in_bytes = 2
    if ts == "float32":
        in_bytes = 4
    out_bytes = 2
    if out_ts == "float32":
        out_bytes = 4
    cs_n_min = 64
    if out_bytes == 4:
        cs_n_min = 32
    if out_n < cs_n_min:
        cs_n_min = out_n
    min_c_sh_bytes = out_m * cs_n_min * out_bytes
    if has_full_tiles:
        while (BM * BK + BM * BN) * in_bytes * stages + min_c_sh_bytes > 208 * 1024 and stages > 1:
            stages -= 1
    pipe_bytes = (BM * BK + BM * BN) * in_bytes * stages
    cs_n = cs_n_min
    if pipe_bytes + out_m * out_n * out_bytes <= 208 * 1024:
        cs_n = out_n
    elif out_n >= 128 and pipe_bytes + out_m * 128 * out_bytes <= 208 * 1024:
        cs_n = 128
    num_c_chunks = out_n // cs_n

    eff_threads = _resolve_sm100_threads(out_m, out_n, num_accums=1, requested=threads)
    even_k = (K % BK) == 0
    even_n = (N % BN) == 0

    if has_full_tiles:

        @T.prim_func
        def gmm_rhs_bwd_sm100_tmem(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            dRhs: T.Tensor((G, out_d1, out_d2), out_ts),
        ):
            with T.Kernel(NUM_PID_N, NUM_PID_K, G, threads=eff_threads) as (nx, kx, gx):
                T.use_swizzle(panel_size=16)
                A_sh = T.alloc_shared((BM, BK), ts)
                B_sh = T.alloc_shared((BM, BN), ts)
                C_shared = T.alloc_shared((out_m, cs_n), out_ts)
                C_tmem = T.alloc_tmem((out_m, out_n), accum)
                C_local = T.alloc_fragment((out_m, out_n), accum)
                mbar_pipe = T.alloc_barrier(1)

                is_exact_out_v = T.alloc_var("int32")
                is_part_out_v = T.alloc_var("int32")
                is_zero_out_v = T.alloc_var("int32")

                g_start = T.min(T.max(0, GroupStarts[gx]), M)
                g_end = T.min(T.max(0, GroupEnds[gx]), M)
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)
                pipe_m_tiles = g_len // BM
                eff_pipe_tiles = T.max(1, pipe_m_tiles)
                safe_pipe_start = T.if_then_else(pipe_m_tiles > 0, safe_g_start, 0)

                # Pure top-level T.Pipelined (eff_pipe_tiles >= 1 guaranteed): matches
                # gmm_fwd_sm100_tmem exactly so ProducerConsumerWarpSpecialized + TMA +
                # tcgen05 lower cleanly at 4 stages with zero escaped pipeline buffer loads.
                for m_iter in T.Pipelined(eff_pipe_tiles, num_stages=stages):
                    T.copy(
                        Lhs[
                            safe_pipe_start + m_iter * BM : safe_pipe_start + (m_iter + 1) * BM,
                            kx * BK : (kx + 1) * BK,
                        ],
                        A_sh,
                    )
                    T.copy(
                        dY[
                            safe_pipe_start + m_iter * BM : safe_pipe_start + (m_iter + 1) * BM,
                            nx * BN : (nx + 1) * BN,
                        ],
                        B_sh,
                    )
                    if transpose_rhs:
                        T.gemm(
                            B_sh,
                            A_sh,
                            C_tmem,
                            transpose_A=True,
                            clear_accum=(m_iter == 0),
                            mbar=mbar_pipe[0],
                        )
                    else:
                        T.gemm(
                            A_sh,
                            B_sh,
                            C_tmem,
                            transpose_A=True,
                            clear_accum=(m_iter == 0),
                            mbar=mbar_pipe[0],
                        )

                T.copy(C_tmem, C_local)

                if even_k and even_n:
                    is_exact_out_v = T.if_then_else(pipe_m_tiles > 0, 1, 0)
                    is_part_out_v = 0
                else:
                    is_exact_out_v = T.if_then_else(
                        (pipe_m_tiles > 0) & ((kx + 1) * BK <= K) & ((nx + 1) * BN <= N), 1, 0
                    )
                    is_part_out_v = T.if_then_else(
                        (pipe_m_tiles > 0) & (((kx + 1) * BK > K) | ((nx + 1) * BN > N)), 1, 0
                    )
                is_zero_out_v = T.if_then_else(pipe_m_tiles == 0, 1, 0)

                # Full interior tiles: stage C_local -> C_shared + hardware TMA store
                for _ex in T.serial(is_exact_out_v):
                    if num_c_chunks == 1:
                        for ri, ci in T.Parallel(out_m, out_n):
                            C_shared[ri, ci] = T.Cast(out_ts, C_local[ri, ci])
                        T.sync_threads()
                        if transpose_rhs:
                            T.copy(C_shared, dRhs[gx, nx * BN : (nx + 1) * BN, kx * BK : (kx + 1) * BK])
                        else:
                            T.copy(C_shared, dRhs[gx, kx * BK : (kx + 1) * BK, nx * BN : (nx + 1) * BN])
                        T.sync_threads()
                    else:
                        for cs in range(num_c_chunks):
                            col_lo = cs * cs_n
                            col_hi = col_lo + cs_n
                            for ri, ci in T.Parallel(out_m, out_n):
                                if (ci >= col_lo) & (ci < col_hi):
                                    C_shared[ri, ci - col_lo] = T.Cast(out_ts, C_local[ri, ci])
                            T.sync_threads()
                            if transpose_rhs:
                                T.copy(
                                    C_shared,
                                    dRhs[gx, nx * BN : (nx + 1) * BN, kx * BK + col_lo : kx * BK + col_hi],
                                )
                            else:
                                T.copy(
                                    C_shared,
                                    dRhs[gx, kx * BK : (kx + 1) * BK, nx * BN + col_lo : nx * BN + col_hi],
                                )
                            T.sync_threads()

                # Boundary partial tiles: stage C_local -> C_shared + coalesced 128-bit store
                if not (even_k and even_n):
                    for _pt in T.serial(is_part_out_v):
                        for cs in range(num_c_chunks):
                            col_lo = cs * cs_n
                            col_hi = col_lo + cs_n
                            if num_c_chunks == 1:
                                for ri, ci in T.Parallel(out_m, out_n):
                                    C_shared[ri, ci] = T.Cast(out_ts, C_local[ri, ci])
                            else:
                                for ri, ci in T.Parallel(out_m, out_n):
                                    if (ci >= col_lo) & (ci < col_hi):
                                        C_shared[ri, ci - col_lo] = T.Cast(out_ts, C_local[ri, ci])
                            T.sync_threads()
                            if transpose_rhs:
                                for ni, ki in T.Parallel(BN, cs_n):
                                    n_idx = nx * BN + ni
                                    k_idx = kx * BK + col_lo + ki
                                    if (n_idx < N) & (k_idx < K):
                                        dRhs[gx, n_idx, k_idx] = C_shared[ni, ki]
                            else:
                                for ki, ni in T.Parallel(BK, cs_n):
                                    k_idx = kx * BK + ki
                                    n_idx = nx * BN + col_lo + ni
                                    if (k_idx < K) & (n_idx < N):
                                        dRhs[gx, k_idx, n_idx] = C_shared[ki, ni]
                            T.sync_threads()

                if transpose_rhs:
                    for _empty in T.serial(is_zero_out_v):
                        for ni, ki in T.Parallel(BN, BK):
                            n_idx = nx * BN + ni
                            k_idx = kx * BK + ki
                            if (n_idx < N) & (k_idx < K):
                                dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, 0.0)
                else:
                    for _empty in T.serial(is_zero_out_v):
                        for ki, ni in T.Parallel(BK, BN):
                            k_idx = kx * BK + ki
                            n_idx = nx * BN + ni
                            if (k_idx < K) & (n_idx < N):
                                dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, 0.0)

        return gmm_rhs_bwd_sm100_tmem

    @T.prim_func
    def gmm_rhs_bwd_sm100_tmem_small(
        Lhs: T.Tensor((M, K), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dRhs: T.Tensor((G, out_d1, out_d2), out_ts),
    ):
        with T.Kernel(NUM_PID_N, NUM_PID_K, G, threads=eff_threads) as (nx, kx, gx):
            T.use_swizzle(panel_size=16)
            A_tail = T.alloc_shared((BM, BK), ts)
            B_tail = T.alloc_shared((BM, BN), ts)
            C_tmem = T.alloc_tmem((out_m, out_n), accum)
            C_local = T.alloc_fragment((out_m, out_n), accum)
            mbar_tail = T.alloc_barrier(1)

            p_tail = T.alloc_var("int32")
            p_tail = 0
            has_work_v = T.alloc_var("int32")
            is_empty_v = T.alloc_var("int32")

            g_start = T.min(T.max(0, GroupStarts[gx]), M)
            g_end = T.min(T.max(0, GroupEnds[gx]), M)
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)
            has_work_v = T.if_then_else(g_len > 0, 1, 0)
            is_empty_v = T.if_then_else(g_len == 0, 1, 0)

            for _t in T.serial(has_work_v):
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
                if transpose_rhs:
                    T.tcgen05_gemm(B_tail, A_tail, C_tmem, transpose_A=True, clear_accum=True, mbar=mbar_tail[0])
                else:
                    T.tcgen05_gemm(A_tail, B_tail, C_tmem, transpose_A=True, clear_accum=True, mbar=mbar_tail[0])
                T.mbarrier_wait_parity(mbar_tail[0], p_tail)
                p_tail = p_tail ^ 1
                T.sync_threads()

            T.copy(C_tmem, C_local)

            if transpose_rhs:
                for _hw in T.serial(has_work_v):
                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        k_idx = kx * BK + ki
                        if (n_idx < N) & (k_idx < K):
                            dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, C_local[ni, ki])
                for _empty in T.serial(is_empty_v):
                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        k_idx = kx * BK + ki
                        if (n_idx < N) & (k_idx < K):
                            dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, 0.0)
            else:
                for _hw in T.serial(has_work_v):
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = kx * BK + ki
                        n_idx = nx * BN + ni
                        if (k_idx < K) & (n_idx < N):
                            dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, C_local[ki, ni])
                for _empty in T.serial(is_empty_v):
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = kx * BK + ki
                        n_idx = nx * BN + ni
                        if (k_idx < K) & (n_idx < N):
                            dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmm_rhs_bwd_sm100_tmem_small


def make_rhs_bwd_sm100_tail_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 256,
    transpose_rhs: bool = False,
    dtype,
    out_dtype=None,
    threads: int = 128,
):
    """Build companion SM100 TMEM + ``tcgen05`` tail kernel for ``g_len % BM > 0``.

    Designed to be compiled with ``tl.disable_warp_specialized=True`` and invoked
    in-place via ``input_output_aliases={4: 0}`` right after
    :func:`make_rhs_bwd_sm100_tmem_prim_func`. Groups with ``g_len % BM == 0``
    exit immediately without touching SMEM/TMEM/HBM.
    """
    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    accum = "float32"

    M, N, K = int(m), int(n), int(k)
    G = int(num_groups)
    BM, BK, BN = int(block_m), int(block_k), int(block_n)
    NUM_PID_N = (N + BN - 1) // BN
    NUM_PID_K = (K + BK - 1) // BK

    out_m = BK
    out_n = BN
    out_d1 = K
    out_d2 = N
    if transpose_rhs:
        out_m = BN
        out_n = BK
        out_d1 = N
        out_d2 = K

    eff_threads = _resolve_sm100_threads(out_m, out_n, num_accums=1, requested=threads)
    even_k = (K % BK) == 0
    even_n = (N % BN) == 0

    @T.prim_func
    def gmm_rhs_bwd_sm100_tail(
        Lhs: T.Tensor((M, K), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dRhsIn: T.Tensor((G, out_d1, out_d2), out_ts),
        dRhsOut: T.Tensor((G, out_d1, out_d2), out_ts),
    ):
        with T.Kernel(NUM_PID_N, NUM_PID_K, G, threads=eff_threads) as (nx, kx, gx):
            T.use_swizzle(panel_size=16)
            A_tail = T.alloc_shared((BM, BK), ts)
            B_tail = T.alloc_shared((BM, BN), ts)
            C_tmem = T.alloc_tmem((out_m, out_n), accum)
            C_local = T.alloc_fragment((out_m, out_n), accum)
            mbar_tail = T.alloc_barrier(1)

            p_tail = T.alloc_var("int32")
            p_tail = 0
            has_tail_v = T.alloc_var("int32")

            g_start = T.min(T.max(0, GroupStarts[gx]), M)
            g_end = T.min(T.max(0, GroupEnds[gx]), M)
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)
            pipe_m_tiles = g_len // BM
            tail_base_offset = pipe_m_tiles * BM
            tail_rem = g_len - tail_base_offset
            has_tail_v = T.if_then_else(tail_rem > 0, 1, 0)

            for _ht in T.serial(has_tail_v):
                chunk_row = safe_g_start + tail_base_offset
                if even_k:
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = chunk_row + i
                        if (i < tail_rem) & (r_idx < M):
                            A_tail[i, kk] = Lhs[r_idx, kx * BK + kk]
                        else:
                            A_tail[i, kk] = T.Cast(ts, 0.0)
                else:
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = chunk_row + i
                        k_idx = kx * BK + kk
                        A_tail[i, kk] = T.if_then_else(
                            (i < tail_rem) & (r_idx < M) & (k_idx < K),
                            Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                            T.Cast(ts, 0.0),
                        )
                if even_n:
                    for i, j in T.Parallel(BM, BN):
                        r_idx = chunk_row + i
                        if (i < tail_rem) & (r_idx < M):
                            B_tail[i, j] = dY[r_idx, nx * BN + j]
                        else:
                            B_tail[i, j] = T.Cast(ts, 0.0)
                else:
                    for i, j in T.Parallel(BM, BN):
                        r_idx = chunk_row + i
                        n_idx = nx * BN + j
                        B_tail[i, j] = T.if_then_else(
                            (i < tail_rem) & (r_idx < M) & (n_idx < N),
                            dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                            T.Cast(ts, 0.0),
                        )
                T.sync_threads()
                if transpose_rhs:
                    T.tcgen05_gemm(B_tail, A_tail, C_tmem, transpose_A=True, clear_accum=True, mbar=mbar_tail[0])
                else:
                    T.tcgen05_gemm(A_tail, B_tail, C_tmem, transpose_A=True, clear_accum=True, mbar=mbar_tail[0])
                T.mbarrier_wait_parity(mbar_tail[0], p_tail)
                p_tail = p_tail ^ 1
                T.sync_threads()
                T.copy(C_tmem, C_local)

                if transpose_rhs:
                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        k_idx = kx * BK + ki
                        if (n_idx < N) & (k_idx < K):
                            prev_v = T.if_then_else(pipe_m_tiles > 0, T.Cast(accum, dRhsIn[gx, n_idx, k_idx]), 0.0)
                            dRhsOut[gx, n_idx, k_idx] = T.Cast(out_ts, prev_v + C_local[ni, ki])
                else:
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = kx * BK + ki
                        n_idx = nx * BN + ni
                        if (k_idx < K) & (n_idx < N):
                            prev_v = T.if_then_else(pipe_m_tiles > 0, T.Cast(accum, dRhsIn[gx, k_idx, n_idx]), 0.0)
                            dRhsOut[gx, k_idx, n_idx] = T.Cast(out_ts, prev_v + C_local[ki, ni])

    return gmm_rhs_bwd_sm100_tail


__all__ = [
    "make_fwd_dual_gated_sm100_tmem_prim_func",
    "make_fwd_gated_sm100_tmem_prim_func",
    "make_fwd_sm100_tmem_prim_func",
    "make_rhs_bwd_sm100_tail_prim_func",
    "make_rhs_bwd_sm100_tmem_prim_func",
]
