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

"""Blackwell SM100/SM103 persistent & active-tile Tensor-Core TileLang kernels for grouped matmul.

Computes ``out[start_g:end_g, :] = lhs[start_g:end_g, :] @ rhs[g]`` (or with
``rhs[g].T`` when ``transpose_rhs=True``) for Mixture-of-Experts and ragged
grouped GEMM workloads without launching wasted ``G * cdiv(M, BM)`` CTAs.

Seven ``@T.prim_func`` factories are provided:

* :func:`make_schedule_prim_func` - parallelized single-CTA on-device
  tile-schedule builder (zero SMEM, scalar cursors in ``T.alloc_var("int32")``)
  that computes clamped group row bounds ``GroupStarts[G]``, ``GroupEnds[G]``,
  and populates the compact active+tail tile table
  ``(TileGroup, TileRowStart, TileRowCount)`` of length
  ``MAX_TILES = max(1, min(M, cdiv(M, BM) + G))`` plus ``NumActiveTiles[1]``
  with coalesced 128-thread writes per group.
* :func:`make_fwd_persistent_prim_func` - persistent SM-count Blackwell SM100
  Tensor-Core forward GEMM over grid ``(NUM_SMS,)`` (148 SMs on 1-GPU B300,
  ``num_sms - 16`` on multi-GPU to reserve SMs for concurrent NCCL collectives),
  walking L2-swizzled ``(m_tile, n_tile)`` super-groups (``GROUP_SIZE_M = 8``
  for ``avg_rows >= 256``), 4-stage async TMA ``T.Pipelined`` ``128x256x64``
  (192 KiB SMEM -> native ``tcgen05`` ``128x256`` MMA), optional unary FP32
  activation epilogues (``"relu2"``, ``"silu"``, ``"gelu"``), native
  ``transpose_rhs``, and clean parallel zeroing of unassigned tail rows.
* :func:`make_fwd_prim_func` - active-tile Blackwell SM100 Tensor-Core forward
  GEMM over grid ``(MAX_TILES, cdiv(N_out, BN))`` with ``T.use_swizzle(10)``,
  supporting high-occupancy ``16x64x64`` (30 KiB SMEM, 6-7 CTAs/SM) sparse
  decode, fused gated activations (``"swiglu"``, ``"geglu"``), and optional
  ``existing_out`` accumulation.
* :func:`make_rhs_bwd_persistent_prim_func` - persistent SM-count Blackwell
  SM100 weight-gradient kernel over grid ``(NUM_SMS,)`` walking expert-grouped
  L2-swizzled ``(g, k_tile, n_tile)`` tiles with 3-4 stage TMA pipelining
  (guarded on ``full_m_tiles >= stages`` for zero pipeline-drain hazards),
  masked Tensor-Core tail chunks, and immediate zero-write for empty experts.
* :func:`make_rhs_bwd_prim_func` - grid-launched TMA-pipelined Tensor-Core
  weight-gradient kernel for small/low-tile workloads with identical
  ``full_m_tiles >= stages`` safety and empty-expert zeroing.
* :func:`make_act_fwd_prim_func` / :func:`make_act_bwd_prim_func` - vectorized
  streaming elementwise TileLang kernels for activation forward/backward
  (including zero-extra-HBM ``relu2`` backward via ``d/dx(relu(x)^2) = 2 * sqrt(y)``).

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local tensor shapes and dtypes at function-definition time.
    Contains zero ``ast.IfExp`` expressions anywhere in the module. All 2D SMEM
    tiles are ``>= 1024B`` (exact 1024B multiples) with zero ``<1024B`` shared
    allocations anywhere in the module.
"""

import math

import jax.numpy as jnp
import tilelang.language as T


class _GatedFuseActSet(frozenset):
    """Frozenset of gated activations that also matches parameterized ``clamped_swiglu:<limit>``."""

    def __contains__(self, item: object) -> bool:
        if super().__contains__(item):
            return True
        return isinstance(item, str) and item.startswith("clamped_swiglu:")


_SUPPORTED_FUSE_ACTS = frozenset({None, "relu2", "silu", "gelu", "swiglu", "geglu"})
_GATED_FUSE_ACTS = _GatedFuseActSet({"swiglu", "geglu"})

_NEG_LOG2E = -1.4426950408889634
_NEG_TWO_LOG2E = -2.8853900817779268
_GELU_C = 0.7978845608028654
_GELU_A = 0.044715


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a JAX/NumPy activation dtype.

    Raises:
        TypeError: If ``dtype`` is not float16, bfloat16, or float32.
    """
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for grouped_matmul: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    """Return the byte size of a TileLang scalar dtype string."""
    if ts == "float32":
        return 4
    return 2


def _parse_fuse_act(fuse_act):
    """Validate and split ``fuse_act`` into ``(canonical_name, base_name, act_limit)``."""
    if fuse_act is None:
        return None, None, None
    canonical = str(fuse_act).strip().lower()
    if canonical.startswith("clamped_swiglu:"):
        raw_lim = canonical.split(":", 1)[1].strip()
        try:
            lim = float(raw_lim)
        except ValueError as err:
            raise ValueError(f"Invalid clamped_swiglu limit in fuse_act={fuse_act!r}.") from err
        if not math.isfinite(lim) or lim <= 0.0:
            raise ValueError(f"clamped_swiglu limit must be positive and finite, got {lim!r}.")
        return f"clamped_swiglu:{lim!r}", "clamped_swiglu", lim
    if canonical not in _SUPPORTED_FUSE_ACTS:
        supported = ", ".join(sorted(a for a in _SUPPORTED_FUSE_ACTS if a is not None))
        raise ValueError(
            f"Unsupported fuse_act {fuse_act!r} for TileLang grouped_matmul; "
            f"expected: {supported}, clamped_swiglu:<limit>."
        )
    return canonical, canonical, None


def _normalize_fuse_act(fuse_act):
    """Validate and normalize ``fuse_act`` to lowercase canonical string or ``None``."""
    canonical, _, _ = _parse_fuse_act(fuse_act)
    return canonical


def _max_m_tiles(m: int, block_m: int, num_groups: int) -> int:
    """Return the tight mathematical upper bound on ``active_tiles + tail_tiles``.

    Every non-empty group (at most ``G``) plus an optional unassigned tail
    segment contributes at most ``floor((sz - 1) / BM) + 1`` tiles, summing to
    at most ``min(M, ceil(M / BM) + G)`` for all ``M >= 1, BM >= 1, G >= 1``.
    """
    return max(1, min(int(m), (int(m) + int(block_m) - 1) // int(block_m) + int(num_groups)))


def make_schedule_prim_func(
    *,
    m: int,
    num_groups: int,
    group_sizes_len: int,
    group_offset_size: int = 1,
    block_m: int = 64,
    use_group_offset: bool = False,
    threads: int = 128,
):
    """Build the on-device active-tile schedule ``@T.prim_func``.

    Computes clamped per-group row ranges ``[GroupStarts[g], GroupEnds[g])`` and
    packs all active expert M-tiles (``TileGroup[t] = g >= 0``) followed by any
    unassigned tail M-tiles (``TileGroup[t] = -2``) into a compact table of
    length ``MAX_TILES = _max_m_tiles(m, block_m, num_groups)``. Remaining
    unused slots are sentinel-marked with ``TileGroup[t] = -1`` and
    ``TileRowCount[t] = 0``.
    """
    M = int(m)
    G = int(num_groups)
    GS = int(group_sizes_len)
    GO = int(group_offset_size)
    BM = int(block_m)
    MAX_TILES = _max_m_tiles(M, BM, G)

    if use_group_offset:

        @T.prim_func
        def gmm_schedule_offset(
            GroupSizes: T.Tensor((GS,), "int32"),
            GroupOffset: T.Tensor((GO,), "int32"),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            NumActiveTiles: T.Tensor((1,), "int32"),
        ):
            with T.Kernel(1, threads=threads) as _bx:
                row_cursor_v = T.alloc_var("int32")
                tile_cursor_v = T.alloc_var("int32")
                offset_v = T.alloc_var("int32")
                tid = T.get_thread_binding(0)

                for t_blk in T.serial(T.ceildiv(MAX_TILES, threads)):
                    t_idx = t_blk * threads + tid
                    if t_idx < MAX_TILES:
                        TileGroup[t_idx] = -1
                        TileRowStart[t_idx] = 0
                        TileRowCount[t_idx] = 0

                if tid == 0:
                    offset_v = T.max(0, GroupOffset[0])
                    row_cursor_v = 0
                    for g in T.serial(G):
                        gs_idx = offset_v + g
                        safe_gs = T.min(gs_idx, GS - 1)
                        raw_sz = T.if_then_else(gs_idx < GS, GroupSizes[safe_gs], 0)
                        sz = T.max(0, raw_sz)
                        g_start = T.min(row_cursor_v, M)
                        g_end = T.min(row_cursor_v + sz, M)
                        row_cursor_v = g_end
                        GroupStarts[g] = g_start
                        GroupEnds[g] = g_end
                T.sync_threads()

                tile_cursor_v = 0
                for g in T.serial(G):
                    g_start = GroupStarts[g]
                    g_end = GroupEnds[g]
                    g_len = g_end - g_start
                    n_tiles = (g_len + BM - 1) // BM
                    n_chunks = (n_tiles + threads - 1) // threads
                    for c in T.serial(n_chunks):
                        lt = c * threads + tid
                        if lt < n_tiles:
                            t_slot = tile_cursor_v + lt
                            if t_slot < MAX_TILES:
                                r_start = g_start + lt * BM
                                r_cnt = T.min(BM, g_end - r_start)
                                TileGroup[t_slot] = g
                                TileRowStart[t_slot] = r_start
                                TileRowCount[t_slot] = r_cnt
                    tile_cursor_v = tile_cursor_v + n_tiles

                if tid == 0:
                    NumActiveTiles[0] = T.min(tile_cursor_v, MAX_TILES)

                active_end = GroupEnds[G - 1]
                tail_rows = T.max(0, M - active_end)
                n_tail = (tail_rows + BM - 1) // BM
                n_tail_chunks = (n_tail + threads - 1) // threads
                for c in T.serial(n_tail_chunks):
                    tt = c * threads + tid
                    if tt < n_tail:
                        t_slot = tile_cursor_v + tt
                        if t_slot < MAX_TILES:
                            r_start = active_end + tt * BM
                            r_cnt = T.min(BM, M - r_start)
                            TileGroup[t_slot] = -2
                            TileRowStart[t_slot] = r_start
                            TileRowCount[t_slot] = r_cnt

        return gmm_schedule_offset

    @T.prim_func
    def gmm_schedule(
        GroupSizes: T.Tensor((GS,), "int32"),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        NumActiveTiles: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, threads=threads) as _bx:
            row_cursor_v = T.alloc_var("int32")
            tile_cursor_v = T.alloc_var("int32")
            tid = T.get_thread_binding(0)

            for t_blk in T.serial(T.ceildiv(MAX_TILES, threads)):
                t_idx = t_blk * threads + tid
                if t_idx < MAX_TILES:
                    TileGroup[t_idx] = -1
                    TileRowStart[t_idx] = 0
                    TileRowCount[t_idx] = 0

            if tid == 0:
                row_cursor_v = 0
                for g in T.serial(G):
                    safe_gs = T.min(g, GS - 1)
                    raw_sz = T.if_then_else(g < GS, GroupSizes[safe_gs], 0)
                    sz = T.max(0, raw_sz)
                    g_start = T.min(row_cursor_v, M)
                    g_end = T.min(row_cursor_v + sz, M)
                    row_cursor_v = g_end
                    GroupStarts[g] = g_start
                    GroupEnds[g] = g_end
            T.sync_threads()

            tile_cursor_v = 0
            for g in T.serial(G):
                g_start = GroupStarts[g]
                g_end = GroupEnds[g]
                g_len = g_end - g_start
                n_tiles = (g_len + BM - 1) // BM
                n_chunks = (n_tiles + threads - 1) // threads
                for c in T.serial(n_chunks):
                    lt = c * threads + tid
                    if lt < n_tiles:
                        t_slot = tile_cursor_v + lt
                        if t_slot < MAX_TILES:
                            r_start = g_start + lt * BM
                            r_cnt = T.min(BM, g_end - r_start)
                            TileGroup[t_slot] = g
                            TileRowStart[t_slot] = r_start
                            TileRowCount[t_slot] = r_cnt
                tile_cursor_v = tile_cursor_v + n_tiles

            if tid == 0:
                NumActiveTiles[0] = T.min(tile_cursor_v, MAX_TILES)

            active_end = GroupEnds[G - 1]
            tail_rows = T.max(0, M - active_end)
            n_tail = (tail_rows + BM - 1) // BM
            n_tail_chunks = (n_tail + threads - 1) // threads
            for c in T.serial(n_tail_chunks):
                tt = c * threads + tid
                if tt < n_tail:
                    t_slot = tile_cursor_v + tt
                    if t_slot < MAX_TILES:
                        r_start = active_end + tt * BM
                        r_cnt = T.min(BM, M - r_start)
                        TileGroup[t_slot] = -2
                        TileRowStart[t_slot] = r_start
                        TileRowCount[t_slot] = r_cnt

    return gmm_schedule


def _make_fwd_gated_prim_func(
    *,
    m: int,
    n_rhs: int,
    k: int,
    num_groups: int,
    block_m: int,
    block_n: int,
    block_k: int,
    ts: str,
    out_ts: str,
    ext_ts: str,
    transpose_rhs: bool,
    has_existing_out: bool,
    fuse_act: str,
    threads: int,
    eff_stages: int,
):
    """Build fused dual-projection (SwiGLU / GeGLU) active-tile SM100 forward ``@T.prim_func``."""
    accum = "float32"
    M, N_RHS, K = int(m), int(n_rhs), int(k)
    N_OUT = N_RHS // 2
    G = int(num_groups)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    k_tiles = (K + BK - 1) // BK
    stages = max(1, min(int(eff_stages), k_tiles))
    _, base_act, act_limit = _parse_fuse_act(fuse_act)
    use_swiglu = base_act == "swiglu"
    use_clamped_swiglu = base_act == "clamped_swiglu"
    act_lim = 0.0
    if act_limit is not None:
        act_lim = float(act_limit)
    neg_act_lim = 0.0 - act_lim
    up_aligned = ((N_OUT * _elem_bytes(ts)) % 16) == 0
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if transpose_rhs:
        if up_aligned:
            if has_existing_out:

                @T.prim_func
                def gmm_fwd_gated_t_ext(
                    Lhs: T.Tensor((M, K), ts),
                    Rhs: T.Tensor((G, N_RHS, K), ts),
                    TileGroup: T.Tensor((MAX_TILES,), "int32"),
                    TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                    TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                    ExistingOut: T.Tensor((M, N_OUT), ext_ts),
                    Y: T.Tensor((M, N_OUT), out_ts),
                ):
                    with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                        T.use_swizzle(panel_size=10)
                        Xs = T.alloc_shared((BM, BK), ts)
                        Wg = T.alloc_shared((BN, BK), ts)
                        Wu = T.alloc_shared((BN, BK), ts)
                        Cg = T.alloc_fragment((BM, BN), accum)
                        Cu = T.alloc_fragment((BM, BN), accum)

                        is_active_v = T.alloc_var("int32")
                        is_active_full_v = T.alloc_var("int32")
                        is_active_part_v = T.alloc_var("int32")
                        is_tail_v = T.alloc_var("int32")

                        g = TileGroup[bx]
                        row_start = TileRowStart[bx]
                        row_cnt = TileRowCount[bx]
                        safe_g = T.if_then_else(g >= 0, g, 0)
                        safe_row = T.if_then_else(g >= 0, row_start, 0)
                        is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                        is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N_OUT), 1, 0)
                        is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                        is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                        T.clear(Cg)
                        T.clear(Cu)
                        for _active in T.serial(is_active_v):
                            for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                                T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                                T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, k_iter * BK : (k_iter + 1) * BK], Wg)
                                T.copy(
                                    Rhs[
                                        safe_g,
                                        N_OUT + by * BN : N_OUT + (by + 1) * BN,
                                        k_iter * BK : (k_iter + 1) * BK,
                                    ],
                                    Wu,
                                )
                                T.gemm(Xs, Wg, Cg, transpose_B=True)
                                T.gemm(Xs, Wu, Cu, transpose_B=True)

                        for _af in T.serial(is_active_full_v):
                            for i, j in T.Parallel(BM, BN):
                                if i < row_cnt:
                                    m_idx = safe_row + i
                                    n_idx = by * BN + j
                                    gv = Cg[i, j]
                                    uv = Cu[i, j]
                                    if use_swiglu:
                                        e = T.exp2(neg_log2e * T.abs(gv))
                                        sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = (gv * sig) * uv
                                    elif use_clamped_swiglu:
                                        gc = T.min(gv, act_lim)
                                        uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                        e = T.exp2(neg_log2e * T.abs(gc))
                                        sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = (gc * sig) * uc
                                    else:
                                        inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                    Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                        for _ap in T.serial(is_active_part_v):
                            for i, j in T.Parallel(BM, BN):
                                n_idx = by * BN + j
                                if (i < row_cnt) & (n_idx < N_OUT):
                                    m_idx = safe_row + i
                                    gv = Cg[i, j]
                                    uv = Cu[i, j]
                                    if use_swiglu:
                                        e = T.exp2(neg_log2e * T.abs(gv))
                                        sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = (gv * sig) * uv
                                    elif use_clamped_swiglu:
                                        gc = T.min(gv, act_lim)
                                        uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                        e = T.exp2(neg_log2e * T.abs(gc))
                                        sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                        act_v = (gc * sig) * uc
                                    else:
                                        inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                        z = T.exp2(neg_two_log2e * T.abs(inner))
                                        t = (1.0 - z) / (1.0 + z)
                                        tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                        act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                    Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                        for _tail in T.serial(is_tail_v):
                            for i, j in T.Parallel(BM, BN):
                                m_idx = row_start + i
                                n_idx = by * BN + j
                                if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                                    Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

                return gmm_fwd_gated_t_ext

            @T.prim_func
            def gmm_fwd_gated_t(
                Lhs: T.Tensor((M, K), ts),
                Rhs: T.Tensor((G, N_RHS, K), ts),
                TileGroup: T.Tensor((MAX_TILES,), "int32"),
                TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                Y: T.Tensor((M, N_OUT), out_ts),
            ):
                with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                    T.use_swizzle(panel_size=10)
                    Xs = T.alloc_shared((BM, BK), ts)
                    Wg = T.alloc_shared((BN, BK), ts)
                    Wu = T.alloc_shared((BN, BK), ts)
                    Cg = T.alloc_fragment((BM, BN), accum)
                    Cu = T.alloc_fragment((BM, BN), accum)

                    is_active_v = T.alloc_var("int32")
                    is_active_full_v = T.alloc_var("int32")
                    is_active_part_v = T.alloc_var("int32")
                    is_tail_v = T.alloc_var("int32")

                    g = TileGroup[bx]
                    row_start = TileRowStart[bx]
                    row_cnt = TileRowCount[bx]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                    is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N_OUT), 1, 0)
                    is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                    is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                    T.clear(Cg)
                    T.clear(Cu)
                    for _active in T.serial(is_active_v):
                        for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                            T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, k_iter * BK : (k_iter + 1) * BK], Wg)
                            T.copy(
                                Rhs[
                                    safe_g,
                                    N_OUT + by * BN : N_OUT + (by + 1) * BN,
                                    k_iter * BK : (k_iter + 1) * BK,
                                ],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg, transpose_B=True)
                            T.gemm(Xs, Wu, Cu, transpose_B=True)

                    for _af in T.serial(is_active_full_v):
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                gv = Cg[i, j]
                                uv = Cu[i, j]
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                Y[safe_row + i, by * BN + j] = T.Cast(out_ts, act_v)

                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N_OUT):
                                gv = Cg[i, j]
                                uv = Cu[i, j]
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

                    for _tail in T.serial(is_tail_v):
                        for i, j in T.Parallel(BM, BN):
                            m_idx = row_start + i
                            n_idx = by * BN + j
                            if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                                Y[m_idx, n_idx] = T.Cast(out_ts, Cg[i, j])

            return gmm_fwd_gated_t

        if has_existing_out:

            @T.prim_func
            def gmm_fwd_gated_t_ext_unaligned(
                Lhs: T.Tensor((M, K), ts),
                Rhs: T.Tensor((G, N_RHS, K), ts),
                TileGroup: T.Tensor((MAX_TILES,), "int32"),
                TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                ExistingOut: T.Tensor((M, N_OUT), ext_ts),
                Y: T.Tensor((M, N_OUT), out_ts),
            ):
                with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                    T.use_swizzle(panel_size=10)
                    Xs = T.alloc_shared((BM, BK), ts)
                    Wg = T.alloc_shared((BN, BK), ts)
                    Wu = T.alloc_shared((BN, BK), ts)
                    Cg = T.alloc_fragment((BM, BN), accum)
                    Cu = T.alloc_fragment((BM, BN), accum)

                    is_active_v = T.alloc_var("int32")
                    is_tail_v = T.alloc_var("int32")

                    g = TileGroup[bx]
                    row_start = TileRowStart[bx]
                    row_cnt = TileRowCount[bx]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                    is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                    T.clear(Cg)
                    T.clear(Cu)
                    for _active in T.serial(is_active_v):
                        for k_iter in T.serial(k_tiles):
                            T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                            for jj, kk in T.Parallel(BN, BK):
                                n_idx = by * BN + jj
                                k_idx = k_iter * BK + kk
                                valid = (n_idx < N_OUT) & (k_idx < K)
                                sn = T.min(n_idx, N_OUT - 1)
                                sk = T.min(k_idx, K - 1)
                                Wg[jj, kk] = T.if_then_else(valid, Rhs[safe_g, sn, sk], T.Cast(ts, 0.0))
                                Wu[jj, kk] = T.if_then_else(valid, Rhs[safe_g, N_OUT + sn, sk], T.Cast(ts, 0.0))
                            T.gemm(Xs, Wg, Cg, transpose_B=True)
                            T.gemm(Xs, Wu, Cu, transpose_B=True)

                    for _ep in T.serial(is_active_v):
                        for i, j in T.Parallel(BM, BN):
                            m_idx = safe_row + i
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N_OUT):
                                gv = Cg[i, j]
                                uv = Cu[i, j]
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                    for _tail in T.serial(is_tail_v):
                        for i, j in T.Parallel(BM, BN):
                            m_idx = row_start + i
                            n_idx = by * BN + j
                            if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                                Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

            return gmm_fwd_gated_t_ext_unaligned

        @T.prim_func
        def gmm_fwd_gated_t_unaligned(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, N_RHS, K), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Wg = T.alloc_shared((BN, BK), ts)
                Wu = T.alloc_shared((BN, BK), ts)
                Cg = T.alloc_fragment((BM, BN), accum)
                Cu = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                T.clear(Cg)
                T.clear(Cu)
                for _active in T.serial(is_active_v):
                    for k_iter in T.serial(k_tiles):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        for jj, kk in T.Parallel(BN, BK):
                            n_idx = by * BN + jj
                            k_idx = k_iter * BK + kk
                            valid = (n_idx < N_OUT) & (k_idx < K)
                            sn = T.min(n_idx, N_OUT - 1)
                            sk = T.min(k_idx, K - 1)
                            Wg[jj, kk] = T.if_then_else(valid, Rhs[safe_g, sn, sk], T.Cast(ts, 0.0))
                            Wu[jj, kk] = T.if_then_else(valid, Rhs[safe_g, N_OUT + sn, sk], T.Cast(ts, 0.0))
                        T.gemm(Xs, Wg, Cg, transpose_B=True)
                        T.gemm(Xs, Wu, Cu, transpose_B=True)

                for _ep in T.serial(is_active_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N_OUT):
                            gv = Cg[i, j]
                            uv = Cu[i, j]
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                            Y[m_idx, n_idx] = T.Cast(out_ts, Cg[i, j])

        return gmm_fwd_gated_t_unaligned

    if up_aligned:
        if has_existing_out:

            @T.prim_func
            def gmm_fwd_gated_ext(
                Lhs: T.Tensor((M, K), ts),
                Rhs: T.Tensor((G, K, N_RHS), ts),
                TileGroup: T.Tensor((MAX_TILES,), "int32"),
                TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                ExistingOut: T.Tensor((M, N_OUT), ext_ts),
                Y: T.Tensor((M, N_OUT), out_ts),
            ):
                with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                    T.use_swizzle(panel_size=10)
                    Xs = T.alloc_shared((BM, BK), ts)
                    Wg = T.alloc_shared((BK, BN), ts)
                    Wu = T.alloc_shared((BK, BN), ts)
                    Cg = T.alloc_fragment((BM, BN), accum)
                    Cu = T.alloc_fragment((BM, BN), accum)

                    is_active_v = T.alloc_var("int32")
                    is_active_full_v = T.alloc_var("int32")
                    is_active_part_v = T.alloc_var("int32")
                    is_tail_v = T.alloc_var("int32")

                    g = TileGroup[bx]
                    row_start = TileRowStart[bx]
                    row_cnt = TileRowCount[bx]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                    is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N_OUT), 1, 0)
                    is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                    is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                    T.clear(Cg)
                    T.clear(Cu)
                    for _active in T.serial(is_active_v):
                        for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                            T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                            T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, by * BN : (by + 1) * BN], Wg)
                            T.copy(
                                Rhs[
                                    safe_g,
                                    k_iter * BK : (k_iter + 1) * BK,
                                    N_OUT + by * BN : N_OUT + (by + 1) * BN,
                                ],
                                Wu,
                            )
                            T.gemm(Xs, Wg, Cg)
                            T.gemm(Xs, Wu, Cu)

                    for _af in T.serial(is_active_full_v):
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                m_idx = safe_row + i
                                n_idx = by * BN + j
                                gv = Cg[i, j]
                                uv = Cu[i, j]
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N_OUT):
                                m_idx = safe_row + i
                                gv = Cg[i, j]
                                uv = Cu[i, j]
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                                Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                    for _tail in T.serial(is_tail_v):
                        for i, j in T.Parallel(BM, BN):
                            m_idx = row_start + i
                            n_idx = by * BN + j
                            if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                                Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

            return gmm_fwd_gated_ext

        @T.prim_func
        def gmm_fwd_gated(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, K, N_RHS), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Wg = T.alloc_shared((BK, BN), ts)
                Wu = T.alloc_shared((BK, BN), ts)
                Cg = T.alloc_fragment((BM, BN), accum)
                Cu = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_active_full_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N_OUT), 1, 0)
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N_OUT), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                T.clear(Cg)
                T.clear(Cu)
                for _active in T.serial(is_active_v):
                    for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, by * BN : (by + 1) * BN], Wg)
                        T.copy(
                            Rhs[
                                safe_g,
                                k_iter * BK : (k_iter + 1) * BK,
                                N_OUT + by * BN : N_OUT + (by + 1) * BN,
                            ],
                            Wu,
                        )
                        T.gemm(Xs, Wg, Cg)
                        T.gemm(Xs, Wu, Cu)

                for _af in T.serial(is_active_full_v):
                    for i, j in T.Parallel(BM, BN):
                        if i < row_cnt:
                            gv = Cg[i, j]
                            uv = Cu[i, j]
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            Y[safe_row + i, by * BN + j] = T.Cast(out_ts, act_v)

                for _ap in T.serial(is_active_part_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N_OUT):
                            gv = Cg[i, j]
                            uv = Cu[i, j]
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                            Y[m_idx, n_idx] = T.Cast(out_ts, Cg[i, j])

        return gmm_fwd_gated

    if has_existing_out:

        @T.prim_func
        def gmm_fwd_gated_ext_unaligned(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, K, N_RHS), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            ExistingOut: T.Tensor((M, N_OUT), ext_ts),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Wg = T.alloc_shared((BK, BN), ts)
                Wu = T.alloc_shared((BK, BN), ts)
                Cg = T.alloc_fragment((BM, BN), accum)
                Cu = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                T.clear(Cg)
                T.clear(Cu)
                for _active in T.serial(is_active_v):
                    for k_iter in T.serial(k_tiles):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        for kk, jj in T.Parallel(BK, BN):
                            k_idx = k_iter * BK + kk
                            n_idx = by * BN + jj
                            valid = (n_idx < N_OUT) & (k_idx < K)
                            sk = T.min(k_idx, K - 1)
                            sn = T.min(n_idx, N_OUT - 1)
                            Wg[kk, jj] = T.if_then_else(valid, Rhs[safe_g, sk, sn], T.Cast(ts, 0.0))
                            Wu[kk, jj] = T.if_then_else(valid, Rhs[safe_g, sk, N_OUT + sn], T.Cast(ts, 0.0))
                        T.gemm(Xs, Wg, Cg)
                        T.gemm(Xs, Wu, Cu)

                for _ep in T.serial(is_active_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = safe_row + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N_OUT):
                            gv = Cg[i, j]
                            uv = Cu[i, j]
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

        return gmm_fwd_gated_ext_unaligned

    @T.prim_func
    def gmm_fwd_gated_unaligned(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, K, N_RHS), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        Y: T.Tensor((M, N_OUT), out_ts),
    ):
        with T.Kernel(MAX_TILES, T.ceildiv(N_OUT, BN), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=10)
            Xs = T.alloc_shared((BM, BK), ts)
            Wg = T.alloc_shared((BK, BN), ts)
            Wu = T.alloc_shared((BK, BN), ts)
            Cg = T.alloc_fragment((BM, BN), accum)
            Cu = T.alloc_fragment((BM, BN), accum)

            is_active_v = T.alloc_var("int32")
            is_tail_v = T.alloc_var("int32")

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            safe_g = T.if_then_else(g >= 0, g, 0)
            safe_row = T.if_then_else(g >= 0, row_start, 0)
            is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
            is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

            T.clear(Cg)
            T.clear(Cu)
            for _active in T.serial(is_active_v):
                for k_iter in T.serial(k_tiles):
                    T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                    for kk, jj in T.Parallel(BK, BN):
                        k_idx = k_iter * BK + kk
                        n_idx = by * BN + jj
                        valid = (n_idx < N_OUT) & (k_idx < K)
                        sk = T.min(k_idx, K - 1)
                        sn = T.min(n_idx, N_OUT - 1)
                        Wg[kk, jj] = T.if_then_else(valid, Rhs[safe_g, sk, sn], T.Cast(ts, 0.0))
                        Wu[kk, jj] = T.if_then_else(valid, Rhs[safe_g, sk, N_OUT + sn], T.Cast(ts, 0.0))
                    T.gemm(Xs, Wg, Cg)
                    T.gemm(Xs, Wu, Cu)

            for _ep in T.serial(is_active_v):
                for i, j in T.Parallel(BM, BN):
                    n_idx = by * BN + j
                    if (i < row_cnt) & (n_idx < N_OUT):
                        gv = Cg[i, j]
                        uv = Cu[i, j]
                        if use_swiglu:
                            e = T.exp2(neg_log2e * T.abs(gv))
                            sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                            act_v = (gv * sig) * uv
                        elif use_clamped_swiglu:
                            gc = T.min(gv, act_lim)
                            uc = T.max(T.min(uv, act_lim), neg_act_lim)
                            e = T.exp2(neg_log2e * T.abs(gc))
                            sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                            act_v = (gc * sig) * uc
                        else:
                            inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                            z = T.exp2(neg_two_log2e * T.abs(inner))
                            t = (1.0 - z) / (1.0 + z)
                            tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                            act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                        Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

            for _tail in T.serial(is_tail_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N_OUT):
                        Y[m_idx, n_idx] = T.Cast(out_ts, Cg[i, j])

    return gmm_fwd_gated_unaligned


def make_fwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int,
    block_n: int,
    block_k: int,
    dtype,
    out_dtype=None,
    existing_dtype=None,
    transpose_rhs: bool = False,
    has_existing_out: bool = False,
    fuse_act=None,
    threads: int = 128,
    num_stages: int = 3,
):
    """Build the active-tile Blackwell SM100 Tensor-Core grouped-matmul forward ``@T.prim_func``.

    Grid: ``(MAX_TILES, ceildiv(n_out, block_n))`` with ``T.use_swizzle(10)``.
    Each CTA looks up ``(g, row_start, row_cnt)`` from the compact schedule
    table produced by :func:`make_schedule_prim_func`:

    * ``g >= 0``: enters ``for _active in T.serial(is_active_v):`` and runs
      ``T.Pipelined(ceildiv(k, block_k), num_stages=...)`` with hardware TMA
      ``T.copy`` into SM100-inferred swizzled SMEM and Tensor-Core ``T.gemm``
      accumulating in float32, applies optional ``fuse_act`` (``"relu2"``,
      ``"silu"``, ``"gelu"``, ``"swiglu"``, ``"geglu"``) directly in FP32
      registers, and writes valid rows ``0 <= i < row_cnt`` to ``Y`` using
      vectorized 128-bit interior stores (optionally adding ``ExistingOut``).
    * ``g == -2``: skips the K-loop completely and writes ``ExistingOut`` (or
      ``0.0``) for unassigned tail rows ``[total_active, m)``.
    * ``g == -1``: inactive padding CTA; skips all loads, math, and stores.
    """
    canonical_act = _normalize_fuse_act(fuse_act)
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
    k_tiles = (K + BK - 1) // BK
    stages = max(1, min(int(num_stages), k_tiles))
    eff_threads = int(threads)
    if BM < 128 and eff_threads > 128:
        eff_threads = 128
    threads = eff_threads

    if canonical_act in _GATED_FUSE_ACTS:
        if N % 2 != 0:
            raise ValueError(f"Gated fuse_act={canonical_act!r} requires even RHS width, got n={N}.")
        return _make_fwd_gated_prim_func(
            m=M,
            n_rhs=N,
            k=K,
            num_groups=G,
            block_m=BM,
            block_n=BN,
            block_k=BK,
            ts=ts,
            out_ts=out_ts,
            ext_ts=ext_ts,
            transpose_rhs=bool(transpose_rhs),
            has_existing_out=bool(has_existing_out),
            fuse_act=canonical_act,
            threads=int(threads),
            eff_stages=int(stages),
        )

    use_relu2 = canonical_act == "relu2"
    use_silu = canonical_act == "silu"
    use_gelu = canonical_act == "gelu"
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if transpose_rhs:
        if has_existing_out:

            @T.prim_func
            def gmm_fwd_t_ext(
                Lhs: T.Tensor((M, K), ts),
                Rhs: T.Tensor((G, N, K), ts),
                TileGroup: T.Tensor((MAX_TILES,), "int32"),
                TileRowStart: T.Tensor((MAX_TILES,), "int32"),
                TileRowCount: T.Tensor((MAX_TILES,), "int32"),
                ExistingOut: T.Tensor((M, N), ext_ts),
                Y: T.Tensor((M, N), out_ts),
            ):
                with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                    T.use_swizzle(panel_size=10)
                    Xs = T.alloc_shared((BM, BK), ts)
                    Ws = T.alloc_shared((BN, BK), ts)
                    C = T.alloc_fragment((BM, BN), accum)

                    is_active_v = T.alloc_var("int32")
                    is_active_full_v = T.alloc_var("int32")
                    is_active_part_v = T.alloc_var("int32")
                    is_tail_v = T.alloc_var("int32")

                    g = TileGroup[bx]
                    row_start = TileRowStart[bx]
                    row_cnt = TileRowCount[bx]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                    is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N), 1, 0)
                    is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
                    is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                    T.clear(C)
                    for _active in T.serial(is_active_v):
                        for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                            T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                            T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, k_iter * BK : (k_iter + 1) * BK], Ws)
                            T.gemm(Xs, Ws, C, transpose_B=True)

                    for _af in T.serial(is_active_full_v):
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                m_idx = safe_row + i
                                n_idx = by * BN + j
                                raw_v = C[i, j]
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
                                Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = by * BN + j
                            if (i < row_cnt) & (n_idx < N):
                                m_idx = safe_row + i
                                raw_v = C[i, j]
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
                                Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                    for _tail in T.serial(is_tail_v):
                        for i, j in T.Parallel(BM, BN):
                            m_idx = row_start + i
                            n_idx = by * BN + j
                            if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                                Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

            return gmm_fwd_t_ext

        @T.prim_func
        def gmm_fwd_t(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, N, K), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((BN, BK), ts)
                C = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_active_full_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N), 1, 0)
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                T.clear(C)
                for _active in T.serial(is_active_v):
                    for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        T.copy(Rhs[safe_g, by * BN : (by + 1) * BN, k_iter * BK : (k_iter + 1) * BK], Ws)
                        T.gemm(Xs, Ws, C, transpose_B=True)

                for _af in T.serial(is_active_full_v):
                    for i, j in T.Parallel(BM, BN):
                        if i < row_cnt:
                            raw_v = C[i, j]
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
                            Y[safe_row + i, by * BN + j] = T.Cast(out_ts, act_v)

                for _ap in T.serial(is_active_part_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N):
                            raw_v = C[i, j]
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
                            Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                            Y[m_idx, n_idx] = T.Cast(out_ts, C[i, j])

        return gmm_fwd_t

    if has_existing_out:

        @T.prim_func
        def gmm_fwd_ext(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, K, N), ts),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            ExistingOut: T.Tensor((M, N), ext_ts),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
                T.use_swizzle(panel_size=10)
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((BK, BN), ts)
                C = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_active_full_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")
                is_tail_v = T.alloc_var("int32")

                g = TileGroup[bx]
                row_start = TileRowStart[bx]
                row_cnt = TileRowCount[bx]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
                is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N), 1, 0)
                is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
                is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

                T.clear(C)
                for _active in T.serial(is_active_v):
                    for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, by * BN : (by + 1) * BN], Ws)
                        T.gemm(Xs, Ws, C)

                for _af in T.serial(is_active_full_v):
                    for i, j in T.Parallel(BM, BN):
                        if i < row_cnt:
                            m_idx = safe_row + i
                            n_idx = by * BN + j
                            raw_v = C[i, j]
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
                            Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                for _ap in T.serial(is_active_part_v):
                    for i, j in T.Parallel(BM, BN):
                        n_idx = by * BN + j
                        if (i < row_cnt) & (n_idx < N):
                            m_idx = safe_row + i
                            raw_v = C[i, j]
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
                            Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                for _tail in T.serial(is_tail_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = row_start + i
                        n_idx = by * BN + j
                        if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                            Y[m_idx, n_idx] = T.Cast(out_ts, ExistingOut[m_idx, n_idx])

        return gmm_fwd_ext

    @T.prim_func
    def gmm_fwd(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, K, N), ts),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        Y: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(MAX_TILES, T.ceildiv(N, BN), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=10)
            Xs = T.alloc_shared((BM, BK), ts)
            Ws = T.alloc_shared((BK, BN), ts)
            C = T.alloc_fragment((BM, BN), accum)

            is_active_v = T.alloc_var("int32")
            is_active_full_v = T.alloc_var("int32")
            is_active_part_v = T.alloc_var("int32")
            is_tail_v = T.alloc_var("int32")

            g = TileGroup[bx]
            row_start = TileRowStart[bx]
            row_cnt = TileRowCount[bx]
            safe_g = T.if_then_else(g >= 0, g, 0)
            safe_row = T.if_then_else(g >= 0, row_start, 0)
            is_active_v = T.if_then_else((g >= 0) & (row_cnt > 0), 1, 0)
            is_active_full_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN <= N), 1, 0)
            is_active_part_v = T.if_then_else((g >= 0) & (row_cnt > 0) & ((by + 1) * BN > N), 1, 0)
            is_tail_v = T.if_then_else((g == -2) & (row_cnt > 0), 1, 0)

            T.clear(C)
            for _active in T.serial(is_active_v):
                for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                    T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                    T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, by * BN : (by + 1) * BN], Ws)
                    T.gemm(Xs, Ws, C)

            for _af in T.serial(is_active_full_v):
                for i, j in T.Parallel(BM, BN):
                    if i < row_cnt:
                        raw_v = C[i, j]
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
                        Y[safe_row + i, by * BN + j] = T.Cast(out_ts, act_v)

            for _ap in T.serial(is_active_part_v):
                for i, j in T.Parallel(BM, BN):
                    n_idx = by * BN + j
                    if (i < row_cnt) & (n_idx < N):
                        raw_v = C[i, j]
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
                        Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

            for _tail in T.serial(is_tail_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = row_start + i
                    n_idx = by * BN + j
                    if (i < row_cnt) & (m_idx < M) & (n_idx < N):
                        Y[m_idx, n_idx] = T.Cast(out_ts, C[i, j])

    return gmm_fwd


def make_fwd_persistent_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int,
    block_n: int,
    block_k: int,
    num_sms: int,
    dtype,
    out_dtype=None,
    transpose_rhs: bool = False,
    fuse_act=None,
    group_size_m: int = 8,
    threads: int = 256,
    num_stages: int = 4,
):
    """Build the persistent SM-count Blackwell SM100 Tensor-Core forward ``@T.prim_func``.

    Grid: ``(NUM_SMS,)`` where ``NUM_SMS`` matches active GPU SM capacity (e.g.
    ``148`` on 1-GPU B300 and ``132`` on multi-GPU to reserve 16 SMs for
    concurrent NCCL collectives). Eliminates per-tile CTA launch/teardown and
    ``tcgen05`` TMEM alloc/dealloc barriers across large-M MoE workloads.

    Each persistent CTA walks ``tile_id = bx, bx + NUM_SMS, ... < total_active_tiles``
    in L2-swizzled ``(m_tile, n_tile)`` super-groups (``GROUP_SIZE_M = 8`` for
    ``avg_rows >= 256`` so SMs share expert weights ``Rhs[g]`` in L2), runs a
    ``stages``-deep TMA ``T.Pipelined`` Tensor-Core K-loop guarded by
    ``for _active in T.serial(is_active_v):`` (zero runtime ``if`` wrapping
    ``T.copy``, ``T.gemm``, ``T.Pipelined``, or ``T.Parallel``), applies optional
    unary FP32 activation epilogues (``"relu2"``, ``"silu"``, ``"gelu"``), and
    cleanly zeros any unassigned trailing rows ``[GroupEnds[G - 1], M)``.
    """
    canonical_act = _normalize_fuse_act(fuse_act)
    if canonical_act in _GATED_FUSE_ACTS:
        raise ValueError(f"make_fwd_persistent_prim_func supports unary fuse_act only, got {canonical_act!r}.")
    ts = _dtype_str(dtype)
    resolved_out_dtype = dtype
    if out_dtype is not None:
        resolved_out_dtype = out_dtype
    out_ts = _dtype_str(resolved_out_dtype)
    accum = "float32"
    M, N, K = int(m), int(n), int(k)
    G = int(num_groups)
    BM, BN, BK = int(block_m), int(block_n), int(block_k)
    MAX_TILES = _max_m_tiles(M, BM, G)
    NUM_PID_N = (N + BN - 1) // BN
    MAX_TOTAL_TILES = MAX_TILES * NUM_PID_N
    NUM_SMS = max(1, min(int(num_sms), MAX_TOTAL_TILES))
    k_tiles = (K + BK - 1) // BK
    stages = max(1, min(int(num_stages), k_tiles))
    eff_threads = int(threads)
    if BM < 128 and eff_threads > 128:
        eff_threads = 128
    even_n = (N % BN) == 0
    GROUP_SIZE_M = max(1, int(group_size_m))
    if NUM_PID_N <= 1:
        GROUP_SIZE_M = 1
    use_swizzle_m = GROUP_SIZE_M > 1
    num_pid_in_group = GROUP_SIZE_M * NUM_PID_N

    use_relu2 = canonical_act == "relu2"
    use_silu = canonical_act == "silu"
    use_gelu = canonical_act == "gelu"
    neg_log2e = _NEG_LOG2E
    neg_two_log2e = _NEG_TWO_LOG2E
    gelu_c = _GELU_C
    gelu_a = _GELU_A

    if transpose_rhs:

        @T.prim_func
        def gmm_fwd_persistent_t(
            Lhs: T.Tensor((M, K), ts),
            Rhs: T.Tensor((G, N, K), ts),
            GroupEnds: T.Tensor((G,), "int32"),
            TileGroup: T.Tensor((MAX_TILES,), "int32"),
            TileRowStart: T.Tensor((MAX_TILES,), "int32"),
            TileRowCount: T.Tensor((MAX_TILES,), "int32"),
            NumActiveTiles: T.Tensor((1,), "int32"),
            Y: T.Tensor((M, N), out_ts),
        ):
            with T.Kernel(NUM_SMS, threads=eff_threads) as bx:
                Xs = T.alloc_shared((BM, BK), ts)
                Ws = T.alloc_shared((BN, BK), ts)
                C = T.alloc_fragment((BM, BN), accum)

                is_active_v = T.alloc_var("int32")
                is_active_full_v = T.alloc_var("int32")
                is_active_part_v = T.alloc_var("int32")

                active_m_tiles = T.min(T.max(0, NumActiveTiles[0]), MAX_TILES)
                total_active_tiles = active_m_tiles * NUM_PID_N
                n_active_iters = T.if_then_else(
                    bx < total_active_tiles,
                    (total_active_tiles - 1 - bx) // NUM_SMS + 1,
                    0,
                )

                for step in T.serial(n_active_iters):
                    tile_id = bx + step * NUM_SMS
                    if use_swizzle_m:
                        group_id = tile_id // num_pid_in_group
                        first_m = group_id * GROUP_SIZE_M
                        group_size_m_dyn = T.max(1, T.min(active_m_tiles - first_m, GROUP_SIZE_M))
                        pid_in_group = tile_id - group_id * num_pid_in_group
                        m_tile = first_m + (pid_in_group % group_size_m_dyn)
                        n_tile = pid_in_group // group_size_m_dyn
                    else:
                        m_tile = tile_id // NUM_PID_N
                        n_tile = tile_id - m_tile * NUM_PID_N

                    safe_m_tile = T.min(T.max(0, m_tile), MAX_TILES - 1)
                    safe_n_tile = T.min(T.max(0, n_tile), NUM_PID_N - 1)
                    g = TileGroup[safe_m_tile]
                    row_start = TileRowStart[safe_m_tile]
                    row_cnt = TileRowCount[safe_m_tile]
                    safe_g = T.if_then_else(g >= 0, g, 0)
                    safe_row = T.if_then_else(g >= 0, row_start, 0)
                    n_base = safe_n_tile * BN

                    is_active_v = T.if_then_else((tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0), 1, 0)
                    is_active_full_v = T.if_then_else(
                        (tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0) & (n_base + BN <= N),
                        1,
                        0,
                    )
                    is_active_part_v = T.if_then_else(
                        (tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0) & (n_base + BN > N),
                        1,
                        0,
                    )

                    T.clear(C)
                    for _active in T.serial(is_active_v):
                        for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                            T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                            T.copy(Rhs[safe_g, n_base : n_base + BN, k_iter * BK : (k_iter + 1) * BK], Ws)
                            T.gemm(Xs, Ws, C, transpose_B=True)

                    if even_n:
                        for _af in T.serial(is_active_v):
                            for i, j in T.Parallel(BM, BN):
                                if i < row_cnt:
                                    raw_v = C[i, j]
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
                                    Y[safe_row + i, n_base + j] = T.Cast(out_ts, act_v)
                    else:
                        for _af in T.serial(is_active_full_v):
                            for i, j in T.Parallel(BM, BN):
                                if i < row_cnt:
                                    raw_v = C[i, j]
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
                                    Y[safe_row + i, n_base + j] = T.Cast(out_ts, act_v)

                        for _ap in T.serial(is_active_part_v):
                            for i, j in T.Parallel(BM, BN):
                                n_idx = n_base + j
                                if (i < row_cnt) & (n_idx < N):
                                    raw_v = C[i, j]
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
                                    Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

                total_active_rows = T.min(T.max(0, GroupEnds[G - 1]), M)
                tail_rows = M - total_active_rows
                num_tail_m = (tail_rows + BM - 1) // BM
                num_tail_tiles = num_tail_m * NUM_PID_N
                n_tail_iters = T.if_then_else(
                    bx < num_tail_tiles,
                    (num_tail_tiles - 1 - bx) // NUM_SMS + 1,
                    0,
                )
                for t_step in T.serial(n_tail_iters):
                    tail_id = bx + t_step * NUM_SMS
                    tail_m = tail_id // NUM_PID_N
                    tail_n = tail_id - tail_m * NUM_PID_N
                    t_row_start = total_active_rows + tail_m * BM
                    t_n_base = tail_n * BN
                    for i, j in T.Parallel(BM, BN):
                        m_idx = t_row_start + i
                        n_idx = t_n_base + j
                        if (m_idx < M) & (n_idx < N):
                            Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

        return gmm_fwd_persistent_t

    @T.prim_func
    def gmm_fwd_persistent(
        Lhs: T.Tensor((M, K), ts),
        Rhs: T.Tensor((G, K, N), ts),
        GroupEnds: T.Tensor((G,), "int32"),
        TileGroup: T.Tensor((MAX_TILES,), "int32"),
        TileRowStart: T.Tensor((MAX_TILES,), "int32"),
        TileRowCount: T.Tensor((MAX_TILES,), "int32"),
        NumActiveTiles: T.Tensor((1,), "int32"),
        Y: T.Tensor((M, N), out_ts),
    ):
        with T.Kernel(NUM_SMS, threads=eff_threads) as bx:
            Xs = T.alloc_shared((BM, BK), ts)
            Ws = T.alloc_shared((BK, BN), ts)
            C = T.alloc_fragment((BM, BN), accum)

            is_active_v = T.alloc_var("int32")
            is_active_full_v = T.alloc_var("int32")
            is_active_part_v = T.alloc_var("int32")

            active_m_tiles = T.min(T.max(0, NumActiveTiles[0]), MAX_TILES)
            total_active_tiles = active_m_tiles * NUM_PID_N
            n_active_iters = T.if_then_else(
                bx < total_active_tiles,
                (total_active_tiles - 1 - bx) // NUM_SMS + 1,
                0,
            )

            for step in T.serial(n_active_iters):
                tile_id = bx + step * NUM_SMS
                if use_swizzle_m:
                    group_id = tile_id // num_pid_in_group
                    first_m = group_id * GROUP_SIZE_M
                    group_size_m_dyn = T.max(1, T.min(active_m_tiles - first_m, GROUP_SIZE_M))
                    pid_in_group = tile_id - group_id * num_pid_in_group
                    m_tile = first_m + (pid_in_group % group_size_m_dyn)
                    n_tile = pid_in_group // group_size_m_dyn
                else:
                    m_tile = tile_id // NUM_PID_N
                    n_tile = tile_id - m_tile * NUM_PID_N

                safe_m_tile = T.min(T.max(0, m_tile), MAX_TILES - 1)
                safe_n_tile = T.min(T.max(0, n_tile), NUM_PID_N - 1)
                g = TileGroup[safe_m_tile]
                row_start = TileRowStart[safe_m_tile]
                row_cnt = TileRowCount[safe_m_tile]
                safe_g = T.if_then_else(g >= 0, g, 0)
                safe_row = T.if_then_else(g >= 0, row_start, 0)
                n_base = safe_n_tile * BN

                is_active_v = T.if_then_else((tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0), 1, 0)
                is_active_full_v = T.if_then_else(
                    (tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0) & (n_base + BN <= N),
                    1,
                    0,
                )
                is_active_part_v = T.if_then_else(
                    (tile_id < total_active_tiles) & (g >= 0) & (row_cnt > 0) & (n_base + BN > N),
                    1,
                    0,
                )

                T.clear(C)
                for _active in T.serial(is_active_v):
                    for k_iter in T.Pipelined(k_tiles, num_stages=stages):
                        T.copy(Lhs[safe_row : safe_row + BM, k_iter * BK : (k_iter + 1) * BK], Xs)
                        T.copy(Rhs[safe_g, k_iter * BK : (k_iter + 1) * BK, n_base : n_base + BN], Ws)
                        T.gemm(Xs, Ws, C)

                if even_n:
                    for _af in T.serial(is_active_v):
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                raw_v = C[i, j]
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
                                Y[safe_row + i, n_base + j] = T.Cast(out_ts, act_v)
                else:
                    for _af in T.serial(is_active_full_v):
                        for i, j in T.Parallel(BM, BN):
                            if i < row_cnt:
                                raw_v = C[i, j]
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
                                Y[safe_row + i, n_base + j] = T.Cast(out_ts, act_v)

                    for _ap in T.serial(is_active_part_v):
                        for i, j in T.Parallel(BM, BN):
                            n_idx = n_base + j
                            if (i < row_cnt) & (n_idx < N):
                                raw_v = C[i, j]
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
                                Y[safe_row + i, n_idx] = T.Cast(out_ts, act_v)

            total_active_rows = T.min(T.max(0, GroupEnds[G - 1]), M)
            tail_rows = M - total_active_rows
            num_tail_m = (tail_rows + BM - 1) // BM
            num_tail_tiles = num_tail_m * NUM_PID_N
            n_tail_iters = T.if_then_else(
                bx < num_tail_tiles,
                (num_tail_tiles - 1 - bx) // NUM_SMS + 1,
                0,
            )
            for t_step in T.serial(n_tail_iters):
                tail_id = bx + t_step * NUM_SMS
                tail_m = tail_id // NUM_PID_N
                tail_n = tail_id - tail_m * NUM_PID_N
                t_row_start = total_active_rows + tail_m * BM
                t_n_base = tail_n * BN
                for i, j in T.Parallel(BM, BN):
                    m_idx = t_row_start + i
                    n_idx = t_n_base + j
                    if (m_idx < M) & (n_idx < N):
                        Y[m_idx, n_idx] = T.Cast(out_ts, 0.0)

    return gmm_fwd_persistent


def make_act_fwd_prim_func(
    *,
    m: int,
    n_pre: int,
    fuse_act: str,
    pre_dtype,
    out_dtype,
    existing_dtype=None,
    has_existing_out: bool = False,
    threads: int = 128,
):
    """Build a vectorized streaming elementwise activation forward ``@T.prim_func`` for VJP pre-act saves."""
    canonical_act, base_act, act_limit = _parse_fuse_act(fuse_act)
    if canonical_act is None:
        raise ValueError("make_act_fwd_prim_func requires a non-None fuse_act.")
    is_gated = canonical_act in _GATED_FUSE_ACTS
    M, N_PRE = int(m), int(n_pre)
    N_OUT = N_PRE
    if is_gated:
        N_OUT = N_PRE // 2
    pre_ts = _dtype_str(pre_dtype)
    out_ts = _dtype_str(out_dtype)
    resolved_ext_dtype = out_dtype
    if existing_dtype is not None:
        resolved_ext_dtype = existing_dtype
    ext_ts = _dtype_str(resolved_ext_dtype)
    accum = "float32"
    BM = 16
    if M >= 64:
        BM = 32
    BN = 128
    if N_OUT >= 256:
        BN = 256
    eff_threads = int(threads)
    if BN == 256:
        eff_threads = 256
    use_relu2 = base_act == "relu2"
    use_silu = base_act == "silu"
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
        def gmm_act_fwd_ext(
            Pre: T.Tensor((M, N_PRE), pre_ts),
            ExistingOut: T.Tensor((M, N_OUT), ext_ts),
            Y: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N_OUT, BN), threads=eff_threads) as (bx, by):
                is_full_n_v = T.alloc_var("int32")
                is_part_n_v = T.alloc_var("int32")
                is_full_n_v = T.if_then_else((by + 1) * BN <= N_OUT, 1, 0)
                is_part_n_v = T.if_then_else((by + 1) * BN > N_OUT, 1, 0)

                for _fn in T.serial(is_full_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        if m_idx < M:
                            n_idx = by * BN + j
                            if is_gated:
                                gv = T.Cast(accum, Pre[m_idx, n_idx])
                                uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            else:
                                xv = T.Cast(accum, Pre[m_idx, n_idx])
                                if use_relu2:
                                    r = T.max(xv, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(xv))
                                    sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = xv * sig
                                else:
                                    inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * xv * (1.0 + tanh_v)
                            Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

                for _pn in T.serial(is_part_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        n_idx = by * BN + j
                        if (m_idx < M) & (n_idx < N_OUT):
                            if is_gated:
                                gv = T.Cast(accum, Pre[m_idx, n_idx])
                                uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                                if use_swiglu:
                                    e = T.exp2(neg_log2e * T.abs(gv))
                                    sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gv * sig) * uv
                                elif use_clamped_swiglu:
                                    gc = T.min(gv, act_lim)
                                    uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                    e = T.exp2(neg_log2e * T.abs(gc))
                                    sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = (gc * sig) * uc
                                else:
                                    inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                            else:
                                xv = T.Cast(accum, Pre[m_idx, n_idx])
                                if use_relu2:
                                    r = T.max(xv, 0.0)
                                    act_v = r * r
                                elif use_silu:
                                    e = T.exp2(neg_log2e * T.abs(xv))
                                    sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                    act_v = xv * sig
                                else:
                                    inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                                    z = T.exp2(neg_two_log2e * T.abs(inner))
                                    t = (1.0 - z) / (1.0 + z)
                                    tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                    act_v = 0.5 * xv * (1.0 + tanh_v)
                            Y[m_idx, n_idx] = T.Cast(out_ts, act_v + T.Cast(accum, ExistingOut[m_idx, n_idx]))

        return gmm_act_fwd_ext

    @T.prim_func
    def gmm_act_fwd(
        Pre: T.Tensor((M, N_PRE), pre_ts),
        Y: T.Tensor((M, N_OUT), out_ts),
    ):
        with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N_OUT, BN), threads=eff_threads) as (bx, by):
            is_full_n_v = T.alloc_var("int32")
            is_part_n_v = T.alloc_var("int32")
            is_full_n_v = T.if_then_else((by + 1) * BN <= N_OUT, 1, 0)
            is_part_n_v = T.if_then_else((by + 1) * BN > N_OUT, 1, 0)

            for _fn in T.serial(is_full_n_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = bx * BM + i
                    if m_idx < M:
                        n_idx = by * BN + j
                        if is_gated:
                            gv = T.Cast(accum, Pre[m_idx, n_idx])
                            uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                        else:
                            xv = T.Cast(accum, Pre[m_idx, n_idx])
                            if use_relu2:
                                r = T.max(xv, 0.0)
                                act_v = r * r
                            elif use_silu:
                                e = T.exp2(neg_log2e * T.abs(xv))
                                sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = xv * sig
                            else:
                                inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = 0.5 * xv * (1.0 + tanh_v)
                        Y[m_idx, n_idx] = T.Cast(out_ts, act_v)

            for _pn in T.serial(is_part_n_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = bx * BM + i
                    n_idx = by * BN + j
                    if (m_idx < M) & (n_idx < N_OUT):
                        if is_gated:
                            gv = T.Cast(accum, Pre[m_idx, n_idx])
                            uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gv * sig) * uv
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = (gc * sig) * uc
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = (0.5 * gv * (1.0 + tanh_v)) * uv
                        else:
                            xv = T.Cast(accum, Pre[m_idx, n_idx])
                            if use_relu2:
                                r = T.max(xv, 0.0)
                                act_v = r * r
                            elif use_silu:
                                e = T.exp2(neg_log2e * T.abs(xv))
                                sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_v = xv * sig
                            else:
                                inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                act_v = 0.5 * xv * (1.0 + tanh_v)
                        Y[m_idx, n_idx] = T.Cast(out_ts, act_v)

    return gmm_act_fwd


def make_act_bwd_prim_func(
    *,
    m: int,
    n_pre: int,
    fuse_act: str,
    saved_dtype,
    dout_dtype,
    out_dtype,
    from_output: bool = False,
    threads: int = 128,
):
    """Build a vectorized streaming elementwise activation backward ``@T.prim_func``.

    When ``fuse_act == "relu2"`` and ``from_output=True``, consumes the already
    saved output ``y = relu(x)^2`` directly via ``d/dx = 2 * sqrt(max(y, 0))``
    with zero extra pre-activation HBM memory.
    """
    canonical_act, base_act, act_limit = _parse_fuse_act(fuse_act)
    if canonical_act is None:
        raise ValueError("make_act_bwd_prim_func requires a non-None fuse_act.")
    is_gated = canonical_act in _GATED_FUSE_ACTS
    M, N_PRE = int(m), int(n_pre)
    N_OUT = N_PRE
    if is_gated:
        N_OUT = N_PRE // 2
    saved_ts = _dtype_str(saved_dtype)
    dout_ts = _dtype_str(dout_dtype)
    out_ts = _dtype_str(out_dtype)
    accum = "float32"
    BM = 16
    if M >= 64:
        BM = 32
    BN = 128
    if N_OUT >= 256:
        BN = 256
    eff_threads = int(threads)
    if BN == 256:
        eff_threads = 256
    use_relu2 = base_act == "relu2"
    use_silu = base_act == "silu"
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

    if from_output:
        if canonical_act != "relu2":
            raise ValueError(f"from_output=True is only supported for fuse_act='relu2', got {canonical_act!r}.")

        @T.prim_func
        def gmm_relu2_bwd_from_y(
            SavedY: T.Tensor((M, N_OUT), saved_ts),
            dOut: T.Tensor((M, N_OUT), dout_ts),
            dPre: T.Tensor((M, N_OUT), out_ts),
        ):
            with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N_OUT, BN), threads=eff_threads) as (bx, by):
                is_full_n_v = T.alloc_var("int32")
                is_part_n_v = T.alloc_var("int32")
                is_full_n_v = T.if_then_else((by + 1) * BN <= N_OUT, 1, 0)
                is_part_n_v = T.if_then_else((by + 1) * BN > N_OUT, 1, 0)

                for _fn in T.serial(is_full_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        if m_idx < M:
                            n_idx = by * BN + j
                            y_v = T.max(T.Cast(accum, SavedY[m_idx, n_idx]), 0.0)
                            d_v = T.Cast(accum, dOut[m_idx, n_idx]) * (2.0 * T.sqrt(y_v))
                            dPre[m_idx, n_idx] = T.Cast(out_ts, d_v)

                for _pn in T.serial(is_part_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        n_idx = by * BN + j
                        if (m_idx < M) & (n_idx < N_OUT):
                            y_v = T.max(T.Cast(accum, SavedY[m_idx, n_idx]), 0.0)
                            d_v = T.Cast(accum, dOut[m_idx, n_idx]) * (2.0 * T.sqrt(y_v))
                            dPre[m_idx, n_idx] = T.Cast(out_ts, d_v)

        return gmm_relu2_bwd_from_y

    if is_gated:

        @T.prim_func
        def gmm_gated_act_bwd(
            Pre: T.Tensor((M, N_PRE), saved_ts),
            dOut: T.Tensor((M, N_OUT), dout_ts),
            dPre: T.Tensor((M, N_PRE), out_ts),
        ):
            with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N_OUT, BN), threads=eff_threads) as (bx, by):
                is_full_n_v = T.alloc_var("int32")
                is_part_n_v = T.alloc_var("int32")
                is_full_n_v = T.if_then_else((by + 1) * BN <= N_OUT, 1, 0)
                is_part_n_v = T.if_then_else((by + 1) * BN > N_OUT, 1, 0)

                for _fn in T.serial(is_full_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        if m_idx < M:
                            n_idx = by * BN + j
                            gv = T.Cast(accum, Pre[m_idx, n_idx])
                            uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                            dv = T.Cast(accum, dOut[m_idx, n_idx])
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_g = gv * sig
                                d_act_g = sig * (1.0 + gv * (1.0 - sig))
                                d_g = dv * uv * d_act_g
                                d_u = dv * act_g
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_g = gc * sig
                                d_act_g = sig * (1.0 + gc * (1.0 - sig))
                                d_g = T.if_then_else(gv <= act_lim, dv * uc * d_act_g, 0.0)
                                d_u = T.if_then_else((uv >= neg_act_lim) & (uv <= act_lim), dv * act_g, 0.0)
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                sech2 = 1.0 - tanh_v * tanh_v
                                act_g = 0.5 * gv * (1.0 + tanh_v)
                                d_act_g = 0.5 * (1.0 + tanh_v) + 0.5 * gv * sech2 * gelu_c * (
                                    1.0 + 3.0 * gelu_a * gv * gv
                                )
                                d_g = dv * uv * d_act_g
                                d_u = dv * act_g
                            dPre[m_idx, n_idx] = T.Cast(out_ts, d_g)
                            dPre[m_idx, N_OUT + n_idx] = T.Cast(out_ts, d_u)

                for _pn in T.serial(is_part_n_v):
                    for i, j in T.Parallel(BM, BN):
                        m_idx = bx * BM + i
                        n_idx = by * BN + j
                        if (m_idx < M) & (n_idx < N_OUT):
                            gv = T.Cast(accum, Pre[m_idx, n_idx])
                            uv = T.Cast(accum, Pre[m_idx, N_OUT + n_idx])
                            dv = T.Cast(accum, dOut[m_idx, n_idx])
                            if use_swiglu:
                                e = T.exp2(neg_log2e * T.abs(gv))
                                sig = T.if_then_else(gv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_g = gv * sig
                                d_act_g = sig * (1.0 + gv * (1.0 - sig))
                                d_g = dv * uv * d_act_g
                                d_u = dv * act_g
                            elif use_clamped_swiglu:
                                gc = T.min(gv, act_lim)
                                uc = T.max(T.min(uv, act_lim), neg_act_lim)
                                e = T.exp2(neg_log2e * T.abs(gc))
                                sig = T.if_then_else(gc >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                                act_g = gc * sig
                                d_act_g = sig * (1.0 + gc * (1.0 - sig))
                                d_g = T.if_then_else(gv <= act_lim, dv * uc * d_act_g, 0.0)
                                d_u = T.if_then_else((uv >= neg_act_lim) & (uv <= act_lim), dv * act_g, 0.0)
                            else:
                                inner = gelu_c * (gv + gelu_a * gv * gv * gv)
                                z = T.exp2(neg_two_log2e * T.abs(inner))
                                t = (1.0 - z) / (1.0 + z)
                                tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                                sech2 = 1.0 - tanh_v * tanh_v
                                act_g = 0.5 * gv * (1.0 + tanh_v)
                                d_act_g = 0.5 * (1.0 + tanh_v) + 0.5 * gv * sech2 * gelu_c * (
                                    1.0 + 3.0 * gelu_a * gv * gv
                                )
                                d_g = dv * uv * d_act_g
                                d_u = dv * act_g
                            dPre[m_idx, n_idx] = T.Cast(out_ts, d_g)
                            dPre[m_idx, N_OUT + n_idx] = T.Cast(out_ts, d_u)

        return gmm_gated_act_bwd

    @T.prim_func
    def gmm_unary_act_bwd(
        Pre: T.Tensor((M, N_OUT), saved_ts),
        dOut: T.Tensor((M, N_OUT), dout_ts),
        dPre: T.Tensor((M, N_OUT), out_ts),
    ):
        with T.Kernel(T.ceildiv(M, BM), T.ceildiv(N_OUT, BN), threads=eff_threads) as (bx, by):
            is_full_n_v = T.alloc_var("int32")
            is_part_n_v = T.alloc_var("int32")
            is_full_n_v = T.if_then_else((by + 1) * BN <= N_OUT, 1, 0)
            is_part_n_v = T.if_then_else((by + 1) * BN > N_OUT, 1, 0)

            for _fn in T.serial(is_full_n_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = bx * BM + i
                    if m_idx < M:
                        n_idx = by * BN + j
                        xv = T.Cast(accum, Pre[m_idx, n_idx])
                        dv = T.Cast(accum, dOut[m_idx, n_idx])
                        if use_relu2:
                            d_act = 2.0 * T.max(xv, 0.0)
                        elif use_silu:
                            e = T.exp2(neg_log2e * T.abs(xv))
                            sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                            d_act = sig * (1.0 + xv * (1.0 - sig))
                        else:
                            inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                            z = T.exp2(neg_two_log2e * T.abs(inner))
                            t = (1.0 - z) / (1.0 + z)
                            tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                            sech2 = 1.0 - tanh_v * tanh_v
                            d_act = 0.5 * (1.0 + tanh_v) + 0.5 * xv * sech2 * gelu_c * (1.0 + 3.0 * gelu_a * xv * xv)
                        dPre[m_idx, n_idx] = T.Cast(out_ts, dv * d_act)

            for _pn in T.serial(is_part_n_v):
                for i, j in T.Parallel(BM, BN):
                    m_idx = bx * BM + i
                    n_idx = by * BN + j
                    if (m_idx < M) & (n_idx < N_OUT):
                        xv = T.Cast(accum, Pre[m_idx, n_idx])
                        dv = T.Cast(accum, dOut[m_idx, n_idx])
                        if use_relu2:
                            d_act = 2.0 * T.max(xv, 0.0)
                        elif use_silu:
                            e = T.exp2(neg_log2e * T.abs(xv))
                            sig = T.if_then_else(xv >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
                            d_act = sig * (1.0 + xv * (1.0 - sig))
                        else:
                            inner = gelu_c * (xv + gelu_a * xv * xv * xv)
                            z = T.exp2(neg_two_log2e * T.abs(inner))
                            t = (1.0 - z) / (1.0 + z)
                            tanh_v = T.if_then_else(inner >= 0.0, t, 0.0 - t)
                            sech2 = 1.0 - tanh_v * tanh_v
                            d_act = 0.5 * (1.0 + tanh_v) + 0.5 * xv * sech2 * gelu_c * (1.0 + 3.0 * gelu_a * xv * xv)
                        dPre[m_idx, n_idx] = T.Cast(out_ts, dv * d_act)

    return gmm_unary_act_bwd


def make_rhs_bwd_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 128,
    transpose_rhs: bool = False,
    dtype=jnp.bfloat16,
    out_dtype=None,
    threads: int = 256,
    num_stages: int = 3,
):
    """Build the TMA-pipelined Blackwell SM100 RHS grouped-matmul backward ``@T.prim_func``.

    Computes ``dRhs[g] = Lhs[g_start:g_end].T @ dY[g_start:g_end]`` (or
    ``dY[g_start:g_end].T @ Lhs[g_start:g_end]`` when ``transpose_rhs=True``)
    for each group ``g`` using Blackwell SM100 Tensor Cores (``tcgen05`` +
    ``T.Pipelined`` async TMA copies + ``T.use_swizzle(10)``).

    Empty experts (``g_len == 0``) skip both the pipelined full-tile loop and
    the masked tail chunks via ``T.alloc_var("int32")`` flags and immediately
    write zeros to ``dRhs[gx]``. Experts with ``0 < full_m_tiles < stages``
    bypass ``T.Pipelined`` and accumulate cleanly through the masked tail-chunk
    loop so ``T.Pipelined`` never enters with fewer iterations than stages.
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
    max_full_tiles = M // BM
    has_full_tiles = max_full_tiles > 0
    stages = 1
    if has_full_tiles:
        stages = max(1, min(int(num_stages), max_full_tiles))
    out_m = BK
    if transpose_rhs:
        out_m = BN
    eff_threads = int(threads)
    if out_m < 128 and eff_threads > 128:
        eff_threads = 128

    if transpose_rhs:
        if has_full_tiles:

            @T.prim_func
            def gmm_rhs_bwd_t(
                Lhs: T.Tensor((M, K), ts),
                dY: T.Tensor((M, N), ts),
                GroupStarts: T.Tensor((G,), "int32"),
                GroupEnds: T.Tensor((G,), "int32"),
                dRhs: T.Tensor((G, N, K), out_ts),
            ):
                with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=eff_threads) as (nx, kx, gx):
                    T.use_swizzle(panel_size=10)
                    A_sh = T.alloc_shared((BM, BK), ts)
                    B_sh = T.alloc_shared((BM, BN), ts)
                    A_tail = T.alloc_shared((BM, BK), ts)
                    B_tail = T.alloc_shared((BM, BN), ts)
                    C_acc = T.alloc_fragment((BN, BK), accum)

                    has_pipe_v = T.alloc_var("int32")
                    is_full_k_v = T.alloc_var("int32")
                    is_part_k_v = T.alloc_var("int32")

                    g_start = GroupStarts[gx]
                    g_end = T.min(GroupEnds[gx], M)
                    g_len = T.max(0, g_end - g_start)
                    safe_g_start = T.min(g_start, M - 1)
                    full_m_tiles = g_len // BM
                    pipe_m_tiles = T.if_then_else(full_m_tiles >= stages, full_m_tiles, 0)
                    has_pipe_v = T.if_then_else(full_m_tiles >= stages, 1, 0)
                    tail_base_offset = pipe_m_tiles * BM
                    tail_rem = g_len - tail_base_offset
                    num_tail_chunks = (tail_rem + BM - 1) // BM
                    is_full_k_v = T.if_then_else((kx + 1) * BK <= K, 1, 0)
                    is_part_k_v = T.if_then_else((kx + 1) * BK > K, 1, 0)

                    T.clear(C_acc)
                    for _hf in T.serial(has_pipe_v):
                        for m_iter in T.Pipelined(pipe_m_tiles, num_stages=stages):
                            T.copy(
                                Lhs[
                                    safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                    kx * BK : (kx + 1) * BK,
                                ],
                                A_sh,
                            )
                            T.copy(
                                dY[
                                    safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                    nx * BN : (nx + 1) * BN,
                                ],
                                B_sh,
                            )
                            T.gemm(B_sh, A_sh, C_acc, transpose_A=True)

                    for tc in T.serial(num_tail_chunks):
                        chunk_row = safe_g_start + tail_base_offset + tc * BM
                        chunk_rem = T.min(BM, tail_rem - tc * BM)
                        for i, kk in T.Parallel(BM, BK):
                            r_idx = chunk_row + i
                            k_idx = kx * BK + kk
                            A_tail[i, kk] = T.if_then_else(
                                (i < chunk_rem) & (r_idx < M) & (k_idx < K),
                                Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                                T.Cast(ts, 0.0),
                            )
                        for i, j in T.Parallel(BM, BN):
                            r_idx = chunk_row + i
                            n_idx = nx * BN + j
                            B_tail[i, j] = T.if_then_else(
                                (i < chunk_rem) & (r_idx < M) & (n_idx < N),
                                dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                                T.Cast(ts, 0.0),
                            )
                        T.gemm(B_tail, A_tail, C_acc, transpose_A=True)

                    for _fk in T.serial(is_full_k_v):
                        for ni, ki in T.Parallel(BN, BK):
                            n_idx = nx * BN + ni
                            if n_idx < N:
                                dRhs[gx, n_idx, kx * BK + ki] = T.Cast(out_ts, C_acc[ni, ki])

                    for _pk in T.serial(is_part_k_v):
                        for ni, ki in T.Parallel(BN, BK):
                            n_idx = nx * BN + ni
                            k_idx = kx * BK + ki
                            if (n_idx < N) & (k_idx < K):
                                dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, C_acc[ni, ki])

            return gmm_rhs_bwd_t

        @T.prim_func
        def gmm_rhs_bwd_t_small(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            dRhs: T.Tensor((G, N, K), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=eff_threads) as (nx, kx, gx):
                T.use_swizzle(panel_size=10)
                A_tail = T.alloc_shared((BM, BK), ts)
                B_tail = T.alloc_shared((BM, BN), ts)
                C_acc = T.alloc_fragment((BN, BK), accum)

                has_tail_v = T.alloc_var("int32")
                is_full_k_v = T.alloc_var("int32")
                is_part_k_v = T.alloc_var("int32")

                g_start = GroupStarts[gx]
                g_end = T.min(GroupEnds[gx], M)
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)
                has_tail_v = T.if_then_else(g_len > 0, 1, 0)
                is_full_k_v = T.if_then_else((kx + 1) * BK <= K, 1, 0)
                is_part_k_v = T.if_then_else((kx + 1) * BK > K, 1, 0)

                T.clear(C_acc)
                for _t in T.serial(has_tail_v):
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
                    T.gemm(B_tail, A_tail, C_acc, transpose_A=True)

                for _fk in T.serial(is_full_k_v):
                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        if n_idx < N:
                            dRhs[gx, n_idx, kx * BK + ki] = T.Cast(out_ts, C_acc[ni, ki])

                for _pk in T.serial(is_part_k_v):
                    for ni, ki in T.Parallel(BN, BK):
                        n_idx = nx * BN + ni
                        k_idx = kx * BK + ki
                        if (n_idx < N) & (k_idx < K):
                            dRhs[gx, n_idx, k_idx] = T.Cast(out_ts, C_acc[ni, ki])

        return gmm_rhs_bwd_t_small

    if has_full_tiles:

        @T.prim_func
        def gmm_rhs_bwd(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            dRhs: T.Tensor((G, K, N), out_ts),
        ):
            with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=eff_threads) as (nx, kx, gx):
                T.use_swizzle(panel_size=10)
                A_sh = T.alloc_shared((BM, BK), ts)
                B_sh = T.alloc_shared((BM, BN), ts)
                A_tail = T.alloc_shared((BM, BK), ts)
                B_tail = T.alloc_shared((BM, BN), ts)
                C_acc = T.alloc_fragment((BK, BN), accum)

                has_pipe_v = T.alloc_var("int32")
                is_full_n_v = T.alloc_var("int32")
                is_part_n_v = T.alloc_var("int32")

                g_start = GroupStarts[gx]
                g_end = T.min(GroupEnds[gx], M)
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)
                full_m_tiles = g_len // BM
                pipe_m_tiles = T.if_then_else(full_m_tiles >= stages, full_m_tiles, 0)
                has_pipe_v = T.if_then_else(full_m_tiles >= stages, 1, 0)
                tail_base_offset = pipe_m_tiles * BM
                tail_rem = g_len - tail_base_offset
                num_tail_chunks = (tail_rem + BM - 1) // BM
                is_full_n_v = T.if_then_else((nx + 1) * BN <= N, 1, 0)
                is_part_n_v = T.if_then_else((nx + 1) * BN > N, 1, 0)

                T.clear(C_acc)
                for _hf in T.serial(has_pipe_v):
                    for m_iter in T.Pipelined(pipe_m_tiles, num_stages=stages):
                        T.copy(
                            Lhs[
                                safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                kx * BK : (kx + 1) * BK,
                            ],
                            A_sh,
                        )
                        T.copy(
                            dY[
                                safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                nx * BN : (nx + 1) * BN,
                            ],
                            B_sh,
                        )
                        T.gemm(A_sh, B_sh, C_acc, transpose_A=True)

                for tc in T.serial(num_tail_chunks):
                    chunk_row = safe_g_start + tail_base_offset + tc * BM
                    chunk_rem = T.min(BM, tail_rem - tc * BM)
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = chunk_row + i
                        k_idx = kx * BK + kk
                        A_tail[i, kk] = T.if_then_else(
                            (i < chunk_rem) & (r_idx < M) & (k_idx < K),
                            Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                            T.Cast(ts, 0.0),
                        )
                    for i, j in T.Parallel(BM, BN):
                        r_idx = chunk_row + i
                        n_idx = nx * BN + j
                        B_tail[i, j] = T.if_then_else(
                            (i < chunk_rem) & (r_idx < M) & (n_idx < N),
                            dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                            T.Cast(ts, 0.0),
                        )
                    T.gemm(A_tail, B_tail, C_acc, transpose_A=True)

                for _fn in T.serial(is_full_n_v):
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = kx * BK + ki
                        if k_idx < K:
                            dRhs[gx, k_idx, nx * BN + ni] = T.Cast(out_ts, C_acc[ki, ni])

                for _pn in T.serial(is_part_n_v):
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = kx * BK + ki
                        n_idx = nx * BN + ni
                        if (k_idx < K) & (n_idx < N):
                            dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, C_acc[ki, ni])

        return gmm_rhs_bwd

    @T.prim_func
    def gmm_rhs_bwd_small(
        Lhs: T.Tensor((M, K), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dRhs: T.Tensor((G, K, N), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(K, BK), G, threads=eff_threads) as (nx, kx, gx):
            T.use_swizzle(panel_size=10)
            A_tail = T.alloc_shared((BM, BK), ts)
            B_tail = T.alloc_shared((BM, BN), ts)
            C_acc = T.alloc_fragment((BK, BN), accum)

            has_tail_v = T.alloc_var("int32")
            is_full_n_v = T.alloc_var("int32")
            is_part_n_v = T.alloc_var("int32")

            g_start = GroupStarts[gx]
            g_end = T.min(GroupEnds[gx], M)
            g_len = T.max(0, g_end - g_start)
            safe_g_start = T.min(g_start, M - 1)
            has_tail_v = T.if_then_else(g_len > 0, 1, 0)
            is_full_n_v = T.if_then_else((nx + 1) * BN <= N, 1, 0)
            is_part_n_v = T.if_then_else((nx + 1) * BN > N, 1, 0)

            T.clear(C_acc)
            for _t in T.serial(has_tail_v):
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
                T.gemm(A_tail, B_tail, C_acc, transpose_A=True)

            for _fn in T.serial(is_full_n_v):
                for ki, ni in T.Parallel(BK, BN):
                    k_idx = kx * BK + ki
                    if k_idx < K:
                        dRhs[gx, k_idx, nx * BN + ni] = T.Cast(out_ts, C_acc[ki, ni])

            for _pn in T.serial(is_part_n_v):
                for ki, ni in T.Parallel(BK, BN):
                    k_idx = kx * BK + ki
                    n_idx = nx * BN + ni
                    if (k_idx < K) & (n_idx < N):
                        dRhs[gx, k_idx, n_idx] = T.Cast(out_ts, C_acc[ki, ni])

    return gmm_rhs_bwd_small


def make_rhs_bwd_persistent_prim_func(
    *,
    m: int,
    n: int,
    k: int,
    num_groups: int,
    num_sms: int,
    block_m: int = 64,
    block_k: int = 128,
    block_n: int = 128,
    transpose_rhs: bool = False,
    dtype=jnp.bfloat16,
    out_dtype=None,
    group_size_k: int = 8,
    threads: int = 256,
    num_stages: int = 4,
):
    """Build the persistent SM-count Blackwell SM100 RHS grouped-matmul backward ``@T.prim_func``.

    Grid: ``(NUM_SMS,)`` (148 on 1-GPU B300, ``num_sms - 16`` on multi-GPU to
    reserve 16 SMs for concurrent NCCL collectives). Walks expert-grouped
    L2-swizzled ``(g, k_tile, n_tile)`` super-groups so all SMs collaborate on
    the active expert's ``(Lhs[g], dY[g])`` slice in L2, eliminates per-tile
    ``tcgen05`` TMEM alloc/dealloc barriers, runs multi-stage TMA ``T.Pipelined``
    when ``full_m_tiles >= stages``, accumulates masked tail chunks (and short
    experts with ``0 < full_m_tiles < stages``) cleanly via ``A_tail``/``B_tail``,
    and writes exact zeros for empty experts (``g_len == 0``).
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
    NUM_PID_K = (K + BK - 1) // BK
    NUM_PID_N = (N + BN - 1) // BN
    TILES_PER_GROUP = NUM_PID_K * NUM_PID_N
    TOTAL_TILES = G * TILES_PER_GROUP
    NUM_SMS = max(1, min(int(num_sms), TOTAL_TILES))
    max_full_tiles = M // BM
    has_full_tiles = max_full_tiles > 0
    stages = 1
    if has_full_tiles:
        stages = max(1, min(int(num_stages), max_full_tiles))
    out_m = BK
    if transpose_rhs:
        out_m = BN
    eff_threads = int(threads)
    if out_m < 128 and eff_threads > 128:
        eff_threads = 128

    GROUP_SIZE_K = max(1, min(int(group_size_k), NUM_PID_K))
    if NUM_PID_N <= 1:
        GROUP_SIZE_K = 1
    use_swizzle_k = GROUP_SIZE_K > 1
    num_pid_in_group = GROUP_SIZE_K * NUM_PID_N
    even_k = (K % BK) == 0
    even_n = (N % BN) == 0

    if not has_full_tiles:
        return make_rhs_bwd_prim_func(
            m=M,
            n=N,
            k=K,
            num_groups=G,
            block_m=BM,
            block_k=BK,
            block_n=BN,
            transpose_rhs=transpose_rhs,
            dtype=dtype,
            out_dtype=resolved_out_dtype,
            threads=eff_threads,
            num_stages=stages,
        )

    if transpose_rhs:

        @T.prim_func
        def gmm_rhs_bwd_persistent_t(
            Lhs: T.Tensor((M, K), ts),
            dY: T.Tensor((M, N), ts),
            GroupStarts: T.Tensor((G,), "int32"),
            GroupEnds: T.Tensor((G,), "int32"),
            dRhs: T.Tensor((G, N, K), out_ts),
        ):
            with T.Kernel(NUM_SMS, threads=eff_threads) as bx:
                A_sh = T.alloc_shared((BM, BK), ts)
                B_sh = T.alloc_shared((BM, BN), ts)
                A_tail = T.alloc_shared((BM, BK), ts)
                B_tail = T.alloc_shared((BM, BN), ts)
                C_acc = T.alloc_fragment((BN, BK), accum)

                has_pipe_v = T.alloc_var("int32")
                is_full_k_v = T.alloc_var("int32")
                is_part_k_v = T.alloc_var("int32")

                n_iters = T.if_then_else(
                    bx < TOTAL_TILES,
                    (TOTAL_TILES - 1 - bx) // NUM_SMS + 1,
                    0,
                )

                for step in T.serial(n_iters):
                    tile_id = bx + step * NUM_SMS
                    g = tile_id // TILES_PER_GROUP
                    pid = tile_id - g * TILES_PER_GROUP
                    if use_swizzle_k:
                        group_id = pid // num_pid_in_group
                        first_k = group_id * GROUP_SIZE_K
                        group_size_k_dyn = T.max(1, T.min(NUM_PID_K - first_k, GROUP_SIZE_K))
                        pid_in_group = pid - group_id * num_pid_in_group
                        kx = first_k + (pid_in_group % group_size_k_dyn)
                        nx = pid_in_group // group_size_k_dyn
                    else:
                        kx = pid // NUM_PID_N
                        nx = pid - kx * NUM_PID_N

                    k_base = kx * BK
                    n_base = nx * BN
                    g_start = GroupStarts[g]
                    g_end = T.min(GroupEnds[g], M)
                    g_len = T.max(0, g_end - g_start)
                    safe_g_start = T.min(g_start, M - 1)
                    full_m_tiles = g_len // BM
                    pipe_m_tiles = T.if_then_else(full_m_tiles >= stages, full_m_tiles, 0)
                    has_pipe_v = T.if_then_else(full_m_tiles >= stages, 1, 0)
                    tail_base_offset = pipe_m_tiles * BM
                    tail_rem = g_len - tail_base_offset
                    num_tail_chunks = (tail_rem + BM - 1) // BM
                    is_full_k_v = T.if_then_else(k_base + BK <= K, 1, 0)
                    is_part_k_v = T.if_then_else(k_base + BK > K, 1, 0)

                    T.clear(C_acc)
                    for _hf in T.serial(has_pipe_v):
                        for m_iter in T.Pipelined(pipe_m_tiles, num_stages=stages):
                            T.copy(
                                Lhs[
                                    safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                    k_base : k_base + BK,
                                ],
                                A_sh,
                            )
                            T.copy(
                                dY[
                                    safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                    n_base : n_base + BN,
                                ],
                                B_sh,
                            )
                            T.gemm(B_sh, A_sh, C_acc, transpose_A=True)

                    for tc in T.serial(num_tail_chunks):
                        chunk_row = safe_g_start + tail_base_offset + tc * BM
                        chunk_rem = T.min(BM, tail_rem - tc * BM)
                        for i, kk in T.Parallel(BM, BK):
                            r_idx = chunk_row + i
                            k_idx = k_base + kk
                            A_tail[i, kk] = T.if_then_else(
                                (i < chunk_rem) & (r_idx < M) & (k_idx < K),
                                Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                                T.Cast(ts, 0.0),
                            )
                        for i, j in T.Parallel(BM, BN):
                            r_idx = chunk_row + i
                            n_idx = n_base + j
                            B_tail[i, j] = T.if_then_else(
                                (i < chunk_rem) & (r_idx < M) & (n_idx < N),
                                dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                                T.Cast(ts, 0.0),
                            )
                        T.gemm(B_tail, A_tail, C_acc, transpose_A=True)

                    if even_k and even_n:
                        for ni, ki in T.Parallel(BN, BK):
                            dRhs[g, n_base + ni, k_base + ki] = T.Cast(out_ts, C_acc[ni, ki])
                    elif even_k:
                        for ni, ki in T.Parallel(BN, BK):
                            n_idx = n_base + ni
                            if n_idx < N:
                                dRhs[g, n_idx, k_base + ki] = T.Cast(out_ts, C_acc[ni, ki])
                    else:
                        for _fk in T.serial(is_full_k_v):
                            for ni, ki in T.Parallel(BN, BK):
                                n_idx = n_base + ni
                                if n_idx < N:
                                    dRhs[g, n_idx, k_base + ki] = T.Cast(out_ts, C_acc[ni, ki])

                        for _pk in T.serial(is_part_k_v):
                            for ni, ki in T.Parallel(BN, BK):
                                n_idx = n_base + ni
                                k_idx = k_base + ki
                                if (n_idx < N) & (k_idx < K):
                                    dRhs[g, n_idx, k_idx] = T.Cast(out_ts, C_acc[ni, ki])

        return gmm_rhs_bwd_persistent_t

    @T.prim_func
    def gmm_rhs_bwd_persistent(
        Lhs: T.Tensor((M, K), ts),
        dY: T.Tensor((M, N), ts),
        GroupStarts: T.Tensor((G,), "int32"),
        GroupEnds: T.Tensor((G,), "int32"),
        dRhs: T.Tensor((G, K, N), out_ts),
    ):
        with T.Kernel(NUM_SMS, threads=eff_threads) as bx:
            A_sh = T.alloc_shared((BM, BK), ts)
            B_sh = T.alloc_shared((BM, BN), ts)
            A_tail = T.alloc_shared((BM, BK), ts)
            B_tail = T.alloc_shared((BM, BN), ts)
            C_acc = T.alloc_fragment((BK, BN), accum)

            has_pipe_v = T.alloc_var("int32")
            is_full_n_v = T.alloc_var("int32")
            is_part_n_v = T.alloc_var("int32")

            n_iters = T.if_then_else(
                bx < TOTAL_TILES,
                (TOTAL_TILES - 1 - bx) // NUM_SMS + 1,
                0,
            )

            for step in T.serial(n_iters):
                tile_id = bx + step * NUM_SMS
                g = tile_id // TILES_PER_GROUP
                pid = tile_id - g * TILES_PER_GROUP
                if use_swizzle_k:
                    group_id = pid // num_pid_in_group
                    first_k = group_id * GROUP_SIZE_K
                    group_size_k_dyn = T.max(1, T.min(NUM_PID_K - first_k, GROUP_SIZE_K))
                    pid_in_group = pid - group_id * num_pid_in_group
                    kx = first_k + (pid_in_group % group_size_k_dyn)
                    nx = pid_in_group // group_size_k_dyn
                else:
                    kx = pid // NUM_PID_N
                    nx = pid - kx * NUM_PID_N

                k_base = kx * BK
                n_base = nx * BN
                g_start = GroupStarts[g]
                g_end = T.min(GroupEnds[g], M)
                g_len = T.max(0, g_end - g_start)
                safe_g_start = T.min(g_start, M - 1)
                full_m_tiles = g_len // BM
                pipe_m_tiles = T.if_then_else(full_m_tiles >= stages, full_m_tiles, 0)
                has_pipe_v = T.if_then_else(full_m_tiles >= stages, 1, 0)
                tail_base_offset = pipe_m_tiles * BM
                tail_rem = g_len - tail_base_offset
                num_tail_chunks = (tail_rem + BM - 1) // BM
                is_full_n_v = T.if_then_else(n_base + BN <= N, 1, 0)
                is_part_n_v = T.if_then_else(n_base + BN > N, 1, 0)

                T.clear(C_acc)
                for _hf in T.serial(has_pipe_v):
                    for m_iter in T.Pipelined(pipe_m_tiles, num_stages=stages):
                        T.copy(
                            Lhs[
                                safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                k_base : k_base + BK,
                            ],
                            A_sh,
                        )
                        T.copy(
                            dY[
                                safe_g_start + m_iter * BM : safe_g_start + (m_iter + 1) * BM,
                                n_base : n_base + BN,
                            ],
                            B_sh,
                        )
                        T.gemm(A_sh, B_sh, C_acc, transpose_A=True)

                for tc in T.serial(num_tail_chunks):
                    chunk_row = safe_g_start + tail_base_offset + tc * BM
                    chunk_rem = T.min(BM, tail_rem - tc * BM)
                    for i, kk in T.Parallel(BM, BK):
                        r_idx = chunk_row + i
                        k_idx = k_base + kk
                        A_tail[i, kk] = T.if_then_else(
                            (i < chunk_rem) & (r_idx < M) & (k_idx < K),
                            Lhs[T.min(r_idx, M - 1), T.min(k_idx, K - 1)],
                            T.Cast(ts, 0.0),
                        )
                    for i, j in T.Parallel(BM, BN):
                        r_idx = chunk_row + i
                        n_idx = n_base + j
                        B_tail[i, j] = T.if_then_else(
                            (i < chunk_rem) & (r_idx < M) & (n_idx < N),
                            dY[T.min(r_idx, M - 1), T.min(n_idx, N - 1)],
                            T.Cast(ts, 0.0),
                        )
                    T.gemm(A_tail, B_tail, C_acc, transpose_A=True)

                if even_n and even_k:
                    for ki, ni in T.Parallel(BK, BN):
                        dRhs[g, k_base + ki, n_base + ni] = T.Cast(out_ts, C_acc[ki, ni])
                elif even_n:
                    for ki, ni in T.Parallel(BK, BN):
                        k_idx = k_base + ki
                        if k_idx < K:
                            dRhs[g, k_idx, n_base + ni] = T.Cast(out_ts, C_acc[ki, ni])
                else:
                    for _fn in T.serial(is_full_n_v):
                        for ki, ni in T.Parallel(BK, BN):
                            k_idx = k_base + ki
                            if k_idx < K:
                                dRhs[g, k_idx, n_base + ni] = T.Cast(out_ts, C_acc[ki, ni])

                    for _pn in T.serial(is_part_n_v):
                        for ki, ni in T.Parallel(BK, BN):
                            k_idx = k_base + ki
                            n_idx = n_base + ni
                            if (k_idx < K) & (n_idx < N):
                                dRhs[g, k_idx, n_idx] = T.Cast(out_ts, C_acc[ki, ni])

    return gmm_rhs_bwd_persistent


__all__ = [
    "_GATED_FUSE_ACTS",
    "_dtype_str",
    "_max_m_tiles",
    "_normalize_fuse_act",
    "_parse_fuse_act",
    "make_act_bwd_prim_func",
    "make_act_fwd_prim_func",
    "make_fwd_persistent_prim_func",
    "make_fwd_prim_func",
    "make_rhs_bwd_persistent_prim_func",
    "make_rhs_bwd_prim_func",
    "make_schedule_prim_func",
]
