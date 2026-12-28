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

"""Native TileLang ``@T.prim_func`` kernels for paged pool scoring + exact radix top-k.

Three native GPU kernels carry the entire operation with zero host/JAX compute:

1. :func:`make_paged_pool_score_prim_func` — Tensor-Core ``T.gemm`` Lightning
   Indexer pool scorer with early-exit on inactive pool blocks (zero dead HBM
   writes), ``same_page`` contiguous K loads, int64-safe addressing for large
   KV caches (``>= 2^31`` elements), optional multi-tile K loops keeping ``Q``
   resident in SMEM, fused ReLU + head-weighted sum in fp32, and swizzled SMEM.
2. :func:`make_paged_pool_radix_topk_prim_func` — Exact ``O(n_pools)`` zero-atomic
   bank-free 4-bit (16-bin) radix-select kernel (``BT = 256``) with fused Pass-0
   histogram during the single coalesced HBM load, dynamic early-exit when a bin
   matches the remaining budget exactly (``cnt == rk``), instant direct emit when
   ``valid_count == n_pools <= K``, dynamic ``SMEM_CAP = 16384`` residency even
   for long ``max_model_len`` caches, and ascending compaction matching
   ``jax.lax.top_k`` tie-breaking (lowest pool id wins) bitwise.
3. :func:`make_paged_pool_score_and_topk_prim_func` — Single-launch fused
   Tensor-Core scorer + SMEM radix top-k for pooled indexers (``k <= 512``,
   ``max_pools <= 2048``, e.g. GLM-5.3-Flash), eliminating the intermediate
   ``[T, max_pools]`` fp32 HBM ``Scores`` buffer and second kernel launch.
"""

import jax.numpy as jnp
import tilelang
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang paged_pool_topk: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _can_swizzle(rows: int, cols: int, ts: str) -> bool:
    row_bytes = cols * _elem_bytes(ts)
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and ((rows * row_bytes) % 1024 == 0)


def make_paged_pool_score_prim_func(
    *,
    total_rows: int,
    num_heads: int,
    head_dim: int,
    num_pages: int,
    pools_per_page: int,
    num_seqs: int,
    pages_per_seq: int,
    sm_scale: float,
    relu: bool,
    q_dtype,
    w_dtype,
    k_dtype,
    block_p: int = 64,
    block_h: int = 32,
    sub_tiles: int = 1,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build the Tensor-Core paged pool scoring ``@T.prim_func``.

    Uses exact IEEE-754 ``float32`` precision matching ``jax.lax.Precision.HIGHEST``:

    * Matching ``bfloat16``/``float16`` inputs run a single exact Tensor-Core MMA pass
      with ``float32`` accumulation (products are exact).
    * ``float32`` or mixed-dtype inputs use Ozaki-style BF16 residual splitting
      (up to 3 slices, 24-bit mantissa) on BF16 Tensor Cores with a single HBM read
      of ``Q`` and ``PoolPages``, eliminating TF32 10-bit truncation drift and pool
      top-k ranking flips vs XLA ``Precision.HIGHEST``.

    Grid: ``(ceildiv(max_pools, BP * sub_tiles), T)`` (or swapped when ``T > 65535``).

    Buffer contract (``out_idx=None``):
        ``(Q, W, PoolPages, BlockTables, SeqIds, NumPools, Scores)``
    """
    _ = num_stages
    q_ts = _dtype_str(q_dtype)
    w_ts = _dtype_str(w_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"

    T_ROWS = tilelang_dynamic("T_ROWS", "int32")
    H = int(num_heads)
    D = int(head_dim)
    NUM_PAGES = tilelang_dynamic("NUM_PAGES", "int32")
    POOLS_PER_PAGE = int(pools_per_page)
    NUM_SEQS = tilelang_dynamic("NUM_SEQS", "int32")
    PAGES_PER_SEQ = int(pages_per_seq)
    MAX_POOLS = PAGES_PER_SEQ * POOLS_PER_PAGE
    BP = int(block_p)
    BH = int(block_h)
    single_d_tile = D <= 128
    head_tiles = (H + BH - 1) // BH
    SUB_TILES = int(sub_tiles) if (single_d_tile and head_tiles == 1 and int(sub_tiles) > 1) else 1
    POOLS_PER_CTA = BP * SUB_TILES
    num_pool_blocks = (MAX_POOLS + POOLS_PER_CTA - 1) // POOLS_PER_CTA
    swap_grid = int(total_rows) > 65535
    grid_x = T_ROWS if swap_grid else num_pool_blocks
    grid_y = num_pool_blocks if swap_grid else T_ROWS
    scale_f = float(sm_scale)
    use_relu = bool(relu)
    D_TILE = max(16, ((D + 15) // 16) * 16) if single_d_tile else 64
    d_tile_aligned = (D % D_TILE) == 0
    h_aligned = (H % BH) == 0
    use_int64_cache_idx = (int(num_pages) * POOLS_PER_PAGE * D) >= 2_000_000_000
    same_page = (POOLS_PER_PAGE >= BP) and ((POOLS_PER_PAGE % BP) == 0)
    # Use native fp16/bf16 Tensor-Core path; for float16 only when aligned so no guarded
    # float16 load ever enters T.Parallel (avoids SM100 tl::pack_float16x4 codegen bug).
    exact_native = (
        (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or (d_tile_aligned and h_aligned))
    )
    comp_ts = q_ts if exact_native else "bfloat16"
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else (2 if q_ts == "float16" else 3)
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else (2 if k_ts == "float16" else 3)
    swz_q = _can_swizzle(BH, D_TILE, comp_ts)
    swz_k = _can_swizzle(BP, D_TILE, comp_ts)
    use_q_tcopy = exact_native and single_d_tile and h_aligned and d_tile_aligned and swz_q
    vec_k_bf16 = (not exact_native) and d_tile_aligned and (k_slices == 1) and (k_ts == comp_ts)
    vec_q_ozaki = (not exact_native) and h_aligned and d_tile_aligned and (q_ts == "float32") and (comp_ts == "bfloat16")
    use_k_tcopy = (
        same_page
        and single_d_tile
        and (exact_native or vec_k_bf16)
        and d_tile_aligned
        and swz_k
        and (not use_int64_cache_idx)
    )
    fast_q_resident = single_d_tile and (head_tiles == 1)

    @T.prim_func
    def paged_pool_score(
        Q: T.Tensor((T_ROWS, H, D), q_ts),
        W: T.Tensor((T_ROWS, H), w_ts),
        PoolPages: T.Tensor((NUM_PAGES, POOLS_PER_PAGE, D), k_ts),
        BlockTables: T.Tensor((NUM_SEQS, PAGES_PER_SEQ), "int32"),
        SeqIds: T.Tensor((T_ROWS,), "int32"),
        NumPools: T.Tensor((T_ROWS,), "int32"),
        Scores: T.Tensor((T_ROWS, MAX_POOLS), accum),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                tx = bx
                px = by
            else:
                px = bx
                tx = by
            tid = T.get_thread_binding(0)
            Q0_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            if q_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            if q_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            K0_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if k_slices >= 2:
                K1_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if k_slices >= 3:
                K2_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if swz_q:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
                if q_slices >= 2:
                    T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
                if q_slices >= 3:
                    T.annotate_layout({Q2_sh: tilelang.layout.make_swizzled_layout(Q2_sh)})
            if swz_k:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
                if k_slices >= 2:
                    T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})
                if k_slices >= 3:
                    T.annotate_layout({K2_sh: tilelang.layout.make_swizzled_layout(K2_sh)})

            S_frag = T.alloc_fragment((BH, BP), accum)
            if fast_q_resident:
                W_sh = T.alloc_shared((BH,), accum)
            else:
                W_loc = T.alloc_fragment((BH,), accum)
                tile_sum = T.alloc_fragment((BP,), accum)
            score_acc = T.alloc_fragment((BP,), accum)
            if not same_page:
                phys_sh = T.alloc_shared((max(256, BP),), "int32")
                off_sh = T.alloc_shared((max(256, BP),), "int32")
            if (not fast_q_resident) or (not same_page and (not d_tile_aligned or not (exact_native or vec_k_bf16))):
                valid_sh = T.alloc_shared((max(256, BP),), "int32")

            cta_start = px * POOLS_PER_CTA
            n_pools = T.min(T.max(NumPools[tx], 0), MAX_POOLS)
            has_work_i = T.alloc_var("int32")
            has_work_i = T.if_then_else(cta_start < n_pools, 1, 0)
            if fast_q_resident:
                sub_work_i = T.alloc_var("int32")

            for _run in T.serial(has_work_i):
                seq = T.min(T.max(SeqIds[tx], 0), NUM_SEQS - 1)

                if fast_q_resident:
                    # Load Q (and Ozaki slices) + W ONCE into SMEM and reuse across all SUB_TILES.
                    if use_q_tcopy:
                        T.copy(Q[tx, 0:BH, :], Q0_sh, disable_tma=True)
                    elif exact_native:
                        if h_aligned and d_tile_aligned:
                            for h, d in T.Parallel(BH, D_TILE):
                                Q0_sh[h, d] = Q[tx, h, d]
                        else:
                            T.clear(Q0_sh)
                            T.sync_threads()
                            for h, d in T.Parallel(BH, D_TILE):
                                if (h < H) & (d < D):
                                    Q0_sh[h, d] = Q[tx, T.min(h, H - 1), T.min(d, D - 1)]
                    elif vec_q_ozaki:
                        for h, d in T.Parallel(BH, D_TILE):
                            qf = Q[tx, h, d]
                            q0 = T.Cast(comp_ts, qf)
                            Q0_sh[h, d] = q0
                            qr1 = qf - T.Cast(accum, q0)
                            q1 = T.Cast(comp_ts, qr1)
                            Q1_sh[h, d] = q1
                            Q2_sh[h, d] = T.Cast(comp_ts, qr1 - T.Cast(accum, q1))
                    else:
                        for idx in T.serial(T.ceildiv(BH * D_TILE, threads)):
                            flat = idx * threads + tid
                            if flat < BH * D_TILE:
                                h = flat // D_TILE
                                d = flat - h * D_TILE
                                ok = (h < H) & (d < D)
                                qf = T.if_then_else(
                                    ok,
                                    T.Cast(accum, Q[tx, T.min(h, H - 1), T.min(d, D - 1)]),
                                    0.0,
                                )
                                q0 = T.Cast(comp_ts, qf)
                                Q0_sh[h, d] = q0
                                if q_slices >= 2:
                                    qr1 = qf - T.Cast(accum, q0)
                                    q1 = T.Cast(comp_ts, qr1)
                                    Q1_sh[h, d] = q1
                                    if q_slices >= 3:
                                        qr2 = qr1 - T.Cast(accum, q1)
                                        Q2_sh[h, d] = T.Cast(comp_ts, qr2)
                    if tid < BH:
                        W_sh[tid] = T.if_then_else(
                            tid < H,
                            T.Cast(accum, W[tx, T.min(tid, H - 1)]),
                            0.0,
                        )
                    T.sync_threads()

                    for sub in T.serial(SUB_TILES):
                        block_start = cta_start + sub * BP
                        if SUB_TILES > 1:
                            sub_work_i = T.if_then_else(block_start < n_pools, 1, 0)
                        else:
                            sub_work_i = 1
                        for _sub in T.serial(sub_work_i):
                            if same_page:
                                logical = T.min(T.max(block_start // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                                off0 = block_start - logical * POOLS_PER_PAGE
                                phys_p = T.min(T.max(BlockTables[seq, logical], 0), NUM_PAGES - 1)
                                if use_k_tcopy:
                                    if POOLS_PER_PAGE == BP:
                                        T.copy(PoolPages[phys_p, 0:BP, :], K0_sh, disable_tma=True)
                                    else:
                                        T.copy(PoolPages[phys_p, off0 : off0 + BP, :], K0_sh, disable_tma=True)
                                elif exact_native or vec_k_bf16:
                                    if d_tile_aligned:
                                        for p, d in T.Parallel(BP, D_TILE):
                                            if use_int64_cache_idx:
                                                if POOLS_PER_PAGE == BP:
                                                    K0_sh[p, d] = PoolPages[T.Cast("int64", phys_p), p, d]
                                                else:
                                                    K0_sh[p, d] = PoolPages[T.Cast("int64", phys_p), off0 + p, d]
                                            else:
                                                if POOLS_PER_PAGE == BP:
                                                    K0_sh[p, d] = PoolPages[phys_p, p, d]
                                                else:
                                                    K0_sh[p, d] = PoolPages[phys_p, off0 + p, d]
                                    else:
                                        T.clear(K0_sh)
                                        T.sync_threads()
                                        for p, d in T.Parallel(BP, D_TILE):
                                            c_idx = block_start + p
                                            if (c_idx < n_pools) & (c_idx < MAX_POOLS) & (d < D):
                                                if use_int64_cache_idx:
                                                    K0_sh[p, d] = PoolPages[
                                                        T.Cast("int64", phys_p), off0 + p, T.min(d, D - 1)
                                                    ]
                                                else:
                                                    K0_sh[p, d] = PoolPages[phys_p, off0 + p, T.min(d, D - 1)]
                                else:
                                    for idx in T.serial(T.ceildiv(BP * D_TILE, threads)):
                                        flat = idx * threads + tid
                                        if flat < BP * D_TILE:
                                            p = flat // D_TILE
                                            d = flat - p * D_TILE
                                            c_idx = block_start + p
                                            ok = (c_idx < n_pools) & (c_idx < MAX_POOLS) & (d < D)
                                            if use_int64_cache_idx:
                                                kf = T.if_then_else(
                                                    ok,
                                                    T.Cast(
                                                        accum,
                                                        PoolPages[T.Cast("int64", phys_p), off0 + p, T.min(d, D - 1)],
                                                    ),
                                                    0.0,
                                                )
                                            else:
                                                kf = T.if_then_else(
                                                    ok,
                                                    T.Cast(accum, PoolPages[phys_p, off0 + p, T.min(d, D - 1)]),
                                                    0.0,
                                                )
                                            k0 = T.Cast(comp_ts, kf)
                                            K0_sh[p, d] = k0
                                            if k_slices >= 2:
                                                kr1 = kf - T.Cast(accum, k0)
                                                k1 = T.Cast(comp_ts, kr1)
                                                K1_sh[p, d] = k1
                                                if k_slices >= 3:
                                                    kr2 = kr1 - T.Cast(accum, k1)
                                                    K2_sh[p, d] = T.Cast(comp_ts, kr2)
                            else:
                                for idx in T.serial(T.ceildiv(BP, threads)):
                                    p = idx * threads + tid
                                    if p < BP:
                                        c_idx = block_start + p
                                        v = (c_idx < MAX_POOLS) & (c_idx < n_pools)
                                        safe_c = T.if_then_else(v, c_idx, 0)
                                        logical = T.min(T.max(safe_c // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                                        off = safe_c - logical * POOLS_PER_PAGE
                                        phys = T.min(T.max(BlockTables[seq, logical], 0), NUM_PAGES - 1)
                                        phys_sh[p] = phys
                                        off_sh[p] = off
                                        if not d_tile_aligned or not (exact_native or vec_k_bf16):
                                            valid_sh[p] = T.if_then_else(v, 1, 0)
                                T.sync_threads()

                                if exact_native or vec_k_bf16:
                                    if d_tile_aligned:
                                        for p, d in T.Parallel(BP, D_TILE):
                                            if use_int64_cache_idx:
                                                K0_sh[p, d] = PoolPages[T.Cast("int64", phys_sh[p]), off_sh[p], d]
                                            else:
                                                K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], d]
                                    else:
                                        T.clear(K0_sh)
                                        T.sync_threads()
                                        for p, d in T.Parallel(BP, D_TILE):
                                            if (valid_sh[p] != 0) & (d < D):
                                                if use_int64_cache_idx:
                                                    K0_sh[p, d] = PoolPages[
                                                        T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)
                                                    ]
                                                else:
                                                    K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]
                                else:
                                    for idx in T.serial(T.ceildiv(BP * D_TILE, threads)):
                                        flat = idx * threads + tid
                                        if flat < BP * D_TILE:
                                            p = flat // D_TILE
                                            d = flat - p * D_TILE
                                            ok = (valid_sh[p] != 0) & (d < D)
                                            if use_int64_cache_idx:
                                                kf = T.if_then_else(
                                                    ok,
                                                    T.Cast(
                                                        accum,
                                                        PoolPages[
                                                            T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)
                                                        ],
                                                    ),
                                                    0.0,
                                                )
                                            else:
                                                kf = T.if_then_else(
                                                    ok,
                                                    T.Cast(accum, PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]),
                                                    0.0,
                                                )
                                            k0 = T.Cast(comp_ts, kf)
                                            K0_sh[p, d] = k0
                                            if k_slices >= 2:
                                                kr1 = kf - T.Cast(accum, k0)
                                                k1 = T.Cast(comp_ts, kr1)
                                                K1_sh[p, d] = k1
                                                if k_slices >= 3:
                                                    kr2 = kr1 - T.Cast(accum, k1)
                                                    K2_sh[p, d] = T.Cast(comp_ts, kr2)
                            T.sync_threads()

                            T.clear(S_frag)
                            T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                            if q_slices >= 2:
                                T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                            if k_slices >= 2:
                                T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                            if q_slices >= 3:
                                T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)
                            if (q_slices >= 2) and (k_slices >= 2):
                                T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                            if k_slices >= 3:
                                T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                            for h, p in T.Parallel(BH, BP):
                                if use_relu:
                                    S_frag[h, p] = W_sh[h] * T.max(S_frag[h, p] * scale_f, 0.0)
                                else:
                                    S_frag[h, p] = W_sh[h] * (S_frag[h, p] * scale_f)
                            T.reduce_sum(S_frag, score_acc, dim=0, clear=True)

                            for p in T.Parallel(BP):
                                c_idx = block_start + p
                                if c_idx < MAX_POOLS:
                                    Scores[tx, c_idx] = T.if_then_else(
                                        c_idx < n_pools,
                                        score_acc[p],
                                        -T.infinity(accum),
                                    )
                            if SUB_TILES > 1:
                                T.sync_threads()
                else:
                    block_start = cta_start
                    if not same_page:
                        for idx in T.serial(T.ceildiv(BP, threads)):
                            p = idx * threads + tid
                            if p < BP:
                                c_idx = block_start + p
                                v = (c_idx < MAX_POOLS) & (c_idx < n_pools)
                                safe_c = T.if_then_else(v, c_idx, 0)
                                logical = T.min(T.max(safe_c // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                                off = safe_c - logical * POOLS_PER_PAGE
                                phys = T.min(T.max(BlockTables[seq, logical], 0), NUM_PAGES - 1)
                                phys_sh[p] = phys
                                off_sh[p] = off
                                valid_sh[p] = T.if_then_else(v, 1, 0)
                        T.sync_threads()
                    else:
                        logical_sp = T.min(T.max(block_start // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                        off0_sp = block_start - logical_sp * POOLS_PER_PAGE
                        phys_sp = T.min(T.max(BlockTables[seq, logical_sp], 0), NUM_PAGES - 1)
                        for idx in T.serial(T.ceildiv(BP, threads)):
                            p = idx * threads + tid
                            if p < BP:
                                c_idx = block_start + p
                                valid_sh[p] = T.if_then_else((c_idx < MAX_POOLS) & (c_idx < n_pools), 1, 0)
                        T.sync_threads()

                    T.fill(score_acc, 0.0)

                    if single_d_tile:
                        if use_k_tcopy:
                            if POOLS_PER_PAGE == BP:
                                T.copy(PoolPages[phys_sp, 0:BP, :], K0_sh, disable_tma=True)
                            else:
                                T.copy(PoolPages[phys_sp, off0_sp : off0_sp + BP, :], K0_sh, disable_tma=True)
                        elif exact_native or vec_k_bf16:
                            if d_tile_aligned:
                                for p, d in T.Parallel(BP, D_TILE):
                                    if same_page:
                                        if use_int64_cache_idx:
                                            K0_sh[p, d] = PoolPages[T.Cast("int64", phys_sp), off0_sp + p, d]
                                        else:
                                            K0_sh[p, d] = PoolPages[phys_sp, off0_sp + p, d]
                                    else:
                                        if use_int64_cache_idx:
                                            K0_sh[p, d] = PoolPages[T.Cast("int64", phys_sh[p]), off_sh[p], d]
                                        else:
                                            K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], d]
                            else:
                                T.clear(K0_sh)
                                T.sync_threads()
                                for p, d in T.Parallel(BP, D_TILE):
                                    if (valid_sh[p] != 0) & (d < D):
                                        if same_page:
                                            if use_int64_cache_idx:
                                                K0_sh[p, d] = PoolPages[
                                                    T.Cast("int64", phys_sp), off0_sp + p, T.min(d, D - 1)
                                                ]
                                            else:
                                                K0_sh[p, d] = PoolPages[phys_sp, off0_sp + p, T.min(d, D - 1)]
                                        else:
                                            if use_int64_cache_idx:
                                                K0_sh[p, d] = PoolPages[
                                                    T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)
                                                ]
                                            else:
                                                K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]
                        else:
                            for idx in T.serial(T.ceildiv(BP * D_TILE, threads)):
                                flat = idx * threads + tid
                                if flat < BP * D_TILE:
                                    p = flat // D_TILE
                                    d = flat - p * D_TILE
                                    ok = (valid_sh[p] != 0) & (d < D)
                                    if same_page:
                                        if use_int64_cache_idx:
                                            kf = T.if_then_else(
                                                ok,
                                                T.Cast(
                                                    accum,
                                                    PoolPages[T.Cast("int64", phys_sp), off0_sp + p, T.min(d, D - 1)],
                                                ),
                                                0.0,
                                            )
                                        else:
                                            kf = T.if_then_else(
                                                ok,
                                                T.Cast(accum, PoolPages[phys_sp, off0_sp + p, T.min(d, D - 1)]),
                                                0.0,
                                            )
                                    else:
                                        if use_int64_cache_idx:
                                            kf = T.if_then_else(
                                                ok,
                                                T.Cast(
                                                    accum,
                                                    PoolPages[T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)],
                                                ),
                                                0.0,
                                            )
                                        else:
                                            kf = T.if_then_else(
                                                ok,
                                                T.Cast(accum, PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]),
                                                0.0,
                                            )
                                    k0 = T.Cast(comp_ts, kf)
                                    K0_sh[p, d] = k0
                                    if k_slices >= 2:
                                        kr1 = kf - T.Cast(accum, k0)
                                        k1 = T.Cast(comp_ts, kr1)
                                        K1_sh[p, d] = k1
                                        if k_slices >= 3:
                                            kr2 = kr1 - T.Cast(accum, k1)
                                            K2_sh[p, d] = T.Cast(comp_ts, kr2)
                        T.sync_threads()

                        for ht in T.serial(head_tiles):
                            if use_q_tcopy:
                                T.copy(Q[tx, ht * BH : (ht + 1) * BH, :], Q0_sh, disable_tma=True)
                            elif exact_native:
                                if h_aligned and d_tile_aligned:
                                    for h, d in T.Parallel(BH, D_TILE):
                                        Q0_sh[h, d] = Q[tx, ht * BH + h, d]
                                else:
                                    T.clear(Q0_sh)
                                    T.sync_threads()
                                    for h, d in T.Parallel(BH, D_TILE):
                                        h_idx = ht * BH + h
                                        if (h_idx < H) & (d < D):
                                            Q0_sh[h, d] = Q[tx, T.min(h_idx, H - 1), T.min(d, D - 1)]
                            elif vec_q_ozaki:
                                for h, d in T.Parallel(BH, D_TILE):
                                    qf = Q[tx, ht * BH + h, d]
                                    q0 = T.Cast(comp_ts, qf)
                                    Q0_sh[h, d] = q0
                                    qr1 = qf - T.Cast(accum, q0)
                                    q1 = T.Cast(comp_ts, qr1)
                                    Q1_sh[h, d] = q1
                                    Q2_sh[h, d] = T.Cast(comp_ts, qr1 - T.Cast(accum, q1))
                            else:
                                for idx in T.serial(T.ceildiv(BH * D_TILE, threads)):
                                    flat = idx * threads + tid
                                    if flat < BH * D_TILE:
                                        h = flat // D_TILE
                                        d = flat - h * D_TILE
                                        h_idx = ht * BH + h
                                        ok = (h_idx < H) & (d < D)
                                        qf = T.if_then_else(
                                            ok,
                                            T.Cast(accum, Q[tx, T.min(h_idx, H - 1), T.min(d, D - 1)]),
                                            0.0,
                                        )
                                        q0 = T.Cast(comp_ts, qf)
                                        Q0_sh[h, d] = q0
                                        if q_slices >= 2:
                                            qr1 = qf - T.Cast(accum, q0)
                                            q1 = T.Cast(comp_ts, qr1)
                                            Q1_sh[h, d] = q1
                                            if q_slices >= 3:
                                                qr2 = qr1 - T.Cast(accum, q1)
                                                Q2_sh[h, d] = T.Cast(comp_ts, qr2)
                            T.sync_threads()
                            T.clear(S_frag)
                            T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                            if q_slices >= 2:
                                T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                            if k_slices >= 2:
                                T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                            if q_slices >= 3:
                                T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)
                            if (q_slices >= 2) and (k_slices >= 2):
                                T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                            if k_slices >= 3:
                                T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                            for h in T.Parallel(BH):
                                h_idx = ht * BH + h
                                W_loc[h] = T.if_then_else(
                                    h_idx < H,
                                    T.Cast(accum, W[tx, T.min(h_idx, H - 1)]),
                                    0.0,
                                )
                            for h, p in T.Parallel(BH, BP):
                                if use_relu:
                                    S_frag[h, p] = W_loc[h] * T.max(S_frag[h, p] * scale_f, 0.0)
                                else:
                                    S_frag[h, p] = W_loc[h] * (S_frag[h, p] * scale_f)
                            T.reduce_sum(S_frag, tile_sum, dim=0, clear=True)
                            for p in T.Parallel(BP):
                                score_acc[p] = score_acc[p] + tile_sum[p]
                            T.sync_threads()
                    else:
                        for ht in T.serial(head_tiles):
                            T.clear(S_frag)
                            for dt in T.serial(T.ceildiv(D, D_TILE)):
                                if exact_native:
                                    if h_aligned and d_tile_aligned:
                                        for h, d in T.Parallel(BH, D_TILE):
                                            Q0_sh[h, d] = Q[tx, ht * BH + h, dt * D_TILE + d]
                                        for p, d in T.Parallel(BP, D_TILE):
                                            if same_page:
                                                if use_int64_cache_idx:
                                                    K0_sh[p, d] = PoolPages[
                                                        T.Cast("int64", phys_sp), off0_sp + p, dt * D_TILE + d
                                                    ]
                                                else:
                                                    K0_sh[p, d] = PoolPages[phys_sp, off0_sp + p, dt * D_TILE + d]
                                            else:
                                                if use_int64_cache_idx:
                                                    K0_sh[p, d] = PoolPages[
                                                        T.Cast("int64", phys_sh[p]), off_sh[p], dt * D_TILE + d
                                                    ]
                                                else:
                                                    K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], dt * D_TILE + d]
                                    else:
                                        T.clear(Q0_sh)
                                        T.clear(K0_sh)
                                        T.sync_threads()
                                        for h, d in T.Parallel(BH, D_TILE):
                                            h_idx = ht * BH + h
                                            gd = dt * D_TILE + d
                                            if (h_idx < H) & (gd < D):
                                                Q0_sh[h, d] = Q[tx, T.min(h_idx, H - 1), T.min(gd, D - 1)]
                                        for p, d in T.Parallel(BP, D_TILE):
                                            gd = dt * D_TILE + d
                                            if (valid_sh[p] != 0) & (gd < D):
                                                if same_page:
                                                    if use_int64_cache_idx:
                                                        K0_sh[p, d] = PoolPages[
                                                            T.Cast("int64", phys_sp), off0_sp + p, T.min(gd, D - 1)
                                                        ]
                                                    else:
                                                        K0_sh[p, d] = PoolPages[phys_sp, off0_sp + p, T.min(gd, D - 1)]
                                                else:
                                                    if use_int64_cache_idx:
                                                        K0_sh[p, d] = PoolPages[
                                                            T.Cast("int64", phys_sh[p]), off_sh[p], T.min(gd, D - 1)
                                                        ]
                                                    else:
                                                        K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], T.min(gd, D - 1)]
                                else:
                                    for idx in T.serial(T.ceildiv(BH * D_TILE, threads)):
                                        flat = idx * threads + tid
                                        if flat < BH * D_TILE:
                                            h = flat // D_TILE
                                            d = flat - h * D_TILE
                                            h_idx = ht * BH + h
                                            gd = dt * D_TILE + d
                                            ok = (h_idx < H) & (gd < D)
                                            qf = T.if_then_else(
                                                ok,
                                                T.Cast(accum, Q[tx, T.min(h_idx, H - 1), T.min(gd, D - 1)]),
                                                0.0,
                                            )
                                            q0 = T.Cast(comp_ts, qf)
                                            Q0_sh[h, d] = q0
                                            if q_slices >= 2:
                                                qr1 = qf - T.Cast(accum, q0)
                                                q1 = T.Cast(comp_ts, qr1)
                                                Q1_sh[h, d] = q1
                                                if q_slices >= 3:
                                                    qr2 = qr1 - T.Cast(accum, q1)
                                                    Q2_sh[h, d] = T.Cast(comp_ts, qr2)
                                    for idx in T.serial(T.ceildiv(BP * D_TILE, threads)):
                                        flat = idx * threads + tid
                                        if flat < BP * D_TILE:
                                            p = flat // D_TILE
                                            d = flat - p * D_TILE
                                            gd = dt * D_TILE + d
                                            ok = (valid_sh[p] != 0) & (gd < D)
                                            if same_page:
                                                if use_int64_cache_idx:
                                                    kf = T.if_then_else(
                                                        ok,
                                                        T.Cast(
                                                            accum,
                                                            PoolPages[
                                                                T.Cast("int64", phys_sp), off0_sp + p, T.min(gd, D - 1)
                                                            ],
                                                        ),
                                                        0.0,
                                                    )
                                                else:
                                                    kf = T.if_then_else(
                                                        ok,
                                                        T.Cast(accum, PoolPages[phys_sp, off0_sp + p, T.min(gd, D - 1)]),
                                                        0.0,
                                                    )
                                            else:
                                                if use_int64_cache_idx:
                                                    kf = T.if_then_else(
                                                        ok,
                                                        T.Cast(
                                                            accum,
                                                            PoolPages[
                                                                T.Cast("int64", phys_sh[p]),
                                                                off_sh[p],
                                                                T.min(gd, D - 1),
                                                            ],
                                                        ),
                                                        0.0,
                                                    )
                                                else:
                                                    kf = T.if_then_else(
                                                        ok,
                                                        T.Cast(
                                                            accum, PoolPages[phys_sh[p], off_sh[p], T.min(gd, D - 1)]
                                                        ),
                                                        0.0,
                                                    )
                                            k0 = T.Cast(comp_ts, kf)
                                            K0_sh[p, d] = k0
                                            if k_slices >= 2:
                                                kr1 = kf - T.Cast(accum, k0)
                                                k1 = T.Cast(comp_ts, kr1)
                                                K1_sh[p, d] = k1
                                                if k_slices >= 3:
                                                    kr2 = kr1 - T.Cast(accum, k1)
                                                    K2_sh[p, d] = T.Cast(comp_ts, kr2)
                                T.sync_threads()
                                T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                                if q_slices >= 2:
                                    T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                                if k_slices >= 2:
                                    T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                                if q_slices >= 3:
                                    T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)
                                if (q_slices >= 2) and (k_slices >= 2):
                                    T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                                if k_slices >= 3:
                                    T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                                T.sync_threads()
                            for h in T.Parallel(BH):
                                h_idx = ht * BH + h
                                W_loc[h] = T.if_then_else(
                                    h_idx < H,
                                    T.Cast(accum, W[tx, T.min(h_idx, H - 1)]),
                                    0.0,
                                )
                            for h, p in T.Parallel(BH, BP):
                                if use_relu:
                                    S_frag[h, p] = W_loc[h] * T.max(S_frag[h, p] * scale_f, 0.0)
                                else:
                                    S_frag[h, p] = W_loc[h] * (S_frag[h, p] * scale_f)
                            T.reduce_sum(S_frag, tile_sum, dim=0, clear=True)
                            for p in T.Parallel(BP):
                                score_acc[p] = score_acc[p] + tile_sum[p]

                    for p in T.Parallel(BP):
                        c_idx = block_start + p
                        if c_idx < MAX_POOLS:
                            Scores[tx, c_idx] = T.if_then_else(
                                valid_sh[p] != 0,
                                score_acc[p],
                                -T.infinity(accum),
                            )

    return paged_pool_score


def make_paged_pool_radix_topk_prim_func(
    *,
    total_rows: int,
    max_pools: int,
    k: int,
    block_t: int = 256,
    threads: int = 256,
):
    """Build the ``O(n_pools)`` zero-atomic bank-free radix-select + compaction ``@T.prim_func``.

    Grid: ``(T,)``, ``threads = 256`` (``BT = 256``).

    * ``max_pools <= 4096``: caches keys in 16 KB SMEM (``SMEM_CAP = 4096``, ~36 KB total).
    * ``max_pools > 4096``: caches keys in 64 KB SMEM (``SMEM_CAP = 16384``, ~84 KB total)
      whenever runtime ``n_pools <= 16384``, and seamlessly falls through to a zero-inner-barrier
      streaming path when ``n_pools > 16384``.
    * Each thread accumulates a private bank-conflict-free 16-bin column ``hist_sh[16, 256]``
      (reading each element ONCE per pass instead of 16x), fuses Pass 0 into the initial load,
      exits radix narrowing early as soon as ``cnt == rk`` (skipping remaining passes and the
      tie-breaking scan), and emits ``0..n_pools-1`` directly when ``valid_count == n_pools <= K``.

    Buffer contract (``out_idx=None``):
        ``(ScoreBits, NumPools, OutIds)``
    """
    _ = total_rows
    T_ROWS = tilelang_dynamic("T_ROWS", "int32")
    MAX_POOLS = tilelang_dynamic("MAX_POOLS", "int32")
    K = int(k)
    BT = int(block_t)
    assert BT == 256, f"Expected BT=256 for 32x8 hierarchical scan, got {BT}"
    assert int(threads) == BT, f"Expected threads==BT=={BT}, got {threads}"
    small_tier = int(max_pools) <= 4096
    SMEM_CAP = 4096 if small_tier else 16384

    @T.prim_func
    def paged_pool_radix_topk(
        ScoreBits: T.Tensor((T_ROWS, MAX_POOLS), "int32"),
        NumPools: T.Tensor((T_ROWS,), "int32"),
        OutIds: T.Tensor((T_ROWS, K), "int32"),
    ):
        with T.Kernel(T_ROWS, threads=threads) as tx:
            tid = T.get_thread_binding(0)

            keys_all_sh = T.alloc_shared((SMEM_CAP,), "int32")
            hist_sh = T.alloc_shared((16, BT), "int32")
            part_sh = T.alloc_shared((16, 16), "int32")
            valid_sh = T.alloc_shared((BT,), "int32")
            sel_sh = T.alloc_shared((BT,), "int32")
            scan_sh = T.alloc_shared((BT,), "int32")
            chunk_sum_sh = T.alloc_shared((32,), "int32")

            max_pos = 0x7FFFFFFF
            exp_inf = 0x7F800000
            min_key = -0x7FFFFFFF
            b_id = tid // 16
            lane16 = tid - b_id * 16
            chunk_id = tid // 8

            n_pools = T.min(T.max(NumPools[tx], 0), MAX_POOLS)
            num_tiles = T.ceildiv(n_pools, BT)

            s_v = T.alloc_var("int32")
            key_v = T.alloc_var("int32")
            nib_v = T.alloc_var("int32")
            valid_count_v = T.alloc_var("int32")
            keep_all_v = T.alloc_var("int32")
            done_exact_v = T.alloc_var("int32")
            done_shift_v = T.alloc_var("int32")
            pref_v = T.alloc_var("int32")
            rk_v = T.alloc_var("int32")
            found_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            num_narrow_v = T.alloc_var("int32")
            do_pass_v = T.alloc_var("int32")
            fast_direct_v = T.alloc_var("int32")
            emit_tiles_v = T.alloc_var("int32")
            ties_seen_v = T.alloc_var("int32")
            out_written_v = T.alloc_var("int32")
            do_ties_v = T.alloc_var("int32")
            gt_v = T.alloc_var("int32")
            eq_v = T.alloc_var("int32")
            sel_v = T.alloc_var("int32")
            my_off_v = T.alloc_var("int32")
            tile_total_v = T.alloc_var("int32")
            cs_v = T.alloc_var("int32")
            eq_inc_v = T.alloc_var("int32")
            use_smem_v = T.alloc_var("int32")
            use_stream_v = T.alloc_var("int32")

            out_written_v = 0
            if small_tier:
                use_smem_v = T.if_then_else(n_pools > 0, 1, 0)
                use_stream_v = 0
            else:
                use_smem_v = T.if_then_else((n_pools > 0) & (n_pools <= SMEM_CAP), 1, 0)
                use_stream_v = T.if_then_else(n_pools > SMEM_CAP, 1, 0)

            # ------------------------------------------------------------------
            # Path A: SMEM-cached radix select (single coalesced HBM read)
            # ------------------------------------------------------------------
            for _sm in T.serial(use_smem_v):
                for b_i in T.serial(16):
                    hist_sh[b_i, tid] = 0
                for tile in T.serial(num_tiles):
                    idx = tile * BT + tid
                    if idx < n_pools:
                        safe_idx = T.min(idx, SMEM_CAP - 1)
                        u = ScoreBits[tx, safe_idx]
                        mag = u & max_pos
                        is_v = (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                        key_v = T.if_then_else(is_v, T.if_then_else(u < 0, -mag, u), min_key)
                        keys_all_sh[safe_idx] = key_v
                        if is_v:
                            nib_v = ((key_v >> 28) + 8) & 15
                            hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                T.sync_threads()

                # Bank-conflict-free 256-thread reduction: hist_sh[16, 256] -> chunk_sum_sh[16]
                s_v = 0
                for j in T.serial(16):
                    s_v = s_v + hist_sh[b_id, j * 16 + lane16]
                part_sh[b_id, lane16] = s_v
                T.sync_threads()
                if tid < 16:
                    s_v = 0
                    for j in T.serial(16):
                        s_v = s_v + part_sh[tid, j]
                    chunk_sum_sh[tid] = s_v
                T.sync_threads()

                valid_count_v = 0
                for b in T.serial(16):
                    valid_count_v = valid_count_v + chunk_sum_sh[b]
                keep_all_v = 1
                done_exact_v = 0
                done_shift_v = 28
                pref_v = 0
                rk_v = 0
                if valid_count_v > K:
                    keep_all_v = 0
                    rk_v = K
                    found_v = 0
                    for rb in T.serial(16):
                        b_idx = 15 - rb
                        if found_v == 0:
                            cnt_v = chunk_sum_sh[b_idx]
                            if cnt_v >= rk_v:
                                pref_v = b_idx - 8
                                found_v = 1
                                if cnt_v == rk_v:
                                    done_exact_v = 1
                                    done_shift_v = 28
                            else:
                                rk_v = rk_v - cnt_v

                fast_direct_v = T.if_then_else((keep_all_v != 0) & (valid_count_v == n_pools), 1, 0)
                for _fd in T.serial(fast_direct_v):
                    for p_tile in T.serial(T.ceildiv(K, BT)):
                        slot = p_tile * BT + tid
                        if (slot < n_pools) & (slot < K):
                            OutIds[tx, slot] = slot
                    out_written_v = T.min(n_pools, K)

                num_narrow_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0), 7, 0)
                for p in T.serial(num_narrow_v):
                    do_pass_v = T.if_then_else(done_exact_v == 0, 1, 0)
                    for _dp in T.serial(do_pass_v):
                        shift_i = 24 - 4 * p
                        prev_shift_i = 28 - 4 * p
                        for b_i in T.serial(16):
                            hist_sh[b_i, tid] = 0
                        for tile in T.serial(num_tiles):
                            idx = tile * BT + tid
                            if idx < n_pools:
                                key_v = keys_all_sh[T.min(idx, SMEM_CAP - 1)]
                                if (key_v != min_key) & ((key_v >> prev_shift_i) == pref_v):
                                    nib_v = (key_v >> shift_i) & 15
                                    hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                        T.sync_threads()

                        s_v = 0
                        for j in T.serial(16):
                            s_v = s_v + hist_sh[b_id, j * 16 + lane16]
                        part_sh[b_id, lane16] = s_v
                        T.sync_threads()
                        if tid < 16:
                            s_v = 0
                            for j in T.serial(16):
                                s_v = s_v + part_sh[tid, j]
                            chunk_sum_sh[tid] = s_v
                        T.sync_threads()

                        found_v = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_v == 0:
                                cnt_v = chunk_sum_sh[b_idx]
                                if cnt_v >= rk_v:
                                    pref_v = T.Cast(
                                        "int32",
                                        (T.Cast("uint32", pref_v) << T.Cast("uint32", 4)) | T.Cast("uint32", b_idx),
                                    )
                                    found_v = 1
                                    if cnt_v == rk_v:
                                        done_exact_v = 1
                                        done_shift_v = shift_i
                                else:
                                    rk_v = rk_v - cnt_v

                ties_seen_v = 0
                emit_tiles_v = T.if_then_else((valid_count_v > 0) & (fast_direct_v == 0), num_tiles, 0)
                for tile in T.serial(emit_tiles_v):
                    idx = tile * BT + tid
                    in_b = idx < n_pools
                    key_v = T.if_then_else(in_b, keys_all_sh[T.min(idx, SMEM_CAP - 1)], min_key)
                    is_v = in_b & (key_v != min_key)
                    gt_v = T.if_then_else(
                        is_v
                        & (
                            (keep_all_v != 0)
                            | ((done_exact_v != 0) & ((key_v >> done_shift_v) >= pref_v))
                            | ((done_exact_v == 0) & (key_v > pref_v))
                        ),
                        1,
                        0,
                    )
                    eq_v = T.if_then_else(is_v & (keep_all_v == 0) & (done_exact_v == 0) & (key_v == pref_v), 1, 0)

                    sel_v = gt_v
                    do_ties_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0) & (ties_seen_v < rk_v), 1, 0)
                    for _dt in T.serial(do_ties_v):
                        valid_sh[tid] = eq_v
                        T.sync_threads()
                        if tid < 32:
                            s_v = 0
                            for j in T.serial(8):
                                s_v = s_v + valid_sh[tid * 8 + j]
                                scan_sh[tid * 8 + j] = s_v
                            chunk_sum_sh[tid] = s_v
                        T.sync_threads()
                        my_off_v = 0
                        tile_total_v = 0
                        for c in T.serial(32):
                            cs_v = chunk_sum_sh[c]
                            my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                            tile_total_v = tile_total_v + cs_v
                        eq_inc_v = scan_sh[tid] + my_off_v
                        keep_eq = (eq_v != 0) & ((ties_seen_v + eq_inc_v) <= rk_v)
                        sel_v = T.if_then_else((gt_v != 0) | keep_eq, 1, 0)
                        ties_seen_v = ties_seen_v + tile_total_v

                    sel_sh[tid] = sel_v
                    T.sync_threads()
                    if tid < 32:
                        s_v = 0
                        for j in T.serial(8):
                            s_v = s_v + sel_sh[tid * 8 + j]
                            scan_sh[tid * 8 + j] = s_v
                        chunk_sum_sh[tid] = s_v
                    T.sync_threads()

                    my_off_v = 0
                    tile_total_v = 0
                    for c in T.serial(32):
                        cs_v = chunk_sum_sh[c]
                        my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                        tile_total_v = tile_total_v + cs_v
                    if sel_v != 0:
                        slot = out_written_v + (scan_sh[tid] + my_off_v) - 1
                        if slot < K:
                            OutIds[tx, slot] = idx
                    out_written_v = out_written_v + tile_total_v

            # ------------------------------------------------------------------
            # Path B: Streaming radix select for n_pools > SMEM_CAP (zero inner barriers)
            # ------------------------------------------------------------------
            if not small_tier:
                for _st in T.serial(use_stream_v):
                    for b_i in T.serial(16):
                        hist_sh[b_i, tid] = 0
                    for tile in T.serial(num_tiles):
                        idx = tile * BT + tid
                        if idx < n_pools:
                            u = ScoreBits[tx, T.min(idx, MAX_POOLS - 1)]
                            mag = u & max_pos
                            is_v = (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                            if is_v:
                                key_v = T.if_then_else(u < 0, -mag, u)
                                nib_v = ((key_v >> 28) + 8) & 15
                                hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                    T.sync_threads()

                    s_v = 0
                    for j in T.serial(16):
                        s_v = s_v + hist_sh[b_id, j * 16 + lane16]
                    part_sh[b_id, lane16] = s_v
                    T.sync_threads()
                    if tid < 16:
                        s_v = 0
                        for j in T.serial(16):
                            s_v = s_v + part_sh[tid, j]
                        chunk_sum_sh[tid] = s_v
                    T.sync_threads()

                    valid_count_v = 0
                    for b in T.serial(16):
                        valid_count_v = valid_count_v + chunk_sum_sh[b]
                    keep_all_v = 1
                    done_exact_v = 0
                    done_shift_v = 28
                    pref_v = 0
                    rk_v = 0
                    if valid_count_v > K:
                        keep_all_v = 0
                        rk_v = K
                        found_v = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_v == 0:
                                cnt_v = chunk_sum_sh[b_idx]
                                if cnt_v >= rk_v:
                                    pref_v = b_idx - 8
                                    found_v = 1
                                    if cnt_v == rk_v:
                                        done_exact_v = 1
                                        done_shift_v = 28
                                else:
                                    rk_v = rk_v - cnt_v

                    fast_direct_v = T.if_then_else((keep_all_v != 0) & (valid_count_v == n_pools), 1, 0)
                    for _fd in T.serial(fast_direct_v):
                        for p_tile in T.serial(T.ceildiv(K, BT)):
                            slot = p_tile * BT + tid
                            if (slot < n_pools) & (slot < K):
                                OutIds[tx, slot] = slot
                        out_written_v = T.min(n_pools, K)

                    num_narrow_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0), 7, 0)
                    for p in T.serial(num_narrow_v):
                        do_pass_v = T.if_then_else(done_exact_v == 0, 1, 0)
                        for _dp in T.serial(do_pass_v):
                            shift_i = 24 - 4 * p
                            prev_shift_i = 28 - 4 * p
                            for b_i in T.serial(16):
                                hist_sh[b_i, tid] = 0
                            for tile in T.serial(num_tiles):
                                idx = tile * BT + tid
                                if idx < n_pools:
                                    u = ScoreBits[tx, T.min(idx, MAX_POOLS - 1)]
                                    mag = u & max_pos
                                    is_v = (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                                    if is_v:
                                        key_v = T.if_then_else(u < 0, -mag, u)
                                        if (key_v >> prev_shift_i) == pref_v:
                                            nib_v = (key_v >> shift_i) & 15
                                            hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                            T.sync_threads()

                            s_v = 0
                            for j in T.serial(16):
                                s_v = s_v + hist_sh[b_id, j * 16 + lane16]
                            part_sh[b_id, lane16] = s_v
                            T.sync_threads()
                            if tid < 16:
                                s_v = 0
                                for j in T.serial(16):
                                    s_v = s_v + part_sh[tid, j]
                                chunk_sum_sh[tid] = s_v
                            T.sync_threads()

                            found_v = 0
                            for rb in T.serial(16):
                                b_idx = 15 - rb
                                if found_v == 0:
                                    cnt_v = chunk_sum_sh[b_idx]
                                    if cnt_v >= rk_v:
                                        pref_v = T.Cast(
                                            "int32",
                                            (T.Cast("uint32", pref_v) << T.Cast("uint32", 4)) | T.Cast("uint32", b_idx),
                                        )
                                        found_v = 1
                                        if cnt_v == rk_v:
                                            done_exact_v = 1
                                            done_shift_v = shift_i
                                    else:
                                        rk_v = rk_v - cnt_v

                    ties_seen_v = 0
                    emit_tiles_v = T.if_then_else((valid_count_v > 0) & (fast_direct_v == 0), num_tiles, 0)
                    for tile in T.serial(emit_tiles_v):
                        idx = tile * BT + tid
                        in_b = idx < n_pools
                        u = T.if_then_else(in_b, ScoreBits[tx, T.min(idx, MAX_POOLS - 1)], 0)
                        mag = u & max_pos
                        is_v = in_b & (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                        key_v = T.if_then_else(u < 0, -mag, u)
                        gt_v = T.if_then_else(
                            is_v
                            & (
                                (keep_all_v != 0)
                                | ((done_exact_v != 0) & ((key_v >> done_shift_v) >= pref_v))
                                | ((done_exact_v == 0) & (key_v > pref_v))
                            ),
                            1,
                            0,
                        )
                        eq_v = T.if_then_else(is_v & (keep_all_v == 0) & (done_exact_v == 0) & (key_v == pref_v), 1, 0)

                        sel_v = gt_v
                        do_ties_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0) & (ties_seen_v < rk_v), 1, 0)
                        for _dt in T.serial(do_ties_v):
                            valid_sh[tid] = eq_v
                            T.sync_threads()
                            if tid < 32:
                                s_v = 0
                                for j in T.serial(8):
                                    s_v = s_v + valid_sh[tid * 8 + j]
                                    scan_sh[tid * 8 + j] = s_v
                                chunk_sum_sh[tid] = s_v
                            T.sync_threads()
                            my_off_v = 0
                            tile_total_v = 0
                            for c in T.serial(32):
                                cs_v = chunk_sum_sh[c]
                                my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                                tile_total_v = tile_total_v + cs_v
                            eq_inc_v = scan_sh[tid] + my_off_v
                            keep_eq = (eq_v != 0) & ((ties_seen_v + eq_inc_v) <= rk_v)
                            sel_v = T.if_then_else((gt_v != 0) | keep_eq, 1, 0)
                            ties_seen_v = ties_seen_v + tile_total_v

                        sel_sh[tid] = sel_v
                        T.sync_threads()
                        if tid < 32:
                            s_v = 0
                            for j in T.serial(8):
                                s_v = s_v + sel_sh[tid * 8 + j]
                                scan_sh[tid * 8 + j] = s_v
                            chunk_sum_sh[tid] = s_v
                        T.sync_threads()

                        my_off_v = 0
                        tile_total_v = 0
                        for c in T.serial(32):
                            cs_v = chunk_sum_sh[c]
                            my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                            tile_total_v = tile_total_v + cs_v
                        if sel_v != 0:
                            slot = out_written_v + (scan_sh[tid] + my_off_v) - 1
                            if slot < K:
                                OutIds[tx, slot] = idx
                        out_written_v = out_written_v + tile_total_v

            # Pad any remaining slots with -1
            for p_tile in T.serial(T.ceildiv(K, BT)):
                slot = p_tile * BT + tid
                if (slot >= out_written_v) & (slot < K):
                    OutIds[tx, slot] = -1

    return paged_pool_radix_topk


def make_paged_pool_score_and_topk_prim_func(
    *,
    total_rows: int,
    num_heads: int,
    head_dim: int,
    num_pages: int,
    pools_per_page: int,
    num_seqs: int,
    pages_per_seq: int,
    k: int,
    sm_scale: float,
    relu: bool,
    q_dtype,
    w_dtype,
    k_dtype,
    block_p: int = 64,
    threads: int = 128,
):
    """Build single-launch fused Tensor-Core paged pool scorer + SMEM radix top-k ``@T.prim_func``.

    Eliminates the ``[T, max_pools]`` fp32 HBM ``Scores`` buffer and second kernel launch
    for pooled indexers (``H <= 32``, ``D <= 128``, ``max_pools <= 2048``, e.g. GLM-5.3-Flash).
    Loads ``Q`` and ``W`` ONCE per row, loops only over live ``ceildiv(n_pools, BP)`` pool
    blocks, converts scores in SMEM with fused Pass-0 histogram, and runs zero-atomic
    early-exit radix top-k directly in SMEM.

    Grid: ``(T,)``, ``threads = 128``.

    Buffer contract (``out_idx=None``):
        ``(Q, W, PoolPages, BlockTables, SeqIds, NumPools, OutIds)``
    """
    _ = total_rows
    q_ts = _dtype_str(q_dtype)
    w_ts = _dtype_str(w_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"

    T_ROWS = tilelang_dynamic("T_ROWS", "int32")
    H = int(num_heads)
    D = int(head_dim)
    NUM_PAGES = tilelang_dynamic("NUM_PAGES", "int32")
    POOLS_PER_PAGE = int(pools_per_page)
    NUM_SEQS = tilelang_dynamic("NUM_SEQS", "int32")
    PAGES_PER_SEQ = int(pages_per_seq)
    MAX_POOLS = PAGES_PER_SEQ * POOLS_PER_PAGE
    K = int(k)
    BP = int(block_p)
    BT = int(threads)
    assert BP == 64, f"Expected BP=64 for fused score+topk, got {BP}"
    assert BT == 128, f"Expected threads=128 for fused score+topk, got {BT}"
    assert H <= 32, f"Expected num_heads<=32 for fused score+topk, got {H}"
    assert D <= 128, f"Expected head_dim<=128 for fused score+topk, got {D}"
    assert MAX_POOLS <= 2048, f"Expected max_pools<=2048 for fused score+topk, got {MAX_POOLS}"

    BH = 32 if H > 16 else 16
    D_TILE = max(16, ((D + 15) // 16) * 16)
    d_tile_aligned = (D % D_TILE) == 0
    h_aligned = (H % BH) == 0
    scale_f = float(sm_scale)
    use_relu = bool(relu)
    use_int64_cache_idx = (int(num_pages) * POOLS_PER_PAGE * D) >= 2_000_000_000
    same_page = (POOLS_PER_PAGE >= BP) and ((POOLS_PER_PAGE % BP) == 0)
    exact_native = (
        (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or (d_tile_aligned and h_aligned))
    )
    comp_ts = q_ts if exact_native else "bfloat16"
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else (2 if q_ts == "float16" else 3)
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else (2 if k_ts == "float16" else 3)
    swz_q = _can_swizzle(BH, D_TILE, comp_ts)
    swz_k = _can_swizzle(BP, D_TILE, comp_ts)
    use_q_tcopy = exact_native and h_aligned and d_tile_aligned and swz_q
    vec_k_bf16 = (not exact_native) and d_tile_aligned and (k_slices == 1) and (k_ts == comp_ts)
    vec_q_ozaki = (not exact_native) and h_aligned and d_tile_aligned and (q_ts == "float32") and (comp_ts == "bfloat16")
    use_k_tcopy = same_page and (exact_native or vec_k_bf16) and d_tile_aligned and swz_k and (not use_int64_cache_idx)
    SMEM_CAP = 512 if MAX_POOLS <= 512 else (1024 if MAX_POOLS <= 1024 else 2048)

    @T.prim_func
    def paged_pool_score_and_topk(
        Q: T.Tensor((T_ROWS, H, D), q_ts),
        W: T.Tensor((T_ROWS, H), w_ts),
        PoolPages: T.Tensor((NUM_PAGES, POOLS_PER_PAGE, D), k_ts),
        BlockTables: T.Tensor((NUM_SEQS, PAGES_PER_SEQ), "int32"),
        SeqIds: T.Tensor((T_ROWS,), "int32"),
        NumPools: T.Tensor((T_ROWS,), "int32"),
        OutIds: T.Tensor((T_ROWS, K), "int32"),
    ):
        with T.Kernel(T_ROWS, threads=BT) as tx:
            tid = T.get_thread_binding(0)

            Q0_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            if q_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            if q_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D_TILE), comp_ts)
            K0_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if k_slices >= 2:
                K1_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if k_slices >= 3:
                K2_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if swz_q:
                T.annotate_layout({Q0_sh: tilelang.layout.make_swizzled_layout(Q0_sh)})
                if q_slices >= 2:
                    T.annotate_layout({Q1_sh: tilelang.layout.make_swizzled_layout(Q1_sh)})
                if q_slices >= 3:
                    T.annotate_layout({Q2_sh: tilelang.layout.make_swizzled_layout(Q2_sh)})
            if swz_k:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
                if k_slices >= 2:
                    T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})
                if k_slices >= 3:
                    T.annotate_layout({K2_sh: tilelang.layout.make_swizzled_layout(K2_sh)})

            W_sh = T.alloc_shared((BH,), accum)
            tile_scores_sh = T.alloc_shared((BP,), accum)
            keys_all_sh = T.alloc_shared((SMEM_CAP,), "int32")
            hist_sh = T.alloc_shared((16, BT), "int32")
            part_sh = T.alloc_shared((16, 8), "int32")
            valid_sh = T.alloc_shared((BT,), "int32")
            sel_sh = T.alloc_shared((BT,), "int32")
            scan_sh = T.alloc_shared((BT,), "int32")
            chunk_sum_sh = T.alloc_shared((16,), "int32")
            if not same_page:
                phys_sh = T.alloc_shared((max(256, BP),), "int32")
                off_sh = T.alloc_shared((max(256, BP),), "int32")

            S_frag = T.alloc_fragment((BH, BP), accum)
            score_acc = T.alloc_fragment((BP,), accum)

            max_pos = 0x7FFFFFFF
            exp_inf = 0x7F800000
            min_key = -0x7FFFFFFF
            b_id = tid // 8
            lane8 = tid - b_id * 8
            chunk_id = b_id

            n_pools = T.min(T.max(NumPools[tx], 0), T.min(MAX_POOLS, SMEM_CAP))
            num_score_blocks = T.ceildiv(n_pools, BP)
            num_tiles = T.ceildiv(n_pools, BT)

            has_any_v = T.alloc_var("int32")
            score_f = T.alloc_var("float32")
            s_v = T.alloc_var("int32")
            key_v = T.alloc_var("int32")
            nib_v = T.alloc_var("int32")
            valid_count_v = T.alloc_var("int32")
            keep_all_v = T.alloc_var("int32")
            done_exact_v = T.alloc_var("int32")
            done_shift_v = T.alloc_var("int32")
            pref_v = T.alloc_var("int32")
            rk_v = T.alloc_var("int32")
            found_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            num_narrow_v = T.alloc_var("int32")
            do_pass_v = T.alloc_var("int32")
            fast_direct_v = T.alloc_var("int32")
            emit_tiles_v = T.alloc_var("int32")
            ties_seen_v = T.alloc_var("int32")
            out_written_v = T.alloc_var("int32")
            do_ties_v = T.alloc_var("int32")
            gt_v = T.alloc_var("int32")
            eq_v = T.alloc_var("int32")
            sel_v = T.alloc_var("int32")
            my_off_v = T.alloc_var("int32")
            tile_total_v = T.alloc_var("int32")
            cs_v = T.alloc_var("int32")
            eq_inc_v = T.alloc_var("int32")

            out_written_v = 0
            has_any_v = T.if_then_else(n_pools > 0, 1, 0)

            for _work in T.serial(has_any_v):
                seq = T.min(T.max(SeqIds[tx], 0), NUM_SEQS - 1)
                for b_i in T.serial(16):
                    hist_sh[b_i, tid] = 0

                # Load Q (and Ozaki slices) + W ONCE per row
                if use_q_tcopy:
                    T.copy(Q[tx, 0:BH, :], Q0_sh, disable_tma=True)
                elif exact_native:
                    if h_aligned and d_tile_aligned:
                        for h, d in T.Parallel(BH, D_TILE):
                            Q0_sh[h, d] = Q[tx, h, d]
                    else:
                        T.clear(Q0_sh)
                        T.sync_threads()
                        for h, d in T.Parallel(BH, D_TILE):
                            if (h < H) & (d < D):
                                Q0_sh[h, d] = Q[tx, T.min(h, H - 1), T.min(d, D - 1)]
                elif vec_q_ozaki:
                    for h, d in T.Parallel(BH, D_TILE):
                        qf = Q[tx, h, d]
                        q0 = T.Cast(comp_ts, qf)
                        Q0_sh[h, d] = q0
                        qr1 = qf - T.Cast(accum, q0)
                        q1 = T.Cast(comp_ts, qr1)
                        Q1_sh[h, d] = q1
                        Q2_sh[h, d] = T.Cast(comp_ts, qr1 - T.Cast(accum, q1))
                else:
                    for idx in T.serial(T.ceildiv(BH * D_TILE, BT)):
                        flat = idx * BT + tid
                        if flat < BH * D_TILE:
                            h = flat // D_TILE
                            d = flat - h * D_TILE
                            ok = (h < H) & (d < D)
                            qf = T.if_then_else(
                                ok,
                                T.Cast(accum, Q[tx, T.min(h, H - 1), T.min(d, D - 1)]),
                                0.0,
                            )
                            q0 = T.Cast(comp_ts, qf)
                            Q0_sh[h, d] = q0
                            if q_slices >= 2:
                                qr1 = qf - T.Cast(accum, q0)
                                q1 = T.Cast(comp_ts, qr1)
                                Q1_sh[h, d] = q1
                                if q_slices >= 3:
                                    qr2 = qr1 - T.Cast(accum, q1)
                                    Q2_sh[h, d] = T.Cast(comp_ts, qr2)
                if tid < BH:
                    W_sh[tid] = T.if_then_else(
                        tid < H,
                        T.Cast(accum, W[tx, T.min(tid, H - 1)]),
                        0.0,
                    )
                T.sync_threads()

                # Score live pool blocks into SMEM keys_all_sh + fused Pass-0 histogram
                for pb in T.serial(num_score_blocks):
                    block_start = pb * BP
                    if same_page:
                        logical = T.min(T.max(block_start // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                        off0 = block_start - logical * POOLS_PER_PAGE
                        phys_p = T.min(T.max(BlockTables[seq, logical], 0), NUM_PAGES - 1)
                        if use_k_tcopy:
                            if POOLS_PER_PAGE == BP:
                                T.copy(PoolPages[phys_p, 0:BP, :], K0_sh, disable_tma=True)
                            else:
                                T.copy(PoolPages[phys_p, off0 : off0 + BP, :], K0_sh, disable_tma=True)
                        elif exact_native or vec_k_bf16:
                            if d_tile_aligned:
                                for p, d in T.Parallel(BP, D_TILE):
                                    if use_int64_cache_idx:
                                        if POOLS_PER_PAGE == BP:
                                            K0_sh[p, d] = PoolPages[T.Cast("int64", phys_p), p, d]
                                        else:
                                            K0_sh[p, d] = PoolPages[T.Cast("int64", phys_p), off0 + p, d]
                                    else:
                                        if POOLS_PER_PAGE == BP:
                                            K0_sh[p, d] = PoolPages[phys_p, p, d]
                                        else:
                                            K0_sh[p, d] = PoolPages[phys_p, off0 + p, d]
                            else:
                                T.clear(K0_sh)
                                T.sync_threads()
                                for p, d in T.Parallel(BP, D_TILE):
                                    c_idx = block_start + p
                                    if (c_idx < n_pools) & (d < D):
                                        if use_int64_cache_idx:
                                            K0_sh[p, d] = PoolPages[T.Cast("int64", phys_p), off0 + p, T.min(d, D - 1)]
                                        else:
                                            K0_sh[p, d] = PoolPages[phys_p, off0 + p, T.min(d, D - 1)]
                        else:
                            for idx in T.serial(T.ceildiv(BP * D_TILE, BT)):
                                flat = idx * BT + tid
                                if flat < BP * D_TILE:
                                    p = flat // D_TILE
                                    d = flat - p * D_TILE
                                    c_idx = block_start + p
                                    ok = (c_idx < n_pools) & (d < D)
                                    if use_int64_cache_idx:
                                        kf = T.if_then_else(
                                            ok,
                                            T.Cast(
                                                accum,
                                                PoolPages[T.Cast("int64", phys_p), off0 + p, T.min(d, D - 1)],
                                            ),
                                            0.0,
                                        )
                                    else:
                                        kf = T.if_then_else(
                                            ok,
                                            T.Cast(accum, PoolPages[phys_p, off0 + p, T.min(d, D - 1)]),
                                            0.0,
                                        )
                                    k0 = T.Cast(comp_ts, kf)
                                    K0_sh[p, d] = k0
                                    if k_slices >= 2:
                                        kr1 = kf - T.Cast(accum, k0)
                                        k1 = T.Cast(comp_ts, kr1)
                                        K1_sh[p, d] = k1
                                        if k_slices >= 3:
                                            kr2 = kr1 - T.Cast(accum, k1)
                                            K2_sh[p, d] = T.Cast(comp_ts, kr2)
                    else:
                        if tid < BP:
                            c_idx = block_start + tid
                            safe_c = T.if_then_else(c_idx < n_pools, c_idx, 0)
                            logical = T.min(T.max(safe_c // POOLS_PER_PAGE, 0), PAGES_PER_SEQ - 1)
                            off = safe_c - logical * POOLS_PER_PAGE
                            phys = T.min(T.max(BlockTables[seq, logical], 0), NUM_PAGES - 1)
                            phys_sh[tid] = phys
                            off_sh[tid] = off
                        T.sync_threads()

                        if exact_native or vec_k_bf16:
                            if d_tile_aligned:
                                for p, d in T.Parallel(BP, D_TILE):
                                    if use_int64_cache_idx:
                                        K0_sh[p, d] = PoolPages[T.Cast("int64", phys_sh[p]), off_sh[p], d]
                                    else:
                                        K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], d]
                            else:
                                T.clear(K0_sh)
                                T.sync_threads()
                                for p, d in T.Parallel(BP, D_TILE):
                                    if ((block_start + p) < n_pools) & (d < D):
                                        if use_int64_cache_idx:
                                            K0_sh[p, d] = PoolPages[
                                                T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)
                                            ]
                                        else:
                                            K0_sh[p, d] = PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]
                        else:
                            for idx in T.serial(T.ceildiv(BP * D_TILE, BT)):
                                flat = idx * BT + tid
                                if flat < BP * D_TILE:
                                    p = flat // D_TILE
                                    d = flat - p * D_TILE
                                    ok = ((block_start + p) < n_pools) & (d < D)
                                    if use_int64_cache_idx:
                                        kf = T.if_then_else(
                                            ok,
                                            T.Cast(
                                                accum,
                                                PoolPages[T.Cast("int64", phys_sh[p]), off_sh[p], T.min(d, D - 1)],
                                            ),
                                            0.0,
                                        )
                                    else:
                                        kf = T.if_then_else(
                                            ok,
                                            T.Cast(accum, PoolPages[phys_sh[p], off_sh[p], T.min(d, D - 1)]),
                                            0.0,
                                        )
                                    k0 = T.Cast(comp_ts, kf)
                                    K0_sh[p, d] = k0
                                    if k_slices >= 2:
                                        kr1 = kf - T.Cast(accum, k0)
                                        k1 = T.Cast(comp_ts, kr1)
                                        K1_sh[p, d] = k1
                                        if k_slices >= 3:
                                            kr2 = kr1 - T.Cast(accum, k1)
                                            K2_sh[p, d] = T.Cast(comp_ts, kr2)
                    T.sync_threads()

                    T.clear(S_frag)
                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True)
                    if q_slices >= 2:
                        T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                    if k_slices >= 2:
                        T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                    if q_slices >= 3:
                        T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)
                    if (q_slices >= 2) and (k_slices >= 2):
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if k_slices >= 3:
                        T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                    for h, p in T.Parallel(BH, BP):
                        if use_relu:
                            S_frag[h, p] = W_sh[h] * T.max(S_frag[h, p] * scale_f, 0.0)
                        else:
                            S_frag[h, p] = W_sh[h] * (S_frag[h, p] * scale_f)
                    T.reduce_sum(S_frag, score_acc, dim=0, clear=True)
                    for p in T.Parallel(BP):
                        tile_scores_sh[p] = score_acc[p]
                    T.sync_threads()

                    # Unique 1-thread-per-pool bitcast + Pass-0 histogram update
                    if tid < BP:
                        c_idx = block_start + tid
                        if c_idx < n_pools:
                            safe_c = T.min(c_idx, SMEM_CAP - 1)
                            score_f = tile_scores_sh[tid]
                            u = T.reinterpret(score_f, "int32")
                            mag = u & max_pos
                            is_v = (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                            key_v = T.if_then_else(is_v, T.if_then_else(u < 0, -mag, u), min_key)
                            keys_all_sh[safe_c] = key_v
                            if is_v:
                                nib_v = ((key_v >> 28) + 8) & 15
                                hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                    T.sync_threads()

                # Reduce hist_sh[16, 128] -> chunk_sum_sh[16]
                s_v = 0
                for j in T.serial(16):
                    s_v = s_v + hist_sh[b_id, j * 8 + lane8]
                part_sh[b_id, lane8] = s_v
                T.sync_threads()
                if tid < 16:
                    s_v = 0
                    for j in T.serial(8):
                        s_v = s_v + part_sh[tid, j]
                    chunk_sum_sh[tid] = s_v
                T.sync_threads()

                valid_count_v = 0
                for b in T.serial(16):
                    valid_count_v = valid_count_v + chunk_sum_sh[b]
                keep_all_v = 1
                done_exact_v = 0
                done_shift_v = 28
                pref_v = 0
                rk_v = 0
                if valid_count_v > K:
                    keep_all_v = 0
                    rk_v = K
                    found_v = 0
                    for rb in T.serial(16):
                        b_idx = 15 - rb
                        if found_v == 0:
                            cnt_v = chunk_sum_sh[b_idx]
                            if cnt_v >= rk_v:
                                pref_v = b_idx - 8
                                found_v = 1
                                if cnt_v == rk_v:
                                    done_exact_v = 1
                                    done_shift_v = 28
                            else:
                                rk_v = rk_v - cnt_v

                fast_direct_v = T.if_then_else((keep_all_v != 0) & (valid_count_v == n_pools), 1, 0)
                for _fd in T.serial(fast_direct_v):
                    for p_tile in T.serial(T.ceildiv(K, BT)):
                        slot = p_tile * BT + tid
                        if (slot < n_pools) & (slot < K):
                            OutIds[tx, slot] = slot
                    out_written_v = T.min(n_pools, K)

                num_narrow_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0), 7, 0)
                for p in T.serial(num_narrow_v):
                    do_pass_v = T.if_then_else(done_exact_v == 0, 1, 0)
                    for _dp in T.serial(do_pass_v):
                        shift_i = 24 - 4 * p
                        prev_shift_i = 28 - 4 * p
                        for b_i in T.serial(16):
                            hist_sh[b_i, tid] = 0
                        for tile in T.serial(num_tiles):
                            idx = tile * BT + tid
                            if idx < n_pools:
                                key_v = keys_all_sh[T.min(idx, SMEM_CAP - 1)]
                                if (key_v != min_key) & ((key_v >> prev_shift_i) == pref_v):
                                    nib_v = (key_v >> shift_i) & 15
                                    hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + 1
                        T.sync_threads()

                        s_v = 0
                        for j in T.serial(16):
                            s_v = s_v + hist_sh[b_id, j * 8 + lane8]
                        part_sh[b_id, lane8] = s_v
                        T.sync_threads()
                        if tid < 16:
                            s_v = 0
                            for j in T.serial(8):
                                s_v = s_v + part_sh[tid, j]
                            chunk_sum_sh[tid] = s_v
                        T.sync_threads()

                        found_v = 0
                        for rb in T.serial(16):
                            b_idx = 15 - rb
                            if found_v == 0:
                                cnt_v = chunk_sum_sh[b_idx]
                                if cnt_v >= rk_v:
                                    pref_v = T.Cast(
                                        "int32",
                                        (T.Cast("uint32", pref_v) << T.Cast("uint32", 4)) | T.Cast("uint32", b_idx),
                                    )
                                    found_v = 1
                                    if cnt_v == rk_v:
                                        done_exact_v = 1
                                        done_shift_v = shift_i
                                else:
                                    rk_v = rk_v - cnt_v

                ties_seen_v = 0
                emit_tiles_v = T.if_then_else((valid_count_v > 0) & (fast_direct_v == 0), num_tiles, 0)
                for tile in T.serial(emit_tiles_v):
                    idx = tile * BT + tid
                    in_b = idx < n_pools
                    key_v = T.if_then_else(in_b, keys_all_sh[T.min(idx, SMEM_CAP - 1)], min_key)
                    is_v = in_b & (key_v != min_key)
                    gt_v = T.if_then_else(
                        is_v
                        & (
                            (keep_all_v != 0)
                            | ((done_exact_v != 0) & ((key_v >> done_shift_v) >= pref_v))
                            | ((done_exact_v == 0) & (key_v > pref_v))
                        ),
                        1,
                        0,
                    )
                    eq_v = T.if_then_else(is_v & (keep_all_v == 0) & (done_exact_v == 0) & (key_v == pref_v), 1, 0)

                    sel_v = gt_v
                    do_ties_v = T.if_then_else((keep_all_v == 0) & (done_exact_v == 0) & (ties_seen_v < rk_v), 1, 0)
                    for _dt in T.serial(do_ties_v):
                        valid_sh[tid] = eq_v
                        T.sync_threads()
                        if tid < 16:
                            s_v = 0
                            for j in T.serial(8):
                                s_v = s_v + valid_sh[tid * 8 + j]
                                scan_sh[tid * 8 + j] = s_v
                            chunk_sum_sh[tid] = s_v
                        T.sync_threads()
                        my_off_v = 0
                        tile_total_v = 0
                        for c in T.serial(16):
                            cs_v = chunk_sum_sh[c]
                            my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                            tile_total_v = tile_total_v + cs_v
                        eq_inc_v = scan_sh[tid] + my_off_v
                        keep_eq = (eq_v != 0) & ((ties_seen_v + eq_inc_v) <= rk_v)
                        sel_v = T.if_then_else((gt_v != 0) | keep_eq, 1, 0)
                        ties_seen_v = ties_seen_v + tile_total_v

                    sel_sh[tid] = sel_v
                    T.sync_threads()
                    if tid < 16:
                        s_v = 0
                        for j in T.serial(8):
                            s_v = s_v + sel_sh[tid * 8 + j]
                            scan_sh[tid * 8 + j] = s_v
                        chunk_sum_sh[tid] = s_v
                    T.sync_threads()

                    my_off_v = 0
                    tile_total_v = 0
                    for c in T.serial(16):
                        cs_v = chunk_sum_sh[c]
                        my_off_v = my_off_v + T.if_then_else(c < chunk_id, cs_v, 0)
                        tile_total_v = tile_total_v + cs_v
                    if sel_v != 0:
                        slot = out_written_v + (scan_sh[tid] + my_off_v) - 1
                        if slot < K:
                            OutIds[tx, slot] = idx
                    out_written_v = out_written_v + tile_total_v

            for p_tile in T.serial(T.ceildiv(K, BT)):
                slot = p_tile * BT + tid
                if (slot >= out_written_v) & (slot < K):
                    OutIds[tx, slot] = -1

    return paged_pool_score_and_topk
