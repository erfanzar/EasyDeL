# Copyright 2026 The EasyDeL/ejKernel Author @erfanzar (Erfan Zare Chavoshi).
# SPDX-License-Identifier: Apache-2.0
"""Pure TileLang Blackwell SM100/SM103 GPU kernels for zero-atomic stable MoE route sorting."""

import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

MAX_EXPERTS, BLOCK_P = 512, 2048
DEFAULT_NUM_CTAS, LARGE_NUM_CTAS, LARGE_CTAS_MIN_PAIRS = 296, 592, 131072


def _layout(num_experts: int) -> tuple[int, int, int, int, int, int]:
    e = int(num_experts)
    if not (1 <= e <= MAX_EXPERTS):
        raise ValueError(f"num_experts must be in [1, {MAX_EXPERTS}], got {e}.")
    nb, threads = e + 1, 512
    nw, wpw = (64, 4) if e <= 64 else ((32, 2) if e <= 256 else (16, 1))
    bpt, ns = (nb + threads - 1) // threads, ((nb + 3) // 4) * 4
    return nb, nw, wpw, threads, bpt, (ns + 4 if ns % 32 == 0 else ns)


def make_moe_route_sort_block_hist_prim_func(num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA sub-warp-private zero-atomic histogram ``@T.prim_func``."""
    E, NUM_CTAS, BP = int(num_experts), int(num_ctas), int(BLOCK_P)
    NB, NW, WPW, THREADS, BPT, NB_STRIDE = _layout(E)
    WSTEP, LSTEPS, P = 32 // WPW, BP // THREADS, tilelang_dynamic("P", "int32")

    @T.prim_func
    def moe_route_sort_block_hist(SortKeys: T.Tensor((P,), "int32"), BlockCounts: T.Tensor((NUM_CTAS, NB), "int32")):
        with T.Kernel(NUM_CTAS, threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            wid = (tid // 32) * WPW + (tid % 32) // WSTEP
            is_w = ((tid % 32) % WSTEP) == 0
            K_sh = T.alloc_shared((BP,), "int32")
            W_sh = T.alloc_shared((NW, NB_STRIDE), "int32")
            for u in T.unroll(BPT):
                b = u * THREADS + tid
                if b < NB:
                    for w in T.serial(NW):
                        W_sh[w, b] = 0
            T.sync_threads()
            chunk = T.ceildiv(P, NUM_CTAS)
            s0 = T.min(bx * chunk, P)
            s1 = T.min(s0 + chunk, P)
            tot_v = T.alloc_var("int32")
            for blk in T.serial(T.ceildiv(s1 - s0, BP)):
                b0 = s0 + blk * BP
                bc = T.min(BP, s1 - b0)
                for s in T.unroll(LSTEPS):
                    idx = s * THREADS + tid
                    if idx < bc:
                        rk = SortKeys[b0 + idx]
                        K_sh[idx] = T.if_then_else((rk >= 0) & (rk < E), rk, E)
                T.sync_threads()
                if is_w:
                    wc = T.ceildiv(bc, NW)
                    ws = T.min(wid * wc, bc)
                    we = T.min(ws + wc, bc)
                    for j in T.serial(we - ws):
                        kv = K_sh[ws + j]
                        W_sh[wid, kv] = W_sh[wid, kv] + 1
                T.sync_threads()
            for u in T.unroll(BPT):
                b = u * THREADS + tid
                if b < NB:
                    tot_v = 0
                    for w in T.serial(NW):
                        tot_v = tot_v + W_sh[w, b]
                    BlockCounts[bx, b] = tot_v

    return moe_route_sort_block_hist


def make_moe_route_sort_block_scan_prim_func(num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA Hillis-Steele SMEM prefix-scan ``@T.prim_func`` producing ``BlockOffsets`` and ``GroupSizes``."""
    E, NUM_CTAS, NB = int(num_experts), int(num_ctas), int(num_experts) + 1
    THREADS, STEPS = (128, 7) if E <= 128 else ((256, 8) if E <= 256 else (512, 9))

    @T.prim_func
    def moe_route_sort_block_scan(
        BlockCounts: T.Tensor((NUM_CTAS, NB), "int32"),
        BlockOffsets: T.Tensor((NUM_CTAS, NB), "int32"),
        GroupSizes: T.Tensor((E,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as _bx:
            tid = T.get_thread_binding(0)
            scan_a = T.alloc_shared((THREADS,), "int32")
            scan_b = T.alloc_shared((THREADS,), "int32")
            tot_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            tot_v = 0
            if tid < E:
                for c in T.serial(NUM_CTAS):
                    tot_v = tot_v + BlockCounts[c, tid]
                GroupSizes[tid] = tot_v
            scan_a[tid] = tot_v
            T.sync_threads()
            for st in T.unroll(STEPS):
                d = 1 << st
                scan_b[tid] = T.if_then_else(tid >= d, scan_a[tid] + scan_a[T.max(tid - d, 0)], scan_a[tid])
                T.sync_threads()
                scan_a[tid] = scan_b[tid]
                T.sync_threads()
            if tid < E:
                run_v = scan_a[tid] - tot_v
                for c in T.serial(NUM_CTAS):
                    BlockOffsets[c, tid] = run_v
                    run_v = run_v + BlockCounts[c, tid]
            if tid == 0:
                run_v = scan_a[E - 1]
                for c in T.serial(NUM_CTAS):
                    BlockOffsets[c, E] = run_v
                    run_v = run_v + BlockCounts[c, E]

    return moe_route_sort_block_scan


def make_moe_route_sort_block_scatter_prim_func(num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA sub-warp-private zero-atomic scatter ``@T.prim_func``."""
    E, NUM_CTAS, BP = int(num_experts), int(num_ctas), int(BLOCK_P)
    NB, NW, WPW, THREADS, BPT, NB_STRIDE = _layout(E)
    WSTEP, LSTEPS, P = 32 // WPW, BP // THREADS, tilelang_dynamic("P", "int32")

    @T.prim_func
    def moe_route_sort_block_scatter(
        SortKeys: T.Tensor((P,), "int32"),
        BlockOffsets: T.Tensor((NUM_CTAS, NB), "int32"),
        Order: T.Tensor((P,), "int32"),
        Positions: T.Tensor((P,), "int32"),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            wid = (tid // 32) * WPW + (tid % 32) // WSTEP
            is_w = ((tid % 32) % WSTEP) == 0
            K_sh = T.alloc_shared((BP,), "int32")
            W_sh = T.alloc_shared((NW, NB_STRIDE), "int32")
            cta_off = T.alloc_local((BPT,), "int32")
            prefix = T.alloc_local((NW,), "int32")
            for u in T.unroll(BPT):
                b = u * THREADS + tid
                cta_off[u] = T.if_then_else(b < NB, BlockOffsets[bx, T.min(b, E)], 0)
            chunk = T.ceildiv(P, NUM_CTAS)
            s0 = T.min(bx * chunk, P)
            s1 = T.min(s0 + chunk, P)
            run_v = T.alloc_var("int32")
            for blk in T.serial(T.ceildiv(s1 - s0, BP)):
                b0 = s0 + blk * BP
                bc = T.min(BP, s1 - b0)
                for s in T.unroll(LSTEPS):
                    idx = s * THREADS + tid
                    if idx < bc:
                        rk = SortKeys[b0 + idx]
                        K_sh[idx] = T.if_then_else((rk >= 0) & (rk < E), rk, E)
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        for w in T.serial(NW):
                            W_sh[w, b] = 0
                T.sync_threads()
                wc = T.ceildiv(bc, NW)
                ws = T.min(wid * wc, bc)
                we = T.min(ws + wc, bc)
                if is_w:
                    for j in T.serial(we - ws):
                        kv = K_sh[ws + j]
                        W_sh[wid, kv] = W_sh[wid, kv] + 1
                T.sync_threads()
                # Read all worker counts before replacing them. An in-place
                # read/write loop lets TileLang insert a CTA barrier inside
                # `b < NB`; only lane zero owns bucket 512 (the sentinel).
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        run_v = cta_off[u]
                        for w in T.unroll(NW):
                            prefix[w] = run_v
                            run_v = run_v + W_sh[w, b]
                        cta_off[u] = run_v
                    T.sync_threads()
                    if b < NB:
                        for w in T.unroll(NW):
                            W_sh[w, b] = prefix[w]
                T.sync_threads()
                if is_w:
                    for j in T.serial(we - ws):
                        loc = ws + j
                        kv = K_sh[loc]
                        pos = W_sh[wid, kv]
                        W_sh[wid, kv] = pos + 1
                        K_sh[loc] = pos
                        Order[pos] = b0 + loc
                T.sync_threads()
                for s in T.unroll(LSTEPS):
                    idx = s * THREADS + tid
                    if idx < bc:
                        Positions[b0 + idx] = K_sh[idx]
                T.sync_threads()

    return moe_route_sort_block_scatter
