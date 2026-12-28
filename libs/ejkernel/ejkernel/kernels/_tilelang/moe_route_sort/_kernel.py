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

"""Pure TileLang Blackwell SM100/SM103 GPU kernels for MoE route sorting.

Computes ``(order, positions, group_sizes)`` in a zero-atomic, 100% deterministic
stable counting sort over ``1 <= num_experts <= 1024``:

1. **Single-CTA SMEM Broadcast** (:func:`make_moe_route_sort_single_cta_prim_func`,
   used for ``pairs <= 4096``, e.g. all decode and small-prefill steps):
   - Loads keys into an 8 KiB SMEM staging buffer (``BLOCK_P = 2048``) while
     clamping out-of-range keys (``< 0`` or ``>= E``) to sentinel bucket ``E``.
   - Each thread owns disjoint bucket(s) and scans ``K_sh[0..blk_cnt-1]`` with
     100% SMEM broadcast (zero bank conflicts, zero atomics).
   - Computes exact exclusive bucket offsets via an unrolled double-buffered
     Hillis-Steele prefix sum in SMEM and emits ``GroupSizes[0..E-1]``.
   - When ``pairs <= BLOCK_P`` (all typical decode buckets up to ``B=256, k=8``),
     reuses the keys already resident in ``K_sh`` with zero second global read,
     writing ``Order[cur] = p`` and ``Positions[p] = cur`` in strictly ascending
     ``p`` order.

2. **Multi-CTA Parallel Counting Sort** (used for ``pairs > 4096``, e.g. large
   prefill and 131K-token training where ``P = 786,432``):
   - :func:`make_moe_route_sort_block_hist_prim_func`: ``NUM_CTAS = 128`` CTAs
     each count a contiguous slice ``[bx * chunk, min((bx + 1) * chunk, P))``
     in 2048-key SMEM broadcast chunks into ``BlockCounts[bx, b]``.
   - :func:`make_moe_route_sort_block_scan_prim_func`: 1 CTA reduces
     ``BlockCounts`` across CTAs into ``GroupSizes[0..E-1]``, computes global
     exclusive bucket bases via Hillis-Steele SMEM prefix sum, and produces
     coalesced per-CTA starting cursors ``BlockOffsets[bx, b]``.
   - :func:`make_moe_route_sort_block_scatter_prim_func`: ``NUM_CTAS = 128`` CTAs
     stream their slices in strictly ascending ``p`` order from their exact
     disjoint cursor ranges, writing ``Order`` and ``Positions`` with zero
     atomics and zero data races.

All kernels strictly follow TileLang 0.1.9 + Blackwell SM100 lowering rules:
no ``from __future__ import annotations``, no ``ast.IfExp`` inside
``@T.prim_func``, ``out_idx=None`` with explicit input+output buffer lists,
``T.alloc_var`` for mutable scalars, ``tilelang_dynamic`` on ``P = pairs`` so
one cubin per ``num_experts`` is reused across all batch sizes, and zero
runtime ``if`` wrapping ``T.sync_threads()``.
"""

import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

SINGLE_CTA_MAX_PAIRS = 2048
MAX_EXPERTS = 1024
BLOCK_P = 2048
DEFAULT_NUM_CTAS = 128


def route_sort_layout(num_experts: int) -> tuple[int, int, int, int, int]:
    """Compute ``(nb, threads, bpt, pad_nb, scan_steps)`` for ``1 <= num_experts <= 1024``.

    Args:
        num_experts: Number of valid expert buckets ``E``.

    Returns:
        Tuple ``(nb, threads, bpt, pad_nb, scan_steps)`` where ``nb = E + 1``
        includes the sentinel bucket, ``threads`` is in ``{128, 256, 512}``,
        ``bpt = ceildiv(nb, threads)`` is buckets per thread, ``pad_nb`` is the
        smallest power of two ``>= max(nb, threads)``, and ``scan_steps`` is
        ``log2(pad_nb)``.
    """
    e = int(num_experts)
    if e < 1 or e > MAX_EXPERTS:
        raise ValueError(f"num_experts must be in [1, {MAX_EXPERTS}], got {e}.")
    nb = e + 1
    if nb <= 128:
        threads = 128
    elif nb <= 256:
        threads = 256
    elif nb <= 512:
        threads = 512
    else:
        threads = 256
    bpt = (nb + threads - 1) // threads
    pad_nb = 1
    scan_steps = 0
    while pad_nb < nb or pad_nb < threads:
        pad_nb *= 2
        scan_steps += 1
    return nb, threads, bpt, pad_nb, scan_steps


def make_moe_route_sort_single_cta_prim_func(*, num_experts: int):
    """Build single-CTA SMEM-broadcast deterministic stable counting sort ``@T.prim_func``.

    For ``num_experts <= 512`` (all standard MoE models: Mixtral 8, Nemotron 128,
    DeepSeek V3/V4 256, DeepSeek V4.1 384, GLM-5 256/288, Kimi 256, Qwen3-Next /
    Qwen4 512), uses a **16-warp (512-thread) warp-parallel counting sort** over
    ``P <= 2048``: each warp counts and scatters only ``ceildiv(P, 16)`` keys
    (16x fewer serial iterations than a single-pass CTA scan), with an in-place
    cross-warp SMEM prefix sum over valid experts ``0..E-1`` (the trailing
    sentinel bucket ``E`` takes ``scan_out[E - 1]`` directly, keeping SMEM under
    45 KiB even at ``E = 512``) and zero atomics. For ``513 <= num_experts <= 1024``,
    uses the general bucket-per-thread SMEM-broadcast path.

    Grid: ``(1,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``SortKeys [P]`` (``int32``).
        Outputs (1..3): ``Order [P]`` (``int32``), ``Positions [P]`` (``int32``),
        ``GroupSizes [E]`` (``int32``).
    """
    E = int(num_experts)
    NB = E + 1
    BP = int(BLOCK_P)
    P = tilelang_dynamic("P", "int32")

    if E <= 512:
        NUM_WARPS = 16
        THREADS = 512
        BPL = (NB + 31) // 32
        NB_STRIDE = ((NB + 3) // 4) * 4
        if NB_STRIDE % 32 == 0:
            NB_STRIDE += 4
        if E <= 256:
            PAD_E = 256
            SCAN_STEPS = 8
        else:
            PAD_E = 512
            SCAN_STEPS = 9
        SCAN_PAIRS = SCAN_STEPS // 2
        SCAN_HAS_ODD = (SCAN_STEPS % 2) == 1
        LOAD_STEPS = BP // THREADS

        @T.prim_func
        def moe_route_sort_single_cta_warp_parallel(
            SortKeys: T.Tensor((P,), "int32"),
            Order: T.Tensor((P,), "int32"),
            Positions: T.Tensor((P,), "int32"),
            GroupSizes: T.Tensor((E,), "int32"),
        ):
            with T.Kernel(1, threads=THREADS) as _bx:
                tid = T.get_thread_binding(0)
                warp_id = tid // 32
                lane = tid - warp_id * 32

                K_sh = T.alloc_shared((BP,), "int32")
                W_sh = T.alloc_shared((NUM_WARPS, NB_STRIDE), "int32")
                scan_a = T.alloc_shared((PAD_E,), "int32")
                scan_b = T.alloc_shared((PAD_E,), "int32")

                w_cnt_loc = T.alloc_local((BPL,), "int32")
                w_cur_loc = T.alloc_local((BPL,), "int32")

                raw_k_v = T.alloc_var("int32")
                clamped_k_v = T.alloc_var("int32")
                kv = T.alloc_var("int32")
                wc_v = T.alloc_var("int32")
                tot_v = T.alloc_var("int32")
                base_v = T.alloc_var("int32")
                sent_tot_v = T.alloc_var("int32")
                sent_base_v = T.alloc_var("int32")
                any_live_v = T.alloc_var("int32")
                pos_v = T.alloc_var("int32")

                # Coalesced single-pass load of SortKeys[0..P-1] into K_sh (P <= 2048).
                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < P:
                        raw_k_v = SortKeys[idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                T.sync_threads()

                # Pass 1: 16-warp parallel histogram (ceildiv(P, 16) keys per warp).
                w_chunk = T.ceildiv(P, NUM_WARPS)
                w_start = T.min(warp_id * w_chunk, P)
                w_end = T.min(w_start + w_chunk, P)
                w_len = w_end - w_start

                for u in T.unroll(BPL):
                    w_cnt_loc[u] = 0

                for j in T.serial(w_len):
                    kv = K_sh[w_start + j]
                    for u in T.unroll(BPL):
                        b = u * 32 + lane
                        if b < NB:
                            if kv == b:
                                w_cnt_loc[u] = w_cnt_loc[u] + 1

                for u in T.unroll(BPL):
                    b = u * 32 + lane
                    if b < NB:
                        W_sh[warp_id, b] = w_cnt_loc[u]
                T.sync_threads()

                # Pass 2: In-place cross-warp exclusive scan + Hillis-Steele bucket scan over 0..E-1.
                # Bucket E is the trailing sentinel bucket; its exclusive base is simply the
                # inclusive prefix sum at index E - 1 (all valid experts combined).
                tot_v = 0
                if tid < E:
                    for w in T.unroll(NUM_WARPS):
                        wc_v = W_sh[w, tid]
                        W_sh[w, tid] = tot_v
                        tot_v = tot_v + wc_v
                    scan_a[tid] = tot_v
                    GroupSizes[tid] = tot_v
                elif tid < PAD_E:
                    scan_a[tid] = 0
                if tid == 0:
                    sent_tot_v = 0
                    for w in T.unroll(NUM_WARPS):
                        wc_v = W_sh[w, E]
                        W_sh[w, E] = sent_tot_v
                        sent_tot_v = sent_tot_v + wc_v
                T.sync_threads()

                for sp in T.unroll(SCAN_PAIRS):
                    stride0 = 1 << (2 * sp)
                    if tid < PAD_E:
                        scan_b[tid] = T.if_then_else(
                            tid >= stride0,
                            scan_a[tid] + scan_a[T.max(tid - stride0, 0)],
                            scan_a[tid],
                        )
                    T.sync_threads()

                    stride1 = 1 << (2 * sp + 1)
                    if tid < PAD_E:
                        scan_a[tid] = T.if_then_else(
                            tid >= stride1,
                            scan_b[tid] + scan_b[T.max(tid - stride1, 0)],
                            scan_b[tid],
                        )
                    T.sync_threads()

                if SCAN_HAS_ODD:
                    stride_last = 1 << (SCAN_STEPS - 1)
                    if tid < PAD_E:
                        scan_b[tid] = T.if_then_else(
                            tid >= stride_last,
                            scan_a[tid] + scan_a[T.max(tid - stride_last, 0)],
                            scan_a[tid],
                        )
                    T.sync_threads()

                if tid < E:
                    if SCAN_HAS_ODD:
                        base_v = scan_b[tid] - tot_v
                    else:
                        base_v = scan_a[tid] - tot_v
                    for w in T.unroll(NUM_WARPS):
                        W_sh[w, tid] = W_sh[w, tid] + base_v
                if tid == 0:
                    if SCAN_HAS_ODD:
                        sent_base_v = scan_b[E - 1]
                    else:
                        sent_base_v = scan_a[E - 1]
                    for w in T.unroll(NUM_WARPS):
                        W_sh[w, E] = W_sh[w, E] + sent_base_v
                T.sync_threads()

                # Pass 3: 16-warp parallel deterministic stable scatter.
                any_live_v = 0
                for u in T.unroll(BPL):
                    b = u * 32 + lane
                    if b < NB:
                        w_cur_loc[u] = W_sh[warp_id, b]
                        any_live_v = any_live_v + w_cnt_loc[u]

                if any_live_v > 0:
                    for j in T.serial(w_len):
                        p_idx = w_start + j
                        kv = K_sh[p_idx]
                        for u in T.unroll(BPL):
                            b = u * 32 + lane
                            if b < NB:
                                if kv == b:
                                    pos_v = w_cur_loc[u]
                                    Order[pos_v] = p_idx
                                    Positions[p_idx] = pos_v
                                    w_cur_loc[u] = pos_v + 1

        return moe_route_sort_single_cta_warp_parallel

    NB, THREADS, BPT, PAD_NB, SCAN_STEPS = route_sort_layout(E)
    LOAD_STEPS = BP // THREADS
    SCAN_PAIRS = SCAN_STEPS // 2
    SCAN_HAS_ODD = (SCAN_STEPS % 2) == 1
    SCAN_ELEMS = PAD_NB // THREADS

    @T.prim_func
    def moe_route_sort_single_cta(
        SortKeys: T.Tensor((P,), "int32"),
        Order: T.Tensor((P,), "int32"),
        Positions: T.Tensor((P,), "int32"),
        GroupSizes: T.Tensor((E,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as _bx:
            tid = T.get_thread_binding(0)
            K_sh = T.alloc_shared((BP,), "int32")
            scan_a = T.alloc_shared((PAD_NB,), "int32")
            scan_b = T.alloc_shared((PAD_NB,), "int32")

            if BPT == 1:
                cnt_v = T.alloc_var("int32")
                cur_v = T.alloc_var("int32")
                cnt_v = 0
                cur_v = 0
            else:
                cnt_loc = T.alloc_local((BPT,), "int32")
                cur_loc = T.alloc_local((BPT,), "int32")
                for u in T.unroll(BPT):
                    cnt_loc[u] = 0
                    cur_loc[u] = 0

            num_blocks = T.ceildiv(P, BP)
            raw_k_v = T.alloc_var("int32")
            clamped_k_v = T.alloc_var("int32")
            kv = T.alloc_var("int32")
            pos_v = T.alloc_var("int32")
            reload_v = T.alloc_var("int32")

            # ------------------------------------------------------------------
            # Pass 1: Count occurrences per bucket via 100% SMEM broadcast reads
            # ------------------------------------------------------------------
            for blk in T.serial(num_blocks):
                blk_start = blk * BP
                blk_cnt = T.min(BP, P - blk_start)
                for s in T.serial(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        raw_k_v = SortKeys[blk_start + idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                T.sync_threads()

                if BPT == 1:
                    if tid < NB:
                        for j in T.serial(blk_cnt):
                            if K_sh[j] == tid:
                                cnt_v = cnt_v + 1
                else:
                    for j in T.serial(blk_cnt):
                        kv = K_sh[j]
                        for u in T.unroll(BPT):
                            b = u * THREADS + tid
                            if b < NB:
                                if kv == b:
                                    cnt_loc[u] = cnt_loc[u] + 1
                T.sync_threads()

            # ------------------------------------------------------------------
            # Pass 2: Emit GroupSizes and compute exclusive offsets in SMEM
            # ------------------------------------------------------------------
            if BPT == 1:
                if tid < NB:
                    scan_a[tid] = cnt_v
                    if tid < E:
                        GroupSizes[tid] = cnt_v
                else:
                    scan_a[tid] = 0
            else:
                for s in T.unroll(SCAN_ELEMS):
                    scan_a[s * THREADS + tid] = 0
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        scan_a[b] = cnt_loc[u]
                        if b < E:
                            GroupSizes[b] = cnt_loc[u]
            T.sync_threads()

            for sp in T.unroll(SCAN_PAIRS):
                stride0 = 1 << (2 * sp)
                if SCAN_ELEMS == 1:
                    scan_b[tid] = T.if_then_else(
                        tid >= stride0,
                        scan_a[tid] + scan_a[T.max(tid - stride0, 0)],
                        scan_a[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_b[idx] = T.if_then_else(
                            idx >= stride0,
                            scan_a[idx] + scan_a[T.max(idx - stride0, 0)],
                            scan_a[idx],
                        )
                T.sync_threads()

                stride1 = 1 << (2 * sp + 1)
                if SCAN_ELEMS == 1:
                    scan_a[tid] = T.if_then_else(
                        tid >= stride1,
                        scan_b[tid] + scan_b[T.max(tid - stride1, 0)],
                        scan_b[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_a[idx] = T.if_then_else(
                            idx >= stride1,
                            scan_b[idx] + scan_b[T.max(idx - stride1, 0)],
                            scan_b[idx],
                        )
                T.sync_threads()

            if SCAN_HAS_ODD:
                stride_last = 1 << (SCAN_STEPS - 1)
                if SCAN_ELEMS == 1:
                    scan_b[tid] = T.if_then_else(
                        tid >= stride_last,
                        scan_a[tid] + scan_a[T.max(tid - stride_last, 0)],
                        scan_a[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_b[idx] = T.if_then_else(
                            idx >= stride_last,
                            scan_a[idx] + scan_a[T.max(idx - stride_last, 0)],
                            scan_a[idx],
                        )
                T.sync_threads()

            if BPT == 1:
                if tid < NB:
                    if SCAN_HAS_ODD:
                        cur_v = scan_b[tid] - cnt_v
                    else:
                        cur_v = scan_a[tid] - cnt_v
            else:
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        if SCAN_HAS_ODD:
                            cur_loc[u] = scan_b[b] - cnt_loc[u]
                        else:
                            cur_loc[u] = scan_a[b] - cnt_loc[u]

            # ------------------------------------------------------------------
            # Pass 3: Scatter Order & Positions in ascending p order (reuse K_sh
            # when num_blocks == 1 to avoid a second global read of SortKeys)
            # ------------------------------------------------------------------
            reload_v = T.if_then_else(num_blocks > 1, 1, 0)
            for blk in T.serial(num_blocks):
                blk_start = blk * BP
                blk_cnt = T.min(BP, P - blk_start)
                for _rl in T.serial(reload_v):
                    for s in T.serial(LOAD_STEPS):
                        idx = s * THREADS + tid
                        if idx < blk_cnt:
                            raw_k_v = SortKeys[blk_start + idx]
                            clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                            K_sh[idx] = clamped_k_v
                T.sync_threads()

                if BPT == 1:
                    if tid < NB:
                        if cnt_v > 0:
                            for j in T.serial(blk_cnt):
                                if K_sh[j] == tid:
                                    p_idx = blk_start + j
                                    pos_v = cur_v
                                    Order[pos_v] = p_idx
                                    Positions[p_idx] = pos_v
                                    cur_v = pos_v + 1
                else:
                    for j in T.serial(blk_cnt):
                        kv = K_sh[j]
                        p_idx = blk_start + j
                        for u in T.unroll(BPT):
                            b = u * THREADS + tid
                            if b < NB:
                                if kv == b:
                                    pos_v = cur_loc[u]
                                    Order[pos_v] = p_idx
                                    Positions[p_idx] = pos_v
                                    cur_loc[u] = pos_v + 1
                T.sync_threads()

    return moe_route_sort_single_cta


def make_moe_route_sort_block_hist_prim_func(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA per-slice histogram ``@T.prim_func`` for ``pairs > 4096``.

    Grid: ``(num_ctas,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``SortKeys [P]`` (``int32``).
        Output (1): ``BlockCounts [NUM_CTAS, NB]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB, THREADS, BPT, _PAD_NB, _SCAN_STEPS = route_sort_layout(E)
    BP = int(BLOCK_P)
    LOAD_STEPS = BP // THREADS

    P = tilelang_dynamic("P", "int32")

    @T.prim_func
    def moe_route_sort_block_hist(
        SortKeys: T.Tensor((P,), "int32"),
        BlockCounts: T.Tensor((NUM_CTAS, NB), "int32"),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            K_sh = T.alloc_shared((BP,), "int32")

            if BPT == 1:
                cnt_v = T.alloc_var("int32")
                cnt_v = 0
            else:
                cnt_loc = T.alloc_local((BPT,), "int32")
                for u in T.unroll(BPT):
                    cnt_loc[u] = 0

            chunk = T.ceildiv(P, NUM_CTAS)
            slice_start = T.min(bx * chunk, P)
            slice_end = T.min(slice_start + chunk, P)
            slice_len = slice_end - slice_start
            num_blocks = T.ceildiv(slice_len, BP)

            raw_k_v = T.alloc_var("int32")
            clamped_k_v = T.alloc_var("int32")
            kv = T.alloc_var("int32")

            for blk in T.serial(num_blocks):
                blk_start = slice_start + blk * BP
                blk_cnt = T.min(BP, slice_end - blk_start)
                for s in T.serial(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        raw_k_v = SortKeys[blk_start + idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                T.sync_threads()

                if BPT == 1:
                    if tid < NB:
                        for j in T.serial(blk_cnt):
                            if K_sh[j] == tid:
                                cnt_v = cnt_v + 1
                else:
                    for j in T.serial(blk_cnt):
                        kv = K_sh[j]
                        for u in T.unroll(BPT):
                            b = u * THREADS + tid
                            if b < NB:
                                if kv == b:
                                    cnt_loc[u] = cnt_loc[u] + 1
                T.sync_threads()

            if BPT == 1:
                if tid < NB:
                    BlockCounts[bx, tid] = cnt_v
            else:
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        BlockCounts[bx, b] = cnt_loc[u]

    return moe_route_sort_block_hist


def make_moe_route_sort_block_scan_prim_func(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA prefix-scan ``@T.prim_func`` producing ``BlockOffsets`` and ``GroupSizes``.

    Grid: ``(1,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``BlockCounts [NUM_CTAS, NB]`` (``int32``).
        Outputs (1..2): ``BlockOffsets [NUM_CTAS, NB]`` (``int32``), ``GroupSizes [E]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB, THREADS, BPT, PAD_NB, SCAN_STEPS = route_sort_layout(E)
    SCAN_PAIRS = SCAN_STEPS // 2
    SCAN_HAS_ODD = (SCAN_STEPS % 2) == 1
    SCAN_ELEMS = PAD_NB // THREADS

    @T.prim_func
    def moe_route_sort_block_scan(
        BlockCounts: T.Tensor((NUM_CTAS, NB), "int32"),
        BlockOffsets: T.Tensor((NUM_CTAS, NB), "int32"),
        GroupSizes: T.Tensor((E,), "int32"),
    ):
        with T.Kernel(1, threads=THREADS) as _bx:
            tid = T.get_thread_binding(0)
            scan_a = T.alloc_shared((PAD_NB,), "int32")
            scan_b = T.alloc_shared((PAD_NB,), "int32")

            if BPT == 1:
                tot_v = T.alloc_var("int32")
                run_v = T.alloc_var("int32")
                tot_v = 0
                run_v = 0
                if tid < NB:
                    for c in T.serial(NUM_CTAS):
                        tot_v = tot_v + BlockCounts[c, tid]
                    scan_a[tid] = tot_v
                    if tid < E:
                        GroupSizes[tid] = tot_v
                else:
                    scan_a[tid] = 0
            else:
                tot_loc = T.alloc_local((BPT,), "int32")
                run_loc = T.alloc_local((BPT,), "int32")
                for u in T.unroll(BPT):
                    tot_loc[u] = 0
                    run_loc[u] = 0
                for c in T.serial(NUM_CTAS):
                    for u in T.unroll(BPT):
                        b = u * THREADS + tid
                        if b < NB:
                            tot_loc[u] = tot_loc[u] + BlockCounts[c, b]
                for s in T.unroll(SCAN_ELEMS):
                    scan_a[s * THREADS + tid] = 0
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        scan_a[b] = tot_loc[u]
                        if b < E:
                            GroupSizes[b] = tot_loc[u]
            T.sync_threads()

            for sp in T.unroll(SCAN_PAIRS):
                stride0 = 1 << (2 * sp)
                if SCAN_ELEMS == 1:
                    scan_b[tid] = T.if_then_else(
                        tid >= stride0,
                        scan_a[tid] + scan_a[T.max(tid - stride0, 0)],
                        scan_a[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_b[idx] = T.if_then_else(
                            idx >= stride0,
                            scan_a[idx] + scan_a[T.max(idx - stride0, 0)],
                            scan_a[idx],
                        )
                T.sync_threads()

                stride1 = 1 << (2 * sp + 1)
                if SCAN_ELEMS == 1:
                    scan_a[tid] = T.if_then_else(
                        tid >= stride1,
                        scan_b[tid] + scan_b[T.max(tid - stride1, 0)],
                        scan_b[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_a[idx] = T.if_then_else(
                            idx >= stride1,
                            scan_b[idx] + scan_b[T.max(idx - stride1, 0)],
                            scan_b[idx],
                        )
                T.sync_threads()

            if SCAN_HAS_ODD:
                stride_last = 1 << (SCAN_STEPS - 1)
                if SCAN_ELEMS == 1:
                    scan_b[tid] = T.if_then_else(
                        tid >= stride_last,
                        scan_a[tid] + scan_a[T.max(tid - stride_last, 0)],
                        scan_a[tid],
                    )
                else:
                    for s in T.unroll(SCAN_ELEMS):
                        idx = s * THREADS + tid
                        scan_b[idx] = T.if_then_else(
                            idx >= stride_last,
                            scan_a[idx] + scan_a[T.max(idx - stride_last, 0)],
                            scan_a[idx],
                        )
                T.sync_threads()

            if BPT == 1:
                if tid < NB:
                    if SCAN_HAS_ODD:
                        run_v = scan_b[tid] - tot_v
                    else:
                        run_v = scan_a[tid] - tot_v
                    for c in T.serial(NUM_CTAS):
                        BlockOffsets[c, tid] = run_v
                        run_v = run_v + BlockCounts[c, tid]
            else:
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        if SCAN_HAS_ODD:
                            run_loc[u] = scan_b[b] - tot_loc[u]
                        else:
                            run_loc[u] = scan_a[b] - tot_loc[u]
                for c in T.serial(NUM_CTAS):
                    for u in T.unroll(BPT):
                        b = u * THREADS + tid
                        if b < NB:
                            BlockOffsets[c, b] = run_loc[u]
                            run_loc[u] = run_loc[u] + BlockCounts[c, b]

    return moe_route_sort_block_scan


def make_moe_route_sort_block_scatter_prim_func(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA deterministic zero-atomic scatter ``@T.prim_func`` for ``pairs > 4096``.

    Grid: ``(num_ctas,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``SortKeys [P]`` (``int32``), ``BlockOffsets [NUM_CTAS, NB]`` (``int32``).
        Outputs (2..3): ``Order [P]`` (``int32``), ``Positions [P]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB, THREADS, BPT, _PAD_NB, _SCAN_STEPS = route_sort_layout(E)
    BP = int(BLOCK_P)
    LOAD_STEPS = BP // THREADS

    P = tilelang_dynamic("P", "int32")

    @T.prim_func
    def moe_route_sort_block_scatter(
        SortKeys: T.Tensor((P,), "int32"),
        BlockOffsets: T.Tensor((NUM_CTAS, NB), "int32"),
        Order: T.Tensor((P,), "int32"),
        Positions: T.Tensor((P,), "int32"),
    ):
        with T.Kernel(NUM_CTAS, threads=THREADS) as bx:
            tid = T.get_thread_binding(0)
            K_sh = T.alloc_shared((BP,), "int32")

            if BPT == 1:
                cur_v = T.alloc_var("int32")
                cur_v = 0
                if tid < NB:
                    cur_v = BlockOffsets[bx, tid]
            else:
                cur_loc = T.alloc_local((BPT,), "int32")
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        cur_loc[u] = BlockOffsets[bx, b]
                    else:
                        cur_loc[u] = 0

            chunk = T.ceildiv(P, NUM_CTAS)
            slice_start = T.min(bx * chunk, P)
            slice_end = T.min(slice_start + chunk, P)
            slice_len = slice_end - slice_start
            num_blocks = T.ceildiv(slice_len, BP)

            raw_k_v = T.alloc_var("int32")
            clamped_k_v = T.alloc_var("int32")
            kv = T.alloc_var("int32")
            pos_v = T.alloc_var("int32")

            for blk in T.serial(num_blocks):
                blk_start = slice_start + blk * BP
                blk_cnt = T.min(BP, slice_end - blk_start)
                for s in T.serial(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        raw_k_v = SortKeys[blk_start + idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                T.sync_threads()

                if BPT == 1:
                    if tid < NB:
                        for j in T.serial(blk_cnt):
                            if K_sh[j] == tid:
                                p_idx = blk_start + j
                                pos_v = cur_v
                                Order[pos_v] = p_idx
                                Positions[p_idx] = pos_v
                                cur_v = pos_v + 1
                else:
                    for j in T.serial(blk_cnt):
                        kv = K_sh[j]
                        p_idx = blk_start + j
                        for u in T.unroll(BPT):
                            b = u * THREADS + tid
                            if b < NB:
                                if kv == b:
                                    pos_v = cur_loc[u]
                                    Order[pos_v] = p_idx
                                    Positions[p_idx] = pos_v
                                    cur_loc[u] = pos_v + 1
                T.sync_threads()

    return moe_route_sort_block_scatter


__all__ = (
    "BLOCK_P",
    "DEFAULT_NUM_CTAS",
    "MAX_EXPERTS",
    "SINGLE_CTA_MAX_PAIRS",
    "make_moe_route_sort_block_hist_prim_func",
    "make_moe_route_sort_block_scan_prim_func",
    "make_moe_route_sort_block_scatter_prim_func",
    "make_moe_route_sort_single_cta_prim_func",
    "route_sort_layout",
)
