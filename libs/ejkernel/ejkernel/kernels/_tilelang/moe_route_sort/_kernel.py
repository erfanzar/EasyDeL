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

1. **Single-CTA Warp-Private Counting Sort**
   (:func:`make_moe_route_sort_single_cta_prim_func`, used for
   ``pairs <= 2048``, e.g. all decode and small-prefill steps):
   - For ``E <= 512``, uses 16 warps (512 threads) with warp-private SMEM
     histogram rows ``W_sh[16, NB_STRIDE]`` (``<= 44.25 KiB`` total SMEM):
     each warp's ``lane == 0`` performs ``O(1)``-per-key counting and scatter
     over its disjoint ``ceildiv(P, 16)`` slice with zero atomics and zero
     bucket-compare loops, overwriting ``K_sh[p] = pos`` in-place for a
     100% coalesced 512-thread ``Positions`` store.
   - For ``513 <= E <= 1024``, uses the general SMEM-broadcast path.

2. **Multi-CTA Warp-Private Parallel Counting Sort** (used for ``pairs > 2048``,
   e.g. large prefill and 32K-131K-token training where ``P = 262K..786K``):
   - :func:`make_moe_route_sort_block_hist_prim_func`: ``NUM_CTAS = 296``
     (exact ``2 x 148`` Blackwell B300 SMs) CTAs each load contiguous
     ``BLOCK_P = 2048`` key chunks via coalesced reads into ``K_sh`` and
     accumulate warp-private SMEM histograms ``W_sh[NUM_WARPS, NB_STRIDE]``
     in ``O(1)`` work per key (16 warps for ``E <= 512``, 8 warps for
     ``513 <= E <= 1024``; ``<= 40.25 KiB`` total SMEM, zero atomics), then
     reduce across warps to ``BlockCounts[bx, b]``.
   - :func:`make_moe_route_sort_block_scan_prim_func`: 1 CTA reduces
     ``BlockCounts`` across CTAs with 4x unrolled MLP into ``GroupSizes[0..E-1]``,
     computes global exclusive bucket bases via Hillis-Steele SMEM prefix sum
     (``THREADS = 128/256/512`` with ``BPT = 1`` for ``E <= 512``), and writes
     per-CTA starting cursors ``BlockOffsets[bx, b]``.
   - :func:`make_moe_route_sort_block_scatter_prim_func`: ``NUM_CTAS = 296``
     CTAs process each ``BLOCK_P = 2048`` chunk with an ``O(1)``-per-key
     warp-private sub-histogram, an in-place cross-warp exclusive scan
     advancing the CTA's running cursor registers, ``O(1)``-per-key
     16-warp/8-warp parallel scatter writing ``Order[pos] = p`` and in-place
     ``K_sh[loc] = pos``, and a 100% coalesced ``Positions`` store — zero
     atomics, zero data races, and bit-exact ascending-``p`` stability.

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
DEFAULT_NUM_CTAS = 296
LARGE_NUM_CTAS = 592
LARGE_CTAS_MIN_PAIRS = 131072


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


def _warp_private_layout(num_experts: int) -> tuple[int, int, int, int, int, int]:
    """Return ``(nb, num_workers, workers_per_warp, threads, bpt, nb_stride)`` fitting <= 45 KiB SMEM.

    Uses sub-warp private SMEM histogram/scatter workers to scale parallel random
    ``Order[pos]`` scatter concurrency while staying 100% zero-atomic and stable:
    - ``E <= 64`` (EP8 local ``E=32/64``): **64 workers** (4/warp x 16 warps, 512 threads),
      ``W_sh <= 17.0 KiB`` + ``K_sh 8 KiB`` = ``25.0 KiB`` (4x parallelism vs 16 warps).
    - ``65 <= E <= 256`` (Nemotron ``E=128``, Qwen3.5/Kimi-K3 ``E=256``): **32 workers**
      (2/warp x 16 warps, 512 threads), ``W_sh <= 32.5 KiB`` + ``K_sh 8 KiB`` = ``40.5 KiB`` (2x).
    - ``257 <= E <= 512`` (Qwen4 ``E=512``): **16 workers** (1/warp x 16 warps, 512 threads),
      ``40.25 KiB``.
    - ``513 <= E <= 1024``: **8 workers** (1/warp x 8 warps, 256 threads), ``40.13 KiB``.
    ``nb_stride`` is 16-byte aligned and avoids multiples of 32 (zero SMEM bank conflicts).
    """
    e = int(num_experts)
    if e < 1 or e > MAX_EXPERTS:
        raise ValueError(f"num_experts must be in [1, {MAX_EXPERTS}], got {e}.")
    nb = e + 1
    if e <= 64:
        num_workers = 64
        workers_per_warp = 4
        threads = 512
    elif e <= 256:
        num_workers = 32
        workers_per_warp = 2
        threads = 512
    elif e <= 512:
        num_workers = 16
        workers_per_warp = 1
        threads = 512
    else:
        num_workers = 8
        workers_per_warp = 1
        threads = 256
    bpt = (nb + threads - 1) // threads
    nb_stride = ((nb + 3) // 4) * 4
    if nb_stride % 32 == 0:
        nb_stride += 4
    return nb, num_workers, workers_per_warp, threads, bpt, nb_stride


def make_moe_route_sort_single_cta_prim_func(*, num_experts: int):
    """Build single-CTA deterministic stable counting sort ``@T.prim_func``.

    For ``num_experts <= 512``, uses a **16-warp (512-thread) ``O(1)``-per-key
    warp-private counting sort** over ``P <= 2048``: each warp's ``lane == 0``
    histograms and scatters only ``ceildiv(P, 16)`` keys directly into its
    private SMEM row ``W_sh[warp_id, kv]`` (zero atomics, zero inner bucket
    loops), overwrites ``K_sh[p] = pos`` in-place, and emits ``Positions`` via
    a 100% coalesced 512-thread store (``<= 44.25 KiB`` SMEM). For
    ``513 <= num_experts <= 1024``, uses the general SMEM-broadcast path.

    Grid: ``(1,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``SortKeys [P]`` (``int32``).
        Outputs (1..3): ``Order [P]`` (``int32``), ``Positions [P]`` (``int32``),
        ``GroupSizes [E]`` (``int32``).
    """
    E = int(num_experts)
    BP = int(BLOCK_P)
    P = tilelang_dynamic("P", "int32")

    if E <= 512:
        _NB, NUM_WORKERS, WORKERS_PER_WARP, THREADS, _BPT, NB_STRIDE = _warp_private_layout(E)
        WORKER_STEP = 32 // WORKERS_PER_WARP
        WORKER_QUADS = NUM_WORKERS // 4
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
                worker_id = warp_id * WORKERS_PER_WARP + lane // WORKER_STEP
                is_worker = (lane % WORKER_STEP) == 0

                K_sh = T.alloc_shared((BP,), "int32")
                W_sh = T.alloc_shared((NUM_WORKERS, NB_STRIDE), "int32")
                scan_a = T.alloc_shared((PAD_E,), "int32")
                scan_b = T.alloc_shared((PAD_E,), "int32")

                raw_k_v = T.alloc_var("int32")
                clamped_k_v = T.alloc_var("int32")
                kv = T.alloc_var("int32")
                wc_v = T.alloc_var("int32")
                tot_v = T.alloc_var("int32")
                base_v = T.alloc_var("int32")
                sent_tot_v = T.alloc_var("int32")
                sent_base_v = T.alloc_var("int32")
                pos_v = T.alloc_var("int32")

                # Coalesced single-pass load of SortKeys[0..P-1] into K_sh + zero W_sh.
                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < P:
                        raw_k_v = SortKeys[idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                if tid < E:
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        W_sh[w0, tid] = 0
                        W_sh[w0 + 1, tid] = 0
                        W_sh[w0 + 2, tid] = 0
                        W_sh[w0 + 3, tid] = 0
                if tid == 0:
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        W_sh[w0, E] = 0
                        W_sh[w0 + 1, E] = 0
                        W_sh[w0 + 2, E] = 0
                        W_sh[w0 + 3, E] = 0
                T.sync_threads()

                # Pass 1: Sub-warp O(1)-per-key private histogram (zero atomics).
                w_chunk = T.ceildiv(P, NUM_WORKERS)
                w_start = T.min(worker_id * w_chunk, P)
                w_end = T.min(w_start + w_chunk, P)
                w_len = w_end - w_start

                if is_worker:
                    for j in T.serial(w_len):
                        kv = K_sh[w_start + j]
                        W_sh[worker_id, kv] = W_sh[worker_id, kv] + 1
                T.sync_threads()

                # Pass 2: In-place cross-worker exclusive scan + Hillis-Steele bucket scan over 0..E-1.
                tot_v = 0
                if tid < E:
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        for sub in T.unroll(4):
                            wc_v = W_sh[w0 + sub, tid]
                            W_sh[w0 + sub, tid] = tot_v
                            tot_v = tot_v + wc_v
                    scan_a[tid] = tot_v
                    GroupSizes[tid] = tot_v
                elif tid < PAD_E:
                    scan_a[tid] = 0
                if tid == 0:
                    sent_tot_v = 0
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        for sub in T.unroll(4):
                            wc_v = W_sh[w0 + sub, E]
                            W_sh[w0 + sub, E] = sent_tot_v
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
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        W_sh[w0, tid] = W_sh[w0, tid] + base_v
                        W_sh[w0 + 1, tid] = W_sh[w0 + 1, tid] + base_v
                        W_sh[w0 + 2, tid] = W_sh[w0 + 2, tid] + base_v
                        W_sh[w0 + 3, tid] = W_sh[w0 + 3, tid] + base_v
                if tid == 0:
                    if SCAN_HAS_ODD:
                        sent_base_v = scan_b[E - 1]
                    else:
                        sent_base_v = scan_a[E - 1]
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        W_sh[w0, E] = W_sh[w0, E] + sent_base_v
                        W_sh[w0 + 1, E] = W_sh[w0 + 1, E] + sent_base_v
                        W_sh[w0 + 2, E] = W_sh[w0 + 2, E] + sent_base_v
                        W_sh[w0 + 3, E] = W_sh[w0 + 3, E] + sent_base_v
                T.sync_threads()

                # Pass 3: Sub-warp O(1)-per-key scatter + in-place K_sh overwrite -> coalesced Positions.
                if is_worker:
                    for j in T.serial(w_len):
                        p_idx = w_start + j
                        kv = K_sh[p_idx]
                        pos_v = W_sh[worker_id, kv]
                        W_sh[worker_id, kv] = pos_v + 1
                        K_sh[p_idx] = pos_v
                        Order[pos_v] = p_idx
                T.sync_threads()

                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < P:
                        Positions[idx] = K_sh[idx]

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
    """Build multi-CTA ``O(1)``-per-key sub-warp-private histogram ``@T.prim_func``.

    Uses 64 workers (``E <= 64``), 32 workers (``65 <= E <= 256``), 16 workers
    (``257 <= E <= 512``), or 8 workers (``513 <= E <= 1024``) so each CTA stays
    under 41 KiB SMEM while scaling parallel histogram throughput up to 4x with
    zero atomics.

    Grid: ``(num_ctas,)``, ``threads in {256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``SortKeys [P]`` (``int32``).
        Output (1): ``BlockCounts [NUM_CTAS, NB]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB, NUM_WORKERS, WORKERS_PER_WARP, THREADS, BPT, NB_STRIDE = _warp_private_layout(E)
    WORKER_STEP = 32 // WORKERS_PER_WARP
    WORKER_QUADS = NUM_WORKERS // 4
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
            warp_id = tid // 32
            lane = tid - warp_id * 32
            worker_id = warp_id * WORKERS_PER_WARP + lane // WORKER_STEP
            is_worker = (lane % WORKER_STEP) == 0

            K_sh = T.alloc_shared((BP,), "int32")
            W_sh = T.alloc_shared((NUM_WORKERS, NB_STRIDE), "int32")

            # Zero sub-warp-private histograms once per CTA (accumulates across all chunks).
            for u in T.unroll(BPT):
                b = u * THREADS + tid
                if b < NB:
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        W_sh[w0, b] = 0
                        W_sh[w0 + 1, b] = 0
                        W_sh[w0 + 2, b] = 0
                        W_sh[w0 + 3, b] = 0
            T.sync_threads()

            chunk = T.ceildiv(P, NUM_CTAS)
            slice_start = T.min(bx * chunk, P)
            slice_end = T.min(slice_start + chunk, P)
            slice_len = slice_end - slice_start
            num_blocks = T.ceildiv(slice_len, BP)

            raw_k_v = T.alloc_var("int32")
            clamped_k_v = T.alloc_var("int32")
            kv = T.alloc_var("int32")
            tot_v = T.alloc_var("int32")

            for blk in T.serial(num_blocks):
                blk_start = slice_start + blk * BP
                blk_cnt = T.min(BP, slice_end - blk_start)
                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        raw_k_v = SortKeys[blk_start + idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                T.sync_threads()

                if is_worker:
                    w_chunk = T.ceildiv(blk_cnt, NUM_WORKERS)
                    w_start = T.min(worker_id * w_chunk, blk_cnt)
                    w_end = T.min(w_start + w_chunk, blk_cnt)
                    w_len = w_end - w_start
                    for j in T.serial(w_len):
                        kv = K_sh[w_start + j]
                        W_sh[worker_id, kv] = W_sh[worker_id, kv] + 1
                T.sync_threads()

            # Reduce across workers and write coalesced BlockCounts[bx, b].
            for u in T.unroll(BPT):
                b = u * THREADS + tid
                if b < NB:
                    tot_v = 0
                    for wq in T.serial(WORKER_QUADS):
                        w0 = wq * 4
                        tot_v = tot_v + (W_sh[w0, b] + W_sh[w0 + 1, b]) + (W_sh[w0 + 2, b] + W_sh[w0 + 3, b])
                    BlockCounts[bx, b] = tot_v

    return moe_route_sort_block_hist


def make_moe_route_sort_block_scan_prim_func(*, num_experts: int, num_ctas: int = DEFAULT_NUM_CTAS):
    """Build multi-CTA prefix-scan ``@T.prim_func`` producing ``BlockOffsets`` and ``GroupSizes``.

    For ``E <= 512``, maps valid experts ``0..E-1`` 1-to-1 to threads
    (``THREADS = 128/256/512``, ``BPT = 1``, 4x unrolled CTA reduction/write)
    and derives the trailing sentinel bucket ``E`` base directly from
    ``scan[E - 1]``. For ``513 <= E <= 1024``, uses the multi-bucket-per-thread
    Hillis-Steele path.

    Grid: ``(1,)``, ``threads in {128, 256, 512}``.

    Buffer contract (``out_idx=None``):
        Input (0): ``BlockCounts [NUM_CTAS, NB]`` (``int32``).
        Outputs (1..2): ``BlockOffsets [NUM_CTAS, NB]`` (``int32``), ``GroupSizes [E]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB = E + 1

    if E <= 512:
        if E <= 128:
            THREADS = 128
            PAD_E = 128
            SCAN_STEPS = 7
        elif E <= 256:
            THREADS = 256
            PAD_E = 256
            SCAN_STEPS = 8
        else:
            THREADS = 512
            PAD_E = 512
            SCAN_STEPS = 9
        SCAN_PAIRS = SCAN_STEPS // 2
        SCAN_HAS_ODD = (SCAN_STEPS % 2) == 1
        QUADS = NUM_CTAS // 4
        REM = NUM_CTAS % 4

        @T.prim_func
        def moe_route_sort_block_scan_fast(
            BlockCounts: T.Tensor((NUM_CTAS, NB), "int32"),
            BlockOffsets: T.Tensor((NUM_CTAS, NB), "int32"),
            GroupSizes: T.Tensor((E,), "int32"),
        ):
            with T.Kernel(1, threads=THREADS) as _bx:
                tid = T.get_thread_binding(0)
                scan_a = T.alloc_shared((PAD_E,), "int32")
                scan_b = T.alloc_shared((PAD_E,), "int32")

                tot_v = T.alloc_var("int32")
                run_v = T.alloc_var("int32")
                v0 = T.alloc_var("int32")
                v1 = T.alloc_var("int32")
                v2 = T.alloc_var("int32")
                v3 = T.alloc_var("int32")

                tot_v = 0
                if tid < E:
                    for q in T.serial(QUADS):
                        c0 = q * 4
                        v0 = BlockCounts[c0, tid]
                        v1 = BlockCounts[c0 + 1, tid]
                        v2 = BlockCounts[c0 + 2, tid]
                        v3 = BlockCounts[c0 + 3, tid]
                        tot_v = tot_v + (v0 + v1) + (v2 + v3)
                    if REM > 0:
                        for r in T.unroll(REM):
                            tot_v = tot_v + BlockCounts[QUADS * 4 + r, tid]
                    scan_a[tid] = tot_v
                    GroupSizes[tid] = tot_v
                else:
                    scan_a[tid] = 0
                T.sync_threads()

                for sp in T.unroll(SCAN_PAIRS):
                    stride0 = 1 << (2 * sp)
                    scan_b[tid] = T.if_then_else(
                        tid >= stride0,
                        scan_a[tid] + scan_a[T.max(tid - stride0, 0)],
                        scan_a[tid],
                    )
                    T.sync_threads()

                    stride1 = 1 << (2 * sp + 1)
                    scan_a[tid] = T.if_then_else(
                        tid >= stride1,
                        scan_b[tid] + scan_b[T.max(tid - stride1, 0)],
                        scan_b[tid],
                    )
                    T.sync_threads()

                if SCAN_HAS_ODD:
                    stride_last = 1 << (SCAN_STEPS - 1)
                    scan_b[tid] = T.if_then_else(
                        tid >= stride_last,
                        scan_a[tid] + scan_a[T.max(tid - stride_last, 0)],
                        scan_a[tid],
                    )
                    T.sync_threads()

                if tid < E:
                    if SCAN_HAS_ODD:
                        run_v = scan_b[tid] - tot_v
                    else:
                        run_v = scan_a[tid] - tot_v
                    for q in T.serial(QUADS):
                        c0 = q * 4
                        v0 = BlockCounts[c0, tid]
                        v1 = BlockCounts[c0 + 1, tid]
                        v2 = BlockCounts[c0 + 2, tid]
                        v3 = BlockCounts[c0 + 3, tid]
                        BlockOffsets[c0, tid] = run_v
                        run_v = run_v + v0
                        BlockOffsets[c0 + 1, tid] = run_v
                        run_v = run_v + v1
                        BlockOffsets[c0 + 2, tid] = run_v
                        run_v = run_v + v2
                        BlockOffsets[c0 + 3, tid] = run_v
                        run_v = run_v + v3
                    if REM > 0:
                        for r in T.unroll(REM):
                            c_rem = QUADS * 4 + r
                            v0 = BlockCounts[c_rem, tid]
                            BlockOffsets[c_rem, tid] = run_v
                            run_v = run_v + v0

                # Sentinel bucket E starts immediately after all valid experts (scan[E - 1]).
                if tid == 0:
                    if SCAN_HAS_ODD:
                        run_v = scan_b[E - 1]
                    else:
                        run_v = scan_a[E - 1]
                    for q in T.serial(QUADS):
                        c0 = q * 4
                        v0 = BlockCounts[c0, E]
                        v1 = BlockCounts[c0 + 1, E]
                        v2 = BlockCounts[c0 + 2, E]
                        v3 = BlockCounts[c0 + 3, E]
                        BlockOffsets[c0, E] = run_v
                        run_v = run_v + v0
                        BlockOffsets[c0 + 1, E] = run_v
                        run_v = run_v + v1
                        BlockOffsets[c0 + 2, E] = run_v
                        run_v = run_v + v2
                        BlockOffsets[c0 + 3, E] = run_v
                        run_v = run_v + v3
                    if REM > 0:
                        for r in T.unroll(REM):
                            c_rem = QUADS * 4 + r
                            v0 = BlockCounts[c_rem, E]
                            BlockOffsets[c_rem, E] = run_v
                            run_v = run_v + v0

        return moe_route_sort_block_scan_fast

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
    """Build multi-CTA ``O(1)``-per-key sub-warp-private zero-atomic scatter ``@T.prim_func``.

    Processes each ``BLOCK_P = 2048`` chunk using 64/32/16/8 sub-warp private
    workers (``E <= 64 / 256 / 512 / 1024``):
      1. Coalesced load of ``SortKeys`` into ``K_sh`` + zero ``W_sh``.
      2. ``O(1)``-per-key sub-warp-private chunk sub-histogram in ``W_sh[worker_id, kv]``.
      3. In-place cross-worker exclusive prefix sum starting from ``cta_off_loc``
         (which advances ``cta_off_loc`` for the next chunk with zero extra SMEM).
      4. ``O(1)``-per-key parallel sub-warp scatter writing ``Order[pos] = p`` and
         overwriting ``K_sh[loc] = pos`` in-place (zero races: disjoint slices).
      5. 100% coalesced ``THREADS``-wide store of ``Positions[blk_start + idx]``.

    Grid: ``(num_ctas,)``, ``threads in {256, 512}``.

    Buffer contract (``out_idx=None``):
        Inputs (0..1): ``SortKeys [P]`` (``int32``), ``BlockOffsets [NUM_CTAS, NB]`` (``int32``).
        Outputs (2..3): ``Order [P]`` (``int32``), ``Positions [P]`` (``int32``).
    """
    E = int(num_experts)
    NUM_CTAS = int(num_ctas)
    NB, NUM_WORKERS, WORKERS_PER_WARP, THREADS, BPT, NB_STRIDE = _warp_private_layout(E)
    WORKER_STEP = 32 // WORKERS_PER_WARP
    WORKER_QUADS = NUM_WORKERS // 4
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
            warp_id = tid // 32
            lane = tid - warp_id * 32
            worker_id = warp_id * WORKERS_PER_WARP + lane // WORKER_STEP
            is_worker = (lane % WORKER_STEP) == 0

            K_sh = T.alloc_shared((BP,), "int32")
            W_sh = T.alloc_shared((NUM_WORKERS, NB_STRIDE), "int32")
            cta_off_loc = T.alloc_local((BPT,), "int32")

            for u in T.unroll(BPT):
                b = u * THREADS + tid
                if b < NB:
                    cta_off_loc[u] = BlockOffsets[bx, b]
                else:
                    cta_off_loc[u] = 0

            chunk = T.ceildiv(P, NUM_CTAS)
            slice_start = T.min(bx * chunk, P)
            slice_end = T.min(slice_start + chunk, P)
            slice_len = slice_end - slice_start
            num_blocks = T.ceildiv(slice_len, BP)

            raw_k_v = T.alloc_var("int32")
            clamped_k_v = T.alloc_var("int32")
            kv = T.alloc_var("int32")
            wc_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            pos_v = T.alloc_var("int32")

            for blk in T.serial(num_blocks):
                blk_start = slice_start + blk * BP
                blk_cnt = T.min(BP, slice_end - blk_start)

                # Step 1: Coalesced load into K_sh + zero W_sh.
                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        raw_k_v = SortKeys[blk_start + idx]
                        clamped_k_v = T.if_then_else((raw_k_v >= 0) & (raw_k_v < E), raw_k_v, E)
                        K_sh[idx] = clamped_k_v
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        for wq in T.serial(WORKER_QUADS):
                            w0 = wq * 4
                            W_sh[w0, b] = 0
                            W_sh[w0 + 1, b] = 0
                            W_sh[w0 + 2, b] = 0
                            W_sh[w0 + 3, b] = 0
                T.sync_threads()

                # Step 2: O(1)-per-key sub-warp-private chunk sub-histogram.
                w_chunk = T.ceildiv(blk_cnt, NUM_WORKERS)
                w_start = T.min(worker_id * w_chunk, blk_cnt)
                w_end = T.min(w_start + w_chunk, blk_cnt)
                w_len = w_end - w_start
                if is_worker:
                    for j in T.serial(w_len):
                        kv = K_sh[w_start + j]
                        W_sh[worker_id, kv] = W_sh[worker_id, kv] + 1
                T.sync_threads()

                # Step 3: Cross-worker exclusive scan from cta_off_loc (advances for next chunk).
                for u in T.unroll(BPT):
                    b = u * THREADS + tid
                    if b < NB:
                        run_v = cta_off_loc[u]
                        for wq in T.serial(WORKER_QUADS):
                            w0 = wq * 4
                            for sub in T.unroll(4):
                                wc_v = W_sh[w0 + sub, b]
                                W_sh[w0 + sub, b] = run_v
                                run_v = run_v + wc_v
                        cta_off_loc[u] = run_v
                T.sync_threads()

                # Step 4: O(1)-per-key parallel sub-warp scatter + in-place K_sh overwrite.
                if is_worker:
                    for j in T.serial(w_len):
                        idx_loc = w_start + j
                        kv = K_sh[idx_loc]
                        pos_v = W_sh[worker_id, kv]
                        W_sh[worker_id, kv] = pos_v + 1
                        K_sh[idx_loc] = pos_v
                        Order[pos_v] = blk_start + idx_loc
                T.sync_threads()

                # Step 5: 100% coalesced Positions store.
                for s in T.unroll(LOAD_STEPS):
                    idx = s * THREADS + tid
                    if idx < blk_cnt:
                        Positions[blk_start + idx] = K_sh[idx]
                T.sync_threads()

    return moe_route_sort_block_scatter


__all__ = (
    "BLOCK_P",
    "DEFAULT_NUM_CTAS",
    "LARGE_CTAS_MIN_PAIRS",
    "LARGE_NUM_CTAS",
    "MAX_EXPERTS",
    "SINGLE_CTA_MAX_PAIRS",
    "make_moe_route_sort_block_hist_prim_func",
    "make_moe_route_sort_block_scan_prim_func",
    "make_moe_route_sort_block_scatter_prim_func",
    "make_moe_route_sort_single_cta_prim_func",
    "route_sort_layout",
)
