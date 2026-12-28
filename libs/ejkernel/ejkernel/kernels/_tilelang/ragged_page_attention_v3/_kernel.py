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

"""TileLang prim_func factories for ragged paged attention v3 (RPA v3).

Architecture
------------
Separates cache updates from attention computation into clean, race-free
Blackwell SM100/SM103 TileLang kernels:

1. :func:`make_rpa_v3_kv_write_prim_func`:
   In-place aliased KV-cache scatter (``KVCache -> KVOut``) supporting both the
   interleaved packed layout ``[P, PS, KG, KP, DP]`` and the ``head_dim == 64``
   ``kv_pair_in_head_dim`` layout. Uses O(1) pure-decode fast path + O(log NS)
   binary search bounded by ``Distribution[2]`` with SMEM-staged write metadata
   and strictly guarded stores.
2. :func:`make_rpa_v3_grouped_gqa_prim_func`:
   Grouped-head Tensor-Core Split-K paged attention reading the zero-copy 4D
   view ``[P, PS, KG * KP, DP]`` with zero wasted padding heads (e.g.
   ``BH=16, BN=32, threads=64`` for ``q_heads_per_kv=16``, 4 CTAs/SM and 8
   warps/SM on B300) and ``(HKV * HEAD_GROUPS, SPLIT, TQ)`` grid order for DRAM
   row-buffer locality. When ``page_size % block_n == 0`` (including large
   ``>= 2e9``-element int64-indexed caches), interior full tiles execute in a
   branch-free ``T.Pipelined`` loop with 128-bit ``cp.async`` into swizzled
   SMEM, pre-scaled ``Q_shared``, zero global reads in the consumer stage,
   explicit ``T.sync_threads()`` before ``P @ V``, and a safe masked
   ``T.serial`` handler for boundary or short-split tiles. When
   ``page_size < block_n``, vectorizes gathers along contiguous ``D`` via
   ``T.Parallel(BN, D)`` (128-bit ``LDG.E.128``).
3. :func:`make_rpa_v3_splitk_combine_prim_func`:
   Fused base-2 log-sum-exp Split-K combine kernel with ``max_splits >= 128``,
   clamped ``n_splits = T.min(SPLIT, max_splits)`` (zero TVM buffer-bound
   warnings), fp32 register accumulation, uniform zero-weight split skipping,
   and optional ``v_scale``.
4. :func:`make_rpa_v3_prefill_prim_func`:
   Blocked ``BM = 64`` Tensor-Core prefill kernel with ``T.Pipelined`` 128-bit
   ``cp.async`` (``disable_tma=True``) when ``page_size % block_n == 0``,
   swizzled SMEM, causal and sliding-window block skipping, and vectorized
   ``T.Parallel(BN, D)`` gather fallback.
5. :func:`make_rpa_v3_fallback_prim_func`:
   Clean SMEM fallback for tiny / non-16-divisible ``head_dim`` shapes.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for ragged_page_attention_v3: {dtype}")
    return mapping[canonical]


def _next_pow2(x: int) -> int:
    """Return the smallest power of two >= ``max(1, x)``."""
    v = max(1, int(x))
    return 1 << (v - 1).bit_length()


def _elem_bytes(ts: str) -> int:
    """Return element byte width for a TileLang dtype string."""
    return 4 if ts == "float32" else 2


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    """Return whether a 2D SMEM tile is >= 1024B, 1024B-aligned, and swizzle-safe on SM100."""
    eb = _elem_bytes(ts)
    row_bytes = int(cols) * eb
    total_bytes = int(rows) * row_bytes
    return (
        int(rows) >= 16
        and int(cols) >= 16
        and (int(cols) % 16 == 0)
        and row_bytes >= 64
        and (row_bytes % 32 == 0)
        and total_bytes >= 1024
        and (total_bytes % 1024 == 0)
    )


def resolve_grouped_block_h(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    block_n: int,
    head_dim: int,
    kv_dtype,
) -> int:
    """Resolve ``BH`` for grouped-head Tensor-Core RPA v3 decode.

    Packs all query heads per KV head (up to 64) with zero wasted padding heads
    while guaranteeing ``Q_shared`` and ``P_shared`` are ``>= 1024`` bytes.
    """
    elem_bytes = int(jnp.dtype(kv_dtype).itemsize)
    q_heads_per_kv = int(num_q_heads) // int(num_kv_heads)
    bh = min(64, max(16, _next_pow2(q_heads_per_kv)))
    if bh * int(head_dim) * elem_bytes < 1024:
        min_bh_d = (1024 + int(head_dim) * elem_bytes - 1) // (int(head_dim) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_d))
    if bh * int(block_n) * elem_bytes < 1024:
        min_bh_n = (1024 + int(block_n) * elem_bytes - 1) // (int(block_n) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_n))
    return min(64, bh)


def make_rpa_v3_kv_write_prim_func(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    kv_dtype,
    threads: int = 128,
):
    """Build in-place aliased KV-cache scatter ``@T.prim_func`` for RPA v3.

    Grid: ``(WRITE_HEADS, TQ)`` where ``WRITE_HEADS = KG * KP`` when
    ``kv_pair_in_head_dim`` else ``HKV``.

    Signature: ``(KNew, VNew, KVCache, KVLens, BlockTables, QueryStartLoc,
    Distribution, KVOut)`` with ``input_output_aliases={2: 0}``.
    """
    kv_ts = _dtype_str(kv_dtype)
    _ = num_pages
    HKV, D = int(num_kv_heads), int(head_dim)
    PS, PPS, KG, KP, DP = (
        int(page_size),
        int(pages_per_seq),
        int(kv_groups),
        int(kv_packing),
        int(head_dim_padded),
    )
    TQ = tilelang_dynamic("TQ", "int32")
    P = tilelang_dynamic("P", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    WRITE_HEADS = (KG * KP) if kv_pair_in_head_dim else HKV
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else WRITE_HEADS
    grid_y = WRITE_HEADS if swap_grid else TQ
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    dp_iters = (DP + threads - 1) // threads

    @T.prim_func
    def rpa_v3_kv_write(
        KNew: T.Tensor((TQ, HKV, D), kv_ts),
        VNew: T.Tensor((TQ, HKV, D), kv_ts),
        KVCache: T.Tensor((P, PS, KG, KP, DP), kv_ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        KVOut: T.Tensor((P, PS, KG, KP, DP), kv_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qx = bx
                kh = by
            else:
                kh = bx
                qx = by
            tid = T.get_thread_binding(0)
            # [phys_page, dst_offset, write_valid]
            wr_sh = T.alloc_shared((3,), "int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            num_active = T.alloc_var("int32")
            tok_active = T.alloc_var("int32")
            seq_v = T.alloc_var("int32")
            q_start_v = T.alloc_var("int32")
            q_len_v = T.alloc_var("int32")
            kv_len_v = T.alloc_var("int32")
            dst_pos_v = T.alloc_var("int32")
            phys_page_v = T.alloc_var("int32")
            out_page_v = T.alloc_var("int32")
            out_off_v = T.alloc_var("int32")
            out_valid_v = T.alloc_var("int32")

            if tid == 0:
                num_active = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                active_start = T.Cast("int32", QueryStartLoc[0])
                active_end = T.Cast("int32", QueryStartLoc[num_active])
                tok_active = T.if_then_else((num_active > 0) & (qx >= active_start) & (qx < active_end), 1, 0)

                qx_safe = T.min(qx, NS - 1)
                fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                if (qx < num_active) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                    seq_v = qx
                else:
                    lo_v = 0
                    hi_v = num_active
                    for _step in T.serial(bsearch_steps):
                        lo_cur = lo_v
                        hi_cur = hi_v
                        mid = (lo_cur + hi_cur) // 2
                        val = T.Cast("int32", QueryStartLoc[T.min(mid, NS)])
                        go_right = (lo_cur < hi_cur) & (val <= qx)
                        go_left = (lo_cur < hi_cur) & (val > qx)
                        lo_v = T.if_then_else(go_right, mid + 1, lo_cur)
                        hi_v = T.if_then_else(go_left, mid, hi_cur)
                    seq_v = T.min(T.max(0, lo_v - 1), NS - 1)

                q_start_v = T.Cast("int32", QueryStartLoc[seq_v])
                q_len_v = T.Cast("int32", QueryStartLoc[seq_v + 1]) - q_start_v
                q_offset = qx - q_start_v
                kv_len_v = T.Cast("int32", KVLens[seq_v])
                dst_pos_v = kv_len_v - q_len_v + q_offset
                dst_page = dst_pos_v // PS

                out_page_v = 0
                out_off_v = 0
                out_valid_v = 0
                if (
                    (tok_active != 0)
                    & (seq_v < num_active)
                    & (q_offset >= 0)
                    & (q_offset < q_len_v)
                    & (dst_pos_v >= 0)
                    & (dst_pos_v < kv_len_v)
                    & (dst_page >= 0)
                    & (dst_page < PPS)
                ):
                    phys_page_v = T.Cast("int32", BlockTables[seq_v, dst_page])
                    if (phys_page_v >= 0) & (phys_page_v < P):
                        out_page_v = phys_page_v
                        out_off_v = dst_pos_v - dst_page * PS
                        out_valid_v = 1
                wr_sh[0] = out_page_v
                wr_sh[1] = out_off_v
                wr_sh[2] = out_valid_v
            T.sync_threads()

            wr_page = T.alloc_var("int32")
            wr_page = wr_sh[0]
            wr_off = T.alloc_var("int32")
            wr_off = wr_sh[1]
            wr_valid = T.alloc_var("int32")
            wr_valid = wr_sh[2]

            if kv_pair_in_head_dim:
                h_group = kh // KP
                h_lane = kh - h_group * KP
                for idx in T.serial(dp_iters):
                    d = idx * threads + tid
                    if (wr_valid != 0) & (d < DP):
                        p64 = T.Cast("int64", wr_page)
                        if kh < HKV:
                            kh_safe = T.min(kh, HKV - 1)
                            d_k = T.min(d, D - 1)
                            d_v = T.min(T.max(d - D, 0), D - 1)
                            val = T.if_then_else(
                                d < D,
                                KNew[qx, kh_safe, d_k],
                                T.if_then_else(d < 2 * D, VNew[qx, kh_safe, d_v], T.Cast(kv_ts, 0.0)),
                            )
                            KVOut[p64, wr_off, h_group, h_lane, d] = val
                        else:
                            KVOut[p64, wr_off, h_group, h_lane, d] = T.Cast(kv_ts, 0.0)
            else:
                k_comb = kh * 2
                v_comb = k_comb + 1
                k_group = k_comb // KP
                k_lane = k_comb - k_group * KP
                v_group = v_comb // KP
                v_lane = v_comb - v_group * KP
                for idx in T.serial(dp_iters):
                    d = idx * threads + tid
                    if (wr_valid != 0) & (d < DP):
                        p64 = T.Cast("int64", wr_page)
                        d_safe = T.min(d, D - 1)
                        KVOut[p64, wr_off, k_group, k_lane, d] = T.if_then_else(
                            d < D, KNew[qx, kh, d_safe], T.Cast(kv_ts, 0.0)
                        )
                        KVOut[p64, wr_off, v_group, v_lane, d] = T.if_then_else(
                            d < D, VNew[qx, kh, d_safe], T.Cast(kv_ts, 0.0)
                        )

    return rpa_v3_kv_write


def make_rpa_v3_grouped_gqa_prim_func(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_n: int,
    num_splits: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    block_h: int | None = None,
    num_stages: int = 3,
    threads: int = 128,
):
    """Build grouped-head Tensor-Core Split-K attention reading packed RPA v3 pages.

    Reads the zero-copy 4D view ``KVCache[P, PS, KG * KP, DP]`` once per KV head
    for up to ``BH`` query heads using ``T.gemm``:
    - ``is_splitk == False``: grid ``(HKV * HEAD_GROUPS, TQ)``.
    - ``is_splitk == True``: grid ``(HKV * HEAD_GROUPS, SPLIT, TQ)`` so peer KV
      heads share DRAM rows and sibling splits coalesce ``O_partial`` in L2
      (swapped when ``total_tokens > 65535``).

    When ``page_size % block_n == 0`` (including large ``>= 2e9``-element
    int64-indexed caches), interior full tiles execute in a branch-free
    ``T.Pipelined`` loop with 128-bit ``cp.async`` into swizzled SMEM, while
    boundary/short-split tiles run in a masked ``T.serial`` loop. When
    ``page_size < block_n``, gathers vectorize along ``D`` via
    ``T.Parallel(BN, D)``.
    """
    q_ts = _dtype_str(q_dtype)
    kv_ts = _dtype_str(kv_dtype)
    aux_ts = _dtype_str(aux_dtype)
    eb = _elem_bytes(kv_ts)
    accum = "float32"
    HQ, HKV, D = int(num_q_heads), int(num_kv_heads), int(head_dim)
    PS, PPS, KG, KP, DP, BN = (
        int(page_size),
        int(pages_per_seq),
        int(kv_groups),
        int(kv_packing),
        int(head_dim_padded),
        int(block_n),
    )
    KC = KG * KP
    is_splitk = max(1, int(num_splits)) > 1
    TQ = tilelang_dynamic("TQ", "int32")
    P = tilelang_dynamic("P", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32") if is_splitk else 1
    max_tokens = PPS * PS
    q_heads_per_kv = HQ // HKV
    BH = (
        resolve_grouped_block_h(
            num_q_heads=HQ,
            num_kv_heads=HKV,
            block_n=BN,
            head_dim=D,
            kv_dtype=kv_dtype,
        )
        if block_h is None
        else int(block_h)
    )
    HEAD_GROUPS = (q_heads_per_kv + BH - 1) // BH
    num_hkv_groups = HKV * HEAD_GROUPS
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    bn_iters = (BN + threads - 1) // threads
    use_int64_cache_idx = (int(num_pages) * PS * KC * DP) >= 2_000_000_000
    same_page_tcopy = (PS >= BN) and ((PS % BN) == 0)
    sub_per_page = (PS // BN) if same_page_tcopy else 1
    can_pipe = same_page_tcopy and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1
    d_full_slice = (not kv_pair_in_head_dim) and (D == DP)
    log2e = 1.4426950408889634
    q_scale_value = float(q_scale)
    k_scale_value = float(k_scale)
    v_scale_value = float(v_scale)
    use_q_scale = q_scale_value > 0.0
    use_k_scale = k_scale_value > 0.0
    use_v_scale = v_scale_value > 0.0
    eff_scale = float(softmax_scale) * (k_scale_value if use_k_scale else 1.0) * (q_scale_value if use_q_scale else 1.0)
    eff_scale_log2e = eff_scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    eff_scale_inv_softcap = (eff_scale / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    # Avoid pre-scaling Q into 7-bit bfloat16 before Q @ K^T (~0.4% ULP error per
    # Q element); scale FP32 S_local after T.gemm instead with zero extra HBM traffic.
    pre_scale_q = (
        (kv_ts != "bfloat16") and (not use_q_scale) and (not use_softcap) and (1.0e-3 <= abs(eff_scale_log2e) <= 1.0e3)
    )
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    kv_tile_aligned = ((BN * D * eb) % 1024) == 0
    q_tile_aligned = ((BH * D * eb) % 1024) == 0
    # LayoutInference auto-swizzles staged K/V buffers (2D annotate conflicts with [stages, BN, D]).
    use_swizzle_kv = False
    use_swizzle_q = _can_swizzle_2d(BH, D, kv_ts) and kv_tile_aligned
    use_swizzle_p = same_page_tcopy and _can_swizzle_2d(BH, BN, kv_ts) and kv_tile_aligned and q_tile_aligned
    if use_swizzle_q or use_swizzle_kv or use_swizzle_p:
        from tilelang.layout import make_swizzled_layout

    if not is_splitk:
        grid_x = TQ if swap_grid else num_hkv_groups
        grid_y = num_hkv_groups if swap_grid else TQ

        @T.prim_func
        def rpa_v3_grouped_gqa_single(
            Q: T.Tensor((TQ, HQ, D), q_ts),
            KVCache: T.Tensor((P, PS, KC, DP), kv_ts),
            KVLens: T.Tensor((NS,), "int32"),
            BlockTables: T.Tensor((NS, PPS), "int32"),
            QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
            Distribution: T.Tensor((3,), "int32"),
            SoftmaxAux: T.Tensor((HQ,), aux_ts),
            O: T.Tensor((TQ, HQ, D), q_ts),
        ):
            with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
                if swap_grid:
                    qx = bx
                    hkv_g = by
                else:
                    hkv_g = bx
                    qx = by
                tid = T.get_thread_binding(0)
                # Allocate 2D swizzled tiles first so every tile sits on a 1024B boundary.
                K_shared = T.alloc_shared((BN, D), kv_ts)
                V_shared = T.alloc_shared((BN, D), kv_ts)
                if same_page_tcopy and can_pipe:
                    K_rem_shared = T.alloc_shared((BN, D), kv_ts)
                    V_rem_shared = T.alloc_shared((BN, D), kv_ts)
                else:
                    K_rem_shared = K_shared
                    V_rem_shared = V_shared
                Q_shared = T.alloc_shared((BH, D), kv_ts)
                P_shared = T.alloc_shared((BH, BN), kv_ts)
                # [seq_idx, q_offset, context_len, kv_lower, kv_upper,
                #  pipe_start, pipe_iters, tok_in_bounds, tok_valid, has_work,
                #  lead_start, lead_iters, trail_start, rem_iters, has_pipe]
                meta_sh = T.alloc_shared((256,), "int32")
                if not same_page_tcopy:
                    TokPage_sh = T.alloc_shared((max(256, BN),), "int32")
                    TokOff_sh = T.alloc_shared((max(256, BN),), "int32")
                    TokValid_sh = T.alloc_shared((max(256, BN),), "int32")

                S_local = T.alloc_fragment((BH, BN), accum)
                O_local = T.alloc_fragment((BH, D), accum)
                m_local = T.alloc_fragment((BH,), accum)
                row_max = T.alloc_fragment((BH,), accum)
                shift = T.alloc_fragment((BH,), accum)
                alpha = T.alloc_fragment((BH,), accum)
                row_sum = T.alloc_fragment((BH,), accum)
                l_local = T.alloc_fragment((BH,), accum)

                if use_swizzle_kv:
                    T.annotate_layout(
                        {
                            K_shared: make_swizzled_layout(K_shared),
                            V_shared: make_swizzled_layout(V_shared),
                        }
                    )
                if use_swizzle_q:
                    T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
                if use_swizzle_p:
                    T.annotate_layout({P_shared: make_swizzled_layout(P_shared)})

                kv_head = hkv_g // HEAD_GROUPS
                head_sub = hkv_g - kv_head * HEAD_GROUPS
                q_head_base = kv_head * q_heads_per_kv + head_sub * BH
                q_head_limit = (kv_head + 1) * q_heads_per_kv

                if kv_pair_in_head_dim:
                    c_k = kv_head
                    c_v = kv_head
                else:
                    c_k = kv_head * 2
                    c_v = c_k + 1

                num_active = T.alloc_var("int32")
                lo_v = T.alloc_var("int32")
                hi_v = T.alloc_var("int32")
                seq_v = T.alloc_var("int32")
                in_bnd_v = T.alloc_var("int32")
                qs_v = T.alloc_var("int32")
                ql_v = T.alloc_var("int32")
                qoff_v = T.alloc_var("int32")
                kvl_v = T.alloc_var("int32")
                ctx_v = T.alloc_var("int32")
                qpos_v = T.alloc_var("int32")
                kv_hi_v = T.alloc_var("int32")
                kv_lo_v = T.alloc_var("int32")
                valid_v = T.alloc_var("int32")
                t_start_v = T.alloc_var("int32")
                t_end_v = T.alloc_var("int32")
                n_it_v = T.alloc_var("int32")
                f_lo_v = T.alloc_var("int32")
                f_hi_v = T.alloc_var("int32")
                f_st_v = T.alloc_var("int32")
                f_en_v = T.alloc_var("int32")
                n_full_v = T.alloc_var("int32")
                use_p_v = T.alloc_var("int32")
                lead_n_v = T.alloc_var("int32")
                trail_n_v = T.alloc_var("int32")

                if tid == 0:
                    num_active = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                    active_start = T.Cast("int32", QueryStartLoc[0])
                    active_end = T.Cast("int32", QueryStartLoc[num_active])
                    in_bnd_v = T.if_then_else((num_active > 0) & (qx >= active_start) & (qx < active_end), 1, 0)

                    qx_safe = T.min(qx, NS - 1)
                    fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                    fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                    if (qx < num_active) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                        seq_v = qx
                    else:
                        lo_v = 0
                        hi_v = num_active
                        for _step in T.serial(bsearch_steps):
                            lo_cur = lo_v
                            hi_cur = hi_v
                            mid = (lo_cur + hi_cur) // 2
                            val = T.Cast("int32", QueryStartLoc[T.min(mid, NS)])
                            go_right = (lo_cur < hi_cur) & (val <= qx)
                            go_left = (lo_cur < hi_cur) & (val > qx)
                            lo_v = T.if_then_else(go_right, mid + 1, lo_cur)
                            hi_v = T.if_then_else(go_left, mid, hi_cur)
                        seq_v = T.min(T.max(0, lo_v - 1), NS - 1)

                    qs_v = T.Cast("int32", QueryStartLoc[seq_v])
                    ql_v = T.Cast("int32", QueryStartLoc[seq_v + 1]) - qs_v
                    qoff_v = qx - qs_v
                    kvl_v = T.Cast("int32", KVLens[seq_v])
                    ctx_v = kvl_v - ql_v
                    qpos_v = ctx_v + qoff_v

                    kv_hi_v = T.min(T.min(kvl_v, qpos_v + 1), max_tokens)
                    if use_window:
                        kv_lo_v = T.max(0, qpos_v - window + 1)
                    else:
                        kv_lo_v = 0

                    valid_v = T.if_then_else(
                        (in_bnd_v != 0) & (seq_v < num_active) & (qoff_v >= 0) & (qoff_v < ql_v) & (kv_hi_v > kv_lo_v),
                        1,
                        0,
                    )
                    t_start_v = T.if_then_else(valid_v != 0, kv_lo_v // BN, 0)
                    t_end_v = T.if_then_else(valid_v != 0, T.ceildiv(T.max(0, kv_hi_v), BN), 0)
                    n_it_v = T.max(0, t_end_v - t_start_v)
                    if can_pipe:
                        f_lo_v = T.ceildiv(kv_lo_v, BN) if use_window else 0
                        f_hi_v = T.max(0, kv_hi_v) // BN
                        f_st_v = T.min(T.max(t_start_v, f_lo_v), t_end_v)
                        f_en_v = T.max(f_st_v, T.min(t_end_v, f_hi_v))
                        n_full_v = f_en_v - f_st_v
                        use_p_v = T.if_then_else(n_full_v >= pipe_stages, 1, 0)
                        lead_n_v = T.if_then_else(use_p_v != 0, f_st_v - t_start_v, n_it_v)
                        trail_n_v = T.if_then_else(use_p_v != 0, t_end_v - f_en_v, 0)
                        meta_sh[5] = T.if_then_else(use_p_v != 0, f_st_v, t_start_v)
                        meta_sh[6] = T.if_then_else(use_p_v != 0, n_full_v, 0)
                        meta_sh[10] = t_start_v
                        meta_sh[11] = lead_n_v
                        meta_sh[12] = f_en_v
                        meta_sh[13] = lead_n_v + trail_n_v
                        meta_sh[14] = use_p_v
                    else:
                        meta_sh[5] = t_start_v
                        meta_sh[6] = 0
                        meta_sh[10] = t_start_v
                        meta_sh[11] = n_it_v
                        meta_sh[12] = t_end_v
                        meta_sh[13] = n_it_v
                        meta_sh[14] = 0
                    meta_sh[0] = seq_v
                    meta_sh[1] = qoff_v
                    meta_sh[2] = ctx_v
                    meta_sh[3] = kv_lo_v
                    meta_sh[4] = kv_hi_v
                    meta_sh[7] = in_bnd_v
                    meta_sh[8] = valid_v
                    meta_sh[9] = T.if_then_else(n_it_v > 0, 1, 0)
                T.sync_threads()

                seq_idx = T.alloc_var("int32")
                seq_idx = meta_sh[0]
                kv_lower = T.alloc_var("int32")
                kv_lower = meta_sh[3]
                kv_upper = T.alloc_var("int32")
                kv_upper = meta_sh[4]
                pipe_start = T.alloc_var("int32")
                pipe_start = meta_sh[5]
                pipe_iters = T.alloc_var("int32")
                pipe_iters = meta_sh[6]
                tok_in_bounds = T.alloc_var("int32")
                tok_in_bounds = meta_sh[7]
                tok_valid = T.alloc_var("int32")
                tok_valid = meta_sh[8]
                has_work = T.alloc_var("int32")
                has_work = meta_sh[9]
                lead_start = T.alloc_var("int32")
                lead_start = meta_sh[10]
                lead_iters = T.alloc_var("int32")
                lead_iters = meta_sh[11]
                trail_start = T.alloc_var("int32")
                trail_start = meta_sh[12]
                rem_iters = T.alloc_var("int32")
                rem_iters = meta_sh[13]
                has_pipe = T.alloc_var("int32")
                has_pipe = meta_sh[14]
                if not same_page_tcopy:
                    page_val = T.alloc_var("int32")

                for _q in T.serial(has_work):
                    for h, d in T.Parallel(BH, D):
                        qh = q_head_base + h
                        h_ok = (qh < q_head_limit) & (qh < HQ) & (tok_valid != 0)
                        safe_qh = T.min(qh, HQ - 1)
                        if use_q_scale:
                            q_val = T.if_then_else(h_ok, T.Cast(accum, Q[qx, safe_qh, d]) / q_scale_value, 0.0)
                            Q_shared[h, d] = T.Cast(kv_ts, q_val)
                        elif pre_scale_q:
                            Q_shared[h, d] = T.if_then_else(
                                h_ok,
                                T.Cast(kv_ts, T.Cast(accum, Q[qx, safe_qh, d]) * eff_scale_log2e),
                                T.Cast(kv_ts, 0.0),
                            )
                        else:
                            Q_shared[h, d] = T.if_then_else(h_ok, T.Cast(kv_ts, Q[qx, safe_qh, d]), T.Cast(kv_ts, 0.0))
                T.sync_threads()

                T.clear(O_local)
                if has_softmax_aux:
                    for h in T.Parallel(BH):
                        qh = q_head_base + h
                        safe_qh = T.min(qh, HQ - 1)
                        init_sink = (qh < q_head_limit) & (qh < HQ) & (tok_in_bounds != 0)
                        m_local[h] = T.if_then_else(init_sink, T.Cast(accum, SoftmaxAux[safe_qh]) * log2e, neg_inf)
                        l_local[h] = T.if_then_else(init_sink, 1.0, 0.0)
                else:
                    T.fill(m_local, neg_inf)
                    T.fill(l_local, 0.0)

                if same_page_tcopy:
                    if can_pipe:
                        for _hp in T.serial(has_pipe):
                            for k_iter in T.Pipelined(pipe_iters, num_stages=pipe_stages):
                                tile_idx_p = pipe_start + k_iter
                                if PS == BN:
                                    lb_p_safe = T.min(T.max(tile_idx_p, 0), PPS - 1)
                                    phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                    if use_int64_cache_idx:
                                        for j, d in T.Parallel(BN, D):
                                            K_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                                        for j, d in T.Parallel(BN, D):
                                            if kv_pair_in_head_dim:
                                                V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                            else:
                                                V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                                    elif kv_pair_in_head_dim:
                                        T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                        T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_shared, disable_tma=True)
                                    elif d_full_slice:
                                        T.copy(KVCache[phys_p, 0:BN, c_k, :], K_shared, disable_tma=True)
                                        T.copy(KVCache[phys_p, 0:BN, c_v, :], V_shared, disable_tma=True)
                                    else:
                                        T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                        T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_shared, disable_tma=True)
                                else:
                                    lb_p = tile_idx_p // sub_per_page
                                    off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                    lb_p_safe = T.min(T.max(lb_p, 0), PPS - 1)
                                    phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                    if use_int64_cache_idx:
                                        for j, d in T.Parallel(BN, D):
                                            K_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                                        for j, d in T.Parallel(BN, D):
                                            if kv_pair_in_head_dim:
                                                V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                            else:
                                                V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                                    elif kv_pair_in_head_dim:
                                        T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                        T.copy(
                                            KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                            V_shared,
                                            disable_tma=True,
                                        )
                                    elif d_full_slice:
                                        T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_shared, disable_tma=True)
                                        T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_shared, disable_tma=True)
                                    else:
                                        T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                        T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_shared, disable_tma=True)

                                T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                                if not pre_scale_q:
                                    for h, j in T.Parallel(BH, BN):
                                        if not use_softcap:
                                            S_local[h, j] = S_local[h, j] * eff_scale_log2e
                                        else:
                                            s_cap = S_local[h, j] * eff_scale_inv_softcap
                                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                            S_local[h, j] = score * log2e

                                T.reduce_max(S_local, row_max, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    m_old = m_local[h]
                                    m_new = T.max(m_old, row_max[h])
                                    m_local[h] = m_new
                                    shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                    shift[h] = shift_v
                                    alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                                for h, j in T.Parallel(BH, BN):
                                    p_val = T.exp2(S_local[h, j] - shift[h])
                                    S_local[h, j] = p_val
                                    P_shared[h, j] = T.Cast(kv_ts, p_val)
                                T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                                for h in T.Parallel(BH):
                                    l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                                for h, d in T.Parallel(BH, D):
                                    O_local[h, d] = O_local[h, d] * alpha[h]
                                T.sync_threads()
                                T.gemm(P_shared, V_shared, O_local)
                        T.sync_threads()

                    for r_iter in T.serial(rem_iters):
                        tile_idx = T.if_then_else(
                            r_iter < lead_iters,
                            lead_start + r_iter,
                            trail_start + (r_iter - lead_iters),
                        )
                        tile_base = tile_idx * BN
                        if PS == BN:
                            lb = tile_idx
                            lb_safe = T.min(T.max(lb, 0), PPS - 1)
                            raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                            phys_p = T.min(T.max(raw_p, 0), P - 1)
                            if use_int64_cache_idx:
                                for j, d in T.Parallel(BN, D):
                                    K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                                for j, d in T.Parallel(BN, D):
                                    if kv_pair_in_head_dim:
                                        V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                    else:
                                        V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                            elif kv_pair_in_head_dim:
                                T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                                T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_rem_shared, disable_tma=True)
                            elif d_full_slice:
                                T.copy(KVCache[phys_p, 0:BN, c_k, :], K_rem_shared, disable_tma=True)
                                T.copy(KVCache[phys_p, 0:BN, c_v, :], V_rem_shared, disable_tma=True)
                            else:
                                T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                                T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                        else:
                            lb = tile_idx // sub_per_page
                            off_p = (tile_idx - lb * sub_per_page) * BN
                            lb_safe = T.min(T.max(lb, 0), PPS - 1)
                            raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                            phys_p = T.min(T.max(raw_p, 0), P - 1)
                            if use_int64_cache_idx:
                                for j, d in T.Parallel(BN, D):
                                    K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                                for j, d in T.Parallel(BN, D):
                                    if kv_pair_in_head_dim:
                                        V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                    else:
                                        V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                            elif kv_pair_in_head_dim:
                                T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                                T.copy(
                                    KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                    V_rem_shared,
                                    disable_tma=True,
                                )
                            elif d_full_slice:
                                T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_rem_shared, disable_tma=True)
                                T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_rem_shared, disable_tma=True)
                            else:
                                T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                                T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                        T.sync_threads()

                        T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                        p_ok = (lb >= 0) & (lb < PPS) & (raw_p >= 0) & (raw_p < P)
                        for h, j in T.Parallel(BH, BN):
                            kv_pos = tile_base + j
                            qh = q_head_base + h
                            valid = p_ok & (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (qh < q_head_limit) & (qh < HQ)
                            if pre_scale_q:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                            elif not use_softcap:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j] * eff_scale_log2e, neg_inf)
                            else:
                                s_cap = S_local[h, j] * eff_scale_inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for h in T.Parallel(BH):
                            m_old = m_local[h]
                            m_new = T.max(m_old, row_max[h])
                            m_local[h] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[h] = shift_v
                            alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for h, j in T.Parallel(BH, BN):
                            p_val = T.if_then_else(
                                S_local[h, j] > neg_thresh,
                                T.exp2(S_local[h, j] - shift[h]),
                                0.0,
                            )
                            S_local[h, j] = p_val
                            P_shared[h, j] = T.Cast(kv_ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for h in T.Parallel(BH):
                            l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                        for h, d in T.Parallel(BH, D):
                            O_local[h, d] = O_local[h, d] * alpha[h]
                        T.sync_threads()
                        T.gemm(P_shared, V_rem_shared, O_local)
                        T.sync_threads()
                else:
                    for k_iter in T.serial(rem_iters):
                        tile_base = (lead_start + k_iter) * BN
                        for idx in T.serial(bn_iters):
                            j = idx * threads + tid
                            if j < BN:
                                kv_pos = tile_base + j
                                lp = kv_pos // PS
                                TokPage_sh[j] = 0
                                TokOff_sh[j] = 0
                                TokValid_sh[j] = 0
                                if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lp >= 0) & (lp < PPS):
                                    page_val = T.Cast("int32", BlockTables[seq_idx, lp])
                                    if (page_val >= 0) & (page_val < P):
                                        TokPage_sh[j] = page_val
                                        TokOff_sh[j] = kv_pos - lp * PS
                                        TokValid_sh[j] = 1
                        T.sync_threads()

                        for j, d in T.Parallel(BN, D):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_idx = T.Cast("int64", TokPage_sh[j])
                                if kv_pair_in_head_dim:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(
                                        ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0)
                                    )
                                else:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                            else:
                                p_idx = TokPage_sh[j]
                                if kv_pair_in_head_dim:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(
                                        ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0)
                                    )
                                else:
                                    K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                    V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                        T.sync_threads()

                        T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                        for h, j in T.Parallel(BH, BN):
                            qh = q_head_base + h
                            valid = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                            if pre_scale_q:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                            elif not use_softcap:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j] * eff_scale_log2e, neg_inf)
                            else:
                                s_cap = S_local[h, j] * eff_scale_inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for h in T.Parallel(BH):
                            m_old = m_local[h]
                            m_new = T.max(m_old, row_max[h])
                            m_local[h] = m_new
                            shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                            shift[h] = shift_v
                            alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                        for h, j in T.Parallel(BH, BN):
                            p_val = T.if_then_else(
                                S_local[h, j] > neg_thresh,
                                T.exp2(S_local[h, j] - shift[h]),
                                0.0,
                            )
                            S_local[h, j] = p_val
                            P_shared[h, j] = T.Cast(kv_ts, p_val)
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for h in T.Parallel(BH):
                            l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                        for h, d in T.Parallel(BH, D):
                            O_local[h, d] = O_local[h, d] * alpha[h]
                        T.sync_threads()
                        T.gemm(P_shared, V_shared, O_local)
                        T.sync_threads()

                for h, d in T.Parallel(BH, D):
                    qh = q_head_base + h
                    if (qh < q_head_limit) & (qh < HQ):
                        inv_l = T.if_then_else(l_local[h] > 0.0, 1.0 / T.max(l_local[h], 1.0e-30), 0.0)
                        out_val = T.if_then_else(tok_in_bounds != 0, O_local[h, d] * inv_l, 0.0)
                        if use_v_scale:
                            out_val = out_val * v_scale_value
                        O[qx, qh, d] = T.Cast(q_ts, out_val)

        return rpa_v3_grouped_gqa_single

    # Split-K grid: (kv_head_group, split_idx, tok_idx) for DRAM row-buffer & L2 locality
    # (swapped to (tok_idx, kv_head_group, split_idx) if total_tokens > 65535).
    grid_x = TQ if swap_grid else num_hkv_groups
    grid_y = num_hkv_groups if swap_grid else SPLIT
    grid_z = SPLIT if swap_grid else TQ

    @T.prim_func
    def rpa_v3_grouped_gqa_splitk(
        Q: T.Tensor((TQ, HQ, D), q_ts),
        KVCache: T.Tensor((P, PS, KC, DP), kv_ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        SoftmaxAux: T.Tensor((HQ,), aux_ts),
        O_partial: T.Tensor((TQ, HQ, SPLIT, D), accum),
        M_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        L_partial: T.Tensor((TQ, HQ, SPLIT), accum),
    ):
        with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (bx, by, bz):
            if swap_grid:
                qx = bx
                hkv_g = by
                sx = bz
            else:
                hkv_g = bx
                sx = by
                qx = bz
            tid = T.get_thread_binding(0)
            # Allocate 2D swizzled tiles first so every tile sits on a 1024B boundary.
            K_shared = T.alloc_shared((BN, D), kv_ts)
            V_shared = T.alloc_shared((BN, D), kv_ts)
            if same_page_tcopy and can_pipe:
                K_rem_shared = T.alloc_shared((BN, D), kv_ts)
                V_rem_shared = T.alloc_shared((BN, D), kv_ts)
            else:
                K_rem_shared = K_shared
                V_rem_shared = V_shared
            Q_shared = T.alloc_shared((BH, D), kv_ts)
            P_shared = T.alloc_shared((BH, BN), kv_ts)
            # [seq_idx, q_offset, context_len, kv_lower, kv_upper,
            #  pipe_start, pipe_iters, tok_in_bounds, tok_valid, has_work,
            #  lead_start, lead_iters, trail_start, rem_iters, has_pipe]
            meta_sh = T.alloc_shared((256,), "int32")
            if not same_page_tcopy:
                TokPage_sh = T.alloc_shared((max(256, BN),), "int32")
                TokOff_sh = T.alloc_shared((max(256, BN),), "int32")
                TokValid_sh = T.alloc_shared((max(256, BN),), "int32")

            S_local = T.alloc_fragment((BH, BN), accum)
            O_local = T.alloc_fragment((BH, D), accum)
            m_local = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)

            if use_swizzle_kv:
                T.annotate_layout(
                    {
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )
            if use_swizzle_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if use_swizzle_p:
                T.annotate_layout({P_shared: make_swizzled_layout(P_shared)})

            kv_head = hkv_g // HEAD_GROUPS
            head_sub = hkv_g - kv_head * HEAD_GROUPS
            q_head_base = kv_head * q_heads_per_kv + head_sub * BH
            q_head_limit = (kv_head + 1) * q_heads_per_kv

            if kv_pair_in_head_dim:
                c_k = kv_head
                c_v = kv_head
            else:
                c_k = kv_head * 2
                c_v = c_k + 1

            num_active = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            seq_v = T.alloc_var("int32")
            in_bnd_v = T.alloc_var("int32")
            qs_v = T.alloc_var("int32")
            ql_v = T.alloc_var("int32")
            qoff_v = T.alloc_var("int32")
            kvl_v = T.alloc_var("int32")
            ctx_v = T.alloc_var("int32")
            qpos_v = T.alloc_var("int32")
            kv_hi_v = T.alloc_var("int32")
            kv_lo_v = T.alloc_var("int32")
            valid_v = T.alloc_var("int32")
            t_start_v = T.alloc_var("int32")
            t_end_v = T.alloc_var("int32")
            n_tot_v = T.alloc_var("int32")
            per_sp_v = T.alloc_var("int32")
            sp_st_v = T.alloc_var("int32")
            sp_en_v = T.alloc_var("int32")
            n_it_v = T.alloc_var("int32")
            f_lo_v = T.alloc_var("int32")
            f_hi_v = T.alloc_var("int32")
            f_st_v = T.alloc_var("int32")
            f_en_v = T.alloc_var("int32")
            n_full_v = T.alloc_var("int32")
            use_p_v = T.alloc_var("int32")
            lead_n_v = T.alloc_var("int32")
            trail_n_v = T.alloc_var("int32")

            if tid == 0:
                num_active = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                active_start = T.Cast("int32", QueryStartLoc[0])
                active_end = T.Cast("int32", QueryStartLoc[num_active])
                in_bnd_v = T.if_then_else((num_active > 0) & (qx >= active_start) & (qx < active_end), 1, 0)

                qx_safe = T.min(qx, NS - 1)
                fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                if (qx < num_active) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                    seq_v = qx
                else:
                    lo_v = 0
                    hi_v = num_active
                    for _step in T.serial(bsearch_steps):
                        lo_cur = lo_v
                        hi_cur = hi_v
                        mid = (lo_cur + hi_cur) // 2
                        val = T.Cast("int32", QueryStartLoc[T.min(mid, NS)])
                        go_right = (lo_cur < hi_cur) & (val <= qx)
                        go_left = (lo_cur < hi_cur) & (val > qx)
                        lo_v = T.if_then_else(go_right, mid + 1, lo_cur)
                        hi_v = T.if_then_else(go_left, mid, hi_cur)
                    seq_v = T.min(T.max(0, lo_v - 1), NS - 1)

                qs_v = T.Cast("int32", QueryStartLoc[seq_v])
                ql_v = T.Cast("int32", QueryStartLoc[seq_v + 1]) - qs_v
                qoff_v = qx - qs_v
                kvl_v = T.Cast("int32", KVLens[seq_v])
                ctx_v = kvl_v - ql_v
                qpos_v = ctx_v + qoff_v

                kv_hi_v = T.min(T.min(kvl_v, qpos_v + 1), max_tokens)
                if use_window:
                    kv_lo_v = T.max(0, qpos_v - window + 1)
                else:
                    kv_lo_v = 0

                valid_v = T.if_then_else(
                    (in_bnd_v != 0) & (seq_v < num_active) & (qoff_v >= 0) & (qoff_v < ql_v) & (kv_hi_v > kv_lo_v),
                    1,
                    0,
                )
                t_start_v = T.if_then_else(valid_v != 0, kv_lo_v // BN, 0)
                t_end_v = T.if_then_else(valid_v != 0, T.ceildiv(T.max(0, kv_hi_v), BN), 0)
                n_tot_v = T.max(0, t_end_v - t_start_v)
                per_sp_v = T.max(1, T.ceildiv(n_tot_v, SPLIT))
                sp_st_v = t_start_v + sx * per_sp_v
                sp_en_v = T.min(sp_st_v + per_sp_v, t_end_v)
                n_it_v = T.max(0, sp_en_v - sp_st_v)
                if can_pipe:
                    f_lo_v = T.ceildiv(kv_lo_v, BN) if use_window else 0
                    f_hi_v = T.max(0, kv_hi_v) // BN
                    f_st_v = T.min(T.max(sp_st_v, f_lo_v), sp_en_v)
                    f_en_v = T.max(f_st_v, T.min(sp_en_v, f_hi_v))
                    n_full_v = f_en_v - f_st_v
                    use_p_v = T.if_then_else(n_full_v >= pipe_stages, 1, 0)
                    lead_n_v = T.if_then_else(use_p_v != 0, f_st_v - sp_st_v, n_it_v)
                    trail_n_v = T.if_then_else(use_p_v != 0, sp_en_v - f_en_v, 0)
                    meta_sh[5] = T.if_then_else(use_p_v != 0, f_st_v, sp_st_v)
                    meta_sh[6] = T.if_then_else(use_p_v != 0, n_full_v, 0)
                    meta_sh[10] = sp_st_v
                    meta_sh[11] = lead_n_v
                    meta_sh[12] = f_en_v
                    meta_sh[13] = lead_n_v + trail_n_v
                    meta_sh[14] = use_p_v
                else:
                    meta_sh[5] = sp_st_v
                    meta_sh[6] = 0
                    meta_sh[10] = sp_st_v
                    meta_sh[11] = n_it_v
                    meta_sh[12] = sp_en_v
                    meta_sh[13] = n_it_v
                    meta_sh[14] = 0
                meta_sh[0] = seq_v
                meta_sh[1] = qoff_v
                meta_sh[2] = ctx_v
                meta_sh[3] = kv_lo_v
                meta_sh[4] = kv_hi_v
                meta_sh[7] = in_bnd_v
                meta_sh[8] = valid_v
                meta_sh[9] = T.if_then_else(n_it_v > 0, 1, 0)
            T.sync_threads()

            seq_idx = T.alloc_var("int32")
            seq_idx = meta_sh[0]
            kv_lower = T.alloc_var("int32")
            kv_lower = meta_sh[3]
            kv_upper = T.alloc_var("int32")
            kv_upper = meta_sh[4]
            pipe_start = T.alloc_var("int32")
            pipe_start = meta_sh[5]
            pipe_iters = T.alloc_var("int32")
            pipe_iters = meta_sh[6]
            tok_in_bounds = T.alloc_var("int32")
            tok_in_bounds = meta_sh[7]
            tok_valid = T.alloc_var("int32")
            tok_valid = meta_sh[8]
            has_work = T.alloc_var("int32")
            has_work = meta_sh[9]
            lead_start = T.alloc_var("int32")
            lead_start = meta_sh[10]
            lead_iters = T.alloc_var("int32")
            lead_iters = meta_sh[11]
            trail_start = T.alloc_var("int32")
            trail_start = meta_sh[12]
            rem_iters = T.alloc_var("int32")
            rem_iters = meta_sh[13]
            has_pipe = T.alloc_var("int32")
            has_pipe = meta_sh[14]
            if not same_page_tcopy:
                page_val = T.alloc_var("int32")

            for _q in T.serial(has_work):
                for h, d in T.Parallel(BH, D):
                    qh = q_head_base + h
                    h_ok = (qh < q_head_limit) & (qh < HQ) & (tok_valid != 0)
                    safe_qh = T.min(qh, HQ - 1)
                    if use_q_scale:
                        q_val = T.if_then_else(h_ok, T.Cast(accum, Q[qx, safe_qh, d]) / q_scale_value, 0.0)
                        Q_shared[h, d] = T.Cast(kv_ts, q_val)
                    elif pre_scale_q:
                        Q_shared[h, d] = T.if_then_else(
                            h_ok,
                            T.Cast(kv_ts, T.Cast(accum, Q[qx, safe_qh, d]) * eff_scale_log2e),
                            T.Cast(kv_ts, 0.0),
                        )
                    else:
                        Q_shared[h, d] = T.if_then_else(h_ok, T.Cast(kv_ts, Q[qx, safe_qh, d]), T.Cast(kv_ts, 0.0))
            T.sync_threads()

            T.clear(O_local)
            if has_softmax_aux:
                for h in T.Parallel(BH):
                    qh = q_head_base + h
                    safe_qh = T.min(qh, HQ - 1)
                    init_sink = (qh < q_head_limit) & (qh < HQ) & (tok_in_bounds != 0) & (sx == 0)
                    m_local[h] = T.if_then_else(init_sink, T.Cast(accum, SoftmaxAux[safe_qh]) * log2e, neg_inf)
                    l_local[h] = T.if_then_else(init_sink, 1.0, 0.0)
            else:
                T.fill(m_local, neg_inf)
                T.fill(l_local, 0.0)

            if same_page_tcopy:
                if can_pipe:
                    for _hp in T.serial(has_pipe):
                        for k_iter in T.Pipelined(pipe_iters, num_stages=pipe_stages):
                            tile_idx_p = pipe_start + k_iter
                            if PS == BN:
                                lb_p_safe = T.min(T.max(tile_idx_p, 0), PPS - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                                    for j, d in T.Parallel(BN, D):
                                        if kv_pair_in_head_dim:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                        else:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                                elif kv_pair_in_head_dim:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_shared, disable_tma=True)
                                elif d_full_slice:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, :], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, :], V_shared, disable_tma=True)
                                else:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_shared, disable_tma=True)
                            else:
                                lb_p = tile_idx_p // sub_per_page
                                off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                lb_p_safe = T.min(T.max(lb_p, 0), PPS - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                                    for j, d in T.Parallel(BN, D):
                                        if kv_pair_in_head_dim:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                        else:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                                elif kv_pair_in_head_dim:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(
                                        KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                        V_shared,
                                        disable_tma=True,
                                    )
                                elif d_full_slice:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_shared, disable_tma=True)
                                else:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_shared, disable_tma=True)

                            T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                            if not pre_scale_q:
                                for h, j in T.Parallel(BH, BN):
                                    if not use_softcap:
                                        S_local[h, j] = S_local[h, j] * eff_scale_log2e
                                    else:
                                        s_cap = S_local[h, j] * eff_scale_inv_softcap
                                        z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                        t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                        score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                        S_local[h, j] = score * log2e

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                m_old = m_local[h]
                                m_new = T.max(m_old, row_max[h])
                                m_local[h] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[h] = shift_v
                                alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for h, j in T.Parallel(BH, BN):
                                p_val = T.exp2(S_local[h, j] - shift[h])
                                S_local[h, j] = p_val
                                P_shared[h, j] = T.Cast(kv_ts, p_val)
                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for h in T.Parallel(BH):
                                l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                            for h, d in T.Parallel(BH, D):
                                O_local[h, d] = O_local[h, d] * alpha[h]
                            T.sync_threads()
                            T.gemm(P_shared, V_shared, O_local)
                    T.sync_threads()

                for r_iter in T.serial(rem_iters):
                    tile_idx = T.if_then_else(
                        r_iter < lead_iters,
                        lead_start + r_iter,
                        trail_start + (r_iter - lead_iters),
                    )
                    tile_base = tile_idx * BN
                    if PS == BN:
                        lb = tile_idx
                        lb_safe = T.min(T.max(lb, 0), PPS - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), P - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                            for j, d in T.Parallel(BN, D):
                                if kv_pair_in_head_dim:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                else:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                        elif kv_pair_in_head_dim:
                            T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_rem_shared, disable_tma=True)
                        elif d_full_slice:
                            T.copy(KVCache[phys_p, 0:BN, c_k, :], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, :], V_rem_shared, disable_tma=True)
                        else:
                            T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                    else:
                        lb = tile_idx // sub_per_page
                        off_p = (tile_idx - lb * sub_per_page) * BN
                        lb_safe = T.min(T.max(lb, 0), PPS - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), P - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                            for j, d in T.Parallel(BN, D):
                                if kv_pair_in_head_dim:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                else:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                        elif kv_pair_in_head_dim:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(
                                KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                V_rem_shared,
                                disable_tma=True,
                            )
                        elif d_full_slice:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_rem_shared, disable_tma=True)
                        else:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                    T.sync_threads()

                    T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                    p_ok = (lb >= 0) & (lb < PPS) & (raw_p >= 0) & (raw_p < P)
                    for h, j in T.Parallel(BH, BN):
                        kv_pos = tile_base + j
                        qh = q_head_base + h
                        valid = p_ok & (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (qh < q_head_limit) & (qh < HQ)
                        if pre_scale_q:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                        elif not use_softcap:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j] * eff_scale_log2e, neg_inf)
                        else:
                            s_cap = S_local[h, j] * eff_scale_inv_softcap
                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        m_old = m_local[h]
                        m_new = T.max(m_old, row_max[h])
                        m_local[h] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[h] = shift_v
                        alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for h, j in T.Parallel(BH, BN):
                        p_val = T.if_then_else(
                            S_local[h, j] > neg_thresh,
                            T.exp2(S_local[h, j] - shift[h]),
                            0.0,
                        )
                        S_local[h, j] = p_val
                        P_shared[h, j] = T.Cast(kv_ts, p_val)
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                    for h, d in T.Parallel(BH, D):
                        O_local[h, d] = O_local[h, d] * alpha[h]
                    T.sync_threads()
                    T.gemm(P_shared, V_rem_shared, O_local)
                    T.sync_threads()
            else:
                for k_iter in T.serial(rem_iters):
                    tile_base = (lead_start + k_iter) * BN
                    for idx in T.serial(bn_iters):
                        j = idx * threads + tid
                        if j < BN:
                            kv_pos = tile_base + j
                            lp = kv_pos // PS
                            TokPage_sh[j] = 0
                            TokOff_sh[j] = 0
                            TokValid_sh[j] = 0
                            if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lp >= 0) & (lp < PPS):
                                page_val = T.Cast("int32", BlockTables[seq_idx, lp])
                                if (page_val >= 0) & (page_val < P):
                                    TokPage_sh[j] = page_val
                                    TokOff_sh[j] = kv_pos - lp * PS
                                    TokValid_sh[j] = 1
                    T.sync_threads()

                    for j, d in T.Parallel(BN, D):
                        off = TokOff_sh[j]
                        ok = TokValid_sh[j] != 0
                        if use_int64_cache_idx:
                            p_idx = T.Cast("int64", TokPage_sh[j])
                            if kv_pair_in_head_dim:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0))
                            else:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                        else:
                            p_idx = TokPage_sh[j]
                            if kv_pair_in_head_dim:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0))
                            else:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                    T.sync_threads()

                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                    for h, j in T.Parallel(BH, BN):
                        qh = q_head_base + h
                        valid = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                        if pre_scale_q:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                        elif not use_softcap:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j] * eff_scale_log2e, neg_inf)
                        else:
                            s_cap = S_local[h, j] * eff_scale_inv_softcap
                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        m_old = m_local[h]
                        m_new = T.max(m_old, row_max[h])
                        m_local[h] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[h] = shift_v
                        alpha[h] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for h, j in T.Parallel(BH, BN):
                        p_val = T.if_then_else(
                            S_local[h, j] > neg_thresh,
                            T.exp2(S_local[h, j] - shift[h]),
                            0.0,
                        )
                        S_local[h, j] = p_val
                        P_shared[h, j] = T.Cast(kv_ts, p_val)
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for h in T.Parallel(BH):
                        l_local[h] = l_local[h] * alpha[h] + row_sum[h]
                    for h, d in T.Parallel(BH, D):
                        O_local[h, d] = O_local[h, d] * alpha[h]
                    T.sync_threads()
                    T.gemm(P_shared, V_shared, O_local)
                    T.sync_threads()

            for h in T.Parallel(BH):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ):
                    M_partial[qx, qh, sx] = T.if_then_else(tok_in_bounds != 0, m_local[h], neg_inf)
                    L_partial[qx, qh, sx] = T.if_then_else(tok_in_bounds != 0, l_local[h], 0.0)
            for h, d in T.Parallel(BH, D):
                qh = q_head_base + h
                if (qh < q_head_limit) & (qh < HQ):
                    O_partial[qx, qh, sx, d] = T.if_then_else(tok_in_bounds != 0, O_local[h, d], 0.0)

    return rpa_v3_grouped_gqa_splitk


def make_rpa_v3_splitk_combine_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    v_scale: float,
    q_dtype,
    threads: int = 128,
):
    """Build fused base-2 LSE Split-K combine ``@T.prim_func`` for RPA v3.

    Uses ``max_splits >= 128`` with ``n_splits = T.min(SPLIT, max_splits)`` so
    TVM proves ``weights_sh[s]`` strictly in-bounds, fp32 register accumulation
    (zero output SMEM traffic), uniform skipping of zero-weight splits, and
    optional ``v_scale``.
    """
    q_ts = _dtype_str(q_dtype)
    accum = "float32"
    HQ, D = int(num_q_heads), int(head_dim)
    max_splits = 128 if int(num_splits) <= 128 else _next_pow2(int(num_splits))
    TQ = tilelang_dynamic("TQ", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32")
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    d_iters = (D + threads - 1) // threads
    v_scale_value = float(v_scale)
    use_v_scale = v_scale_value > 0.0
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def rpa_v3_splitk_combine(
        O_partial: T.Tensor((TQ, HQ, SPLIT, D), accum),
        M_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        L_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        O: T.Tensor((TQ, HQ, D), q_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                hx = bx
                qx = by
            tid = T.get_thread_binding(0)
            m_global_sh = T.alloc_shared((1,), accum)
            s_total_sh = T.alloc_shared((1,), accum)
            inv_denom_sh = T.alloc_shared((1,), accum)
            weights_sh = T.alloc_shared((max_splits,), accum)
            acc_v = T.alloc_var(accum)
            w_s = T.alloc_var(accum)
            n_splits = T.min(SPLIT, max_splits)

            if tid == 0:
                m_global_sh[0] = neg_inf
                for s in T.serial(n_splits):
                    m_global_sh[0] = T.max(m_global_sh[0], M_partial[qx, hx, s])

                s_total_sh[0] = 0.0
                for s in T.serial(n_splits):
                    m_s = M_partial[qx, hx, s]
                    w = T.if_then_else(
                        (m_global_sh[0] > neg_thresh) & (m_s > neg_thresh),
                        T.exp2(m_s - m_global_sh[0]),
                        0.0,
                    )
                    weights_sh[s] = w
                    s_total_sh[0] = s_total_sh[0] + w * L_partial[qx, hx, s]

                inv_denom_sh[0] = T.if_then_else(
                    s_total_sh[0] > 0.0,
                    1.0 / T.max(s_total_sh[0], 1.0e-30),
                    0.0,
                )
            T.sync_threads()

            inv_d = inv_denom_sh[0]
            for idx in T.serial(d_iters):
                d = idx * threads + tid
                if d < D:
                    acc_v = 0.0
                    for s in T.serial(n_splits):
                        w_s = weights_sh[s]
                        if w_s > 0.0:
                            acc_v = acc_v + w_s * O_partial[qx, hx, s, d]
                    out_val = acc_v * inv_d
                    if use_v_scale:
                        out_val = out_val * v_scale_value
                    O[qx, hx, d] = T.Cast(q_ts, out_val)

    return rpa_v3_splitk_combine


def make_rpa_v3_prefill_prim_func(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    num_stages: int = 3,
    threads: int = 128,
):
    """Build blocked ``BM = 64`` Tensor-Core prefill attention over packed RPA v3 pages."""
    _ = total_tokens
    q_ts = _dtype_str(q_dtype)
    kv_ts = _dtype_str(kv_dtype)
    aux_ts = _dtype_str(aux_dtype)
    eb = _elem_bytes(kv_ts)
    accum = "float32"
    HQ, HKV, D = int(num_q_heads), int(num_kv_heads), int(head_dim)
    PS, PPS, KG, KP, DP, BM, BN = (
        int(page_size),
        int(pages_per_seq),
        int(kv_groups),
        int(kv_packing),
        int(head_dim_padded),
        int(block_m),
        int(block_n),
    )
    KC = KG * KP
    TQ = tilelang_dynamic("TQ", "int32")
    P = tilelang_dynamic("P", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    G = HQ // HKV
    BLOCK_Q = max(1, BM // G)
    ACTIVE_ROWS = BLOCK_Q * G
    MAX_Q_BLOCKS = TQ // BLOCK_Q + NS
    max_tokens = PPS * PS
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    bn_iters = (BN + threads - 1) // threads
    use_int64_cache_idx = (int(num_pages) * PS * KC * DP) >= 2_000_000_000
    same_page_tcopy = (PS >= BN) and ((PS % BN) == 0)
    sub_per_page = (PS // BN) if same_page_tcopy else 1
    can_pipe = same_page_tcopy and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1
    d_full_slice = (not kv_pair_in_head_dim) and (D == DP)
    log2e = 1.4426950408889634
    q_scale_value = float(q_scale)
    k_scale_value = float(k_scale)
    v_scale_value = float(v_scale)
    use_q_scale = q_scale_value > 0.0
    use_k_scale = k_scale_value > 0.0
    use_v_scale = v_scale_value > 0.0
    eff_scale = float(softmax_scale) * (k_scale_value if use_k_scale else 1.0) * (q_scale_value if use_q_scale else 1.0)
    eff_scale_log2e = eff_scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    eff_scale_inv_softcap = (eff_scale / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    # Avoid pre-scaling Q into 7-bit bfloat16 before Q @ K^T (~0.4% ULP error per
    # Q element); scale FP32 S_local after T.gemm instead with zero extra HBM traffic.
    pre_scale_q = (
        (kv_ts != "bfloat16") and (not use_q_scale) and (not use_softcap) and (1.0e-3 <= abs(eff_scale_log2e) <= 1.0e3)
    )
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    kv_tile_aligned = ((BN * D * eb) % 1024) == 0
    q_tile_aligned = ((BM * D * eb) % 1024) == 0
    # LayoutInference auto-swizzles staged K/V buffers (2D annotate conflicts with [stages, BN, D]).
    use_swizzle_kv = False
    use_swizzle_q = _can_swizzle_2d(BM, D, kv_ts) and kv_tile_aligned
    use_swizzle_p = same_page_tcopy and _can_swizzle_2d(BM, BN, kv_ts) and kv_tile_aligned and q_tile_aligned
    if use_swizzle_q or use_swizzle_kv or use_swizzle_p:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def rpa_v3_prefill_fwd(
        Q: T.Tensor((TQ, HQ, D), q_ts),
        KVCache: T.Tensor((P, PS, KC, DP), kv_ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        SoftmaxAux: T.Tensor((HQ,), aux_ts),
        O: T.Tensor((TQ, HQ, D), q_ts),
    ):
        with T.Kernel(MAX_Q_BLOCKS, HKV, threads=threads) as (qb_global, kv_head):
            tid = T.get_thread_binding(0)
            # Allocate 2D swizzled tiles first so every tile sits on a 1024B boundary.
            K_shared = T.alloc_shared((BN, D), kv_ts)
            V_shared = T.alloc_shared((BN, D), kv_ts)
            if same_page_tcopy and can_pipe:
                K_rem_shared = T.alloc_shared((BN, D), kv_ts)
                V_rem_shared = T.alloc_shared((BN, D), kv_ts)
            else:
                K_rem_shared = K_shared
                V_rem_shared = V_shared
            Q_shared = T.alloc_shared((BM, D), kv_ts)
            P_shared = T.alloc_shared((BM, BN), kv_ts)
            # [seq_idx, q_tok_lo, context_len, kv_lower, kv_upper,
            #  first_tile, pipe_iters, q_len, q_block_active, q_tok_base,
            #  active_start, active_end, short_iters, has_pipe]
            meta_sh = T.alloc_shared((256,), "int32")
            if not same_page_tcopy:
                TokPage_sh = T.alloc_shared((max(256, BN),), "int32")
                TokOff_sh = T.alloc_shared((max(256, BN),), "int32")
                TokValid_sh = T.alloc_shared((max(256, BN),), "int32")

            S_local = T.alloc_fragment((BM, BN), accum)
            O_local = T.alloc_fragment((BM, D), accum)
            m_local = T.alloc_fragment((BM,), accum)
            row_max = T.alloc_fragment((BM,), accum)
            shift = T.alloc_fragment((BM,), accum)
            alpha = T.alloc_fragment((BM,), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            l_local = T.alloc_fragment((BM,), accum)

            if use_swizzle_kv:
                T.annotate_layout(
                    {
                        K_shared: make_swizzled_layout(K_shared),
                        V_shared: make_swizzled_layout(V_shared),
                    }
                )
            if use_swizzle_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if use_swizzle_p:
                T.annotate_layout({P_shared: make_swizzled_layout(P_shared)})

            if kv_pair_in_head_dim:
                c_k = kv_head
                c_v = kv_head
            else:
                c_k = kv_head * 2
                c_v = c_k + 1

            num_act_v = T.alloc_var("int32")
            act_s_v = T.alloc_var("int32")
            act_e_v = T.alloc_var("int32")
            blk_ok_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            seq_v = T.alloc_var("int32")
            qs_v = T.alloc_var("int32")
            ql_v = T.alloc_var("int32")
            qlo_v = T.alloc_var("int32")
            valid_v = T.alloc_var("int32")
            kvl_v = T.alloc_var("int32")
            ctx_v = T.alloc_var("int32")
            q_max_v = T.alloc_var("int32")
            kv_hi_v = T.alloc_var("int32")
            kv_lo_v = T.alloc_var("int32")
            t_start_v = T.alloc_var("int32")
            t_end_v = T.alloc_var("int32")
            n_it_v = T.alloc_var("int32")
            use_p_v = T.alloc_var("int32")

            if tid == 0:
                num_act_v = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                act_s_v = T.Cast("int32", QueryStartLoc[0])
                act_e_v = T.Cast("int32", QueryStartLoc[num_act_v])
                f_start = act_s_v // BLOCK_Q
                f_end = act_e_v // BLOCK_Q + num_act_v
                blk_ok_v = T.if_then_else((num_act_v > 0) & (qb_global >= f_start) & (qb_global < f_end), 1, 0)

                lo_v = 0
                hi_v = num_act_v
                for _step in T.serial(bsearch_steps):
                    lo_cur = lo_v
                    hi_cur = hi_v
                    mid = (lo_cur + hi_cur) // 2
                    mid_val = T.Cast("int32", QueryStartLoc[T.min(mid, NS)]) // BLOCK_Q + mid
                    go_right = (lo_cur < hi_cur) & (mid_val <= qb_global)
                    go_left = (lo_cur < hi_cur) & (mid_val > qb_global)
                    lo_v = T.if_then_else(go_right, mid + 1, lo_cur)
                    hi_v = T.if_then_else(go_left, mid, hi_cur)
                seq_v = T.min(T.max(0, lo_v - 1), NS - 1)

                qs_v = T.Cast("int32", QueryStartLoc[seq_v])
                ql_v = T.Cast("int32", QueryStartLoc[seq_v + 1]) - qs_v
                qb_local = qb_global - (qs_v // BLOCK_Q + seq_v)
                qlo_v = qb_local * BLOCK_Q
                valid_v = T.if_then_else(
                    (blk_ok_v != 0) & (seq_v < num_act_v) & (qlo_v >= 0) & (qlo_v < ql_v),
                    1,
                    0,
                )

                kvl_v = T.Cast("int32", KVLens[seq_v])
                ctx_v = kvl_v - ql_v
                q_max_v = T.min(qlo_v + BLOCK_Q - 1, T.max(0, ql_v - 1))
                kv_hi_v = T.min(T.min(kvl_v, ctx_v + q_max_v + 1), max_tokens)
                if use_window:
                    kv_lo_v = T.max(0, ctx_v + qlo_v - window + 1)
                else:
                    kv_lo_v = 0

                t_start_v = T.if_then_else((valid_v != 0) & (kv_hi_v > kv_lo_v), kv_lo_v // BN, 0)
                t_end_v = T.if_then_else(
                    (valid_v != 0) & (kv_hi_v > kv_lo_v),
                    T.ceildiv(T.max(0, kv_hi_v), BN),
                    0,
                )
                n_it_v = T.max(0, t_end_v - t_start_v)
                use_p_v = T.if_then_else(n_it_v >= pipe_stages, 1, 0) if can_pipe else 0
                meta_sh[0] = seq_v
                meta_sh[1] = qlo_v
                meta_sh[2] = ctx_v
                meta_sh[3] = kv_lo_v
                meta_sh[4] = kv_hi_v
                meta_sh[5] = t_start_v
                meta_sh[6] = T.if_then_else(use_p_v != 0, n_it_v, 0)
                meta_sh[7] = ql_v
                meta_sh[8] = valid_v
                meta_sh[9] = qs_v + qlo_v
                meta_sh[10] = act_s_v
                meta_sh[11] = act_e_v
                meta_sh[12] = T.if_then_else(use_p_v != 0, 0, n_it_v)
                meta_sh[13] = use_p_v
            T.sync_threads()

            seq_idx = T.alloc_var("int32")
            seq_idx = meta_sh[0]
            q_tok_lo = T.alloc_var("int32")
            q_tok_lo = meta_sh[1]
            context_len = T.alloc_var("int32")
            context_len = meta_sh[2]
            kv_lower = T.alloc_var("int32")
            kv_lower = meta_sh[3]
            kv_upper = T.alloc_var("int32")
            kv_upper = meta_sh[4]
            first_tile = T.alloc_var("int32")
            first_tile = meta_sh[5]
            pipe_iters = T.alloc_var("int32")
            pipe_iters = meta_sh[6]
            q_len = T.alloc_var("int32")
            q_len = meta_sh[7]
            q_block_active = T.alloc_var("int32")
            q_block_active = meta_sh[8]
            q_tok_base = T.alloc_var("int32")
            q_tok_base = meta_sh[9]
            active_start = T.alloc_var("int32")
            active_start = meta_sh[10]
            active_end = T.alloc_var("int32")
            active_end = meta_sh[11]
            short_iters = T.alloc_var("int32")
            short_iters = meta_sh[12]
            has_pipe = T.alloc_var("int32")
            has_pipe = meta_sh[13]
            if not same_page_tcopy:
                page_val = T.alloc_var("int32")

            for idx in T.serial(T.ceildiv(BM * D, threads)):
                flat = idx * threads + tid
                if flat < BM * D:
                    m = flat // D
                    d = flat % D
                    t_z = qb_global * BLOCK_Q + (m // G)
                    h_z = m % G
                    if (m < ACTIVE_ROWS) & (t_z < TQ) & ((t_z < active_start) | (t_z >= active_end)):
                        O[t_z, kv_head * G + h_z, d] = T.Cast(q_ts, 0.0)

            for m, d in T.Parallel(BM, D):
                local_tok = m // G
                local_h = m % G
                q_off = q_tok_lo + local_tok
                q_tok = q_tok_base + local_tok
                qh = kv_head * G + local_h
                row_ok = (q_block_active != 0) & (m < ACTIVE_ROWS) & (q_off < q_len) & (q_tok >= 0) & (q_tok < TQ)
                safe_tok = T.min(T.max(q_tok, 0), TQ - 1)
                safe_qh = T.min(qh, HQ - 1)
                if use_q_scale:
                    q_val = T.if_then_else(row_ok, T.Cast(accum, Q[safe_tok, safe_qh, d]) / q_scale_value, 0.0)
                    Q_shared[m, d] = T.Cast(kv_ts, q_val)
                elif pre_scale_q:
                    Q_shared[m, d] = T.if_then_else(
                        row_ok,
                        T.Cast(kv_ts, T.Cast(accum, Q[safe_tok, safe_qh, d]) * eff_scale_log2e),
                        T.Cast(kv_ts, 0.0),
                    )
                else:
                    Q_shared[m, d] = T.if_then_else(row_ok, T.Cast(kv_ts, Q[safe_tok, safe_qh, d]), T.Cast(kv_ts, 0.0))
            T.sync_threads()

            T.clear(O_local)
            if has_softmax_aux:
                for m in T.Parallel(BM):
                    qh = kv_head * G + (m % G)
                    safe_qh = T.min(qh, HQ - 1)
                    init_sink = (q_block_active != 0) & (m < ACTIVE_ROWS)
                    m_local[m] = T.if_then_else(init_sink, T.Cast(accum, SoftmaxAux[safe_qh]) * log2e, neg_inf)
                    l_local[m] = T.if_then_else(init_sink, 1.0, 0.0)
            else:
                T.fill(m_local, neg_inf)
                T.fill(l_local, 0.0)

            if same_page_tcopy:
                if can_pipe:
                    for _hp in T.serial(has_pipe):
                        for k_iter in T.Pipelined(pipe_iters, num_stages=pipe_stages):
                            tile_idx_p = first_tile + k_iter
                            if PS == BN:
                                lb_p_safe = T.min(T.max(tile_idx_p, 0), PPS - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                                    for j, d in T.Parallel(BN, D):
                                        if kv_pair_in_head_dim:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                        else:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                                elif kv_pair_in_head_dim:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_shared, disable_tma=True)
                                elif d_full_slice:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, :], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, :], V_shared, disable_tma=True)
                                else:
                                    T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_shared, disable_tma=True)
                            else:
                                lb_p = tile_idx_p // sub_per_page
                                off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                lb_p_safe = T.min(T.max(lb_p, 0), PPS - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), P - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                                    for j, d in T.Parallel(BN, D):
                                        if kv_pair_in_head_dim:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                        else:
                                            V_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                                elif kv_pair_in_head_dim:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(
                                        KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                        V_shared,
                                        disable_tma=True,
                                    )
                                elif d_full_slice:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_shared, disable_tma=True)
                                else:
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_shared, disable_tma=True)
                                    T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_shared, disable_tma=True)

                            T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                            tile_base_c = (first_tile + k_iter) * BN
                            for m, j in T.Parallel(BM, BN):
                                kv_pos = tile_base_c + j
                                q_off = q_tok_lo + (m // G)
                                q_pos = context_len + q_off
                                valid = (
                                    (kv_pos >= kv_lower)
                                    & (kv_pos < kv_upper)
                                    & (m < ACTIVE_ROWS)
                                    & (q_off < q_len)
                                    & (kv_pos <= q_pos)
                                )
                                if use_window:
                                    valid = valid & (kv_pos > q_pos - window)
                                if pre_scale_q:
                                    S_local[m, j] = T.if_then_else(valid, S_local[m, j], neg_inf)
                                elif not use_softcap:
                                    S_local[m, j] = T.if_then_else(valid, S_local[m, j] * eff_scale_log2e, neg_inf)
                                else:
                                    s_cap = S_local[m, j] * eff_scale_inv_softcap
                                    z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                    t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                    score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                    S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for m in T.Parallel(BM):
                                m_old = m_local[m]
                                m_new = T.max(m_old, row_max[m])
                                m_local[m] = m_new
                                shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                                shift[m] = shift_v
                                alpha[m] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                            for m, j in T.Parallel(BM, BN):
                                p_val = T.if_then_else(
                                    S_local[m, j] > neg_thresh,
                                    T.exp2(S_local[m, j] - shift[m]),
                                    0.0,
                                )
                                S_local[m, j] = p_val
                                P_shared[m, j] = T.Cast(kv_ts, p_val)
                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for m in T.Parallel(BM):
                                l_local[m] = l_local[m] * alpha[m] + row_sum[m]
                            for m, d in T.Parallel(BM, D):
                                O_local[m, d] = O_local[m, d] * alpha[m]
                            T.sync_threads()
                            T.gemm(P_shared, V_shared, O_local)
                    T.sync_threads()

                for k_iter in T.serial(short_iters):
                    tile_idx = first_tile + k_iter
                    tile_base = tile_idx * BN
                    if PS == BN:
                        lb = tile_idx
                        lb_safe = T.min(T.max(lb, 0), PPS - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), P - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_k, d]
                            for j, d in T.Parallel(BN, D):
                                if kv_pair_in_head_dim:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, D + d]
                                else:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), j, c_v, d]
                        elif kv_pair_in_head_dim:
                            T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, D : 2 * D], V_rem_shared, disable_tma=True)
                        elif d_full_slice:
                            T.copy(KVCache[phys_p, 0:BN, c_k, :], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, :], V_rem_shared, disable_tma=True)
                        else:
                            T.copy(KVCache[phys_p, 0:BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, 0:BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                    else:
                        lb = tile_idx // sub_per_page
                        off_p = (tile_idx - lb * sub_per_page) * BN
                        lb_safe = T.min(T.max(lb, 0), PPS - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), P - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_k, d]
                            for j, d in T.Parallel(BN, D):
                                if kv_pair_in_head_dim:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, D + d]
                                else:
                                    V_rem_shared[j, d] = KVCache[T.Cast("int64", phys_p), off_p + j, c_v, d]
                        elif kv_pair_in_head_dim:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(
                                KVCache[phys_p, off_p : off_p + BN, c_v, D : 2 * D],
                                V_rem_shared,
                                disable_tma=True,
                            )
                        elif d_full_slice:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, :], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, :], V_rem_shared, disable_tma=True)
                        else:
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_k, 0:D], K_rem_shared, disable_tma=True)
                            T.copy(KVCache[phys_p, off_p : off_p + BN, c_v, 0:D], V_rem_shared, disable_tma=True)
                    T.sync_threads()

                    T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                    p_ok = (lb >= 0) & (lb < PPS) & (raw_p >= 0) & (raw_p < P)
                    for m, j in T.Parallel(BM, BN):
                        kv_pos = tile_base + j
                        q_off = q_tok_lo + (m // G)
                        q_pos = context_len + q_off
                        valid = (
                            p_ok
                            & (kv_pos >= kv_lower)
                            & (kv_pos < kv_upper)
                            & (m < ACTIVE_ROWS)
                            & (q_off < q_len)
                            & (kv_pos <= q_pos)
                        )
                        if use_window:
                            valid = valid & (kv_pos > q_pos - window)
                        if pre_scale_q:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j], neg_inf)
                        elif not use_softcap:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j] * eff_scale_log2e, neg_inf)
                        else:
                            s_cap = S_local[m, j] * eff_scale_inv_softcap
                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for m in T.Parallel(BM):
                        m_old = m_local[m]
                        m_new = T.max(m_old, row_max[m])
                        m_local[m] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[m] = shift_v
                        alpha[m] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for m, j in T.Parallel(BM, BN):
                        p_val = T.if_then_else(
                            S_local[m, j] > neg_thresh,
                            T.exp2(S_local[m, j] - shift[m]),
                            0.0,
                        )
                        S_local[m, j] = p_val
                        P_shared[m, j] = T.Cast(kv_ts, p_val)
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for m in T.Parallel(BM):
                        l_local[m] = l_local[m] * alpha[m] + row_sum[m]
                    for m, d in T.Parallel(BM, D):
                        O_local[m, d] = O_local[m, d] * alpha[m]
                    T.sync_threads()
                    T.gemm(P_shared, V_rem_shared, O_local)
                    T.sync_threads()
            else:
                for k_iter in T.serial(short_iters):
                    tile_base = (first_tile + k_iter) * BN
                    for idx in T.serial(bn_iters):
                        j = idx * threads + tid
                        if j < BN:
                            kv_pos = tile_base + j
                            lp = kv_pos // PS
                            TokPage_sh[j] = 0
                            TokOff_sh[j] = 0
                            TokValid_sh[j] = 0
                            if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lp >= 0) & (lp < PPS):
                                page_val = T.Cast("int32", BlockTables[seq_idx, lp])
                                if (page_val >= 0) & (page_val < P):
                                    TokPage_sh[j] = page_val
                                    TokOff_sh[j] = kv_pos - lp * PS
                                    TokValid_sh[j] = 1
                    T.sync_threads()

                    for j, d in T.Parallel(BN, D):
                        off = TokOff_sh[j]
                        ok = TokValid_sh[j] != 0
                        if use_int64_cache_idx:
                            p_idx = T.Cast("int64", TokPage_sh[j])
                            if kv_pair_in_head_dim:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0))
                            else:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                        else:
                            p_idx = TokPage_sh[j]
                            if kv_pair_in_head_dim:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, D + d], T.Cast(kv_ts, 0.0))
                            else:
                                K_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_k, d], T.Cast(kv_ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, KVCache[p_idx, off, c_v, d], T.Cast(kv_ts, 0.0))
                    T.sync_threads()

                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                    for m, j in T.Parallel(BM, BN):
                        kv_pos = tile_base + j
                        q_off = q_tok_lo + (m // G)
                        q_pos = context_len + q_off
                        valid = (TokValid_sh[j] != 0) & (m < ACTIVE_ROWS) & (q_off < q_len) & (kv_pos <= q_pos)
                        if use_window:
                            valid = valid & (kv_pos > q_pos - window)
                        if pre_scale_q:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j], neg_inf)
                        elif not use_softcap:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j] * eff_scale_log2e, neg_inf)
                        else:
                            s_cap = S_local[m, j] * eff_scale_inv_softcap
                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for m in T.Parallel(BM):
                        m_old = m_local[m]
                        m_new = T.max(m_old, row_max[m])
                        m_local[m] = m_new
                        shift_v = T.if_then_else(m_new > neg_thresh, m_new, 0.0)
                        shift[m] = shift_v
                        alpha[m] = T.if_then_else(m_old > neg_thresh, T.exp2(m_old - shift_v), 0.0)
                    for m, j in T.Parallel(BM, BN):
                        p_val = T.if_then_else(
                            S_local[m, j] > neg_thresh,
                            T.exp2(S_local[m, j] - shift[m]),
                            0.0,
                        )
                        S_local[m, j] = p_val
                        P_shared[m, j] = T.Cast(kv_ts, p_val)
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for m in T.Parallel(BM):
                        l_local[m] = l_local[m] * alpha[m] + row_sum[m]
                    for m, d in T.Parallel(BM, D):
                        O_local[m, d] = O_local[m, d] * alpha[m]
                    T.sync_threads()
                    T.gemm(P_shared, V_shared, O_local)
                    T.sync_threads()

            for m, d in T.Parallel(BM, D):
                local_tok = m // G
                local_h = m % G
                q_off = q_tok_lo + local_tok
                q_tok = q_tok_base + local_tok
                qh = kv_head * G + local_h
                if (q_block_active != 0) & (m < ACTIVE_ROWS) & (q_off < q_len) & (q_tok >= 0) & (q_tok < TQ):
                    inv_l = T.if_then_else(l_local[m] > 0.0, 1.0 / T.max(l_local[m], 1.0e-30), 0.0)
                    out_val = O_local[m, d] * inv_l
                    if use_v_scale:
                        out_val = out_val * v_scale_value
                    O[q_tok, qh, d] = T.Cast(q_ts, out_val)

    return rpa_v3_prefill_fwd


def make_rpa_v3_fallback_prim_func(
    *,
    total_tokens: int,
    max_num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    page_size: int,
    pages_per_seq: int,
    kv_groups: int,
    kv_packing: int,
    head_dim_padded: int,
    kv_pair_in_head_dim: bool,
    block_k: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    has_softmax_aux: bool,
    q_dtype,
    kv_dtype,
    aux_dtype,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build fallback RPA v3 attention for tiny / non-16-divisible ``head_dim``."""
    _ = num_stages, num_pages
    q_ts = _dtype_str(q_dtype)
    kv_ts = _dtype_str(kv_dtype)
    aux_ts = _dtype_str(aux_dtype)
    accum = "float32"
    HQ, HKV, D = int(num_q_heads), int(num_kv_heads), int(head_dim)
    PS, PPS, KG, KP, DP, BK = (
        int(page_size),
        int(pages_per_seq),
        int(kv_groups),
        int(kv_packing),
        int(head_dim_padded),
        int(block_k),
    )
    TQ = tilelang_dynamic("TQ", "int32")
    P = tilelang_dynamic("P", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    max_tokens = PPS * PS
    q_heads_per_kv = HQ // HKV
    bsearch_steps = 16 if int(max_num_seqs) <= 32768 else max(1, int(max_num_seqs).bit_length())
    bk_iters = (BK + threads - 1) // threads
    d_iters = (D + threads - 1) // threads
    bkd_total = BK * D
    bkd_iters = (bkd_total + threads - 1) // threads
    log2e = 1.4426950408889634
    q_scale_value = float(q_scale)
    k_scale_value = float(k_scale)
    v_scale_value = float(v_scale)
    use_q_scale = q_scale_value > 0.0
    use_k_scale = k_scale_value > 0.0
    use_v_scale = v_scale_value > 0.0
    eff_scale = float(softmax_scale) * (k_scale_value if use_k_scale else 1.0) * (q_scale_value if use_q_scale else 1.0)
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def rpa_v3_fallback_fwd(
        Q: T.Tensor((TQ, HQ, D), q_ts),
        KVCache: T.Tensor((P, PS, KG, KP, DP), kv_ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, PPS), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        Distribution: T.Tensor((3,), "int32"),
        SoftmaxAux: T.Tensor((HQ,), aux_ts),
        O: T.Tensor((TQ, HQ, D), q_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                hx = bx
                qx = by
            tid = T.get_thread_binding(0)
            Q_sh = T.alloc_shared((D,), accum)
            K_shared = T.alloc_shared((BK, D), kv_ts)
            V_shared = T.alloc_shared((BK, D), kv_ts)
            S_sh = T.alloc_shared((BK,), accum)
            P_sh = T.alloc_shared((BK,), accum)
            O_sh = T.alloc_shared((D,), accum)
            # [seq_idx, q_offset, context_len, kv_lower, kv_upper,
            #  first_tile, num_iters, tok_in_bounds, tok_valid, q_start]
            meta_sh = T.alloc_shared((10,), "int32")
            TokPage_sh = T.alloc_shared((BK,), "int32")
            TokOff_sh = T.alloc_shared((BK,), "int32")
            TokValid_sh = T.alloc_shared((BK,), "int32")
            m_sh = T.alloc_shared((1,), accum)
            l_sh = T.alloc_shared((1,), accum)
            m_new_sh = T.alloc_shared((1,), accum)
            shift_sh = T.alloc_shared((1,), accum)
            alpha_sh = T.alloc_shared((1,), accum)
            row_max_sh = T.alloc_shared((1,), accum)
            row_sum_sh = T.alloc_shared((1,), accum)

            kv_head = hx // q_heads_per_kv
            if kv_pair_in_head_dim:
                g_k = kv_head // KP
                l_k = kv_head - g_k * KP
                g_v = g_k
                l_v = l_k
            else:
                c_k = kv_head * 2
                c_v = c_k + 1
                g_k = c_k // KP
                l_k = c_k - g_k * KP
                g_v = c_v // KP
                l_v = c_v - g_v * KP

            num_active = T.alloc_var("int32")
            seq_idx_v = T.alloc_var("int32")
            lo_v = T.alloc_var("int32")
            hi_v = T.alloc_var("int32")
            q_start_v = T.alloc_var("int32")
            q_len_v = T.alloc_var("int32")
            q_off_v = T.alloc_var("int32")
            kv_len_v = T.alloc_var("int32")
            ctx_len_v = T.alloc_var("int32")
            q_pos_v = T.alloc_var("int32")
            kv_lo_v = T.alloc_var("int32")
            kv_hi_v = T.alloc_var("int32")
            tok_in_v = T.alloc_var("int32")
            tok_valid_v = T.alloc_var("int32")
            first_tile_v = T.alloc_var("int32")
            end_tile_v = T.alloc_var("int32")

            if tid == 0:
                num_active = T.min(T.max(T.Cast("int32", Distribution[2]), 0), NS)
                active_start = T.Cast("int32", QueryStartLoc[0])
                active_end = T.Cast("int32", QueryStartLoc[num_active])
                tok_in_v = T.if_then_else((num_active > 0) & (qx >= active_start) & (qx < active_end), 1, 0)

                qx_safe = T.min(qx, NS - 1)
                fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                if (qx < num_active) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                    seq_idx_v = qx
                else:
                    lo_v = 0
                    hi_v = num_active
                    for _step in T.serial(bsearch_steps):
                        mid = (lo_v + hi_v) // 2
                        val = T.Cast("int32", QueryStartLoc[T.min(mid, NS)])
                        go_right = (lo_v < hi_v) & (val <= qx)
                        go_left = (lo_v < hi_v) & (val > qx)
                        lo_v = T.if_then_else(go_right, mid + 1, lo_v)
                        hi_v = T.if_then_else(go_left, mid, hi_v)
                    seq_idx_v = T.min(T.max(0, lo_v - 1), NS - 1)

                q_start_v = T.Cast("int32", QueryStartLoc[seq_idx_v])
                q_len_v = T.Cast("int32", QueryStartLoc[seq_idx_v + 1]) - q_start_v
                q_off_v = qx - q_start_v
                kv_len_v = T.Cast("int32", KVLens[seq_idx_v])
                ctx_len_v = kv_len_v - q_len_v
                q_pos_v = ctx_len_v + q_off_v

                kv_hi_v = T.min(T.min(kv_len_v, q_pos_v + 1), max_tokens)
                if use_window:
                    kv_lo_v = T.max(0, q_pos_v - window + 1)
                else:
                    kv_lo_v = 0

                tok_valid_v = T.if_then_else(
                    (tok_in_v != 0)
                    & (seq_idx_v < num_active)
                    & (q_off_v >= 0)
                    & (q_off_v < q_len_v)
                    & (kv_hi_v > kv_lo_v),
                    1,
                    0,
                )
                first_tile_v = T.if_then_else(tok_valid_v != 0, kv_lo_v // BK, 0)
                end_tile_v = T.if_then_else(tok_valid_v != 0, T.ceildiv(T.max(0, kv_hi_v), BK), 0)

                meta_sh[0] = seq_idx_v
                meta_sh[1] = q_off_v
                meta_sh[2] = ctx_len_v
                meta_sh[3] = kv_lo_v
                meta_sh[4] = kv_hi_v
                meta_sh[5] = first_tile_v
                meta_sh[6] = T.max(0, end_tile_v - first_tile_v)
                meta_sh[7] = tok_in_v
                meta_sh[8] = tok_valid_v
                meta_sh[9] = q_start_v

                if has_softmax_aux:
                    m_sh[0] = T.if_then_else(tok_in_v != 0, T.Cast(accum, SoftmaxAux[hx]) * log2e, neg_inf)
                    l_sh[0] = T.if_then_else(tok_in_v != 0, 1.0, 0.0)
                else:
                    m_sh[0] = neg_inf
                    l_sh[0] = 0.0
            T.sync_threads()

            seq_idx = T.alloc_var("int32")
            seq_idx = meta_sh[0]
            kv_lower = T.alloc_var("int32")
            kv_lower = meta_sh[3]
            kv_upper = T.alloc_var("int32")
            kv_upper = meta_sh[4]
            first_tile = T.alloc_var("int32")
            first_tile = meta_sh[5]
            n_iters = T.alloc_var("int32")
            n_iters = meta_sh[6]
            tok_in_bounds = T.alloc_var("int32")
            tok_in_bounds = meta_sh[7]
            tok_valid = T.alloc_var("int32")
            tok_valid = meta_sh[8]
            page_val = T.alloc_var("int32")

            for idx in T.serial(d_iters):
                d = idx * threads + tid
                if d < D:
                    q_val = T.if_then_else(tok_valid != 0, T.Cast(accum, Q[qx, hx, d]), 0.0)
                    if use_q_scale:
                        q_val = q_val / q_scale_value
                    Q_sh[d] = q_val
                    O_sh[d] = 0.0
            T.sync_threads()

            for k_iter in T.serial(n_iters):
                tile_base = (first_tile + k_iter) * BK
                for idx in T.serial(bk_iters):
                    i = idx * threads + tid
                    if i < BK:
                        kv_pos = tile_base + i
                        lp = kv_pos // PS
                        TokPage_sh[i] = 0
                        TokOff_sh[i] = 0
                        TokValid_sh[i] = 0
                        if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lp >= 0) & (lp < PPS):
                            page_val = T.Cast("int32", BlockTables[seq_idx, lp])
                            if (page_val >= 0) & (page_val < P):
                                TokPage_sh[i] = page_val
                                TokOff_sh[i] = kv_pos - lp * PS
                                TokValid_sh[i] = 1
                T.sync_threads()

                for idx in T.serial(bkd_iters):
                    flat = idx * threads + tid
                    if flat < bkd_total:
                        i = flat // D
                        d = flat - i * D
                        p = T.Cast("int64", TokPage_sh[i])
                        off = TokOff_sh[i]
                        ok = TokValid_sh[i] != 0
                        if kv_pair_in_head_dim:
                            K_shared[i, d] = T.if_then_else(ok, KVCache[p, off, g_k, l_k, d], T.Cast(kv_ts, 0.0))
                            V_shared[i, d] = T.if_then_else(ok, KVCache[p, off, g_v, l_v, D + d], T.Cast(kv_ts, 0.0))
                        else:
                            K_shared[i, d] = T.if_then_else(ok, KVCache[p, off, g_k, l_k, d], T.Cast(kv_ts, 0.0))
                            V_shared[i, d] = T.if_then_else(ok, KVCache[p, off, g_v, l_v, d], T.Cast(kv_ts, 0.0))
                T.sync_threads()

                for idx in T.serial(bk_iters):
                    i = idx * threads + tid
                    if i < BK:
                        S_sh[i] = 0.0
                        for d in T.serial(D):
                            S_sh[i] = S_sh[i] + Q_sh[d] * T.Cast(accum, K_shared[i, d])
                        S_sh[i] = S_sh[i] * eff_scale
                        if use_softcap:
                            s_cap = S_sh[i] * inv_softcap
                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                            S_sh[i] = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                        S_sh[i] = T.if_then_else(TokValid_sh[i] != 0, S_sh[i] * log2e, neg_inf)
                T.sync_threads()

                if tid == 0:
                    row_max_sh[0] = neg_inf
                    for i in T.serial(BK):
                        row_max_sh[0] = T.max(row_max_sh[0], S_sh[i])
                    m_new_sh[0] = T.max(m_sh[0], row_max_sh[0])
                    shift_sh[0] = T.if_then_else(m_new_sh[0] > neg_thresh, m_new_sh[0], 0.0)
                    alpha_sh[0] = T.if_then_else(m_sh[0] > neg_thresh, T.exp2(m_sh[0] - shift_sh[0]), 0.0)
                    row_sum_sh[0] = 0.0
                    for i in T.serial(BK):
                        P_sh[i] = T.if_then_else(S_sh[i] > neg_thresh, T.exp2(S_sh[i] - shift_sh[0]), 0.0)
                        row_sum_sh[0] = row_sum_sh[0] + P_sh[i]
                    l_sh[0] = l_sh[0] * alpha_sh[0] + row_sum_sh[0]
                    m_sh[0] = m_new_sh[0]
                T.sync_threads()

                for idx in T.serial(d_iters):
                    d = idx * threads + tid
                    if d < D:
                        O_sh[d] = O_sh[d] * alpha_sh[0]
                        for i in T.serial(BK):
                            O_sh[d] = O_sh[d] + P_sh[i] * T.Cast(accum, V_shared[i, d])
                T.sync_threads()

            inv_l = T.if_then_else(l_sh[0] > 0.0, 1.0 / T.max(l_sh[0], 1.0e-30), 0.0)
            for idx in T.serial(d_iters):
                d = idx * threads + tid
                if d < D:
                    out_val = T.if_then_else(tok_in_bounds != 0, O_sh[d] * inv_l, 0.0)
                    if use_v_scale:
                        out_val = out_val * v_scale_value
                    O[qx, hx, d] = T.Cast(q_ts, out_val)

    return rpa_v3_fallback_fwd


# Backwards-compatible alias retained for external imports.
make_rpa_v3_prim_func = make_rpa_v3_fallback_prim_func
