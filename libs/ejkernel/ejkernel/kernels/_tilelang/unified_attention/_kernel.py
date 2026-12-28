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

"""TileLang kernels for unified paged causal attention (decode + prefill).

Provides four dynamic-shape ``@T.prim_func`` factories targeting NVIDIA
Hopper/Blackwell (SM90/SM100/SM103) GPUs with ``tilelang_dynamic`` on
``(TOTAL_TOKENS, NS, NS_PLUS_1, NB, SPLIT)`` so one compiled cubin serves all
eSurge token buckets:

1. :func:`make_unified_grouped_gqa_prim_func`:
   Grouped-head Tensor-Core decode / mixed paged attention with adaptive Split-K.
   Packs all query heads of a KV group into one ``T.gemm`` tile with zero wasted
   padding heads (e.g. ``BH=16, BN=32, threads=64`` for ``q_heads_per_kv=16``,
   hitting 4 CTAs/SM at ``53.5 KiB`` SMEM on B300 with ``stages=2``) so ``K``
   and ``V`` pages are read **once per KV head**. When ``block_size % block_n == 0``
   and KV cache elements fit in int32, splits interior full tiles into an
   unmasked, branch-free ``T.Pipelined`` loop using 128-bit ``cp.async``
   (``T.copy(..., disable_tma=True)``) into swizzled SMEM with pre-scaled
   ``Q_shared``, ZERO global reads in the consumer stage, explicit
   ``T.sync_threads()`` before ``P @ V``, and a masked Tensor-Core ``T.serial``
   handler (``K_rem_shared``/``V_rem_shared`` with 128-bit ``T.copy`` +
   ``T.gemm``) for leading/trailing boundary or short-split tiles (so
   ``T.Pipelined`` never enters with ``n_iters < pipe_stages`` and no tile ever
   falls back to scalar loops).
2. :func:`make_unified_splitk_combine_prim_func`:
   Fused base-2 log-sum-exp combine kernel with fp32 register accumulation,
   uniform zero-weight split skipping, and dynamic ``(TOTAL_TOKENS, SPLIT)``.
3. :func:`make_unified_prefill_prim_func`:
   Blocked Tensor-Core prefill kernel packing ``BM = 64`` ``(q_tokens, q_heads)``
   rows per CTA per KV head with ``T.Pipelined`` 128-bit ``cp.async``
   (``disable_tma=True``) when ``block_size % block_n == 0``, O(log NS) binary
   search, causal and sliding-window block skipping, and O(1) padding zeroing.
4. :func:`make_unified_fallback_prim_func`:
   Clean 1D-SMEM fallback for tiny or non-16-divisible ``head_dim`` shapes used
   in unit tests, retaining dynamic shapes, O(log NS) binary search, and early
   exit at ``kv_len``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local annotations cleanly.
"""

import jax.numpy as jnp
import tilelang.language as T

from ejkernel.callib._tilelang_ffi import tilelang_dynamic


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype.

    Args:
        dtype: Any dtype specifier accepted by ``jnp.dtype``.

    Returns:
        One of ``"float16"``, ``"bfloat16"``, or ``"float32"``.

    Raises:
        TypeError: If ``dtype`` is not one of the three supported types.
    """
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for unified_attention: {dtype}")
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
    dtype,
) -> int:
    """Resolve ``BH`` for grouped-head Tensor-Core decode.

    Ensures:
    - All query heads per KV head (up to 64) pack into one ``T.gemm`` tile with
      zero wasted padding heads (e.g. ``BH=16`` for ``q_heads_per_kv=16`` and
      ``BN=32`` using ``threads=64``).
    - Every 2D SMEM tile (``Q_shared``, ``P_shared``) is ``>= 1024`` bytes on SM100.
    """
    elem_bytes = int(jnp.dtype(dtype).itemsize)
    q_heads_per_kv = int(num_q_heads) // int(num_kv_heads)
    bh = min(64, max(16, _next_pow2(q_heads_per_kv)))
    if bh * int(head_dim) * elem_bytes < 1024:
        min_bh_d = (1024 + int(head_dim) * elem_bytes - 1) // (int(head_dim) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_d))
    if bh * int(block_n) * elem_bytes < 1024:
        min_bh_n = (1024 + int(block_n) * elem_bytes - 1) // (int(block_n) * elem_bytes)
        bh = max(bh, _next_pow2(min_bh_n))
    return min(64, bh)


def make_unified_grouped_gqa_prim_func(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_n: int,
    num_splits: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    block_h: int | None = None,
    num_stages: int = 3,
    threads: int = 128,
):
    """Build grouped-head Tensor-Core paged attention with optional Split-K.

    Grid:
    - ``is_splitk == False``: ``(HKV * HEAD_GROUPS, TOTAL_TOKENS)`` (swapped when
      ``total_tokens > 65535``).
    - ``is_splitk == True``: ``(HKV * HEAD_GROUPS, SPLIT, TOTAL_TOKENS)`` so peer
      KV heads co-read shared 16 KB DRAM rows simultaneously and sibling splits
      coalesce ``O_partial`` writes in L2 (swapped to ``(TOTAL_TOKENS,
      HKV * HEAD_GROUPS, SPLIT)`` when ``total_tokens > 65535``).

    When ``block_size % block_n == 0`` and KV cache elements fit in int32,
    interior full tiles run in a branch-free ``T.Pipelined`` loop with 128-bit
    ``cp.async`` (``T.copy(..., disable_tma=True)``), zero global reads in the
    consumer stage, and explicit ``T.sync_threads()`` before ``P @ V``. Boundary
    and short-split tiles (``n_full < pipe_stages``) execute in a masked
    Tensor-Core ``T.serial`` loop using ``K_rem_shared``/``V_rem_shared`` with
    128-bit ``T.copy`` + ``T.gemm`` so ``T.Pipelined`` never enters with fewer
    iterations than stages and no tile ever degrades to scalar execution.
    """
    ts = _dtype_str(dtype)
    eb = _elem_bytes(ts)
    accum = "float32"
    HQ, HKV, BS, MB, D, BN, QQ = (
        int(num_q_heads),
        int(num_kv_heads),
        int(block_size),
        int(max_blocks_per_seq),
        int(head_dim),
        int(block_n),
        int(qq_dim),
    )
    is_splitk = max(1, int(num_splits)) > 1
    TQ = tilelang_dynamic("TOTAL_TOKENS", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    NB = tilelang_dynamic("NB", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32") if is_splitk else 1

    max_tokens = MB * BS
    q_heads_per_kv = HQ // HKV
    BH = (
        resolve_grouped_block_h(
            num_q_heads=HQ,
            num_kv_heads=HKV,
            block_n=BN,
            head_dim=D,
            dtype=dtype,
        )
        if block_h is None
        else int(block_h)
    )
    HEAD_GROUPS = (q_heads_per_kv + BH - 1) // BH
    num_hkv_groups = HKV * HEAD_GROUPS
    swap_grid = int(total_tokens) > 65535
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    bn_iters = (BN + threads - 1) // threads
    bh_iters = (BH + threads - 1) // threads
    use_int64_cache_idx = (int(num_blocks) * BS * HKV * D) >= 2_000_000_000
    same_page_tcopy = (BS >= BN) and ((BS % BN) == 0)
    sub_per_page = (BS // BN) if same_page_tcopy else 1
    can_pipe = same_page_tcopy and (not has_qq_bias) and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    scale_log2e = scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    pre_scale_q = (not has_alibi) and (not has_qq_bias) and (not use_softcap) and (1.0e-3 <= abs(scale_log2e) <= 1.0e3)
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    kv_tile_aligned = ((BN * D * eb) % 1024) == 0
    q_tile_aligned = ((BH * D * eb) % 1024) == 0
    # LayoutInference auto-swizzles staged K/V buffers (2D annotate conflicts with [stages, BN, D]).
    use_swizzle_kv = False
    use_swizzle_q = _can_swizzle_2d(BH, D, ts) and kv_tile_aligned
    use_swizzle_p = same_page_tcopy and _can_swizzle_2d(BH, BN, ts) and kv_tile_aligned and q_tile_aligned
    if use_swizzle_q or use_swizzle_kv or use_swizzle_p:
        from tilelang.layout import make_swizzled_layout

    if not is_splitk:
        grid_x = TQ if swap_grid else num_hkv_groups
        grid_y = num_hkv_groups if swap_grid else TQ

        @T.prim_func
        def unified_grouped_gqa_single(
            Q: T.Tensor((TQ, HQ, D), ts),
            KCache: T.Tensor((NB, BS, HKV, D), ts),
            VCache: T.Tensor((NB, BS, HKV, D), ts),
            KVLens: T.Tensor((NS,), "int32"),
            BlockTables: T.Tensor((NS, MB), "int32"),
            QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
            AlibiSlopes: T.Tensor((HQ,), ts),
            QQBias: T.Tensor((QQ, QQ), ts),
            SoftmaxAux: T.Tensor((HQ,), ts),
            O: T.Tensor((TQ, HQ, D), ts),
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
                # Dedicated K_rem_shared/V_rem_shared (16 KiB at BN=32, D=128, bf16) keep
                # boundary and short-split tiles 100% Tensor-Core while fitting 4 CTAs/SM
                # on 227 KiB B300 SMEM at stages=2 (53.5 KiB total).
                K_shared = T.alloc_shared((BN, D), ts)
                V_shared = T.alloc_shared((BN, D), ts)
                if same_page_tcopy and can_pipe:
                    K_rem_shared = T.alloc_shared((BN, D), ts)
                    V_rem_shared = T.alloc_shared((BN, D), ts)
                else:
                    K_rem_shared = K_shared
                    V_rem_shared = V_shared
                Q_shared = T.alloc_shared((BH, D), ts)
                P_shared = T.alloc_shared((BH, BN), ts)
                # [seq_idx, q_offset, context_len, kv_lower, kv_upper,
                #  pipe_start, pipe_iters, tok_in_bounds, tok_valid, has_work,
                #  lead_start, lead_iters, trail_start, rem_iters, has_pipe]
                meta_sh = T.alloc_shared((16,), "int32")
                if has_alibi:
                    Alibi_sh = T.alloc_shared((BH,), accum)
                if not same_page_tcopy:
                    TokPage_sh = T.alloc_shared((BN,), "int32")
                    TokOff_sh = T.alloc_shared((BN,), "int32")
                    TokValid_sh = T.alloc_shared((BN,), "int32")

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
                    active_start = T.Cast("int32", QueryStartLoc[0])
                    active_end = T.Cast("int32", QueryStartLoc[NS])
                    in_bnd_v = T.if_then_else((qx >= active_start) & (qx < active_end), 1, 0)

                    qx_safe = T.min(qx, NS - 1)
                    fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                    fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                    if (qx < NS) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                        seq_v = qx
                    else:
                        lo_v = 0
                        hi_v = NS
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
                        (in_bnd_v != 0) & (qoff_v >= 0) & (qoff_v < ql_v) & (kv_hi_v > kv_lo_v),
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
                if has_qq_bias:
                    q_offset = T.alloc_var("int32")
                    q_offset = meta_sh[1]
                if has_alibi or has_qq_bias:
                    context_len = T.alloc_var("int32")
                    context_len = meta_sh[2]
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
                        if pre_scale_q:
                            Q_shared[h, d] = T.if_then_else(
                                h_ok,
                                T.Cast(ts, T.Cast(accum, Q[qx, safe_qh, d]) * scale_log2e),
                                T.Cast(ts, 0.0),
                            )
                        else:
                            Q_shared[h, d] = T.if_then_else(h_ok, Q[qx, safe_qh, d], T.Cast(ts, 0.0))

                if has_alibi:
                    for idx in T.serial(bh_iters):
                        h = idx * threads + tid
                        if h < BH:
                            qh = q_head_base + h
                            safe_qh = T.min(qh, HQ - 1)
                            Alibi_sh[h] = T.if_then_else(
                                (qh < q_head_limit) & (qh < HQ),
                                T.Cast(accum, AlibiSlopes[safe_qh]),
                                0.0,
                            )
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
                                if BS == BN:
                                    lb_p_safe = T.min(T.max(tile_idx_p, 0), MB - 1)
                                    phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                    if use_int64_cache_idx:
                                        for j, d in T.Parallel(BN, D):
                                            K_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                                        for j, d in T.Parallel(BN, D):
                                            V_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                                    else:
                                        T.copy(KCache[phys_p, 0:BN, kv_head, :], K_shared, disable_tma=True)
                                        T.copy(VCache[phys_p, 0:BN, kv_head, :], V_shared, disable_tma=True)
                                else:
                                    lb_p = tile_idx_p // sub_per_page
                                    off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                    lb_p_safe = T.min(T.max(lb_p, 0), MB - 1)
                                    phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                    if use_int64_cache_idx:
                                        for j, d in T.Parallel(BN, D):
                                            K_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                        for j, d in T.Parallel(BN, D):
                                            V_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                    else:
                                        T.copy(
                                            KCache[phys_p, off_p : off_p + BN, kv_head, :], K_shared, disable_tma=True
                                        )
                                        T.copy(
                                            VCache[phys_p, off_p : off_p + BN, kv_head, :], V_shared, disable_tma=True
                                        )

                                T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                                if not pre_scale_q:
                                    tile_base_c = (pipe_start + k_iter) * BN
                                    for h, j in T.Parallel(BH, BN):
                                        if has_alibi or use_softcap:
                                            score = S_local[h, j] * scale
                                            if has_alibi:
                                                kv_pos = tile_base_c + j
                                                score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                                            if use_softcap:
                                                s_cap = score * inv_softcap
                                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                            S_local[h, j] = score * log2e
                                        else:
                                            S_local[h, j] = S_local[h, j] * scale_log2e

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
                                    P_shared[h, j] = T.Cast(ts, p_val)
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
                        if BS == BN:
                            lb = tile_idx
                            lb_safe = T.min(T.max(lb, 0), MB - 1)
                            raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                            phys_p = T.min(T.max(raw_p, 0), NB - 1)
                            if use_int64_cache_idx:
                                for j, d in T.Parallel(BN, D):
                                    K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                                for j, d in T.Parallel(BN, D):
                                    V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                            else:
                                T.copy(KCache[phys_p, 0:BN, kv_head, :], K_rem_shared, disable_tma=True)
                                T.copy(VCache[phys_p, 0:BN, kv_head, :], V_rem_shared, disable_tma=True)
                        else:
                            lb = tile_idx // sub_per_page
                            off_p = (tile_idx - lb * sub_per_page) * BN
                            lb_safe = T.min(T.max(lb, 0), MB - 1)
                            raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                            phys_p = T.min(T.max(raw_p, 0), NB - 1)
                            if use_int64_cache_idx:
                                for j, d in T.Parallel(BN, D):
                                    K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                for j, d in T.Parallel(BN, D):
                                    V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                            else:
                                T.copy(KCache[phys_p, off_p : off_p + BN, kv_head, :], K_rem_shared, disable_tma=True)
                                T.copy(VCache[phys_p, off_p : off_p + BN, kv_head, :], V_rem_shared, disable_tma=True)
                        T.sync_threads()

                        T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                        p_ok = (lb >= 0) & (lb < MB) & (raw_p >= 0) & (raw_p < NB)
                        for h, j in T.Parallel(BH, BN):
                            kv_pos = tile_base + j
                            qh = q_head_base + h
                            valid = p_ok & (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (qh < q_head_limit) & (qh < HQ)
                            if pre_scale_q:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                            elif has_alibi or has_qq_bias or use_softcap:
                                score = S_local[h, j] * scale
                                if has_alibi:
                                    score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                                if has_qq_bias:
                                    key_rel_q = kv_pos - context_len
                                    row_safe = T.min(T.max(q_offset, 0), QQ - 1)
                                    key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                    qq_valid = (q_offset >= 0) & (q_offset < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                    score = score + T.if_then_else(
                                        qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0
                                    )
                                if use_softcap:
                                    s_cap = score * inv_softcap
                                    z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                    t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                    score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)
                            else:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j] * scale_log2e, neg_inf)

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
                            P_shared[h, j] = T.Cast(ts, p_val)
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
                                lb = kv_pos // BS
                                TokPage_sh[j] = 0
                                TokOff_sh[j] = 0
                                TokValid_sh[j] = 0
                                if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lb >= 0) & (lb < MB):
                                    page_val = T.Cast("int32", BlockTables[seq_idx, lb])
                                    if (page_val >= 0) & (page_val < NB):
                                        TokPage_sh[j] = page_val
                                        TokOff_sh[j] = kv_pos - lb * BS
                                        TokValid_sh[j] = 1
                        T.sync_threads()

                        for j, d in T.Parallel(BN, D):
                            off = TokOff_sh[j]
                            ok = TokValid_sh[j] != 0
                            if use_int64_cache_idx:
                                p_idx = T.Cast("int64", TokPage_sh[j])
                                K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                            else:
                                p_idx = TokPage_sh[j]
                                K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                                V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                        T.sync_threads()

                        T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                        for h, j in T.Parallel(BH, BN):
                            kv_pos = tile_base + j
                            qh = q_head_base + h
                            valid = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                            if pre_scale_q:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                            elif has_alibi or has_qq_bias or use_softcap:
                                score = S_local[h, j] * scale
                                if has_alibi:
                                    score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                                if has_qq_bias:
                                    key_rel_q = kv_pos - context_len
                                    row_safe = T.min(T.max(q_offset, 0), QQ - 1)
                                    key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                    qq_valid = (q_offset >= 0) & (q_offset < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                    score = score + T.if_then_else(
                                        qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0
                                    )
                                if use_softcap:
                                    s_cap = score * inv_softcap
                                    z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                    t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                    score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)
                            else:
                                S_local[h, j] = T.if_then_else(valid, S_local[h, j] * scale_log2e, neg_inf)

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
                            P_shared[h, j] = T.Cast(ts, p_val)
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
                        O[qx, qh, d] = T.Cast(ts, T.if_then_else(tok_in_bounds != 0, O_local[h, d] * inv_l, 0.0))

        return unified_grouped_gqa_single

    # Split-K grid: (kv_head_group, split_idx, tok_idx) for DRAM row-buffer & L2 locality
    # (or (tok_idx, kv_head_group, split_idx) if total_tokens > 65535 to stay within gridDim.z).
    grid_x = TQ if swap_grid else num_hkv_groups
    grid_y = num_hkv_groups if swap_grid else SPLIT
    grid_z = SPLIT if swap_grid else TQ

    @T.prim_func
    def unified_grouped_gqa_splitk(
        Q: T.Tensor((TQ, HQ, D), ts),
        KCache: T.Tensor((NB, BS, HKV, D), ts),
        VCache: T.Tensor((NB, BS, HKV, D), ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, MB), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        AlibiSlopes: T.Tensor((HQ,), ts),
        QQBias: T.Tensor((QQ, QQ), ts),
        SoftmaxAux: T.Tensor((HQ,), ts),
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
            # Dedicated K_rem_shared/V_rem_shared (16 KiB at BN=32, D=128, bf16) keep
            # boundary and short-split tiles 100% Tensor-Core while fitting 4 CTAs/SM
            # on 227 KiB B300 SMEM at stages=2 (53.5 KiB total).
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            if same_page_tcopy and can_pipe:
                K_rem_shared = T.alloc_shared((BN, D), ts)
                V_rem_shared = T.alloc_shared((BN, D), ts)
            else:
                K_rem_shared = K_shared
                V_rem_shared = V_shared
            Q_shared = T.alloc_shared((BH, D), ts)
            P_shared = T.alloc_shared((BH, BN), ts)
            # [seq_idx, q_offset, context_len, kv_lower, kv_upper,
            #  pipe_start, pipe_iters, tok_in_bounds, tok_valid, has_work,
            #  lead_start, lead_iters, trail_start, rem_iters, has_pipe]
            meta_sh = T.alloc_shared((16,), "int32")
            if has_alibi:
                Alibi_sh = T.alloc_shared((BH,), accum)
            if not same_page_tcopy:
                TokPage_sh = T.alloc_shared((BN,), "int32")
                TokOff_sh = T.alloc_shared((BN,), "int32")
                TokValid_sh = T.alloc_shared((BN,), "int32")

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
                active_start = T.Cast("int32", QueryStartLoc[0])
                active_end = T.Cast("int32", QueryStartLoc[NS])
                in_bnd_v = T.if_then_else((qx >= active_start) & (qx < active_end), 1, 0)

                qx_safe = T.min(qx, NS - 1)
                fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                if (qx < NS) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                    seq_v = qx
                else:
                    lo_v = 0
                    hi_v = NS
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
                    (in_bnd_v != 0) & (qoff_v >= 0) & (qoff_v < ql_v) & (kv_hi_v > kv_lo_v),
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
            if has_qq_bias:
                q_offset = T.alloc_var("int32")
                q_offset = meta_sh[1]
            if has_alibi or has_qq_bias:
                context_len = T.alloc_var("int32")
                context_len = meta_sh[2]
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
                    if pre_scale_q:
                        Q_shared[h, d] = T.if_then_else(
                            h_ok,
                            T.Cast(ts, T.Cast(accum, Q[qx, safe_qh, d]) * scale_log2e),
                            T.Cast(ts, 0.0),
                        )
                    else:
                        Q_shared[h, d] = T.if_then_else(h_ok, Q[qx, safe_qh, d], T.Cast(ts, 0.0))

            if has_alibi:
                for idx in T.serial(bh_iters):
                    h = idx * threads + tid
                    if h < BH:
                        qh = q_head_base + h
                        safe_qh = T.min(qh, HQ - 1)
                        Alibi_sh[h] = T.if_then_else(
                            (qh < q_head_limit) & (qh < HQ),
                            T.Cast(accum, AlibiSlopes[safe_qh]),
                            0.0,
                        )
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
                            if BS == BN:
                                lb_p_safe = T.min(T.max(tile_idx_p, 0), MB - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                                    for j, d in T.Parallel(BN, D):
                                        V_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                                else:
                                    T.copy(KCache[phys_p, 0:BN, kv_head, :], K_shared, disable_tma=True)
                                    T.copy(VCache[phys_p, 0:BN, kv_head, :], V_shared, disable_tma=True)
                            else:
                                lb_p = tile_idx_p // sub_per_page
                                off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                lb_p_safe = T.min(T.max(lb_p, 0), MB - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                    for j, d in T.Parallel(BN, D):
                                        V_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                else:
                                    T.copy(KCache[phys_p, off_p : off_p + BN, kv_head, :], K_shared, disable_tma=True)
                                    T.copy(VCache[phys_p, off_p : off_p + BN, kv_head, :], V_shared, disable_tma=True)

                            T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                            if not pre_scale_q:
                                tile_base_c = (pipe_start + k_iter) * BN
                                for h, j in T.Parallel(BH, BN):
                                    if has_alibi or use_softcap:
                                        score = S_local[h, j] * scale
                                        if has_alibi:
                                            kv_pos = tile_base_c + j
                                            score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                                        if use_softcap:
                                            s_cap = score * inv_softcap
                                            z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                            t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                            score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                        S_local[h, j] = score * log2e
                                    else:
                                        S_local[h, j] = S_local[h, j] * scale_log2e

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
                                P_shared[h, j] = T.Cast(ts, p_val)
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
                    if BS == BN:
                        lb = tile_idx
                        lb_safe = T.min(T.max(lb, 0), MB - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), NB - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                            for j, d in T.Parallel(BN, D):
                                V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                        else:
                            T.copy(KCache[phys_p, 0:BN, kv_head, :], K_rem_shared, disable_tma=True)
                            T.copy(VCache[phys_p, 0:BN, kv_head, :], V_rem_shared, disable_tma=True)
                    else:
                        lb = tile_idx // sub_per_page
                        off_p = (tile_idx - lb * sub_per_page) * BN
                        lb_safe = T.min(T.max(lb, 0), MB - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), NB - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                            for j, d in T.Parallel(BN, D):
                                V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                        else:
                            T.copy(KCache[phys_p, off_p : off_p + BN, kv_head, :], K_rem_shared, disable_tma=True)
                            T.copy(VCache[phys_p, off_p : off_p + BN, kv_head, :], V_rem_shared, disable_tma=True)
                    T.sync_threads()

                    T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                    p_ok = (lb >= 0) & (lb < MB) & (raw_p >= 0) & (raw_p < NB)
                    for h, j in T.Parallel(BH, BN):
                        kv_pos = tile_base + j
                        qh = q_head_base + h
                        valid = p_ok & (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (qh < q_head_limit) & (qh < HQ)
                        if pre_scale_q:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                        elif has_alibi or has_qq_bias or use_softcap:
                            score = S_local[h, j] * scale
                            if has_alibi:
                                score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                            if has_qq_bias:
                                key_rel_q = kv_pos - context_len
                                row_safe = T.min(T.max(q_offset, 0), QQ - 1)
                                key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                qq_valid = (q_offset >= 0) & (q_offset < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                score = score + T.if_then_else(qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0)
                            if use_softcap:
                                s_cap = score * inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)
                        else:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j] * scale_log2e, neg_inf)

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
                        P_shared[h, j] = T.Cast(ts, p_val)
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
                            lb = kv_pos // BS
                            TokPage_sh[j] = 0
                            TokOff_sh[j] = 0
                            TokValid_sh[j] = 0
                            if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lb >= 0) & (lb < MB):
                                page_val = T.Cast("int32", BlockTables[seq_idx, lb])
                                if (page_val >= 0) & (page_val < NB):
                                    TokPage_sh[j] = page_val
                                    TokOff_sh[j] = kv_pos - lb * BS
                                    TokValid_sh[j] = 1
                    T.sync_threads()

                    for j, d in T.Parallel(BN, D):
                        off = TokOff_sh[j]
                        ok = TokValid_sh[j] != 0
                        if use_int64_cache_idx:
                            p_idx = T.Cast("int64", TokPage_sh[j])
                            K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                            V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                        else:
                            p_idx = TokPage_sh[j]
                            K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                            V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                    T.sync_threads()

                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                    for h, j in T.Parallel(BH, BN):
                        kv_pos = tile_base + j
                        qh = q_head_base + h
                        valid = (TokValid_sh[j] != 0) & (qh < q_head_limit) & (qh < HQ)
                        if pre_scale_q:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j], neg_inf)
                        elif has_alibi or has_qq_bias or use_softcap:
                            score = S_local[h, j] * scale
                            if has_alibi:
                                score = score + Alibi_sh[h] * T.Cast(accum, kv_pos - context_len)
                            if has_qq_bias:
                                key_rel_q = kv_pos - context_len
                                row_safe = T.min(T.max(q_offset, 0), QQ - 1)
                                key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                qq_valid = (q_offset >= 0) & (q_offset < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                score = score + T.if_then_else(qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0)
                            if use_softcap:
                                s_cap = score * inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[h, j] = T.if_then_else(valid, score * log2e, neg_inf)
                        else:
                            S_local[h, j] = T.if_then_else(valid, S_local[h, j] * scale_log2e, neg_inf)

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
                        P_shared[h, j] = T.Cast(ts, p_val)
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

    return unified_grouped_gqa_splitk


def make_unified_splitk_combine_prim_func(
    *,
    total_tokens: int,
    num_q_heads: int,
    head_dim: int,
    num_splits: int,
    dtype,
    threads: int = 128,
):
    """Build fused base-2 LSE Split-K combine ``@T.prim_func``.

    Grid: ``(HQ, TOTAL_TOKENS)`` (swapped when ``total_tokens > 65535``).
    Reduces ``O_partial[TOTAL_TOKENS, HQ, SPLIT, D]``,
    ``M_partial[TOTAL_TOKENS, HQ, SPLIT]``, and
    ``L_partial[TOTAL_TOKENS, HQ, SPLIT]`` into ``O[TOTAL_TOKENS, HQ, D]``
    using fp32 register accumulation (zero output SMEM traffic) and uniform
    skipping of zero-weight idle splits.
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    HQ, D = int(num_q_heads), int(head_dim)
    max_splits = 128 if int(num_splits) <= 128 else _next_pow2(int(num_splits))
    TQ = tilelang_dynamic("TOTAL_TOKENS", "int32")
    SPLIT = tilelang_dynamic("SPLIT", "int32")
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    d_iters = (D + threads - 1) // threads
    vec4 = (D >= 4) and ((D % 4) == 0)
    d4_total = D // 4
    d4_iters = (d4_total + threads - 1) // threads
    split_iters = (max_splits + threads - 1) // threads
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def unified_splitk_combine(
        O_partial: T.Tensor((TQ, HQ, SPLIT, D), accum),
        M_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        L_partial: T.Tensor((TQ, HQ, SPLIT), accum),
        O: T.Tensor((TQ, HQ, D), ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            if swap_grid:
                qx = bx
                hx = by
            else:
                hx = bx
                qx = by
            tid = T.get_thread_binding(0)
            m_sh = T.alloc_shared((max_splits,), accum)
            l_sh = T.alloc_shared((max_splits,), accum)
            weights_sh = T.alloc_shared((max_splits,), accum)
            inv_denom_sh = T.alloc_shared((4,), accum)
            m_max_v = T.alloc_var(accum)
            s_tot_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            acc0 = T.alloc_var(accum)
            acc1 = T.alloc_var(accum)
            acc2 = T.alloc_var(accum)
            acc3 = T.alloc_var(accum)
            w_s = T.alloc_var(accum)
            n_splits = T.min(SPLIT, max_splits)

            # Coalesced parallel load of M_partial and L_partial across all splits.
            for si in T.serial(split_iters):
                s = si * threads + tid
                if s < n_splits:
                    m_sh[s] = M_partial[qx, hx, s]
                    l_sh[s] = L_partial[qx, hx, s]
            T.sync_threads()

            if tid == 0:
                m_max_v = neg_inf
                for s in T.serial(n_splits):
                    m_max_v = T.max(m_max_v, m_sh[s])

                s_tot_v = 0.0
                for s in T.serial(n_splits):
                    m_s = m_sh[s]
                    w = T.if_then_else(
                        (m_max_v > neg_thresh) & (m_s > neg_thresh),
                        T.exp2(m_s - m_max_v),
                        0.0,
                    )
                    weights_sh[s] = w
                    s_tot_v = s_tot_v + w * l_sh[s]

                inv_denom_sh[0] = T.if_then_else(
                    s_tot_v > 0.0,
                    1.0 / T.max(s_tot_v, 1.0e-30),
                    0.0,
                )
            T.sync_threads()

            inv_d = inv_denom_sh[0]
            if vec4:
                for idx in T.serial(d4_iters):
                    d4 = idx * threads + tid
                    if d4 < d4_total:
                        d0 = d4 * 4
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for s in T.serial(n_splits):
                            w_s = weights_sh[s]
                            if w_s > 0.0:
                                acc0 = acc0 + w_s * O_partial[qx, hx, s, d0]
                                acc1 = acc1 + w_s * O_partial[qx, hx, s, d0 + 1]
                                acc2 = acc2 + w_s * O_partial[qx, hx, s, d0 + 2]
                                acc3 = acc3 + w_s * O_partial[qx, hx, s, d0 + 3]
                        O[qx, hx, d0] = T.Cast(ts, acc0 * inv_d)
                        O[qx, hx, d0 + 1] = T.Cast(ts, acc1 * inv_d)
                        O[qx, hx, d0 + 2] = T.Cast(ts, acc2 * inv_d)
                        O[qx, hx, d0 + 3] = T.Cast(ts, acc3 * inv_d)
            else:
                for idx in T.serial(d_iters):
                    d = idx * threads + tid
                    if d < D:
                        acc_v = 0.0
                        for s in T.serial(n_splits):
                            w_s = weights_sh[s]
                            if w_s > 0.0:
                                acc_v = acc_v + w_s * O_partial[qx, hx, s, d]
                        O[qx, hx, d] = T.Cast(ts, acc_v * inv_d)

    return unified_splitk_combine


def make_unified_prefill_prim_func(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    num_stages: int = 3,
    threads: int = 128,
):
    """Build blocked Tensor-Core prefill paged attention ``@T.prim_func``.

    Packs ``BLOCK_Q = max(1, BM // G)`` query tokens times ``G = HQ // HKV``
    query heads into ``BM`` rows per CTA per KV head so ``K`` and ``V`` pages
    are read once per KV head while both ``QK^T`` and ``PV`` run via ``T.gemm``
    with causal and sliding-window KV block skipping and ``T.Pipelined`` 128-bit
    ``cp.async`` (``T.copy(..., disable_tma=True)``) when ``block_size % block_n == 0``.

    Grid: ``(MAX_Q_BLOCKS, HKV)`` where ``MAX_Q_BLOCKS = TOTAL_TOKENS // BLOCK_Q + NS``.
    """
    _ = total_tokens
    ts = _dtype_str(dtype)
    eb = _elem_bytes(ts)
    accum = "float32"
    HQ, HKV, BS, MB, D, BM, BN, QQ = (
        int(num_q_heads),
        int(num_kv_heads),
        int(block_size),
        int(max_blocks_per_seq),
        int(head_dim),
        int(block_m),
        int(block_n),
        int(qq_dim),
    )
    TQ = tilelang_dynamic("TOTAL_TOKENS", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    NB = tilelang_dynamic("NB", "int32")
    G = HQ // HKV
    BLOCK_Q = max(1, BM // G)
    ACTIVE_ROWS = BLOCK_Q * G
    MAX_Q_BLOCKS = TQ // BLOCK_Q + NS
    max_tokens = MB * BS
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    bn_iters = (BN + threads - 1) // threads
    bm_iters = (BM + threads - 1) // threads
    use_int64_cache_idx = (int(num_blocks) * BS * HKV * D) >= 2_000_000_000
    same_page_tcopy = (BS >= BN) and ((BS % BN) == 0)
    sub_per_page = (BS // BN) if same_page_tcopy else 1
    can_pipe = same_page_tcopy and (not has_qq_bias) and (int(num_stages) >= 2)
    pipe_stages = max(2, int(num_stages)) if can_pipe else 1
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    scale_log2e = scale * log2e
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    pre_scale_q = (not has_alibi) and (not has_qq_bias) and (not use_softcap) and (1.0e-3 <= abs(scale_log2e) <= 1.0e3)
    neg_inf = -1.0e30
    neg_thresh = -1.0e29
    kv_tile_aligned = ((BN * D * eb) % 1024) == 0
    q_tile_aligned = ((BM * D * eb) % 1024) == 0
    # LayoutInference auto-swizzles staged K/V buffers (2D annotate conflicts with [stages, BN, D]).
    use_swizzle_kv = False
    use_swizzle_q = _can_swizzle_2d(BM, D, ts) and kv_tile_aligned
    use_swizzle_p = same_page_tcopy and _can_swizzle_2d(BM, BN, ts) and kv_tile_aligned and q_tile_aligned
    if use_swizzle_q or use_swizzle_kv or use_swizzle_p:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def unified_prefill_fwd(
        Q: T.Tensor((TQ, HQ, D), ts),
        KCache: T.Tensor((NB, BS, HKV, D), ts),
        VCache: T.Tensor((NB, BS, HKV, D), ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, MB), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        AlibiSlopes: T.Tensor((HQ,), ts),
        QQBias: T.Tensor((QQ, QQ), ts),
        SoftmaxAux: T.Tensor((HQ,), ts),
        O: T.Tensor((TQ, HQ, D), ts),
    ):
        with T.Kernel(MAX_Q_BLOCKS, HKV, threads=threads) as (qb_global, kv_head):
            tid = T.get_thread_binding(0)
            # Allocate 2D swizzled tiles first so every tile sits on a 1024B boundary.
            K_shared = T.alloc_shared((BN, D), ts)
            V_shared = T.alloc_shared((BN, D), ts)
            if same_page_tcopy and can_pipe:
                K_rem_shared = T.alloc_shared((BN, D), ts)
                V_rem_shared = T.alloc_shared((BN, D), ts)
            else:
                K_rem_shared = K_shared
                V_rem_shared = V_shared
            Q_shared = T.alloc_shared((BM, D), ts)
            P_shared = T.alloc_shared((BM, BN), ts)
            # [seq_idx, q_tok_lo, context_len, kv_lower, kv_upper,
            #  first_tile, pipe_iters, q_len, q_block_active, q_tok_base,
            #  active_start, active_end, short_iters, has_pipe]
            meta_sh = T.alloc_shared((256,), "int32")
            if has_alibi:
                Alibi_sh = T.alloc_shared((max(256, BM),), accum)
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
                act_s_v = T.Cast("int32", QueryStartLoc[0])
                act_e_v = T.Cast("int32", QueryStartLoc[NS])
                f_start = act_s_v // BLOCK_Q
                f_end = act_e_v // BLOCK_Q + NS
                blk_ok_v = T.if_then_else((qb_global >= f_start) & (qb_global < f_end), 1, 0)

                lo_v = 0
                hi_v = NS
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
                    (blk_ok_v != 0) & (qlo_v >= 0) & (qlo_v < ql_v),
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
                        O[t_z, kv_head * G + h_z, d] = T.Cast(ts, 0.0)

            for m, d in T.Parallel(BM, D):
                local_tok = m // G
                local_h = m % G
                q_off = q_tok_lo + local_tok
                q_tok = q_tok_base + local_tok
                qh = kv_head * G + local_h
                row_ok = (q_block_active != 0) & (m < ACTIVE_ROWS) & (q_off < q_len) & (q_tok >= 0) & (q_tok < TQ)
                safe_tok = T.min(T.max(q_tok, 0), TQ - 1)
                safe_qh = T.min(qh, HQ - 1)
                if pre_scale_q:
                    Q_shared[m, d] = T.if_then_else(
                        row_ok,
                        T.Cast(ts, T.Cast(accum, Q[safe_tok, safe_qh, d]) * scale_log2e),
                        T.Cast(ts, 0.0),
                    )
                else:
                    Q_shared[m, d] = T.if_then_else(row_ok, Q[safe_tok, safe_qh, d], T.Cast(ts, 0.0))

            if has_alibi:
                for idx in T.serial(bm_iters):
                    m = idx * threads + tid
                    if m < BM:
                        qh = kv_head * G + (m % G)
                        safe_qh = T.min(qh, HQ - 1)
                        Alibi_sh[m] = T.if_then_else(m < ACTIVE_ROWS, T.Cast(accum, AlibiSlopes[safe_qh]), 0.0)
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
                            if BS == BN:
                                lb_p_safe = T.min(T.max(tile_idx_p, 0), MB - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                                    for j, d in T.Parallel(BN, D):
                                        V_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                                else:
                                    T.copy(KCache[phys_p, 0:BN, kv_head, :], K_shared, disable_tma=True)
                                    T.copy(VCache[phys_p, 0:BN, kv_head, :], V_shared, disable_tma=True)
                            else:
                                lb_p = tile_idx_p // sub_per_page
                                off_p = (tile_idx_p - lb_p * sub_per_page) * BN
                                lb_p_safe = T.min(T.max(lb_p, 0), MB - 1)
                                phys_p = T.min(T.max(T.Cast("int32", BlockTables[seq_idx, lb_p_safe]), 0), NB - 1)
                                if use_int64_cache_idx:
                                    for j, d in T.Parallel(BN, D):
                                        K_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                    for j, d in T.Parallel(BN, D):
                                        V_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                                else:
                                    T.copy(KCache[phys_p, off_p : off_p + BN, kv_head, :], K_shared, disable_tma=True)
                                    T.copy(VCache[phys_p, off_p : off_p + BN, kv_head, :], V_shared, disable_tma=True)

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
                                elif has_alibi or use_softcap:
                                    score = S_local[m, j] * scale
                                    if has_alibi:
                                        score = score + Alibi_sh[m] * T.Cast(accum, kv_pos - context_len)
                                    if use_softcap:
                                        s_cap = score * inv_softcap
                                        z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                        t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                        score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                                    S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)
                                else:
                                    S_local[m, j] = T.if_then_else(valid, S_local[m, j] * scale_log2e, neg_inf)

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
                                P_shared[m, j] = T.Cast(ts, p_val)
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
                    if BS == BN:
                        lb = tile_idx
                        lb_safe = T.min(T.max(lb, 0), MB - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), NB - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), j, kv_head, d]
                            for j, d in T.Parallel(BN, D):
                                V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), j, kv_head, d]
                        else:
                            T.copy(KCache[phys_p, 0:BN, kv_head, :], K_rem_shared, disable_tma=True)
                            T.copy(VCache[phys_p, 0:BN, kv_head, :], V_rem_shared, disable_tma=True)
                    else:
                        lb = tile_idx // sub_per_page
                        off_p = (tile_idx - lb * sub_per_page) * BN
                        lb_safe = T.min(T.max(lb, 0), MB - 1)
                        raw_p = T.Cast("int32", BlockTables[seq_idx, lb_safe])
                        phys_p = T.min(T.max(raw_p, 0), NB - 1)
                        if use_int64_cache_idx:
                            for j, d in T.Parallel(BN, D):
                                K_rem_shared[j, d] = KCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                            for j, d in T.Parallel(BN, D):
                                V_rem_shared[j, d] = VCache[T.Cast("int64", phys_p), off_p + j, kv_head, d]
                        else:
                            T.copy(KCache[phys_p, off_p : off_p + BN, kv_head, :], K_rem_shared, disable_tma=True)
                            T.copy(VCache[phys_p, off_p : off_p + BN, kv_head, :], V_rem_shared, disable_tma=True)
                    T.sync_threads()

                    T.gemm(Q_shared, K_rem_shared, S_local, transpose_B=True, clear_accum=True)

                    p_ok = (lb >= 0) & (lb < MB) & (raw_p >= 0) & (raw_p < NB)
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
                        elif has_alibi or has_qq_bias or use_softcap:
                            score = S_local[m, j] * scale
                            if has_alibi:
                                score = score + Alibi_sh[m] * T.Cast(accum, kv_pos - context_len)
                            if has_qq_bias:
                                key_rel_q = kv_pos - context_len
                                row_safe = T.min(T.max(q_off, 0), QQ - 1)
                                key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                qq_valid = (q_off >= 0) & (q_off < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                score = score + T.if_then_else(qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0)
                            if use_softcap:
                                s_cap = score * inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)
                        else:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j] * scale_log2e, neg_inf)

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
                        P_shared[m, j] = T.Cast(ts, p_val)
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
                            lb = kv_pos // BS
                            TokPage_sh[j] = 0
                            TokOff_sh[j] = 0
                            TokValid_sh[j] = 0
                            if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lb >= 0) & (lb < MB):
                                page_val = T.Cast("int32", BlockTables[seq_idx, lb])
                                if (page_val >= 0) & (page_val < NB):
                                    TokPage_sh[j] = page_val
                                    TokOff_sh[j] = kv_pos - lb * BS
                                    TokValid_sh[j] = 1
                    T.sync_threads()

                    for j, d in T.Parallel(BN, D):
                        off = TokOff_sh[j]
                        ok = TokValid_sh[j] != 0
                        if use_int64_cache_idx:
                            p_idx = T.Cast("int64", TokPage_sh[j])
                            K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                            V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                        else:
                            p_idx = TokPage_sh[j]
                            K_shared[j, d] = T.if_then_else(ok, KCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
                            V_shared[j, d] = T.if_then_else(ok, VCache[p_idx, off, kv_head, d], T.Cast(ts, 0.0))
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
                        elif has_alibi or has_qq_bias or use_softcap:
                            score = S_local[m, j] * scale
                            if has_alibi:
                                score = score + Alibi_sh[m] * T.Cast(accum, kv_pos - context_len)
                            if has_qq_bias:
                                key_rel_q = kv_pos - context_len
                                row_safe = T.min(T.max(q_off, 0), QQ - 1)
                                key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                                qq_valid = (q_off >= 0) & (q_off < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                                score = score + T.if_then_else(qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0)
                            if use_softcap:
                                s_cap = score * inv_softcap
                                z_cap = T.exp2(-2.0 * log2e * T.abs(s_cap))
                                t_cap = (1.0 - z_cap) / (1.0 + z_cap)
                                score = softcap * T.if_then_else(s_cap >= 0.0, t_cap, -t_cap)
                            S_local[m, j] = T.if_then_else(valid, score * log2e, neg_inf)
                        else:
                            S_local[m, j] = T.if_then_else(valid, S_local[m, j] * scale_log2e, neg_inf)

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
                        P_shared[m, j] = T.Cast(ts, p_val)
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
                    O[q_tok, qh, d] = T.Cast(ts, O_local[m, d] * inv_l)

    return unified_prefill_fwd


def make_unified_fallback_prim_func(
    *,
    total_tokens: int,
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    num_blocks: int,
    block_size: int,
    max_blocks_per_seq: int,
    head_dim: int,
    block_k: int,
    qq_dim: int,
    softmax_scale: float,
    sliding_window: int,
    logits_soft_cap: float,
    has_alibi: bool,
    has_qq_bias: bool,
    has_softmax_aux: bool,
    dtype,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build fallback unified paged attention for tiny / non-16-divisible ``D``.

    Uses 1D flattened SMEM (avoiding 2D <1024B tile restrictions on tiny test
    shapes), dynamic ``(TOTAL_TOKENS, NS, NS_PLUS_1, NB)``, O(log NS) binary
    search over ``QueryStartLoc``, dynamic KV bounds skipping out-of-range and
    causal blocks, overflow-safe softcap, and NaN-safe base-2 online softmax.
    """
    _ = num_stages, num_blocks
    ts = _dtype_str(dtype)
    accum = "float32"
    HQ, HKV, BS, MB, D, BK, QQ = (
        int(num_q_heads),
        int(num_kv_heads),
        int(block_size),
        int(max_blocks_per_seq),
        int(head_dim),
        int(block_k),
        int(qq_dim),
    )
    TQ = tilelang_dynamic("TOTAL_TOKENS", "int32")
    NS = tilelang_dynamic("NS", "int32")
    NS_PLUS_1 = tilelang_dynamic("NS_PLUS_1", "int32")
    NB = tilelang_dynamic("NB", "int32")
    swap_grid = int(total_tokens) > 65535
    grid_x = TQ if swap_grid else HQ
    grid_y = HQ if swap_grid else TQ
    max_tokens = MB * BS
    q_heads_per_kv = HQ // HKV
    bsearch_steps = 16 if int(num_seqs) <= 32768 else max(1, int(num_seqs).bit_length())
    bk_iters = (BK + threads - 1) // threads
    d_iters = (D + threads - 1) // threads
    bkd_total = BK * D
    bkd_iters = (bkd_total + threads - 1) // threads
    log2e = 1.4426950408889634
    scale = float(softmax_scale)
    softcap = float(logits_soft_cap)
    use_softcap = softcap > 0.0
    inv_softcap = (1.0 / softcap) if use_softcap else 0.0
    window = int(sliding_window)
    use_window = window > 0
    neg_inf = -1.0e30
    neg_thresh = -1.0e29

    @T.prim_func
    def unified_attention_fallback(
        Q: T.Tensor((TQ, HQ, D), ts),
        KCache: T.Tensor((NB, BS, HKV, D), ts),
        VCache: T.Tensor((NB, BS, HKV, D), ts),
        KVLens: T.Tensor((NS,), "int32"),
        BlockTables: T.Tensor((NS, MB), "int32"),
        QueryStartLoc: T.Tensor((NS_PLUS_1,), "int32"),
        AlibiSlopes: T.Tensor((HQ,), ts),
        QQBias: T.Tensor((QQ, QQ), ts),
        SoftmaxAux: T.Tensor((HQ,), ts),
        O: T.Tensor((TQ, HQ, D), ts),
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
            K_shared = T.alloc_shared((bkd_total,), ts)
            V_shared = T.alloc_shared((bkd_total,), ts)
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

            if tid == 0:
                active_start = T.Cast("int32", QueryStartLoc[0])
                active_end = T.Cast("int32", QueryStartLoc[NS])
                in_bnd_v = T.if_then_else((qx >= active_start) & (qx < active_end), 1, 0)

                qx_safe = T.min(qx, NS - 1)
                fast_s0 = T.Cast("int32", QueryStartLoc[qx_safe])
                fast_s1 = T.Cast("int32", QueryStartLoc[qx_safe + 1])
                if (qx < NS) & (fast_s0 == qx) & (fast_s1 == qx + 1):
                    seq_v = qx
                else:
                    lo_v = 0
                    hi_v = NS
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
                    (in_bnd_v != 0) & (qoff_v >= 0) & (qoff_v < ql_v) & (kv_hi_v > kv_lo_v),
                    1,
                    0,
                )
                t_start_v = T.if_then_else(valid_v != 0, kv_lo_v // BK, 0)
                t_end_v = T.if_then_else(valid_v != 0, T.ceildiv(T.max(0, kv_hi_v), BK), 0)
                meta_sh[0] = seq_v
                meta_sh[1] = qoff_v
                meta_sh[2] = ctx_v
                meta_sh[3] = kv_lo_v
                meta_sh[4] = kv_hi_v
                meta_sh[5] = t_start_v
                meta_sh[6] = T.max(0, t_end_v - t_start_v)
                meta_sh[7] = in_bnd_v
                meta_sh[8] = valid_v
                meta_sh[9] = qs_v

                if has_softmax_aux:
                    m_sh[0] = T.if_then_else(in_bnd_v != 0, T.Cast(accum, SoftmaxAux[hx]) * log2e, neg_inf)
                    l_sh[0] = T.if_then_else(in_bnd_v != 0, 1.0, 0.0)
                else:
                    m_sh[0] = neg_inf
                    l_sh[0] = 0.0
            T.sync_threads()

            seq_idx = T.alloc_var("int32")
            seq_idx = meta_sh[0]
            if has_qq_bias:
                q_offset = T.alloc_var("int32")
                q_offset = meta_sh[1]
            if has_alibi or has_qq_bias:
                context_len = T.alloc_var("int32")
                context_len = meta_sh[2]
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
                    Q_sh[d] = T.if_then_else(tok_valid != 0, T.Cast(accum, Q[qx, hx, d]), 0.0)
                    O_sh[d] = 0.0
            T.sync_threads()

            for k_iter in T.serial(n_iters):
                tile_base = (first_tile + k_iter) * BK
                for idx in T.serial(bk_iters):
                    i = idx * threads + tid
                    if i < BK:
                        kv_pos = tile_base + i
                        lb = kv_pos // BS
                        TokPage_sh[i] = 0
                        TokOff_sh[i] = 0
                        TokValid_sh[i] = 0
                        if (kv_pos >= kv_lower) & (kv_pos < kv_upper) & (lb >= 0) & (lb < MB):
                            page_val = T.Cast("int32", BlockTables[seq_idx, lb])
                            if (page_val >= 0) & (page_val < NB):
                                TokPage_sh[i] = page_val
                                TokOff_sh[i] = kv_pos - lb * BS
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
                        K_shared[flat] = T.if_then_else(ok, KCache[p, off, kv_head, d], T.Cast(ts, 0.0))
                        V_shared[flat] = T.if_then_else(ok, VCache[p, off, kv_head, d], T.Cast(ts, 0.0))
                T.sync_threads()

                for idx in T.serial(bk_iters):
                    i = idx * threads + tid
                    if i < BK:
                        S_sh[i] = 0.0
                        for d in T.serial(D):
                            S_sh[i] = S_sh[i] + Q_sh[d] * T.Cast(accum, K_shared[i * D + d])
                        kv_pos = tile_base + i
                        score = S_sh[i] * scale
                        if has_alibi:
                            score = score + T.Cast(accum, AlibiSlopes[hx]) * T.Cast(accum, kv_pos - context_len)
                        if has_qq_bias:
                            key_rel_q = kv_pos - context_len
                            row_safe = T.min(T.max(q_offset, 0), QQ - 1)
                            key_safe = T.min(T.max(key_rel_q, 0), QQ - 1)
                            qq_valid = (q_offset >= 0) & (q_offset < QQ) & (key_rel_q >= 0) & (key_rel_q < QQ)
                            score = score + T.if_then_else(qq_valid, T.Cast(accum, QQBias[row_safe, key_safe]), 0.0)
                        S_sh[i] = score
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
                            O_sh[d] = O_sh[d] + P_sh[i] * T.Cast(accum, V_shared[i * D + d])
                T.sync_threads()

            inv_l = T.if_then_else(l_sh[0] > 0.0, 1.0 / T.max(l_sh[0], 1.0e-30), 0.0)
            for idx in T.serial(d_iters):
                d = idx * threads + tid
                if d < D:
                    O[qx, hx, d] = T.Cast(ts, T.if_then_else(tok_in_bounds != 0, O_sh[d] * inv_l, 0.0))

    return unified_attention_fallback


# Backwards-compatible alias retained for external imports.
make_unified_attention_prim_func = make_unified_fallback_prim_func
