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

"""Pure TileLang ``@T.prim_func`` factories for Splash / block-sparse attention.

All attention kernels operate directly on native ``(B, H, N, D)`` (BHTD / BHSD)
tensors with zero host/XLA layout transposes and native GQA/MQA
(``num_heads % num_kv_heads == 0``) plus independent ``head_dim_qk`` /
``head_dim_v`` support.

Architecture:
    1. **Block-sparse metadata & CSR builders** (``O(B * S / BM)``):
       - :func:`make_bs_block_stats_prim_func`: per-block ``(seg_min, seg_max,
         pos_min, pos_max, flags)`` over valid (``seg >= 0``) tokens.
       - :func:`make_bs_build_fwd_csr_prim_func`: compact active KV-block CSR
         ``(ActiveKEntries, ActiveKCounts)`` + contiguous ``QBlockBounds``
         ``[k_start, k_end, full_start, full_end]`` honoring segments,
         positions, causal, sliding window, ``attention_mask``, and
         ``qkv_layouts``.
       - :func:`make_bs_build_dkv_csr_prim_func`: transposed active Q-block CSR
         + ``KBlockBounds`` built lazily only during backward.
    2. **Blackwell SM100/SM103 TMEM + ``tcgen05`` path** (``bf16``/``fp16``,
       ``(D_qk, D_v)`` in ``{64, 128} x {64, 128}``, ``(192, 64)``,
       ``(192, 128)`` MLA, or ``(256, 256)``, no dense 4D ``bias`` or
       ``attention_mask``):
       - :func:`make_bs_fwd_sm100_tmem_prim_func`
       - :func:`make_bs_bwd_dq_sm100_tmem_prim_func`
       - :func:`make_bs_bwd_dkv_gqa_sm100_tmem_prim_func`
       - :func:`make_bs_bwd_fused_qstat_mla_sm100_tmem_prim_func` (Q-stationary
         5-GEMM ``dQ+dK+dV`` at ``BM=128, BN=128`` for ``(192, 128)`` MLA)
       All use KV-head-outer CTA scheduling (single-head L2 residency on MHA
       and full query-head L2 sharing on GQA), 128-row ``T.alloc_tmem``
       accumulators paired with dedicated ``T.alloc_barrier(1)`` mbarriers,
       strict 1024-byte SMEM alignment, block-level skipping (analytical or
       packed ``BlockBounds``), and CTA-uniform interior-block unmasked fast
       paths.
    3. **General block-sparse CSR path** (SM80/SM90, ``fp32``, arbitrary
       ``D_qk``/``D_v``, dense ``attention_mask`` / ``bias``, hole-skipping CSR):
       - :func:`make_bs_fwd_sparse_prim_func`
       - :func:`make_bs_bwd_dq_sparse_prim_func`
       - :func:`make_bs_bwd_dkv_sparse_prim_func`
    4. **Shared backward utilities**:
       - :func:`make_bs_bwd_preprocess_prim_func`: ``Delta = sum_d O * dO``.
       - :func:`make_bs_bwd_dsink_prim_func`: exact per-head ``dSink`` gradient.
       - :func:`make_bs_bwd_reduce_dkdv_prim_func`: zero-atomic ``g_splits``
         partial reduction.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape and dtype annotations at definition time.
    Never uses Python ``ast.IfExp`` inside ``@T.prim_func`` or
    ``T.if_then_else`` with ``float16`` zero broadcasts inside ``T.Parallel``.
"""

try:
    import tilelang.language as T
except ModuleNotFoundError:  # pragma: no cover - tilelang is optional on CPU/TPU hosts
    T = None

_LOG2E = 1.4426950408889634
_EXP2_MIN = -126.0
_INT32_MAX = 2147483647
_INT32_MIN = -2147483648


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a NumPy/JAX activation dtype."""
    import jax.numpy as jnp

    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang blocksparse_attention: {dtype}")
    return mapping[canonical]


def _scalar_dtype_str(dtype) -> str:
    """Return the TileLang dtype string for auxiliary integer/bool/float buffers."""
    import jax.numpy as jnp

    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.bool_): "bool",
        jnp.dtype(jnp.int8): "int8",
        jnp.dtype(jnp.int16): "int16",
        jnp.dtype(jnp.int32): "int32",
        jnp.dtype(jnp.int64): "int64",
        jnp.dtype(jnp.uint8): "uint8",
        jnp.dtype(jnp.uint16): "uint16",
        jnp.dtype(jnp.uint32): "uint32",
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported feature buffer dtype for tile-lang blocksparse_attention: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    """Return element byte width for a TileLang activation dtype string."""
    return 4 if ts == "float32" else 2


def _pad16(dim: int) -> int:
    """Round a head dimension up to a multiple of 16 (>= 16)."""
    return max(16, ((int(dim) + 15) // 16) * 16)


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    """Return True iff a 2D SMEM tile is 1024B-aligned and 2D-swizzle safe."""
    eb = _elem_bytes(ts)
    row_bytes = cols * eb
    total_bytes = rows * row_bytes
    return rows >= 16 and row_bytes >= 64 and (row_bytes % 32 == 0) and total_bytes >= 1024 and (total_bytes % 1024 == 0)


def _can_tma_copy_2d(rows: int, cols: int, ts: str) -> bool:
    """Return True iff a 2D SMEM tile satisfies SM100 1024B alignment for ``T.copy``."""
    eb = _elem_bytes(ts)
    row_bytes = cols * eb
    total_bytes = rows * row_bytes
    return rows >= 16 and (row_bytes % 16 == 0) and total_bytes >= 1024 and (total_bytes % 1024 == 0)


def _can_use_full_row_policy(block_m: int, block_n: int, min_dim: int, threads: int) -> bool:
    """Return whether ``T.GemmWarpPolicy.FullRow`` is MMA-legal for ``(BM, BN, min_dim, threads)``."""
    if threads < 32 or threads % 32 != 0:
        return False
    num_warps = threads // 32
    min_m = num_warps * 16
    return (
        block_m >= min_m
        and block_m % min_m == 0
        and block_n >= 16
        and block_n % 16 == 0
        and min_dim >= 16
        and min_dim % 16 == 0
    )


_SM100_SUPPORTED_HEAD_DIM_PAIRS = frozenset(
    {
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (192, 64),
        (192, 128),
        (256, 256),
    }
)


def _validate_sm100_tmem_args(
    *,
    ts: str,
    head_dim_qk: int,
    head_dim_v: int,
    tmem_rows: int,
    inner_tile: int,
    threads: int,
    kernel_name: str,
) -> None:
    """Validate Blackwell SM100 TMEM + ``tcgen05`` shape and thread invariants."""
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"{kernel_name} supports float16/bfloat16 only, got {ts!r}.")
    if (int(head_dim_qk), int(head_dim_v)) not in _SM100_SUPPORTED_HEAD_DIM_PAIRS:
        raise ValueError(
            f"{kernel_name} supports (head_dim_qk, head_dim_v) in "
            f"{sorted(_SM100_SUPPORTED_HEAD_DIM_PAIRS)}, got ({head_dim_qk}, {head_dim_v})."
        )
    if tmem_rows != 128:
        raise ValueError(f"{kernel_name} requires 128-row TMEM accumulators (atom_m=128), got {tmem_rows}.")
    if max(int(head_dim_qk), int(head_dim_v)) > 128:
        if inner_tile != 64:
            raise ValueError(
                f"{kernel_name} requires tile width 64 for (head_dim_qk={head_dim_qk}, head_dim_v={head_dim_v}), "
                f"got {inner_tile}."
            )
        if threads != 256:
            raise ValueError(
                f"{kernel_name} requires threads=256 for (head_dim_qk={head_dim_qk}, head_dim_v={head_dim_v}), "
                f"got {threads}."
            )
    else:
        if inner_tile not in (64, 128):
            raise ValueError(f"{kernel_name} requires tile width in (64, 128), got {inner_tile}.")
        if threads not in (128, 256):
            raise ValueError(f"{kernel_name} requires threads in (128, 256), got {threads}.")


# =============================================================================
# 1. Block-Sparse Metadata & CSR Builders
# =============================================================================


def make_bs_block_stats_prim_func(
    *,
    batch: int,
    seq_len: int,
    block_size: int,
    has_seg: bool,
    seg_batch: int,
    seg_dtype,
    has_pos: bool,
    pos_batch: int,
    pos_dtype,
    threads: int = 128,
):
    """Build per-block ``(seg_min, seg_max, pos_min, pos_max, flags)`` summary kernel.

    Grid: ``(ceildiv(seq_len, block_size), batch)``.
    Each CTA summarizes one ``block_size``-token slice over valid tokens
    (``idx < seq_len`` and ``seg >= 0``), writing 5 int32 values to ``Stats``:
        - ``0``: ``seg_min`` (``INT32_MAX`` if no valid tokens)
        - ``1``: ``seg_max`` (``-1`` if no valid tokens)
        - ``2``: ``pos_min`` (``INT32_MAX`` if no valid tokens)
        - ``3``: ``pos_max`` (``INT32_MIN`` if no valid tokens)
        - ``4``: ``flags`` (bit 0 = ``has_valid``, bit 1 = ``all_valid_and_in_bounds``)

    Buffer contract (``out_idx=None``):
        ``(SegIds, PosIds, Stats)``
    """
    B = int(batch)
    N = int(seq_len)
    BS = int(block_size)
    NB = (N + BS - 1) // BS
    THR = int(threads)
    SB = int(seg_batch) if has_seg else 1
    SN = N if has_seg else 1
    PB = int(pos_batch) if has_pos else 1
    PN = N if has_pos else 1
    seg_ts = _scalar_dtype_str(seg_dtype)
    pos_ts = _scalar_dtype_str(pos_dtype)
    use_seg = bool(has_seg)
    use_pos = bool(has_pos)
    seg_bcast = SB == 1
    pos_bcast = PB == 1
    INT_MAX = _INT32_MAX
    INT_MIN = _INT32_MIN
    STEPS = (BS + THR - 1) // THR

    @T.prim_func
    def bs_block_stats(
        SegIds: T.Tensor((SB, SN), seg_ts),
        PosIds: T.Tensor((PB, PN), pos_ts),
        Stats: T.Tensor((B, NB, 5), "int32"),
    ):
        with T.Kernel(NB, B, threads=THR) as (blk, bz):
            tid = T.get_thread_binding(0)
            seg_sh = T.alloc_shared((BS,), "int32")
            pos_sh = T.alloc_shared((BS,), "int32")
            val_sh = T.alloc_shared((BS,), "int32")

            base = blk * BS
            if seg_bcast:
                sb = 0
            else:
                sb = bz
            if pos_bcast:
                pb = 0
            else:
                pb = bz

            for step in T.serial(STEPS):
                i = step * THR + tid
                if i < BS:
                    idx = base + i
                    if idx < N:
                        if use_seg:
                            sv = T.Cast("int32", SegIds[sb, idx])
                        else:
                            sv = 1
                        if use_pos:
                            pv = T.Cast("int32", PosIds[pb, idx])
                        else:
                            pv = idx
                        seg_sh[i] = sv
                        pos_sh[i] = pv
                        val_sh[i] = T.if_then_else(sv >= 0, 1, 0)
                    else:
                        seg_sh[i] = -1
                        pos_sh[i] = 0
                        val_sh[i] = 0

            T.sync_threads()

            if tid == 0:
                s_min = T.alloc_var("int32")
                s_max = T.alloc_var("int32")
                p_min = T.alloc_var("int32")
                p_max = T.alloc_var("int32")
                cnt = T.alloc_var("int32")
                s_min = INT_MAX
                s_max = -1
                p_min = INT_MAX
                p_max = INT_MIN
                cnt = 0

                for i in T.serial(BS):
                    if val_sh[i] != 0:
                        sv = seg_sh[i]
                        pv = pos_sh[i]
                        if sv < s_min:
                            s_min = sv
                        if sv > s_max:
                            s_max = sv
                        if pv < p_min:
                            p_min = pv
                        if pv > p_max:
                            p_max = pv
                        cnt = cnt + 1

                flags = T.alloc_var("int32")
                flags = 0
                if cnt > 0:
                    flags = flags + 1
                if cnt == BS:
                    flags = flags + 2

                Stats[bz, blk, 0] = s_min
                Stats[bz, blk, 1] = s_max
                Stats[bz, blk, 2] = p_min
                Stats[bz, blk, 3] = p_max
                Stats[bz, blk, 4] = flags

    return bs_block_stats


def make_bs_build_fwd_csr_prim_func(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    use_segments: bool,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_layout: bool,
    layout_batch: int,
    threads: int = 128,
):
    """Build compact active-KV-block CSR and contiguous ``BlockBounds`` per Q block.

    Grid: ``(ceildiv(seq_len_q, block_m), batch)``.
    Outputs:
        - ``ActiveEntries (B, NB_Q, NB_K)``: packed ``(kb << 1) | is_full``
          (entry 0 initialized to ``0`` when ``count == 0`` for safe dummy reads).
        - ``ActiveCounts (B, NB_Q)``: exact number of active KV blocks.
        - ``BlockBounds (B, NB_Q, 4)``: ``[k_start, k_end, full_start, full_end]``
          where every ``kb in [full_start, full_end)`` is guaranteed 100% unmasked.

    Buffer contract (``out_idx=None``):
        ``(QStats, KStats, AttentionMask, LayoutLB, LayoutUB, ActiveEntries, ActiveCounts, BlockBounds)``
    """
    B = int(batch)
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    BM = int(block_m)
    BN = int(block_n)
    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    MB, MH, MQ, MK = (int(x) for x in mask_shape)
    mask_ts = _scalar_dtype_str(mask_dtype)
    LB_B = int(layout_batch) if use_layout else 1
    LB_Q = NB_Q if use_layout else 1
    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    wl_i64 = int(window[0]) if has_wl else 0
    wr_i64 = int(window[1]) if has_wr else 0
    u_seg = bool(use_segments)
    u_causal = bool(causal)
    u_mask = bool(use_mask)
    u_layout = bool(use_layout)
    mb_bcast = MB == 1
    mq_bcast = MQ == 1
    mk_bcast = MK == 1
    lb_bcast = LB_B == 1
    THR = int(threads) if u_mask else 32
    MASK_ELEMS = MH * BM * BN
    MASK_STEPS = (MASK_ELEMS + THR - 1) // THR

    @T.prim_func
    def bs_build_fwd_csr(
        QStats: T.Tensor((B, NB_Q, 5), "int32"),
        KStats: T.Tensor((B, NB_K, 5), "int32"),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        LayoutLB: T.Tensor((LB_B, LB_Q), "int32"),
        LayoutUB: T.Tensor((LB_B, LB_Q), "int32"),
        ActiveEntries: T.Tensor((B, NB_Q, NB_K), "int32"),
        ActiveCounts: T.Tensor((B, NB_Q), "int32"),
        BlockBounds: T.Tensor((B, NB_Q, 4), "int32"),
    ):
        with T.Kernel(NB_Q, B, threads=THR) as (qb, bz):
            tid = T.get_thread_binding(0)
            if u_mask:
                any_sh = T.alloc_shared((THR,), "int32")
                all_sh = T.alloc_shared((THR,), "int32")
                cand_sh = T.alloc_shared((1,), "int32")
                cnt_sh = T.alloc_shared((1,), "int32")
                kstart_sh = T.alloc_shared((1,), "int32")
                kend_sh = T.alloc_shared((1,), "int32")
                fstart_sh = T.alloc_shared((1,), "int32")
                fend_sh = T.alloc_shared((1,), "int32")
                fclosed_sh = T.alloc_shared((1,), "int32")

            q_seg_min = QStats[bz, qb, 0]
            q_seg_max = QStats[bz, qb, 1]
            q_pos_min = T.Cast("int64", QStats[bz, qb, 2])
            q_pos_max = T.Cast("int64", QStats[bz, qb, 3])
            q_flags = QStats[bz, qb, 4]
            q_has_valid = q_flags & 1
            q_all_valid = q_flags & 2

            if u_layout:
                if lb_bcast:
                    lb_b = 0
                else:
                    lb_b = bz
                lay_lb = LayoutLB[lb_b, qb]
                lay_ub = LayoutUB[lb_b, qb]

            if u_mask:
                if tid == 0:
                    cnt_sh[0] = 0
                    kstart_sh[0] = 0
                    kend_sh[0] = 0
                    fstart_sh[0] = 0
                    fend_sh[0] = 0
                    fclosed_sh[0] = 0
                    ActiveEntries[bz, qb, 0] = 0
                T.sync_threads()

                if mb_bcast:
                    mb = 0
                else:
                    mb = bz
                q_base = qb * BM

                for kb in T.serial(NB_K):
                    if tid == 0:
                        k_flags = KStats[bz, kb, 4]
                        k_has_valid = k_flags & 1
                        cand = T.alloc_var("int32")
                        cand = 1
                        if (q_has_valid == 0) | (k_has_valid == 0):
                            cand = 0
                        if u_layout:
                            if (kb < lay_lb) | (kb >= lay_ub):
                                cand = 0
                        if cand != 0:
                            k_seg_min = KStats[bz, kb, 0]
                            k_seg_max = KStats[bz, kb, 1]
                            k_pos_min = T.Cast("int64", KStats[bz, kb, 2])
                            k_pos_max = T.Cast("int64", KStats[bz, kb, 3])
                            if u_seg:
                                if (k_seg_min > q_seg_max) | (q_seg_min > k_seg_max):
                                    cand = 0
                            if u_causal:
                                if k_pos_min > q_pos_max:
                                    cand = 0
                            if has_wl:
                                if k_pos_max < q_pos_min - T.Cast("int64", wl_i64):
                                    cand = 0
                            if has_wr:
                                if k_pos_min > q_pos_max + T.Cast("int64", wr_i64):
                                    cand = 0
                        cand_sh[0] = cand
                    T.sync_threads()

                    if cand_sh[0] != 0:
                        k_base = kb * BN
                        l_any = T.alloc_var("int32")
                        l_all = T.alloc_var("int32")
                        l_any = 0
                        l_all = 1
                        for step in T.serial(MASK_STEPS):
                            flat = step * THR + tid
                            if flat < MASK_ELEMS:
                                j = flat % BN
                                rem = flat // BN
                                i = rem % BM
                                mh = rem // BM
                                qi = q_base + i
                                kj = k_base + j
                                if (qi < NQ) & (kj < NK):
                                    if mq_bcast:
                                        mq = 0
                                    else:
                                        mq = qi
                                    if mk_bcast:
                                        mk = 0
                                    else:
                                        mk = kj
                                    mv = T.Cast("int32", AttentionMask[mb, mh, mq, mk])
                                    if mv != 0:
                                        l_any = 1
                                    else:
                                        l_all = 0
                                else:
                                    l_all = 0
                        any_sh[tid] = l_any
                        all_sh[tid] = l_all
                        T.sync_threads()

                        if tid == 0:
                            m_any = T.alloc_var("int32")
                            m_all = T.alloc_var("int32")
                            m_any = 0
                            m_all = 1
                            for t in T.serial(THR):
                                if any_sh[t] != 0:
                                    m_any = 1
                                if all_sh[t] == 0:
                                    m_all = 0
                            if m_any != 0:
                                k_flags = KStats[bz, kb, 4]
                                k_all_valid = k_flags & 2
                                k_seg_min = KStats[bz, kb, 0]
                                k_seg_max = KStats[bz, kb, 1]
                                k_pos_min = T.Cast("int64", KStats[bz, kb, 2])
                                k_pos_max = T.Cast("int64", KStats[bz, kb, 3])
                                is_full = T.alloc_var("int32")
                                is_full = m_all
                                if (q_all_valid == 0) | (k_all_valid == 0):
                                    is_full = 0
                                if u_seg:
                                    if (q_seg_min != q_seg_max) | (k_seg_min != k_seg_max) | (q_seg_min != k_seg_min):
                                        is_full = 0
                                if u_causal:
                                    if k_pos_max > q_pos_min:
                                        is_full = 0
                                if has_wl:
                                    if k_pos_min < q_pos_max - T.Cast("int64", wl_i64):
                                        is_full = 0
                                if has_wr:
                                    if k_pos_max > q_pos_min + T.Cast("int64", wr_i64):
                                        is_full = 0

                                c = cnt_sh[0]
                                ActiveEntries[bz, qb, c] = (kb << 1) | is_full
                                if c == 0:
                                    kstart_sh[0] = kb
                                kend_sh[0] = kb + 1
                                cnt_sh[0] = c + 1

                                if (is_full != 0) & (fclosed_sh[0] == 0):
                                    if fend_sh[0] == 0:
                                        fstart_sh[0] = kb
                                        fend_sh[0] = kb + 1
                                    elif kb == fend_sh[0]:
                                        fend_sh[0] = kb + 1
                                    else:
                                        fclosed_sh[0] = 1
                        T.sync_threads()

                if tid == 0:
                    ActiveCounts[bz, qb] = cnt_sh[0]
                    BlockBounds[bz, qb, 0] = kstart_sh[0]
                    BlockBounds[bz, qb, 1] = kend_sh[0]
                    BlockBounds[bz, qb, 2] = fstart_sh[0]
                    BlockBounds[bz, qb, 3] = fend_sh[0]
            else:
                if tid == 0:
                    cnt = T.alloc_var("int32")
                    k_start = T.alloc_var("int32")
                    k_end = T.alloc_var("int32")
                    f_start = T.alloc_var("int32")
                    f_end = T.alloc_var("int32")
                    f_closed = T.alloc_var("int32")
                    cnt = 0
                    k_start = 0
                    k_end = 0
                    f_start = 0
                    f_end = 0
                    f_closed = 0
                    ActiveEntries[bz, qb, 0] = 0

                    if q_has_valid != 0:
                        for kb in T.serial(NB_K):
                            k_flags = KStats[bz, kb, 4]
                            k_has_valid = k_flags & 1
                            k_all_valid = k_flags & 2
                            active = T.alloc_var("int32")
                            active = T.if_then_else(k_has_valid != 0, 1, 0)
                            if u_layout:
                                if (kb < lay_lb) | (kb >= lay_ub):
                                    active = 0
                            if active != 0:
                                k_seg_min = KStats[bz, kb, 0]
                                k_seg_max = KStats[bz, kb, 1]
                                k_pos_min = T.Cast("int64", KStats[bz, kb, 2])
                                k_pos_max = T.Cast("int64", KStats[bz, kb, 3])
                                if u_seg:
                                    if (k_seg_min > q_seg_max) | (q_seg_min > k_seg_max):
                                        active = 0
                                if u_causal:
                                    if k_pos_min > q_pos_max:
                                        active = 0
                                if has_wl:
                                    if k_pos_max < q_pos_min - T.Cast("int64", wl_i64):
                                        active = 0
                                if has_wr:
                                    if k_pos_min > q_pos_max + T.Cast("int64", wr_i64):
                                        active = 0
                                if active != 0:
                                    is_full = T.alloc_var("int32")
                                    is_full = T.if_then_else((q_all_valid != 0) & (k_all_valid != 0), 1, 0)
                                    if u_seg:
                                        if (
                                            (q_seg_min != q_seg_max)
                                            | (k_seg_min != k_seg_max)
                                            | (q_seg_min != k_seg_min)
                                        ):
                                            is_full = 0
                                    if u_causal:
                                        if k_pos_max > q_pos_min:
                                            is_full = 0
                                    if has_wl:
                                        if k_pos_min < q_pos_max - T.Cast("int64", wl_i64):
                                            is_full = 0
                                    if has_wr:
                                        if k_pos_max > q_pos_min + T.Cast("int64", wr_i64):
                                            is_full = 0

                                    ActiveEntries[bz, qb, cnt] = (kb << 1) | is_full
                                    if cnt == 0:
                                        k_start = kb
                                    k_end = kb + 1
                                    cnt = cnt + 1

                                    if (is_full != 0) & (f_closed == 0):
                                        if f_end == 0:
                                            f_start = kb
                                            f_end = kb + 1
                                        elif kb == f_end:
                                            f_end = kb + 1
                                        else:
                                            f_closed = 1

                    ActiveCounts[bz, qb] = cnt
                    BlockBounds[bz, qb, 0] = k_start
                    BlockBounds[bz, qb, 1] = k_end
                    BlockBounds[bz, qb, 2] = f_start
                    BlockBounds[bz, qb, 3] = f_end

    return bs_build_fwd_csr


def make_bs_build_dkv_csr_prim_func(
    *,
    batch: int,
    seq_len_q: int,
    seq_len_k: int,
    block_m: int,
    block_n: int,
    use_segments: bool,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_layout: bool,
    layout_batch: int,
    threads: int = 128,
):
    """Build compact active-Q-block CSR and contiguous ``BlockBounds`` per KV block.

    Exact transpose of :func:`make_bs_build_fwd_csr_prim_func`, called lazily
    only during backward so inference / forward-only pays zero transpose cost.

    Grid: ``(ceildiv(seq_len_k, block_n), batch)``.

    Buffer contract (``out_idx=None``):
        ``(QStats, KStats, AttentionMask, LayoutLB, LayoutUB, ActiveEntries, ActiveCounts, BlockBounds)``
    """
    B = int(batch)
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    BM = int(block_m)
    BN = int(block_n)
    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    MB, MH, MQ, MK = (int(x) for x in mask_shape)
    mask_ts = _scalar_dtype_str(mask_dtype)
    LB_B = int(layout_batch) if use_layout else 1
    LB_Q = NB_Q if use_layout else 1
    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    wl_i64 = int(window[0]) if has_wl else 0
    wr_i64 = int(window[1]) if has_wr else 0
    u_seg = bool(use_segments)
    u_causal = bool(causal)
    u_mask = bool(use_mask)
    u_layout = bool(use_layout)
    mb_bcast = MB == 1
    mq_bcast = MQ == 1
    mk_bcast = MK == 1
    lb_bcast = LB_B == 1
    THR = int(threads) if u_mask else 32
    MASK_ELEMS = MH * BM * BN
    MASK_STEPS = (MASK_ELEMS + THR - 1) // THR

    @T.prim_func
    def bs_build_dkv_csr(
        QStats: T.Tensor((B, NB_Q, 5), "int32"),
        KStats: T.Tensor((B, NB_K, 5), "int32"),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        LayoutLB: T.Tensor((LB_B, LB_Q), "int32"),
        LayoutUB: T.Tensor((LB_B, LB_Q), "int32"),
        ActiveEntries: T.Tensor((B, NB_K, NB_Q), "int32"),
        ActiveCounts: T.Tensor((B, NB_K), "int32"),
        BlockBounds: T.Tensor((B, NB_K, 4), "int32"),
    ):
        with T.Kernel(NB_K, B, threads=THR) as (kb, bz):
            tid = T.get_thread_binding(0)
            if u_mask:
                any_sh = T.alloc_shared((THR,), "int32")
                all_sh = T.alloc_shared((THR,), "int32")
                cand_sh = T.alloc_shared((1,), "int32")
                cnt_sh = T.alloc_shared((1,), "int32")
                qstart_sh = T.alloc_shared((1,), "int32")
                qend_sh = T.alloc_shared((1,), "int32")
                fstart_sh = T.alloc_shared((1,), "int32")
                fend_sh = T.alloc_shared((1,), "int32")
                fclosed_sh = T.alloc_shared((1,), "int32")

            k_seg_min = KStats[bz, kb, 0]
            k_seg_max = KStats[bz, kb, 1]
            k_pos_min = T.Cast("int64", KStats[bz, kb, 2])
            k_pos_max = T.Cast("int64", KStats[bz, kb, 3])
            k_flags = KStats[bz, kb, 4]
            k_has_valid = k_flags & 1
            k_all_valid = k_flags & 2

            if u_layout:
                if lb_bcast:
                    lb_b = 0
                else:
                    lb_b = bz

            if u_mask:
                if tid == 0:
                    cnt_sh[0] = 0
                    qstart_sh[0] = 0
                    qend_sh[0] = 0
                    fstart_sh[0] = 0
                    fend_sh[0] = 0
                    fclosed_sh[0] = 0
                    ActiveEntries[bz, kb, 0] = 0
                T.sync_threads()

                if mb_bcast:
                    mb = 0
                else:
                    mb = bz
                k_base = kb * BN

                for qb in T.serial(NB_Q):
                    if tid == 0:
                        q_flags = QStats[bz, qb, 4]
                        q_has_valid = q_flags & 1
                        cand = T.alloc_var("int32")
                        cand = 1
                        if (k_has_valid == 0) | (q_has_valid == 0):
                            cand = 0
                        if u_layout:
                            if (kb < LayoutLB[lb_b, qb]) | (kb >= LayoutUB[lb_b, qb]):
                                cand = 0
                        if cand != 0:
                            q_seg_min = QStats[bz, qb, 0]
                            q_seg_max = QStats[bz, qb, 1]
                            q_pos_min = T.Cast("int64", QStats[bz, qb, 2])
                            q_pos_max = T.Cast("int64", QStats[bz, qb, 3])
                            if u_seg:
                                if (k_seg_min > q_seg_max) | (q_seg_min > k_seg_max):
                                    cand = 0
                            if u_causal:
                                if k_pos_min > q_pos_max:
                                    cand = 0
                            if has_wl:
                                if k_pos_max < q_pos_min - T.Cast("int64", wl_i64):
                                    cand = 0
                            if has_wr:
                                if k_pos_min > q_pos_max + T.Cast("int64", wr_i64):
                                    cand = 0
                        cand_sh[0] = cand
                    T.sync_threads()

                    if cand_sh[0] != 0:
                        q_base = qb * BM
                        l_any = T.alloc_var("int32")
                        l_all = T.alloc_var("int32")
                        l_any = 0
                        l_all = 1
                        for step in T.serial(MASK_STEPS):
                            flat = step * THR + tid
                            if flat < MASK_ELEMS:
                                j = flat % BN
                                rem = flat // BN
                                i = rem % BM
                                mh = rem // BM
                                qi = q_base + i
                                kj = k_base + j
                                if (qi < NQ) & (kj < NK):
                                    if mq_bcast:
                                        mq = 0
                                    else:
                                        mq = qi
                                    if mk_bcast:
                                        mk = 0
                                    else:
                                        mk = kj
                                    mv = T.Cast("int32", AttentionMask[mb, mh, mq, mk])
                                    if mv != 0:
                                        l_any = 1
                                    else:
                                        l_all = 0
                                else:
                                    l_all = 0
                        any_sh[tid] = l_any
                        all_sh[tid] = l_all
                        T.sync_threads()

                        if tid == 0:
                            m_any = T.alloc_var("int32")
                            m_all = T.alloc_var("int32")
                            m_any = 0
                            m_all = 1
                            for t in T.serial(THR):
                                if any_sh[t] != 0:
                                    m_any = 1
                                if all_sh[t] == 0:
                                    m_all = 0
                            if m_any != 0:
                                q_flags = QStats[bz, qb, 4]
                                q_all_valid = q_flags & 2
                                q_seg_min = QStats[bz, qb, 0]
                                q_seg_max = QStats[bz, qb, 1]
                                q_pos_min = T.Cast("int64", QStats[bz, qb, 2])
                                q_pos_max = T.Cast("int64", QStats[bz, qb, 3])
                                is_full = T.alloc_var("int32")
                                is_full = m_all
                                if (q_all_valid == 0) | (k_all_valid == 0):
                                    is_full = 0
                                if u_seg:
                                    if (q_seg_min != q_seg_max) | (k_seg_min != k_seg_max) | (q_seg_min != k_seg_min):
                                        is_full = 0
                                if u_causal:
                                    if k_pos_max > q_pos_min:
                                        is_full = 0
                                if has_wl:
                                    if k_pos_min < q_pos_max - T.Cast("int64", wl_i64):
                                        is_full = 0
                                if has_wr:
                                    if k_pos_max > q_pos_min + T.Cast("int64", wr_i64):
                                        is_full = 0

                                c = cnt_sh[0]
                                ActiveEntries[bz, kb, c] = (qb << 1) | is_full
                                if c == 0:
                                    qstart_sh[0] = qb
                                qend_sh[0] = qb + 1
                                cnt_sh[0] = c + 1

                                if (is_full != 0) & (fclosed_sh[0] == 0):
                                    if fend_sh[0] == 0:
                                        fstart_sh[0] = qb
                                        fend_sh[0] = qb + 1
                                    elif qb == fend_sh[0]:
                                        fend_sh[0] = qb + 1
                                    else:
                                        fclosed_sh[0] = 1
                        T.sync_threads()

                if tid == 0:
                    ActiveCounts[bz, kb] = cnt_sh[0]
                    BlockBounds[bz, kb, 0] = qstart_sh[0]
                    BlockBounds[bz, kb, 1] = qend_sh[0]
                    BlockBounds[bz, kb, 2] = fstart_sh[0]
                    BlockBounds[bz, kb, 3] = fend_sh[0]
            else:
                if tid == 0:
                    cnt = T.alloc_var("int32")
                    q_start = T.alloc_var("int32")
                    q_end = T.alloc_var("int32")
                    f_start = T.alloc_var("int32")
                    f_end = T.alloc_var("int32")
                    f_closed = T.alloc_var("int32")
                    cnt = 0
                    q_start = 0
                    q_end = 0
                    f_start = 0
                    f_end = 0
                    f_closed = 0
                    ActiveEntries[bz, kb, 0] = 0

                    if k_has_valid != 0:
                        for qb in T.serial(NB_Q):
                            q_flags = QStats[bz, qb, 4]
                            q_has_valid = q_flags & 1
                            q_all_valid = q_flags & 2
                            active = T.alloc_var("int32")
                            active = T.if_then_else(q_has_valid != 0, 1, 0)
                            if u_layout:
                                if (kb < LayoutLB[lb_b, qb]) | (kb >= LayoutUB[lb_b, qb]):
                                    active = 0
                            if active != 0:
                                q_seg_min = QStats[bz, qb, 0]
                                q_seg_max = QStats[bz, qb, 1]
                                q_pos_min = T.Cast("int64", QStats[bz, qb, 2])
                                q_pos_max = T.Cast("int64", QStats[bz, qb, 3])
                                if u_seg:
                                    if (k_seg_min > q_seg_max) | (q_seg_min > k_seg_max):
                                        active = 0
                                if u_causal:
                                    if k_pos_min > q_pos_max:
                                        active = 0
                                if has_wl:
                                    if k_pos_max < q_pos_min - T.Cast("int64", wl_i64):
                                        active = 0
                                if has_wr:
                                    if k_pos_min > q_pos_max + T.Cast("int64", wr_i64):
                                        active = 0
                                if active != 0:
                                    is_full = T.alloc_var("int32")
                                    is_full = T.if_then_else((q_all_valid != 0) & (k_all_valid != 0), 1, 0)
                                    if u_seg:
                                        if (
                                            (q_seg_min != q_seg_max)
                                            | (k_seg_min != k_seg_max)
                                            | (q_seg_min != k_seg_min)
                                        ):
                                            is_full = 0
                                    if u_causal:
                                        if k_pos_max > q_pos_min:
                                            is_full = 0
                                    if has_wl:
                                        if k_pos_min < q_pos_max - T.Cast("int64", wl_i64):
                                            is_full = 0
                                    if has_wr:
                                        if k_pos_max > q_pos_min + T.Cast("int64", wr_i64):
                                            is_full = 0

                                    ActiveEntries[bz, kb, cnt] = (qb << 1) | is_full
                                    if cnt == 0:
                                        q_start = qb
                                    q_end = qb + 1
                                    cnt = cnt + 1

                                    if (is_full != 0) & (f_closed == 0):
                                        if f_end == 0:
                                            f_start = qb
                                            f_end = qb + 1
                                        elif qb == f_end:
                                            f_end = qb + 1
                                        else:
                                            f_closed = 1

                    ActiveCounts[bz, kb] = cnt
                    BlockBounds[bz, kb, 0] = q_start
                    BlockBounds[bz, kb, 1] = q_end
                    BlockBounds[bz, kb, 2] = f_start
                    BlockBounds[bz, kb, 3] = f_end

    return bs_build_dkv_csr


# =============================================================================
# 2. Shared Backward Utilities (BHTD layout)
# =============================================================================


def make_bs_bwd_preprocess_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    head_dim_v: int,
    block_m: int,
    dtype,
    threads: int = 128,
):
    """Build native BHTD ``Delta[b, h, q] = sum_d O * dO`` ``@T.prim_func``.

    Supports arbitrary ``head_dim_v`` (including non-16-aligned and ``> 256``)
    by tiling ``D_v`` in 128-wide slices when ``D_v > 256``.

    Buffer contract (``out_idx=None``):
        ``(O, dO, Delta)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    NQ = int(seq_len_q)
    DV = int(head_dim_v)
    BM = int(block_m)
    THR = int(threads)
    NB_Q = (NQ + BM - 1) // BM
    # TileLang warp-butterfly T.reduce_sum requires a power-of-2 reduction width
    # (e.g. DV=192 cannot reduce in a single 192-wide fragment). Keep the fast
    # single-tile TMA path for power-of-2 DV <= max_single_dv and tile all other
    # head dimensions in power-of-2 slices with clear=True + explicit accumulation.
    max_single_dv = 128 if ts == "float32" else 256
    is_pow2_dv = DV >= 16 and ((DV & (DV - 1)) == 0)
    large_dv = (DV > max_single_dv) or (not is_pow2_dv)
    if large_dv:
        D_TILE = 64 if (ts == "float32" or DV < 128) else 128
    else:
        D_TILE = DV
    d_aligned = (not large_dv) and (DV == D_TILE)
    use_tcopy = d_aligned and _can_tma_copy_2d(BM, D_TILE, ts)
    num_d_tiles = (DV + D_TILE - 1) // D_TILE

    @T.prim_func
    def bs_bwd_preprocess(
        O: T.Tensor((B, H, NQ, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        Delta: T.Tensor((B, H, NQ), accum),
    ):
        with T.Kernel(NB_Q, H, B, threads=THR) as (mx, by, bz):
            q_base = mx * BM
            o_sh = T.alloc_shared((BM, D_TILE), ts)
            do_sh = T.alloc_shared((BM, D_TILE), ts)
            prod = T.alloc_fragment((BM, D_TILE), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            acc = T.alloc_fragment((BM,), accum)

            if not large_dv:
                if use_tcopy:
                    T.copy(O[bz, by, q_base : q_base + BM, :], o_sh)
                    T.copy(dO[bz, by, q_base : q_base + BM, :], do_sh)
                else:
                    T.clear(o_sh)
                    T.clear(do_sh)
                    for i, d in T.Parallel(BM, D_TILE):
                        qi = q_base + i
                        if (qi < NQ) & (d < DV):
                            o_sh[i, d] = O[bz, by, qi, d]
                            do_sh[i, d] = dO[bz, by, qi, d]
                for i, d in T.Parallel(BM, D_TILE):
                    prod[i, d] = T.Cast(accum, o_sh[i, d]) * T.Cast(accum, do_sh[i, d])
                T.reduce_sum(prod, row_sum, dim=1, clear=True)
                for i in T.Parallel(BM):
                    qi = q_base + i
                    if qi < NQ:
                        Delta[bz, by, qi] = row_sum[i]
            else:
                T.fill(acc, 0)
                for dt in T.serial(num_d_tiles):
                    d_base = dt * D_TILE
                    T.clear(o_sh)
                    T.clear(do_sh)
                    for i, d in T.Parallel(BM, D_TILE):
                        qi = q_base + i
                        gd = d_base + d
                        if (qi < NQ) & (gd < DV):
                            o_sh[i, d] = O[bz, by, qi, gd]
                            do_sh[i, d] = dO[bz, by, qi, gd]
                    for i, d in T.Parallel(BM, D_TILE):
                        prod[i, d] = T.Cast(accum, o_sh[i, d]) * T.Cast(accum, do_sh[i, d])
                    T.reduce_sum(prod, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        acc[i] = acc[i] + row_sum[i]
                for i in T.Parallel(BM):
                    qi = q_base + i
                    if qi < NQ:
                        Delta[bz, by, qi] = acc[i]

    return bs_bwd_preprocess


def make_bs_bwd_dsink_prim_func(
    *,
    batch: int,
    num_heads: int,
    seq_len_q: int,
    threads: int = 256,
):
    """Build per-head sink gradient ``dSink[h] = -sum_{b,q} p_sink * Delta`` ``@T.prim_func``.

    Uses a 256-thread SMEM binary-tree reduction with zero atomics. Disabled
    (``-inf``) sinks and empty/masked rows (``L == -inf``) contribute exact ``0.0``.

    Buffer contract (``out_idx=None``):
        ``(Sink, L, Delta, dSink)``
    """
    accum = "float32"
    B, H, NQ = int(batch), int(num_heads), int(seq_len_q)
    TOTAL = B * NQ
    THR = int(threads)
    STRIDE_ITERS = THR.bit_length() - 1
    HALF_THR = THR // 2
    LOG2E = _LOG2E
    EXP2_MIN = _EXP2_MIN

    @T.prim_func
    def bs_bwd_dsink(
        Sink: T.Tensor((H,), accum),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        dSink: T.Tensor((H,), accum),
    ):
        with T.Kernel(H, threads=THR) as (by,):
            tid = T.get_thread_binding(0)
            red_sh = T.alloc_shared((THR,), accum)
            acc_v = T.alloc_var(accum)
            sink_v = T.alloc_var(accum)
            sink_v = Sink[by]
            acc_v = 0.0

            if sink_v > -1.0e30:
                sink_log2 = sink_v * LOG2E
                for step in T.serial(T.ceildiv(TOTAL, THR)):
                    flat = step * THR + tid
                    if flat < TOTAL:
                        bz = flat // NQ
                        qi = flat - bz * NQ
                        l_val = L[bz, by, qi]
                        if l_val > -1.0e30:
                            diff = sink_log2 - l_val
                            p_sink = T.if_then_else(diff > EXP2_MIN, T.exp2(diff), 0.0)
                            acc_v = acc_v + p_sink * Delta[bz, by, qi]

            red_sh[tid] = acc_v
            T.sync_threads()

            for s_idx in T.serial(STRIDE_ITERS):
                stride = HALF_THR >> s_idx
                if tid < stride:
                    red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                T.sync_threads()

            if tid == 0:
                dSink[by] = -red_sh[0]

    return bs_bwd_dsink


def make_bs_bwd_reduce_dkdv_prim_func(
    *,
    batch: int,
    num_kv_heads: int,
    g_splits: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_n: int,
    dtype,
    threads: int = 256,
):
    """Reduce zero-atomic GQA ``dK``/``dV`` partials into native BHTD outputs.

    Buffer contract (``out_idx=None``):
        ``(dK_part, dV_part, dK, dV)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    HK = int(num_kv_heads)
    GS = int(g_splits)
    H_GRID = HK * GS
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BN = min(int(block_n), 64)
    NB_K = (NK + BN - 1) // BN
    THR = int(threads)

    @T.prim_func
    def bs_bwd_reduce_dkdv(
        dK_part: T.Tensor((B, H_GRID, NK, DQK), accum),
        dV_part: T.Tensor((B, H_GRID, NK, DV), accum),
        dK: T.Tensor((B, HK, NK, DQK), ts),
        dV: T.Tensor((B, HK, NK, DV), ts),
    ):
        with T.Kernel(HK, NB_K, B, threads=THR) as (hk, kx, bz):
            k_base = kx * BN
            dk_acc = T.alloc_fragment((BN, DQK), accum)
            T.fill(dk_acc, 0)
            for gs in T.serial(GS):
                h_src = hk * GS + gs
                for i, d in T.Parallel(BN, DQK):
                    ki = k_base + i
                    if ki < NK:
                        dk_acc[i, d] = dk_acc[i, d] + dK_part[bz, h_src, ki, d]
            for i, d in T.Parallel(BN, DQK):
                ki = k_base + i
                if ki < NK:
                    dK[bz, hk, ki, d] = T.Cast(ts, dk_acc[i, d])

            dv_acc = T.alloc_fragment((BN, DV), accum)
            T.fill(dv_acc, 0)
            for gs in T.serial(GS):
                h_src = hk * GS + gs
                for i, d in T.Parallel(BN, DV):
                    ki = k_base + i
                    if ki < NK:
                        dv_acc[i, d] = dv_acc[i, d] + dV_part[bz, h_src, ki, d]
            for i, d in T.Parallel(BN, DV):
                ki = k_base + i
                if ki < NK:
                    dV[bz, hk, ki, d] = T.Cast(ts, dv_acc[i, d])

    return bs_bwd_reduce_dkdv


# =============================================================================
# 3. Blackwell SM100/SM103 TMEM + tcgen05 + WS + TMA Kernels (Native BHTD)
# =============================================================================


def make_bs_fwd_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int = 128,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None = None,
    use_bounds: bool = False,
    use_segments: bool = False,
    has_q_seg: bool = False,
    has_kv_seg: bool = False,
    q_seg_batch: int = 1,
    kv_seg_batch: int = 1,
    use_positions: bool = False,
    has_q_pos: bool = False,
    has_kv_pos: bool = False,
    q_pos_batch: int = 1,
    kv_pos_batch: int = 1,
    logits_soft_cap: float | None = None,
    use_softmax_aux: bool = False,
    dtype,
    num_stages: int = 2,
    threads: int = 128,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` native BHTD forward ``@T.prim_func``.

    Operates directly on ``(B, H, N, D)`` (contiguous 2D ``(N, D)`` TMA loads,
    zero layout transposes). Supports both:
    - Analytical mode (``use_bounds=False``): Splash top-left causal
      (``k_idx <= q_idx``) + optional sliding window with zero metadata launch.
    - Block-bounds sparse mode (``use_bounds=True``): packed segments, custom
      ``q_positions``/``kv_positions``, ``qkv_layouts``, ``logits_soft_cap``,
      and ``softmax_aux`` with block-level skipping and CTA-uniform
      interior-tile unmasked fast paths.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, QSeg, KVSeg, QPos, KVPos, BlockBounds, SoftmaxAux, O, L)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim_qk=DQK,
        head_dim_v=DV,
        tmem_rows=BM,
        inner_tile=BN,
        threads=THR,
        kernel_name="bs_fwd_sm100_tmem",
    )

    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap
    fast_scale = (scale_f > 0.0) and (not use_cap)

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_bounds = bool(use_bounds)
    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    u_pos = bool(use_positions)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)
    u_sink = bool(use_softmax_aux)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    BB_B = B if u_bounds else 1
    BB_Q = NB_Q if u_bounds else 1
    AUX_H = H if u_sink else 1

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1

    split_qk = DQK > 128
    DQK0 = 128 if split_qk else DQK
    DQK1 = (DQK - 128) if split_qk else 0
    split_v = DV > 128
    DV0 = 128 if split_v else DV
    DV1 = (DV - 128) if split_v else 0

    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and (not use_window) and (not u_bounds))
    single_k_tile = NB_K == 1
    share_spv_local = (not split_v) and (BN == DV)
    has_any_mask = bool(causal or use_window or u_seg or u_pos or u_bounds or (not nk_aligned))
    can_be_empty = bool(use_window or u_seg or u_pos or u_bounds)
    need_empty_guard = bool(can_be_empty or u_sink or (not fast_scale))
    fast_causal_only = bool(causal and (not use_window) and (not u_bounds) and (not u_seg) and (not u_pos))

    if single_k_tile:
        pipe_stages = 1
    else:
        if u_bounds:
            min_active = 1
        elif causal or use_window:
            min_active = 2 if ((not use_window) and BM >= 2 * BN and NK >= 2 * BN) else 1
        else:
            min_active = NB_K
        pipe_stages = max(1, min(int(num_stages), min_active + 1, NB_K))

    @T.prim_func
    def bs_fwd_sm100_tmem(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        BlockBounds: T.Tensor((BB_B, BB_Q, 4), "int32"),
        SoftmaxAux: T.Tensor((AUX_H,), accum),
        O: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
    ):
        # KV-head-outer CTA scheduling keeps all 148 B300 SMs on 1 KV head at a time
        # (21 MiB K+V << 128 MiB L2 on MHA H=HK=32; full G-head L2 sharing on GQA).
        with T.Kernel(G * NB_Q, HK, B, threads=THR) as (gx_raw, kv_head, bz):
            if G == 1:
                bx_raw = gx_raw
                by = kv_head
            else:
                bx_raw = gx_raw // G
                by = kv_head * G + (gx_raw - bx_raw * G)
            if reverse_q:
                bx = NB_Q - 1 - bx_raw
            else:
                bx = bx_raw
            q_base = bx * BM

            # 2D SMEM tiles only (all >= 8 KiB, exact 1024B multiples for TMA + tcgen05)
            if split_qk:
                Q0_shared = T.alloc_shared((BM, DQK0), ts)
                Q1_shared = T.alloc_shared((BM, DQK1), ts)
                K0_shared = T.alloc_shared((BN, DQK0), ts)
                K1_shared = T.alloc_shared((BN, DQK1), ts)
            else:
                Q_shared = T.alloc_shared((BM, DQK), ts)
                K_shared = T.alloc_shared((BN, DQK), ts)
            if split_v:
                V0_shared = T.alloc_shared((BN, DV0), ts)
                V1_shared = T.alloc_shared((BN, DV1), ts)
            else:
                V_shared = T.alloc_shared((BN, DV), ts)
            P_shared = T.alloc_shared((BM, BN), ts)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; <= 384 cols <= 512)
            if split_v:
                PV0_tmem = T.alloc_tmem((BM, DV0), accum)
                PV1_tmem = T.alloc_tmem((BM, DV1), accum)
                mbar_pv0 = T.alloc_barrier(1)
                mbar_pv1 = T.alloc_barrier(1)
            else:
                PV_tmem = T.alloc_tmem((BM, DV), accum)
                mbar_pv = T.alloc_barrier(1)
            S_tmem = T.alloc_tmem((BM, BN), accum)
            mbar_s = T.alloc_barrier(1)
            if split_qk:
                S1_tmem = T.alloc_tmem((BM, BN), accum)
                mbar_s1 = T.alloc_barrier(1)

            S_local = T.alloc_fragment((BM, BN), accum)
            if split_qk:
                S1_local = T.alloc_fragment((BM, BN), accum)
            if split_v:
                PV_local = T.alloc_fragment((BM, DV0), accum)
                O0_local = T.alloc_fragment((BM, DV0), accum)
                O1_local = T.alloc_fragment((BM, DV1), accum)
            else:
                if not share_spv_local:
                    PV_local = T.alloc_fragment((BM, DV), accum)
                O_local = T.alloc_fragment((BM, DV), accum)
            m_local = T.alloc_fragment((BM,), accum)
            row_max = T.alloc_fragment((BM,), accum)
            if need_empty_guard:
                shift = T.alloc_fragment((BM,), accum)
            l_local = T.alloc_fragment((BM,), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            alpha = T.alloc_fragment((BM,), accum)

            if split_qk:
                T.copy(Q[bz, by, q_base : q_base + BM, 0:DQK0], Q0_shared)
                T.copy(Q[bz, by, q_base : q_base + BM, DQK0:DQK], Q1_shared)
            else:
                T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
            if split_v:
                T.fill(O0_local, 0)
                T.fill(O1_local, 0)
            else:
                T.fill(O_local, 0)
            T.fill(l_local, 0)
            T.fill(m_local, -T.infinity(accum))

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz

            if u_bounds:
                k_start_b = BlockBounds[bz, bx, 0]
                k_end_b = BlockBounds[bz, bx, 1]
                full_start_b = BlockBounds[bz, bx, 2]
                full_end_b = BlockBounds[bz, bx, 3]
                has_k_range = k_end_b > k_start_b
                k_tile_start = T.if_then_else(has_k_range, k_start_b, 0)
                loop_count = T.max(1, k_end_b - k_start_b)
            else:
                if use_window:
                    k_lo = T.max(0, q_base - wl_i)
                    k_hi_w = T.min(NK, q_base + BM + wr_i)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM)
                else:
                    k_hi = k_hi_w
                has_k_range = k_hi > k_lo
                k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                loop_count = T.max(1, k_tile_end - k_tile_start)

            if single_k_tile:
                if split_qk:
                    T.copy(K[bz, kv_head, 0:BN, 0:DQK0], K0_shared)
                    T.copy(K[bz, kv_head, 0:BN, DQK0:DQK], K1_shared)
                else:
                    T.copy(K[bz, kv_head, 0:BN, :], K_shared)
                if split_v:
                    T.copy(V[bz, kv_head, 0:BN, 0:DV0], V0_shared)
                    T.copy(V[bz, kv_head, 0:BN, DV0:DV], V1_shared)
                else:
                    T.copy(V[bz, kv_head, 0:BN, :], V_shared)
                if split_qk:
                    T.gemm(Q1_shared, K1_shared, S1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                    T.gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.copy(S1_tmem, S1_local)
                    T.copy(S_tmem, S_local)
                    for i, j in T.Parallel(BM, BN):
                        S_local[i, j] = S_local[i, j] + S1_local[i, j]
                else:
                    T.gemm(Q_shared, K_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.copy(S_tmem, S_local)

                if fast_scale:
                    if has_any_mask:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            qc = T.min(qi, NQ - 1)
                            kc = T.min(j, NK - 1)
                            valid = has_k_range
                            if not nk_aligned:
                                valid = valid & (j < NK)
                            if u_seg:
                                if hq_seg:
                                    qs = QSeg[qsb, qc]
                                else:
                                    qs = 1
                                if hkv_seg:
                                    ks = KVSeg[ksb, kc]
                                else:
                                    ks = 1
                                valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                            if causal or use_window:
                                if hq_pos:
                                    qp = T.Cast("int64", QPos[qpb, qc])
                                else:
                                    qp = T.Cast("int64", qi)
                                if hkv_pos:
                                    kp = T.Cast("int64", KVPos[kpb, kc])
                                else:
                                    kp = T.Cast("int64", j)
                                if causal:
                                    valid = valid & (kp <= qp)
                                if has_wl:
                                    valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                if has_wr:
                                    valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum))

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    if need_empty_guard:
                        for i in T.Parallel(BM):
                            m_old = m_local[i]
                            rm_scaled = T.if_then_else(
                                row_max[i] <= -1.0e30,
                                -T.infinity(accum),
                                row_max[i] * scale_log2e,
                            )
                            m_new = T.max(m_old, rm_scaled)
                            m_local[i] = m_new
                            shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                            shift[i] = shift_val
                            alpha[i] = T.exp2(m_old - shift_val)
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(S_local[i, j] * scale_log2e - shift[i])
                            S_local[i, j] = p_val
                            P_shared[i, j] = T.Cast(ts, p_val)
                    else:
                        for i in T.Parallel(BM):
                            m_old = m_local[i]
                            m_new = T.max(m_old, row_max[i] * scale_log2e)
                            m_local[i] = m_new
                            alpha[i] = T.exp2(m_old - m_new)
                        for i, j in T.Parallel(BM, BN):
                            p_val = T.exp2(S_local[i, j] * scale_log2e - m_local[i])
                            S_local[i, j] = p_val
                            P_shared[i, j] = T.Cast(ts, p_val)
                else:
                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        qc = T.min(qi, NQ - 1)
                        kc = T.min(j, NK - 1)
                        s = S_local[i, j] * scale_f
                        if use_cap:
                            x_c = s * inv_cap
                            ax_c = T.abs(x_c)
                            z_c = T.exp2(-2.0 * LOG2E * ax_c)
                            t_c = (1.0 - z_c) / (1.0 + z_c)
                            s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                        valid = has_k_range
                        if not nk_aligned:
                            valid = valid & (j < NK)
                        if u_seg:
                            if hq_seg:
                                qs = QSeg[qsb, qc]
                            else:
                                qs = 1
                            if hkv_seg:
                                ks = KVSeg[ksb, kc]
                            else:
                                ks = 1
                            valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                        if causal or use_window:
                            if hq_pos:
                                qp = T.Cast("int64", QPos[qpb, qc])
                            else:
                                qp = T.Cast("int64", qi)
                            if hkv_pos:
                                kp = T.Cast("int64", KVPos[kpb, kc])
                            else:
                                kp = T.Cast("int64", j)
                            if causal:
                                valid = valid & (kp <= qp)
                            if has_wl:
                                valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                            if has_wr:
                                valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                        S_local[i, j] = T.if_then_else(valid, s * LOG2E, -T.infinity(accum))

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_old = m_local[i]
                        m_new = T.max(m_old, row_max[i])
                        m_local[i] = m_new
                        shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                        shift[i] = shift_val
                        alpha[i] = T.exp2(m_old - shift_val)
                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(S_local[i, j] - shift[i])
                        S_local[i, j] = p_val
                        P_shared[i, j] = T.Cast(ts, p_val)

                if split_v:
                    T.gemm(P_shared, V0_shared, PV0_tmem, clear_accum=True, mbar=mbar_pv0[0])
                    T.gemm(P_shared, V1_shared, PV1_tmem, clear_accum=True, mbar=mbar_pv1[0])
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                    for i, d in T.Parallel(BM, DV0):
                        O0_local[i, d] = O0_local[i, d] * alpha[i]
                    for i, d in T.Parallel(BM, DV1):
                        O1_local[i, d] = O1_local[i, d] * alpha[i]
                    T.copy(PV0_tmem, PV_local)
                    for i, d in T.Parallel(BM, DV0):
                        O0_local[i, d] = O0_local[i, d] + PV_local[i, d]
                    T.copy(PV1_tmem, PV_local)
                    for i, d in T.Parallel(BM, DV1):
                        O1_local[i, d] = O1_local[i, d] + PV_local[i, d]
                else:
                    T.gemm(P_shared, V_shared, PV_tmem, clear_accum=True, mbar=mbar_pv[0])
                    T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                    for i, d in T.Parallel(BM, DV):
                        O_local[i, d] = O_local[i, d] * alpha[i]
                    if share_spv_local:
                        T.copy(PV_tmem, S_local)
                        for i, d in T.Parallel(BM, DV):
                            O_local[i, d] = O_local[i, d] + S_local[i, d]
                    else:
                        T.copy(PV_tmem, PV_local)
                        for i, d in T.Parallel(BM, DV):
                            O_local[i, d] = O_local[i, d] + PV_local[i, d]
            else:
                # Top-level T.Pipelined (loop_count >= 1 guaranteed): Blackwell
                # ProducerConsumerWarpSpecialized + hardware 2D TMA + tcgen05.mma.
                for k_step in T.Pipelined(loop_count, num_stages=pipe_stages):
                    if u_bounds or use_window:
                        k_tile = k_tile_start + k_step
                        k_base = k_tile * BN
                        if split_qk:
                            T.copy(K[bz, kv_head, k_base : k_base + BN, 0:DQK0], K0_shared)
                            T.copy(K[bz, kv_head, k_base : k_base + BN, DQK0:DQK], K1_shared)
                        else:
                            T.copy(K[bz, kv_head, k_base : k_base + BN, :], K_shared)
                        if split_v:
                            T.copy(V[bz, kv_head, k_base : k_base + BN, 0:DV0], V0_shared)
                            T.copy(V[bz, kv_head, k_base : k_base + BN, DV0:DV], V1_shared)
                        else:
                            T.copy(V[bz, kv_head, k_base : k_base + BN, :], V_shared)
                    else:
                        k_tile = k_step
                        k_base = k_step * BN
                        if split_qk:
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, 0:DQK0], K0_shared)
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, DQK0:DQK], K1_shared)
                        else:
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, :], K_shared)
                        if split_v:
                            T.copy(V[bz, kv_head, k_step * BN : (k_step + 1) * BN, 0:DV0], V0_shared)
                            T.copy(V[bz, kv_head, k_step * BN : (k_step + 1) * BN, DV0:DV], V1_shared)
                        else:
                            T.copy(V[bz, kv_head, k_step * BN : (k_step + 1) * BN, :], V_shared)

                    if split_qk:
                        T.gemm(Q1_shared, K1_shared, S1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                        T.gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.copy(S1_tmem, S1_local)
                        T.copy(S_tmem, S_local)
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = S_local[i, j] + S1_local[i, j]
                    else:
                        T.gemm(Q_shared, K_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.copy(S_tmem, S_local)

                    if fast_causal_only:
                        diag_thresh = q_base - k_base

                    if has_any_mask:
                        if u_bounds:
                            needs_mask = (k_end_b <= k_start_b) | (k_tile < full_start_b) | (k_tile >= full_end_b)
                        elif fast_causal_only:
                            if nk_aligned:
                                needs_mask = k_base + BN > q_base + 1
                            else:
                                needs_mask = (k_base + BN > q_base + 1) | (k_base + BN > NK)
                        else:
                            needs_mask = k_hi <= k_lo
                            if not nk_aligned:
                                needs_mask = needs_mask | (k_base + BN > NK)
                            if causal:
                                needs_mask = needs_mask | (k_base + BN > q_base + 1)
                            if has_wl:
                                needs_mask = needs_mask | (k_base < q_base + BM - 1 - wl_i)
                            if has_wr:
                                needs_mask = needs_mask | (k_base + BN > q_base + wr_i + 1)

                    if fast_scale:
                        if has_any_mask:
                            if needs_mask:
                                if fast_causal_only:
                                    if nk_aligned:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                j <= diag_thresh + i, S_local[i, j], -T.infinity(accum)
                                            )
                                    else:
                                        for i, j in T.Parallel(BM, BN):
                                            S_local[i, j] = T.if_then_else(
                                                (j <= diag_thresh + i) & (k_base + j < NK),
                                                S_local[i, j],
                                                -T.infinity(accum),
                                            )
                                else:
                                    for i, j in T.Parallel(BM, BN):
                                        qi = q_base + i
                                        kj = k_base + j
                                        qc = T.min(qi, NQ - 1)
                                        kc = T.min(kj, NK - 1)
                                        valid = has_k_range
                                        if not nk_aligned:
                                            valid = valid & (kj < NK)
                                        if u_seg:
                                            if hq_seg:
                                                qs = QSeg[qsb, qc]
                                            else:
                                                qs = 1
                                            if hkv_seg:
                                                ks = KVSeg[ksb, kc]
                                            else:
                                                ks = 1
                                            valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                                        if causal or use_window:
                                            if hq_pos:
                                                qp = T.Cast("int64", QPos[qpb, qc])
                                            else:
                                                qp = T.Cast("int64", qi)
                                            if hkv_pos:
                                                kp = T.Cast("int64", KVPos[kpb, kc])
                                            else:
                                                kp = T.Cast("int64", kj)
                                            if causal:
                                                valid = valid & (kp <= qp)
                                            if has_wl:
                                                valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                            if has_wr:
                                                valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                                        S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum))

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        if need_empty_guard:
                            for i in T.Parallel(BM):
                                m_old = m_local[i]
                                rm_scaled = T.if_then_else(
                                    row_max[i] <= -1.0e30,
                                    -T.infinity(accum),
                                    row_max[i] * scale_log2e,
                                )
                                m_new = T.max(m_old, rm_scaled)
                                m_local[i] = m_new
                                shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                                shift[i] = shift_val
                                alpha[i] = T.exp2(m_old - shift_val)
                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(S_local[i, j] * scale_log2e - shift[i])
                                S_local[i, j] = p_val
                                P_shared[i, j] = T.Cast(ts, p_val)
                        else:
                            for i in T.Parallel(BM):
                                m_old = m_local[i]
                                m_new = T.max(m_old, row_max[i] * scale_log2e)
                                m_local[i] = m_new
                                alpha[i] = T.exp2(m_old - m_new)
                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(S_local[i, j] * scale_log2e - m_local[i])
                                S_local[i, j] = p_val
                                P_shared[i, j] = T.Cast(ts, p_val)
                    else:
                        if has_any_mask:
                            if needs_mask:
                                for i, j in T.Parallel(BM, BN):
                                    qi = q_base + i
                                    kj = k_base + j
                                    qc = T.min(qi, NQ - 1)
                                    kc = T.min(kj, NK - 1)
                                    s = S_local[i, j] * scale_f
                                    if use_cap:
                                        x_c = s * inv_cap
                                        ax_c = T.abs(x_c)
                                        z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                        t_c = (1.0 - z_c) / (1.0 + z_c)
                                        s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                                    valid = has_k_range
                                    if not nk_aligned:
                                        valid = valid & (kj < NK)
                                    if u_seg:
                                        if hq_seg:
                                            qs = QSeg[qsb, qc]
                                        else:
                                            qs = 1
                                        if hkv_seg:
                                            ks = KVSeg[ksb, kc]
                                        else:
                                            ks = 1
                                        valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                                    if causal or use_window:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            valid = valid & (kp <= qp)
                                        if has_wl:
                                            valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                        if has_wr:
                                            valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                                    S_local[i, j] = T.if_then_else(valid, s * LOG2E, -T.infinity(accum))
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    s = S_local[i, j] * scale_f
                                    if use_cap:
                                        x_c = s * inv_cap
                                        ax_c = T.abs(x_c)
                                        z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                        t_c = (1.0 - z_c) / (1.0 + z_c)
                                        s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                                    S_local[i, j] = s * LOG2E
                        else:
                            for i, j in T.Parallel(BM, BN):
                                s = S_local[i, j] * scale_f
                                if use_cap:
                                    x_c = s * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_c = (1.0 - z_c) / (1.0 + z_c)
                                    s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                                S_local[i, j] = s * LOG2E

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        if need_empty_guard:
                            for i in T.Parallel(BM):
                                m_old = m_local[i]
                                m_new = T.max(m_old, row_max[i])
                                m_local[i] = m_new
                                shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                                shift[i] = shift_val
                                alpha[i] = T.exp2(m_old - shift_val)
                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(S_local[i, j] - shift[i])
                                S_local[i, j] = p_val
                                P_shared[i, j] = T.Cast(ts, p_val)
                        else:
                            for i in T.Parallel(BM):
                                m_old = m_local[i]
                                m_new = T.max(m_old, row_max[i])
                                m_local[i] = m_new
                                alpha[i] = T.exp2(m_old - m_new)
                            for i, j in T.Parallel(BM, BN):
                                p_val = T.exp2(S_local[i, j] - m_local[i])
                                S_local[i, j] = p_val
                                P_shared[i, j] = T.Cast(ts, p_val)

                    if split_v:
                        T.gemm(P_shared, V0_shared, PV0_tmem, clear_accum=True, mbar=mbar_pv0[0])
                        T.gemm(P_shared, V1_shared, PV1_tmem, clear_accum=True, mbar=mbar_pv1[0])
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BM):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BM, DV0):
                            O0_local[i, d] = O0_local[i, d] * alpha[i]
                        for i, d in T.Parallel(BM, DV1):
                            O1_local[i, d] = O1_local[i, d] * alpha[i]
                        T.copy(PV0_tmem, PV_local)
                        for i, d in T.Parallel(BM, DV0):
                            O0_local[i, d] = O0_local[i, d] + PV_local[i, d]
                        T.copy(PV1_tmem, PV_local)
                        for i, d in T.Parallel(BM, DV1):
                            O1_local[i, d] = O1_local[i, d] + PV_local[i, d]
                    else:
                        T.gemm(P_shared, V_shared, PV_tmem, clear_accum=True, mbar=mbar_pv[0])
                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BM):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                        for i, d in T.Parallel(BM, DV):
                            O_local[i, d] = O_local[i, d] * alpha[i]
                        if share_spv_local:
                            T.copy(PV_tmem, S_local)
                            for i, d in T.Parallel(BM, DV):
                                O_local[i, d] = O_local[i, d] + S_local[i, d]
                        else:
                            T.copy(PV_tmem, PV_local)
                            for i, d in T.Parallel(BM, DV):
                                O_local[i, d] = O_local[i, d] + PV_local[i, d]

            if u_sink:
                sink_v = SoftmaxAux[by]
                sink_log2 = sink_v * LOG2E
                sink_live = sink_v > -1.0e30
                for i in T.Parallel(BM):
                    has_any = m_local[i] > -1.0e30
                    sink_act = has_any & sink_live
                    m_old = m_local[i]
                    m_new = T.if_then_else(sink_act, T.max(m_old, sink_log2), m_old)
                    s_alpha = T.if_then_else(sink_act, T.exp2(m_old - m_new), 1.0)
                    s_mass = T.if_then_else(sink_act, T.exp2(sink_log2 - m_new), 0.0)
                    l_new = l_local[i] * s_alpha + s_mass
                    m_local[i] = m_new
                    l_local[i] = l_new
                    alpha[i] = T.if_then_else(has_any, s_alpha / T.max(l_new, 1e-30), 0.0)
                    q_idx = q_base + i
                    if nq_aligned:
                        L[bz, by, q_idx] = T.if_then_else(
                            has_any,
                            m_new + T.log2(T.max(l_new, 1e-30)),
                            -T.infinity(accum),
                        )
                    else:
                        if q_idx < NQ:
                            L[bz, by, q_idx] = T.if_then_else(
                                has_any,
                                m_new + T.log2(T.max(l_new, 1e-30)),
                                -T.infinity(accum),
                            )
            else:
                for i in T.Parallel(BM):
                    has_any = m_local[i] > -1.0e30
                    if need_empty_guard:
                        alpha[i] = T.if_then_else(has_any, 1.0 / T.max(l_local[i], 1e-30), 0.0)
                    else:
                        alpha[i] = 1.0 / T.max(l_local[i], 1e-30)
                    q_idx = q_base + i
                    if nq_aligned:
                        if need_empty_guard:
                            L[bz, by, q_idx] = T.if_then_else(
                                has_any,
                                m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                                -T.infinity(accum),
                            )
                        else:
                            L[bz, by, q_idx] = m_local[i] + T.log2(T.max(l_local[i], 1e-30))
                    else:
                        if q_idx < NQ:
                            if need_empty_guard:
                                L[bz, by, q_idx] = T.if_then_else(
                                    has_any,
                                    m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                                    -T.infinity(accum),
                                )
                            else:
                                L[bz, by, q_idx] = m_local[i] + T.log2(T.max(l_local[i], 1e-30))

            if split_v:
                if nq_aligned:
                    for i, d in T.Parallel(BM, DV0):
                        O[bz, by, q_base + i, d] = T.Cast(ts, O0_local[i, d] * alpha[i])
                    for i, d in T.Parallel(BM, DV1):
                        O[bz, by, q_base + i, DV0 + d] = T.Cast(ts, O1_local[i, d] * alpha[i])
                else:
                    for i, d in T.Parallel(BM, DV0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            O[bz, by, q_idx, d] = T.Cast(ts, O0_local[i, d] * alpha[i])
                    for i, d in T.Parallel(BM, DV1):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            O[bz, by, q_idx, DV0 + d] = T.Cast(ts, O1_local[i, d] * alpha[i])
            elif nq_aligned:
                for i, d in T.Parallel(BM, DV):
                    O[bz, by, q_base + i, d] = T.Cast(ts, O_local[i, d] * alpha[i])
            else:
                for i, d in T.Parallel(BM, DV):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        O[bz, by, q_idx, d] = T.Cast(ts, O_local[i, d] * alpha[i])

    return bs_fwd_sm100_tmem


def make_bs_bwd_dq_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int = 128,
    block_n: int = 64,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None = None,
    use_bounds: bool = False,
    use_segments: bool = False,
    has_q_seg: bool = False,
    has_kv_seg: bool = False,
    q_seg_batch: int = 1,
    kv_seg_batch: int = 1,
    use_positions: bool = False,
    has_q_pos: bool = False,
    has_kv_pos: bool = False,
    q_pos_batch: int = 1,
    kv_pos_batch: int = 1,
    logits_soft_cap: float | None = None,
    dtype,
    num_stages: int = 3,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` native BHTD ``dQ`` backward ``@T.prim_func``.

    Persistent ``dQ_tmem (128, D_qk)`` + dedicated ``S_tmem (128, BN)`` and
    ``dP_tmem (128, BN)`` (<= 320 TMEM cols), ``T.use_swizzle(panel_size=16)``,
    ``threads=256`` (``__launch_bounds__(384, 1)``), top-level TMA
    ``T.Pipelined``, and CTA-uniform interior-tile fast path.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, dO, L, Delta, QSeg, KVSeg, QPos, KVPos, BlockBounds, dQ)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim_qk=DQK,
        head_dim_v=DV,
        tmem_rows=BM,
        inner_tile=BN,
        threads=THR,
        kernel_name="bs_bwd_dq_sm100_tmem",
    )

    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_bounds = bool(use_bounds)
    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    u_pos = bool(use_positions)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    BB_B = B if u_bounds else 1
    BB_Q = NB_Q if u_bounds else 1

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1

    split_qk = DQK > 128
    DQK0 = 128 if split_qk else DQK
    DQK1 = (DQK - 128) if split_qk else 0
    is_d256 = (DQK == 256) and (DV == 256)

    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and (not use_window) and (not u_bounds))
    single_k_tile = NB_K == 1
    has_any_mask = bool(causal or use_window or u_seg or u_pos or u_bounds or (not nq_aligned) or (not nk_aligned))
    fast_causal_only = bool(causal and (not use_window) and (not u_bounds) and (not u_seg) and (not u_pos))
    reuse_s_for_dq1 = bool(split_qk and (BN == DQK1))

    if is_d256:
        D0 = 128

        @T.prim_func
        def bs_bwd_dq_d256_sm100_tmem(
            Q: T.Tensor((B, H, NQ, DQK), ts),
            K: T.Tensor((B, HK, NK, DQK), ts),
            V: T.Tensor((B, HK, NK, DV), ts),
            dO: T.Tensor((B, H, NQ, DV), ts),
            L: T.Tensor((B, H, NQ), accum),
            Delta: T.Tensor((B, H, NQ), accum),
            QSeg: T.Tensor((QSB, QSN), "int32"),
            KVSeg: T.Tensor((KSB, KSN), "int32"),
            QPos: T.Tensor((QPB, QPN), "int32"),
            KVPos: T.Tensor((KPB, KPN), "int32"),
            BlockBounds: T.Tensor((BB_B, BB_Q, 4), "int32"),
            dQ: T.Tensor((B, H, NQ, DQK), ts),
        ):
            with T.Kernel(G * NB_Q, HK, B, threads=THR) as (gx_raw, kv_head, bz):
                if G == 1:
                    mx_raw = gx_raw
                    by = kv_head
                else:
                    mx_raw = gx_raw // G
                    by = kv_head * G + (gx_raw - mx_raw * G)
                if reverse_q:
                    mx = NB_Q - 1 - mx_raw
                else:
                    mx = mx_raw
                q_base = mx * BM

                # 2D SMEM tiles only (all >= 16 KiB, exact 1024B multiples; total 208 KiB <= 208 KiB)
                Q0_shared = T.alloc_shared((BM, D0), ts)
                Q1_shared = T.alloc_shared((BM, D0), ts)
                dO0_shared = T.alloc_shared((BM, D0), ts)
                dO1_shared = T.alloc_shared((BM, D0), ts)
                K0_shared = T.alloc_shared((BN, D0), ts)
                K1_shared = T.alloc_shared((BN, D0), ts)
                V0_shared = T.alloc_shared((BN, D0), ts)
                V1_shared = T.alloc_shared((BN, D0), ts)
                dS_shared = T.alloc_shared((BM, BN), ts)

                # Blackwell 128-row TMEM accumulators (128-col first; 384 cols <= 512)
                dQ0_tmem = T.alloc_tmem((BM, D0), accum)
                dQ1_tmem = T.alloc_tmem((BM, D0), accum)
                S_tmem = T.alloc_tmem((BM, BN), accum)
                dP_tmem = T.alloc_tmem((BM, BN), accum)

                mbar_s0 = T.alloc_barrier(1)
                mbar_dp0 = T.alloc_barrier(1)
                mbar_s1 = T.alloc_barrier(1)
                mbar_dp1 = T.alloc_barrier(1)
                mbar_dq0 = T.alloc_barrier(1)
                mbar_dq1 = T.alloc_barrier(1)
                p_s0 = T.alloc_var("int32")
                p_s0 = 0
                p_dp0 = T.alloc_var("int32")
                p_dp0 = 0
                p_s1 = T.alloc_var("int32")
                p_s1 = 0
                p_dp1 = T.alloc_var("int32")
                p_dp1 = 0
                p_dq0 = T.alloc_var("int32")
                p_dq0 = 0
                p_dq1 = T.alloc_var("int32")
                p_dq1 = 0

                L_tile = T.alloc_fragment((BM,), accum)
                D_tile = T.alloc_fragment((BM,), accum)
                S_local = T.alloc_fragment((BM, BN), accum)
                dP_local = T.alloc_fragment((BM, BN), accum)
                dQ_local = T.alloc_fragment((BM, D0), accum)

                if nq_aligned:
                    T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_shared)
                    T.copy(Q[bz, by, q_base : q_base + BM, D0:DQK], Q1_shared)
                    T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], dO0_shared)
                    T.copy(dO[bz, by, q_base : q_base + BM, D0:DV], dO1_shared)
                else:
                    for i, d in T.Parallel(BM, D0):
                        qi = q_base + i
                        if qi < NQ:
                            Q0_shared[i, d] = Q[bz, by, qi, d]
                            Q1_shared[i, d] = Q[bz, by, qi, D0 + d]
                            dO0_shared[i, d] = dO[bz, by, qi, d]
                            dO1_shared[i, d] = dO[bz, by, qi, D0 + d]
                        else:
                            Q0_shared[i, d] = T.Cast(ts, 0.0)
                            Q1_shared[i, d] = T.Cast(ts, 0.0)
                            dO0_shared[i, d] = T.Cast(ts, 0.0)
                            dO1_shared[i, d] = T.Cast(ts, 0.0)

                for i in T.Parallel(BM):
                    qi = q_base + i
                    qi_c = T.min(qi, NQ - 1)
                    L_tile[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                    D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                if qsb_bcast:
                    qsb = 0
                else:
                    qsb = bz
                if ksb_bcast:
                    ksb = 0
                else:
                    ksb = bz
                if qpb_bcast:
                    qpb = 0
                else:
                    qpb = bz
                if kpb_bcast:
                    kpb = 0
                else:
                    kpb = bz

                if u_bounds:
                    k_start_b = BlockBounds[bz, mx, 0]
                    k_end_b = BlockBounds[bz, mx, 1]
                    full_start_b = BlockBounds[bz, mx, 2]
                    full_end_b = BlockBounds[bz, mx, 3]
                    has_k_range = k_end_b > k_start_b
                    k_tile_start = T.if_then_else(has_k_range, k_start_b, 0)
                    loop_count = T.max(1, k_end_b - k_start_b)
                else:
                    if use_window:
                        k_lo = T.max(0, q_base - wl_i)
                        k_hi_w = T.min(NK, q_base + BM + wr_i)
                    else:
                        k_lo = 0
                        k_hi_w = NK
                    if causal:
                        k_hi = T.min(k_hi_w, q_base + BM)
                    else:
                        k_hi = k_hi_w
                    has_k_range = k_hi > k_lo
                    k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                    k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                    loop_count = T.max(1, k_tile_end - k_tile_start)

                for k_step in T.serial(loop_count):
                    if u_bounds or use_window:
                        k_tile = k_tile_start + k_step
                        k_base = k_tile * BN
                    else:
                        k_tile = k_step
                        k_base = k_step * BN

                    if nk_aligned:
                        T.copy(K[bz, kv_head, k_base : k_base + BN, 0:D0], K0_shared)
                        T.copy(K[bz, kv_head, k_base : k_base + BN, D0:DQK], K1_shared)
                        T.copy(V[bz, kv_head, k_base : k_base + BN, 0:D0], V0_shared)
                        T.copy(V[bz, kv_head, k_base : k_base + BN, D0:DV], V1_shared)
                    else:
                        for j, d in T.Parallel(BN, D0):
                            kj = k_base + j
                            if kj < NK:
                                K0_shared[j, d] = K[bz, kv_head, kj, d]
                                K1_shared[j, d] = K[bz, kv_head, kj, D0 + d]
                                V0_shared[j, d] = V[bz, kv_head, kj, d]
                                V1_shared[j, d] = V[bz, kv_head, kj, D0 + d]
                            else:
                                K0_shared[j, d] = T.Cast(ts, 0.0)
                                K1_shared[j, d] = T.Cast(ts, 0.0)
                                V0_shared[j, d] = T.Cast(ts, 0.0)
                                V1_shared[j, d] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    T.tcgen05_gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s0[0])
                    T.tcgen05_gemm(Q1_shared, K1_shared, S_tmem, transpose_B=True, clear_accum=False, mbar=mbar_s1[0])
                    T.tcgen05_gemm(dO0_shared, V0_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp0[0])
                    T.tcgen05_gemm(dO1_shared, V1_shared, dP_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dp1[0])
                    T.mbarrier_wait_parity(mbar_s0[0], p_s0)
                    p_s0 = p_s0 ^ 1
                    T.mbarrier_wait_parity(mbar_s1[0], p_s1)
                    p_s1 = p_s1 ^ 1
                    T.copy(S_tmem, S_local)
                    T.mbarrier_wait_parity(mbar_dp0[0], p_dp0)
                    p_dp0 = p_dp0 ^ 1
                    T.mbarrier_wait_parity(mbar_dp1[0], p_dp1)
                    p_dp1 = p_dp1 ^ 1
                    T.sync_threads()
                    T.copy(dP_tmem, dP_local)

                    if has_any_mask:
                        if fast_causal_only:
                            diag_thresh = q_base - k_base
                        if u_bounds:
                            needs_mask = (k_end_b <= k_start_b) | (k_tile < full_start_b) | (k_tile >= full_end_b)
                        else:
                            nm_0 = k_hi <= k_lo
                            if not nq_aligned:
                                nm_q = nm_0 | (q_base + BM > NQ)
                            else:
                                nm_q = nm_0
                            if not nk_aligned:
                                nm_k = nm_q | (k_base + BN > NK)
                            else:
                                nm_k = nm_q
                            if causal:
                                nm_c = nm_k | (k_base + BN > q_base + 1)
                            else:
                                nm_c = nm_k
                            if has_wl:
                                nm_wl = nm_c | (k_base < q_base + BM - 1 - wl_i)
                            else:
                                nm_wl = nm_c
                            if has_wr:
                                needs_mask = nm_wl | (k_base + BN > q_base + wr_i + 1)
                            else:
                                needs_mask = nm_wl

                        if needs_mask:
                            for i, j in T.Parallel(BM, BN):
                                qi = q_base + i
                                kj = k_base + j
                                qc = T.min(qi, NQ - 1)
                                kc = T.min(kj, NK - 1)
                                if not nq_aligned:
                                    v_q = has_k_range & (qi < NQ)
                                else:
                                    v_q = has_k_range
                                if not nk_aligned:
                                    v_qk = v_q & (kj < NK)
                                else:
                                    v_qk = v_q
                                if u_seg:
                                    if hq_seg:
                                        qs = QSeg[qsb, qc]
                                    else:
                                        qs = 1
                                    if hkv_seg:
                                        ks = KVSeg[ksb, kc]
                                    else:
                                        ks = 1
                                    v_seg = v_qk & (qs >= 0) & (ks >= 0) & (qs == ks)
                                else:
                                    v_seg = v_qk
                                if causal or use_window:
                                    if fast_causal_only:
                                        valid_v = v_seg & (j <= diag_thresh + i)
                                    else:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            v_c = v_seg & (kp <= qp)
                                        else:
                                            v_c = v_seg
                                        if has_wl:
                                            v_wl = v_c & (kp >= qp - T.Cast("int64", wl_i))
                                        else:
                                            v_wl = v_c
                                        if has_wr:
                                            valid_v = v_wl & (kp <= qp + T.Cast("int64", wr_i))
                                        else:
                                            valid_v = v_wl
                                else:
                                    valid_v = v_seg
                                if use_cap:
                                    x_c = (S_local[i, j] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(T.if_then_else(valid_v, s_l2 - L_tile[i], -T.infinity(accum)))
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                                else:
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid_v,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        else:
                            for i, j in T.Parallel(BM, BN):
                                if use_cap:
                                    x_c = (S_local[i, j] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(s_l2 - L_tile[i])
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                                else:
                                    S_local[i, j] = T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (
                                        dP_local[i, j] - D_tile[i]
                                    )
                        for i, j in T.Parallel(BM, BN):
                            dS_shared[i, j] = T.Cast(ts, S_local[i, j])
                    else:
                        for i, j in T.Parallel(BM, BN):
                            if use_cap:
                                x_c = (S_local[i, j] * scale_f) * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                                p_val = T.exp2(s_l2 - L_tile[i])
                                dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]) * cap_g)
                            else:
                                dS_shared[i, j] = T.Cast(
                                    ts,
                                    T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                                )
                    T.sync_threads()

                    T.tcgen05_gemm(dS_shared, K0_shared, dQ0_tmem, clear_accum=(k_step == 0), mbar=mbar_dq0[0])
                    T.tcgen05_gemm(dS_shared, K1_shared, dQ1_tmem, clear_accum=(k_step == 0), mbar=mbar_dq1[0])
                    T.mbarrier_wait_parity(mbar_dq0[0], p_dq0)
                    p_dq0 = p_dq0 ^ 1
                    T.mbarrier_wait_parity(mbar_dq1[0], p_dq1)
                    p_dq1 = p_dq1 ^ 1
                    T.sync_threads()

                T.copy(dQ0_tmem, dQ_local)
                if nq_aligned:
                    for i, d in T.Parallel(BM, D0):
                        dQ[bz, by, q_base + i, d] = T.Cast(ts, dQ_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, D0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, by, q_idx, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

                T.copy(dQ1_tmem, dQ_local)
                if nq_aligned:
                    for i, d in T.Parallel(BM, D0):
                        dQ[bz, by, q_base + i, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, D0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, by, q_idx, D0 + d] = T.Cast(ts, dQ_local[i, d] * scale_f)

        return bs_bwd_dq_d256_sm100_tmem

    if single_k_tile:
        pipe_stages = 1
    else:
        if u_bounds:
            min_active = 1
        elif causal or use_window:
            min_active = 2 if ((not use_window) and BM >= 2 * BN and NK >= 2 * BN) else 1
        else:
            min_active = NB_K
        pipe_stages = max(1, min(int(num_stages), min_active + 1, NB_K))

    @T.prim_func
    def bs_bwd_dq_sm100_tmem(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        BlockBounds: T.Tensor((BB_B, BB_Q, 4), "int32"),
        dQ: T.Tensor((B, H, NQ, DQK), ts),
    ):
        with T.Kernel(G * NB_Q, HK, B, threads=THR) as (gx_raw, kv_head, bz):
            if G == 1:
                mx_raw = gx_raw
                by = kv_head
            else:
                mx_raw = gx_raw // G
                by = kv_head * G + (gx_raw - mx_raw * G)
            if reverse_q:
                mx = NB_Q - 1 - mx_raw
            else:
                mx = mx_raw
            q_base = mx * BM

            # 2D SMEM tiles only (all >= 8 KiB, exact 1024B multiples)
            if split_qk:
                Q0_shared = T.alloc_shared((BM, DQK0), ts)
                Q1_shared = T.alloc_shared((BM, DQK1), ts)
                dO_shared = T.alloc_shared((BM, DV), ts)
                K0_shared = T.alloc_shared((BN, DQK0), ts)
                K1_shared = T.alloc_shared((BN, DQK1), ts)
                V_shared = T.alloc_shared((BN, DV), ts)
            else:
                Q_shared = T.alloc_shared((BM, DQK), ts)
                dO_shared = T.alloc_shared((BM, DV), ts)
                K_shared = T.alloc_shared((BN, DQK), ts)
                V_shared = T.alloc_shared((BN, DV), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)

            # Blackwell 128-row TMEM accumulators (128-col first; <= 384 cols <= 512)
            if split_qk:
                dQ0_tmem = T.alloc_tmem((BM, DQK0), accum)
                dQ1_tmem = T.alloc_tmem((BM, DQK1), accum)
                S_tmem = T.alloc_tmem((BM, BN), accum)
                S1_tmem = T.alloc_tmem((BM, BN), accum)
                dP_tmem = T.alloc_tmem((BM, BN), accum)
                mbar_s = T.alloc_barrier(1)
                mbar_s1 = T.alloc_barrier(1)
                mbar_dp = T.alloc_barrier(1)
                mbar_dq0 = T.alloc_barrier(1)
                mbar_dq1 = T.alloc_barrier(1)
            else:
                dQ_tmem = T.alloc_tmem((BM, DQK), accum)
                S_tmem = T.alloc_tmem((BM, BN), accum)
                dP_tmem = T.alloc_tmem((BM, BN), accum)
                mbar_s = T.alloc_barrier(1)
                mbar_dp = T.alloc_barrier(1)
                mbar_dq = T.alloc_barrier(1)

            L_tile = T.alloc_fragment((BM,), accum)
            D_tile = T.alloc_fragment((BM,), accum)
            S_local = T.alloc_fragment((BM, BN), accum)
            if split_qk:
                S1_local = T.alloc_fragment((BM, BN), accum)
            dP_local = T.alloc_fragment((BM, BN), accum)
            if split_qk:
                dQ0_local = T.alloc_fragment((BM, DQK0), accum)
                if not reuse_s_for_dq1:
                    dQ1_local = T.alloc_fragment((BM, DQK1), accum)
            else:
                dQ_local = T.alloc_fragment((BM, DQK), accum)

            if split_qk:
                T.copy(Q[bz, by, q_base : q_base + BM, 0:DQK0], Q0_shared)
                T.copy(Q[bz, by, q_base : q_base + BM, DQK0:DQK], Q1_shared)
            else:
                T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
            T.copy(dO[bz, by, q_base : q_base + BM, :], dO_shared)
            for i in T.Parallel(BM):
                qi = q_base + i
                qi_c = T.min(qi, NQ - 1)
                l_raw = L[bz, by, qi_c]
                L_tile[i] = T.if_then_else((qi < NQ) & (l_raw > -1.0e30), l_raw, 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz

            if u_bounds:
                k_start_b = BlockBounds[bz, mx, 0]
                k_end_b = BlockBounds[bz, mx, 1]
                full_start_b = BlockBounds[bz, mx, 2]
                full_end_b = BlockBounds[bz, mx, 3]
                has_k_range = k_end_b > k_start_b
                k_tile_start = T.if_then_else(has_k_range, k_start_b, 0)
                loop_count = T.max(1, k_end_b - k_start_b)
            else:
                if use_window:
                    k_lo = T.max(0, q_base - wl_i)
                    k_hi_w = T.min(NK, q_base + BM + wr_i)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM)
                else:
                    k_hi = k_hi_w
                has_k_range = k_hi > k_lo
                k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                loop_count = T.max(1, k_tile_end - k_tile_start)

            if single_k_tile:
                if split_qk:
                    T.copy(K[bz, kv_head, 0:BN, 0:DQK0], K0_shared)
                    T.copy(K[bz, kv_head, 0:BN, DQK0:DQK], K1_shared)
                    T.copy(V[bz, kv_head, 0:BN, :], V_shared)
                    T.gemm(Q1_shared, K1_shared, S1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                    T.gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.gemm(dO_shared, V_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                    T.copy(S1_tmem, S1_local)
                    T.copy(S_tmem, S_local)
                    for i, j in T.Parallel(BM, BN):
                        S_local[i, j] = S_local[i, j] + S1_local[i, j]
                    T.copy(dP_tmem, dP_local)
                else:
                    T.copy(K[bz, kv_head, 0:BN, :], K_shared)
                    T.copy(V[bz, kv_head, 0:BN, :], V_shared)
                    T.gemm(Q_shared, K_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.gemm(dO_shared, V_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                    T.copy(S_tmem, S_local)
                    T.copy(dP_tmem, dP_local)

                for i, j in T.Parallel(BM, BN):
                    qi = q_base + i
                    qc = T.min(qi, NQ - 1)
                    kc = T.min(j, NK - 1)
                    valid = has_k_range
                    if not nq_aligned:
                        valid = valid & (qi < NQ)
                    if not nk_aligned:
                        valid = valid & (j < NK)
                    if u_seg:
                        if hq_seg:
                            qs = QSeg[qsb, qc]
                        else:
                            qs = 1
                        if hkv_seg:
                            ks = KVSeg[ksb, kc]
                        else:
                            ks = 1
                        valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                    if causal or use_window:
                        if hq_pos:
                            qp = T.Cast("int64", QPos[qpb, qc])
                        else:
                            qp = T.Cast("int64", qi)
                        if hkv_pos:
                            kp = T.Cast("int64", KVPos[kpb, kc])
                        else:
                            kp = T.Cast("int64", j)
                        if causal:
                            valid = valid & (kp <= qp)
                        if has_wl:
                            valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                        if has_wr:
                            valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                    if use_cap:
                        x_c = (S_local[i, j] * scale_f) * inv_cap
                        ax_c = T.abs(x_c)
                        z_c = T.exp2(-2.0 * LOG2E * ax_c)
                        t_abs = (1.0 - z_c) / (1.0 + z_c)
                        t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                        s_l2 = (cap * t_c) * LOG2E
                        cap_g = 1.0 - t_c * t_c
                        p_val = T.exp2(T.if_then_else(valid, s_l2 - L_tile[i], -T.infinity(accum)))
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]) * cap_g)
                    else:
                        p_val = T.exp2(
                            T.if_then_else(valid, S_local[i, j] * scale_log2e - L_tile[i], -T.infinity(accum))
                        )
                        dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))

                if split_qk:
                    T.gemm(dS_shared, K0_shared, dQ0_tmem, clear_accum=True, mbar=mbar_dq0[0])
                    T.gemm(dS_shared, K1_shared, dQ1_tmem, clear_accum=True, mbar=mbar_dq1[0])
                else:
                    T.gemm(dS_shared, K_shared, dQ_tmem, clear_accum=True, mbar=mbar_dq[0])
            else:
                for k_step in T.Pipelined(loop_count, num_stages=pipe_stages):
                    if u_bounds or use_window:
                        k_tile = k_tile_start + k_step
                        k_base = k_tile * BN
                        if split_qk:
                            T.copy(K[bz, kv_head, k_base : k_base + BN, 0:DQK0], K0_shared)
                            T.copy(K[bz, kv_head, k_base : k_base + BN, DQK0:DQK], K1_shared)
                        else:
                            T.copy(K[bz, kv_head, k_base : k_base + BN, :], K_shared)
                        T.copy(V[bz, kv_head, k_base : k_base + BN, :], V_shared)
                    else:
                        k_tile = k_step
                        k_base = k_step * BN
                        if split_qk:
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, 0:DQK0], K0_shared)
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, DQK0:DQK], K1_shared)
                        else:
                            T.copy(K[bz, kv_head, k_step * BN : (k_step + 1) * BN, :], K_shared)
                        T.copy(V[bz, kv_head, k_step * BN : (k_step + 1) * BN, :], V_shared)

                    if split_qk:
                        T.gemm(Q1_shared, K1_shared, S1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                        T.gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.gemm(dO_shared, V_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                        T.copy(S1_tmem, S1_local)
                        T.copy(S_tmem, S_local)
                        for i, j in T.Parallel(BM, BN):
                            S_local[i, j] = S_local[i, j] + S1_local[i, j]
                        T.copy(dP_tmem, dP_local)
                    else:
                        T.gemm(Q_shared, K_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.gemm(dO_shared, V_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                        T.copy(S_tmem, S_local)
                        T.copy(dP_tmem, dP_local)

                    if has_any_mask:
                        if fast_causal_only:
                            diag_thresh = q_base - k_base
                        if u_bounds:
                            needs_mask = (k_end_b <= k_start_b) | (k_tile < full_start_b) | (k_tile >= full_end_b)
                        else:
                            nm_0 = k_hi <= k_lo
                            if not nq_aligned:
                                nm_q = nm_0 | (q_base + BM > NQ)
                            else:
                                nm_q = nm_0
                            if not nk_aligned:
                                nm_k = nm_q | (k_base + BN > NK)
                            else:
                                nm_k = nm_q
                            if causal:
                                nm_c = nm_k | (k_base + BN > q_base + 1)
                            else:
                                nm_c = nm_k
                            if has_wl:
                                nm_wl = nm_c | (k_base < q_base + BM - 1 - wl_i)
                            else:
                                nm_wl = nm_c
                            if has_wr:
                                needs_mask = nm_wl | (k_base + BN > q_base + wr_i + 1)
                            else:
                                needs_mask = nm_wl

                        if needs_mask:
                            for i, j in T.Parallel(BM, BN):
                                qi = q_base + i
                                kj = k_base + j
                                qc = T.min(qi, NQ - 1)
                                kc = T.min(kj, NK - 1)
                                if not nq_aligned:
                                    v_q = has_k_range & (qi < NQ)
                                else:
                                    v_q = has_k_range
                                if not nk_aligned:
                                    v_qk = v_q & (kj < NK)
                                else:
                                    v_qk = v_q
                                if u_seg:
                                    if hq_seg:
                                        qs = QSeg[qsb, qc]
                                    else:
                                        qs = 1
                                    if hkv_seg:
                                        ks = KVSeg[ksb, kc]
                                    else:
                                        ks = 1
                                    v_seg = v_qk & (qs >= 0) & (ks >= 0) & (qs == ks)
                                else:
                                    v_seg = v_qk
                                if causal or use_window:
                                    if fast_causal_only:
                                        valid_v = v_seg & (j <= diag_thresh + i)
                                    else:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            v_c = v_seg & (kp <= qp)
                                        else:
                                            v_c = v_seg
                                        if has_wl:
                                            v_wl = v_c & (kp >= qp - T.Cast("int64", wl_i))
                                        else:
                                            v_wl = v_c
                                        if has_wr:
                                            valid_v = v_wl & (kp <= qp + T.Cast("int64", wr_i))
                                        else:
                                            valid_v = v_wl
                                else:
                                    valid_v = v_seg
                                if use_cap:
                                    x_c = (S_local[i, j] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(T.if_then_else(valid_v, s_l2 - L_tile[i], -T.infinity(accum)))
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                                else:
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid_v,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum),
                                        )
                                    )
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        else:
                            for i, j in T.Parallel(BM, BN):
                                if use_cap:
                                    x_c = (S_local[i, j] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(s_l2 - L_tile[i])
                                    S_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                                else:
                                    S_local[i, j] = T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (
                                        dP_local[i, j] - D_tile[i]
                                    )
                        # Unconditional SMEM write outside `if needs_mask:` prevents TileLang
                        # ThreadSync from hoisting the pre-MMA barrier before the branch.
                        for i, j in T.Parallel(BM, BN):
                            dS_shared[i, j] = T.Cast(ts, S_local[i, j])
                    else:
                        for i, j in T.Parallel(BM, BN):
                            if use_cap:
                                x_c = (S_local[i, j] * scale_f) * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                                p_val = T.exp2(s_l2 - L_tile[i])
                                dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]) * cap_g)
                            else:
                                dS_shared[i, j] = T.Cast(
                                    ts,
                                    T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                                )

                    if split_qk:
                        T.gemm(dS_shared, K0_shared, dQ0_tmem, clear_accum=(k_step == 0), mbar=mbar_dq0[0])
                        T.gemm(dS_shared, K1_shared, dQ1_tmem, clear_accum=(k_step == 0), mbar=mbar_dq1[0])
                    else:
                        T.gemm(dS_shared, K_shared, dQ_tmem, clear_accum=(k_step == 0), mbar=mbar_dq[0])

            if split_qk:
                T.copy(dQ0_tmem, dQ0_local)
                if nq_aligned:
                    for i, d in T.Parallel(BM, DQK0):
                        dQ[bz, by, q_base + i, d] = T.Cast(ts, dQ0_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, DQK0):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, by, q_idx, d] = T.Cast(ts, dQ0_local[i, d] * scale_f)

                if reuse_s_for_dq1:
                    T.copy(dQ1_tmem, S_local)
                    if nq_aligned:
                        for i, d in T.Parallel(BM, DQK1):
                            dQ[bz, by, q_base + i, DQK0 + d] = T.Cast(ts, S_local[i, d] * scale_f)
                    else:
                        for i, d in T.Parallel(BM, DQK1):
                            q_idx = q_base + i
                            if q_idx < NQ:
                                dQ[bz, by, q_idx, DQK0 + d] = T.Cast(ts, S_local[i, d] * scale_f)
                else:
                    T.copy(dQ1_tmem, dQ1_local)
                    if nq_aligned:
                        for i, d in T.Parallel(BM, DQK1):
                            dQ[bz, by, q_base + i, DQK0 + d] = T.Cast(ts, dQ1_local[i, d] * scale_f)
                    else:
                        for i, d in T.Parallel(BM, DQK1):
                            q_idx = q_base + i
                            if q_idx < NQ:
                                dQ[bz, by, q_idx, DQK0 + d] = T.Cast(ts, dQ1_local[i, d] * scale_f)
            else:
                T.copy(dQ_tmem, dQ_local)
                if nq_aligned:
                    for i, d in T.Parallel(BM, DQK):
                        dQ[bz, by, q_base + i, d] = T.Cast(ts, dQ_local[i, d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, DQK):
                        q_idx = q_base + i
                        if q_idx < NQ:
                            dQ[bz, by, q_idx, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

    return bs_bwd_dq_sm100_tmem


def make_bs_bwd_dkv_gqa_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int = 64,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None = None,
    use_bounds: bool = False,
    use_segments: bool = False,
    has_q_seg: bool = False,
    has_kv_seg: bool = False,
    q_seg_batch: int = 1,
    kv_seg_batch: int = 1,
    use_positions: bool = False,
    has_q_pos: bool = False,
    has_kv_pos: bool = False,
    q_pos_batch: int = 1,
    kv_pos_batch: int = 1,
    logits_soft_cap: float | None = None,
    dtype,
    num_stages: int = 2,
    threads: int = 256,
    g_splits: int = 1,
):
    """Build zero-atomic Blackwell SM100 TMEM + ``tcgen05`` native BHTD ``dK/dV`` ``@T.prim_func``.

    Grid: ``(HK * g_splits, ceildiv(NK, BN), B)`` with ``T.use_swizzle(panel_size=16)``.
    Uses 4 uniform 128-row TMEM buffers (``dK_tmem``, ``dV_tmem``, ``ST_tmem``,
    ``dPT_tmem`` <= 384 cols), split ``PT_shared`` + ``dST_shared`` SMEM tiles,
    back-to-back ``ST/dPT`` and ``dV/dK`` ``tcgen05.mma`` GEMMs, ``threads=256``
    (``__launch_bounds__(384, 1)``), and top-level TMA ``T.Pipelined``.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, dO, L, Delta, QSeg, KVSeg, QPos, KVPos, BlockBounds, dK, dV)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    GS = int(g_splits)
    if G % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide gqa_ratio ({G}).")
    G_sub = G // GS
    H_grid = HK * GS
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    _validate_sm100_tmem_args(
        ts=ts,
        head_dim_qk=DQK,
        head_dim_v=DV,
        tmem_rows=BN,
        inner_tile=BM,
        threads=THR,
        kernel_name="bs_bwd_dkv_gqa_sm100_tmem",
    )

    NB_K = (NK + BN - 1) // BN
    NB_Q = (NQ + BM - 1) // BM
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_bounds = bool(use_bounds)
    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    u_pos = bool(use_positions)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    BB_B = B if u_bounds else 1
    BB_K = NB_K if u_bounds else 1

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1

    split_qk = DQK > 128
    DQK0 = 128 if split_qk else DQK
    DQK1 = (DQK - 128) if split_qk else 0
    is_d256 = (DQK == 256) and (DV == 256)

    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    has_any_mask = bool(causal or use_window or u_seg or u_pos or u_bounds or (not nq_aligned) or (not nk_aligned))
    fast_causal_only = bool(causal and (not use_window) and (not u_bounds) and (not u_seg) and (not u_pos))
    same_dqk_dv = (not split_qk) and (DQK == DV)
    reuse_st_for_dk1 = bool(split_qk and (BM == DQK1))
    out_dk_shape = (B, HK, NK, DQK) if GS == 1 else (B, H_grid, NK, DQK)
    out_dv_shape = (B, HK, NK, DV) if GS == 1 else (B, H_grid, NK, DV)
    out_ts = ts if GS == 1 else accum

    if is_d256:
        D0 = 128

        @T.prim_func
        def bs_bwd_dkv_gqa_d256_sm100_tmem(
            Q: T.Tensor((B, H, NQ, DQK), ts),
            K: T.Tensor((B, HK, NK, DQK), ts),
            V: T.Tensor((B, HK, NK, DV), ts),
            dO: T.Tensor((B, H, NQ, DV), ts),
            L: T.Tensor((B, H, NQ), accum),
            Delta: T.Tensor((B, H, NQ), accum),
            QSeg: T.Tensor((QSB, QSN), "int32"),
            KVSeg: T.Tensor((KSB, KSN), "int32"),
            QPos: T.Tensor((QPB, QPN), "int32"),
            KVPos: T.Tensor((KPB, KPN), "int32"),
            BlockBounds: T.Tensor((BB_B, BB_K, 4), "int32"),
            dK: T.Tensor(out_dk_shape, out_ts),
            dV: T.Tensor(out_dv_shape, out_ts),
        ):
            with T.Kernel(NB_K, H_grid, B, threads=THR) as (kx, h_idx, bz):
                if GS == 1:
                    hk = h_idx
                    g_base = hk * G
                else:
                    hk = h_idx // GS
                    gs = h_idx - hk * GS
                    g_base = hk * G + gs * G_sub

                k_base = kx * BN
                k_limit = T.min(NK, k_base + BN)

                # 2D SMEM tiles only (all >= 16 KiB, exact 1024B multiples; total 208 KiB <= 208 KiB)
                K0_shared = T.alloc_shared((BN, D0), ts)
                K1_shared = T.alloc_shared((BN, D0), ts)
                V0_shared = T.alloc_shared((BN, D0), ts)
                V1_shared = T.alloc_shared((BN, D0), ts)
                Q0_shared = T.alloc_shared((BM, D0), ts)
                Q1_shared = T.alloc_shared((BM, D0), ts)
                dO0_shared = T.alloc_shared((BM, D0), ts)
                dO1_shared = T.alloc_shared((BM, D0), ts)
                PT_dST_shared = T.alloc_shared((BN, BM), ts)

                # Blackwell 128-row TMEM accumulators (128-col first; 512 cols <= 512)
                dK0_tmem = T.alloc_tmem((BN, D0), accum)
                dK1_tmem = T.alloc_tmem((BN, D0), accum)
                dV_work_tmem = T.alloc_tmem((BN, D0), accum)
                ST_tmem = T.alloc_tmem((BN, BM), accum)
                dPT_tmem = T.alloc_tmem((BN, BM), accum)

                mbar_s0 = T.alloc_barrier(1)
                mbar_dp0 = T.alloc_barrier(1)
                mbar_s1 = T.alloc_barrier(1)
                mbar_dp1 = T.alloc_barrier(1)
                mbar_dv0 = T.alloc_barrier(1)
                mbar_dv1 = T.alloc_barrier(1)
                mbar_dk0 = T.alloc_barrier(1)
                mbar_dk1 = T.alloc_barrier(1)
                p_s0 = T.alloc_var("int32")
                p_s0 = 0
                p_dp0 = T.alloc_var("int32")
                p_dp0 = 0
                p_s1 = T.alloc_var("int32")
                p_s1 = 0
                p_dp1 = T.alloc_var("int32")
                p_dp1 = 0
                p_dv0 = T.alloc_var("int32")
                p_dv0 = 0
                p_dv1 = T.alloc_var("int32")
                p_dv1 = 0
                p_dk0 = T.alloc_var("int32")
                p_dk0 = 0
                p_dk1 = T.alloc_var("int32")
                p_dk1 = 0

                dV0_acc = T.alloc_fragment((BN, D0), accum)
                dV1_acc = T.alloc_fragment((BN, D0), accum)
                dV_work_local = T.alloc_fragment((BN, D0), accum)
                ST_local = T.alloc_fragment((BN, BM), accum)
                dPT_local = T.alloc_fragment((BN, BM), accum)
                dST_local = T.alloc_fragment((BN, BM), ts)

                T.fill(dV0_acc, 0)
                T.fill(dV1_acc, 0)

                if nk_aligned:
                    T.copy(K[bz, hk, k_base : k_base + BN, 0:D0], K0_shared)
                    T.copy(K[bz, hk, k_base : k_base + BN, D0:DQK], K1_shared)
                    T.copy(V[bz, hk, k_base : k_base + BN, 0:D0], V0_shared)
                    T.copy(V[bz, hk, k_base : k_base + BN, D0:DV], V1_shared)
                else:
                    for j, d in T.Parallel(BN, D0):
                        kj = k_base + j
                        if kj < NK:
                            K0_shared[j, d] = K[bz, hk, kj, d]
                            K1_shared[j, d] = K[bz, hk, kj, D0 + d]
                            V0_shared[j, d] = V[bz, hk, kj, d]
                            V1_shared[j, d] = V[bz, hk, kj, D0 + d]
                        else:
                            K0_shared[j, d] = T.Cast(ts, 0.0)
                            K1_shared[j, d] = T.Cast(ts, 0.0)
                            V0_shared[j, d] = T.Cast(ts, 0.0)
                            V1_shared[j, d] = T.Cast(ts, 0.0)

                if qsb_bcast:
                    qsb = 0
                else:
                    qsb = bz
                if ksb_bcast:
                    ksb = 0
                else:
                    ksb = bz
                if qpb_bcast:
                    qpb = 0
                else:
                    qpb = bz
                if kpb_bcast:
                    kpb = 0
                else:
                    kpb = bz

                if u_bounds:
                    q_start_b = BlockBounds[bz, kx, 0]
                    q_end_b = BlockBounds[bz, kx, 1]
                    full_start_b = BlockBounds[bz, kx, 2]
                    full_end_b = BlockBounds[bz, kx, 3]
                    has_q_range = q_end_b > q_start_b
                    q_start = T.if_then_else(has_q_range, q_start_b, 0)
                    q_end = T.if_then_else(has_q_range, q_end_b, 1)
                    num_q = T.max(1, q_end - q_start)
                else:
                    if use_window:
                        if causal:
                            q_lo = T.max(0, T.max(k_base, k_base - wr_i))
                        else:
                            q_lo = T.max(0, k_base - wr_i)
                        q_hi = T.min(NQ, k_limit + wl_i)
                    else:
                        if causal:
                            q_lo = k_base
                        else:
                            q_lo = 0
                        q_hi = NQ
                    has_q_range = q_hi > q_lo
                    q_start = T.if_then_else(has_q_range, T.min(NB_Q - 1, q_lo // BM), 0)
                    q_end = T.if_then_else(has_q_range, T.min(NB_Q, T.ceildiv(T.max(1, q_hi), BM)), 1)
                    num_q = T.max(1, q_end - q_start)

                for idx in T.serial(num_q * G_sub):
                    if G_sub == 1:
                        by = g_base
                        m_iter = q_end - 1 - idx
                    else:
                        q_step = idx // G_sub
                        by = g_base + (idx - q_step * G_sub)
                        m_iter = q_end - 1 - q_step
                    q_base = m_iter * BM

                    if nq_aligned:
                        T.copy(Q[bz, by, q_base : q_base + BM, 0:D0], Q0_shared)
                        T.copy(Q[bz, by, q_base : q_base + BM, D0:DQK], Q1_shared)
                        T.copy(dO[bz, by, q_base : q_base + BM, 0:D0], dO0_shared)
                        T.copy(dO[bz, by, q_base : q_base + BM, D0:DV], dO1_shared)
                    else:
                        for i, d in T.Parallel(BM, D0):
                            qi = q_base + i
                            if qi < NQ:
                                Q0_shared[i, d] = Q[bz, by, qi, d]
                                Q1_shared[i, d] = Q[bz, by, qi, D0 + d]
                                dO0_shared[i, d] = dO[bz, by, qi, d]
                                dO1_shared[i, d] = dO[bz, by, qi, D0 + d]
                            else:
                                Q0_shared[i, d] = T.Cast(ts, 0.0)
                                Q1_shared[i, d] = T.Cast(ts, 0.0)
                                dO0_shared[i, d] = T.Cast(ts, 0.0)
                                dO1_shared[i, d] = T.Cast(ts, 0.0)
                    T.sync_threads()

                    # Back-to-back 4-GEMM issue: ST = K0@Q0^T + K1@Q1^T, dPT = V0@dO0^T + V1@dO1^T
                    # (no mid-K wait/sync bubble; ST_tmem drain overlaps with dPT completion)
                    T.tcgen05_gemm(K0_shared, Q0_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s0[0])
                    T.tcgen05_gemm(K1_shared, Q1_shared, ST_tmem, transpose_B=True, clear_accum=False, mbar=mbar_s1[0])
                    T.tcgen05_gemm(V0_shared, dO0_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp0[0])
                    T.tcgen05_gemm(
                        V1_shared, dO1_shared, dPT_tmem, transpose_B=True, clear_accum=False, mbar=mbar_dp1[0]
                    )
                    T.mbarrier_wait_parity(mbar_s0[0], p_s0)
                    p_s0 = p_s0 ^ 1
                    T.mbarrier_wait_parity(mbar_s1[0], p_s1)
                    p_s1 = p_s1 ^ 1
                    T.copy(ST_tmem, ST_local)
                    T.mbarrier_wait_parity(mbar_dp0[0], p_dp0)
                    p_dp0 = p_dp0 ^ 1
                    T.mbarrier_wait_parity(mbar_dp1[0], p_dp1)
                    p_dp1 = p_dp1 ^ 1
                    T.sync_threads()
                    T.copy(dPT_tmem, dPT_local)

                    if has_any_mask:
                        if fast_causal_only:
                            diag_thresh = q_base - k_base
                        if u_bounds:
                            needs_mask = (q_end_b <= q_start_b) | (m_iter < full_start_b) | (m_iter >= full_end_b)
                        else:
                            nm_0 = q_hi <= q_lo
                            if not nq_aligned:
                                nm_q = nm_0 | (q_base + BM > NQ)
                            else:
                                nm_q = nm_0
                            if not nk_aligned:
                                nm_k = nm_q | (k_base + BN > NK)
                            else:
                                nm_k = nm_q
                            if causal:
                                nm_c = nm_k | (k_base + BN > q_base + 1)
                            else:
                                nm_c = nm_k
                            if has_wl:
                                nm_wl = nm_c | (k_base < q_base + BM - 1 - wl_i)
                            else:
                                nm_wl = nm_c
                            if has_wr:
                                needs_mask = nm_wl | (k_base + BN > q_base + wr_i + 1)
                            else:
                                needs_mask = nm_wl

                        if needs_mask:
                            for j, i in T.Parallel(BN, BM):
                                qi = q_base + i
                                kj = k_base + j
                                qc = T.min(qi, NQ - 1)
                                kc = T.min(kj, NK - 1)
                                if not nq_aligned:
                                    v_q = has_q_range & (qi < NQ)
                                else:
                                    v_q = has_q_range
                                if not nk_aligned:
                                    v_qk = v_q & (kj < NK)
                                else:
                                    v_qk = v_q
                                if u_seg:
                                    if hq_seg:
                                        qs = QSeg[qsb, qc]
                                    else:
                                        qs = 1
                                    if hkv_seg:
                                        ks = KVSeg[ksb, kc]
                                    else:
                                        ks = 1
                                    v_seg = v_qk & (qs >= 0) & (ks >= 0) & (qs == ks)
                                else:
                                    v_seg = v_qk
                                if causal or use_window:
                                    if fast_causal_only:
                                        valid_v = v_seg & (j <= diag_thresh + i)
                                    else:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            v_c = v_seg & (kp <= qp)
                                        else:
                                            v_c = v_seg
                                        if has_wl:
                                            v_wl = v_c & (kp >= qp - T.Cast("int64", wl_i))
                                        else:
                                            v_wl = v_c
                                        if has_wr:
                                            valid_v = v_wl & (kp <= qp + T.Cast("int64", wr_i))
                                        else:
                                            valid_v = v_wl
                                else:
                                    valid_v = v_seg
                                if nq_aligned:
                                    lv = L[bz, by, qi]
                                    dv = Delta[bz, by, qi]
                                else:
                                    lv = T.if_then_else(qi < NQ, L[bz, by, qc], 0.0)
                                    dv = T.if_then_else(qi < NQ, Delta[bz, by, qc], 0.0)
                                if use_cap:
                                    x_c = (ST_local[j, i] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(T.if_then_else(valid_v, s_l2 - lv, -T.infinity(accum)))
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv) * cap_g
                                else:
                                    p_val = T.exp2(
                                        T.if_then_else(valid_v, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum))
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv)
                        else:
                            for j, i in T.Parallel(BN, BM):
                                qi = q_base + i
                                lv = L[bz, by, qi]
                                dv = Delta[bz, by, qi]
                                if use_cap:
                                    x_c = (ST_local[j, i] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(s_l2 - lv)
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv) * cap_g
                                else:
                                    p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv)
                    else:
                        for j, i in T.Parallel(BN, BM):
                            qi = q_base + i
                            lv = L[bz, by, qi]
                            dv = Delta[bz, by, qi]
                            if use_cap:
                                x_c = (ST_local[j, i] * scale_f) * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                                p_val = T.exp2(s_l2 - lv)
                                ST_local[j, i] = p_val
                                dPT_local[j, i] = p_val * (dPT_local[j, i] - dv) * cap_g
                            else:
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                                ST_local[j, i] = p_val
                                dPT_local[j, i] = p_val * (dPT_local[j, i] - dv)

                    for j, i in T.Parallel(BN, BM):
                        PT_dST_shared[j, i] = T.Cast(ts, ST_local[j, i])
                        dST_local[j, i] = T.Cast(ts, dPT_local[j, i])
                    T.sync_threads()

                    T.tcgen05_gemm(PT_dST_shared, dO0_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv0[0])
                    T.mbarrier_wait_parity(mbar_dv0[0], p_dv0)
                    p_dv0 = p_dv0 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV0_acc[j, d] = dV0_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                    T.tcgen05_gemm(PT_dST_shared, dO1_shared, dV_work_tmem, clear_accum=True, mbar=mbar_dv1[0])
                    T.mbarrier_wait_parity(mbar_dv1[0], p_dv1)
                    p_dv1 = p_dv1 ^ 1
                    T.sync_threads()
                    T.copy(dV_work_tmem, dV_work_local)
                    for j, d in T.Parallel(BN, D0):
                        dV1_acc[j, d] = dV1_acc[j, d] + dV_work_local[j, d]
                    T.sync_threads()

                    for j, i in T.Parallel(BN, BM):
                        PT_dST_shared[j, i] = dST_local[j, i]
                    T.sync_threads()
                    T.tcgen05_gemm(PT_dST_shared, Q0_shared, dK0_tmem, clear_accum=(idx == 0), mbar=mbar_dk0[0])
                    T.tcgen05_gemm(PT_dST_shared, Q1_shared, dK1_tmem, clear_accum=(idx == 0), mbar=mbar_dk1[0])
                    T.mbarrier_wait_parity(mbar_dk0[0], p_dk0)
                    p_dk0 = p_dk0 ^ 1
                    T.mbarrier_wait_parity(mbar_dk1[0], p_dk1)
                    p_dk1 = p_dk1 ^ 1
                    T.sync_threads()

                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dV[bz, hk, k_base + j, d] = T.Cast(ts, dV0_acc[j, d])
                            dV[bz, hk, k_base + j, D0 + d] = T.Cast(ts, dV1_acc[j, d])
                        else:
                            dV[bz, h_idx, k_base + j, d] = dV0_acc[j, d]
                            dV[bz, h_idx, k_base + j, D0 + d] = dV1_acc[j, d]
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dV[bz, hk, k_idx, d] = T.Cast(ts, dV0_acc[j, d])
                                dV[bz, hk, k_idx, D0 + d] = T.Cast(ts, dV1_acc[j, d])
                            else:
                                dV[bz, h_idx, k_idx, d] = dV0_acc[j, d]
                                dV[bz, h_idx, k_idx, D0 + d] = dV1_acc[j, d]

                T.copy(dK0_tmem, dV_work_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dK[bz, hk, k_base + j, d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, d] = dV_work_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, hk, k_idx, d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, d] = dV_work_local[j, d] * scale_f

                T.copy(dK1_tmem, dV_work_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, D0):
                        if GS == 1:
                            dK[bz, hk, k_base + j, D0 + d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, D0 + d] = dV_work_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, D0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, hk, k_idx, D0 + d] = T.Cast(ts, dV_work_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, D0 + d] = dV_work_local[j, d] * scale_f

        return bs_bwd_dkv_gqa_d256_sm100_tmem

    max_total_iters = NB_Q * G_sub
    single_iter = max_total_iters == 1
    if single_iter:
        pipe_stages = 1
    else:
        if u_bounds:
            min_active_iters = G_sub
        elif causal or use_window:
            min_q_active = 2 if ((not use_window) and NQ >= NK and nq_aligned and nk_aligned and BN >= 2 * BM) else 1
            min_active_iters = min_q_active * G_sub
        else:
            min_active_iters = max_total_iters
        pipe_stages = max(1, min(int(num_stages), min_active_iters + 1, max_total_iters))

    use_tma_ld = (not single_iter) and ((NQ % 4) == 0) and (((pipe_stages * BM * 8) % 1024) == 0)

    @T.prim_func
    def bs_bwd_dkv_gqa_sm100_tmem(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        BlockBounds: T.Tensor((BB_B, BB_K, 4), "int32"),
        dK: T.Tensor(out_dk_shape, out_ts),
        dV: T.Tensor(out_dv_shape, out_ts),
    ):
        # KV-head-outer CTA scheduling keeps all 148 B300 SMs on 1 KV head-group at a time
        # (21 MiB Q+dO << 128 MiB L2 on MHA H=HK=32; heaviest causal blocks kx=0.. first).
        with T.Kernel(NB_K, H_grid, B, threads=THR) as (kx, h_idx, bz):
            if GS == 1:
                hk = h_idx
                g_base = hk * G
            else:
                hk = h_idx // GS
                gs = h_idx - hk * GS
                g_base = hk * G + gs * G_sub

            k_base = kx * BN
            k_limit = T.min(NK, k_base + BN)

            # 2D SMEM tiles first (all >= 8 KiB, exact 1024B multiples); 1D L/Delta last
            if split_qk:
                K0_shared = T.alloc_shared((BN, DQK0), ts)
                K1_shared = T.alloc_shared((BN, DQK1), ts)
                V_shared = T.alloc_shared((BN, DV), ts)
                Q0_shared = T.alloc_shared((BM, DQK0), ts)
                Q1_shared = T.alloc_shared((BM, DQK1), ts)
                dO_shared = T.alloc_shared((BM, DV), ts)
            else:
                K_shared = T.alloc_shared((BN, DQK), ts)
                V_shared = T.alloc_shared((BN, DV), ts)
                Q_shared = T.alloc_shared((BM, DQK), ts)
                dO_shared = T.alloc_shared((BM, DV), ts)
            PT_shared = T.alloc_shared((BN, BM), ts)
            dST_shared = T.alloc_shared((BN, BM), ts)
            if use_tma_ld:
                L_shared = T.alloc_shared((BM,), accum)
                D_shared = T.alloc_shared((BM,), accum)
            else:
                LD_shared = T.alloc_shared((256,), accum)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; <= 512 cols)
            if split_qk:
                dK0_tmem = T.alloc_tmem((BN, DQK0), accum)
                dV_tmem = T.alloc_tmem((BN, DV), accum)
                dK1_tmem = T.alloc_tmem((BN, DQK1), accum)
                ST_tmem = T.alloc_tmem((BN, BM), accum)
                ST1_tmem = T.alloc_tmem((BN, BM), accum)
                dPT_tmem = T.alloc_tmem((BN, BM), accum)
                mbar_s = T.alloc_barrier(1)
                mbar_s1 = T.alloc_barrier(1)
                mbar_dv = T.alloc_barrier(1)
                mbar_dp = T.alloc_barrier(1)
                mbar_dk0 = T.alloc_barrier(1)
                mbar_dk1 = T.alloc_barrier(1)
            else:
                dK_tmem = T.alloc_tmem((BN, DQK), accum)
                dV_tmem = T.alloc_tmem((BN, DV), accum)
                ST_tmem = T.alloc_tmem((BN, BM), accum)
                dPT_tmem = T.alloc_tmem((BN, BM), accum)
                mbar_s = T.alloc_barrier(1)
                mbar_dv = T.alloc_barrier(1)
                mbar_dp = T.alloc_barrier(1)
                mbar_dk = T.alloc_barrier(1)

            ST_local = T.alloc_fragment((BN, BM), accum)
            if split_qk:
                ST1_local = T.alloc_fragment((BN, BM), accum)
            dPT_local = T.alloc_fragment((BN, BM), accum)
            if split_qk:
                dK0_out_local = T.alloc_fragment((BN, DQK0), accum)
                if not reuse_st_for_dk1:
                    dK1_out_local = T.alloc_fragment((BN, DQK1), accum)
            elif same_dqk_dv:
                dKV_out_local = T.alloc_fragment((BN, DQK), accum)
            else:
                dK_out_local = T.alloc_fragment((BN, DQK), accum)
                dV_out_local = T.alloc_fragment((BN, DV), accum)

            if split_qk:
                T.copy(K[bz, hk, k_base : k_base + BN, 0:DQK0], K0_shared)
                T.copy(K[bz, hk, k_base : k_base + BN, DQK0:DQK], K1_shared)
            else:
                T.copy(K[bz, hk, k_base : k_base + BN, :], K_shared)
            T.copy(V[bz, hk, k_base : k_base + BN, :], V_shared)

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz

            if u_bounds:
                q_start_b = BlockBounds[bz, kx, 0]
                q_end_b = BlockBounds[bz, kx, 1]
                full_start_b = BlockBounds[bz, kx, 2]
                full_end_b = BlockBounds[bz, kx, 3]
                has_q_range = q_end_b > q_start_b
                q_start = T.if_then_else(has_q_range, q_start_b, 0)
                q_end = T.if_then_else(has_q_range, q_end_b, 1)
                num_q = T.max(1, q_end - q_start)
            else:
                if use_window:
                    if causal:
                        q_lo = T.max(0, T.max(k_base, k_base - wr_i))
                    else:
                        q_lo = T.max(0, k_base - wr_i)
                    q_hi = T.min(NQ, k_limit + wl_i)
                else:
                    if causal:
                        q_lo = k_base
                    else:
                        q_lo = 0
                    q_hi = NQ
                has_q_range = q_hi > q_lo
                q_start = T.if_then_else(has_q_range, T.min(NB_Q - 1, q_lo // BM), 0)
                q_end = T.if_then_else(has_q_range, T.min(NB_Q, T.ceildiv(T.max(1, q_hi), BM)), 1)
                num_q = T.max(1, q_end - q_start)

            if single_iter:
                if split_qk:
                    T.copy(Q[bz, g_base, 0:BM, 0:DQK0], Q0_shared)
                    T.copy(Q[bz, g_base, 0:BM, DQK0:DQK], Q1_shared)
                else:
                    T.copy(Q[bz, g_base, 0:BM, :], Q_shared)
                T.copy(dO[bz, g_base, 0:BM, :], dO_shared)
                for i in T.Parallel(BM):
                    qi_c = T.min(i, NQ - 1)
                    LD_shared[i] = T.if_then_else(i < NQ, L[bz, g_base, qi_c], 0.0)
                    LD_shared[128 + i] = T.if_then_else(i < NQ, Delta[bz, g_base, qi_c], 0.0)

                if split_qk:
                    T.gemm(K1_shared, Q1_shared, ST1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                    T.gemm(K0_shared, Q0_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                    T.copy(ST1_tmem, ST1_local)
                    T.copy(ST_tmem, ST_local)
                    for j, i in T.Parallel(BN, BM):
                        ST_local[j, i] = ST_local[j, i] + ST1_local[j, i]
                    T.copy(dPT_tmem, dPT_local)
                else:
                    T.gemm(K_shared, Q_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                    T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                    T.copy(ST_tmem, ST_local)
                    T.copy(dPT_tmem, dPT_local)

                for j, i in T.Parallel(BN, BM):
                    kj = k_base + j
                    qc = T.min(i, NQ - 1)
                    kc = T.min(kj, NK - 1)
                    valid = has_q_range
                    if not nq_aligned:
                        valid = valid & (i < NQ)
                    if not nk_aligned:
                        valid = valid & (kj < NK)
                    if u_seg:
                        if hq_seg:
                            qs = QSeg[qsb, qc]
                        else:
                            qs = 1
                        if hkv_seg:
                            ks = KVSeg[ksb, kc]
                        else:
                            ks = 1
                        valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                    if causal or use_window:
                        if hq_pos:
                            qp = T.Cast("int64", QPos[qpb, qc])
                        else:
                            qp = T.Cast("int64", i)
                        if hkv_pos:
                            kp = T.Cast("int64", KVPos[kpb, kc])
                        else:
                            kp = T.Cast("int64", kj)
                        if causal:
                            valid = valid & (kp <= qp)
                        if has_wl:
                            valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                        if has_wr:
                            valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                    if use_cap:
                        x_c = (ST_local[j, i] * scale_f) * inv_cap
                        ax_c = T.abs(x_c)
                        z_c = T.exp2(-2.0 * LOG2E * ax_c)
                        t_abs = (1.0 - z_c) / (1.0 + z_c)
                        t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                        s_l2 = (cap * t_c) * LOG2E
                        cap_g = 1.0 - t_c * t_c
                        p_val = T.exp2(T.if_then_else(valid, s_l2 - LD_shared[i], -T.infinity(accum)))
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]) * cap_g)
                    else:
                        p_val = T.exp2(
                            T.if_then_else(valid, ST_local[j, i] * scale_log2e - LD_shared[i], -T.infinity(accum))
                        )
                        PT_shared[j, i] = T.Cast(ts, p_val)
                        dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))

                T.gemm(PT_shared, dO_shared, dV_tmem, clear_accum=True, mbar=mbar_dv[0])
                if split_qk:
                    T.gemm(dST_shared, Q0_shared, dK0_tmem, clear_accum=True, mbar=mbar_dk0[0])
                    T.gemm(dST_shared, Q1_shared, dK1_tmem, clear_accum=True, mbar=mbar_dk1[0])
                else:
                    T.gemm(dST_shared, Q_shared, dK_tmem, clear_accum=True, mbar=mbar_dk[0])
            else:
                for idx in T.Pipelined(num_q * G_sub, num_stages=pipe_stages):
                    if G_sub == 1:
                        by = g_base
                        m_iter = q_end - 1 - idx
                    else:
                        q_step = idx // G_sub
                        by = g_base + (idx - q_step * G_sub)
                        m_iter = q_end - 1 - q_step
                    q_base = m_iter * BM

                    if split_qk:
                        T.copy(Q[bz, by, q_base : q_base + BM, 0:DQK0], Q0_shared)
                        T.copy(Q[bz, by, q_base : q_base + BM, DQK0:DQK], Q1_shared)
                    else:
                        T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
                    T.copy(dO[bz, by, q_base : q_base + BM, :], dO_shared)
                    if use_tma_ld:
                        T.copy(L[bz, by, q_base : q_base + BM], L_shared)
                        T.copy(Delta[bz, by, q_base : q_base + BM], D_shared)
                    else:
                        for i in T.Parallel(BM):
                            qi = q_base + i
                            qi_c = T.min(qi, NQ - 1)
                            LD_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                            LD_shared[128 + i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

                    if split_qk:
                        T.gemm(K1_shared, Q1_shared, ST1_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s1[0])
                        T.gemm(K0_shared, Q0_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                        T.copy(ST1_tmem, ST1_local)
                        T.copy(ST_tmem, ST_local)
                        for j, i in T.Parallel(BN, BM):
                            ST_local[j, i] = ST_local[j, i] + ST1_local[j, i]
                        T.copy(dPT_tmem, dPT_local)
                    else:
                        T.gemm(K_shared, Q_shared, ST_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s[0])
                        T.gemm(V_shared, dO_shared, dPT_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                        T.copy(ST_tmem, ST_local)
                        T.copy(dPT_tmem, dPT_local)

                    if has_any_mask:
                        if fast_causal_only:
                            diag_thresh = q_base - k_base
                        if u_bounds:
                            needs_mask = (q_end_b <= q_start_b) | (m_iter < full_start_b) | (m_iter >= full_end_b)
                        else:
                            nm_0 = q_hi <= q_lo
                            if not nq_aligned:
                                nm_q = nm_0 | (q_base + BM > NQ)
                            else:
                                nm_q = nm_0
                            if not nk_aligned:
                                nm_k = nm_q | (k_base + BN > NK)
                            else:
                                nm_k = nm_q
                            if causal:
                                nm_c = nm_k | (k_base + BN > q_base + 1)
                            else:
                                nm_c = nm_k
                            if has_wl:
                                nm_wl = nm_c | (k_base < q_base + BM - 1 - wl_i)
                            else:
                                nm_wl = nm_c
                            if has_wr:
                                needs_mask = nm_wl | (k_base + BN > q_base + wr_i + 1)
                            else:
                                needs_mask = nm_wl

                        if needs_mask:
                            for j, i in T.Parallel(BN, BM):
                                qi = q_base + i
                                kj = k_base + j
                                qc = T.min(qi, NQ - 1)
                                kc = T.min(kj, NK - 1)
                                if not nq_aligned:
                                    v_q = has_q_range & (qi < NQ)
                                else:
                                    v_q = has_q_range
                                if not nk_aligned:
                                    v_qk = v_q & (kj < NK)
                                else:
                                    v_qk = v_q
                                if u_seg:
                                    if hq_seg:
                                        qs = QSeg[qsb, qc]
                                    else:
                                        qs = 1
                                    if hkv_seg:
                                        ks = KVSeg[ksb, kc]
                                    else:
                                        ks = 1
                                    v_seg = v_qk & (qs >= 0) & (ks >= 0) & (qs == ks)
                                else:
                                    v_seg = v_qk
                                if causal or use_window:
                                    if fast_causal_only:
                                        valid_v = v_seg & (j <= diag_thresh + i)
                                    else:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            v_c = v_seg & (kp <= qp)
                                        else:
                                            v_c = v_seg
                                        if has_wl:
                                            v_wl = v_c & (kp >= qp - T.Cast("int64", wl_i))
                                        else:
                                            v_wl = v_c
                                        if has_wr:
                                            valid_v = v_wl & (kp <= qp + T.Cast("int64", wr_i))
                                        else:
                                            valid_v = v_wl
                                else:
                                    valid_v = v_seg
                                if use_tma_ld:
                                    lv = L_shared[i]
                                    dv = D_shared[i]
                                else:
                                    lv = LD_shared[i]
                                    dv = LD_shared[128 + i]
                                if use_cap:
                                    x_c = (ST_local[j, i] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(T.if_then_else(valid_v, s_l2 - lv, -T.infinity(accum)))
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv) * cap_g
                                else:
                                    p_val = T.exp2(
                                        T.if_then_else(valid_v, ST_local[j, i] * scale_log2e - lv, -T.infinity(accum))
                                    )
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv)
                        else:
                            for j, i in T.Parallel(BN, BM):
                                if use_tma_ld:
                                    lv = L_shared[i]
                                    dv = D_shared[i]
                                else:
                                    lv = LD_shared[i]
                                    dv = LD_shared[128 + i]
                                if use_cap:
                                    x_c = (ST_local[j, i] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(s_l2 - lv)
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv) * cap_g
                                else:
                                    p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                                    ST_local[j, i] = p_val
                                    dPT_local[j, i] = p_val * (dPT_local[j, i] - dv)
                        # Unconditional SMEM writes outside `if needs_mask:` prevent TileLang
                        # ThreadSync from hoisting the pre-MMA barrier before the branch.
                        for j, i in T.Parallel(BN, BM):
                            PT_shared[j, i] = T.Cast(ts, ST_local[j, i])
                            dST_shared[j, i] = T.Cast(ts, dPT_local[j, i])
                    else:
                        for j, i in T.Parallel(BN, BM):
                            if use_tma_ld:
                                lv = L_shared[i]
                                dv = D_shared[i]
                            else:
                                lv = LD_shared[i]
                                dv = LD_shared[128 + i]
                            if use_cap:
                                x_c = (ST_local[j, i] * scale_f) * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                                p_val = T.exp2(s_l2 - lv)
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - dv) * cap_g)
                            else:
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - lv)
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - dv))

                    T.gemm(PT_shared, dO_shared, dV_tmem, clear_accum=(idx == 0), mbar=mbar_dv[0])
                    if split_qk:
                        T.gemm(dST_shared, Q0_shared, dK0_tmem, clear_accum=(idx == 0), mbar=mbar_dk0[0])
                        T.gemm(dST_shared, Q1_shared, dK1_tmem, clear_accum=(idx == 0), mbar=mbar_dk1[0])
                    else:
                        T.gemm(dST_shared, Q_shared, dK_tmem, clear_accum=(idx == 0), mbar=mbar_dk[0])

            if split_qk:
                T.copy(dK0_tmem, dK0_out_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, DQK0):
                        if GS == 1:
                            dK[bz, hk, k_base + j, d] = T.Cast(ts, dK0_out_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, d] = dK0_out_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, DQK0):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, hk, k_idx, d] = T.Cast(ts, dK0_out_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, d] = dK0_out_local[j, d] * scale_f

                if reuse_st_for_dk1:
                    T.copy(dK1_tmem, ST_local)
                    if nk_aligned:
                        for j, d in T.Parallel(BN, DQK1):
                            if GS == 1:
                                dK[bz, hk, k_base + j, DQK0 + d] = T.Cast(ts, ST_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_base + j, DQK0 + d] = ST_local[j, d] * scale_f
                    else:
                        for j, d in T.Parallel(BN, DQK1):
                            k_idx = k_base + j
                            if k_idx < NK:
                                if GS == 1:
                                    dK[bz, hk, k_idx, DQK0 + d] = T.Cast(ts, ST_local[j, d] * scale_f)
                                else:
                                    dK[bz, h_idx, k_idx, DQK0 + d] = ST_local[j, d] * scale_f
                else:
                    T.copy(dK1_tmem, dK1_out_local)
                    if nk_aligned:
                        for j, d in T.Parallel(BN, DQK1):
                            if GS == 1:
                                dK[bz, hk, k_base + j, DQK0 + d] = T.Cast(ts, dK1_out_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_base + j, DQK0 + d] = dK1_out_local[j, d] * scale_f
                    else:
                        for j, d in T.Parallel(BN, DQK1):
                            k_idx = k_base + j
                            if k_idx < NK:
                                if GS == 1:
                                    dK[bz, hk, k_idx, DQK0 + d] = T.Cast(ts, dK1_out_local[j, d] * scale_f)
                                else:
                                    dK[bz, h_idx, k_idx, DQK0 + d] = dK1_out_local[j, d] * scale_f

                if DV == DQK0:
                    T.copy(dV_tmem, dK0_out_local)
                    if nk_aligned:
                        for j, d in T.Parallel(BN, DV):
                            if GS == 1:
                                dV[bz, hk, k_base + j, d] = T.Cast(ts, dK0_out_local[j, d])
                            else:
                                dV[bz, h_idx, k_base + j, d] = dK0_out_local[j, d]
                    else:
                        for j, d in T.Parallel(BN, DV):
                            k_idx = k_base + j
                            if k_idx < NK:
                                if GS == 1:
                                    dV[bz, hk, k_idx, d] = T.Cast(ts, dK0_out_local[j, d])
                                else:
                                    dV[bz, h_idx, k_idx, d] = dK0_out_local[j, d]
                elif reuse_st_for_dk1:
                    T.copy(dV_tmem, ST_local)
                    if nk_aligned:
                        for j, d in T.Parallel(BN, DV):
                            if GS == 1:
                                dV[bz, hk, k_base + j, d] = T.Cast(ts, ST_local[j, d])
                            else:
                                dV[bz, h_idx, k_base + j, d] = ST_local[j, d]
                    else:
                        for j, d in T.Parallel(BN, DV):
                            k_idx = k_base + j
                            if k_idx < NK:
                                if GS == 1:
                                    dV[bz, hk, k_idx, d] = T.Cast(ts, ST_local[j, d])
                                else:
                                    dV[bz, h_idx, k_idx, d] = ST_local[j, d]
                else:
                    T.copy(dV_tmem, dK1_out_local)
                    if nk_aligned:
                        for j, d in T.Parallel(BN, DV):
                            if GS == 1:
                                dV[bz, hk, k_base + j, d] = T.Cast(ts, dK1_out_local[j, d])
                            else:
                                dV[bz, h_idx, k_base + j, d] = dK1_out_local[j, d]
                    else:
                        for j, d in T.Parallel(BN, DV):
                            k_idx = k_base + j
                            if k_idx < NK:
                                if GS == 1:
                                    dV[bz, hk, k_idx, d] = T.Cast(ts, dK1_out_local[j, d])
                                else:
                                    dV[bz, h_idx, k_idx, d] = dK1_out_local[j, d]
            elif same_dqk_dv:
                T.copy(dK_tmem, dKV_out_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, DQK):
                        if GS == 1:
                            dK[bz, hk, k_base + j, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, d] = dKV_out_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, DQK):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, hk, k_idx, d] = T.Cast(ts, dKV_out_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, d] = dKV_out_local[j, d] * scale_f

                T.copy(dV_tmem, dKV_out_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, DV):
                        if GS == 1:
                            dV[bz, hk, k_base + j, d] = T.Cast(ts, dKV_out_local[j, d])
                        else:
                            dV[bz, h_idx, k_base + j, d] = dKV_out_local[j, d]
                else:
                    for j, d in T.Parallel(BN, DV):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dV[bz, hk, k_idx, d] = T.Cast(ts, dKV_out_local[j, d])
                            else:
                                dV[bz, h_idx, k_idx, d] = dKV_out_local[j, d]
            else:
                T.copy(dK_tmem, dK_out_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, DQK):
                        if GS == 1:
                            dK[bz, hk, k_base + j, d] = T.Cast(ts, dK_out_local[j, d] * scale_f)
                        else:
                            dK[bz, h_idx, k_base + j, d] = dK_out_local[j, d] * scale_f
                else:
                    for j, d in T.Parallel(BN, DQK):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dK[bz, hk, k_idx, d] = T.Cast(ts, dK_out_local[j, d] * scale_f)
                            else:
                                dK[bz, h_idx, k_idx, d] = dK_out_local[j, d] * scale_f

                T.copy(dV_tmem, dV_out_local)
                if nk_aligned:
                    for j, d in T.Parallel(BN, DV):
                        if GS == 1:
                            dV[bz, hk, k_base + j, d] = T.Cast(ts, dV_out_local[j, d])
                        else:
                            dV[bz, h_idx, k_base + j, d] = dV_out_local[j, d]
                else:
                    for j, d in T.Parallel(BN, DV):
                        k_idx = k_base + j
                        if k_idx < NK:
                            if GS == 1:
                                dV[bz, hk, k_idx, d] = T.Cast(ts, dV_out_local[j, d])
                            else:
                                dV[bz, h_idx, k_idx, d] = dV_out_local[j, d]

    return bs_bwd_dkv_gqa_sm100_tmem


def make_bs_bwd_zero_dkv_prim_func(
    *,
    num_rows: int,
    head_dim_qk: int,
    head_dim_v: int,
    anchor_dtype,
    threads: int = 256,
):
    """Build a vectorized 2-output float32 zero-init ``@T.prim_func`` for fused MLA ``dK/dV`` atomics.

    Anchored on a 1-element device slice of ``Q`` so XLA places both zeroed
    FP32 accumulators on the caller GPU without JAX-side ``jnp.zeros`` and can
    never CSE-alias ``OutK`` and ``OutV``.

    Buffer contract (``out_idx=None``):
        ``(Anchor, OutK, OutV)``
    """
    ats = _dtype_str(anchor_dtype)
    M = int(num_rows)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = 32
    m_aligned = (M % BM) == 0
    split_dqk = DQK == 192
    DQK0 = 128
    DQK1 = 64

    @T.prim_func
    def bs_bwd_zero_dkv(
        Anchor: T.Tensor((1,), ats),
        OutK: T.Tensor((M, DQK), "float32"),
        OutV: T.Tensor((M, DV), "float32"),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            _ref = T.alloc_fragment((1,), ats)
            _ref[0] = Anchor[0]
            if m_aligned:
                if split_dqk:
                    for i, d in T.Parallel(BM, DQK0):
                        OutK[bx * BM + i, d] = 0.0
                    for i, d in T.Parallel(BM, DQK1):
                        OutK[bx * BM + i, DQK0 + d] = 0.0
                else:
                    for i, d in T.Parallel(BM, DQK):
                        OutK[bx * BM + i, d] = 0.0
                for i, d in T.Parallel(BM, DV):
                    OutV[bx * BM + i, d] = 0.0
            else:
                if split_dqk:
                    for i, d in T.Parallel(BM, DQK0):
                        row = bx * BM + i
                        if row < M:
                            OutK[row, d] = 0.0
                    for i, d in T.Parallel(BM, DQK1):
                        row = bx * BM + i
                        if row < M:
                            OutK[row, DQK0 + d] = 0.0
                else:
                    for i, d in T.Parallel(BM, DQK):
                        row = bx * BM + i
                        if row < M:
                            OutK[row, d] = 0.0
                for i, d in T.Parallel(BM, DV):
                    row = bx * BM + i
                    if row < M:
                        OutV[row, d] = 0.0

    return bs_bwd_zero_dkv


def make_bs_bwd_scale_cast_dkv_prim_func(
    *,
    num_rows: int,
    head_dim_qk: int,
    head_dim_v: int,
    softmax_scale: float,
    out_dtype,
    threads: int = 256,
):
    """Build a fused vectorized ``fp32 -> ts`` scale+cast ``@T.prim_func`` for MLA ``dK`` & ``dV``.

    Applies ``softmax_scale`` once to ``dK_f32`` and casts both ``dK`` and
    ``dV`` to ``out_dtype`` in a single launch after Q-stationary fused
    backward atomics.

    Buffer contract (``out_idx=None``):
        ``(dK_f32, dV_f32, dK_out, dV_out)``
    """
    ts = _dtype_str(out_dtype)
    M = int(num_rows)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = 32
    m_aligned = (M % BM) == 0
    scale_f = float(softmax_scale)
    split_dqk = DQK == 192
    DQK0 = 128
    DQK1 = 64

    @T.prim_func
    def bs_bwd_scale_cast_dkv(
        dK_f32: T.Tensor((M, DQK), "float32"),
        dV_f32: T.Tensor((M, DV), "float32"),
        dK_out: T.Tensor((M, DQK), ts),
        dV_out: T.Tensor((M, DV), ts),
    ):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            if m_aligned:
                if split_dqk:
                    for i, d in T.Parallel(BM, DQK0):
                        dK_out[bx * BM + i, d] = T.Cast(ts, dK_f32[bx * BM + i, d] * scale_f)
                    for i, d in T.Parallel(BM, DQK1):
                        dK_out[bx * BM + i, DQK0 + d] = T.Cast(ts, dK_f32[bx * BM + i, DQK0 + d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, DQK):
                        dK_out[bx * BM + i, d] = T.Cast(ts, dK_f32[bx * BM + i, d] * scale_f)
                for i, d in T.Parallel(BM, DV):
                    dV_out[bx * BM + i, d] = T.Cast(ts, dV_f32[bx * BM + i, d])
            else:
                if split_dqk:
                    for i, d in T.Parallel(BM, DQK0):
                        row = bx * BM + i
                        if row < M:
                            dK_out[row, d] = T.Cast(ts, dK_f32[row, d] * scale_f)
                    for i, d in T.Parallel(BM, DQK1):
                        row = bx * BM + i
                        if row < M:
                            dK_out[row, DQK0 + d] = T.Cast(ts, dK_f32[row, DQK0 + d] * scale_f)
                else:
                    for i, d in T.Parallel(BM, DQK):
                        row = bx * BM + i
                        if row < M:
                            dK_out[row, d] = T.Cast(ts, dK_f32[row, d] * scale_f)
                for i, d in T.Parallel(BM, DV):
                    row = bx * BM + i
                    if row < M:
                        dV_out[row, d] = T.Cast(ts, dV_f32[row, d])

    return bs_bwd_scale_cast_dkv


def make_bs_bwd_fused_qstat_mla_sm100_tmem_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int = 192,
    head_dim_v: int = 128,
    block_m: int = 128,
    block_n: int = 128,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None = None,
    use_bounds: bool = False,
    use_segments: bool = False,
    has_q_seg: bool = False,
    has_kv_seg: bool = False,
    q_seg_batch: int = 1,
    kv_seg_batch: int = 1,
    use_positions: bool = False,
    has_q_pos: bool = False,
    has_kv_pos: bool = False,
    q_pos_batch: int = 1,
    kv_pos_batch: int = 1,
    logits_soft_cap: float | None = None,
    dtype,
    threads: int = 256,
):
    """Build Blackwell SM100 TMEM + ``tcgen05`` Q-stationary Fused 5-GEMM ``dQ+dK+dV`` for MLA ``(192, 128)``.

    Replaces separate ``dQ`` + ``dK/dV`` launches (7 GEMMs, 39.58 TF/layer on
    Kimi-K3) with a single Q-stationary 5-GEMM kernel at ``BM=128, BN=128``
    (28.59 TF/layer, **-27.8% GEMM FLOPs**, **2x fewer iterations**, and full
    ``128x128`` ``tcgen05`` N-width across every GEMM):

    - **Single-head L2 residency (KV-head-outer grid ``(G * NB_Q, HK, B)``):**
      All 148 B300 SMs execute one KV head at a time. For Kimi-K3 MLA
      (``S=32768, D_qk=192, D_v=128``), one head's ``K + V + dK_f32 + dV_f32``
      is only ``62.9 MiB`` (half of B300's 128 MiB L2!), eliminating HBM
      thrashing on both KV reads and FP32 atomics.
    - **Mathematically collision-free K-tile traversal:**
      Causal descending order ``k_step_s = loop_count - 1 - k_step`` (zero
      modulo on MHA ``G=1``; ``(loop_count - 1 - k_step + g_local * 13) % loop_count``
      on GQA) guarantees 0 atomic collisions across all 148 SMs on every step
      and bounds the active sliding window to ``35.5 MiB`` even at ``S=131072``.
    - **Direct ``S_tmem`` K-accumulation (zero ``S1_tmem`` / ``S1_local``):**
      Issues ``Q0@K0^T`` (``clear_accum=True``) + ``Q1@K1^T`` (``clear_accum=False``)
      + ``dO@V^T`` back-to-back into ``S_tmem`` and ``dP_tmem``, overlapping
      ``S_tmem`` drain with ``dP`` MMA completion.
    - **100% coalesced 128-byte ``T.atomic_add``s overlapped with MMA:**
      ``dV^T = dO^T @ P`` and ``dK0^T = Q0^T @ dS`` put ``d`` on ``tcgen05.ld``
      warp lanes for direct 128B-coalesced ``dV``/``dK0`` atomics (``dV``
      hidden behind the 4-GEMM ``dQ0/dQ1/dK0/dK1`` burst, ``dK0`` hidden behind
      ``dK1`` MMA); ``dK1 = dS^T @ Q1 (128, 64)`` stages cleanly in a full
      ``(128, 64)`` FP32 tile (sharing the disjoint ``32 KiB`` ``V/P_dS`` slot)
      with an explicit ``tid`` loop for 100% coalesced 128B ``dK1`` atomics.
    - **SMEM (``160 KiB`` live after liveness merge; all 2D ``>= 16 KiB``, strict ``1024 B`` multiples):**
      ``Q0 (32) + Q1 (16) + dO (32) + K0 (32) + K1 (16) + max(V (32), P_dS (32), dK1_stage (32))``.
    - **TMEM (``512 cols <= 512``, all ``M = 128`` rows, 128-col buffers first):**
      ``dQ0 (128) + S/dV^T/dK0^T (128) + dP (128) + dQ1 (64) + dK1 (64)``.
    - **Registers (``162`` peak live / ``194`` declared << ``255`` at ``__launch_bounds__(256, 1)``):**
      Zero register spills; reuses ``S_local`` and ``dK1_local`` for epilogue ``dQ0/dQ1``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={11: 1, 12: 2}``):
        ``(Q, K, V, dO, L, Delta, QSeg, KVSeg, QPos, KVPos, BlockBounds,
           dK_in, dV_in, dQ, dK_out, dV_out)``
    """
    ts = _dtype_str(dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    if ts not in ("float16", "bfloat16"):
        raise ValueError(f"bs_bwd_fused_qstat_mla_sm100_tmem supports float16/bfloat16 only, got {ts!r}.")
    if DQK != 192 or DV != 128 or BM != 128 or BN != 128 or THR != 256:
        raise ValueError(
            "bs_bwd_fused_qstat_mla_sm100_tmem requires DQK=192, DV=128, BM=128, BN=128, threads=256, "
            f"got DQK={DQK}, DV={DV}, BM={BM}, BN={BN}, threads={THR}."
        )
    DQK0 = 128
    DQK1 = 64

    NB_Q = (NQ + BM - 1) // BM
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_bounds = bool(use_bounds)
    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    u_pos = bool(use_positions)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    BB_B = B if u_bounds else 1
    BB_Q = NB_Q if u_bounds else 1

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1

    nq_aligned = (NQ % BM) == 0
    nk_aligned = (NK % BN) == 0
    reverse_q = bool(causal and (not use_window) and (not u_bounds))
    has_any_mask = bool(causal or use_window or u_seg or u_pos or u_bounds or (not nq_aligned) or (not nk_aligned))
    fast_causal_only = bool(causal and (not use_window) and (not u_bounds) and (not u_seg) and (not u_pos))

    @T.prim_func
    def bs_bwd_fused_qstat_mla_sm100_tmem(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        BlockBounds: T.Tensor((BB_B, BB_Q, 4), "int32"),
        dK_in: T.Tensor((B, HK, NK, DQK), accum),
        dV_in: T.Tensor((B, HK, NK, DV), accum),
        dQ: T.Tensor((B, H, NQ, DQK), ts),
        dK_out: T.Tensor((B, HK, NK, DQK), accum),
        dV_out: T.Tensor((B, HK, NK, DV), accum),
    ):
        with T.Kernel(G * NB_Q, HK, B, threads=THR) as (gx_raw, kv_head, bz):
            tid = T.get_thread_binding(0)
            if G == 1:
                mx_raw = gx_raw
                g_local = 0
                by = kv_head
            else:
                mx_raw = gx_raw // G
                g_local = gx_raw - mx_raw * G
                by = kv_head * G + g_local
            if reverse_q:
                mx = NB_Q - 1 - mx_raw
            else:
                mx = mx_raw
            q_base = mx * BM

            # 2D SMEM tiles (all >= 16 KiB, strict 1024B multiples; 224 KiB unmerged <= 227 KiB B300 SMEM):
            # Single P_dS_shared (32 KiB) keeps total dynamic SMEM strictly <= 224 KiB even without aliasing.
            Q0_shared = T.alloc_shared((BM, DQK0), ts)
            Q1_shared = T.alloc_shared((BM, DQK1), ts)
            dO_shared = T.alloc_shared((BM, DV), ts)
            K0_shared = T.alloc_shared((BN, DQK0), ts)
            K1_shared = T.alloc_shared((BN, DQK1), ts)
            V_shared = T.alloc_shared((BN, DV), ts)
            P_dS_shared = T.alloc_shared((BM, BN), ts)
            dK1_stage_sh = T.alloc_shared((BN, DQK1), accum)

            # Blackwell 128-row TMEM accumulators (128-col buffers first; 512 cols <= 512)
            dQ0_tmem = T.alloc_tmem((BM, DQK0), accum)
            S_tmem = T.alloc_tmem((BM, BN), accum)
            dP_tmem = T.alloc_tmem((BM, BN), accum)
            dQ1_tmem = T.alloc_tmem((BM, DQK1), accum)
            dK1_tmem = T.alloc_tmem((BN, DQK1), accum)

            mbar_s0 = T.alloc_barrier(1)
            mbar_s1 = T.alloc_barrier(1)
            mbar_dp = T.alloc_barrier(1)
            mbar_dv = T.alloc_barrier(1)
            mbar_dq0 = T.alloc_barrier(1)
            mbar_dq1 = T.alloc_barrier(1)
            mbar_dk0 = T.alloc_barrier(1)
            mbar_dk1 = T.alloc_barrier(1)
            p_s0 = T.alloc_var("int32")
            p_s0 = 0
            p_s1 = T.alloc_var("int32")
            p_s1 = 0
            p_dp = T.alloc_var("int32")
            p_dp = 0
            p_dv = T.alloc_var("int32")
            p_dv = 0
            p_dq0 = T.alloc_var("int32")
            p_dq0 = 0
            p_dq1 = T.alloc_var("int32")
            p_dq1 = 0
            p_dk0 = T.alloc_var("int32")
            p_dk0 = 0
            p_dk1 = T.alloc_var("int32")
            p_dk1 = 0

            # Register fragments: 162 declared << 255 -> zero spills (no dS_local needed)
            L_tile = T.alloc_fragment((BM,), accum)
            D_tile = T.alloc_fragment((BM,), accum)
            S_local = T.alloc_fragment((BM, BN), accum)
            dP_local = T.alloc_fragment((BM, BN), accum)
            dK1_local = T.alloc_fragment((BN, DQK1), accum)

            if nq_aligned:
                T.copy(Q[bz, by, q_base : q_base + BM, 0:DQK0], Q0_shared)
                T.copy(Q[bz, by, q_base : q_base + BM, DQK0:DQK], Q1_shared)
                T.copy(dO[bz, by, q_base : q_base + BM, :], dO_shared)
            else:
                for i, d in T.Parallel(BM, DQK0):
                    qi = q_base + i
                    if qi < NQ:
                        Q0_shared[i, d] = Q[bz, by, qi, d]
                        dO_shared[i, d] = dO[bz, by, qi, d]
                    else:
                        Q0_shared[i, d] = T.Cast(ts, 0.0)
                        dO_shared[i, d] = T.Cast(ts, 0.0)
                for i, d in T.Parallel(BM, DQK1):
                    qi = q_base + i
                    if qi < NQ:
                        Q1_shared[i, d] = Q[bz, by, qi, DQK0 + d]
                    else:
                        Q1_shared[i, d] = T.Cast(ts, 0.0)

            for i in T.Parallel(BM):
                qi = q_base + i
                qi_c = T.min(qi, NQ - 1)
                l_raw = L[bz, by, qi_c]
                L_tile[i] = T.if_then_else((qi < NQ) & (l_raw > -1.0e30), l_raw, 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz

            if u_bounds:
                k_start_b = BlockBounds[bz, mx, 0]
                k_end_b = BlockBounds[bz, mx, 1]
                full_start_b = BlockBounds[bz, mx, 2]
                full_end_b = BlockBounds[bz, mx, 3]
                has_k_range = k_end_b > k_start_b
                k_tile_start = T.if_then_else(has_k_range, k_start_b, 0)
                loop_count = T.max(1, k_end_b - k_start_b)
            else:
                if use_window:
                    k_lo = T.max(0, q_base - wl_i)
                    k_hi_w = T.min(NK, q_base + BM + wr_i)
                else:
                    k_lo = 0
                    k_hi_w = NK
                if causal:
                    k_hi = T.min(k_hi_w, q_base + BM)
                else:
                    k_hi = k_hi_w
                has_k_range = k_hi > k_lo
                k_tile_start = T.if_then_else(has_k_range, k_lo // BN, 0)
                k_tile_end = T.if_then_else(has_k_range, T.ceildiv(T.max(1, k_hi), BN), 1)
                loop_count = T.max(1, k_tile_end - k_tile_start)

            for k_step in T.serial(loop_count):
                # Collision-free L2-local traversal across all 148 concurrent SMs
                if causal:
                    if G == 1:
                        k_step_s = loop_count - 1 - k_step
                    else:
                        k_step_s = (loop_count - 1 - k_step + g_local * 13) % loop_count
                else:
                    if G == 1:
                        k_step_s = (k_step + mx) % loop_count
                    else:
                        k_step_s = (k_step + g_local * 13 + mx) % loop_count
                if u_bounds or use_window:
                    k_tile = k_tile_start + k_step_s
                    k_base = k_tile * BN
                else:
                    k_tile = k_step_s
                    k_base = k_step_s * BN

                if nk_aligned:
                    T.copy(K[bz, kv_head, k_base : k_base + BN, 0:DQK0], K0_shared)
                    T.copy(K[bz, kv_head, k_base : k_base + BN, DQK0:DQK], K1_shared)
                    T.copy(V[bz, kv_head, k_base : k_base + BN, :], V_shared)
                else:
                    for j, d in T.Parallel(BN, DQK0):
                        kj = k_base + j
                        if kj < NK:
                            K0_shared[j, d] = K[bz, kv_head, kj, d]
                            V_shared[j, d] = V[bz, kv_head, kj, d]
                        else:
                            K0_shared[j, d] = T.Cast(ts, 0.0)
                            V_shared[j, d] = T.Cast(ts, 0.0)
                    for j, d in T.Parallel(BN, DQK1):
                        kj = k_base + j
                        if kj < NK:
                            K1_shared[j, d] = K[bz, kv_head, kj, DQK0 + d]
                        else:
                            K1_shared[j, d] = T.Cast(ts, 0.0)
                T.sync_threads()

                # GEMM 1 & 2 back-to-back: S = Q0@K0^T + Q1@K1^T -> S_tmem, dP = dO@V^T -> dP_tmem
                T.tcgen05_gemm(Q0_shared, K0_shared, S_tmem, transpose_B=True, clear_accum=True, mbar=mbar_s0[0])
                T.tcgen05_gemm(Q1_shared, K1_shared, S_tmem, transpose_B=True, clear_accum=False, mbar=mbar_s1[0])
                T.tcgen05_gemm(dO_shared, V_shared, dP_tmem, transpose_B=True, clear_accum=True, mbar=mbar_dp[0])
                T.mbarrier_wait_parity(mbar_s0[0], p_s0)
                p_s0 = p_s0 ^ 1
                T.mbarrier_wait_parity(mbar_s1[0], p_s1)
                p_s1 = p_s1 ^ 1
                T.copy(S_tmem, S_local)
                T.mbarrier_wait_parity(mbar_dp[0], p_dp)
                p_dp = p_dp ^ 1
                T.copy(dP_tmem, dP_local)
                T.sync_threads()

                if has_any_mask:
                    if fast_causal_only:
                        diag_thresh = q_base - k_base
                    if u_bounds:
                        needs_mask = (k_end_b <= k_start_b) | (k_tile < full_start_b) | (k_tile >= full_end_b)
                    elif fast_causal_only:
                        if nq_aligned and nk_aligned:
                            needs_mask = k_base + BN > q_base + 1
                        elif nq_aligned:
                            needs_mask = (k_base + BN > q_base + 1) | (k_base + BN > NK)
                        elif nk_aligned:
                            needs_mask = (k_base + BN > q_base + 1) | (q_base + BM > NQ)
                        else:
                            needs_mask = (k_base + BN > q_base + 1) | (q_base + BM > NQ) | (k_base + BN > NK)
                    else:
                        nm_0 = k_hi <= k_lo
                        if not nq_aligned:
                            nm_q = nm_0 | (q_base + BM > NQ)
                        else:
                            nm_q = nm_0
                        if not nk_aligned:
                            nm_k = nm_q | (k_base + BN > NK)
                        else:
                            nm_k = nm_q
                        if causal:
                            nm_c = nm_k | (k_base + BN > q_base + 1)
                        else:
                            nm_c = nm_k
                        if has_wl:
                            nm_wl = nm_c | (k_base < q_base + BM - 1 - wl_i)
                        else:
                            nm_wl = nm_c
                        if has_wr:
                            needs_mask = nm_wl | (k_base + BN > q_base + wr_i + 1)
                        else:
                            needs_mask = nm_wl

                    if needs_mask:
                        if fast_causal_only and (not use_cap):
                            if nq_aligned and nk_aligned:
                                for i, j in T.Parallel(BM, BN):
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            j <= diag_thresh + i,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum),
                                        )
                                    )
                                    S_local[i, j] = p_val
                                    dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                            else:
                                for i, j in T.Parallel(BM, BN):
                                    v_c0 = j <= diag_thresh + i
                                    if not nq_aligned:
                                        v_cq = v_c0 & (q_base + i < NQ)
                                    else:
                                        v_cq = v_c0
                                    if not nk_aligned:
                                        valid_v = v_cq & (k_base + j < NK)
                                    else:
                                        valid_v = v_cq
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid_v,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum),
                                        )
                                    )
                                    S_local[i, j] = p_val
                                    dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                        else:
                            for i, j in T.Parallel(BM, BN):
                                qi = q_base + i
                                kj = k_base + j
                                qc = T.min(qi, NQ - 1)
                                kc = T.min(kj, NK - 1)
                                if not nq_aligned:
                                    v_q = has_k_range & (qi < NQ)
                                else:
                                    v_q = has_k_range
                                if not nk_aligned:
                                    v_qk = v_q & (kj < NK)
                                else:
                                    v_qk = v_q
                                if u_seg:
                                    if hq_seg:
                                        qs = QSeg[qsb, qc]
                                    else:
                                        qs = 1
                                    if hkv_seg:
                                        ks = KVSeg[ksb, kc]
                                    else:
                                        ks = 1
                                    v_seg = v_qk & (qs >= 0) & (ks >= 0) & (qs == ks)
                                else:
                                    v_seg = v_qk
                                if causal or use_window:
                                    if fast_causal_only:
                                        valid_v = v_seg & (j <= diag_thresh + i)
                                    else:
                                        if hq_pos:
                                            qp = T.Cast("int64", QPos[qpb, qc])
                                        else:
                                            qp = T.Cast("int64", qi)
                                        if hkv_pos:
                                            kp = T.Cast("int64", KVPos[kpb, kc])
                                        else:
                                            kp = T.Cast("int64", kj)
                                        if causal:
                                            v_c = v_seg & (kp <= qp)
                                        else:
                                            v_c = v_seg
                                        if has_wl:
                                            v_wl = v_c & (kp >= qp - T.Cast("int64", wl_i))
                                        else:
                                            v_wl = v_c
                                        if has_wr:
                                            valid_v = v_wl & (kp <= qp + T.Cast("int64", wr_i))
                                        else:
                                            valid_v = v_wl
                                else:
                                    valid_v = v_seg
                                if use_cap:
                                    x_c = (S_local[i, j] * scale_f) * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                    p_val = T.exp2(T.if_then_else(valid_v, s_l2 - L_tile[i], -T.infinity(accum)))
                                    S_local[i, j] = p_val
                                    dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                                else:
                                    p_val = T.exp2(
                                        T.if_then_else(
                                            valid_v,
                                            S_local[i, j] * scale_log2e - L_tile[i],
                                            -T.infinity(accum),
                                        )
                                    )
                                    S_local[i, j] = p_val
                                    dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                    else:
                        for i, j in T.Parallel(BM, BN):
                            if use_cap:
                                x_c = (S_local[i, j] * scale_f) * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                                p_val = T.exp2(s_l2 - L_tile[i])
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                            else:
                                p_val = T.exp2(S_local[i, j] * scale_log2e - L_tile[i])
                                S_local[i, j] = p_val
                                dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])

                    # Unconditional SMEM write outside `if needs_mask:` keeps ThreadSync barriers clean
                    for i, j in T.Parallel(BM, BN):
                        P_dS_shared[i, j] = T.Cast(ts, S_local[i, j])
                else:
                    for i, j in T.Parallel(BM, BN):
                        if use_cap:
                            x_c = (S_local[i, j] * scale_f) * inv_cap
                            ax_c = T.abs(x_c)
                            z_c = T.exp2(-2.0 * LOG2E * ax_c)
                            t_abs = (1.0 - z_c) / (1.0 + z_c)
                            t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                            s_l2 = (cap * t_c) * LOG2E
                            cap_g = 1.0 - t_c * t_c
                            p_val = T.exp2(s_l2 - L_tile[i])
                            P_dS_shared[i, j] = T.Cast(ts, p_val)
                            dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i]) * cap_g
                        else:
                            p_val = T.exp2(S_local[i, j] * scale_log2e - L_tile[i])
                            P_dS_shared[i, j] = T.Cast(ts, p_val)
                            dP_local[i, j] = p_val * (dP_local[i, j] - D_tile[i])
                T.sync_threads()

                # GEMM 3: dV^T = dO^T @ P -> S_tmem; drain into S_local before reusing P_dS_shared for dS
                T.tcgen05_gemm(dO_shared, P_dS_shared, S_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dv[0])
                T.mbarrier_wait_parity(mbar_dv[0], p_dv)
                p_dv = p_dv ^ 1
                T.copy(S_tmem, S_local)

                # Stage dS directly from dP_local (zero dS_local regs!), then launch unbroken 4-GEMM burst!
                for i, j in T.Parallel(BM, BN):
                    P_dS_shared[i, j] = T.Cast(ts, dP_local[i, j])
                T.sync_threads()

                T.tcgen05_gemm(P_dS_shared, K0_shared, dQ0_tmem, clear_accum=(k_step == 0), mbar=mbar_dq0[0])
                T.tcgen05_gemm(P_dS_shared, K1_shared, dQ1_tmem, clear_accum=(k_step == 0), mbar=mbar_dq1[0])
                T.tcgen05_gemm(Q0_shared, P_dS_shared, S_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dk0[0])
                T.tcgen05_gemm(P_dS_shared, Q1_shared, dK1_tmem, transpose_A=True, clear_accum=True, mbar=mbar_dk1[0])

                # Overlap 100% coalesced 128B dV L2 atomics with dQ0/dQ1/dK0/dK1 tensor-core burst
                if nk_aligned:
                    for d, j in T.Parallel(DV, BN):
                        T.atomic_add(dV_out[bz, kv_head, k_base + j, d], S_local[d, j])
                else:
                    for d, j in T.Parallel(DV, BN):
                        kj = k_base + j
                        if kj < NK:
                            T.atomic_add(dV_out[bz, kv_head, kj, d], S_local[d, j])

                # Wait for dQ0/dQ1/dK0, drain & issue coalesced dK0 atomics while dK1 finishes on tensor cores
                T.mbarrier_wait_parity(mbar_dq0[0], p_dq0)
                p_dq0 = p_dq0 ^ 1
                T.mbarrier_wait_parity(mbar_dq1[0], p_dq1)
                p_dq1 = p_dq1 ^ 1
                T.mbarrier_wait_parity(mbar_dk0[0], p_dk0)
                p_dk0 = p_dk0 ^ 1
                T.copy(S_tmem, S_local)
                if nk_aligned:
                    for d, j in T.Parallel(DQK0, BN):
                        T.atomic_add(dK_out[bz, kv_head, k_base + j, d], S_local[d, j])
                else:
                    for d, j in T.Parallel(DQK0, BN):
                        kj = k_base + j
                        if kj < NK:
                            T.atomic_add(dK_out[bz, kv_head, kj, d], S_local[d, j])

                # Wait for dK1 AFTER P_dS_shared is dead so dK1_stage_sh aliases P_dS_shared (160 KiB SMEM!)
                T.mbarrier_wait_parity(mbar_dk1[0], p_dk1)
                p_dk1 = p_dk1 ^ 1
                T.copy(dK1_tmem, dK1_local)
                for j, d in T.Parallel(BN, DQK1):
                    dK1_stage_sh[j, d] = dK1_local[j, d]
                T.sync_threads()
                for step in T.serial((BN * DQK1) // THR):
                    flat = step * THR + tid
                    jj = flat // DQK1
                    dd = flat - jj * DQK1
                    kj = k_base + jj
                    if nk_aligned:
                        T.atomic_add(dK_out[bz, kv_head, kj, DQK0 + dd], dK1_stage_sh[jj, dd])
                    else:
                        if kj < NK:
                            T.atomic_add(dK_out[bz, kv_head, kj, DQK0 + dd], dK1_stage_sh[jj, dd])
                T.sync_threads()

            # Epilogue: drain persistent dQ0_tmem & dQ1_tmem reusing S_local and dK1_local (zero spills)
            T.copy(dQ0_tmem, S_local)
            if nq_aligned:
                for i, d in T.Parallel(BM, DQK0):
                    dQ[bz, by, q_base + i, d] = T.Cast(ts, S_local[i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, DQK0):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        dQ[bz, by, q_idx, d] = T.Cast(ts, S_local[i, d] * scale_f)

            T.copy(dQ1_tmem, dK1_local)
            if nq_aligned:
                for i, d in T.Parallel(BM, DQK1):
                    dQ[bz, by, q_base + i, DQK0 + d] = T.Cast(ts, dK1_local[i, d] * scale_f)
            else:
                for i, d in T.Parallel(BM, DQK1):
                    q_idx = q_base + i
                    if q_idx < NQ:
                        dQ[bz, by, q_idx, DQK0 + d] = T.Cast(ts, dK1_local[i, d] * scale_f)

    return bs_bwd_fused_qstat_mla_sm100_tmem


# =============================================================================
# 4. General Block-Sparse CSR Kernels (SM80/SM90, fp32, arbitrary D, mask/bias)
# =============================================================================


def make_bs_fwd_sparse_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    use_softmax_aux: bool,
    dtype,
    threads: int = 128,
):
    """Build general CSR block-sparse native BHTD forward ``@T.prim_func``.

    Iterates exclusively over ``ActiveKEntries[bz, bx, 0..ActiveKCounts-1]``
    using ``T.serial`` (zero wasted GEMMs on empty blocks or sparse holes),
    supports arbitrary ``head_dim_qk != head_dim_v`` (internally padded to
    multiples of 16 via ``T.clear`` + guarded copy), ``bf16``/``fp16``/``fp32``,
    dense ``attention_mask``, additive ``bias``, packed segments, custom
    positions, causal, sliding window, ``logits_soft_cap``, and ``softmax_aux``.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, QSeg, KVSeg, QPos, KVPos, AttentionMask, Bias, SoftmaxAux,
           ActiveKEntries, ActiveKCounts, O, L)``
    """
    ts = _dtype_str(dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    DQK_PAD = _pad16(DQK)
    DV_PAD = _pad16(DV)
    dqk_aligned = DQK == DQK_PAD
    dv_aligned = DV == DV_PAD
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap
    fast_scale = (scale_f > 0.0) and (not use_cap) and (not use_bias)

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)
    u_mask = bool(use_mask)
    u_bias = bool(use_bias)
    u_sink = bool(use_softmax_aux)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    MB, MH, MQ, MK = (int(x) for x in mask_shape)
    BB, BH, BQ, BK = (int(x) for x in bias_shape)
    AUX_H = H if u_sink else 1

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1
    mb_bcast = MB == 1
    mh_bcast = MH == 1
    mq_bcast = MQ == 1
    mk_bcast = MK == 1
    bb_bcast = BB == 1
    bh_bcast = BH == 1
    bq_bcast = BQ == 1
    bk_bcast = BK == 1

    use_tcopy_q = dqk_aligned and _can_tma_copy_2d(BM, DQK_PAD, ts)
    use_tcopy_k = dqk_aligned and _can_tma_copy_2d(BN, DQK_PAD, ts)
    use_tcopy_v = dv_aligned and _can_tma_copy_2d(BN, DV_PAD, ts)
    swz_q = use_tcopy_q and _can_swizzle_2d(BM, DQK_PAD, ts)
    swz_k = use_tcopy_k and _can_swizzle_2d(BN, DQK_PAD, ts)
    swz_v = use_tcopy_v and _can_swizzle_2d(BN, DV_PAD, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, min(DQK_PAD, DV_PAD), THR)
    if swz_q or swz_k or swz_v:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def bs_fwd_sparse(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        SoftmaxAux: T.Tensor((AUX_H,), accum),
        ActiveKEntries: T.Tensor((B, NB_Q, NB_K), "int32"),
        ActiveKCounts: T.Tensor((B, NB_Q), "int32"),
        O: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
    ):
        with T.Kernel(H, NB_Q, B, threads=THR) as (by, bx, bz):
            kv_head = by // G
            q_base = bx * BM

            Q_shared = T.alloc_shared((BM, DQK_PAD), ts)
            K_shared = T.alloc_shared((BN, DQK_PAD), ts)
            V_shared = T.alloc_shared((BN, DV_PAD), ts)
            P_shared = T.alloc_shared((BM, BN), ts)

            S_local = T.alloc_fragment((BM, BN), accum)
            O_local = T.alloc_fragment((BM, DV_PAD), accum)
            m_local = T.alloc_fragment((BM,), accum)
            row_max = T.alloc_fragment((BM,), accum)
            shift = T.alloc_fragment((BM,), accum)
            l_local = T.alloc_fragment((BM,), accum)
            row_sum = T.alloc_fragment((BM,), accum)
            alpha = T.alloc_fragment((BM,), accum)

            if swz_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if swz_k:
                T.annotate_layout({K_shared: make_swizzled_layout(K_shared)})
            if swz_v:
                T.annotate_layout({V_shared: make_swizzled_layout(V_shared)})

            if use_tcopy_q:
                T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
            else:
                T.clear(Q_shared)
                for i, d in T.Parallel(BM, DQK_PAD):
                    qi = q_base + i
                    if (qi < NQ) & (d < DQK):
                        Q_shared[i, d] = Q[bz, by, qi, d]

            T.fill(O_local, 0)
            T.fill(l_local, 0)
            T.fill(m_local, -T.infinity(accum))

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz
            if mb_bcast:
                mb = 0
            else:
                mb = bz
            if mh_bcast:
                mh = 0
            else:
                mh = by
            if bb_bcast:
                bb = 0
            else:
                bb = bz
            if bh_bcast:
                bh = 0
            else:
                bh = by

            n_active = ActiveKCounts[bz, bx]

            for step in T.serial(n_active):
                entry = ActiveKEntries[bz, bx, step]
                kb = entry >> 1
                is_full_flag = entry & 1
                k_base = kb * BN

                if use_tcopy_k:
                    T.copy(K[bz, kv_head, k_base : k_base + BN, :], K_shared)
                else:
                    T.clear(K_shared)
                    for j, d in T.Parallel(BN, DQK_PAD):
                        kj = k_base + j
                        if (kj < NK) & (d < DQK):
                            K_shared[j, d] = K[bz, kv_head, kj, d]

                if use_tcopy_v:
                    T.copy(V[bz, kv_head, k_base : k_base + BN, :], V_shared)
                else:
                    T.clear(V_shared)
                    for j, d in T.Parallel(BN, DV_PAD):
                        kj = k_base + j
                        if (kj < NK) & (d < DV):
                            V_shared[j, d] = V[bz, kv_head, kj, d]

                if use_full_row:
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_local,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                else:
                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)

                if fast_scale:
                    if is_full_flag == 0:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            kj = k_base + j
                            qc = T.min(qi, NQ - 1)
                            kc = T.min(kj, NK - 1)
                            valid = (qi < NQ) & (kj < NK)
                            if u_seg:
                                if hq_seg:
                                    qs = QSeg[qsb, qc]
                                else:
                                    qs = 1
                                if hkv_seg:
                                    ks = KVSeg[ksb, kc]
                                else:
                                    ks = 1
                                valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                            if causal or use_window:
                                if hq_pos:
                                    qp = T.Cast("int64", QPos[qpb, qc])
                                else:
                                    qp = T.Cast("int64", qi)
                                if hkv_pos:
                                    kp = T.Cast("int64", KVPos[kpb, kc])
                                else:
                                    kp = T.Cast("int64", kj)
                                if causal:
                                    valid = valid & (kp <= qp)
                                if has_wl:
                                    valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                if has_wr:
                                    valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                            if u_mask:
                                if mq_bcast:
                                    mq = 0
                                else:
                                    mq = qc
                                if mk_bcast:
                                    mk = 0
                                else:
                                    mk = kc
                                valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                            S_local[i, j] = T.if_then_else(valid, S_local[i, j], -T.infinity(accum))

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_old = m_local[i]
                        rm_scaled = T.if_then_else(
                            row_max[i] <= -1.0e30,
                            -T.infinity(accum),
                            row_max[i] * scale_log2e,
                        )
                        m_new = T.max(m_old, rm_scaled)
                        m_local[i] = m_new
                        shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                        shift[i] = shift_val
                        alpha[i] = T.exp2(m_old - shift_val)

                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(S_local[i, j] * scale_log2e - shift[i])
                        S_local[i, j] = p_val
                        P_shared[i, j] = T.Cast(ts, p_val)
                else:
                    if is_full_flag != 0:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            kj = k_base + j
                            s = S_local[i, j] * scale_f
                            if u_bias:
                                if bq_bcast:
                                    bq = 0
                                else:
                                    bq = T.min(qi, NQ - 1)
                                if bk_bcast:
                                    bk = 0
                                else:
                                    bk = T.min(kj, NK - 1)
                                s = s + T.Cast(accum, Bias[bb, bh, bq, bk])
                            if use_cap:
                                x_c = s * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_c = (1.0 - z_c) / (1.0 + z_c)
                                s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                            S_local[i, j] = s * LOG2E
                    else:
                        for i, j in T.Parallel(BM, BN):
                            qi = q_base + i
                            kj = k_base + j
                            qc = T.min(qi, NQ - 1)
                            kc = T.min(kj, NK - 1)
                            s = S_local[i, j] * scale_f
                            if u_bias:
                                if bq_bcast:
                                    bq = 0
                                else:
                                    bq = qc
                                if bk_bcast:
                                    bk = 0
                                else:
                                    bk = kc
                                s = s + T.Cast(accum, Bias[bb, bh, bq, bk])
                            if use_cap:
                                x_c = s * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_c = (1.0 - z_c) / (1.0 + z_c)
                                s = cap * T.if_then_else(x_c >= 0.0, t_c, -t_c)
                            valid = (qi < NQ) & (kj < NK)
                            if u_seg:
                                if hq_seg:
                                    qs = QSeg[qsb, qc]
                                else:
                                    qs = 1
                                if hkv_seg:
                                    ks = KVSeg[ksb, kc]
                                else:
                                    ks = 1
                                valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                            if causal or use_window:
                                if hq_pos:
                                    qp = T.Cast("int64", QPos[qpb, qc])
                                else:
                                    qp = T.Cast("int64", qi)
                                if hkv_pos:
                                    kp = T.Cast("int64", KVPos[kpb, kc])
                                else:
                                    kp = T.Cast("int64", kj)
                                if causal:
                                    valid = valid & (kp <= qp)
                                if has_wl:
                                    valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                if has_wr:
                                    valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                            if u_mask:
                                if mq_bcast:
                                    mq = 0
                                else:
                                    mq = qc
                                if mk_bcast:
                                    mk = 0
                                else:
                                    mk = kc
                                valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                            S_local[i, j] = T.if_then_else(valid, s * LOG2E, -T.infinity(accum))

                    T.reduce_max(S_local, row_max, dim=1, clear=True)
                    for i in T.Parallel(BM):
                        m_old = m_local[i]
                        m_new = T.max(m_old, row_max[i])
                        m_local[i] = m_new
                        shift_val = T.if_then_else(m_new <= -1.0e30, 0.0, m_new)
                        shift[i] = shift_val
                        alpha[i] = T.exp2(m_old - shift_val)

                    for i, j in T.Parallel(BM, BN):
                        p_val = T.exp2(S_local[i, j] - shift[i])
                        S_local[i, j] = p_val
                        P_shared[i, j] = T.Cast(ts, p_val)

                T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                for i in T.Parallel(BM):
                    l_local[i] = l_local[i] * alpha[i] + row_sum[i]

                for i, d in T.Parallel(BM, DV_PAD):
                    O_local[i, d] = O_local[i, d] * alpha[i]

                if use_full_row:
                    T.gemm(P_shared, V_shared, O_local, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(P_shared, V_shared, O_local)

            if u_sink:
                sink_v = SoftmaxAux[by]
                sink_log2 = sink_v * LOG2E
                sink_live = sink_v > -1.0e30
                for i in T.Parallel(BM):
                    has_any = m_local[i] > -1.0e30
                    sink_act = has_any & sink_live
                    m_old = m_local[i]
                    m_new = T.if_then_else(sink_act, T.max(m_old, sink_log2), m_old)
                    s_alpha = T.if_then_else(sink_act, T.exp2(m_old - m_new), 1.0)
                    s_mass = T.if_then_else(sink_act, T.exp2(sink_log2 - m_new), 0.0)
                    l_new = l_local[i] * s_alpha + s_mass
                    m_local[i] = m_new
                    l_local[i] = l_new
                    alpha[i] = T.if_then_else(has_any, s_alpha / T.max(l_new, 1e-30), 0.0)
                    qi = q_base + i
                    if qi < NQ:
                        L[bz, by, qi] = T.if_then_else(
                            has_any,
                            m_new + T.log2(T.max(l_new, 1e-30)),
                            -T.infinity(accum),
                        )
            else:
                for i in T.Parallel(BM):
                    has_any = m_local[i] > -1.0e30
                    alpha[i] = T.if_then_else(has_any, 1.0 / T.max(l_local[i], 1e-30), 0.0)
                    qi = q_base + i
                    if qi < NQ:
                        L[bz, by, qi] = T.if_then_else(
                            has_any,
                            m_local[i] + T.log2(T.max(l_local[i], 1e-30)),
                            -T.infinity(accum),
                        )

            for i, d in T.Parallel(BM, DV_PAD):
                qi = q_base + i
                if (qi < NQ) & (d < DV):
                    O[bz, by, qi, d] = T.Cast(ts, O_local[i, d] * alpha[i])

    return bs_fwd_sparse


def make_bs_bwd_dq_sparse_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    dtype,
    threads: int = 128,
):
    """Build general CSR block-sparse native BHTD ``dQ`` backward ``@T.prim_func``.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, dO, L, Delta, QSeg, KVSeg, QPos, KVPos, AttentionMask, Bias,
           ActiveKEntries, ActiveKCounts, dQ)``
    """
    ts = _dtype_str(dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    DQK_PAD = _pad16(DQK)
    DV_PAD = _pad16(DV)
    dqk_aligned = DQK == DQK_PAD
    dv_aligned = DV == DV_PAD
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)
    u_mask = bool(use_mask)
    u_bias = bool(use_bias)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    MB, MH, MQ, MK = (int(x) for x in mask_shape)
    BB, BH, BQ, BK = (int(x) for x in bias_shape)

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1
    mb_bcast = MB == 1
    mh_bcast = MH == 1
    mq_bcast = MQ == 1
    mk_bcast = MK == 1
    bb_bcast = BB == 1
    bh_bcast = BH == 1
    bq_bcast = BQ == 1
    bk_bcast = BK == 1

    use_tcopy_q = dqk_aligned and _can_tma_copy_2d(BM, DQK_PAD, ts)
    use_tcopy_do = dv_aligned and _can_tma_copy_2d(BM, DV_PAD, ts)
    use_tcopy_k = dqk_aligned and _can_tma_copy_2d(BN, DQK_PAD, ts)
    use_tcopy_v = dv_aligned and _can_tma_copy_2d(BN, DV_PAD, ts)
    swz_q = use_tcopy_q and _can_swizzle_2d(BM, DQK_PAD, ts)
    swz_do = use_tcopy_do and _can_swizzle_2d(BM, DV_PAD, ts)
    swz_k = use_tcopy_k and _can_swizzle_2d(BN, DQK_PAD, ts)
    swz_v = use_tcopy_v and _can_swizzle_2d(BN, DV_PAD, ts)
    use_full_row = _can_use_full_row_policy(BM, BN, min(DQK_PAD, DV_PAD), THR)
    if swz_q or swz_do or swz_k or swz_v:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def bs_bwd_dq_sparse(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        ActiveKEntries: T.Tensor((B, NB_Q, NB_K), "int32"),
        ActiveKCounts: T.Tensor((B, NB_Q), "int32"),
        dQ: T.Tensor((B, H, NQ, DQK), ts),
    ):
        with T.Kernel(H, NB_Q, B, threads=THR) as (by, mx, bz):
            kv_head = by // G
            q_base = mx * BM

            Q_shared = T.alloc_shared((BM, DQK_PAD), ts)
            dO_shared = T.alloc_shared((BM, DV_PAD), ts)
            K_shared = T.alloc_shared((BN, DQK_PAD), ts)
            V_shared = T.alloc_shared((BN, DV_PAD), ts)
            dS_shared = T.alloc_shared((BM, BN), ts)

            L_tile = T.alloc_fragment((BM,), accum)
            D_tile = T.alloc_fragment((BM,), accum)
            S_local = T.alloc_fragment((BM, BN), accum)
            dP_local = T.alloc_fragment((BM, BN), accum)
            dQ_local = T.alloc_fragment((BM, DQK_PAD), accum)

            if swz_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if swz_do:
                T.annotate_layout({dO_shared: make_swizzled_layout(dO_shared)})
            if swz_k:
                T.annotate_layout({K_shared: make_swizzled_layout(K_shared)})
            if swz_v:
                T.annotate_layout({V_shared: make_swizzled_layout(V_shared)})

            if use_tcopy_q:
                T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
            else:
                T.clear(Q_shared)
                for i, d in T.Parallel(BM, DQK_PAD):
                    qi = q_base + i
                    if (qi < NQ) & (d < DQK):
                        Q_shared[i, d] = Q[bz, by, qi, d]

            if use_tcopy_do:
                T.copy(dO[bz, by, q_base : q_base + BM, :], dO_shared)
            else:
                T.clear(dO_shared)
                for i, d in T.Parallel(BM, DV_PAD):
                    qi = q_base + i
                    if (qi < NQ) & (d < DV):
                        dO_shared[i, d] = dO[bz, by, qi, d]

            T.fill(dQ_local, 0)
            for i in T.Parallel(BM):
                qi = q_base + i
                qi_c = T.min(qi, NQ - 1)
                l_raw = L[bz, by, qi_c]
                L_tile[i] = T.if_then_else((qi < NQ) & (l_raw > -1.0e30), l_raw, 0.0)
                D_tile[i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz
            if mb_bcast:
                mb = 0
            else:
                mb = bz
            if mh_bcast:
                mh = 0
            else:
                mh = by
            if bb_bcast:
                bb = 0
            else:
                bb = bz
            if bh_bcast:
                bh = 0
            else:
                bh = by

            n_active = ActiveKCounts[bz, mx]

            for step in T.serial(n_active):
                entry = ActiveKEntries[bz, mx, step]
                kb = entry >> 1
                is_full_flag = entry & 1
                k_base = kb * BN

                if use_tcopy_k:
                    T.copy(K[bz, kv_head, k_base : k_base + BN, :], K_shared)
                else:
                    T.clear(K_shared)
                    for j, d in T.Parallel(BN, DQK_PAD):
                        kj = k_base + j
                        if (kj < NK) & (d < DQK):
                            K_shared[j, d] = K[bz, kv_head, kj, d]

                if use_tcopy_v:
                    T.copy(V[bz, kv_head, k_base : k_base + BN, :], V_shared)
                else:
                    T.clear(V_shared)
                    for j, d in T.Parallel(BN, DV_PAD):
                        kj = k_base + j
                        if (kj < NK) & (d < DV):
                            V_shared[j, d] = V[bz, kv_head, kj, d]

                if use_full_row:
                    T.gemm(
                        Q_shared,
                        K_shared,
                        S_local,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.gemm(
                        dO_shared,
                        V_shared,
                        dP_local,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                else:
                    T.gemm(Q_shared, K_shared, S_local, transpose_B=True, clear_accum=True)
                    T.gemm(dO_shared, V_shared, dP_local, transpose_B=True, clear_accum=True)

                if is_full_flag != 0:
                    for i, j in T.Parallel(BM, BN):
                        if u_bias or use_cap:
                            qi = q_base + i
                            kj = k_base + j
                            s_raw = S_local[i, j] * scale_f
                            if u_bias:
                                if bq_bcast:
                                    bq = 0
                                else:
                                    bq = T.min(qi, NQ - 1)
                                if bk_bcast:
                                    bk = 0
                                else:
                                    bk = T.min(kj, NK - 1)
                                s_raw = s_raw + T.Cast(accum, Bias[bb, bh, bq, bk])
                            if use_cap:
                                x_c = s_raw * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                            else:
                                s_l2 = s_raw * LOG2E
                                cap_g = 1.0
                            p_val = T.exp2(s_l2 - L_tile[i])
                            dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]) * cap_g)
                        else:
                            dS_shared[i, j] = T.Cast(
                                ts,
                                T.exp2(S_local[i, j] * scale_log2e - L_tile[i]) * (dP_local[i, j] - D_tile[i]),
                            )
                else:
                    for i, j in T.Parallel(BM, BN):
                        qi = q_base + i
                        kj = k_base + j
                        qc = T.min(qi, NQ - 1)
                        kc = T.min(kj, NK - 1)
                        valid = (qi < NQ) & (kj < NK)
                        if u_seg:
                            if hq_seg:
                                qs = QSeg[qsb, qc]
                            else:
                                qs = 1
                            if hkv_seg:
                                ks = KVSeg[ksb, kc]
                            else:
                                ks = 1
                            valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                        if causal or use_window:
                            if hq_pos:
                                qp = T.Cast("int64", QPos[qpb, qc])
                            else:
                                qp = T.Cast("int64", qi)
                            if hkv_pos:
                                kp = T.Cast("int64", KVPos[kpb, kc])
                            else:
                                kp = T.Cast("int64", kj)
                            if causal:
                                valid = valid & (kp <= qp)
                            if has_wl:
                                valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                            if has_wr:
                                valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                        if u_mask:
                            if mq_bcast:
                                mq = 0
                            else:
                                mq = qc
                            if mk_bcast:
                                mk = 0
                            else:
                                mk = kc
                            valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                        if u_bias or use_cap:
                            s_raw = S_local[i, j] * scale_f
                            if u_bias:
                                if bq_bcast:
                                    bq = 0
                                else:
                                    bq = qc
                                if bk_bcast:
                                    bk = 0
                                else:
                                    bk = kc
                                s_raw = s_raw + T.Cast(accum, Bias[bb, bh, bq, bk])
                            if use_cap:
                                x_c = s_raw * inv_cap
                                ax_c = T.abs(x_c)
                                z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                t_abs = (1.0 - z_c) / (1.0 + z_c)
                                t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                s_l2 = (cap * t_c) * LOG2E
                                cap_g = 1.0 - t_c * t_c
                            else:
                                s_l2 = s_raw * LOG2E
                                cap_g = 1.0
                            p_val = T.exp2(T.if_then_else(valid, s_l2 - L_tile[i], -T.infinity(accum)))
                            dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]) * cap_g)
                        else:
                            p_val = T.exp2(
                                T.if_then_else(valid, S_local[i, j] * scale_log2e - L_tile[i], -T.infinity(accum))
                            )
                            dS_shared[i, j] = T.Cast(ts, p_val * (dP_local[i, j] - D_tile[i]))

                if use_full_row:
                    T.gemm(dS_shared, K_shared, dQ_local, policy=T.GemmWarpPolicy.FullRow)
                else:
                    T.gemm(dS_shared, K_shared, dQ_local)

            for i, d in T.Parallel(BM, DQK_PAD):
                qi = q_base + i
                if (qi < NQ) & (d < DQK):
                    dQ[bz, by, qi, d] = T.Cast(ts, dQ_local[i, d] * scale_f)

    return bs_bwd_dq_sparse


def make_bs_bwd_dkv_sparse_prim_func(
    *,
    batch: int,
    num_heads: int,
    num_kv_heads: int,
    seq_len_q: int,
    seq_len_k: int,
    head_dim_qk: int,
    head_dim_v: int,
    block_m: int,
    block_n: int,
    softmax_scale: float,
    causal: bool,
    window: tuple[int | None, int | None] | None,
    use_segments: bool,
    has_q_seg: bool,
    has_kv_seg: bool,
    q_seg_batch: int,
    kv_seg_batch: int,
    use_positions: bool,
    has_q_pos: bool,
    has_kv_pos: bool,
    q_pos_batch: int,
    kv_pos_batch: int,
    use_mask: bool,
    mask_shape: tuple[int, int, int, int],
    mask_dtype,
    use_bias: bool,
    bias_shape: tuple[int, int, int, int],
    bias_dtype,
    logits_soft_cap: float | None,
    dtype,
    threads: int = 128,
    g_splits: int = 1,
):
    """Build general CSR block-sparse zero-atomic GQA native BHTD ``dK/dV`` ``@T.prim_func``.

    Grid: ``(HK * g_splits, ceildiv(NK, BN), B)``. Loads ``K`` and ``V`` once
    per KV block across ``G_sub`` query heads, skips 100% of inactive Q blocks
    via ``ActiveQEntries``/``ActiveQCounts``, and uses transposed
    ``ST = K @ Q^T`` / ``dPT = V @ dO^T`` so zero ``transpose_A`` GEMMs occur.

    Buffer contract (``out_idx=None``):
        ``(Q, K, V, dO, L, Delta, QSeg, KVSeg, QPos, KVPos, AttentionMask, Bias,
           ActiveQEntries, ActiveQCounts, dK, dV)``
    """
    ts = _dtype_str(dtype)
    mask_ts = _scalar_dtype_str(mask_dtype)
    bias_ts = _scalar_dtype_str(bias_dtype)
    accum = "float32"
    B = int(batch)
    H = int(num_heads)
    HK = int(num_kv_heads)
    if H % HK != 0:
        raise ValueError(f"num_kv_heads ({HK}) must divide num_heads ({H}).")
    G = H // HK
    GS = int(g_splits)
    if G % GS != 0:
        raise ValueError(f"g_splits ({GS}) must divide gqa_ratio ({G}).")
    G_sub = G // GS
    H_grid = HK * GS
    NQ = int(seq_len_q)
    NK = int(seq_len_k)
    DQK = int(head_dim_qk)
    DV = int(head_dim_v)
    DQK_PAD = _pad16(DQK)
    DV_PAD = _pad16(DV)
    dqk_aligned = DQK == DQK_PAD
    dv_aligned = DV == DV_PAD
    BM = int(block_m)
    BN = int(block_n)
    THR = int(threads)
    NB_Q = (NQ + BM - 1) // BM
    NB_K = (NK + BN - 1) // BN
    LOG2E = _LOG2E
    scale_f = float(softmax_scale)
    scale_log2e = scale_f * LOG2E
    use_cap = logits_soft_cap is not None
    cap = float(logits_soft_cap) if use_cap else 1.0
    inv_cap = 1.0 / cap

    has_wl = (window is not None) and (window[0] is not None)
    has_wr = (window is not None) and (window[1] is not None)
    use_window = has_wl or has_wr
    wl_i = int(window[0]) if has_wl else (NQ + NK)
    wr_i = int(window[1]) if has_wr else (NQ + NK)

    u_seg = bool(use_segments)
    hq_seg = bool(has_q_seg)
    hkv_seg = bool(has_kv_seg)
    hq_pos = bool(has_q_pos)
    hkv_pos = bool(has_kv_pos)
    u_mask = bool(use_mask)
    u_bias = bool(use_bias)

    QSB = int(q_seg_batch) if hq_seg else 1
    QSN = NQ if hq_seg else 1
    KSB = int(kv_seg_batch) if hkv_seg else 1
    KSN = NK if hkv_seg else 1
    QPB = int(q_pos_batch) if hq_pos else 1
    QPN = NQ if hq_pos else 1
    KPB = int(kv_pos_batch) if hkv_pos else 1
    KPN = NK if hkv_pos else 1
    MB, MH, MQ, MK = (int(x) for x in mask_shape)
    BB, BH, BQ, BK = (int(x) for x in bias_shape)

    qsb_bcast = QSB == 1
    ksb_bcast = KSB == 1
    qpb_bcast = QPB == 1
    kpb_bcast = KPB == 1
    mb_bcast = MB == 1
    mh_bcast = MH == 1
    mq_bcast = MQ == 1
    mk_bcast = MK == 1
    bb_bcast = BB == 1
    bh_bcast = BH == 1
    bq_bcast = BQ == 1
    bk_bcast = BK == 1

    out_dk_shape = (B, HK, NK, DQK) if GS == 1 else (B, H_grid, NK, DQK)
    out_dv_shape = (B, HK, NK, DV) if GS == 1 else (B, H_grid, NK, DV)
    out_ts = ts if GS == 1 else accum

    use_tcopy_k = dqk_aligned and _can_tma_copy_2d(BN, DQK_PAD, ts)
    use_tcopy_v = dv_aligned and _can_tma_copy_2d(BN, DV_PAD, ts)
    use_tcopy_q = dqk_aligned and _can_tma_copy_2d(BM, DQK_PAD, ts)
    use_tcopy_do = dv_aligned and _can_tma_copy_2d(BM, DV_PAD, ts)
    swz_k = use_tcopy_k and _can_swizzle_2d(BN, DQK_PAD, ts)
    swz_v = use_tcopy_v and _can_swizzle_2d(BN, DV_PAD, ts)
    swz_q = use_tcopy_q and _can_swizzle_2d(BM, DQK_PAD, ts)
    swz_do = use_tcopy_do and _can_swizzle_2d(BM, DV_PAD, ts)
    use_full_row = _can_use_full_row_policy(BN, BM, min(DQK_PAD, DV_PAD), THR)
    if swz_k or swz_v or swz_q or swz_do:
        from tilelang.layout import make_swizzled_layout

    @T.prim_func
    def bs_bwd_dkv_sparse(
        Q: T.Tensor((B, H, NQ, DQK), ts),
        K: T.Tensor((B, HK, NK, DQK), ts),
        V: T.Tensor((B, HK, NK, DV), ts),
        dO: T.Tensor((B, H, NQ, DV), ts),
        L: T.Tensor((B, H, NQ), accum),
        Delta: T.Tensor((B, H, NQ), accum),
        QSeg: T.Tensor((QSB, QSN), "int32"),
        KVSeg: T.Tensor((KSB, KSN), "int32"),
        QPos: T.Tensor((QPB, QPN), "int32"),
        KVPos: T.Tensor((KPB, KPN), "int32"),
        AttentionMask: T.Tensor((MB, MH, MQ, MK), mask_ts),
        Bias: T.Tensor((BB, BH, BQ, BK), bias_ts),
        ActiveQEntries: T.Tensor((B, NB_K, NB_Q), "int32"),
        ActiveQCounts: T.Tensor((B, NB_K), "int32"),
        dK: T.Tensor(out_dk_shape, out_ts),
        dV: T.Tensor(out_dv_shape, out_ts),
    ):
        with T.Kernel(H_grid, NB_K, B, threads=THR) as (h_idx, kx, bz):
            if GS == 1:
                hk = h_idx
                g_base = hk * G
            else:
                hk = h_idx // GS
                gs = h_idx - hk * GS
                g_base = hk * G + gs * G_sub
            k_base = kx * BN

            # 2D SMEM tiles first; exact 1024B 1D LD_shared last (BM <= 128 guaranteed)
            K_shared = T.alloc_shared((BN, DQK_PAD), ts)
            V_shared = T.alloc_shared((BN, DV_PAD), ts)
            Q_shared = T.alloc_shared((BM, DQK_PAD), ts)
            dO_shared = T.alloc_shared((BM, DV_PAD), ts)
            PT_shared = T.alloc_shared((BN, BM), ts)
            dST_shared = T.alloc_shared((BN, BM), ts)
            LD_shared = T.alloc_shared((256,), accum)

            ST_local = T.alloc_fragment((BN, BM), accum)
            dPT_local = T.alloc_fragment((BN, BM), accum)
            dK_local = T.alloc_fragment((BN, DQK_PAD), accum)
            dV_local = T.alloc_fragment((BN, DV_PAD), accum)

            if swz_k:
                T.annotate_layout({K_shared: make_swizzled_layout(K_shared)})
            if swz_v:
                T.annotate_layout({V_shared: make_swizzled_layout(V_shared)})
            if swz_q:
                T.annotate_layout({Q_shared: make_swizzled_layout(Q_shared)})
            if swz_do:
                T.annotate_layout({dO_shared: make_swizzled_layout(dO_shared)})

            if use_tcopy_k:
                T.copy(K[bz, hk, k_base : k_base + BN, :], K_shared)
            else:
                T.clear(K_shared)
                for j, d in T.Parallel(BN, DQK_PAD):
                    kj = k_base + j
                    if (kj < NK) & (d < DQK):
                        K_shared[j, d] = K[bz, hk, kj, d]

            if use_tcopy_v:
                T.copy(V[bz, hk, k_base : k_base + BN, :], V_shared)
            else:
                T.clear(V_shared)
                for j, d in T.Parallel(BN, DV_PAD):
                    kj = k_base + j
                    if (kj < NK) & (d < DV):
                        V_shared[j, d] = V[bz, hk, kj, d]

            T.fill(dK_local, 0)
            T.fill(dV_local, 0)

            if qsb_bcast:
                qsb = 0
            else:
                qsb = bz
            if ksb_bcast:
                ksb = 0
            else:
                ksb = bz
            if qpb_bcast:
                qpb = 0
            else:
                qpb = bz
            if kpb_bcast:
                kpb = 0
            else:
                kpb = bz
            if mb_bcast:
                mb = 0
            else:
                mb = bz
            if bb_bcast:
                bb = 0
            else:
                bb = bz

            n_active = ActiveQCounts[bz, kx]

            for g in T.serial(G_sub):
                by = g_base + g
                if mh_bcast:
                    mh = 0
                else:
                    mh = by
                if bh_bcast:
                    bh = 0
                else:
                    bh = by

                for step in T.serial(n_active):
                    entry = ActiveQEntries[bz, kx, step]
                    qb = entry >> 1
                    is_full_flag = entry & 1
                    q_base = qb * BM

                    if use_tcopy_q:
                        T.copy(Q[bz, by, q_base : q_base + BM, :], Q_shared)
                    else:
                        T.clear(Q_shared)
                        for i, d in T.Parallel(BM, DQK_PAD):
                            qi = q_base + i
                            if (qi < NQ) & (d < DQK):
                                Q_shared[i, d] = Q[bz, by, qi, d]

                    if use_tcopy_do:
                        T.copy(dO[bz, by, q_base : q_base + BM, :], dO_shared)
                    else:
                        T.clear(dO_shared)
                        for i, d in T.Parallel(BM, DV_PAD):
                            qi = q_base + i
                            if (qi < NQ) & (d < DV):
                                dO_shared[i, d] = dO[bz, by, qi, d]

                    for i in T.Parallel(BM):
                        qi = q_base + i
                        qi_c = T.min(qi, NQ - 1)
                        LD_shared[i] = T.if_then_else(qi < NQ, L[bz, by, qi_c], 0.0)
                        LD_shared[128 + i] = T.if_then_else(qi < NQ, Delta[bz, by, qi_c], 0.0)
                    T.sync_threads()

                    if use_full_row:
                        T.gemm(
                            K_shared,
                            Q_shared,
                            ST_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.gemm(
                            V_shared,
                            dO_shared,
                            dPT_local,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                    else:
                        T.gemm(K_shared, Q_shared, ST_local, transpose_B=True, clear_accum=True)
                        T.gemm(V_shared, dO_shared, dPT_local, transpose_B=True, clear_accum=True)

                    if is_full_flag != 0:
                        for j, i in T.Parallel(BN, BM):
                            if u_bias or use_cap:
                                qi = q_base + i
                                kj = k_base + j
                                s_raw = ST_local[j, i] * scale_f
                                if u_bias:
                                    if bq_bcast:
                                        bq = 0
                                    else:
                                        bq = T.min(qi, NQ - 1)
                                    if bk_bcast:
                                        bk = 0
                                    else:
                                        bk = T.min(kj, NK - 1)
                                    s_raw = s_raw + T.Cast(accum, Bias[bb, bh, bq, bk])
                                if use_cap:
                                    x_c = s_raw * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                else:
                                    s_l2 = s_raw * LOG2E
                                    cap_g = 1.0
                                p_val = T.exp2(s_l2 - LD_shared[i])
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]) * cap_g)
                            else:
                                p_val = T.exp2(ST_local[j, i] * scale_log2e - LD_shared[i])
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))
                    else:
                        for j, i in T.Parallel(BN, BM):
                            qi = q_base + i
                            kj = k_base + j
                            qc = T.min(qi, NQ - 1)
                            kc = T.min(kj, NK - 1)
                            valid = (qi < NQ) & (kj < NK)
                            if u_seg:
                                if hq_seg:
                                    qs = QSeg[qsb, qc]
                                else:
                                    qs = 1
                                if hkv_seg:
                                    ks = KVSeg[ksb, kc]
                                else:
                                    ks = 1
                                valid = valid & (qs >= 0) & (ks >= 0) & (qs == ks)
                            if causal or use_window:
                                if hq_pos:
                                    qp = T.Cast("int64", QPos[qpb, qc])
                                else:
                                    qp = T.Cast("int64", qi)
                                if hkv_pos:
                                    kp = T.Cast("int64", KVPos[kpb, kc])
                                else:
                                    kp = T.Cast("int64", kj)
                                if causal:
                                    valid = valid & (kp <= qp)
                                if has_wl:
                                    valid = valid & (kp >= qp - T.Cast("int64", wl_i))
                                if has_wr:
                                    valid = valid & (kp <= qp + T.Cast("int64", wr_i))
                            if u_mask:
                                if mq_bcast:
                                    mq = 0
                                else:
                                    mq = qc
                                if mk_bcast:
                                    mk = 0
                                else:
                                    mk = kc
                                valid = valid & (T.Cast("int32", AttentionMask[mb, mh, mq, mk]) != 0)
                            if u_bias or use_cap:
                                s_raw = ST_local[j, i] * scale_f
                                if u_bias:
                                    if bq_bcast:
                                        bq = 0
                                    else:
                                        bq = qc
                                    if bk_bcast:
                                        bk = 0
                                    else:
                                        bk = kc
                                    s_raw = s_raw + T.Cast(accum, Bias[bb, bh, bq, bk])
                                if use_cap:
                                    x_c = s_raw * inv_cap
                                    ax_c = T.abs(x_c)
                                    z_c = T.exp2(-2.0 * LOG2E * ax_c)
                                    t_abs = (1.0 - z_c) / (1.0 + z_c)
                                    t_c = T.if_then_else(x_c >= 0.0, t_abs, -t_abs)
                                    s_l2 = (cap * t_c) * LOG2E
                                    cap_g = 1.0 - t_c * t_c
                                else:
                                    s_l2 = s_raw * LOG2E
                                    cap_g = 1.0
                                p_val = T.exp2(T.if_then_else(valid, s_l2 - LD_shared[i], -T.infinity(accum)))
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]) * cap_g)
                            else:
                                p_val = T.exp2(
                                    T.if_then_else(
                                        valid,
                                        ST_local[j, i] * scale_log2e - LD_shared[i],
                                        -T.infinity(accum),
                                    )
                                )
                                PT_shared[j, i] = T.Cast(ts, p_val)
                                dST_shared[j, i] = T.Cast(ts, p_val * (dPT_local[j, i] - LD_shared[128 + i]))

                    if use_full_row:
                        T.gemm(PT_shared, dO_shared, dV_local, policy=T.GemmWarpPolicy.FullRow)
                        T.gemm(dST_shared, Q_shared, dK_local, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.gemm(PT_shared, dO_shared, dV_local)
                        T.gemm(dST_shared, Q_shared, dK_local)

            for j, d in T.Parallel(BN, DQK_PAD):
                ki = k_base + j
                if (ki < NK) & (d < DQK):
                    if GS == 1:
                        dK[bz, hk, ki, d] = T.Cast(ts, dK_local[j, d] * scale_f)
                    else:
                        dK[bz, h_idx, ki, d] = dK_local[j, d] * scale_f
            for j, d in T.Parallel(BN, DV_PAD):
                ki = k_base + j
                if (ki < NK) & (d < DV):
                    if GS == 1:
                        dV[bz, hk, ki, d] = T.Cast(ts, dV_local[j, d])
                    else:
                        dV[bz, h_idx, ki, d] = dV_local[j, d]

    return bs_bwd_dkv_sparse
