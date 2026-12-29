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

"""Blackwell SM100/Hopper TileLang ``@T.prim_func`` factories for QSA block top-k selection.

Provides two native GPU kernels eliminating both the 512-iteration ``lax.scan``
and ``9,216x cub::DeviceSegmentedRadixSort`` in ``BlockTopKIndexer.select_block_sparse``
with ZERO ``O(Q * P)`` HBM scratch buffers (even at ``S = 131072``):

1. :func:`make_qsa_block_topk_select_fwd_prim_func`:
   Single-launch streaming fused Tensor-Core ReLU-sum block scorer + SMEM 4-bit
   radix-select merge. Each CTA owns ``BQ`` consecutive queries (packing
   ``BQ * H_idx`` rows into full Tensor-Core MMAs and reusing ``BlockKeys``
   ``BQ`` times), uses exact native BF16/FP16 MMAs or 2-slice Ozaki BF16
   residual splitting for FP32 inputs, skips strictly future causal chunks
   with zero GEMMs, maintains exact ascending top-``K`` candidates in SMEM via
   chunked 4-bit radix-select with lowest-block-id tie-breaking, and emits both
   ``OutIds [B, Q, K]`` (int32) and exact ``OutScores [B, Q, K]`` (float32).
2. :func:`make_qsa_block_topk_select_bwd_prim_func`:
   Exact IEEE-754 FP32 sparse backward visiting ONLY the ``K`` selected blocks
   per query (32x less work than forward at ``P = 8192, K = 512``), computing
   race-free ``dQ`` and coalesced ``T.atomic_add`` for ``dBlockKeys``.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
"""

import math

import jax.numpy as jnp

try:
    import tilelang
    import tilelang.language as T
except ModuleNotFoundError:
    tilelang = None
    T = None

TOPK_GRP_P = 16
TOPK_GRP_SHIFT = 4
TOPK_GRP_MASK = TOPK_GRP_P - 1
TOPK_MAX_GROUPS = 4096


def _align_head_dim(dim: int) -> int:
    """Align head dim for Tensor-Core MMA warp divisibility (16, 32, or multiple of 64)."""
    d = int(dim)
    if d <= 16:
        return 16
    if d <= 32:
        return 32
    return _align_to(d, 64)


def topk_bwd_inv_layout(q_len: int, num_blocks: int, k_pick: int) -> tuple[int, int, int, int]:
    """Return ``(groups, num_chunks, q_chunk, max_entries)`` for 16-block-grouped top-k backward."""
    ql = int(q_len)
    p = int(num_blocks)
    k = int(k_pick)
    groups = (p + TOPK_GRP_P - 1) // TOPK_GRP_P
    max_chunks = 2048 if groups <= 1024 else 1024
    target_chunks = min(max_chunks, max(1, (ql + 15) // 16))
    q_chunk = max(1, (ql + target_chunks - 1) // target_chunks)
    num_chunks = max(1, (ql + q_chunk - 1) // q_chunk)
    max_entries = max(1, ql * k)
    return groups, num_chunks, q_chunk, max_entries


def _dtype_str(dtype) -> str:
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang qsa_block_topk_select: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    return 4 if ts == "float32" else 2


def _align_to(x: int, multiple: int) -> int:
    return max(int(multiple), ((int(x) + int(multiple) - 1) // int(multiple)) * int(multiple))


def _can_swizzle_2d(rows: int, cols: int, ts: str) -> bool:
    eb = _elem_bytes(ts)
    row_bytes = int(cols) * eb
    total_bytes = int(rows) * row_bytes
    return (
        int(rows) >= 16
        and int(cols) >= 16
        and (int(cols) % 16 == 0)
        and (row_bytes == 64 or (row_bytes >= 128 and row_bytes % 128 == 0))
        and total_bytes >= 1024
        and (total_bytes % 1024 == 0)
    )


def make_qsa_block_topk_select_fwd_prim_func(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    has_segments: bool,
    q_dtype,
    k_dtype,
    block_q: int = 8,
    p_chunk: int = 512,
    block_p: int = 64,
    k_extra: int = 512,
    threads: int = 256,
):
    """Build single-launch streaming fused Tensor-Core scorer + deferred threshold-pruned radix top-k ``@T.prim_func``.

    Grid: ``(ceildiv(Q, BQ), B)``, ``threads = 256`` (``BT = 256``).

    Maintains a per-query candidate buffer ``BestKey_sh[BQ, K_BUF]`` (capacity
    ``K_PAD + k_extra``) and exact minimum threshold ``BestThresh_sh[qi]`` once
    ``>= K`` blocks have been collected. Because chunks stream in strictly
    ascending block-ID order, any candidate with ``key <= BestThresh_sh[qi]``
    cannot beat existing top-``K`` entries under lowest-block-ID tie-breaking
    and is pruned before merging. Surviving candidates are appended into
    ``BestKey_sh`` and radix-flushed only when the buffer fills (cutting radix
    merges by ~3.5x-5x at ``P=8192, K=512``) with early-exit narrowing passes
    once an exact threshold is reached.

    Buffer contract (``out_idx=None``):
        Inputs: ``(QRoped, BlockKeys, Complete, BlockEnd, QIdx, QValid, BlockSeg, QSeg)``
        Outputs: ``(OutIds, OutScores)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"

    B = int(batch)
    QL = int(q_len)
    H = int(num_heads)
    D = int(head_dim)
    P = int(num_blocks)
    K = int(k_pick)
    BQ = int(block_q)
    P_CHUNK = int(p_chunk)
    BP = int(block_p)
    BT = int(threads)
    assert BT == 256, f"Expected threads==256 for 32x8 radix scan, got {BT}"
    assert BP == 64, f"Expected BP==64, got {BP}"
    assert (P_CHUNK % BP) == 0 and P_CHUNK >= BP, f"p_chunk ({P_CHUNK}) must be a positive multiple of {BP}"

    HAS_SEG = bool(has_segments)
    BSEG_B = B if HAS_SEG else 1
    BSEG_P = P if HAS_SEG else 1
    QSEG_B = B if HAS_SEG else 1
    QSEG_Q = QL if HAS_SEG else 1

    # Pad BM_Q to a multiple of 32 (>= 32) so (BM_Q // 16) is even and (BM_Q // 16) * (BP // 16)
    # is always divisible by BT // 32 == 8 warps for Tensor-Core MMA.
    BM_Q = max(32, _align_to(BQ * H, 32))
    K_PAD = max(32, _align_to(K, 32))
    K_EXTRA = max(0, int(k_extra))
    K_BUF = _align_to(K_PAD + K_EXTRA, 32)
    MERGE_CAP = max(256, _align_to(K_BUF + P_CHUNK, 256))
    SUB_PER_CHUNK = P_CHUNK // BP
    NUM_CHUNKS = (P + P_CHUNK - 1) // P_CHUNK
    NUM_QT = (QL + BQ - 1) // BQ

    # Split D <= 256 into 1 slice (D <= 128) or 2 uniform 128-wide slices (128 < D <= 256).
    n_d_slices = 1 if D <= 128 else 2
    D_TILE = _align_to(D, 16) if n_d_slices == 1 else 128
    d_aligned = (D == D_TILE) if n_d_slices == 1 else (D == 256)

    exact_native = (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or d_aligned)
    comp_ts = q_ts if exact_native else "bfloat16"
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else 2
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else 2
    use_vec_bf16 = exact_native and (comp_ts == "bfloat16") and d_aligned

    swz_q = _can_swizzle_2d(BM_Q, D_TILE, comp_ts)
    swz_k = _can_swizzle_2d(BP, D_TILE, comp_ts)

    scale_f = float(sm_scale)
    q_load_iters = (BM_Q * D_TILE + BT - 1) // BT
    k_load_iters = (BP * D_TILE + BT - 1) // BT
    p_chunk_iters = (P_CHUNK + BT - 1) // BT
    bq_bp_iters = (BQ * BP + BT - 1) // BT

    # D-slice 1 static dispatch flags (keeps expanded TileLang AST nesting <= 14).
    D1_VEC_BF16 = (n_d_slices >= 2) and use_vec_bf16
    D1_EXACT_NATIVE = (n_d_slices >= 2) and (not use_vec_bf16) and exact_native
    D1_OZAKI = (n_d_slices >= 2) and (not use_vec_bf16) and (not exact_native)

    @T.prim_func
    def qsa_block_topk_select_fwd(
        QRoped: T.Tensor((B, QL, H, D), q_ts),
        BlockKeys: T.Tensor((B, P, D), k_ts),
        Complete: T.Tensor((B, P), "int32"),
        BlockEnd: T.Tensor((B, P), "int32"),
        QIdx: T.Tensor((B, QL), "int32"),
        QValid: T.Tensor((B, QL), "int32"),
        BlockSeg: T.Tensor((BSEG_B, BSEG_P), "int32"),
        QSeg: T.Tensor((QSEG_B, QSEG_Q), "int32"),
        OutIds: T.Tensor((B, QL, K), "int32"),
        OutScores: T.Tensor((B, QL, K), accum),
    ):
        with T.Kernel(NUM_QT, B, threads=BT) as (qt, bz):
            tid = T.get_thread_binding(0)
            q_base = qt * BQ

            if not HAS_SEG:
                _seg_ref = T.alloc_fragment((1,), "int32")
                _seg_ref[0] = BlockSeg[0, 0]
                _seg_ref[0] = QSeg[0, 0]

            # 2D SMEM tiles first (1024-byte aligned on SM100).
            Q0_a_sh = T.alloc_shared((BM_Q, D_TILE), comp_ts)
            if q_slices >= 2:
                Q1_a_sh = T.alloc_shared((BM_Q, D_TILE), comp_ts)
            if n_d_slices >= 2:
                Q0_b_sh = T.alloc_shared((BM_Q, D_TILE), comp_ts)
                if q_slices >= 2:
                    Q1_b_sh = T.alloc_shared((BM_Q, D_TILE), comp_ts)
            K0_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            if k_slices >= 2:
                K1_sh = T.alloc_shared((BP, D_TILE), comp_ts)
            S_sh = T.alloc_shared((BM_Q, BP), accum)

            if swz_q:
                T.annotate_layout({Q0_a_sh: tilelang.layout.make_swizzled_layout(Q0_a_sh)})
                if q_slices >= 2:
                    T.annotate_layout({Q1_a_sh: tilelang.layout.make_swizzled_layout(Q1_a_sh)})
                if n_d_slices >= 2:
                    T.annotate_layout({Q0_b_sh: tilelang.layout.make_swizzled_layout(Q0_b_sh)})
                    if q_slices >= 2:
                        T.annotate_layout({Q1_b_sh: tilelang.layout.make_swizzled_layout(Q1_b_sh)})
            if swz_k:
                T.annotate_layout({K0_sh: tilelang.layout.make_swizzled_layout(K0_sh)})
                if k_slices >= 2:
                    T.annotate_layout({K1_sh: tilelang.layout.make_swizzled_layout(K1_sh)})

            # Streaming deferred-flush top-K state + radix workspace.
            BestKey_sh = T.alloc_shared((BQ, K_BUF), "int32")
            BestIdx_sh = T.alloc_shared((BQ, K_BUF), "int32")
            CandKey_sh = T.alloc_shared((BQ, P_CHUNK), "int32")
            SurvKey_sh = T.alloc_shared((P_CHUNK,), "int32")
            SurvIdx_sh = T.alloc_shared((P_CHUNK,), "int32")
            MergeKey_sh = T.alloc_shared((MERGE_CAP,), "int32")
            MergeIdx_sh = T.alloc_shared((MERGE_CAP,), "int32")
            hist_sh = T.alloc_shared((16, BT), "int32")
            part_sh = T.alloc_shared((16, 16), "int32")
            valid_sh = T.alloc_shared((BT,), "int32")
            sel_sh = T.alloc_shared((BT,), "int32")
            scan_sh = T.alloc_shared((BT,), "int32")
            chunk_sum_sh = T.alloc_shared((256,), "int32")
            # meta_sh[0..15]:
            #   [0]=max_q_idx, [1]=any_q_valid, [2]=chunk_active,
            #   [3]=do_append, [4]=do_flush, [5]=done_exact, [6]=done_shift,
            #   [7]=pref, [8]=rk, [9]=init_thresh, [10]=num_narrow, [11]=emit_tiles,
            #   [12]=n_surv, [13]=final_flush
            meta_sh = T.alloc_shared((256,), "int32")
            QIdx_sh = T.alloc_shared((64,), "int32")
            QValid_sh = T.alloc_shared((64,), "int32")
            QSeg_sh = T.alloc_shared((64,), "int32")
            BestCnt_sh = T.alloc_shared((64,), "int32")
            BestThresh_sh = T.alloc_shared((64,), "int32")
            BestFull_sh = T.alloc_shared((64,), "int32")
            BlkComp_sh = T.alloc_shared((P_CHUNK,), "int32")
            BlkEnd_sh = T.alloc_shared((P_CHUNK,), "int32")
            if HAS_SEG:
                BlkSeg_sh = T.alloc_shared((P_CHUNK,), "int32")

            S_frag = T.alloc_fragment((BM_Q, BP), accum)

            max_pos = 0x7FFFFFFF
            exp_inf = 0x7F800000
            min_key = -0x7FFFFFFF
            b_id = tid // 16
            lane16 = tid - b_id * 16
            chunk_id = tid // 8

            any_q_v = T.alloc_var("int32")
            max_qi_v = T.alloc_var("int32")
            local_act_v = T.alloc_var("int32")
            any_c_v = T.alloc_var("int32")
            sub_has_v = T.alloc_var("int32")
            open_ok_v = T.alloc_var("int32")
            qf_v = T.alloc_var(accum)
            kf_v = T.alloc_var(accum)
            acc_s = T.alloc_var(accum)
            score_f = T.alloc_var(accum)
            s_v = T.alloc_var("int32")
            key_v = T.alloc_var("int32")
            idx_v = T.alloc_var("int32")
            nib_v = T.alloc_var("int32")
            done_exact_v = T.alloc_var("int32")
            done_shift_v = T.alloc_var("int32")
            pref_v = T.alloc_var("int32")
            rk_v = T.alloc_var("int32")
            found_v = T.alloc_var("int32")
            cnt_v = T.alloc_var("int32")
            ties_seen_v = T.alloc_var("int32")
            out_written_v = T.alloc_var("int32")
            gt_v = T.alloc_var("int32")
            eq_v = T.alloc_var("int32")
            sel_v = T.alloc_var("int32")
            my_off_v = T.alloc_var("int32")
            tile_total_v = T.alloc_var("int32")
            cs_v = T.alloc_var("int32")
            eq_inc_v = T.alloc_var("int32")
            surv_v = T.alloc_var("int32")
            n_surv_v = T.alloc_var("int32")
            emit_min_v = T.alloc_var("int32")
            m_red_v = T.alloc_var("int32")

            # Load per-CTA query metadata once.
            if tid < BQ:
                q_g = q_base + tid
                if q_g < QL:
                    QIdx_sh[tid] = QIdx[bz, q_g]
                    QValid_sh[tid] = T.if_then_else(QValid[bz, q_g] != 0, 1, 0)
                    if HAS_SEG:
                        QSeg_sh[tid] = QSeg[bz, q_g]
                    else:
                        QSeg_sh[tid] = 0
                else:
                    QIdx_sh[tid] = -1
                    QValid_sh[tid] = 0
                    QSeg_sh[tid] = -1
                BestCnt_sh[tid] = 0
                BestThresh_sh[tid] = min_key
                BestFull_sh[tid] = 0
            T.sync_threads()

            if tid == 0:
                any_q_v = 0
                max_qi_v = -0x7FFFFFFF
                for qi in T.serial(BQ):
                    if QValid_sh[qi] != 0:
                        any_q_v = 1
                        max_qi_v = T.max(max_qi_v, QIdx_sh[qi])
                meta_sh[0] = max_qi_v
                meta_sh[1] = any_q_v
                meta_sh[2] = 0
            T.sync_threads()

            max_q_idx = meta_sh[0]
            any_q_valid = meta_sh[1]

            # Load Q (and Ozaki slices) ONCE into SMEM and reuse across all P chunks.
            for _q in T.serial(any_q_valid):
                if use_vec_bf16:
                    for r, d in T.Parallel(BM_Q, D_TILE):
                        qi = r // H
                        h = r - qi * H
                        q_g = q_base + qi
                        ok_q = (qi < BQ) & (q_g < QL)
                        Q0_a_sh[r, d] = T.if_then_else(
                            ok_q,
                            QRoped[bz, T.min(q_g, QL - 1), T.min(h, H - 1), d],
                            T.Cast(comp_ts, 0.0),
                        )
                    if n_d_slices >= 2:
                        for r, d in T.Parallel(BM_Q, D_TILE):
                            qi = r // H
                            h = r - qi * H
                            q_g = q_base + qi
                            ok_q = (qi < BQ) & (q_g < QL)
                            Q0_b_sh[r, d] = T.if_then_else(
                                ok_q,
                                QRoped[bz, T.min(q_g, QL - 1), T.min(h, H - 1), 128 + d],
                                T.Cast(comp_ts, 0.0),
                            )
                elif exact_native:
                    for idx in T.serial(q_load_iters):
                        flat = idx * BT + tid
                        if flat < BM_Q * D_TILE:
                            r = flat // D_TILE
                            d = flat - r * D_TILE
                            qi = r // H
                            h = r - qi * H
                            q_g = q_base + qi
                            if (qi < BQ) & (q_g < QL) & (d < D):
                                Q0_a_sh[r, d] = QRoped[bz, q_g, h, d]
                            else:
                                Q0_a_sh[r, d] = T.Cast(comp_ts, 0.0)
                    if n_d_slices >= 2:
                        for idx in T.serial(q_load_iters):
                            flat = idx * BT + tid
                            if flat < BM_Q * D_TILE:
                                r = flat // D_TILE
                                d = flat - r * D_TILE
                                qi = r // H
                                h = r - qi * H
                                q_g = q_base + qi
                                gd = 128 + d
                                if (qi < BQ) & (q_g < QL) & (gd < D):
                                    Q0_b_sh[r, d] = QRoped[bz, q_g, h, gd]
                                else:
                                    Q0_b_sh[r, d] = T.Cast(comp_ts, 0.0)
                else:
                    for idx in T.serial(q_load_iters):
                        flat = idx * BT + tid
                        if flat < BM_Q * D_TILE:
                            r = flat // D_TILE
                            d = flat - r * D_TILE
                            qi = r // H
                            h = r - qi * H
                            q_g = q_base + qi
                            ok_q = (qi < BQ) & (q_g < QL) & (d < D)
                            qf_v = T.if_then_else(
                                ok_q,
                                T.Cast(accum, QRoped[bz, T.min(q_g, QL - 1), T.min(h, H - 1), T.min(d, D - 1)]),
                                0.0,
                            )
                            q0 = T.Cast(comp_ts, qf_v)
                            Q0_a_sh[r, d] = q0
                            if q_slices >= 2:
                                Q1_a_sh[r, d] = T.Cast(comp_ts, qf_v - T.Cast(accum, q0))
                    if n_d_slices >= 2:
                        for idx in T.serial(q_load_iters):
                            flat = idx * BT + tid
                            if flat < BM_Q * D_TILE:
                                r = flat // D_TILE
                                d = flat - r * D_TILE
                                qi = r // H
                                h = r - qi * H
                                q_g = q_base + qi
                                gd = 128 + d
                                ok_q = (qi < BQ) & (q_g < QL) & (gd < D)
                                qf_v = T.if_then_else(
                                    ok_q,
                                    T.Cast(accum, QRoped[bz, T.min(q_g, QL - 1), T.min(h, H - 1), T.min(gd, D - 1)]),
                                    0.0,
                                )
                                q0 = T.Cast(comp_ts, qf_v)
                                Q0_b_sh[r, d] = q0
                                if q_slices >= 2:
                                    Q1_b_sh[r, d] = T.Cast(comp_ts, qf_v - T.Cast(accum, q0))
                T.sync_threads()

            # ------------------------------------------------------------------
            # Streaming chunk loop over P in chunks of P_CHUNK blocks
            # ------------------------------------------------------------------
            for _work in T.serial(any_q_valid):
                for ch in T.serial(NUM_CHUNKS):
                    chunk_base = ch * P_CHUNK
                    chunk_len = T.min(P_CHUNK, P - chunk_base)

                    # Load chunk block metadata + coarse causal skip check.
                    local_act_v = 0
                    for idx in T.serial(p_chunk_iters):
                        j = idx * BT + tid
                        if j < P_CHUNK:
                            p_g = chunk_base + j
                            if p_g < P:
                                comp_v = T.if_then_else(Complete[bz, p_g] != 0, 1, 0)
                                bend_v = BlockEnd[bz, p_g]
                                BlkComp_sh[j] = comp_v
                                BlkEnd_sh[j] = bend_v
                                if HAS_SEG:
                                    BlkSeg_sh[j] = BlockSeg[bz, p_g]
                                if (comp_v != 0) & (bend_v <= max_q_idx):
                                    local_act_v = 1
                            else:
                                BlkComp_sh[j] = 0
                                BlkEnd_sh[j] = 0x7FFFFFFF
                                if HAS_SEG:
                                    BlkSeg_sh[j] = -1
                    valid_sh[tid] = local_act_v
                    T.sync_threads()

                    if tid == 0:
                        any_c_v = 0
                        for t_i in T.serial(BT):
                            if valid_sh[t_i] != 0:
                                any_c_v = 1
                        meta_sh[2] = any_c_v
                    T.sync_threads()

                    chunk_active = meta_sh[2]
                    for _ca in T.serial(chunk_active):
                        # Score SUB_PER_CHUNK sub-tiles of BP=64 blocks into CandKey_sh[BQ, P_CHUNK].
                        for sub in T.serial(SUB_PER_CHUNK):
                            p_sub = chunk_base + sub * BP
                            sub_has_v = T.if_then_else(p_sub < P, 1, 0)
                            for _sh in T.serial(sub_has_v):
                                # D-slice 0
                                if use_vec_bf16:
                                    for p_l, d in T.Parallel(BP, D_TILE):
                                        p_g = p_sub + p_l
                                        K0_sh[p_l, d] = T.if_then_else(
                                            p_g < P,
                                            BlockKeys[bz, T.min(p_g, P - 1), d],
                                            T.Cast(comp_ts, 0.0),
                                        )
                                elif exact_native:
                                    for idx in T.serial(k_load_iters):
                                        flat = idx * BT + tid
                                        if flat < BP * D_TILE:
                                            p_l = flat // D_TILE
                                            d = flat - p_l * D_TILE
                                            p_g = p_sub + p_l
                                            if (p_g < P) & (d < D):
                                                K0_sh[p_l, d] = BlockKeys[bz, p_g, d]
                                            else:
                                                K0_sh[p_l, d] = T.Cast(comp_ts, 0.0)
                                else:
                                    for idx in T.serial(k_load_iters):
                                        flat = idx * BT + tid
                                        if flat < BP * D_TILE:
                                            p_l = flat // D_TILE
                                            d = flat - p_l * D_TILE
                                            p_g = p_sub + p_l
                                            ok_k = (p_g < P) & (d < D)
                                            kf_v = T.if_then_else(
                                                ok_k,
                                                T.Cast(accum, BlockKeys[bz, T.min(p_g, P - 1), T.min(d, D - 1)]),
                                                0.0,
                                            )
                                            k0 = T.Cast(comp_ts, kf_v)
                                            K0_sh[p_l, d] = k0
                                            if k_slices >= 2:
                                                K1_sh[p_l, d] = T.Cast(comp_ts, kf_v - T.Cast(accum, k0))
                                T.sync_threads()

                                T.gemm(Q0_a_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)
                                if q_slices >= 2:
                                    T.gemm(Q1_a_sh, K0_sh, S_frag, transpose_B=True)
                                if k_slices >= 2:
                                    T.gemm(Q0_a_sh, K1_sh, S_frag, transpose_B=True)
                                if (q_slices >= 2) and (k_slices >= 2):
                                    T.gemm(Q1_a_sh, K1_sh, S_frag, transpose_B=True)

                                # D-slice 1 (when 128 < D <= 256)
                                if n_d_slices >= 2:
                                    T.sync_threads()
                                if D1_VEC_BF16:
                                    for p_l, d in T.Parallel(BP, D_TILE):
                                        p_g = p_sub + p_l
                                        K0_sh[p_l, d] = T.if_then_else(
                                            p_g < P,
                                            BlockKeys[bz, T.min(p_g, P - 1), 128 + d],
                                            T.Cast(comp_ts, 0.0),
                                        )
                                if D1_EXACT_NATIVE:
                                    for idx in T.serial(k_load_iters):
                                        flat = idx * BT + tid
                                        p_l = flat // D_TILE
                                        d = flat - p_l * D_TILE
                                        p_g = p_sub + p_l
                                        gd = 128 + d
                                        K0_sh[p_l, d] = T.if_then_else(
                                            (p_g < P) & (gd < D),
                                            BlockKeys[bz, T.min(p_g, P - 1), T.min(gd, D - 1)],
                                            T.Cast(comp_ts, 0.0),
                                        )
                                if D1_OZAKI:
                                    for idx in T.serial(k_load_iters):
                                        flat = idx * BT + tid
                                        p_l = flat // D_TILE
                                        d = flat - p_l * D_TILE
                                        p_g = p_sub + p_l
                                        gd = 128 + d
                                        ok_k = (p_g < P) & (gd < D)
                                        kf_v = T.if_then_else(
                                            ok_k,
                                            T.Cast(accum, BlockKeys[bz, T.min(p_g, P - 1), T.min(gd, D - 1)]),
                                            0.0,
                                        )
                                        k0 = T.Cast(comp_ts, kf_v)
                                        K0_sh[p_l, d] = k0
                                        if k_slices >= 2:
                                            K1_sh[p_l, d] = T.Cast(comp_ts, kf_v - T.Cast(accum, k0))
                                if n_d_slices >= 2:
                                    T.sync_threads()
                                    T.gemm(Q0_b_sh, K0_sh, S_frag, transpose_B=True)
                                    if q_slices >= 2:
                                        T.gemm(Q1_b_sh, K0_sh, S_frag, transpose_B=True)
                                    if k_slices >= 2:
                                        T.gemm(Q0_b_sh, K1_sh, S_frag, transpose_B=True)
                                    if (q_slices >= 2) and (k_slices >= 2):
                                        T.gemm(Q1_b_sh, K1_sh, S_frag, transpose_B=True)

                                # Apply ReLU into S_sh[BM_Q, BP]
                                for r, j in T.Parallel(BM_Q, BP):
                                    S_sh[r, j] = T.max(S_frag[r, j], 0.0)
                                T.sync_threads()

                                # Reduce across H heads, apply exact mask, convert f32 -> monotone int32 key.
                                for idx in T.serial(bq_bp_iters):
                                    flat = idx * BT + tid
                                    flat_s = T.min(flat, BQ * BP - 1)
                                    qi = flat_s // BP
                                    j = flat_s - qi * BP
                                    c_off = sub * BP + j
                                    p_g = p_sub + j
                                    open_ok_v = T.if_then_else(
                                        (flat < BQ * BP)
                                        & (p_g < P)
                                        & (QValid_sh[qi] != 0)
                                        & (BlkComp_sh[c_off] != 0)
                                        & (BlkEnd_sh[c_off] <= QIdx_sh[qi]),
                                        1,
                                        0,
                                    )
                                    if HAS_SEG:
                                        open_ok_v = T.if_then_else(
                                            (BlkSeg_sh[c_off] != QSeg_sh[qi]) | (QSeg_sh[qi] < 0),
                                            0,
                                            open_ok_v,
                                        )
                                    acc_s = 0.0
                                    for h in T.serial(H):
                                        acc_s = acc_s + S_sh[qi * H + h, j]
                                    score_f = acc_s * scale_f
                                    u = T.reinterpret(score_f, "int32")
                                    mag = u & max_pos
                                    is_v = (mag <= exp_inf) & (~((u < 0) & (mag == exp_inf)))
                                    key_v = T.if_then_else(
                                        (open_ok_v != 0) & is_v,
                                        T.if_then_else(u < 0, -mag, u),
                                        min_key,
                                    )
                                    T.sync_threads()
                                    if flat < BQ * BP:
                                        CandKey_sh[qi, c_off] = key_v
                                    T.sync_threads()

                        # Deferred exact threshold-pruned merge into (BestKey_sh[qi], BestIdx_sh[qi])
                        for qi in T.serial(BQ):
                            q_live_i = QValid_sh[qi]
                            for _ql in T.serial(q_live_i):
                                prev_cnt = BestCnt_sh[qi]
                                is_full_c = BestFull_sh[qi]
                                thresh_c = BestThresh_sh[qi]

                                # Step 1: Compact strictly surviving candidates from CandKey_sh[qi, 0..chunk_len-1].
                                n_surv_v = 0
                                for st in T.serial(p_chunk_iters):
                                    jc = st * BT + tid
                                    in_c = jc < chunk_len
                                    ck = T.if_then_else(in_c, CandKey_sh[qi, T.min(jc, P_CHUNK - 1)], min_key)
                                    surv_v = T.if_then_else(
                                        in_c & (ck != min_key) & ((is_full_c == 0) | (ck > thresh_c)),
                                        1,
                                        0,
                                    )
                                    valid_sh[tid] = surv_v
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
                                    s_slot = n_surv_v + (scan_sh[tid] + my_off_v) - 1
                                    T.sync_threads()
                                    if (surv_v != 0) & (s_slot >= 0) & (s_slot < P_CHUNK):
                                        SurvKey_sh[s_slot] = ck
                                        SurvIdx_sh[s_slot] = chunk_base + jc
                                    n_surv_v = n_surv_v + tile_total_v
                                    T.sync_threads()

                                if tid == 0:
                                    new_cnt = prev_cnt + n_surv_v
                                    # Flush only when buffer would overflow OR first time exceeding K (to lock thresh).
                                    do_fl = T.if_then_else(
                                        (n_surv_v > 0) & ((new_cnt > K_BUF) | ((is_full_c == 0) & (new_cnt > K))),
                                        1,
                                        0,
                                    )
                                    do_ap = T.if_then_else((n_surv_v > 0) & (do_fl == 0), 1, 0)
                                    init_th = T.if_then_else((do_ap != 0) & (is_full_c == 0) & (new_cnt == K), 1, 0)
                                    meta_sh[3] = do_ap
                                    meta_sh[4] = do_fl
                                    meta_sh[9] = init_th
                                    meta_sh[12] = n_surv_v
                                T.sync_threads()

                                do_append_c = meta_sh[3]
                                do_flush_c = meta_sh[4]
                                init_thresh_c = meta_sh[9]
                                n_surv_c = meta_sh[12]

                                # Fast path 1: Pure append into Best[prev_cnt..prev_cnt+n_surv-1] (0 radix merges!).
                                for _ap in T.serial(do_append_c):
                                    for mt in T.serial(T.ceildiv(n_surv_c, BT)):
                                        s_i = mt * BT + tid
                                        s_safe = T.min(s_i, P_CHUNK - 1)
                                        sk_v = SurvKey_sh[s_safe]
                                        si_v = SurvIdx_sh[s_safe]
                                        dst = prev_cnt + s_i
                                        T.sync_threads()
                                        if (s_i < n_surv_c) & (s_i < P_CHUNK) & (dst < K_BUF):
                                            BestKey_sh[qi, dst] = sk_v
                                            BestIdx_sh[qi, dst] = si_v
                                        T.sync_threads()
                                    if tid == 0:
                                        BestCnt_sh[qi] = prev_cnt + n_surv_c
                                    T.sync_threads()

                                    # Exact K items reached on initial fill -> compute BestThresh_sh immediately!
                                    for _it in T.serial(init_thresh_c):
                                        emit_min_v = max_pos
                                        for mt in T.serial(T.ceildiv(K, BT)):
                                            m = mt * BT + tid
                                            bk_m = BestKey_sh[qi, T.min(m, K_BUF - 1)]
                                            emit_min_v = T.if_then_else(m < K, T.min(emit_min_v, bk_m), emit_min_v)
                                        T.sync_threads()
                                        valid_sh[tid] = emit_min_v
                                        T.sync_threads()
                                        if tid < 32:
                                            m_red_v = max_pos
                                            for j in T.serial(8):
                                                m_red_v = T.min(m_red_v, valid_sh[tid * 8 + j])
                                            chunk_sum_sh[tid] = m_red_v
                                        T.sync_threads()
                                        if tid == 0:
                                            m_red_v = max_pos
                                            for c in T.serial(32):
                                                m_red_v = T.min(m_red_v, chunk_sum_sh[c])
                                            BestThresh_sh[qi] = m_red_v
                                            BestFull_sh[qi] = 1
                                        T.sync_threads()

                                # Fast path 2: Radix flush total_m = prev_cnt + n_surv > K -> top-K + tighten thresh.
                                for _fl in T.serial(do_flush_c):
                                    total_m = prev_cnt + n_surv_c
                                    m_tiles = T.ceildiv(total_m, BT)

                                    for b_i in T.serial(16):
                                        hist_sh[b_i, tid] = 0
                                    T.sync_threads()
                                    for mt in T.serial(m_tiles):
                                        m = mt * BT + tid
                                        in_m = (m < total_m) & (m < MERGE_CAP)
                                        m_k = T.min(m, K_BUF - 1)
                                        j_s = T.min(T.max(m - prev_cnt, 0), P_CHUNK - 1)
                                        from_best = m < prev_cnt
                                        key_v = T.if_then_else(from_best, BestKey_sh[qi, m_k], SurvKey_sh[j_s])
                                        idx_v = T.if_then_else(from_best, BestIdx_sh[qi, m_k], SurvIdx_sh[j_s])
                                        nib_v = ((key_v >> 28) + 8) & 15
                                        old_h = hist_sh[nib_v, tid]
                                        T.sync_threads()
                                        if in_m:
                                            MergeKey_sh[m] = key_v
                                            MergeIdx_sh[m] = idx_v
                                            hist_sh[nib_v, tid] = old_h + 1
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

                                    if tid == 0:
                                        done_exact_v = 0
                                        done_shift_v = 28
                                        pref_v = 0
                                        rk_v = K
                                        found_v = 0
                                        for rb in T.serial(16):
                                            b_idx = 15 - rb
                                            cnt_v = chunk_sum_sh[b_idx]
                                            take_v = (found_v == 0) & (cnt_v >= rk_v)
                                            sub_v = (found_v == 0) & (cnt_v < rk_v)
                                            exact_v = take_v & (cnt_v == rk_v)
                                            pref_v = T.if_then_else(take_v, b_idx - 8, pref_v)
                                            found_v = T.if_then_else(take_v, 1, found_v)
                                            done_exact_v = T.if_then_else(exact_v, 1, done_exact_v)
                                            done_shift_v = T.if_then_else(exact_v, 28, done_shift_v)
                                            rk_v = T.if_then_else(sub_v, rk_v - cnt_v, rk_v)
                                        meta_sh[5] = done_exact_v
                                        meta_sh[6] = done_shift_v
                                        meta_sh[7] = pref_v
                                        meta_sh[8] = rk_v
                                        meta_sh[10] = T.if_then_else(done_exact_v == 0, 7, 0)
                                    T.sync_threads()

                                    done_exact_v = meta_sh[5]
                                    done_shift_v = meta_sh[6]
                                    pref_v = meta_sh[7]
                                    rk_v = meta_sh[8]
                                    num_narrow_c = meta_sh[10]

                                    # Early-exit narrowing: 100% uniform still_narrow skips remaining passes once exact!
                                    for p_pass in T.serial(num_narrow_c):
                                        still_narrow = 1 - done_exact_v
                                        for _sn in T.serial(still_narrow):
                                            shift_i = 24 - 4 * p_pass
                                            prev_shift_i = 28 - 4 * p_pass
                                            for b_i in T.serial(16):
                                                hist_sh[b_i, tid] = 0
                                            T.sync_threads()
                                            for mt in T.serial(m_tiles):
                                                m = mt * BT + tid
                                                in_m = (m < total_m) & (m < MERGE_CAP)
                                                key_v = MergeKey_sh[T.min(m, MERGE_CAP - 1)]
                                                match_v = in_m & ((key_v >> prev_shift_i) == pref_v)
                                                nib_v = (key_v >> shift_i) & 15
                                                hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + T.if_then_else(match_v, 1, 0)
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

                                            if tid == 0:
                                                found_v = 0
                                                for rb in T.serial(16):
                                                    b_idx = 15 - rb
                                                    cnt_v = chunk_sum_sh[b_idx]
                                                    take_v = (found_v == 0) & (cnt_v >= rk_v)
                                                    sub_v = (found_v == 0) & (cnt_v < rk_v)
                                                    exact_v = take_v & (cnt_v == rk_v)
                                                    next_pref_v = T.Cast(
                                                        "int32",
                                                        (T.Cast("uint32", pref_v) << T.Cast("uint32", 4))
                                                        | T.Cast("uint32", b_idx),
                                                    )
                                                    pref_v = T.if_then_else(take_v, next_pref_v, pref_v)
                                                    found_v = T.if_then_else(take_v, 1, found_v)
                                                    done_exact_v = T.if_then_else(exact_v, 1, done_exact_v)
                                                    done_shift_v = T.if_then_else(exact_v, shift_i, done_shift_v)
                                                    rk_v = T.if_then_else(sub_v, rk_v - cnt_v, rk_v)
                                                meta_sh[5] = done_exact_v
                                                meta_sh[6] = done_shift_v
                                                meta_sh[7] = pref_v
                                                meta_sh[8] = rk_v
                                            T.sync_threads()
                                            done_exact_v = meta_sh[5]
                                            done_shift_v = meta_sh[6]
                                            pref_v = meta_sh[7]
                                            rk_v = meta_sh[8]

                                    # Emit top-K into BestKey_sh[qi, 0..K-1] + track exact minimum kept key.
                                    need_tie = 1 - done_exact_v
                                    ties_seen_v = 0
                                    out_written_v = 0
                                    emit_min_v = max_pos
                                    for mt in T.serial(m_tiles):
                                        m = mt * BT + tid
                                        in_b = (m < total_m) & (m < MERGE_CAP)
                                        key_v = T.if_then_else(in_b, MergeKey_sh[T.min(m, MERGE_CAP - 1)], min_key)
                                        gt_v = T.if_then_else(
                                            in_b
                                            & (
                                                ((done_exact_v != 0) & ((key_v >> done_shift_v) >= pref_v))
                                                | ((done_exact_v == 0) & (key_v > pref_v))
                                            ),
                                            1,
                                            0,
                                        )
                                        sel_v = gt_v
                                        for _nt in T.serial(need_tie):
                                            eq_v = T.if_then_else(in_b & (key_v == pref_v), 1, 0)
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
                                            sel_v = T.if_then_else(
                                                (eq_v != 0) & ((ties_seen_v + eq_inc_v) <= rk_v), 1, sel_v
                                            )
                                            ties_seen_v = ties_seen_v + tile_total_v
                                            T.sync_threads()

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
                                        slot = out_written_v + (scan_sh[tid] + my_off_v) - 1
                                        idx_emit = MergeIdx_sh[T.min(m, MERGE_CAP - 1)]
                                        T.sync_threads()
                                        if (sel_v != 0) & (slot >= 0) & (slot < K) & (m < MERGE_CAP):
                                            BestKey_sh[qi, slot] = key_v
                                            BestIdx_sh[qi, slot] = idx_emit
                                            emit_min_v = T.min(emit_min_v, key_v)
                                        out_written_v = out_written_v + tile_total_v
                                        T.sync_threads()

                                    valid_sh[tid] = emit_min_v
                                    T.sync_threads()
                                    if tid < 32:
                                        m_red_v = max_pos
                                        for j in T.serial(8):
                                            m_red_v = T.min(m_red_v, valid_sh[tid * 8 + j])
                                        chunk_sum_sh[tid] = m_red_v
                                    T.sync_threads()
                                    if tid == 0:
                                        m_red_v = max_pos
                                        for c in T.serial(32):
                                            m_red_v = T.min(m_red_v, chunk_sum_sh[c])
                                        BestCnt_sh[qi] = T.min(out_written_v, K)
                                        BestThresh_sh[qi] = m_red_v
                                        BestFull_sh[qi] = 1
                                    T.sync_threads()
                        T.sync_threads()

            # ------------------------------------------------------------------
            # Final deferred flush (for any query still holding K < BestCnt <= K_BUF)
            # ------------------------------------------------------------------
            for _wf in T.serial(any_q_valid):
                for qi in T.serial(BQ):
                    q_live_f = QValid_sh[qi]
                    for _qf in T.serial(q_live_f):
                        need_final_c = T.if_then_else(BestCnt_sh[qi] > K, 1, 0)
                        for _ff in T.serial(need_final_c):
                            total_m = BestCnt_sh[qi]
                            m_tiles = T.ceildiv(total_m, BT)

                            for b_i in T.serial(16):
                                hist_sh[b_i, tid] = 0
                            T.sync_threads()
                            for mt in T.serial(m_tiles):
                                m = mt * BT + tid
                                in_m = (m < total_m) & (m < K_BUF) & (m < MERGE_CAP)
                                m_k = T.min(m, K_BUF - 1)
                                key_v = BestKey_sh[qi, m_k]
                                idx_v = BestIdx_sh[qi, m_k]
                                nib_v = ((key_v >> 28) + 8) & 15
                                old_h = hist_sh[nib_v, tid]
                                T.sync_threads()
                                if in_m:
                                    MergeKey_sh[m] = key_v
                                    MergeIdx_sh[m] = idx_v
                                    hist_sh[nib_v, tid] = old_h + 1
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

                            if tid == 0:
                                done_exact_v = 0
                                done_shift_v = 28
                                pref_v = 0
                                rk_v = K
                                found_v = 0
                                for rb in T.serial(16):
                                    b_idx = 15 - rb
                                    cnt_v = chunk_sum_sh[b_idx]
                                    take_v = (found_v == 0) & (cnt_v >= rk_v)
                                    sub_v = (found_v == 0) & (cnt_v < rk_v)
                                    exact_v = take_v & (cnt_v == rk_v)
                                    pref_v = T.if_then_else(take_v, b_idx - 8, pref_v)
                                    found_v = T.if_then_else(take_v, 1, found_v)
                                    done_exact_v = T.if_then_else(exact_v, 1, done_exact_v)
                                    done_shift_v = T.if_then_else(exact_v, 28, done_shift_v)
                                    rk_v = T.if_then_else(sub_v, rk_v - cnt_v, rk_v)
                                meta_sh[5] = done_exact_v
                                meta_sh[6] = done_shift_v
                                meta_sh[7] = pref_v
                                meta_sh[8] = rk_v
                                meta_sh[10] = T.if_then_else(done_exact_v == 0, 7, 0)
                            T.sync_threads()

                            done_exact_v = meta_sh[5]
                            done_shift_v = meta_sh[6]
                            pref_v = meta_sh[7]
                            rk_v = meta_sh[8]
                            num_narrow_c = meta_sh[10]

                            for p_pass in T.serial(num_narrow_c):
                                still_narrow = 1 - done_exact_v
                                for _sn in T.serial(still_narrow):
                                    shift_i = 24 - 4 * p_pass
                                    prev_shift_i = 28 - 4 * p_pass
                                    for b_i in T.serial(16):
                                        hist_sh[b_i, tid] = 0
                                    T.sync_threads()
                                    for mt in T.serial(m_tiles):
                                        m = mt * BT + tid
                                        in_m = (m < total_m) & (m < MERGE_CAP)
                                        key_v = MergeKey_sh[T.min(m, MERGE_CAP - 1)]
                                        match_v = in_m & ((key_v >> prev_shift_i) == pref_v)
                                        nib_v = (key_v >> shift_i) & 15
                                        hist_sh[nib_v, tid] = hist_sh[nib_v, tid] + T.if_then_else(match_v, 1, 0)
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

                                    if tid == 0:
                                        found_v = 0
                                        for rb in T.serial(16):
                                            b_idx = 15 - rb
                                            cnt_v = chunk_sum_sh[b_idx]
                                            take_v = (found_v == 0) & (cnt_v >= rk_v)
                                            sub_v = (found_v == 0) & (cnt_v < rk_v)
                                            exact_v = take_v & (cnt_v == rk_v)
                                            next_pref_v = T.Cast(
                                                "int32",
                                                (T.Cast("uint32", pref_v) << T.Cast("uint32", 4))
                                                | T.Cast("uint32", b_idx),
                                            )
                                            pref_v = T.if_then_else(take_v, next_pref_v, pref_v)
                                            found_v = T.if_then_else(take_v, 1, found_v)
                                            done_exact_v = T.if_then_else(exact_v, 1, done_exact_v)
                                            done_shift_v = T.if_then_else(exact_v, shift_i, done_shift_v)
                                            rk_v = T.if_then_else(sub_v, rk_v - cnt_v, rk_v)
                                        meta_sh[5] = done_exact_v
                                        meta_sh[6] = done_shift_v
                                        meta_sh[7] = pref_v
                                        meta_sh[8] = rk_v
                                    T.sync_threads()
                                    done_exact_v = meta_sh[5]
                                    done_shift_v = meta_sh[6]
                                    pref_v = meta_sh[7]
                                    rk_v = meta_sh[8]

                            need_tie = 1 - done_exact_v
                            ties_seen_v = 0
                            out_written_v = 0
                            for mt in T.serial(m_tiles):
                                m = mt * BT + tid
                                in_b = (m < total_m) & (m < MERGE_CAP)
                                key_v = T.if_then_else(in_b, MergeKey_sh[T.min(m, MERGE_CAP - 1)], min_key)
                                gt_v = T.if_then_else(
                                    in_b
                                    & (
                                        ((done_exact_v != 0) & ((key_v >> done_shift_v) >= pref_v))
                                        | ((done_exact_v == 0) & (key_v > pref_v))
                                    ),
                                    1,
                                    0,
                                )
                                sel_v = gt_v
                                for _nt in T.serial(need_tie):
                                    eq_v = T.if_then_else(in_b & (key_v == pref_v), 1, 0)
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
                                    sel_v = T.if_then_else((eq_v != 0) & ((ties_seen_v + eq_inc_v) <= rk_v), 1, sel_v)
                                    ties_seen_v = ties_seen_v + tile_total_v
                                    T.sync_threads()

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
                                slot = out_written_v + (scan_sh[tid] + my_off_v) - 1
                                idx_emit = MergeIdx_sh[T.min(m, MERGE_CAP - 1)]
                                T.sync_threads()
                                if (sel_v != 0) & (slot >= 0) & (slot < K) & (m < MERGE_CAP):
                                    BestKey_sh[qi, slot] = key_v
                                    BestIdx_sh[qi, slot] = idx_emit
                                out_written_v = out_written_v + tile_total_v
                                T.sync_threads()

                            if tid == 0:
                                BestCnt_sh[qi] = T.min(out_written_v, K)
                            T.sync_threads()

            # ------------------------------------------------------------------
            # Epilogue: emit ascending OutIds (-1 padded) and exact OutScores
            # ------------------------------------------------------------------
            for qi in T.serial(BQ):
                q_g = q_base + qi
                if q_g < QL:
                    final_cnt = BestCnt_sh[qi]
                    for kt in T.serial(T.ceildiv(K, BT)):
                        slot = kt * BT + tid
                        if slot < K:
                            if slot < final_cnt:
                                OutIds[bz, q_g, slot] = BestIdx_sh[qi, slot]
                                key_v = BestKey_sh[qi, slot]
                                u_out = T.if_then_else(
                                    key_v < 0,
                                    T.Cast("int32", T.Cast("uint32", -key_v) | T.Cast("uint32", 0x80000000)),
                                    key_v,
                                )
                                score_f = T.reinterpret(u_out, "float32")
                                OutScores[bz, q_g, slot] = T.if_then_else(
                                    (key_v != exp_inf) & (key_v != -exp_inf), score_f, 0.0
                                )
                            else:
                                OutIds[bz, q_g, slot] = -1
                                OutScores[bz, q_g, slot] = 0.0

    return qsa_block_topk_select_fwd


def make_qsa_block_topk_select_bwd_prim_func(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    q_dtype,
    k_dtype,
    block_k: int = 32,
    threads: int = 128,
):
    """Build exact IEEE-754 FP32 sparse backward ``@T.prim_func`` over only the ``K`` selected blocks.

    Grid: ``(B * Q,)``, ``threads = 128``.

    Buffer contract (``out_idx=None``, ``input_output_aliases={4: 1}``):
        Inputs: ``(QRoped, BlockKeys, PickedIdx, dScores, dBlockKeys_in)``
        Outputs: ``(dQRoped, dBlockKeys_out)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"

    B = int(batch)
    QL = int(q_len)
    R = B * QL
    H = int(num_heads)
    D = int(head_dim)
    D_PAD = _align_to(D, 16)
    P = int(num_blocks)
    K = int(k_pick)
    BK = int(block_k)
    THR = int(threads)
    K_TILES = (K + BK - 1) // BK
    scale_f = float(sm_scale)

    @T.prim_func
    def qsa_block_topk_select_bwd(
        QRoped: T.Tensor((R, H, D), q_ts),
        BlockKeys: T.Tensor((B, P, D), k_ts),
        PickedIdx: T.Tensor((R, K), "int32"),
        dScores: T.Tensor((R, K), accum),
        dBlockKeys_in: T.Tensor((B, P, D), accum),
        dQRoped: T.Tensor((R, H, D), q_ts),
        dBlockKeys_out: T.Tensor((B, P, D), accum),
    ):
        with T.Kernel(R, threads=THR) as row:
            tid = T.get_thread_binding(0)
            b = row // QL

            _dk_ref = T.alloc_fragment((1,), accum)
            _dk_ref[0] = dBlockKeys_in[0, 0, 0]

            Q_sh = T.alloc_shared((H, D_PAD), accum)
            dQ_sh = T.alloc_shared((H, D_PAD), accum)
            K_sh = T.alloc_shared((BK, D_PAD), accum)
            W_sh = T.alloc_shared((H, BK), accum)
            Idx_sh = T.alloc_shared((256,), "int32")
            dS_in_sh = T.alloc_shared((256,), accum)
            meta_sh = T.alloc_shared((256,), "int32")

            dot_v = T.alloc_var(accum)
            acc_v = T.alloc_var(accum)
            any_v = T.alloc_var("int32")

            # Load Q[row] once into SMEM and zero dQ_sh.
            for idx in T.serial(T.ceildiv(H * D_PAD, THR)):
                flat = idx * THR + tid
                if flat < H * D_PAD:
                    h = flat // D_PAD
                    d = flat - h * D_PAD
                    if d < D:
                        Q_sh[h, d] = T.Cast(accum, QRoped[row, h, d])
                    else:
                        Q_sh[h, d] = 0.0
                    dQ_sh[h, d] = 0.0
            T.sync_threads()

            for kt in T.serial(K_TILES):
                base_k = kt * BK
                for idx in T.serial(T.ceildiv(BK, THR)):
                    j = idx * THR + tid
                    if j < BK:
                        k_slot = base_k + j
                        if k_slot < K:
                            p_id = PickedIdx[row, k_slot]
                            if (p_id >= 0) & (p_id < P):
                                Idx_sh[j] = p_id
                                dS_in_sh[j] = dScores[row, k_slot]
                            else:
                                Idx_sh[j] = -1
                                dS_in_sh[j] = 0.0
                        else:
                            Idx_sh[j] = -1
                            dS_in_sh[j] = 0.0
                T.sync_threads()

                if tid == 0:
                    any_v = 0
                    for j in T.serial(BK):
                        if (Idx_sh[j] >= 0) & (dS_in_sh[j] != 0.0):
                            any_v = 1
                    meta_sh[0] = any_v
                T.sync_threads()

                tile_active = meta_sh[0]
                for _act in T.serial(tile_active):
                    for idx in T.serial(T.ceildiv(BK * D_PAD, THR)):
                        flat = idx * THR + tid
                        if flat < BK * D_PAD:
                            j = flat // D_PAD
                            d = flat - j * D_PAD
                            p_id = Idx_sh[j]
                            if (p_id >= 0) & (d < D):
                                K_sh[j, d] = T.Cast(accum, BlockKeys[b, p_id, d])
                            else:
                                K_sh[j, d] = 0.0
                    T.sync_threads()

                    # Exact ReLU indicator and weight W_sh[h, j] = dScore[j] * scale * 1[q_h . k_j > 0]
                    for idx in T.serial(T.ceildiv(H * BK, THR)):
                        flat = idx * THR + tid
                        if flat < H * BK:
                            h = flat // BK
                            j = flat - h * BK
                            if (Idx_sh[j] >= 0) & (dS_in_sh[j] != 0.0):
                                dot_v = 0.0
                                for d in T.serial(D):
                                    dot_v = dot_v + Q_sh[h, d] * K_sh[j, d]
                                W_sh[h, j] = T.if_then_else(dot_v > 0.0, dS_in_sh[j] * scale_f, 0.0)
                            else:
                                W_sh[h, j] = 0.0
                    T.sync_threads()

                    # Accumulate race-free dQ_sh[h, d] += sum_j W_sh[h, j] * K_sh[j, d]
                    for idx in T.serial(T.ceildiv(H * D_PAD, THR)):
                        flat = idx * THR + tid
                        if flat < H * D_PAD:
                            h = flat // D_PAD
                            d = flat - h * D_PAD
                            if d < D:
                                acc_v = dQ_sh[h, d]
                                for j in T.serial(BK):
                                    acc_v = acc_v + W_sh[h, j] * K_sh[j, d]
                                dQ_sh[h, d] = acc_v

                    # Coalesced atomic_add dBlockKeys[b, p_id, d] += sum_h W_sh[h, j] * Q_sh[h, d]
                    for idx in T.serial(T.ceildiv(BK * D_PAD, THR)):
                        flat = idx * THR + tid
                        if flat < BK * D_PAD:
                            j = flat // D_PAD
                            d = flat - j * D_PAD
                            p_id = Idx_sh[j]
                            if (p_id >= 0) & (d < D):
                                acc_v = 0.0
                                for h in T.serial(H):
                                    acc_v = acc_v + W_sh[h, j] * Q_sh[h, d]
                                if acc_v != 0.0:
                                    T.atomic_add(dBlockKeys_out[b, p_id, d], acc_v)
                    T.sync_threads()

            # Write dQRoped[row, h, d]
            for idx in T.serial(T.ceildiv(H * D_PAD, THR)):
                flat = idx * THR + tid
                if flat < H * D_PAD:
                    h = flat // D_PAD
                    d = flat - h * D_PAD
                    if d < D:
                        dQRoped[row, h, d] = T.Cast(q_ts, dQ_sh[h, d])

    return qsa_block_topk_select_bwd


def make_qsa_block_topk_bwd_dq_prim_func(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
    q_dtype,
    k_dtype,
    block_k: int = 64,
    threads: int = 128,
):
    """Build zero-atomic Tensor-Core ``dQRoped`` backward ``@T.prim_func`` (BF16/FP16/FP32).

    Grid: ``(B * Q, ceildiv(H, BH))``, ``threads = 64/128`` (MMA-safe warp count).
    Uses exact native MMA for ``bfloat16``/``float16`` and exact 3-slice Ozaki BF16
    ``S = Q @ K^T`` ReLU gating + 2-slice ``dQ += W @ K`` for ``float32``/mixed inputs
    (zero ReLU sign flips, ``~2e-6`` max abs error, 3-5 CTAs/SM on B300, ZERO atomics).

    Buffer contract (``out_idx=None``):
        Inputs: ``(QRoped, BlockKeys, PickedIdx, dScores)``
        Outputs: ``(dQRoped,)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    H = int(num_heads)
    D = int(head_dim)
    D_PAD = _align_head_dim(D)
    P = int(num_blocks)
    K = int(k_pick)
    BH = 16
    H_TILES = (H + BH - 1) // BH
    BK = int(block_k)
    THR = int(threads)
    BK_SH = max(64, _align_to(BK, THR))
    K_TILES = (K + BK - 1) // BK
    scale_f = float(sm_scale)

    d_aligned = D == D_PAD
    exact_native = (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or d_aligned)
    comp_ts = q_ts if exact_native else "bfloat16"
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else (2 if q_ts == "float16" else 3)
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else (2 if k_ts == "float16" else 3)
    w_slices = 1 if (exact_native and q_ts == "bfloat16") else 2

    use_int64_q = (R * H * D) >= (1 << 30)
    use_int64_k = (B * P * D) >= (1 << 30)

    swz_q = d_aligned and _can_swizzle_2d(BH, D_PAD, comp_ts)
    swz_k = d_aligned and _can_swizzle_2d(BK, D_PAD, comp_ts)
    swz_w = _can_swizzle_2d(BH, BK, comp_ts)
    if swz_q or swz_k or swz_w:
        from tilelang.layout import make_swizzled_layout

    q_flat_iters = (BH * D_PAD + THR - 1) // THR
    k_flat_iters = (BK * D_PAD + THR - 1) // THR
    bk_iters = (BK + THR - 1) // THR

    @T.prim_func
    def qsa_block_topk_bwd_dq(
        QRoped: T.Tensor((R, H, D), q_ts),
        BlockKeys: T.Tensor((B, P, D), k_ts),
        PickedIdx: T.Tensor((R, K), "int32"),
        dScores: T.Tensor((R, K), accum),
        dQRoped: T.Tensor((R, H, D), q_ts),
    ):
        with T.Kernel(R, H_TILES, threads=THR) as (row, ht):
            tid = T.get_thread_binding(0)
            b = row // QL
            h_base = ht * BH

            # 2D SMEM tiles first (1024B-aligned on SM100).
            Q0_sh = T.alloc_shared((BH, D_PAD), comp_ts)
            if q_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D_PAD), comp_ts)
            if q_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D_PAD), comp_ts)
            K0_sh = T.alloc_shared((BK, D_PAD), comp_ts)
            if k_slices >= 2:
                K1_sh = T.alloc_shared((BK, D_PAD), comp_ts)
            if k_slices >= 3:
                K2_sh = T.alloc_shared((BK, D_PAD), comp_ts)
            W0_sh = T.alloc_shared((BH, BK), comp_ts)
            if w_slices >= 2:
                W1_sh = T.alloc_shared((BH, BK), comp_ts)

            Idx_sh = T.alloc_shared((BK_SH,), "int32")
            dS_sh = T.alloc_shared((BK_SH,), accum)

            if swz_q:
                T.annotate_layout({Q0_sh: make_swizzled_layout(Q0_sh)})
                if q_slices >= 2:
                    T.annotate_layout({Q1_sh: make_swizzled_layout(Q1_sh)})
                if q_slices >= 3:
                    T.annotate_layout({Q2_sh: make_swizzled_layout(Q2_sh)})
            if swz_k:
                T.annotate_layout({K0_sh: make_swizzled_layout(K0_sh)})
                if k_slices >= 2:
                    T.annotate_layout({K1_sh: make_swizzled_layout(K1_sh)})
                if k_slices >= 3:
                    T.annotate_layout({K2_sh: make_swizzled_layout(K2_sh)})
            if swz_w:
                T.annotate_layout({W0_sh: make_swizzled_layout(W0_sh)})
                if w_slices >= 2:
                    T.annotate_layout({W1_sh: make_swizzled_layout(W1_sh)})

            S_frag = T.alloc_fragment((BH, BK), accum)
            dQ_acc = T.alloc_fragment((BH, D_PAD), accum)
            T.clear(dQ_acc)

            any_v = T.alloc_var("int32")

            # Load Q (and Ozaki slices) ONCE per CTA.
            if d_aligned:
                for h, d in T.Parallel(BH, D_PAD):
                    qh = h_base + h
                    qh_s = T.min(qh, H - 1)
                    if exact_native:
                        if use_int64_q:
                            Q0_sh[h, d] = T.if_then_else(
                                qh < H, QRoped[T.Cast("int64", row), qh_s, d], T.Cast(comp_ts, 0.0)
                            )
                        else:
                            Q0_sh[h, d] = T.if_then_else(qh < H, QRoped[row, qh_s, d], T.Cast(comp_ts, 0.0))
                    else:
                        if use_int64_q:
                            qf_v = T.if_then_else(qh < H, T.Cast(accum, QRoped[T.Cast("int64", row), qh_s, d]), 0.0)
                        else:
                            qf_v = T.if_then_else(qh < H, T.Cast(accum, QRoped[row, qh_s, d]), 0.0)
                        q0 = T.Cast(comp_ts, qf_v)
                        Q0_sh[h, d] = q0
                        if q_slices >= 2:
                            r1 = qf_v - T.Cast(accum, q0)
                            q1 = T.Cast(comp_ts, r1)
                            Q1_sh[h, d] = q1
                            if q_slices >= 3:
                                Q2_sh[h, d] = T.Cast(comp_ts, r1 - T.Cast(accum, q1))
            else:
                for idx in T.serial(q_flat_iters):
                    flat = idx * THR + tid
                    h = flat // D_PAD
                    d = flat - h * D_PAD
                    qh = h_base + h
                    ok_qd = (qh < H) & (d < D)
                    qh_s = T.min(qh, H - 1)
                    d_s = T.min(d, D - 1)
                    if use_int64_q:
                        qf_v = T.if_then_else(ok_qd, T.Cast(accum, QRoped[T.Cast("int64", row), qh_s, d_s]), 0.0)
                    else:
                        qf_v = T.if_then_else(ok_qd, T.Cast(accum, QRoped[row, qh_s, d_s]), 0.0)
                    q0 = T.Cast(comp_ts, qf_v)
                    Q0_sh[h, d] = q0
                    if q_slices >= 2:
                        r1 = qf_v - T.Cast(accum, q0)
                        q1 = T.Cast(comp_ts, r1)
                        Q1_sh[h, d] = q1
                        if q_slices >= 3:
                            Q2_sh[h, d] = T.Cast(comp_ts, r1 - T.Cast(accum, q1))
            T.sync_threads()

            for kt in T.serial(K_TILES):
                base_k = kt * BK
                for idx in T.serial(bk_iters):
                    j = idx * THR + tid
                    k_slot = base_k + j
                    in_k = (j < BK) & (k_slot < K)
                    k_safe = T.min(k_slot, K - 1)
                    p_id = T.if_then_else(in_k, PickedIdx[row, k_safe], -1)
                    ds_v = T.if_then_else(in_k, dScores[row, k_safe], 0.0)
                    ok_slot = (p_id >= 0) & (p_id < P) & (ds_v != 0.0)
                    Idx_sh[j] = T.if_then_else(ok_slot, p_id, -1)
                    dS_sh[j] = T.if_then_else(ok_slot, ds_v * scale_f, 0.0)
                T.sync_threads()

                any_v = 0
                for j in T.serial(BK):
                    any_v = any_v | T.if_then_else(Idx_sh[j] >= 0, 1, 0)
                tile_active = T.if_then_else(any_v != 0, 1, 0)

                for _act in T.serial(tile_active):
                    if d_aligned:
                        for j, d in T.Parallel(BK, D_PAD):
                            p_id = Idx_sh[j]
                            p_safe = T.min(T.max(p_id, 0), P - 1)
                            if exact_native:
                                if use_int64_k:
                                    K0_sh[j, d] = T.if_then_else(
                                        p_id >= 0,
                                        BlockKeys[b, T.Cast("int64", p_safe), d],
                                        T.Cast(comp_ts, 0.0),
                                    )
                                else:
                                    K0_sh[j, d] = T.if_then_else(
                                        p_id >= 0, BlockKeys[b, p_safe, d], T.Cast(comp_ts, 0.0)
                                    )
                            else:
                                if use_int64_k:
                                    kf_v = T.if_then_else(
                                        p_id >= 0, T.Cast(accum, BlockKeys[b, T.Cast("int64", p_safe), d]), 0.0
                                    )
                                else:
                                    kf_v = T.if_then_else(p_id >= 0, T.Cast(accum, BlockKeys[b, p_safe, d]), 0.0)
                                k0 = T.Cast(comp_ts, kf_v)
                                K0_sh[j, d] = k0
                                if k_slices >= 2:
                                    r1 = kf_v - T.Cast(accum, k0)
                                    k1 = T.Cast(comp_ts, r1)
                                    K1_sh[j, d] = k1
                                    if k_slices >= 3:
                                        K2_sh[j, d] = T.Cast(comp_ts, r1 - T.Cast(accum, k1))
                    else:
                        for idx in T.serial(k_flat_iters):
                            flat = idx * THR + tid
                            j = flat // D_PAD
                            d = flat - j * D_PAD
                            p_id = Idx_sh[j]
                            p_safe = T.min(T.max(p_id, 0), P - 1)
                            d_safe = T.min(d, D - 1)
                            ok_kd = (p_id >= 0) & (d < D)
                            if use_int64_k:
                                kf_v = T.if_then_else(
                                    ok_kd, T.Cast(accum, BlockKeys[b, T.Cast("int64", p_safe), d_safe]), 0.0
                                )
                            else:
                                kf_v = T.if_then_else(ok_kd, T.Cast(accum, BlockKeys[b, p_safe, d_safe]), 0.0)
                            k0 = T.Cast(comp_ts, kf_v)
                            K0_sh[j, d] = k0
                            if k_slices >= 2:
                                r1 = kf_v - T.Cast(accum, k0)
                                k1 = T.Cast(comp_ts, r1)
                                K1_sh[j, d] = k1
                                if k_slices >= 3:
                                    K2_sh[j, d] = T.Cast(comp_ts, r1 - T.Cast(accum, k1))
                    T.sync_threads()

                    T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)
                    if k_slices >= 2:
                        T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                    if q_slices >= 2:
                        T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                    if (q_slices >= 2) and (k_slices >= 2):
                        T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                    if k_slices >= 3:
                        T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                    if q_slices >= 3:
                        T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)

                    for h, j in T.Parallel(BH, BK):
                        qh = h_base + h
                        w_val = T.if_then_else((qh < H) & (Idx_sh[j] >= 0) & (S_frag[h, j] > 0.0), dS_sh[j], 0.0)
                        w0 = T.Cast(comp_ts, w_val)
                        W0_sh[h, j] = w0
                        if w_slices >= 2:
                            W1_sh[h, j] = T.Cast(comp_ts, w_val - T.Cast(accum, w0))
                    T.sync_threads()

                    T.gemm(W0_sh, K0_sh, dQ_acc)
                    if k_slices >= 2:
                        T.gemm(W0_sh, K1_sh, dQ_acc)
                    if w_slices >= 2:
                        T.gemm(W1_sh, K0_sh, dQ_acc)
                    T.sync_threads()

            for h, d in T.Parallel(BH, D_PAD):
                qh = h_base + h
                if (qh < H) & (d < D):
                    if use_int64_q:
                        dQRoped[T.Cast("int64", row), qh, d] = T.Cast(q_ts, dQ_acc[h, d])
                    else:
                        dQRoped[row, qh, d] = T.Cast(q_ts, dQ_acc[h, d])

    return qsa_block_topk_bwd_dq


def make_qsa_block_topk_inv_count_prim_func(
    *,
    batch: int,
    q_len: int,
    num_blocks: int,
    k_pick: int,
):
    """Build warp-parallel zero-atomic 16-block-group histogram ``@T.prim_func``.

    Grid: ``(NUM_CHUNKS, B)``, ``threads = 32`` (~3 KiB SMEM -> 32 CTAs/SM).

    Buffer contract (``out_idx=None``):
        Inputs: ``(PickedIdx, dScores)``
        Outputs: ``(ChunkCounts,)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    B = int(batch)
    QL = int(q_len)
    R = B * QL
    P = int(num_blocks)
    K = int(k_pick)
    GROUPS, NUM_CHUNKS, Q_CHUNK, _max_e = topk_bwd_inv_layout(QL, P, K)
    THR = 32
    GROUPS_PAD = _align_to(GROUPS, THR)
    GRP_ITERS = (GROUPS + THR - 1) // THR
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K + BLK_TILE - 1) // BLK_TILE

    swap_grid = B > 65535
    grid_x = B if swap_grid else NUM_CHUNKS
    grid_y = NUM_CHUNKS if swap_grid else B

    @T.prim_func
    def qsa_block_topk_inv_count(
        PickedIdx: T.Tensor((R, K), "int32"),
        dScores: T.Tensor((R, K), "float32"),
        ChunkCounts: T.Tensor((B, NUM_CHUNKS, GROUPS), "int32"),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                b = bx
                chunk_id = by
            else:
                chunk_id = bx
                b = by
            tid = T.get_thread_binding(0)

            Cnt_sh = T.alloc_shared((GROUPS_PAD,), "int32")
            P_sh = T.alloc_shared((BLK_TILE,), "int32")

            pv = T.alloc_var("int32")
            gv = T.alloc_var("int32")

            for idx in T.serial(GRP_ITERS):
                g = idx * THR + tid
                if g < GROUPS:
                    Cnt_sh[g] = 0
            T.sync_threads()

            q_start = chunk_id * Q_CHUNK
            q_end = T.min(q_start + Q_CHUNK, QL)
            q_cnt = T.max(0, q_end - q_start)

            for dq in T.serial(q_cnt):
                row = b * QL + q_start + dq
                for bc in T.serial(BLK_CHUNKS):
                    base_k = bc * BLK_TILE
                    k_len = T.min(BLK_TILE, K - base_k)
                    for ld in T.serial(BLK_LOAD_ITERS):
                        kp = ld * THR + tid
                        if kp < k_len:
                            p_id = PickedIdx[row, base_k + kp]
                            ds_v = dScores[row, base_k + kp]
                            P_sh[kp] = T.if_then_else((p_id >= 0) & (p_id < P) & (ds_v != 0.0), p_id, -1)
                        else:
                            P_sh[kp] = -1
                    T.sync_threads()

                    for k in T.serial(k_len):
                        pv = P_sh[k]
                        if pv >= 0:
                            gv = pv >> TOPK_GRP_SHIFT
                            if ((gv & 31) == tid) & (gv >= 0) & (gv < GROUPS):
                                Cnt_sh[gv] = Cnt_sh[gv] + 1
                    T.sync_threads()

            for idx in T.serial(GRP_ITERS):
                g = idx * THR + tid
                if g < GROUPS:
                    ChunkCounts[b, chunk_id, g] = Cnt_sh[g]

    return qsa_block_topk_inv_count


def make_qsa_block_topk_inv_scan_prim_func(
    *,
    batch: int,
    num_chunks: int,
    groups: int,
):
    """Build zero-atomic prefix scan over block-group chunk counts ``@T.prim_func``.

    Grid: ``(B,)``, ``threads = 512`` when ``groups >= 512`` else ``256``.

    Buffer contract (``out_idx=None``):
        Inputs: ``(ChunkCounts,)``
        Outputs: ``(GroupOffsets, ChunkOffsets)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    B = int(batch)
    NC = int(num_chunks)
    GROUPS = int(groups)
    THR = 512 if GROUPS >= 512 else 256
    GROUPS_PAD = _align_to(GROUPS, THR)
    GRP_ITERS = (GROUPS + THR - 1) // THR
    SLICE = (GROUPS + THR - 1) // THR

    @T.prim_func
    def qsa_block_topk_inv_scan(
        ChunkCounts: T.Tensor((B, NC, GROUPS), "int32"),
        GroupOffsets: T.Tensor((B, GROUPS + 1), "int32"),
        ChunkOffsets: T.Tensor((B, NC, GROUPS), "int32"),
    ):
        with T.Kernel(B, threads=THR) as b:
            tid = T.get_thread_binding(0)

            Tot_sh = T.alloc_shared((GROUPS_PAD,), "int32")
            Off_sh = T.alloc_shared((GROUPS_PAD,), "int32")
            BlockSum_sh = T.alloc_shared((THR,), "int32")
            BlockBase_sh = T.alloc_shared((THR,), "int32")

            tot_v = T.alloc_var("int32")
            cc_v = T.alloc_var("int32")
            run_v = T.alloc_var("int32")
            base_v = T.alloc_var("int32")

            for idx in T.serial(GRP_ITERS):
                g = idx * THR + tid
                if g < GROUPS:
                    tot_v = 0
                    for c in T.serial(NC):
                        cc_v = ChunkCounts[b, c, g]
                        ChunkOffsets[b, c, g] = tot_v
                        tot_v = tot_v + cc_v
                    Tot_sh[g] = tot_v
            T.sync_threads()

            tot_v = 0
            for s in T.serial(SLICE):
                g = tid * SLICE + s
                if g < GROUPS:
                    tot_v = tot_v + Tot_sh[g]
            BlockSum_sh[tid] = tot_v
            T.sync_threads()

            if tid == 0:
                run_v = 0
                for j in T.serial(THR):
                    BlockBase_sh[j] = run_v
                    run_v = run_v + BlockSum_sh[j]
                GroupOffsets[b, GROUPS] = run_v
            T.sync_threads()

            run_v = BlockBase_sh[tid]
            for s in T.serial(SLICE):
                g = tid * SLICE + s
                if g < GROUPS:
                    Off_sh[g] = run_v
                    GroupOffsets[b, g] = run_v
                    run_v = run_v + Tot_sh[g]
            T.sync_threads()

            for idx in T.serial(GRP_ITERS):
                g = idx * THR + tid
                if g < GROUPS:
                    base_v = Off_sh[g]
                    for c in T.serial(NC):
                        ChunkOffsets[b, c, g] = ChunkOffsets[b, c, g] + base_v

    return qsa_block_topk_inv_scan


def make_qsa_block_topk_inv_scatter_prim_func(
    *,
    batch: int,
    q_len: int,
    num_blocks: int,
    k_pick: int,
    sm_scale: float,
):
    """Build warp-parallel zero-atomic ascending-``q`` scatter ``@T.prim_func``.

    Grid: ``(NUM_CHUNKS, B)``, ``threads = 32`` (~4 KiB SMEM -> 32 CTAs/SM).
    Packs ``(q_i << 4) | (p_id & 15)`` into ``OutRowLoc`` and pre-multiplies
    ``dScores * sm_scale`` into ``OutDS``.

    Buffer contract (``out_idx=None``):
        Inputs: ``(PickedIdx, dScores, ChunkOffsets)``
        Outputs: ``(OutRowLoc, OutDS)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    B = int(batch)
    QL = int(q_len)
    R = B * QL
    P = int(num_blocks)
    K = int(k_pick)
    scale_f = float(sm_scale)
    GROUPS, NUM_CHUNKS, Q_CHUNK, MAX_ENTRIES = topk_bwd_inv_layout(QL, P, K)
    THR = 32
    GROUPS_PAD = _align_to(GROUPS, THR)
    GRP_ITERS = (GROUPS + THR - 1) // THR
    BLK_TILE = 256
    BLK_LOAD_ITERS = BLK_TILE // THR
    BLK_CHUNKS = (K + BLK_TILE - 1) // BLK_TILE
    use_int64_entries = (B * MAX_ENTRIES) >= (1 << 30)

    swap_grid = B > 65535
    grid_x = B if swap_grid else NUM_CHUNKS
    grid_y = NUM_CHUNKS if swap_grid else B

    @T.prim_func
    def qsa_block_topk_inv_scatter(
        PickedIdx: T.Tensor((R, K), "int32"),
        dScores: T.Tensor((R, K), "float32"),
        ChunkOffsets: T.Tensor((B, NUM_CHUNKS, GROUPS), "int32"),
        OutRowLoc: T.Tensor((B, MAX_ENTRIES), "int32"),
        OutDS: T.Tensor((B, MAX_ENTRIES), "float32"),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                b = bx
                chunk_id = by
            else:
                chunk_id = bx
                b = by
            tid = T.get_thread_binding(0)

            Cur_sh = T.alloc_shared((GROUPS_PAD,), "int32")
            P_sh = T.alloc_shared((BLK_TILE,), "int32")
            DS_sh = T.alloc_shared((BLK_TILE,), "float32")

            pv = T.alloc_var("int32")
            gv = T.alloc_var("int32")
            pos_v = T.alloc_var("int32")

            for idx in T.serial(GRP_ITERS):
                g = idx * THR + tid
                if g < GROUPS:
                    Cur_sh[g] = ChunkOffsets[b, chunk_id, g]
            T.sync_threads()

            q_start = chunk_id * Q_CHUNK
            q_end = T.min(q_start + Q_CHUNK, QL)
            q_cnt = T.max(0, q_end - q_start)

            for dq in T.serial(q_cnt):
                q_i = q_start + dq
                row = b * QL + q_i
                for bc in T.serial(BLK_CHUNKS):
                    base_k = bc * BLK_TILE
                    k_len = T.min(BLK_TILE, K - base_k)
                    for ld in T.serial(BLK_LOAD_ITERS):
                        kp = ld * THR + tid
                        if kp < k_len:
                            p_id = PickedIdx[row, base_k + kp]
                            ds_v = dScores[row, base_k + kp]
                            if (p_id >= 0) & (p_id < P) & (ds_v != 0.0):
                                P_sh[kp] = p_id
                                DS_sh[kp] = ds_v * scale_f
                            else:
                                P_sh[kp] = -1
                                DS_sh[kp] = 0.0
                        else:
                            P_sh[kp] = -1
                            DS_sh[kp] = 0.0
                    T.sync_threads()

                    for k in T.serial(k_len):
                        pv = P_sh[k]
                        if pv >= 0:
                            gv = pv >> TOPK_GRP_SHIFT
                            if ((gv & 31) == tid) & (gv >= 0) & (gv < GROUPS):
                                pos_v = Cur_sh[gv]
                                if pos_v < MAX_ENTRIES:
                                    packed = (q_i << TOPK_GRP_SHIFT) | (pv & TOPK_GRP_MASK)
                                    if use_int64_entries:
                                        p64 = T.Cast("int64", pos_v)
                                        OutRowLoc[b, p64] = packed
                                        OutDS[b, p64] = DS_sh[k]
                                    else:
                                        OutRowLoc[b, pos_v] = packed
                                        OutDS[b, pos_v] = DS_sh[k]
                                    Cur_sh[gv] = pos_v + 1
                    T.sync_threads()

    return qsa_block_topk_inv_scatter


def make_qsa_block_topk_bwd_dk_prim_func(
    *,
    batch: int,
    q_len: int,
    num_heads: int,
    head_dim: int,
    num_blocks: int,
    max_entries: int,
    q_dtype,
    k_dtype,
    block_m_qh: int = 64,
    threads: int = 128,
):
    """Build zero-atomic block-group Tensor-Core ``dBlockKeys`` backward ``@T.prim_func`` (BF16/FP16/FP32).

    Grid: ``(B, GROUPS)`` (swapped if ``B > 65535``), where each CTA exclusively
    owns ``BG = 16`` consecutive blocks, keeps ``K0/1/2_sh (16, D_PAD)`` resident in
    swizzled SMEM, streams ascending attending ``(q_i, loc_p, ds_scaled)`` entries
    in full ``BQ_B * G_H == BM_QH`` Tensor-Core MMAs (exact 3-slice Ozaki ``S = Q @ K^T``
    gating + 2-slice ``dK += W^T @ Q`` on ``float32``, native 1-slice on ``bfloat16``),
    and writes ``dBlockKeys`` directly ONCE with ZERO atomics.

    Buffer contract (``out_idx=None``):
        Inputs: ``(QRoped, BlockKeys, GroupOffsets, InvRowLoc, InvDS)``
        Outputs: ``(dBlockKeys,)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    q_ts = _dtype_str(q_dtype)
    k_ts = _dtype_str(k_dtype)
    accum = "float32"
    B = int(batch)
    QL = int(q_len)
    R = B * QL
    H = int(num_heads)
    D = int(head_dim)
    D_PAD = _align_head_dim(D)
    P = int(num_blocks)
    BG = TOPK_GRP_P
    GROUPS = (P + BG - 1) // BG
    MAX_E = int(max_entries)

    BM_QH = int(block_m_qh)
    THR = int(threads)
    BM_SH = max(64, _align_to(BM_QH, THR))
    G_H = math.gcd(H, BM_QH)
    G_SHIFT = G_H.bit_length() - 1
    G_MASK = G_H - 1
    HEAD_SUBS = H // G_H
    BQ_B = BM_QH // G_H

    d_aligned = D == D_PAD
    exact_native = (q_ts == k_ts) and (q_ts in ("bfloat16", "float16")) and ((q_ts != "float16") or d_aligned)
    comp_ts = q_ts if exact_native else "bfloat16"
    q_slices = 1 if (exact_native or q_ts == "bfloat16") else (2 if q_ts == "float16" else 3)
    k_slices = 1 if (exact_native or k_ts == "bfloat16") else (2 if k_ts == "float16" else 3)
    w_slices = 1 if (exact_native and q_ts == "bfloat16") else 2

    use_int64_q = (R * H * D) >= (1 << 30)
    use_int64_k = (B * P * D) >= (1 << 30)
    use_int64_e = (B * MAX_E) >= (1 << 30)

    swz_k = d_aligned and _can_swizzle_2d(BG, D_PAD, comp_ts)
    swz_q = d_aligned and _can_swizzle_2d(BM_QH, D_PAD, comp_ts)
    swz_w = _can_swizzle_2d(BM_QH, BG, comp_ts)
    if swz_k or swz_q or swz_w:
        from tilelang.layout import make_swizzled_layout

    k_flat_iters = (BG * D_PAD + THR - 1) // THR
    q_flat_iters = (BM_QH * D_PAD + THR - 1) // THR
    bm_iters = (BM_QH + THR - 1) // THR

    swap_grid = B > 65535
    grid_x = GROUPS if swap_grid else B
    grid_y = B if swap_grid else GROUPS

    @T.prim_func
    def qsa_block_topk_bwd_dk(
        QRoped: T.Tensor((R, H, D), q_ts),
        BlockKeys: T.Tensor((B, P, D), k_ts),
        GroupOffsets: T.Tensor((B, GROUPS + 1), "int32"),
        InvRowLoc: T.Tensor((B, MAX_E), "int32"),
        InvDS: T.Tensor((B, MAX_E), accum),
        dBlockKeys: T.Tensor((B, P, D), k_ts),
    ):
        with T.Kernel(grid_x, grid_y, threads=THR) as (bx, by):
            if swap_grid:
                grp = bx
                b = by
            else:
                b = bx
                grp = by
            tid = T.get_thread_binding(0)
            p_base = grp * BG

            # 2D SMEM tiles first (1024B-aligned on SM100).
            K0_sh = T.alloc_shared((BG, D_PAD), comp_ts)
            if k_slices >= 2:
                K1_sh = T.alloc_shared((BG, D_PAD), comp_ts)
            if k_slices >= 3:
                K2_sh = T.alloc_shared((BG, D_PAD), comp_ts)
            Q0_sh = T.alloc_shared((BM_QH, D_PAD), comp_ts)
            if q_slices >= 2:
                Q1_sh = T.alloc_shared((BM_QH, D_PAD), comp_ts)
            if q_slices >= 3:
                Q2_sh = T.alloc_shared((BM_QH, D_PAD), comp_ts)
            W0_sh = T.alloc_shared((BM_QH, BG), comp_ts)
            if w_slices >= 2:
                W1_sh = T.alloc_shared((BM_QH, BG), comp_ts)

            RowSafe_sh = T.alloc_shared((BM_SH,), "int32")
            RowOk_sh = T.alloc_shared((BM_SH,), "int32")
            RowLocP_sh = T.alloc_shared((BM_SH,), "int32")
            RowDS_sh = T.alloc_shared((BM_SH,), accum)

            if swz_k:
                T.annotate_layout({K0_sh: make_swizzled_layout(K0_sh)})
                if k_slices >= 2:
                    T.annotate_layout({K1_sh: make_swizzled_layout(K1_sh)})
                if k_slices >= 3:
                    T.annotate_layout({K2_sh: make_swizzled_layout(K2_sh)})
            if swz_q:
                T.annotate_layout({Q0_sh: make_swizzled_layout(Q0_sh)})
                if q_slices >= 2:
                    T.annotate_layout({Q1_sh: make_swizzled_layout(Q1_sh)})
                if q_slices >= 3:
                    T.annotate_layout({Q2_sh: make_swizzled_layout(Q2_sh)})
            if swz_w:
                T.annotate_layout({W0_sh: make_swizzled_layout(W0_sh)})
                if w_slices >= 2:
                    T.annotate_layout({W1_sh: make_swizzled_layout(W1_sh)})

            S_frag = T.alloc_fragment((BM_QH, BG), accum)
            dK_acc = T.alloc_fragment((BG, D_PAD), accum)
            T.clear(dK_acc)

            start_off = GroupOffsets[b, grp]
            end_off = GroupOffsets[b, grp + 1]
            n_entries = T.max(0, end_off - start_off)
            has_work = T.if_then_else(n_entries > 0, 1, 0)
            n_batches = T.ceildiv(n_entries, BQ_B)

            for _w in T.serial(has_work):
                if d_aligned:
                    for j, d in T.Parallel(BG, D_PAD):
                        p_g = p_base + j
                        p_s = T.min(p_g, P - 1)
                        if exact_native:
                            if use_int64_k:
                                K0_sh[j, d] = T.if_then_else(
                                    p_g < P, BlockKeys[b, T.Cast("int64", p_s), d], T.Cast(comp_ts, 0.0)
                                )
                            else:
                                K0_sh[j, d] = T.if_then_else(p_g < P, BlockKeys[b, p_s, d], T.Cast(comp_ts, 0.0))
                        else:
                            if use_int64_k:
                                kf_v = T.if_then_else(p_g < P, T.Cast(accum, BlockKeys[b, T.Cast("int64", p_s), d]), 0.0)
                            else:
                                kf_v = T.if_then_else(p_g < P, T.Cast(accum, BlockKeys[b, p_s, d]), 0.0)
                            k0 = T.Cast(comp_ts, kf_v)
                            K0_sh[j, d] = k0
                            if k_slices >= 2:
                                r1 = kf_v - T.Cast(accum, k0)
                                k1 = T.Cast(comp_ts, r1)
                                K1_sh[j, d] = k1
                                if k_slices >= 3:
                                    K2_sh[j, d] = T.Cast(comp_ts, r1 - T.Cast(accum, k1))
                else:
                    for idx in T.serial(k_flat_iters):
                        flat = idx * THR + tid
                        j = flat // D_PAD
                        d = flat - j * D_PAD
                        p_g = p_base + j
                        ok_kd = (p_g < P) & (d < D)
                        p_s = T.min(p_g, P - 1)
                        d_s = T.min(d, D - 1)
                        if use_int64_k:
                            kf_v = T.if_then_else(ok_kd, T.Cast(accum, BlockKeys[b, T.Cast("int64", p_s), d_s]), 0.0)
                        else:
                            kf_v = T.if_then_else(ok_kd, T.Cast(accum, BlockKeys[b, p_s, d_s]), 0.0)
                        k0 = T.Cast(comp_ts, kf_v)
                        K0_sh[j, d] = k0
                        if k_slices >= 2:
                            r1 = kf_v - T.Cast(accum, k0)
                            k1 = T.Cast(comp_ts, r1)
                            K1_sh[j, d] = k1
                            if k_slices >= 3:
                                K2_sh[j, d] = T.Cast(comp_ts, r1 - T.Cast(accum, k1))
                T.sync_threads()

                for b_step in T.serial(n_batches):
                    e_base = start_off + b_step * BQ_B
                    for idx in T.serial(bm_iters):
                        r = idx * THR + tid
                        e_cur = e_base + (r >> G_SHIFT)
                        in_e = (r < BM_QH) & (e_cur < end_off)
                        e_safe = T.min(e_cur, MAX_E - 1)
                        if use_int64_e:
                            e64 = T.Cast("int64", e_safe)
                            packed = T.if_then_else(in_e, InvRowLoc[b, e64], 0)
                            ds_e = T.if_then_else(in_e, InvDS[b, e64], 0.0)
                        else:
                            packed = T.if_then_else(in_e, InvRowLoc[b, e_safe], 0)
                            ds_e = T.if_then_else(in_e, InvDS[b, e_safe], 0.0)
                        RowSafe_sh[r] = T.if_then_else(in_e, b * QL + (packed >> TOPK_GRP_SHIFT), 0)
                        RowOk_sh[r] = T.if_then_else(in_e, 1, 0)
                        RowLocP_sh[r] = T.if_then_else(in_e, packed & TOPK_GRP_MASK, -1)
                        RowDS_sh[r] = ds_e
                    T.sync_threads()

                    for head_sub in T.serial(HEAD_SUBS):
                        q_head_base = head_sub * G_H
                        if d_aligned:
                            for r, d in T.Parallel(BM_QH, D_PAD):
                                qh = T.min(q_head_base + (r & G_MASK), H - 1)
                                ok_r = RowOk_sh[r] != 0
                                qr_s = T.min(T.max(RowSafe_sh[r], 0), R - 1)
                                if exact_native:
                                    if use_int64_q:
                                        Q0_sh[r, d] = T.if_then_else(
                                            ok_r, QRoped[T.Cast("int64", qr_s), qh, d], T.Cast(comp_ts, 0.0)
                                        )
                                    else:
                                        Q0_sh[r, d] = T.if_then_else(ok_r, QRoped[qr_s, qh, d], T.Cast(comp_ts, 0.0))
                                else:
                                    if use_int64_q:
                                        qf_v = T.if_then_else(
                                            ok_r, T.Cast(accum, QRoped[T.Cast("int64", qr_s), qh, d]), 0.0
                                        )
                                    else:
                                        qf_v = T.if_then_else(ok_r, T.Cast(accum, QRoped[qr_s, qh, d]), 0.0)
                                    q0 = T.Cast(comp_ts, qf_v)
                                    Q0_sh[r, d] = q0
                                    if q_slices >= 2:
                                        r1 = qf_v - T.Cast(accum, q0)
                                        q1 = T.Cast(comp_ts, r1)
                                        Q1_sh[r, d] = q1
                                        if q_slices >= 3:
                                            Q2_sh[r, d] = T.Cast(comp_ts, r1 - T.Cast(accum, q1))
                        else:
                            for idx in T.serial(q_flat_iters):
                                flat = idx * THR + tid
                                r = flat // D_PAD
                                d = flat - r * D_PAD
                                qh = T.min(q_head_base + (r & G_MASK), H - 1)
                                ok_qd = (RowOk_sh[r] != 0) & (d < D)
                                qr_s = T.min(T.max(RowSafe_sh[r], 0), R - 1)
                                d_s = T.min(d, D - 1)
                                if use_int64_q:
                                    qf_v = T.if_then_else(
                                        ok_qd, T.Cast(accum, QRoped[T.Cast("int64", qr_s), qh, d_s]), 0.0
                                    )
                                else:
                                    qf_v = T.if_then_else(ok_qd, T.Cast(accum, QRoped[qr_s, qh, d_s]), 0.0)
                                q0 = T.Cast(comp_ts, qf_v)
                                Q0_sh[r, d] = q0
                                if q_slices >= 2:
                                    r1 = qf_v - T.Cast(accum, q0)
                                    q1 = T.Cast(comp_ts, r1)
                                    Q1_sh[r, d] = q1
                                    if q_slices >= 3:
                                        Q2_sh[r, d] = T.Cast(comp_ts, r1 - T.Cast(accum, q1))
                        T.sync_threads()

                        T.gemm(Q0_sh, K0_sh, S_frag, transpose_B=True, clear_accum=True)
                        if k_slices >= 2:
                            T.gemm(Q0_sh, K1_sh, S_frag, transpose_B=True)
                        if q_slices >= 2:
                            T.gemm(Q1_sh, K0_sh, S_frag, transpose_B=True)
                        if (q_slices >= 2) and (k_slices >= 2):
                            T.gemm(Q1_sh, K1_sh, S_frag, transpose_B=True)
                        if k_slices >= 3:
                            T.gemm(Q0_sh, K2_sh, S_frag, transpose_B=True)
                        if q_slices >= 3:
                            T.gemm(Q2_sh, K0_sh, S_frag, transpose_B=True)

                        for r, j in T.Parallel(BM_QH, BG):
                            is_on = (RowOk_sh[r] != 0) & (j == RowLocP_sh[r]) & (S_frag[r, j] > 0.0)
                            w_val = T.if_then_else(is_on, RowDS_sh[r], 0.0)
                            w0 = T.Cast(comp_ts, w_val)
                            W0_sh[r, j] = w0
                            if w_slices >= 2:
                                W1_sh[r, j] = T.Cast(comp_ts, w_val - T.Cast(accum, w0))
                        T.sync_threads()

                        T.gemm(W0_sh, Q0_sh, dK_acc, transpose_A=True)
                        if q_slices >= 2:
                            T.gemm(W0_sh, Q1_sh, dK_acc, transpose_A=True)
                        if w_slices >= 2:
                            T.gemm(W1_sh, Q0_sh, dK_acc, transpose_A=True)
                        T.sync_threads()

            # Direct zero-atomic write (also zeroes untouched blocks cleanly).
            for j, d in T.Parallel(BG, D_PAD):
                p_g = p_base + j
                if (p_g < P) & (d < D):
                    if use_int64_k:
                        dBlockKeys[b, T.Cast("int64", p_g), d] = T.Cast(k_ts, dK_acc[j, d])
                    else:
                        dBlockKeys[b, p_g, d] = T.Cast(k_ts, dK_acc[j, d])

    return qsa_block_topk_bwd_dk


def make_qsa_block_topk_zero_fill_prim_func(*, n_elems: int, anchor_dtype, threads: int = 256):
    """Build a 1D float32 zero-init kernel anchored to the input's device."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    ats = _dtype_str(anchor_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def qsa_block_topk_zero_fill(
        Anchor: T.Tensor((1,), ats),
        Out: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            _ref = T.alloc_fragment((1,), ats)
            _ref[0] = Anchor[0]
            for i in T.Parallel(BN):
                idx = bx * BN + i
                if idx < N:
                    Out[idx] = 0.0

    return qsa_block_topk_zero_fill


def make_qsa_block_topk_cast_prim_func(*, n_elems: int, in_dtype, out_dtype, threads: int = 256):
    """Build a 1D dtype-cast kernel for backward gradient outputs."""
    if T is None:
        raise RuntimeError("tilelang is required to build qsa_block_topk_select kernels.")

    in_ts = _dtype_str(in_dtype)
    out_ts = _dtype_str(out_dtype)
    N = int(n_elems)
    BN = 1024

    @T.prim_func
    def qsa_block_topk_cast(
        A: T.Tensor((N,), in_ts),
        B: T.Tensor((N,), out_ts),
    ):
        with T.Kernel(T.ceildiv(N, BN), threads=threads) as bx:
            tid = T.get_thread_binding(0)
            for s in T.serial(T.ceildiv(BN, threads)):
                idx = bx * BN + s * threads + tid
                if idx < N:
                    B[idx] = T.Cast(out_ts, A[idx])

    return qsa_block_topk_cast
