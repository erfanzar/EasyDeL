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

"""Blackwell SM100/SM103 pure TileLang ``@T.prim_func`` kernels for compressed-window block extend.

Implements zero-gather, slot-skipping, shared-KV (``K == V``) block-extend
attention for DeepSeek-V4 and DeepSeek-V4.1 packed multi-request prefill:

1. :func:`make_compressed_window_extend_prim_func`:
   BF16/FP16 Tensor-Core (FP32-accumulated) MQA head-packing kernel. Each CTA
   handles one ``(slot, q_idx)`` across ``BH`` query heads (up to 64x KV reuse
   per loaded vector, plus 2x reuse from ``K == V``), exits immediately on
   invalid ``Valid[slot, q_idx] == 0`` cells (skipping inactive slots and
   trailing padding with zero Q/KV/entry traffic), skips all-masked token-key
   tiles when sinks are present, and streams ``Entries[slot, TopK[slot, q_idx, j]]``
   directly into SMEM via on-chip ``-1`` compaction and ``int64`` addressing
   (ZERO ``[S, blk, K_sel, D]`` HBM gather buffer). Uses ``tilelang_dynamic``
   on ``(S, BLK, L_TOK, E_MAX, K_SEL)`` so one compiled cubin serves every
   eSurge bucket and compression ratio.
2. :func:`make_compressed_window_extend_fp32_prim_func`:
   Exact IEEE-754 ``float32`` kernel (zero TF32 truncation) with the same
   dynamic dimensions, slot/query early-exit, masked-key skipping, and
   zero-gather ``int64`` entry streaming.

Note:
    Intentionally omits ``from __future__ import annotations`` so TileLang 0.1.9
    resolves factory-local shape/dtype annotations at function-definition time.
    All 2D SMEM tiles and 1D auxiliary SMEM buffers are exact 1024-byte
    multiples on SM100.
"""

import jax.numpy as jnp

try:
    import tilelang.language as T
except ModuleNotFoundError:
    T = None

from ejkernel.callib._tilelang_ffi import tilelang_dynamic

_MASK_MIN_F32 = -3.4028234663852886e38
_MASK_THRESH_F32 = -1.0e37
_LOG2E = 1.4426950408889634
_EXP2_MIN = -126.0


def _dtype_str(dtype) -> str:
    """Return the TileLang dtype string for a supported floating-point dtype."""
    canonical = jnp.dtype(dtype)
    mapping = {
        jnp.dtype(jnp.float16): "float16",
        jnp.dtype(jnp.bfloat16): "bfloat16",
        jnp.dtype(jnp.float32): "float32",
    }
    if canonical not in mapping:
        raise TypeError(f"Unsupported dtype for tile-lang compressed_window_extend: {dtype}")
    return mapping[canonical]


def _elem_bytes(ts: str) -> int:
    """Return element byte width for a TileLang dtype string."""
    return 4 if ts == "float32" else 2


def _split_head_dim(head_dim: int, ts: str) -> tuple[int, int, int, int, int]:
    """Split ``head_dim <= 768`` into 1..3 SM100-aligned slices of width <= 256.

    Uses step=32 for 16-bit dtypes so every 2D ``(>=16, D_slice)`` SMEM tile is
    automatically ``>= 1024 B`` and an exact 1024-byte multiple.
    """
    step = 16 if ts == "float32" else 32
    d = int(head_dim)
    if d <= 256:
        d0 = max(step, ((d + step - 1) // step) * step)
        return d0, 1, d0, step, step
    if d <= 512:
        d1 = max(step, ((d - 256 + step - 1) // step) * step)
        return 256 + d1, 2, 256, d1, step
    if d <= 768:
        d2 = max(step, ((d - 512 + step - 1) // step) * step)
        return 512 + d2, 3, 256, 256, d2
    raise ValueError(f"TileLang compressed_window_extend supports head_dim <= 768, got {head_dim}")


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


def make_compressed_window_extend_prim_func(
    *,
    num_heads: int,
    head_dim: int,
    softmax_scale: float,
    dtype,
    use_sink: bool,
    has_entries: bool,
    has_valid: bool,
    block_h: int,
    block_n: int,
    threads: int = 256,
):
    """Build Blackwell/Hopper Tensor-Core compressed-window block-extend ``@T.prim_func``.

    Grid: ``(ceildiv(H, BH), BLK, S)`` so head groups and adjacent queries of
    each slot execute concurrently and share ``TokenKeys[bz]`` / ``Entries[bz]``
    in L2 cache.

    Buffer contract (``out_idx=None``):
        ``(Q, TokenKeys, TokenBias, Sink, Entries, TopK, Valid, O)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build compressed_window_extend kernels.")

    ts = _dtype_str(dtype)
    accum = "float32"

    H = int(num_heads)
    D = int(head_dim)
    BH = int(block_h)
    BN = int(block_n)
    THR = int(threads)
    NUM_H_GROUPS = (H + BH - 1) // BH

    S = tilelang_dynamic("S", "int32")
    BLK = tilelang_dynamic("BLK", "int32")
    L_TOK = tilelang_dynamic("L_TOK", "int32")
    E_MAX = tilelang_dynamic("E_MAX", "int32") if has_entries else 1
    K_SEL = tilelang_dynamic("K_SEL", "int32") if has_entries else 1

    SINK_H = H if use_sink else 1
    S_ENT = S if has_entries else 1
    BLK_ENT = BLK if has_entries else 1
    D_ENT = D if has_entries else 1
    S_VAL = S if has_valid else 1
    BLK_VAL = BLK if has_valid else 1

    D_PAD, n_slices, D0, D1, D2 = _split_head_dim(D, ts)
    d_aligned = D == D_PAD
    use_vec_bf16_load = d_aligned and (ts == "bfloat16")
    use_fast_fp16_full = d_aligned and (ts == "float16")

    # Swizzle ONLY Q*_sh and P_sh on SM100; keep indirect-gathered KV*_sh
    # unswizzled to prevent TileLang 0.1.9 LayoutInference hangs.
    swz_q0 = _can_swizzle_2d(BH, D0, ts)
    swz_q1 = (n_slices >= 2) and _can_swizzle_2d(BH, D1, ts)
    swz_q2 = (n_slices >= 3) and _can_swizzle_2d(BH, D2, ts)
    swz_p = _can_swizzle_2d(BH, BN, ts)
    if swz_q0 or swz_q1 or swz_q2 or swz_p:
        from tilelang.layout import make_swizzled_layout

    CHUNK_K = 256
    SCALE = float(softmax_scale)
    LOG2E = _LOG2E
    MASK_MIN = _MASK_MIN_F32
    MASK_THRESH = _MASK_THRESH_F32
    EXP2_MIN = _EXP2_MIN

    bn_iters = (BN + THR - 1) // THR
    chunk_k_iters = (CHUNK_K + THR - 1) // THR
    q0_flat_iters = (BH * D0 + THR - 1) // THR
    q1_flat_iters = (BH * D1 + THR - 1) // THR
    q2_flat_iters = (BH * D2 + THR - 1) // THR
    kv0_flat_iters = (BN * D0 + THR - 1) // THR
    kv1_flat_iters = (BN * D1 + THR - 1) // THR
    kv2_flat_iters = (BN * D2 + THR - 1) // THR

    @T.prim_func
    def cwe_fwd(
        Q: T.Tensor((S, H, BLK, D), ts),
        TokenKeys: T.Tensor((S, L_TOK, D), ts),
        TokenBias: T.Tensor((S, BLK, L_TOK), accum),
        Sink: T.Tensor((SINK_H,), accum),
        Entries: T.Tensor((S_ENT, E_MAX, D_ENT), ts),
        TopK: T.Tensor((S_ENT, BLK_ENT, K_SEL), "int32"),
        Valid: T.Tensor((S_VAL, BLK_VAL), "int32"),
        O: T.Tensor((S, H, BLK, D), ts),
    ):
        with T.Kernel(NUM_H_GROUPS, BLK, S, threads=THR) as (hy, qx, bz):
            tid = T.get_thread_binding(0)
            h_base = hy * BH

            # Reference disabled optional parameters so TVM-FFI keeps the full signature.
            if not use_sink:
                _s_ref = T.alloc_fragment((1,), accum)
                _s_ref[0] = Sink[0]
            if not has_entries:
                _e_ref = T.alloc_fragment((1,), ts)
                _t_ref = T.alloc_fragment((1,), "int32")
                _e_ref[0] = Entries[0, 0, 0]
                _t_ref[0] = TopK[0, 0, 0]
            if not has_valid:
                _v_ref = T.alloc_fragment((1,), "int32")
                _v_ref[0] = Valid[0, 0]

            # 2D SMEM tiles first (all exact 1024-byte multiples on SM100).
            Q0_sh = T.alloc_shared((BH, D0), ts)
            KV0_sh = T.alloc_shared((BN, D0), ts)
            O0_acc = T.alloc_fragment((BH, D0), accum)
            if n_slices >= 2:
                Q1_sh = T.alloc_shared((BH, D1), ts)
                KV1_sh = T.alloc_shared((BN, D1), ts)
                O1_acc = T.alloc_fragment((BH, D1), accum)
            if n_slices >= 3:
                Q2_sh = T.alloc_shared((BH, D2), ts)
                KV2_sh = T.alloc_shared((BN, D2), ts)
                O2_acc = T.alloc_fragment((BH, D2), accum)
            P_sh = T.alloc_shared((BH, BN), ts)

            # 1D auxiliary SMEM buffers (each padded to 1024 bytes = 256 words).
            # meta_sh[0..2]: [q_active, tile_live, n_valid_eids]
            meta_sh = T.alloc_shared((256,), "int32")
            Bias_sh = T.alloc_shared((256,), accum)
            alpha_sh = T.alloc_shared((256,), accum)
            if has_entries:
                RawEids_sh = T.alloc_shared((256,), "int32")
                ValidEids_sh = T.alloc_shared((256,), "int32")

            S_local = T.alloc_fragment((BH, BN), accum)
            m_local = T.alloc_fragment((BH,), accum)
            row_max = T.alloc_fragment((BH,), accum)
            l_local = T.alloc_fragment((BH,), accum)
            row_sum = T.alloc_fragment((BH,), accum)
            alpha = T.alloc_fragment((BH,), accum)
            shift = T.alloc_fragment((BH,), accum)

            if swz_q0:
                T.annotate_layout({Q0_sh: make_swizzled_layout(Q0_sh)})
            if swz_q1:
                T.annotate_layout({Q1_sh: make_swizzled_layout(Q1_sh)})
            if swz_q2:
                T.annotate_layout({Q2_sh: make_swizzled_layout(Q2_sh)})
            if swz_p:
                T.annotate_layout({P_sh: make_swizzled_layout(P_sh)})

            if use_sink:
                live_v = T.alloc_var("int32")
                all_live_v = T.alloc_var("int32")
            if has_entries:
                cnt_v = T.alloc_var("int32")
            if use_fast_fp16_full:
                tile_full = T.alloc_var("int32")
                tile_part = T.alloc_var("int32")

            # Dynamic slot / query early-exit check.
            if tid == 0:
                if has_valid:
                    meta_sh[0] = T.if_then_else(Valid[bz, qx] != 0, 1, 0)
                else:
                    meta_sh[0] = 1
            T.sync_threads()
            q_active = meta_sh[0]

            T.fill(O0_acc, 0.0)
            if n_slices >= 2:
                T.fill(O1_acc, 0.0)
            if n_slices >= 3:
                T.fill(O2_acc, 0.0)

            if use_sink:
                for i in T.Parallel(BH):
                    hi = h_base + i
                    hc = T.min(hi, H - 1)
                    m_local[i] = T.if_then_else(hi < H, Sink[hc], 0.0)
                    l_local[i] = 1.0
            else:
                for i in T.Parallel(BH):
                    m_local[i] = -T.infinity(accum)
                    l_local[i] = 0.0

            # Load Q[bz, h_base : h_base + BH, qx, :] ONCE (skipped completely when q_active == 0).
            for _q in T.serial(q_active):
                if use_vec_bf16_load:
                    for i, d in T.Parallel(BH, D0):
                        hi = h_base + i
                        hc = T.min(hi, H - 1)
                        Q0_sh[i, d] = T.if_then_else(hi < H, Q[bz, hc, qx, d], T.Cast(ts, 0.0))
                    if n_slices >= 2:
                        for i, d in T.Parallel(BH, D1):
                            hi = h_base + i
                            hc = T.min(hi, H - 1)
                            Q1_sh[i, d] = T.if_then_else(hi < H, Q[bz, hc, qx, 256 + d], T.Cast(ts, 0.0))
                    if n_slices >= 3:
                        for i, d in T.Parallel(BH, D2):
                            hi = h_base + i
                            hc = T.min(hi, H - 1)
                            Q2_sh[i, d] = T.if_then_else(hi < H, Q[bz, hc, qx, 512 + d], T.Cast(ts, 0.0))
                else:
                    for idx in T.serial(q0_flat_iters):
                        flat = idx * THR + tid
                        if flat < BH * D0:
                            i = flat // D0
                            d = flat - i * D0
                            hi = h_base + i
                            if (hi < H) & (d < D):
                                Q0_sh[i, d] = Q[bz, hi, qx, d]
                            else:
                                Q0_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 2:
                        for idx in T.serial(q1_flat_iters):
                            flat = idx * THR + tid
                            if flat < BH * D1:
                                i = flat // D1
                                d = flat - i * D1
                                hi = h_base + i
                                gd = 256 + d
                                if (hi < H) & (gd < D):
                                    Q1_sh[i, d] = Q[bz, hi, qx, gd]
                                else:
                                    Q1_sh[i, d] = T.Cast(ts, 0.0)
                    if n_slices >= 3:
                        for idx in T.serial(q2_flat_iters):
                            flat = idx * THR + tid
                            if flat < BH * D2:
                                i = flat // D2
                                d = flat - i * D2
                                hi = h_base + i
                                gd = 512 + d
                                if (hi < H) & (gd < D):
                                    Q2_sh[i, d] = Q[bz, hi, qx, gd]
                                else:
                                    Q2_sh[i, d] = T.Cast(ts, 0.0)
                T.sync_threads()

            # -----------------------------------------------------------------
            # Pass 1: Shared TokenKeys[bz, 0:L_TOK, :] + TokenBias[bz, qx, :]
            # -----------------------------------------------------------------
            for _tok_pass in T.serial(q_active):
                num_tok_tiles = T.ceildiv(L_TOK, BN)
                for t_step in T.serial(num_tok_tiles):
                    k_base = t_step * BN

                    for idx in T.serial(bn_iters):
                        j = idx * THR + tid
                        if j < BN:
                            kj = k_base + j
                            if kj < L_TOK:
                                Bias_sh[j] = TokenBias[bz, qx, kj]
                            else:
                                Bias_sh[j] = MASK_MIN
                    T.sync_threads()

                    if use_sink:
                        if tid == 0:
                            live_v = 0
                            all_live_v = 1
                            for j in T.serial(BN):
                                if (k_base + j < L_TOK) & (Bias_sh[j] > MASK_THRESH):
                                    live_v = 1
                                else:
                                    all_live_v = 0
                            meta_sh[1] = live_v
                            meta_sh[3] = all_live_v
                        T.sync_threads()
                        tile_live = meta_sh[1]
                    else:
                        tile_live = 1

                    for _run_tok in T.serial(tile_live):
                        if use_vec_bf16_load:
                            if use_sink:
                                for j, d in T.Parallel(BN, D0):
                                    kj = k_base + j
                                    safe_k = T.min(kj, L_TOK - 1)
                                    KV0_sh[j, d] = T.if_then_else(
                                        (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH),
                                        TokenKeys[bz, safe_k, d],
                                        T.Cast(ts, 0.0),
                                    )
                                if n_slices >= 2:
                                    for j, d in T.Parallel(BN, D1):
                                        kj = k_base + j
                                        safe_k = T.min(kj, L_TOK - 1)
                                        KV1_sh[j, d] = T.if_then_else(
                                            (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH),
                                            TokenKeys[bz, safe_k, 256 + d],
                                            T.Cast(ts, 0.0),
                                        )
                                if n_slices >= 3:
                                    for j, d in T.Parallel(BN, D2):
                                        kj = k_base + j
                                        safe_k = T.min(kj, L_TOK - 1)
                                        KV2_sh[j, d] = T.if_then_else(
                                            (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH),
                                            TokenKeys[bz, safe_k, 512 + d],
                                            T.Cast(ts, 0.0),
                                        )
                            else:
                                for j, d in T.Parallel(BN, D0):
                                    kj = k_base + j
                                    safe_k = T.min(kj, L_TOK - 1)
                                    KV0_sh[j, d] = T.if_then_else(kj < L_TOK, TokenKeys[bz, safe_k, d], T.Cast(ts, 0.0))
                                if n_slices >= 2:
                                    for j, d in T.Parallel(BN, D1):
                                        kj = k_base + j
                                        safe_k = T.min(kj, L_TOK - 1)
                                        KV1_sh[j, d] = T.if_then_else(
                                            kj < L_TOK, TokenKeys[bz, safe_k, 256 + d], T.Cast(ts, 0.0)
                                        )
                                if n_slices >= 3:
                                    for j, d in T.Parallel(BN, D2):
                                        kj = k_base + j
                                        safe_k = T.min(kj, L_TOK - 1)
                                        KV2_sh[j, d] = T.if_then_else(
                                            kj < L_TOK, TokenKeys[bz, safe_k, 512 + d], T.Cast(ts, 0.0)
                                        )
                        elif use_fast_fp16_full:
                            if use_sink:
                                tile_full = meta_sh[3]
                            else:
                                tile_full = T.if_then_else(k_base + BN <= L_TOK, 1, 0)
                            tile_part = 1 - tile_full
                            for _tf in T.serial(tile_full):
                                for j, d in T.Parallel(BN, D0):
                                    KV0_sh[j, d] = TokenKeys[bz, k_base + j, d]
                                if n_slices >= 2:
                                    for j, d in T.Parallel(BN, D1):
                                        KV1_sh[j, d] = TokenKeys[bz, k_base + j, 256 + d]
                                if n_slices >= 3:
                                    for j, d in T.Parallel(BN, D2):
                                        KV2_sh[j, d] = TokenKeys[bz, k_base + j, 512 + d]
                            for _tp in T.serial(tile_part):
                                for idx in T.serial(kv0_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D0:
                                        j = flat // D0
                                        d = flat - j * D0
                                        kj = k_base + j
                                        if use_sink:
                                            if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH):
                                                KV0_sh[j, d] = TokenKeys[bz, kj, d]
                                            else:
                                                KV0_sh[j, d] = T.Cast(ts, 0.0)
                                        else:
                                            if kj < L_TOK:
                                                KV0_sh[j, d] = TokenKeys[bz, kj, d]
                                            else:
                                                KV0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 2:
                                    for idx in T.serial(kv1_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D1:
                                            j = flat // D1
                                            d = flat - j * D1
                                            kj = k_base + j
                                            if use_sink:
                                                if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH):
                                                    KV1_sh[j, d] = TokenKeys[bz, kj, 256 + d]
                                                else:
                                                    KV1_sh[j, d] = T.Cast(ts, 0.0)
                                            else:
                                                if kj < L_TOK:
                                                    KV1_sh[j, d] = TokenKeys[bz, kj, 256 + d]
                                                else:
                                                    KV1_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 3:
                                    for idx in T.serial(kv2_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D2:
                                            j = flat // D2
                                            d = flat - j * D2
                                            kj = k_base + j
                                            if use_sink:
                                                if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH):
                                                    KV2_sh[j, d] = TokenKeys[bz, kj, 512 + d]
                                                else:
                                                    KV2_sh[j, d] = T.Cast(ts, 0.0)
                                            else:
                                                if kj < L_TOK:
                                                    KV2_sh[j, d] = TokenKeys[bz, kj, 512 + d]
                                                else:
                                                    KV2_sh[j, d] = T.Cast(ts, 0.0)
                        else:
                            for idx in T.serial(kv0_flat_iters):
                                flat = idx * THR + tid
                                if flat < BN * D0:
                                    j = flat // D0
                                    d = flat - j * D0
                                    kj = k_base + j
                                    if use_sink:
                                        if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH) & (d < D):
                                            KV0_sh[j, d] = TokenKeys[bz, kj, d]
                                        else:
                                            KV0_sh[j, d] = T.Cast(ts, 0.0)
                                    else:
                                        if (kj < L_TOK) & (d < D):
                                            KV0_sh[j, d] = TokenKeys[bz, kj, d]
                                        else:
                                            KV0_sh[j, d] = T.Cast(ts, 0.0)
                            if n_slices >= 2:
                                for idx in T.serial(kv1_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D1:
                                        j = flat // D1
                                        d = flat - j * D1
                                        kj = k_base + j
                                        gd = 256 + d
                                        if use_sink:
                                            if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH) & (gd < D):
                                                KV1_sh[j, d] = TokenKeys[bz, kj, gd]
                                            else:
                                                KV1_sh[j, d] = T.Cast(ts, 0.0)
                                        else:
                                            if (kj < L_TOK) & (gd < D):
                                                KV1_sh[j, d] = TokenKeys[bz, kj, gd]
                                            else:
                                                KV1_sh[j, d] = T.Cast(ts, 0.0)
                            if n_slices >= 3:
                                for idx in T.serial(kv2_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D2:
                                        j = flat // D2
                                        d = flat - j * D2
                                        kj = k_base + j
                                        gd = 512 + d
                                        if use_sink:
                                            if (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH) & (gd < D):
                                                KV2_sh[j, d] = TokenKeys[bz, kj, gd]
                                            else:
                                                KV2_sh[j, d] = T.Cast(ts, 0.0)
                                        else:
                                            if (kj < L_TOK) & (gd < D):
                                                KV2_sh[j, d] = TokenKeys[bz, kj, gd]
                                            else:
                                                KV2_sh[j, d] = T.Cast(ts, 0.0)
                        T.sync_threads()

                        T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                        if n_slices >= 2:
                            T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                        if n_slices >= 3:
                            T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                        if use_sink:
                            for i, j in T.Parallel(BH, BN):
                                kj = k_base + j
                                S_local[i, j] = T.if_then_else(
                                    (kj < L_TOK) & (Bias_sh[j] > MASK_THRESH),
                                    S_local[i, j] * SCALE + Bias_sh[j],
                                    -T.infinity(accum),
                                )
                        else:
                            for i, j in T.Parallel(BH, BN):
                                kj = k_base + j
                                S_local[i, j] = T.if_then_else(
                                    kj < L_TOK,
                                    S_local[i, j] * SCALE + Bias_sh[j],
                                    -T.infinity(accum),
                                )

                        T.reduce_max(S_local, row_max, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            m_old = m_local[i]
                            rm = row_max[i]
                            has_prev = l_local[i] > 0.0
                            m_new = T.if_then_else(has_prev, T.max(m_old, rm), rm)
                            m_local[i] = m_new
                            is_fin = m_new > -T.infinity(accum)
                            shift[i] = T.if_then_else(is_fin, m_new, 0.0)
                            diff_old = (m_old - m_new) * LOG2E
                            alpha[i] = T.if_then_else(has_prev & is_fin & (diff_old > EXP2_MIN), T.exp2(diff_old), 0.0)

                        for i, j in T.Parallel(BH, BN):
                            kj = k_base + j
                            diff = (S_local[i, j] - shift[i]) * LOG2E
                            p_val = T.if_then_else(
                                (kj < L_TOK) & (S_local[i, j] > -T.infinity(accum)) & (diff > EXP2_MIN),
                                T.exp2(diff),
                                0.0,
                            )
                            S_local[i, j] = p_val
                            P_sh[i, j] = T.Cast(ts, p_val)

                        T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                        for i in T.Parallel(BH):
                            l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                            alpha_sh[i] = alpha[i]
                        T.sync_threads()

                        for i, d in T.Parallel(BH, D0):
                            O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                        if n_slices >= 2:
                            for i, d in T.Parallel(BH, D1):
                                O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                        if n_slices >= 3:
                            for i, d in T.Parallel(BH, D2):
                                O2_acc[i, d] = O2_acc[i, d] * alpha_sh[i]

                        T.gemm(P_sh, KV0_sh, O0_acc)
                        if n_slices >= 2:
                            T.gemm(P_sh, KV1_sh, O1_acc)
                        if n_slices >= 3:
                            T.gemm(P_sh, KV2_sh, O2_acc)
                        T.sync_threads()

            # -----------------------------------------------------------------
            # Pass 2: Zero-gather Entries[bz, TopK[bz, qx, j], :] with -1 skip
            # -----------------------------------------------------------------
            if has_entries:
                for _ent_pass in T.serial(q_active):
                    num_k_chunks = T.ceildiv(K_SEL, CHUNK_K)
                    for c_idx in T.serial(num_k_chunks):
                        c_base = c_idx * CHUNK_K

                        for idx in T.serial(chunk_k_iters):
                            kp = idx * THR + tid
                            if kp < CHUNK_K:
                                k_slot = c_base + kp
                                if k_slot < K_SEL:
                                    eid_raw = TopK[bz, qx, k_slot]
                                    RawEids_sh[kp] = T.if_then_else((eid_raw >= 0) & (eid_raw < E_MAX), eid_raw, -1)
                                else:
                                    RawEids_sh[kp] = -1
                        T.sync_threads()

                        if tid == 0:
                            cnt_v = 0
                            for kp in T.serial(CHUNK_K):
                                ev = RawEids_sh[kp]
                                if ev >= 0:
                                    ValidEids_sh[T.min(T.max(cnt_v, 0), CHUNK_K - 1)] = ev
                                    cnt_v = cnt_v + 1
                            meta_sh[2] = cnt_v
                        T.sync_threads()

                        n_valid_eids = meta_sh[2]
                        num_ent_tiles = T.ceildiv(n_valid_eids, BN)
                        for e_step in T.serial(num_ent_tiles):
                            e_base = e_step * BN

                            for idx in T.serial(bn_iters):
                                j = idx * THR + tid
                                if j < BN:
                                    ej = e_base + j
                                    if (ej < n_valid_eids) & (ej < CHUNK_K):
                                        RawEids_sh[j] = ValidEids_sh[T.min(T.max(ej, 0), CHUNK_K - 1)]
                                    else:
                                        RawEids_sh[j] = -1
                            T.sync_threads()

                            if use_vec_bf16_load:
                                for j, d in T.Parallel(BN, D0):
                                    eid_v = RawEids_sh[j]
                                    ok = eid_v >= 0
                                    safe_e = T.Cast("int64", T.if_then_else(ok, eid_v, 0))
                                    KV0_sh[j, d] = T.if_then_else(
                                        ok, Entries[T.Cast("int64", bz), safe_e, d], T.Cast(ts, 0.0)
                                    )
                                if n_slices >= 2:
                                    for j, d in T.Parallel(BN, D1):
                                        eid_v = RawEids_sh[j]
                                        ok = eid_v >= 0
                                        safe_e = T.Cast("int64", T.if_then_else(ok, eid_v, 0))
                                        KV1_sh[j, d] = T.if_then_else(
                                            ok, Entries[T.Cast("int64", bz), safe_e, 256 + d], T.Cast(ts, 0.0)
                                        )
                                if n_slices >= 3:
                                    for j, d in T.Parallel(BN, D2):
                                        eid_v = RawEids_sh[j]
                                        ok = eid_v >= 0
                                        safe_e = T.Cast("int64", T.if_then_else(ok, eid_v, 0))
                                        KV2_sh[j, d] = T.if_then_else(
                                            ok, Entries[T.Cast("int64", bz), safe_e, 512 + d], T.Cast(ts, 0.0)
                                        )
                            elif use_fast_fp16_full:
                                tile_full = T.if_then_else(e_base + BN <= n_valid_eids, 1, 0)
                                tile_part = 1 - tile_full
                                for _tf in T.serial(tile_full):
                                    for j, d in T.Parallel(BN, D0):
                                        KV0_sh[j, d] = Entries[T.Cast("int64", bz), T.Cast("int64", RawEids_sh[j]), d]
                                    if n_slices >= 2:
                                        for j, d in T.Parallel(BN, D1):
                                            KV1_sh[j, d] = Entries[
                                                T.Cast("int64", bz), T.Cast("int64", RawEids_sh[j]), 256 + d
                                            ]
                                    if n_slices >= 3:
                                        for j, d in T.Parallel(BN, D2):
                                            KV2_sh[j, d] = Entries[
                                                T.Cast("int64", bz), T.Cast("int64", RawEids_sh[j]), 512 + d
                                            ]
                                for _tp in T.serial(tile_part):
                                    for idx in T.serial(kv0_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D0:
                                            j = flat // D0
                                            d = flat - j * D0
                                            eid_v = RawEids_sh[j]
                                            if eid_v >= 0:
                                                KV0_sh[j, d] = Entries[T.Cast("int64", bz), T.Cast("int64", eid_v), d]
                                            else:
                                                KV0_sh[j, d] = T.Cast(ts, 0.0)
                                    if n_slices >= 2:
                                        for idx in T.serial(kv1_flat_iters):
                                            flat = idx * THR + tid
                                            if flat < BN * D1:
                                                j = flat // D1
                                                d = flat - j * D1
                                                eid_v = RawEids_sh[j]
                                                if eid_v >= 0:
                                                    KV1_sh[j, d] = Entries[
                                                        T.Cast("int64", bz), T.Cast("int64", eid_v), 256 + d
                                                    ]
                                                else:
                                                    KV1_sh[j, d] = T.Cast(ts, 0.0)
                                    if n_slices >= 3:
                                        for idx in T.serial(kv2_flat_iters):
                                            flat = idx * THR + tid
                                            if flat < BN * D2:
                                                j = flat // D2
                                                d = flat - j * D2
                                                eid_v = RawEids_sh[j]
                                                if eid_v >= 0:
                                                    KV2_sh[j, d] = Entries[
                                                        T.Cast("int64", bz), T.Cast("int64", eid_v), 512 + d
                                                    ]
                                                else:
                                                    KV2_sh[j, d] = T.Cast(ts, 0.0)
                            else:
                                for idx in T.serial(kv0_flat_iters):
                                    flat = idx * THR + tid
                                    if flat < BN * D0:
                                        j = flat // D0
                                        d = flat - j * D0
                                        eid_v = RawEids_sh[j]
                                        if (eid_v >= 0) & (d < D):
                                            KV0_sh[j, d] = Entries[T.Cast("int64", bz), T.Cast("int64", eid_v), d]
                                        else:
                                            KV0_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 2:
                                    for idx in T.serial(kv1_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D1:
                                            j = flat // D1
                                            d = flat - j * D1
                                            eid_v = RawEids_sh[j]
                                            gd = 256 + d
                                            if (eid_v >= 0) & (gd < D):
                                                KV1_sh[j, d] = Entries[T.Cast("int64", bz), T.Cast("int64", eid_v), gd]
                                            else:
                                                KV1_sh[j, d] = T.Cast(ts, 0.0)
                                if n_slices >= 3:
                                    for idx in T.serial(kv2_flat_iters):
                                        flat = idx * THR + tid
                                        if flat < BN * D2:
                                            j = flat // D2
                                            d = flat - j * D2
                                            eid_v = RawEids_sh[j]
                                            gd = 512 + d
                                            if (eid_v >= 0) & (gd < D):
                                                KV2_sh[j, d] = Entries[T.Cast("int64", bz), T.Cast("int64", eid_v), gd]
                                            else:
                                                KV2_sh[j, d] = T.Cast(ts, 0.0)
                            T.sync_threads()

                            T.gemm(Q0_sh, KV0_sh, S_local, transpose_B=True, clear_accum=True)
                            if n_slices >= 2:
                                T.gemm(Q1_sh, KV1_sh, S_local, transpose_B=True)
                            if n_slices >= 3:
                                T.gemm(Q2_sh, KV2_sh, S_local, transpose_B=True)

                            for i, j in T.Parallel(BH, BN):
                                ej = e_base + j
                                S_local[i, j] = T.if_then_else(
                                    ej < n_valid_eids,
                                    S_local[i, j] * SCALE,
                                    -T.infinity(accum),
                                )

                            T.reduce_max(S_local, row_max, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                m_old = m_local[i]
                                rm = row_max[i]
                                has_prev = l_local[i] > 0.0
                                m_new = T.if_then_else(has_prev, T.max(m_old, rm), rm)
                                m_local[i] = m_new
                                is_fin = m_new > -T.infinity(accum)
                                shift[i] = T.if_then_else(is_fin, m_new, 0.0)
                                diff_old = (m_old - m_new) * LOG2E
                                alpha[i] = T.if_then_else(
                                    has_prev & is_fin & (diff_old > EXP2_MIN), T.exp2(diff_old), 0.0
                                )

                            for i, j in T.Parallel(BH, BN):
                                ej = e_base + j
                                diff = (S_local[i, j] - shift[i]) * LOG2E
                                p_val = T.if_then_else(
                                    (ej < n_valid_eids) & (S_local[i, j] > -T.infinity(accum)) & (diff > EXP2_MIN),
                                    T.exp2(diff),
                                    0.0,
                                )
                                S_local[i, j] = p_val
                                P_sh[i, j] = T.Cast(ts, p_val)

                            T.reduce_sum(S_local, row_sum, dim=1, clear=True)
                            for i in T.Parallel(BH):
                                l_local[i] = l_local[i] * alpha[i] + row_sum[i]
                                alpha_sh[i] = alpha[i]
                            T.sync_threads()

                            for i, d in T.Parallel(BH, D0):
                                O0_acc[i, d] = O0_acc[i, d] * alpha_sh[i]
                            if n_slices >= 2:
                                for i, d in T.Parallel(BH, D1):
                                    O1_acc[i, d] = O1_acc[i, d] * alpha_sh[i]
                            if n_slices >= 3:
                                for i, d in T.Parallel(BH, D2):
                                    O2_acc[i, d] = O2_acc[i, d] * alpha_sh[i]

                            T.gemm(P_sh, KV0_sh, O0_acc)
                            if n_slices >= 2:
                                T.gemm(P_sh, KV1_sh, O1_acc)
                            if n_slices >= 3:
                                T.gemm(P_sh, KV2_sh, O2_acc)
                            T.sync_threads()

            # -----------------------------------------------------------------
            # Epilogue: normalize and write O[bz, h_base : h_base + BH, qx, :]
            # (invalid queries keep O*_acc == 0.0 and alpha_sh == 0.0 -> 0.0).
            # -----------------------------------------------------------------
            for i in T.Parallel(BH):
                alpha_sh[i] = T.if_then_else(
                    (q_active != 0) & (l_local[i] > 0.0),
                    1.0 / T.max(l_local[i], 1.0e-30),
                    0.0,
                )
            T.sync_threads()

            for i, d in T.Parallel(BH, D0):
                hi = h_base + i
                if (hi < H) & (d < D):
                    O[bz, hi, qx, d] = T.Cast(ts, O0_acc[i, d] * alpha_sh[i])
            if n_slices >= 2:
                for i, d in T.Parallel(BH, D1):
                    hi = h_base + i
                    gd = 256 + d
                    if (hi < H) & (gd < D):
                        O[bz, hi, qx, gd] = T.Cast(ts, O1_acc[i, d] * alpha_sh[i])
            if n_slices >= 3:
                for i, d in T.Parallel(BH, D2):
                    hi = h_base + i
                    gd = 512 + d
                    if (hi < H) & (gd < D):
                        O[bz, hi, qx, gd] = T.Cast(ts, O2_acc[i, d] * alpha_sh[i])

    return cwe_fwd


def make_compressed_window_extend_fp32_prim_func(
    *,
    num_heads: int,
    head_dim: int,
    softmax_scale: float,
    use_sink: bool,
    has_entries: bool,
    has_valid: bool,
    threads: int = 128,
):
    """Build exact IEEE-754 ``float32`` compressed-window block-extend ``@T.prim_func``.

    Avoids TF32 mantissa truncation so ``float32`` inputs match
    ``block_sink_attention(..., precision=Precision.HIGHEST)`` to ``< 1e-5``
    across arbitrary ``head_dim``.

    Grid: ``(H, BLK, S)``.

    Buffer contract (``out_idx=None``):
        ``(Q, TokenKeys, TokenBias, Sink, Entries, TopK, Valid, O)``
    """
    if T is None:
        raise RuntimeError("tilelang is required to build compressed_window_extend kernels.")

    accum = "float32"
    H = int(num_heads)
    D = int(head_dim)
    THR = int(threads)
    HALF_THR = THR // 2
    STRIDE_ITERS = THR.bit_length() - 1
    D_SH = max(256, ((D + 255) // 256) * 256)
    d_iters = (D + THR - 1) // THR

    S = tilelang_dynamic("S", "int32")
    BLK = tilelang_dynamic("BLK", "int32")
    L_TOK = tilelang_dynamic("L_TOK", "int32")
    E_MAX = tilelang_dynamic("E_MAX", "int32") if has_entries else 1
    K_SEL = tilelang_dynamic("K_SEL", "int32") if has_entries else 1

    SINK_H = H if use_sink else 1
    S_ENT = S if has_entries else 1
    BLK_ENT = BLK if has_entries else 1
    D_ENT = D if has_entries else 1
    S_VAL = S if has_valid else 1
    BLK_VAL = BLK if has_valid else 1

    CHUNK_K = 256
    chunk_k_iters = (CHUNK_K + THR - 1) // THR
    SCALE = float(softmax_scale)
    MASK_THRESH = _MASK_THRESH_F32

    @T.prim_func
    def cwe_fwd_fp32(
        Q: T.Tensor((S, H, BLK, D), accum),
        TokenKeys: T.Tensor((S, L_TOK, D), accum),
        TokenBias: T.Tensor((S, BLK, L_TOK), accum),
        Sink: T.Tensor((SINK_H,), accum),
        Entries: T.Tensor((S_ENT, E_MAX, D_ENT), accum),
        TopK: T.Tensor((S_ENT, BLK_ENT, K_SEL), "int32"),
        Valid: T.Tensor((S_VAL, BLK_VAL), "int32"),
        O: T.Tensor((S, H, BLK, D), accum),
    ):
        with T.Kernel(H, BLK, S, threads=THR) as (hx, qx, bz):
            tid = T.get_thread_binding(0)

            if not use_sink:
                _s_ref = T.alloc_fragment((1,), accum)
                _s_ref[0] = Sink[0]
            if not has_entries:
                _e_ref = T.alloc_fragment((1,), accum)
                _t_ref = T.alloc_fragment((1,), "int32")
                _e_ref[0] = Entries[0, 0, 0]
                _t_ref[0] = TopK[0, 0, 0]
            if not has_valid:
                _v_ref = T.alloc_fragment((1,), "int32")
                _v_ref[0] = Valid[0, 0]

            Q_sh = T.alloc_shared((D_SH,), accum)
            O_sh = T.alloc_shared((D_SH,), accum)
            red_sh = T.alloc_shared((256,), accum)
            # stat_sh[0..3]: [m_cur, l_cur, alpha_cur, p_cur]
            stat_sh = T.alloc_shared((256,), accum)
            # meta_sh[0..1]: [q_active, n_valid_eids]
            meta_sh = T.alloc_shared((256,), "int32")
            if has_entries:
                RawEids_sh = T.alloc_shared((256,), "int32")
                ValidEids_sh = T.alloc_shared((256,), "int32")

            dot_v = T.alloc_var(accum)
            if has_entries:
                cnt_v = T.alloc_var("int32")

            if tid == 0:
                if has_valid:
                    meta_sh[0] = T.if_then_else(Valid[bz, qx] != 0, 1, 0)
                else:
                    meta_sh[0] = 1
                meta_sh[1] = 0
                if use_sink:
                    stat_sh[0] = Sink[hx]
                    stat_sh[1] = 1.0
                else:
                    stat_sh[0] = -T.infinity(accum)
                    stat_sh[1] = 0.0
                stat_sh[2] = 0.0
                stat_sh[3] = 0.0
            for idx in T.serial(d_iters):
                d = idx * THR + tid
                if d < D:
                    O_sh[d] = 0.0
            T.sync_threads()

            q_active = meta_sh[0]

            for _q in T.serial(q_active):
                for idx in T.serial(d_iters):
                    d = idx * THR + tid
                    if d < D:
                        Q_sh[d] = Q[bz, hx, qx, d]
                T.sync_threads()

            # Pass 1: TokenKeys
            for _tok_pass in T.serial(q_active):
                for kj in T.serial(L_TOK):
                    bias_v = TokenBias[bz, qx, kj]
                    if use_sink:
                        run_k = T.if_then_else(bias_v > MASK_THRESH, 1, 0)
                    else:
                        run_k = 1
                    for _rk in T.serial(run_k):
                        dot_v = 0.0
                        for idx in T.serial(d_iters):
                            d = idx * THR + tid
                            if d < D:
                                dot_v = dot_v + Q_sh[d] * TokenKeys[bz, kj, d]
                        red_sh[tid] = dot_v
                        T.sync_threads()

                        for s_idx in T.serial(STRIDE_ITERS):
                            stride = HALF_THR >> s_idx
                            if tid < stride:
                                red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                            T.sync_threads()

                        if tid == 0:
                            score = red_sh[0] * SCALE + bias_v
                            if score > -T.infinity(accum):
                                m_old = stat_sh[0]
                                l_old = stat_sh[1]
                                has_prev = l_old > 0.0
                                m_new = T.if_then_else(has_prev, T.max(m_old, score), score)
                                a_v = T.if_then_else(has_prev, T.exp(m_old - m_new), 0.0)
                                p_v = T.exp(score - m_new)
                                stat_sh[0] = m_new
                                stat_sh[1] = l_old * a_v + p_v
                                stat_sh[2] = a_v
                                stat_sh[3] = p_v
                            else:
                                stat_sh[2] = 1.0
                                stat_sh[3] = 0.0
                        T.sync_threads()

                        a_t = stat_sh[2]
                        p_t = stat_sh[3]
                        for idx in T.serial(d_iters):
                            d = idx * THR + tid
                            if d < D:
                                O_sh[d] = O_sh[d] * a_t + p_t * TokenKeys[bz, kj, d]
                        T.sync_threads()

            # Pass 2: Zero-gather Entries
            if has_entries:
                for _ent_pass in T.serial(q_active):
                    num_k_chunks = T.ceildiv(K_SEL, CHUNK_K)
                    for c_idx in T.serial(num_k_chunks):
                        c_base = c_idx * CHUNK_K
                        for idx in T.serial(chunk_k_iters):
                            kp = idx * THR + tid
                            if kp < CHUNK_K:
                                k_slot = c_base + kp
                                if k_slot < K_SEL:
                                    eid_raw = TopK[bz, qx, k_slot]
                                    RawEids_sh[kp] = T.if_then_else((eid_raw >= 0) & (eid_raw < E_MAX), eid_raw, -1)
                                else:
                                    RawEids_sh[kp] = -1
                        T.sync_threads()

                        if tid == 0:
                            cnt_v = 0
                            for kp in T.serial(CHUNK_K):
                                ev = RawEids_sh[kp]
                                if ev >= 0:
                                    ValidEids_sh[T.min(T.max(cnt_v, 0), CHUNK_K - 1)] = ev
                                    cnt_v = cnt_v + 1
                            meta_sh[1] = cnt_v
                        T.sync_threads()

                        n_valid_eids = meta_sh[1]
                        for ej in T.serial(n_valid_eids):
                            eid_cur = ValidEids_sh[T.min(T.max(ej, 0), CHUNK_K - 1)]
                            dot_v = 0.0
                            for idx in T.serial(d_iters):
                                d = idx * THR + tid
                                if d < D:
                                    dot_v = dot_v + Q_sh[d] * Entries[T.Cast("int64", bz), T.Cast("int64", eid_cur), d]
                            red_sh[tid] = dot_v
                            T.sync_threads()

                            for s_idx in T.serial(STRIDE_ITERS):
                                stride = HALF_THR >> s_idx
                                if tid < stride:
                                    red_sh[tid] = red_sh[tid] + red_sh[tid + stride]
                                T.sync_threads()

                            if tid == 0:
                                score = red_sh[0] * SCALE
                                m_old = stat_sh[0]
                                l_old = stat_sh[1]
                                has_prev = l_old > 0.0
                                m_new = T.if_then_else(has_prev, T.max(m_old, score), score)
                                a_v = T.if_then_else(has_prev, T.exp(m_old - m_new), 0.0)
                                p_v = T.exp(score - m_new)
                                stat_sh[0] = m_new
                                stat_sh[1] = l_old * a_v + p_v
                                stat_sh[2] = a_v
                                stat_sh[3] = p_v
                            T.sync_threads()

                            a_t = stat_sh[2]
                            p_t = stat_sh[3]
                            for idx in T.serial(d_iters):
                                d = idx * THR + tid
                                if d < D:
                                    O_sh[d] = (
                                        O_sh[d] * a_t + p_t * Entries[T.Cast("int64", bz), T.Cast("int64", eid_cur), d]
                                    )
                            T.sync_threads()

            inv_l = T.if_then_else((q_active != 0) & (stat_sh[1] > 0.0), 1.0 / T.max(stat_sh[1], 1.0e-30), 0.0)
            for idx in T.serial(d_iters):
                d = idx * THR + tid
                if d < D:
                    O[bz, hx, qx, d] = O_sh[d] * inv_l

    return cwe_fwd_fp32


__all__ = (
    "_dtype_str",
    "_elem_bytes",
    "_split_head_dim",
    "make_compressed_window_extend_fp32_prim_func",
    "make_compressed_window_extend_prim_func",
)
